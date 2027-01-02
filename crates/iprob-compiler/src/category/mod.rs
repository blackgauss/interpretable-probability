//! Experimental categorical programs. Object boundaries remain ordered.
//! Composition is fallible because materialized kernels have size limits.
mod family;
pub use family::Family;
mod execution;
mod named;
mod posterior;
use crate::Res;
pub use execution::{Compiled, Profile};
use iprob::{Arrow, Gauss, Mixed, Space};
pub use posterior::{Component, Posterior};
use std::collections::BTreeSet;
use std::sync::Arc;

/// The common wiring operations. Conditioning has family-specific semantics.
pub trait Markov: Sized + Clone {
    type Object: Clone + Eq;
    fn source(&self) -> Self::Object;
    fn target(&self) -> Self::Object;
    fn identity(x: &Self::Object) -> Res<Self>;
    fn copy(x: &Self::Object) -> Res<Self>;
    fn discard(x: &Self::Object) -> Res<Self>;
    fn then(&self, next: &Self) -> Res<Self>;
    fn beside(&self, other: &Self) -> Res<Self>;
    fn graph(&self) -> Res<Self> {
        let x = self.source();
        Self::copy(&x)?.then(&Self::identity(&x)?.beside(self)?)
    }
}
fn names(x: &[String]) -> Vec<&str> {
    x.iter().map(String::as_str).collect()
}
macro_rules! operations {
    () => {
        fn then(&self, next: &Self) -> Res<Self> {
            Ok(Self::then(self, next)?)
        }
        fn beside(&self, other: &Self) -> Res<Self> {
            Ok(Self::beside(self, other)?)
        }
    };
}
impl Markov for Arrow {
    type Object = Space;
    fn source(&self) -> Space {
        self.source().clone()
    }
    fn target(&self) -> Space {
        self.target().clone()
    }
    fn identity(x: &Space) -> Res<Self> {
        Ok(Self::identity(x)?)
    }
    fn copy(x: &Space) -> Res<Self> {
        Ok(Self::copy(x)?)
    }
    fn discard(x: &Space) -> Res<Self> {
        Ok(Self::discard(x)?)
    }
    operations!();
}
impl Markov for Gauss {
    type Object = Vec<String>;
    fn source(&self) -> Self::Object {
        self.from().to_vec()
    }
    fn target(&self) -> Self::Object {
        self.to().to_vec()
    }
    fn identity(x: &Self::Object) -> Res<Self> {
        Ok(Self::identity(&names(x))?)
    }
    fn copy(x: &Self::Object) -> Res<Self> {
        Ok(Self::copy(&names(x))?)
    }
    fn discard(x: &Self::Object) -> Res<Self> {
        Ok(Self::discard(&names(x))?)
    }
    operations!();
}
impl Markov for Mixed {
    type Object = (Space, Vec<String>);
    fn source(&self) -> Self::Object {
        let (s, n) = self.source();
        (s.clone(), n.to_vec())
    }
    fn target(&self) -> Self::Object {
        let (s, n) = self.target();
        (s.clone(), n.to_vec())
    }
    fn identity(x: &Self::Object) -> Res<Self> {
        Ok(Self::identity(&x.0, &names(&x.1))?)
    }
    fn copy(x: &Self::Object) -> Res<Self> {
        Ok(Self::copy(&x.0, &names(&x.1))?)
    }
    fn discard(x: &Self::Object) -> Res<Self> {
        Ok(Self::discard(&x.0, &names(&x.1))?)
    }
    operations!();
}

/// Tensor product of port groups. A port can carry multiple correlated outputs.
pub trait Ports: Clone + Eq {
    fn product(items: &[Self]) -> Self;
}
impl Ports for Space {
    fn product(items: &[Self]) -> Self {
        items.iter().fold(Space::unit(), |s, x| s.times(x))
    }
}
impl Ports for Vec<String> {
    fn product(items: &[Self]) -> Self {
        items.concat()
    }
}
impl Ports for (Space, Vec<String>) {
    fn product(items: &[Self]) -> Self {
        (
            items.iter().fold(Space::unit(), |s, x| s.times(&x.0)),
            items.iter().flat_map(|x| x.1.iter().cloned()).collect(),
        )
    }
}

const MAX: usize = 1536;
#[derive(Clone)]
struct Step<A> {
    parents: Vec<usize>,
    law: Arc<A>,
}
/// Symbolic diagram with ordered inputs and named local mechanisms.
/// Port indices are local to this program. Repeated references share one draw.
#[derive(Clone)]
pub struct Program<A: Markov> {
    inputs: Vec<A::Object>,
    steps: Vec<Step<A>>,
    labels: Vec<String>,
    outputs: Vec<usize>,
}
impl<A: Markov> Program<A> {
    pub fn open(inputs: Vec<A::Object>) -> Res<Self> {
        if inputs.len() > MAX {
            return Err("too many input ports".into());
        }
        Ok(Self {
            inputs,
            steps: vec![],
            labels: vec![],
            outputs: vec![],
        })
    }
    pub fn closed() -> Self {
        Self::open(vec![]).expect("unit")
    }
    fn len(&self) -> usize {
        self.inputs.len() + self.steps.len()
    }
    fn object(&self, i: usize) -> A::Object {
        if i < self.inputs.len() {
            self.inputs[i].clone()
        } else {
            self.steps[i - self.inputs.len()].law.target()
        }
    }
    pub fn node(&self, name: &str) -> Res<usize> {
        self.labels
            .iter()
            .position(|n| n == name)
            .map(|i| i + self.inputs.len())
            .ok_or_else(|| format!("unknown mechanism {name}").into())
    }
    /// Append a local law to the indicated earlier ports, giving it a stable name.
    pub fn push(&mut self, name: &str, parents: &[usize], law: A) -> Res<usize>
    where
        A::Object: Ports,
    {
        if self.len() >= MAX
            || parents.len() > MAX
            || name.is_empty()
            || name.len() > 256
            || self.node(name).is_ok()
            || parents.iter().any(|&i| i >= self.len())
        {
            return Err(format!("invalid name, scope or size at {name}").into());
        }
        let args: Vec<_> = parents.iter().map(|&i| self.object(i)).collect();
        if A::Object::product(&args) != law.source() {
            return Err(format!("ordered input mismatch at {name}").into());
        }
        let id = self.len();
        self.labels.push(name.to_string());
        self.steps.push(Step {
            parents: parents.to_vec(),
            law: Arc::new(law),
        });
        Ok(id)
    }
    /// Projection, permutation or copy of whole ports. No law is evaluated.
    pub fn select(&self, ports: &[usize]) -> Res<Self> {
        if ports.len() > MAX || ports.iter().any(|&i| i >= self.len()) {
            return Err("invalid output selection".into());
        }
        let mut x = self.clone();
        x.outputs = ports.to_vec();
        Ok(x)
    }
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }
    pub fn steps(&self) -> impl Iterator<Item = (&str, &[usize], &A)> {
        self.labels
            .iter()
            .zip(&self.steps)
            .map(|(s, t)| (s.as_str(), t.parents.as_slice(), t.law.as_ref()))
    }
    /// Instantiate a child with fresh draws. Returns its selected port indices.
    pub fn include(&mut self, prefix: &str, child: &Self, args: &[usize]) -> Res<Vec<usize>> {
        if args.len() != child.inputs.len()
            || self.len() + child.steps.len() > MAX
            || prefix.is_empty()
            || prefix.len() > 256
            || args
                .iter()
                .zip(&child.inputs)
                .any(|(&i, x)| i >= self.len() || &self.object(i) != x)
        {
            return Err("bad instance arguments or size".into());
        }
        let labels: Vec<_> = child
            .labels
            .iter()
            .map(|x| format!("{prefix}.{x}"))
            .collect();
        let taken: BTreeSet<_> = self.labels.iter().collect();
        if labels.iter().any(|s| s.len() > 256 || taken.contains(s)) {
            return Err("duplicate or oversized instance name".into());
        }
        let mut map = args.to_vec();
        for step in &child.steps {
            let parents = step.parents.iter().map(|&j| map[j]).collect();
            map.push(self.len());
            self.steps.push(Step {
                parents,
                law: step.law.clone(),
            });
        }
        self.labels.extend(labels);
        Ok(child.outputs.iter().map(|&i| map[i]).collect())
    }
}
impl<A: Markov> Markov for Program<A> {
    type Object = Vec<A::Object>;
    fn source(&self) -> Self::Object {
        self.inputs.clone()
    }
    fn target(&self) -> Self::Object {
        self.outputs.iter().map(|&i| self.object(i)).collect()
    }
    fn identity(x: &Self::Object) -> Res<Self> {
        Self::open(x.clone())?.select(&(0..x.len()).collect::<Vec<_>>())
    }
    fn copy(x: &Self::Object) -> Res<Self> {
        let mut p = Self::identity(x)?;
        if x.len() * 2 > MAX {
            return Err("copy port limit".into());
        }
        p.outputs.extend(0..x.len());
        Ok(p)
    }
    fn discard(x: &Self::Object) -> Res<Self> {
        Self::open(x.clone())
    }
    fn then(&self, next: &Self) -> Res<Self> {
        let mut out = Self::open(self.source())?;
        let mid = out.include("a", self, &(0..self.inputs.len()).collect::<Vec<_>>())?;
        out.outputs = out.include("b", next, &mid)?;
        Ok(out)
    }
    fn beside(&self, other: &Self) -> Res<Self> {
        let mut inputs = self.source();
        inputs.extend(other.source());
        let mut out = Self::open(inputs)?;
        let n = self.inputs.len();
        let mut results = out.include("l", self, &(0..n).collect::<Vec<_>>())?;
        results.extend(out.include("r", other, &(n..out.inputs.len()).collect::<Vec<_>>())?);
        if results.len() > MAX {
            return Err("port limit".into());
        }
        out.outputs = results;
        Ok(out)
    }
}

/// Lift a local arrow with individually addressable input ports.
impl<A: Markov> Program<A>
where
    A::Object: Ports,
{
    pub fn lift(name: &str, inputs: Vec<A::Object>, law: A) -> Res<Self> {
        let mut p = Self::open(inputs)?;
        let id = p.push(name, &(0..p.inputs.len()).collect::<Vec<_>>(), law)?;
        p.select(&[id])
    }
}
