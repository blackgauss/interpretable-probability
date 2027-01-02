use super::{names, Arrow, Gauss, Markov, Mixed, Res, Space};
use iprob::Rational;
use serde_json::{json, Value};

type Layout = (Space, Vec<String>);
/// Compiler operations for the three finite-dimensional interpretations.
pub trait Family: Markov + Eq {
    #[doc(hidden)]
    fn layout(x: &Self::Object) -> Layout;
    #[doc(hidden)]
    fn wire(from: &Layout, points: &[usize], numbers: &[usize]) -> Res<Self>;
    #[doc(hidden)]
    fn fused(&self, _numbers: &[usize], _step: &Self) -> Option<Res<Self>> {
        None
    }
    #[doc(hidden)]
    fn branches(&self) -> usize {
        1
    }
    #[doc(hidden)]
    fn distinct_kernels(&self) -> usize {
        1
    }
    #[doc(hidden)]
    fn encode(&self) -> Value;
    #[doc(hidden)]
    fn bits(&self) -> usize;
}
pub(super) fn labels(s: &Space) -> Value {
    let axes: Vec<_> = (0..s.factors())
        .map(|i| {
            let part = s.component(i).expect("existing factor");
            json!([
                part.name(),
                (0..part.size()).map(|j| part.label(j)).collect::<Vec<_>>()
            ])
        })
        .collect();
    Value::Array(axes)
}
fn bits(q: &Rational) -> usize {
    q.numer().bits().max(q.denom().bits()) as usize
}
fn table(matrix: &[Vec<Rational>]) -> Value {
    Value::Array(
        matrix
            .iter()
            .map(|row| json!(row.iter().map(ToString::to_string).collect::<Vec<_>>()))
            .collect(),
    )
}
impl Family for Arrow {
    fn layout(s: &Space) -> Layout {
        (s.clone(), vec![])
    }
    fn wire(from: &Layout, points: &[usize], _: &[usize]) -> Res<Self> {
        Ok(Self::wires(&from.0, points)?)
    }
    fn encode(&self) -> Value {
        json!({"finite":[labels(self.source()),labels(self.target()),table(self.kernel().rows())]})
    }
    fn bits(&self) -> usize {
        self.kernel()
            .rows()
            .iter()
            .flatten()
            .map(bits)
            .max()
            .unwrap_or(0)
    }
}
impl Family for Gauss {
    fn fused(&self, numbers: &[usize], step: &Self) -> Option<Res<Self>> {
        let (keep, select) = numbers.split_at(numbers.len().checked_sub(step.from().len())?);
        Some(self.route_then(keep, select, step).map_err(Into::into))
    }
    fn layout(n: &Vec<String>) -> Layout {
        (Space::unit(), n.clone())
    }
    fn wire(from: &Layout, _: &[usize], numbers: &[usize]) -> Res<Self> {
        Ok(Self::wires(&names(&from.1), numbers)?)
    }
    fn encode(&self) -> Value {
        json!({"gauss":[self.from(),self.to(),table(self.matrix()),self.shift().iter().map(ToString::to_string).collect::<Vec<_>>(),table(self.noise())]})
    }
    fn bits(&self) -> usize {
        self.shift()
            .iter()
            .chain(self.matrix().iter().flatten())
            .chain(self.noise().iter().flatten())
            .map(bits)
            .max()
            .unwrap_or(0)
    }
}
impl Family for Mixed {
    fn layout(x: &Layout) -> Layout {
        x.clone()
    }
    fn wire(from: &Layout, points: &[usize], numbers: &[usize]) -> Res<Self> {
        Ok(Mixed::from(&Arrow::wires(&from.0, points)?)
            .beside(&Mixed::from(&Gauss::wires(&names(&from.1), numbers)?))?)
    }
    fn distinct_kernels(&self) -> usize {
        self.rows()
            .iter()
            .flatten()
            .map(|part| &part.numbers)
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    }
    fn branches(&self) -> usize {
        self.rows().iter().map(Vec::len).max().unwrap_or(0)
    }
    fn encode(&self) -> Value {
        let rows: Vec<_> = self
            .rows()
            .iter()
            .map(|r| {
                r.iter()
                    .map(|p| json!([p.to, p.chance.to_string(), p.numbers.encode()]))
                    .collect::<Vec<_>>()
            })
            .collect();
        json!({"mixed":[labels(self.source().0),labels(self.target().0),rows]})
    }
    fn bits(&self) -> usize {
        self.rows()
            .iter()
            .flatten()
            .map(|p| bits(&p.chance).max(p.numbers.bits()))
            .max()
            .unwrap_or(0)
    }
}
