use crate::{Budget, Model, Res};
use iprob::{Diagram, Measure, Rational};
use iprob_compiler::{
    self as compiler,
    plan::{Answer, Counts, Estimate},
    Cache, Shape,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// A borrowed local mechanism in application order. Relevance is structural,
/// before any coefficient-dependent simplifications.
#[derive(Debug)]
pub struct Mechanism<'a> {
    pub name: &'a str,
    pub parents: &'a [String],
    pub labels: &'a [String],
    pub provenance: &'a str,
    pub relevant: bool,
}

/// Node names, with evidence in explicit order. Resolve aliases using Model::output.
#[derive(Clone, Debug, Serialize)]
pub struct Query {
    targets: Vec<String>,
    evidence: Vec<(String, String)>,
}
impl Query {
    pub fn new(targets: &[&str], evidence: &[(&str, &str)]) -> Self {
        Self {
            targets: targets.iter().map(|s| s.to_string()).collect(),
            evidence: evidence
                .iter()
                .map(|(n, v)| (n.to_string(), v.to_string()))
                .collect(),
        }
    }
    fn axes(&self) -> Vec<&str> {
        self.evidence
            .iter()
            .map(|(n, _)| n.as_str())
            .chain(self.targets.iter().map(String::as_str))
            .collect()
    }
}
struct Slice {
    cells: usize,
    start: usize,
    width: usize,
}
impl Slice {
    fn normalize(&self, joint: &[Rational]) -> Res<Vec<Rational>> {
        let row = joint
            .get(self.start..self.start + self.width)
            .ok_or("bad joint shape")?;
        Ok(Measure::normalized(row)
            .map_err(|_| "impossible evidence")?
            .weights()
            .to_vec())
    }
    fn run(&self, b: &compiler::Bound) -> Res<(Vec<Rational>, Counts)> {
        let (answer, c) = b.run()?;
        let Answer::Table { mut rows, .. } = answer else {
            return Err("expected table".into());
        };
        if rows.len() != 1 {
            return Err("expected closed joint".into());
        }
        let law: Vec<_> = rows.pop().unwrap().into_iter().map(|q| q.0).collect();
        Ok((self.normalize(&law)?, c))
    }
}
/// Reusable joint plan with a fixed evidence slice.
pub struct Compiled {
    bound: compiler::Bound,
    query: Query,
    slice: Slice,
}
impl Compiled {
    pub fn metrics(&self) -> &Estimate {
        self.bound.metrics()
    }
    pub fn run(&self) -> Res<(Vec<Rational>, Counts)> {
        self.slice.run(&self.bound)
    }
    pub fn proof(&self) -> Res<Value> {
        // Three copies of the answer may be present (joint, checked rows,
        // selection). Reserve half the certificate for the program and plan.
        let bits = self.metrics().bits.small().ok_or("unbounded proof")?;
        if self.slice.cells.saturating_mul(3 * (bits + 16)) > 64 << 20 {
            return Err("estimated proof answer exceeds byte budget".into());
        }
        let answer = self.run()?.0;
        let mut record = self.bound.proof()?;
        record["selection"] = claim(&self.query, &answer);
        compiler::check_record_size(&record)?;
        Ok(record)
    }
}
fn claim(q: &Query, answer: &[Rational]) -> Value {
    json!({"query":q,"exact":answer.iter().map(ToString::to_string).collect::<Vec<_>>()})
}
impl Model {
    fn prepare(
        &self,
        q: &Query,
        b: Budget,
        cache: Option<&mut Cache>,
    ) -> Res<(Slice, Shape, BTreeSet<usize>)> {
        self.closed()?;
        if q.targets.is_empty() || q.targets.len() + q.evidence.len() > 16 {
            return Err("need a target and at most 16 total axes".into());
        }
        let axes = q.axes();
        if axes.iter().collect::<BTreeSet<_>>().len() != axes.len() {
            return Err("duplicate axis".into());
        }
        let ids: BTreeMap<_, _> = self
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, x)| (x.name.as_str(), i))
            .collect();
        let widths: Vec<_> = self.nodes().iter().map(|x| x.labels.len()).collect();
        let parents: Vec<Vec<_>> = self
            .nodes()
            .iter()
            .map(|x| x.parents.iter().map(|p| ids[p.as_str()]).collect())
            .collect();
        let outputs: Vec<_> = axes
            .iter()
            .map(|n| {
                ids.get(n)
                    .copied()
                    .ok_or_else(|| format!("unknown axis {n}"))
            })
            .collect::<Result<_, _>>()?;
        let (shape, active) = match cache {
            Some(c) => c
                .estimate(&widths, &parents, &outputs, b)
                .map(|s| (s, BTreeSet::new())),
            None => compiler::estimate_scope(&widths, &parents, &outputs, b),
        }
        .map_err(|e| format!("scope {axes:?}: {e}"))?;
        let mut row = 0;
        for (n, v) in &q.evidence {
            let s = self.space(n)?;
            row = row * s.size() + s.point(v)?
        }
        let width = outputs[q.evidence.len()..]
            .iter()
            .map(|&i| widths[i])
            .product();
        Ok((
            Slice {
                cells: outputs.iter().map(|&i| widths[i]).product(),
                start: row * width,
                width,
            },
            shape,
            active,
        ))
    }
    /// Trace the compiler's ancestor selection without copying probability tables.
    pub fn inspect(&self, q: &Query, b: Budget) -> Res<Vec<Mechanism<'_>>> {
        let (_, _, active) = self.prepare(q, b, None)?;
        Ok(self
            .nodes()
            .iter()
            .enumerate()
            .map(|(i, x)| Mechanism {
                name: &x.name,
                parents: &x.parents,
                labels: &x.labels,
                provenance: &x.provenance,
                relevant: active.contains(&i),
            })
            .collect())
    }
    /// Structural preflight. Compilation separately checks arithmetic and lowering.
    pub fn estimate(&self, q: &Query, b: Budget) -> Res<Shape> {
        Ok(self.prepare(q, b, None)?.1)
    }
    /// Reference elimination with Diagram, restricted to the active scope.
    pub fn direct(&self, q: &Query, b: Budget) -> Res<Vec<Rational>> {
        let (slice, shape, active) = self.prepare(q, b, None)?;
        let mut d = Diagram::new();
        let mut bits = 1usize;
        let limits = compiler::plan::Limits::default();
        for i in active {
            let x = &self.nodes()[i];
            let law = x.law()?;
            // The product of active table denominators clears every path.
            bits += compiler::plan::common_bits(law.iter().flatten()) as usize;
            if bits > limits.bits
                || shape
                    .peak
                    .saturating_mul(compiler::plan::BYTES_PER_ENTRY + bits / 4)
                    > limits.bytes
            {
                return Err(format!("direct arithmetic budget at {}", x.name).into());
            }
            let parents: Vec<_> = x.parents.iter().map(String::as_str).collect();
            d.push(&self.space(&x.name)?, &parents, &law)?;
        }
        slice.normalize(d.joint(&q.axes())?.at(0))
    }
    /// Bind the joint plan. Impossible observations fail on execution.
    pub fn compile(&self, q: &Query, b: Budget) -> Res<Compiled> {
        let (slice, _, _) = self.prepare(q, b, None)?;
        let bound = compiler::compile(&self.packet()?, &q.axes(), b)?;
        Ok(Compiled {
            bound,
            query: q.clone(),
            slice,
        })
    }
    /// Reuse the compiler's single-slot cache. Every call evaluates the joint.
    pub fn run_cached(&self, q: &Query, b: Budget, c: &mut Cache) -> Res<(Vec<Rational>, Counts)> {
        let (slice, _, _) = self.prepare(q, b, Some(c))?;
        slice.run(c.bind(&self.packet()?, &q.axes(), b)?)
    }
    /// Replay against an independently supplied composition, question and budget.
    pub fn verify(&self, q: &Query, b: Budget, record: &Value) -> Res<Vec<Rational>> {
        self.estimate(q, b)?;
        compiler::verify_query(&self.packet()?, &q.axes(), b, record)?;
        let answer = self.direct(q, b)?;
        if record["selection"] != claim(q, &answer) {
            return Err("different evidence or conditional result".into());
        }
        Ok(answer)
    }
}
