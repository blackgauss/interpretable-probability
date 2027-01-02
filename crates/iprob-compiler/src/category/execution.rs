use super::{family::labels, Family, Gauss, Mixed, Ports, Program, Res};
use crate::{check_record_size, guard, Budget};
use iprob::Rational;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize)]
pub struct Profile {
    pub active: Vec<String>,
    pub peak_ports: usize,
    pub peak_coordinates: usize,
    pub peak_points: usize,
    pub branch_bound: usize,
    pub peak_entries: usize,
    pub work: usize,
    input: (usize, usize),
}
#[derive(Serialize)]
struct Eliminate {
    node: usize,
    keep: Vec<usize>,
}
/// A schedule over local mechanisms. Only the live frontier is materialized.
pub struct Compiled<'a, A: Family> {
    program: &'a Program<A>,
    pub(super) budget: Budget,
    schedule: Vec<Eliminate>,
    profile: Profile,
}
fn shape<A: Family>(p: &Program<A>, indices: &[usize]) -> (usize, usize) {
    indices.iter().fold((1usize, 0usize), |(points, n), &i| {
        let (s, x) = A::layout(&p.object(i));
        (points.saturating_mul(s.size()), n.saturating_add(x.len()))
    })
}
impl Profile {
    // Bound both dense projection tables and per-component affine matrices.
    // Work is a structural proxy, not a count of big integer operations.
    fn charge(
        &mut self,
        b: Budget,
        old: (usize, usize),
        args: (usize, usize),
        new: (usize, usize),
        branches: usize,
    ) -> Res<()> {
        let lim = b.limits();
        let width = old.1.max(args.1).max(new.1).max(self.input.1);
        let points = old.0.max(args.0).max(new.0).max(self.input.0);
        if width > iprob::gauss::WIDEST || points > lim.entries || branches > 100_000 {
            return Err("coordinate, point or mixture budget".into());
        }
        let dense = old
            .0
            .saturating_mul(args.0)
            .max(args.0.saturating_mul(new.0))
            .max(self.input.0.saturating_mul(points));
        let matrices = branches
            .saturating_mul(points)
            .saturating_mul(1 + width + 2 * width * width);
        let charge = dense.max(matrices);
        self.peak_entries = self.peak_entries.max(charge);
        self.peak_coordinates = self.peak_coordinates.max(width);
        self.peak_points = self.peak_points.max(points);
        self.branch_bound = self.branch_bound.max(branches);
        self.work = self.work.saturating_add(charge);
        if charge > lim.entries || self.work > lim.operations {
            return Err("frontier entry or work budget".into());
        }
        Ok(())
    }
}
impl<A: Family> Program<A>
where
    A::Object: Ports,
{
    pub fn compile(&self, budget: Budget) -> Res<Compiled<'_, A>> {
        let offset = self.inputs.len();
        let mut needed: BTreeSet<_> = self.outputs.iter().copied().collect();
        let mut schedule = vec![];
        let mut profile = Profile {
            active: vec![],
            peak_ports: 0,
            peak_coordinates: 0,
            peak_points: 1,
            branch_bound: 1,
            peak_entries: 0,
            work: 0,
            input: (1, 0),
        };
        let mut slots = 0;
        for (i, s) in self.steps.iter().enumerate().rev() {
            if s.law.bits() > 512 {
                return Err(format!("coefficient budget at {}", self.labels[i]).into());
            }
            if !needed.remove(&(i + offset)) {
                continue;
            }
            slots += needed.len() + s.parents.len() + 1;
            if slots > 32768 {
                return Err(format!("schedule budget at {}", self.labels[i]).into());
            }
            schedule.push(Eliminate {
                node: i,
                keep: needed.iter().copied().collect(),
            });
            needed.extend(&s.parents);
        }
        schedule.reverse();
        let mut live: Vec<_> = (0..offset).collect();
        // The initial identity and every subsequent projection are real arrows.
        let initial = shape(self, &live);
        profile.input = initial;
        profile.charge(budget, initial, initial, initial, 1)?;
        profile.peak_ports = live.len();
        let mut branches = 1usize;
        let mut continuous = 1usize;
        for e in &schedule {
            let s = &self.steps[e.node];
            let mut args = e.keep.clone();
            args.extend(&s.parents);
            let mut next = e.keep.clone();
            next.push(offset + e.node);
            branches = branches.saturating_mul(s.law.branches());
            profile
                .charge(
                    budget,
                    shape(self, &live),
                    shape(self, &args),
                    shape(self, &next),
                    branches,
                )
                .map_err(|err| format!("{}: {err}", self.labels[e.node]))?;
            // Equal numeric kernels at one point coalesce exactly in Mixed.
            // Charge the unmerged expansion above before bounding the next step.
            continuous = continuous.saturating_mul(s.law.distinct_kernels());
            branches = branches.min(continuous.saturating_mul(shape(self, &next).0));
            profile.active.push(self.labels[e.node].clone());
            profile.peak_ports = profile.peak_ports.max(next.len());
            live = next;
        }
        let end = shape(self, &self.outputs);
        profile.charge(budget, shape(self, &live), end, end, branches)?;
        Ok(Compiled {
            program: self,
            budget,
            schedule,
            profile,
        })
    }
    /// Check the externally supplied diagram and output order. Recompute with the
    /// surviving wires in reverse order at each step to check routing independently.
    pub fn verify(&self, b: Budget, record: &Value) -> Res<A> {
        let c = self.compile(b)?;
        let result = c.execute(true)?;
        c.compare(record, c.record(result.encode())?)?;
        Ok(result)
    }
}
impl<A: Family> Compiled<'_, A>
where
    A::Object: Ports,
{
    pub fn metrics(&self) -> &Profile {
        &self.profile
    }
    fn product(&self, live: &[usize]) -> A::Object {
        A::Object::product(
            &live
                .iter()
                .map(|&i| self.program.object(i))
                .collect::<Vec<_>>(),
        )
    }
    fn indices(&self, live: &[usize], picks: &[usize]) -> Res<(Vec<usize>, Vec<usize>)> {
        let mut ranges = vec![];
        let (mut p, mut n) = (0, 0);
        for &i in live {
            let (s, x) = A::layout(&self.program.object(i));
            let (a, b) = (p + s.factors(), n + x.len());
            ranges.push((p..a, n..b));
            p = a;
            n = b;
        }
        let (mut points, mut numbers) = (vec![], vec![]);
        for i in picks {
            let j = live
                .iter()
                .position(|id| id == i)
                .ok_or("missing active port")?;
            points.extend(ranges[j].0.clone());
            numbers.extend(ranges[j].1.clone());
        }
        Ok((points, numbers))
    }
    fn execute(&self, reverse: bool) -> Res<A> {
        let p = self.program;
        let mut live: Vec<_> = (0..p.inputs.len()).collect();
        let mut law = A::identity(&self.product(&live))?;
        for e in &self.schedule {
            let step = &p.steps[e.node];
            let mut keep = e.keep.clone();
            if reverse {
                keep.reverse()
            }
            let mut picks = keep.clone();
            picks.extend(&step.parents);
            let (points, numbers) = self.indices(&live, &picks)?;
            let fused = if reverse {
                None
            } else {
                law.fused(&numbers, &step.law)
            };
            law = if let Some(result) = fused {
                result?
            } else {
                let route = A::wire(&A::layout(&self.product(&live)), &points, &numbers)?;
                let op = A::identity(&self.product(&keep))?.beside(&step.law)?;
                law.then(&route)?.then(&op)?
            };
            if law.bits() > crate::plan::Limits::default().bits {
                return Err(format!("arithmetic growth at {}", p.labels[e.node]).into());
            }
            live = keep;
            live.push(p.inputs.len() + e.node);
        }
        let (points, numbers) = self.indices(&live, &p.outputs)?;
        law.then(&A::wire(
            &A::layout(&self.product(&live)),
            &points,
            &numbers,
        )?)
    }
    pub fn run(&self) -> Res<A> {
        self.execute(false)
    }
    pub fn proof(&self) -> Res<Value> {
        self.record(self.run()?.encode())
    }
    fn compare(&self, record: &Value, expected: Value) -> Res<()> {
        check_record_size(record)?;
        if *record != expected {
            return Err("different categorical program, schedule, budget or result".into());
        }
        Ok(())
    }
    pub(super) fn record(&self, claim: Value) -> Res<Value> {
        let p = self.program;
        let inputs: Vec<_> = p
            .inputs
            .iter()
            .map(|x| {
                let (s, n) = A::layout(x);
                json!([labels(&s), n])
            })
            .collect();
        let mut nodes = vec![];
        let mut remaining = 4 << 20;
        for (name, parents, law) in p.steps() {
            let item = json!([name, parents, law.encode()]);
            guard(&item, remaining)?;
            remaining -= serde_json::to_vec(&item)?.len();
            nodes.push(item);
        }
        let program = json!({"inputs":inputs,"nodes":nodes,"outputs":p.outputs});
        guard(&program, 4 << 20)?;
        let record = json!({"format":"category/replay/1","program":program,"budget":self.budget,"schedule":self.schedule,"profile":self.profile,"claim":claim});
        check_record_size(&record)?;
        Ok(record)
    }
}
impl Program<Gauss> {
    pub fn verify_given(
        &self,
        b: Budget,
        seen: &[(&str, Rational)],
        targets: &[&str],
        record: &Value,
    ) -> Res<Gauss> {
        let c = self.compile(b)?;
        c.compare(record, c.given_proof(seen, targets)?)?;
        let checked = c.execute(true)?.given(seen, targets)?;
        if record["claim"]["answer"] != checked.encode() {
            return Err("different conditional under reordered replay".into());
        }
        Ok(checked)
    }
}
impl Program<Mixed> {
    pub fn verify_posterior(
        &self,
        b: Budget,
        seen: &[(&str, Rational)],
        targets: &[&str],
        record: &Value,
    ) -> Res<super::Posterior> {
        let c = self.compile(b)?;
        c.compare(record, c.posterior_proof(seen, targets)?)?;
        if c.execute(true)? != c.run()? {
            return Err("different joint under reordered replay".into());
        }
        c.posterior(seen, targets)
    }
}
