//! Variables that nobody sees: groups behind the data, or states behind a sequence.
//!
//! [`ModelClass::hide`] says which variables of a class do not show in the data.
//! [`HiddenClass::mixture`] and [`HiddenClass::markov`] are the usual two. Three
//! things change when something is hidden:
//!
//! - **Learning is a search.** It climbs from several starting points, and the best
//!   end need not be the best there is. So [`Learned`] comes with a `ceiling` that no
//!   model of any kind can pass.
//! - **What it means may be open.** Different hidden stories can give the same data.
//!   [`HiddenClass::meaning`] gives a second one, or proves that there is none.
//! - **It can only be inferred**, with [`Diagram::given`].
//!
//! ```rust
//! use iprob::{HiddenClass, Meaning, ModelClass, Rational, Space};
//! let two = |name| Space::numbered(name, 2).unwrap();
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let split = |p: Rational| vec![p.clone(), r(1, 1) - p];
//!
//! let class = HiddenClass::mixture(&two("group"), &[two("a"), two("b")]).unwrap();
//! let model = iprob::Diagram::new()
//!     .with(&two("group"), &[], &[split(r(1, 2))]).unwrap()
//!     .with(&two("a"), &["group"], &[split(r(1, 4)), split(r(3, 4))]).unwrap()
//!     .with(&two("b"), &["group"], &[split(r(1, 4)), split(r(3, 4))]).unwrap();
//! let Meaning::Twin(other) = class.meaning(&model, "group").unwrap() else { panic!() };
//! assert_eq!(model.joint(&["a", "b"]).unwrap(), other.joint(&["a", "b"]).unwrap());
//! assert_ne!(model.joint(&["group"]).unwrap(), other.joint(&["group"]).unwrap());
//! ```

use crate::arrow::MAX_ENTRIES;
use crate::bits::share;
use crate::eliminate::order;
use crate::{change, rat_f64, rat_int, rat_one, rat_zero, Arrow, Bits, Counts, Diagram, Error, ModelClass, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// A class of models in which some variables are never seen.
#[derive(Debug, Clone)]
pub struct HiddenClass {
    class: ModelClass,
    /// For each variable, whether it is hidden.
    hidden: Vec<bool>,
}

/// What [`HiddenClass::learn`] found.
#[derive(Debug, Clone)]
pub struct Learned {
    /// The best model found, in fractions of about a millionth.
    pub model: Diagram,
    /// The natural logarithm of the chance that this model gives to a case, on average. More
    /// is better. For bits, where less is better, as elsewhere, divide by `-ln 2`.
    pub score: f64,
    /// No model of any kind has a higher score on these cases. If `score` is close to
    /// it, the search has found all there is. If not, that may be the search, or the
    /// class may be too narrow; the gap does not say which.
    pub ceiling: f64,
    /// How many rounds the best attempt took.
    pub rounds: usize,
    /// Whether it had stopped improving by then.
    pub settled: bool,
}

/// A model near some data. See [`HiddenClass::gap`].
#[derive(Debug, Clone)]
pub struct AtMost {
    /// The best model found, in fractions of about a millionth.
    pub model: Diagram,
    /// The distance from the data to this model, exactly. The nearest model of the class
    /// is at most this far.
    pub bits: Bits,
    /// Whether the search had stopped improving.
    pub settled: bool,
}

/// Whether what is seen settles what a hidden variable means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Meaning {
    /// It does. Every model of the class that gives the same chances to everything
    /// seen is this one, up to the names of the hidden values.
    Unique,
    /// It does not: this other model of the class gives exactly the same chances, and
    /// it is not a renaming.
    Twin(Diagram),
    /// Neither a second model nor a proof was found.
    Unsettled,
}

impl ModelClass {
    /// The class in which these variables are never seen.
    pub fn hide(&self, names: &[&str]) -> Result<HiddenClass> {
        let causes = self.causes();
        if let Some(name) = names.iter().find(|n| !causes.iter().any(|c| c.0 == **n)) {
            return Err(Error::Malformed(format!("there is no variable `{name}`")));
        }
        let hidden = causes.iter().map(|c| names.contains(&c.0.as_str())).collect();
        Ok(HiddenClass { class: self.clone(), hidden })
    }
}

/// How often each arrow entry was used, for the first variable of each kind.
type Tables = Vec<Vec<f64>>;

/// How to add up the hidden values of a case, worked out once for all cases that
/// show the same variables.
struct Plan {
    loads: Vec<Load>,
    steps: Vec<Step>,
    /// The tables left at the end, each with one number.
    ends: Vec<usize>,
}

/// A table over hidden variables, cut out of the arrow of one variable.
struct Load {
    arrow: usize,
    /// Which place in the case picks the cut, and by how much.
    seen: Vec<(usize, usize)>,
    cells: Vec<usize>,
}

/// Multiply some tables, and add up one hidden variable.
struct Step {
    inputs: Vec<usize>,
    /// For each input, the entry that belongs to each combination.
    maps: Vec<Vec<usize>>,
    /// How many values the variable has. It varies fastest.
    inner: usize,
}

/// Room for the numbers on the way, kept from one case to the next.
#[derive(Default)]
struct Room {
    tables: Tables,
    slopes: Tables,
    product: Vec<f64>,
    scales: Vec<(f64, f64)>,
    before: Vec<f64>,
}

impl Plan {
    /// The logarithm of the chance of a case. If `counts` is given, add how often each
    /// entry of each arrow is expected to have been used in it.
    ///
    /// The expected use of an entry is its value times the slope of the logarithm in
    /// it, so one pass back through the steps finds them all.
    fn run(&self, arrows: &Tables, case: &[usize], counts: Option<(&mut Tables, f64)>, room: &mut Room) -> f64 {
        let Room { tables, slopes, product, scales, before } = room;
        tables.resize_with(self.loads.len() + self.steps.len(), Vec::new);
        for (table, load) in tables.iter_mut().zip(&self.loads) {
            let from = &arrows[load.arrow][load.start(case)..];
            table.clear();
            table.extend(load.cells.iter().map(|&c| from[c]));
        }
        let mut log = 0.0;
        scales.clear();
        for (k, step) in self.steps.iter().enumerate() {
            product.clear();
            // A star can have thousands of siblings. Rescale *before* their
            // product vanishes, then differentiate with the same fixed scale.
            let mut shift = 0.0;
            if step.inputs.len() > 40 {
                for cell in 0..step.maps[0].len() {
                    product.push(step.inputs.iter().zip(&step.maps).map(|(&t, map)| tables[t][map[cell]].ln()).sum());
                }
                shift = product.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if !shift.is_finite() {
                    return f64::NEG_INFINITY;
                }
                product.iter_mut().for_each(|p| *p = (*p - shift).exp());
            } else {
                product.resize(step.maps[0].len(), 1.0);
                for (&t, map) in step.inputs.iter().zip(&step.maps) {
                    let table = &tables[t];
                    product.iter_mut().zip(map).for_each(|(o, &i)| *o *= table[i]);
                }
            }
            let out = &mut tables[self.loads.len() + k];
            out.clear();
            out.extend(product.chunks(step.inner).map(|c| c.iter().sum::<f64>()));
            // keep the numbers near 1, or a long sequence would vanish
            let scale = out.iter().copied().fold(0.0, f64::max);
            if scale == 0.0 {
                return f64::NEG_INFINITY;
            }
            out.iter_mut().for_each(|o| *o /= scale);
            log += scale.ln() + shift;
            scales.push((scale, shift));
        }
        log += self.ends.iter().map(|&t| tables[t][0].ln()).sum::<f64>();
        let Some((counts, weight)) = counts.filter(|_| log > f64::NEG_INFINITY) else { return log };

        slopes.resize_with(tables.len(), Vec::new);
        for (slope, table) in slopes.iter_mut().zip(tables.iter()) {
            slope.clear();
            slope.resize(table.len(), 0.0);
        }
        self.ends.iter().for_each(|&t| slopes[t][0] = 1.0 / tables[t][0]);
        for (k, step) in self.steps.iter().enumerate().rev() {
            let out = std::mem::take(&mut slopes[self.loads.len() + k]);
            let n = step.inputs.len();
            before.clear();
            before.resize(n + 1, 1.0);
            for cell in 0..step.maps[0].len() {
                let value = |j: usize| tables[step.inputs[j]][step.maps[j][cell]];
                let mut after = out[cell / step.inner] / scales[k].0;
                if n > 40 {
                    let log_product = (0..n).map(|j| value(j).ln()).sum::<f64>();
                    // A zero product contributes no expected uses.
                    if log_product.is_finite() {
                        let mass = (log_product - scales[k].1).exp() * after;
                        for j in 0..n {
                            slopes[step.inputs[j]][step.maps[j][cell]] += mass / value(j);
                        }
                    }
                    continue;
                }
                (0..n).for_each(|j| before[j + 1] = before[j] * value(j));
                for j in (0..n).rev() {
                    slopes[step.inputs[j]][step.maps[j][cell]] += before[j] * after;
                    after *= value(j);
                }
            }
            slopes[self.loads.len() + k] = out;
        }
        for ((load, table), slope) in self.loads.iter().zip(tables.iter()).zip(slopes.iter()) {
            let start = load.start(case);
            for ((c, t), s) in load.cells.iter().zip(table).zip(slope) {
                counts[load.arrow][start + c] += weight * t * s;
            }
        }
        log
    }
}

impl Load {
    fn start(&self, case: &[usize]) -> usize {
        self.seen.iter().map(|&(place, by)| case[place] * by).sum()
    }
}

/// Different cases with how often they came, and the plan for each length.
struct Cases {
    different: Vec<(Vec<usize>, f64)>,
    plans: BTreeMap<usize, Plan>,
    total: f64,
}

impl HiddenClass {
    /// Hidden groups: everything in `seen` depends on the group and on nothing else.
    pub fn mixture(group: &Space, seen: &[Space]) -> Result<Self> {
        let name = group.name();
        let mut class = ModelClass::new().with(group, &[])?;
        for space in seen {
            class.push(space, &[&name])?;
        }
        class.hide(&[&name])
    }

    /// Hidden Markov models: a chain of hidden states as in [`ModelClass::chain`], and
    /// at each of `length` steps something seen that depends on the state. The same two
    /// arrows are used at every step.
    pub fn markov(state: &Space, seen: &Space, length: usize) -> Result<Self> {
        if state.factors() != 1 || seen.factors() != 1 {
            return Err(Error::Malformed("the state and what is seen have one factor each".into()));
        }
        let step = |space: &Space, k: usize| {
            let labels: Vec<String> = (0..space.size()).map(|i| space.label(i)).collect();
            Space::new(&format!("{} {k}", space.name()), &labels.iter().map(String::as_str).collect::<Vec<_>>())
        };
        let mut class = ModelClass::new();
        let mut names = vec![];
        for k in 1..=length {
            let (s, x) = (step(state, k)?, step(seen, k)?);
            let before = format!("{} {}", state.name(), k - 1);
            class = match k {
                1 => class.with(&s, &[])?.with(&x, &[&s.name()])?,
                2 => class.with(&s, &[&before])?,
                _ => class.with_same(&s, &[&before], &format!("{} 2", state.name()))?,
            };
            if k > 1 {
                class = class.with_same(&x, &[&s.name()], &format!("{} 1", seen.name()))?;
            }
            names.push(s.name());
        }
        class.hide(&names.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// The class with everything visible.
    pub fn class(&self) -> &ModelClass {
        &self.class
    }

    /// The variables that are seen, in the order in which cases list them.
    pub fn seen(&self) -> Vec<String> {
        self.class.causes().into_iter().zip(&self.hidden).filter(|(_, h)| !**h).map(|(c, _)| c.0).collect()
    }

    /// Work out how to add up the hidden values when the first `length` seen variables
    /// are known.
    #[cfg(test)]
    fn plan(&self, length: usize) -> Result<Plan> {
        self.limited_plan(length, &mut 8_000_000)
    }

    fn plans(&self, lengths: BTreeSet<usize>) -> Result<BTreeMap<usize, Plan>> {
        // Shared by all prefixes. Each allocated index is a machine word.
        let mut remaining = 8_000_000;
        lengths.into_iter().map(|n| Ok((n, self.limited_plan(n, &mut remaining)?))).collect()
    }

    fn limited_plan(&self, length: usize, remaining: &mut usize) -> Result<Plan> {
        let mut charge = |entries: usize| -> Result<()> {
            *remaining = remaining.checked_sub(entries).ok_or_else(|| Error::Malformed("hidden index budget exceeded".into()))?;
            Ok(())
        };
        let variables = &self.class.shape.variables;
        let size = |v: usize| variables[v].space.size();
        let seen: Vec<usize> = (0..variables.len()).filter(|&v| !self.hidden[v]).take(length).collect();
        let mut needed: BTreeSet<usize> = seen.iter().copied().collect();
        for v in (0..variables.len()).rev() {
            if needed.contains(&v) {
                needed.extend(&variables[v].causes);
            }
        }
        let mut overs: Vec<Vec<usize>> = vec![];
        let mut loads = vec![];
        for &v in &needed {
            let entries = variables[v].causes.iter().chain([&v]).filter(|&&u| self.hidden[u])
                .fold(1usize, |n, &u| n.saturating_mul(size(u)));
            charge(entries)?;
            let mut by = 1;
            let (mut cut, mut over, mut cells) = (vec![], vec![], vec![0]);
            for &u in variables[v].causes.iter().chain([&v]).rev() {
                if self.hidden[u] {
                    cells = (0..size(u)).flat_map(|x| cells.iter().map(move |c| c + x * by)).collect();
                    over.insert(0, u);
                } else {
                    cut.push((seen.iter().position(|&s| s == u).expect("seen before"), by));
                }
                by *= size(u);
            }
            loads.push(Load { arrow: self.class.same[v], seen: cut, cells });
            overs.push(over);
        }
        let mut live: Vec<usize> = (0..loads.len()).collect();
        let hidden: Vec<usize> = needed.into_iter().filter(|&v| self.hidden[v]).collect();
        let (order, largest) = order(overs.clone(), hidden, size);
        if largest > MAX_ENTRIES {
            return Err(Error::Malformed("the hidden variables are too closely connected".into()));
        }
        let mut steps = vec![];
        for v in order {
            let around: BTreeSet<usize> =
                live.iter().map(|&t| &overs[t]).filter(|o| o.contains(&v)).flatten().copied().collect();
            let mut over: Vec<usize> = around.into_iter().filter(|&u| u != v).collect();
            over.push(v);
            let (inputs, rest): (Vec<usize>, Vec<usize>) = live.iter().partition(|&&t| overs[t].contains(&v));
            let entries = over.iter().fold(inputs.len(), |n, &u| n.saturating_mul(size(u)));
            charge(entries)?;
            let maps = inputs
                .iter()
                .map(|&t| {
                    // how far a step in each variable moves in this table
                    let by = |u: usize| {
                        let at = overs[t].iter().position(|&w| w == u)?;
                        Some(overs[t][at + 1..].iter().map(|&w| size(w)).product::<usize>())
                    };
                    over.iter().fold(vec![0], |cells: Vec<usize>, &u| {
                        let by = by(u).unwrap_or(0);
                        cells.iter().flat_map(|c| (0..size(u)).map(move |x| c + x * by)).collect()
                    })
                })
                .collect();
            steps.push(Step { inputs, maps, inner: size(v) });
            over.pop();
            live = rest;
            live.push(overs.len());
            overs.push(over);
        }
        Ok(Plan { loads, steps, ends: live })
    }

    fn cases(&self, cases: &[Vec<usize>]) -> Result<Cases> {
        let variables = &self.class.shape.variables;
        let seen: Vec<usize> = (0..variables.len()).filter(|&v| !self.hidden[v]).map(|v| variables[v].space.size()).collect();
        let mut different: BTreeMap<&Vec<usize>, f64> = BTreeMap::new();
        for case in cases {
            if case.len() > seen.len() || case.iter().zip(&seen).any(|(x, n)| x >= n) {
                return Err(Error::Malformed(format!("the case {case:?} does not fit what is seen")));
            }
            *different.entry(case).or_default() += 1.0;
        }
        self.planned(different.into_iter().map(|(c, n)| (c.clone(), n)).collect())
    }

    fn planned(&self, different: Vec<(Vec<usize>, f64)>) -> Result<Cases> {
        if different.is_empty() {
            return Err(Error::Malformed("there are no cases".into()));
        }
        let lengths: BTreeSet<usize> = different.iter().map(|(c, _)| c.len()).collect();
        let plans = self.plans(lengths)?;
        let total = different.iter().map(|(_, n)| n).sum();
        Ok(Cases { different, plans, total })
    }

    /// The average score, and how often each entry of each arrow is expected to have
    /// been used. The cases are shared out in fixed parts, so that the result does not
    /// depend on the number of processors.
    fn expect(&self, arrows: &Tables, cases: &Cases) -> (f64, Tables) {
        let empty = || arrows.iter().map(|a| vec![0.0; a.len()]).collect::<Tables>();
        let part = |part: &[(Vec<usize>, f64)]| {
            let (mut counts, mut room) = (empty(), Room::default());
            let log = part.iter().map(|(c, n)| n * cases.plans[&c.len()].run(arrows, c, Some((&mut counts, *n)), &mut room)).sum();
            (log, counts)
        };
        let size = cases.different.len().div_ceil(64).max(16);
        let parts: Vec<(f64, Tables)> = cases.different.par_chunks(size).map(part).collect();
        let (mut log, mut counts) = (0.0, empty());
        for (l, c) in parts {
            log += l;
            counts.iter_mut().flatten().zip(c.iter().flatten()).for_each(|(a, b)| *a += b);
        }
        (log / cases.total, counts)
    }

    fn average(&self, arrows: &Tables, cases: &Cases) -> f64 {
        let one = |room: &mut Room, (c, n): &(Vec<usize>, f64)| n * cases.plans[&c.len()].run(arrows, c, None, room);
        cases.different.par_iter().map_init(Room::default, one).collect::<Vec<f64>>().iter().sum::<f64>() / cases.total
    }

    /// The arrows of a model of this class, as decimals.
    fn arrows(&self, model: &Diagram) -> Result<Tables> {
        self.belongs(model)?;
        let decimals = |a: &Arrow| a.kernel().rows().iter().flatten().map(rat_f64).collect();
        Ok(model.variables.iter().map(|v| decimals(&v.arrow)).collect())
    }

    fn belongs(&self, model: &Diagram) -> Result<()> {
        let shape = &self.class.shape;
        let alike = model.variables.len() == shape.variables.len()
            && model.variables.iter().zip(&shape.variables).all(|(m, s)| m.space == s.space && m.causes == s.causes);
        let rows = |v: usize| model.variables[v].arrow.kernel().rows();
        if !alike || self.class.same.iter().enumerate().any(|(at, &first)| rows(at) != rows(first)) {
            return Err(Error::Malformed("the model is not one of this class".into()));
        }
        Ok(())
    }

    /// The natural logarithm of the chance that a model of this class gives to a case, on
    /// average: how well it fits. More is better. Divide it by `-ln 2` for bits, as
    /// [`crate::misfit`] uses, where less is better. On cases that it did not learn from, this
    /// tells how many hidden values are worth having. For counts, [`crate::unseen()`] with
    /// [`HiddenClass::predict`] leaves each draw out in turn. It is minus infinity if a case is
    /// impossible in the model.
    pub fn score(&self, model: &Diagram, cases: &[Vec<usize>]) -> Result<f64> {
        Ok(self.average(&self.arrows(model)?, &self.cases(cases)?))
    }

    /// [`HiddenClass::score`] on counts, which is faster if many cases are alike. They are
    /// draws from one population ([`Counts::drawn`]) of everything that is seen, in any
    /// order. Others that were counted with them are left out.
    pub fn score_counts(&self, model: &Diagram, counts: &Counts) -> Result<f64> {
        Ok(self.average(&self.arrows(model)?, &self.counted(counts)?))
    }

    fn counted(&self, counts: &Counts) -> Result<Cases> {
        let seen = self.class.shape.variables.iter().zip(&self.hidden).filter(|(_, h)| !**h);
        let cases = counts.cases(&seen.map(|(v, _)| &v.space).collect::<Vec<_>>())?;
        self.planned(cases.into_iter().map(|(c, n)| (c, n as f64)).collect())
    }

    /// Learn from cases, each listing the values of the seen variables as numbers from
    /// 0, in the order of [`HiddenClass::seen`]. A case may stop early.
    ///
    /// From each of `tries` random starts, it works out how often each arrow must have
    /// been used if the model were right, corrects the model to match, and repeats
    /// (expectation and maximisation). No round makes the fit worse. The best end is
    /// kept. The same `seed` gives the same answer.
    pub fn learn(&self, cases: &[Vec<usize>], tries: usize, seed: u64) -> Result<Learned> {
        self.learn_from(&self.cases(cases)?, tries, seed)
    }

    /// The best end of a climb from each of `tries` random starts, the rounds it took and
    /// whether it settled. `extra` is added to how often each entry was used.
    fn climb(&self, cases: &Cases, extra: f64, tries: usize, seed: u64) -> Result<(Tables, usize, bool)> {
        self.climb_until(cases, extra, tries, seed, 2_000)
    }

    /// Per-row log probabilities in input order, reusing one elimination plan per prefix length.
    pub fn log_probabilities(&self, model: &Diagram, rows: &[Vec<usize>]) -> Result<Vec<f64>> {
        let arrows = self.arrows(model)?;
        let seen: Vec<_> = self.class.shape.variables.iter().zip(&self.hidden)
            .filter(|(_, h)| !**h).map(|(v, _)| v.space.size()).collect();
        if rows.is_empty() || rows.iter().any(|r| r.len() > seen.len() || r.iter().zip(&seen).any(|(x, n)| x >= n)) {
            return Err(Error::Malformed("expected valid observations".into()));
        }
        // Score in input order. No pattern copies or grouping for one pass.
        let lengths: BTreeSet<_> = rows.iter().map(Vec::len).collect();
        let plans = self.plans(lengths)?;
        Ok(rows.par_iter().map_init(Room::default, |room, row| plans[&row.len()].run(&arrows, row, None, room)).collect())
    }

    /// Fit sparse observations with a half-count per entry and a per-start round limit.
    /// Returns the positive rounded diagram, rounds, convergence flag and maximum
    /// absolute change in any entry from the winning numerical parameters.
    pub fn learn_smoothed(&self, rows: &[Vec<usize>], tries: usize, seed: u64, limit: usize)
        -> Result<(Diagram, usize, bool, f64)>
    {
        if !(1..=2000).contains(&limit) || !(1..=64).contains(&tries) {
            return Err(Error::Malformed("expected 1–2000 rounds and 1–64 starts".into()));
        }
        let cases = self.cases(rows)?;
        let (tables, rounds, settled) = self.climb_until(&cases, 0.5, tries, seed, limit)?;
        self.export(tables, rounds, settled)
    }

    /// Half-count EM as in [`HiddenClass::learn_smoothed`], with complete observations
    /// and positive integer multiplicities summing to at most 2^53. Each pattern is
    /// contracted once per round. The optional previously fitted diagram seeds the first
    /// start with its positive mechanisms having identical named output and ordered parent
    /// spaces. New or incompatible mechanisms start randomly. Names must have consistent
    /// interpretation across fits. All posterior counts are recomputed globally.
    pub fn learn_weighted(&self, rows: &[Vec<usize>], weights: &[u64], tries: usize, seed: u64,
        limit: usize, warm: Option<&Diagram>) -> Result<(Diagram, usize, bool, f64)>
    {
        let variables = &self.class.shape.variables;
        let seen: Vec<_> = variables.iter().zip(&self.hidden).filter(|(_, h)| !**h).map(|(v, _)| v.space.size()).collect();
        if !(1..=2000).contains(&limit) || !(1..=64).contains(&tries) || weights.len() != rows.len()
            || weights.contains(&0) || weights.iter().fold(0u64, |a, &b| a.saturating_add(b)) > 1 << 53
        {
            return Err(Error::Malformed("invalid EM limits or multiplicities".into()));
        }
        let mut different = BTreeMap::new();
        for (row, &n) in rows.iter().zip(weights) {
            if row.len() != seen.len() || row.iter().zip(&seen).any(|(x, n)| x >= n) {
                return Err(Error::Malformed("expected complete observations".into()));
            }
            *different.entry(row).or_insert(0.0) += n as f64;
        }
        let cases = self.planned(different.into_iter().map(|(r, n)| (r.clone(), n)).collect())?;
        let (tables, rounds, settled) = self.optimize(&cases, 0.5, tries, seed, limit, warm)?;
        self.export(tables, rounds, settled)
    }

    fn export(&self, tables: Tables, rounds: usize, settled: bool) -> Result<(Diagram, usize, bool, f64)> {
        let model = self.rounded(&tables, 1)?;
        let exported = self.arrows(&model)?;
        let mut drift = 0.0_f64;
        for (i, &a) in self.class.same.iter().enumerate() {
            for (p, q) in tables[a].iter().zip(&exported[i]) {
                drift = drift.max((p - q).abs());
            }
        }
        Ok((model, rounds, settled, drift))
    }

    fn climb_until(&self, cases: &Cases, extra: f64, tries: usize, seed: u64, limit: usize) -> Result<(Tables, usize, bool)> {
        self.optimize(cases, extra, tries, seed, limit, None)
    }

    fn optimize(&self, cases: &Cases, extra: f64, tries: usize, seed: u64, limit: usize,
        warm: Option<&Diagram>) -> Result<(Tables, usize, bool)> {
        let g = &mut ChaCha8Rng::seed_from_u64(seed);
        let starts = (0..tries).map(|i| {
            let mut tables = self.start(g);
            if let Some(model) = warm.filter(|_| i == 0) {
                let old: BTreeMap<_, _> = model.variables.iter().map(|v| (v.space.name(), v)).collect();
                for (v, table) in self.class.shape.variables.iter().zip(&mut tables) {
                    if let Some(u) = old.get(&v.space.name()) {
                        if v.space == u.space && v.arrow.source() == u.arrow.source() {
                            let values: Vec<_> = u.arrow.kernel().rows().iter().flatten().map(rat_f64).collect();
                            if values.iter().all(|&x| x > 0.0 && x.is_finite()) {
                                *table = values;
                            }
                        }
                    }
                }
            }
            tables
        });
        let one = |mut arrows: Tables| {
            let mut before = f64::NEG_INFINITY;
            for round in 0..limit {
                let (score, counts) = self.expect(&arrows, cases);
                let score = score + self.favour(&arrows, extra) / cases.total;
                if score - before < 1e-10 {
                    return (score, arrows, round, true);
                }
                before = score;
                self.correct(&mut arrows, &counts, extra);
            }
            (self.average(&arrows, cases) + self.favour(&arrows, extra) / cases.total, arrows, limit, false)
        };
        let best = starts.map(one).reduce(|a, b| if b.0 > a.0 { b } else { a });
        let (_, arrows, rounds, settled) = best.ok_or_else(|| Error::Malformed("it needs at least one try".into()))?;
        Ok((arrows, rounds, settled))
    }

    /// What the extra uses add to the logarithm of the chance of all cases.
    fn favour(&self, arrows: &Tables, extra: f64) -> f64 {
        if extra == 0.0 {
            return 0.0;
        }
        let own = arrows.iter().enumerate().filter(|(at, _)| self.class.same[*at] == *at);
        extra * own.flat_map(|(_, a)| a).map(|x| x.ln()).sum::<f64>()
    }

    fn learn_from(&self, cases: &Cases, tries: usize, seed: u64) -> Result<Learned> {
        let (arrows, rounds, settled) = self.climb(cases, 0.0, tries, seed)?;
        // What has nearly vanished becomes 0, unless that rules out a case.
        let (mut model, mut score) = (Diagram::new(), f64::NEG_INFINITY);
        for least in [0, 1] {
            model = self.rounded(&arrows, least)?;
            score = self.average(&self.arrows(&model)?, cases);
            if score > f64::NEG_INFINITY {
                break;
            }
        }
        let mut lengths: BTreeMap<usize, f64> = BTreeMap::new();
        cases.different.iter().for_each(|(c, n)| *lengths.entry(c.len()).or_default() += n);
        let ceiling = cases.different.iter().map(|(c, n)| n * (n / lengths[&c.len()]).ln()).sum::<f64>() / cases.total;
        Ok(Learned { model, score, ceiling, rounds, settled })
    }

    /// A model learned from counts, as [`ModelClass::learn_counts`] does: `extra` is added to
    /// how often each entry of each arrow was used, so with more than 0 nothing is held to be
    /// impossible. The search is that of [`HiddenClass::learn`].
    pub fn learn_counts(&self, counts: &Counts, extra: &Rational, tries: usize, seed: u64) -> Result<Diagram> {
        if *extra < rat_zero() {
            return Err(Error::Malformed("the extra counts must not be negative".into()));
        }
        let cases = self.counted(counts)?;
        if *extra == rat_zero() {
            return Ok(self.learn_from(&cases, tries, seed)?.model);
        }
        self.rounded(&self.climb(&cases, rat_f64(extra), tries, seed)?.0, 1)
    }

    /// How far this class is from a distribution **at most**: a near model, found by the
    /// search of [`HiddenClass::learn`], and its exact distance. Variables that the class
    /// does not have are left out.
    ///
    /// The search can miss the nearest model, and nothing says how much nearer that is. So
    /// unlike [`ModelClass::gap`], a distance above 0 does not show that the class fails.
    /// It is not split into parts either, as some of the links go to what nobody sees.
    pub fn gap(&self, data: &Arrow, tries: usize, seed: u64) -> Result<AtMost> {
        data.measure()?; // a distribution, not an arrow from somewhere
        let picks: Vec<usize> = self.seen().iter().map(|n| data.target().factor(n)).collect::<Result<_>>()?;
        let data = Arrow::state(&data.target().pick(&picks), &share(data.at(0), data.target(), &picks))?;
        let space = data.target();
        for (k, v) in self.class.shape.variables.iter().zip(&self.hidden).filter(|(_, h)| !**h).map(|(v, _)| v).enumerate() {
            if space.only(k) != v.space {
                return Err(Error::Malformed(format!("`{}` has other values here", v.space.name())));
            }
        }
        let often = data.at(0).iter().enumerate().filter(|(_, p)| **p > rat_zero());
        let cases = self.planned(often.map(|(i, p)| (space.split(i), rat_f64(p))).collect())?;
        let Learned { model, settled, .. } = self.learn_from(&cases, tries, seed)?;
        let names = self.seen();
        let seen = model.joint(&names.iter().map(String::as_str).collect::<Vec<_>>())?;
        let bits = change(&seen, &data)?.bits();
        let bits = bits.ok_or_else(|| Error::Malformed("every model found rules out some of the data".into()))?;
        Ok(AtMost { model, bits, settled })
    }

    fn rows(&self, at: usize) -> usize {
        self.class.shape.variables[at].space.size()
    }

    fn start(&self, g: &mut ChaCha8Rng) -> Tables {
        let table = |(at, v): (usize, &crate::causal::Variable)| {
            let mut table: Vec<f64> = (0..v.arrow.source().size() * self.rows(at)).map(|_| g.random::<f64>() + 0.1).collect();
            for row in table.chunks_mut(self.rows(at)) {
                let total: f64 = row.iter().sum();
                row.iter_mut().for_each(|x| *x /= total);
            }
            table
        };
        self.class.shape.variables.iter().enumerate().map(table).collect()
    }

    /// Make each arrow match how often it was used, with `extra` uses of each entry. Rows
    /// never used stay as they are.
    fn correct(&self, arrows: &mut Tables, counts: &Tables, extra: f64) {
        for (at, (arrow, counts)) in arrows.iter_mut().zip(counts).enumerate() {
            for (row, counts) in arrow.chunks_mut(self.rows(at)).zip(counts.chunks(self.rows(at))) {
                let total = counts.iter().sum::<f64>() + extra * counts.len() as f64;
                if total > 0.0 {
                    row.iter_mut().zip(counts).for_each(|(r, c)| *r = (c + extra) / total);
                }
            }
        }
    }

    /// The model in fractions, with no share of a possible value below `least`
    /// millionths.
    fn rounded(&self, arrows: &Tables, least: i64) -> Result<Diagram> {
        self.class.make(|at| {
            let row = |row: &[f64]| millionths(row, least);
            Ok(arrows[self.class.same[at]].chunks(self.rows(at)).map(row).collect())
        })
    }

    /// Whether the chances of everything else settle what this hidden variable means.
    ///
    /// A second model is built by moving part of one hidden value into another, and
    /// correcting one variable that depends on it so that nothing else changes. It is
    /// tried where the hidden variable has one effect, or has no causes and two effects.
    ///
    /// There is a proof that no second model exists if everything seen depends on this
    /// variable alone, falls into three groups, and the groups tell the hidden values
    /// apart well enough (Kruskal). Everything else is `Unsettled`, most hidden Markov
    /// models among it.
    pub fn meaning(&self, model: &Diagram, name: &str) -> Result<Meaning> {
        self.belongs(model)?;
        let at = model.variables.iter().position(|v| v.space.name() == name);
        let at = at.filter(|&v| self.hidden[v]).ok_or_else(|| Error::Malformed(format!("`{name}` is not a hidden variable")))?;
        if let Some(twin) = self.twin(model, at)? {
            return Ok(Meaning::Twin(twin));
        }
        Ok(if self.pinned(model, at) { Meaning::Unique } else { Meaning::Unsettled })
    }

    fn twin(&self, model: &Diagram, at: usize) -> Result<Option<Diagram>> {
        let variables = &model.variables;
        let effects: Vec<usize> = (0..variables.len()).filter(|&v| variables[v].causes.contains(&at)).collect();
        // The variable to correct, and one that is made from the hidden one alone, whose
        // arrow changes along with the hidden shares.
        let ways: Vec<(Option<usize>, Option<usize>)> = match effects[..] {
            [] => vec![(None, None)],
            [y] => vec![(Some(y), None)],
            [x, y] if variables[at].causes.is_empty() => {
                let alone = |v: &(Option<usize>, Option<usize>)| variables[v.1.expect("set")].causes == [at];
                [(Some(y), Some(x)), (Some(x), Some(y))].into_iter().filter(alone).collect()
            }
            _ => vec![],
        };
        let own = |v: usize| self.class.same.iter().filter(|&&s| s == self.class.same[v]).count() == 1;
        let shares = model.joint(&[&variables[at].space.name()])?.at(0).to_vec();
        let k = shares.len();
        let mut best: Option<(Rational, Diagram)> = None;
        for (fixed, along) in ways {
            if ![Some(at), fixed, along].into_iter().flatten().all(own) {
                continue; // it would leave the class
            }
            for (i, j) in (0..k).flat_map(|i| (0..k).map(move |j| (i, j))).filter(|(i, j)| i != j) {
                if shares[i] == rat_zero() {
                    continue;
                }
                // Rows of the variable to correct, with the hidden one at i and at j.
                let pairs = fixed.map(|y| pairs(model, y, at, i, j)).unwrap_or_default();
                let rows = |v: usize| variables[v].arrow.kernel().rows();
                // the largest part of i that can be taken for j
                let mut part = if fixed.is_none() { rat_int(1) / rat_int(2) } else { rat_one() };
                for (a, b) in &pairs {
                    let y = rows(fixed.expect("it has pairs"));
                    let ratios = y[*a].iter().zip(&y[*b]).filter(|(_, q)| **q > rat_zero()).map(|(p, q)| p / q);
                    part = ratios.fold(part, |m, r| m.min(r));
                }
                if part == rat_zero() || part == rat_one() {
                    continue; // nothing can move, or i and j are the same anyway
                }
                let moved = &part * &shares[i];
                if best.as_ref().is_some_and(|(m, _)| *m >= moved) {
                    continue;
                }
                let left = rat_one() - &part;
                let twin = self.class.make(|v| {
                    let mut out = rows(v).to_vec();
                    if v == at {
                        for row in &mut out {
                            let gone = &row[i] * &part;
                            row[i] -= &gone;
                            row[j] += gone;
                        }
                    } else if Some(v) == fixed {
                        for (a, b) in &pairs {
                            out[*a] = rows(v)[*a].iter().zip(&rows(v)[*b]).map(|(p, q)| (p - &part * q) / &left).collect();
                        }
                    } else if Some(v) == along {
                        let total = &shares[j] + &moved;
                        out[j] = rows(v)[j].iter().zip(&rows(v)[i]).map(|(q, p)| (q * &shares[j] + p * &moved) / &total).collect();
                    }
                    Ok(out)
                })?;
                best = Some((moved, twin));
            }
        }
        Ok(best.map(|b| b.1))
    }

    /// Whether Kruskal's condition holds, so that the hidden shares and arrows are the
    /// only ones that give these chances.
    fn pinned(&self, model: &Diagram, at: usize) -> bool {
        let variables = &model.variables;
        let alone = |v: usize| v == at || (!self.hidden[v] && variables[v].causes == [at]);
        let k = variables[at].space.size();
        if !variables[at].causes.is_empty()
            || !(0..variables.len()).all(alone)
            || k > 8
            || variables[at].arrow.at(0).contains(&rat_zero())
        {
            return false;
        }
        let seen: Vec<usize> = (0..variables.len()).filter(|&v| v != at).collect();
        // every way to form three groups, or one if there are too many
        let ways = if seen.len() <= 6 { 3usize.pow(seen.len() as u32) } else { 1 };
        (0..ways).any(|way| {
            let group = |n: usize| if ways == 1 { n % 3 } else { way / 3usize.pow(n as u32) % 3 };
            let ranks = (0..3).map(|g| {
                let rows = (0..k).map(|h| {
                    let members = seen.iter().enumerate().filter(|(n, _)| group(*n) == g);
                    members.fold(vec![rat_one()], |row, (_, &v)| {
                        // enough of the table is enough for the proof
                        if row.len() * variables[v].space.size() > 256 {
                            return row;
                        }
                        row.iter().flat_map(|p| variables[v].arrow.at(h).iter().map(move |q| p * q)).collect()
                    })
                });
                spread(&rows.collect::<Vec<_>>())
            });
            ranks.sum::<usize>() >= 2 * k + 2
        })
    }
}

/// These shares in fractions of about a millionth, with none that is possible below
/// `least` millionths.
pub(crate) fn millionths(row: &[f64], least: i64) -> Vec<Rational> {
    let part = |&p: &f64| ((p * 1e6).round() as i64).max(if p > 0.0 { least } else { 0 });
    let parts: Vec<i64> = row.iter().map(part).collect();
    let total = rat_int(parts.iter().sum());
    parts.into_iter().map(|p| rat_int(p) / &total).collect()
}

/// The rows of the arrow to `y` in which the cause `at` is `i`, each with the row in
/// which it is `j` and all other causes are the same.
fn pairs(model: &Diagram, y: usize, at: usize, i: usize, j: usize) -> Vec<(usize, usize)> {
    let v = &model.variables[y];
    let place = v.causes.iter().position(|&c| c == at).expect("a cause");
    let by: usize = v.causes[place + 1..].iter().map(|&c| model.variables[c].space.size()).product();
    let size = model.variables[at].space.size();
    let rows = 0..v.arrow.source().size();
    rows.filter(|r| r / by % size == i).map(|r| (r, r - i * by + j * by)).collect()
}

/// The largest number such that any so many of these rows are independent.
fn spread(rows: &[Vec<Rational>]) -> usize {
    let independent = |subset: u32| {
        let mut chosen: Vec<Vec<Rational>> =
            (0..rows.len()).filter(|i| subset >> i & 1 == 1).map(|i| rows[i].clone()).collect();
        for i in 0..chosen.len() {
            let Some(pivot) = chosen[i].iter().position(|x| *x != rat_zero()) else { return false };
            let row = chosen[i].clone();
            for other in &mut chosen[i + 1..] {
                let factor = &other[pivot] / &row[pivot];
                other.iter_mut().zip(&row).for_each(|(o, r)| *o -= &factor * r);
            }
        }
        true
    };
    let all = |n: usize| (0..1u32 << rows.len()).filter(|s| s.count_ones() as usize == n).all(independent);
    (1..=rows.len()).take_while(|&n| all(n)).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};

    fn split(p: Rational) -> Vec<Rational> {
        vec![p.clone(), rat_one() - p]
    }

    fn two(name: &str) -> Space {
        Space::numbered(name, 2).unwrap()
    }

    #[test]
    fn sparse_multiplicity_and_budget() {
        let class = HiddenClass::mixture(&two("h"), &[two("a"), two("b")]).unwrap();
        let data = [vec![0, 1], vec![1, 1], vec![0, 0]];
        let expanded = [data[0].clone(), data[0].clone(), data[1].clone(), data[2].clone()];
        let weighted = class.learn_weighted(&data, &[2, 1, 1], 1, 123, 5, None).unwrap();
        assert_eq!(weighted, class.learn_smoothed(&expanded, 1, 123, 5).unwrap());
        let full = ModelClass::new().with(&two("a"), &[]).unwrap().with(&two("b"), &["a"]).unwrap();
        assert_eq!(full.learn_weighted(&data, &[2, 1, 1], &rat_one()).unwrap(), full.learn(&expanded, &rat_one()).unwrap());
        for weights in [vec![1, 2], vec![1, 0, 1], vec![u64::MAX, 1, 1]] {
            assert!(class.learn_weighted(&data, &weights, 1, 123, 5, None).is_err());
            assert!(full.learn_weighted(&data, &weights, &rat_one()).is_err());
        }
        assert!(class.limited_plan(2, &mut 2).is_err());
        assert!(class.limited_plan(2, &mut 7).is_err());
    }

    #[test]
    fn distant_posterior_changes_after_local_edit() {
        let law = [split(r(9, 10)), split(r(1, 10))];
        let mut d = Diagram::new().with(&two("h"), &[], &[split(r(1, 2))]).unwrap();
        d.push(&two("k"), &["h"], &law).unwrap();
        d.push(&two("a"), &["h"], &law).unwrap();
        d.push(&two("b"), &["k"], &law).unwrap();
        let class = ModelClass::of(&d).unwrap().hide(&["h", "k"]).unwrap();
        let rows = [vec![0, 0]];
        let cases = class.cases(&rows).unwrap();
        let expected = |model: &Diagram| {
            let mut params = class.arrows(model).unwrap();
            let (_, counts) = class.expect(&params, &cases);
            let posterior = model.given(&[("a", "0"), ("b", "0")], &["h"]).unwrap();
            assert!((counts[0][0] - rat_f64(&posterior.at(0)[0])).abs() < 1e-12);
            class.correct(&mut params, &counts, 0.5);
            let model_after = class.learn_weighted(&rows, &[1], 1, 1, 1, Some(model)).unwrap().0;
            assert_eq!(class.rounded(&params, 1).unwrap(), model_after);
            counts[0][0]
        };
        let edited = d.replace("b", &["k"], &[law[1].clone(), law[0].clone()]).unwrap();
        assert!((expected(&d) - expected(&edited)).abs() > 0.1);
    }

    #[test]
    fn star_avoids_underflow_and_expansion() {
        let width = 1024;
        let mut shape = ModelClass::new().with(&two("h"), &[]).unwrap();
        for i in 0..width {
            shape.push(&two(&format!("x{i}")), &["h"]).unwrap();
        }
        let class = shape.hide(&["h"]).unwrap();
        let rows = [vec![0; width]];
        let model = shape.make(|i| Ok(if i == 0 { vec![split(r(1, 2))] } else { vec![split(r(1, 4)); 2] })).unwrap();
        let expected = (0.25f64).ln() * width as f64;
        let logs = class.log_probabilities(&model, &rows).unwrap();
        assert!((logs[0] - expected).abs() < 1e-9);
        let learned = class.learn_weighted(&rows, &[1_000_000], 1, 777, 1, Some(&model)).unwrap().0;
        assert_eq!(learned.mechanism("h").unwrap().at(0), split(r(1, 2)));
        assert!(learned.mechanism("x0").unwrap().at(0)[0] > r(999, 1000));
    }

    /// Counts say the same as the cases one by one, bit for bit, also when other variables
    /// were counted with them and the order is different.
    #[test]
    fn counts_and_single_cases_agree() {
        let g = &mut rng(111);
        for _ in 0..20 {
            let (hidden, model) = some(g);
            let spaces: Vec<Space> = hidden.class.shape.variables.iter().map(|v| v.space.clone()).collect();
            let cases: Vec<Vec<usize>> =
                (0..200).map(|_| spaces.iter().map(|s| g.random_range(0..s.size())).collect()).collect();
            // counted backwards, with one more variable in front
            let target = spaces.iter().rev().fold(two("more"), |all, s| all.times(s));
            let mut often = vec![0; target.size()];
            for case in &cases {
                let at = case.iter().zip(&spaces).rev().fold(g.random_range(0..2), |k, (x, s)| k * s.size() + x);
                often[at] += 1;
            }
            let counts = Counts::drawn(&target, &often).unwrap();
            let class = hidden.class();
            assert_eq!(class.learn(&cases, &r(1, 3)).unwrap(), class.learn_counts(&counts, &r(1, 3)).unwrap());
            let seen: Vec<Vec<usize>> = cases
                .iter()
                .map(|c| c.iter().zip(&hidden.hidden).filter(|(_, h)| !**h).map(|(x, _)| *x).collect())
                .collect();
            assert_eq!(hidden.score(&model, &seen).unwrap(), hidden.score_counts(&model, &counts).unwrap());
        }
        let class = ModelClass::new().with(&two("a"), &[]).unwrap();
        let bad = |space: Space, counts: &[u64]| {
            let counts = Counts::drawn(&space, counts).unwrap();
            let model = class.learn(&[vec![0]], &rat_one()).unwrap();
            (class.learn_counts(&counts, &rat_one()).is_err(), class.hide(&[]).unwrap().score_counts(&model, &counts).is_err())
        };
        assert_eq!(bad(two("b"), &[1, 1]), (true, true)); // not counted
        assert_eq!(bad(Space::new("a", &["no", "yes"]).unwrap(), &[1, 1]), (true, true)); // other values
        assert_eq!(bad(two("a"), &[0, 0]), (false, true)); // nothing seen: only the extra counts are left
        let apart = Counts::new(&two("from"), &two("a"), &[vec![1, 1], vec![1, 1]]).unwrap();
        assert!(class.learn_counts(&apart, &rat_one()).is_err()); // two populations
    }

    /// A random class on six variables, some hidden and some with the same arrow, and a
    /// model of it.
    fn some(g: &mut ChaCha8Rng) -> (HiddenClass, Diagram) {
        let names = ["a", "b", "c", "d", "e", "f"];
        let mut class = ModelClass::new();
        for at in 0..6 {
            let causes: Vec<&str> = names[..at].iter().copied().filter(|_| g.random_range(0..5) < 2).collect();
            let space = Space::numbered(names[at], 2 + at % 2).unwrap();
            let like = names[..at].iter().find(|l| class.with_same(&space, &causes, l).is_ok());
            class = match like {
                Some(like) => class.with_same(&space, &causes, like).unwrap(),
                None => class.with(&space, &causes).unwrap(),
            };
        }
        let hidden: Vec<&str> = names.into_iter().filter(|_| g.random_range(0..5) < 2).collect();
        let class = class.hide(&hidden).unwrap();
        let model = class.rounded(&class.start(g), 0).unwrap();
        (class, model)
    }

    /// Both by their definitions, from the chances of everything at once.
    #[test]
    fn scores_and_expected_uses_are_right() {
        let g = &mut rng(40);
        for _ in 0..60 {
            let (class, model) = some(g);
            let seen = class.seen();
            let sizes: Vec<usize> = class.class.shape.variables.iter().map(|v| v.space.size()).collect();
            let shown: Vec<usize> = (0..6).filter(|&v| !class.hidden[v]).collect();
            let length = g.random_range(0..=seen.len());
            let case: Vec<usize> = shown[..length].iter().map(|&v| g.random_range(0..sizes[v])).collect();
            let arrows = class.arrows(&model).unwrap();
            let mut counts: Tables = arrows.iter().map(|a| vec![0.0; a.len()]).collect();
            let plan = class.plan(length).unwrap();
            let log = plan.run(&arrows, &case, Some((&mut counts, 1.0)), &mut Room::default());
            assert_eq!(log, plan.run(&arrows, &case, None, &mut Room::default()));

            let known: Vec<(String, String)> =
                case.iter().zip(&seen).map(|(x, n)| (n.clone(), x.to_string())).collect();
            let known: Vec<(&str, &str)> = known.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
            let names: Vec<&str> = known.iter().map(|k| k.0).collect();
            let joint = model.joint(&names).unwrap();
            let at = case.iter().zip(&shown).fold(0, |k, (x, &v)| k * sizes[v] + x);
            assert!((log - rat_f64(&joint.at(0)[at]).ln()).abs() < 1e-9);

            // go through every combination of all six variables
            let causes = class.class.causes();
            let mut needed: BTreeSet<usize> = shown[..length].iter().copied().collect();
            for v in (0..6).rev() {
                if needed.contains(&v) {
                    needed.extend(&class.class.shape.variables[v].causes);
                }
            }
            let all: Vec<&str> = causes.iter().map(|c| c.0.as_str()).collect();
            let whole = model.joint(&all).unwrap();
            let mut want: Tables = arrows.iter().map(|a| vec![0.0; a.len()]).collect();
            for (i, p) in whole.at(0).iter().enumerate() {
                let x = whole.target().split(i);
                if shown[..length].iter().zip(&case).all(|(&v, c)| x[v] == *c) {
                    for &v in &needed {
                        let of = &class.class.shape.variables[v].causes;
                        let cell = of.iter().chain([&v]).fold(0, |k, &u| k * sizes[u] + x[u]);
                        want[class.class.same[v]][cell] += rat_f64(&(p / &joint.at(0)[at]));
                    }
                }
            }
            for (c, w) in counts.iter().flatten().zip(want.iter().flatten()) {
                assert!((c - w).abs() < 1e-9, "{c} and {w}");
            }
        }
    }

    #[test]
    fn no_round_makes_the_fit_worse_and_none_passes_the_ceiling() {
        let g = &mut rng(41);
        for _ in 0..30 {
            let (class, _) = some(g);
            let sizes: Vec<usize> =
                (0..6).filter(|&v| !class.hidden[v]).map(|v| class.class.shape.variables[v].space.size()).collect();
            let cases: Vec<Vec<usize>> = (0..50)
                .map(|_| {
                    let n = g.random_range(0..=sizes.len());
                    sizes[..n].iter().map(|&s| g.random_range(0..s)).collect()
                })
                .collect();
            let listed = class.cases(&cases).unwrap();
            let mut arrows = class.start(g);
            let mut before = f64::NEG_INFINITY;
            for _ in 0..30 {
                let (score, counts) = class.expect(&arrows, &listed);
                assert!(score >= before - 1e-12, "{before} then {score}");
                before = score;
                class.correct(&mut arrows, &counts, 0.0);
            }
            let learned = class.learn(&cases, 2, 1).unwrap();
            assert!(learned.score <= learned.ceiling + 1e-12);
            assert!((learned.score - class.score(&learned.model, &cases).unwrap()).abs() < 1e-12);
            assert_eq!(learned.model, class.learn(&cases, 2, 1).unwrap().model);
        }
    }

    /// With nothing hidden, one round is the exact answer.
    #[test]
    fn with_nothing_hidden_it_learns_what_the_class_learns() {
        let class = ModelClass::chain(&two("s"), 4).unwrap();
        let cases = [vec![0, 0, 0, 1], vec![0, 1, 0], vec![1, 0, 0], vec![0]];
        let exact = class.learn(&cases, &rat_zero()).unwrap();
        let found = class.hide(&[]).unwrap().learn(&cases, 1, 0).unwrap().model;
        for (x, y) in exact.variables.iter().zip(&found.variables) {
            for (x, y) in x.arrow.kernel().rows().iter().flatten().zip(y.arrow.kernel().rows().iter().flatten()) {
                assert!((rat_f64(x) - rat_f64(y)).abs() < 2e-6);
            }
        }
    }

    /// Cases in exactly the proportions of the model.
    fn exactly(model: &Diagram, seen: &[&str], n: i64) -> Vec<Vec<usize>> {
        let joint = model.joint(seen).unwrap();
        let times = |p: &Rational| usize::try_from((p * rat_int(n)).to_integer()).unwrap();
        (0..joint.target().size()).flat_map(|i| vec![joint.target().split(i); times(&joint.at(0)[i])]).collect()
    }

    fn groups() -> Diagram {
        let with = |d: Diagram, name, p, q| d.with(&two(name), &["g"], &[split(p), split(q)]).unwrap();
        let d = Diagram::new().with(&two("g"), &[], &[split(r(3, 10))]).unwrap();
        with(with(with(d, "a", r(9, 10), r(1, 5)), "b", r(4, 5), r(1, 10)), "c", r(7, 10), r(3, 10))
    }

    #[test]
    fn hidden_groups_are_found_when_the_data_pin_them_down() {
        let truth = groups();
        let class = HiddenClass::mixture(&two("g"), &[two("a"), two("b"), two("c")]).unwrap();
        assert_eq!(class.meaning(&truth, "g").unwrap(), Meaning::Unique);
        let cases = exactly(&truth, &["a", "b", "c"], 10_000);
        assert_eq!(cases.len(), 10_000);
        let learned = class.learn(&cases, 3, 5).unwrap();
        assert!(learned.settled && learned.ceiling - learned.score < 1e-6);
        // the same groups, whatever they are called
        let share = rat_f64(&learned.model.joint(&["g"]).unwrap().at(0)[0]);
        let same = if share < 0.5 { [0, 1] } else { [1, 0] };
        for (v, w) in truth.variables.iter().zip(&learned.model.variables).skip(1) {
            for (h, &k) in same.iter().enumerate() {
                assert!((rat_f64(&v.arrow.at(h)[0]) - rat_f64(&w.arrow.at(k)[0])).abs() < 0.01);
            }
        }
    }

    /// Twins agree on everything but the hidden variable, exactly, and differ in it.
    #[test]
    fn a_twin_gives_the_same_chances_to_everything_seen() {
        let g = &mut rng(42);
        let (mut twins, mut open) = (0, 0);
        for _ in 0..150 {
            let (class, model) = some(g);
            let names: Vec<String> = class.class.causes().into_iter().map(|c| c.0).collect();
            for (at, name) in names.iter().enumerate().filter(|(at, _)| class.hidden[*at]) {
                let Meaning::Twin(twin) = class.meaning(&model, name).unwrap() else {
                    open += 1;
                    continue;
                };
                class.belongs(&twin).unwrap();
                let others: Vec<&str> = names.iter().filter(|n| *n != name).map(String::as_str).collect();
                assert_eq!(model.joint(&others).unwrap(), twin.joint(&others).unwrap());
                // not a renaming: the shares themselves differ, in any order
                let shares = |d: &Diagram| {
                    let mut rows = d.variables[at].arrow.kernel().rows().to_vec();
                    rows.iter_mut().for_each(|r| r.sort());
                    let effects = d.variables.iter().filter(|v| v.causes.contains(&at));
                    let mut all: Vec<_> = effects.flat_map(|v| v.arrow.kernel().rows().to_vec()).collect();
                    all.sort();
                    (rows, all)
                };
                assert_ne!(shares(&model), shares(&twin));
                twins += 1;
            }
        }
        assert!(twins > 50 && open > 50, "{twins} twins, {open} open");
    }

    #[test]
    fn two_views_leave_the_groups_open_and_three_equal_ones_do_too() {
        let class = HiddenClass::mixture(&two("g"), &[two("a"), two("b")]).unwrap();
        let d = groups();
        let model = Diagram { variables: d.variables[..3].to_vec() };
        assert!(matches!(class.meaning(&model, "g").unwrap(), Meaning::Twin(_)));
        assert!(class.meaning(&model, "a").is_err() && class.meaning(&d, "g").is_err());
        // the third view does not depend on the group, so it is no help
        let class = HiddenClass::mixture(&two("g"), &[two("a"), two("b"), two("c")]).unwrap();
        let blind = d.replace("c", &["g"], &[split(r(1, 2)), split(r(1, 2))]).unwrap();
        assert_eq!(class.meaning(&blind, "g").unwrap(), Meaning::Unsettled);
        assert_eq!(spread(&[vec![r(1, 1), r(0, 1)], vec![r(0, 1), r(1, 1)], vec![r(1, 2), r(1, 2)]]), 2);
        assert_eq!(spread(&[vec![r(1, 2), r(1, 2)], vec![r(1, 2), r(1, 2)]]), 1);
    }

    /// Two dice, one loaded, changed now and then behind the player's back.
    #[test]
    fn hidden_states_are_learned_and_read_back() {
        let (die, roll) = (two("die"), Space::numbered("roll", 6).unwrap());
        let class = HiddenClass::markov(&die, &roll, 200).unwrap();
        assert_eq!(class.class.parameters(), 1 + 2 + 2 * 5);
        let g = &mut rng(43);
        let (mut cases, mut truth) = (vec![], vec![]);
        for _ in 0..60 {
            let mut state = 0;
            let (mut case, mut states) = (vec![], vec![]);
            for _ in 0..200 {
                state = if g.random_range(0..20) == 0 { 1 - state } else { state };
                let six = state == 1 && g.random_range(0..10) < 7;
                case.push(if six { 5 } else { g.random_range(0..6) });
                states.push(state);
            }
            cases.push(case);
            truth.push(states);
        }
        let learned = class.learn(&cases, 2, 3).unwrap();
        assert!(learned.score.is_finite());
        let six = |k: usize| rat_f64(&learned.model.variables[1].arrow.at(k)[5]);
        let loaded = if six(0) > six(1) { 0 } else { 1 };
        assert!((six(loaded) - 0.75).abs() < 0.05 && (six(1 - loaded) - 1.0 / 6.0).abs() < 0.03);
        // read the states back from the first rolls of one game, in exact fractions
        let mut right = 0;
        for (case, states) in cases.iter().zip(&truth).take(3) {
            let seen: Vec<(String, String)> =
                case[..40].iter().enumerate().map(|(k, x)| (format!("roll {}", k + 1), x.to_string())).collect();
            let seen: Vec<(&str, &str)> = seen.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
            for k in (1..=40).step_by(4) {
                let guess = learned.model.given(&seen, &[&format!("die {k}")]).unwrap();
                right += ((guess.at(0)[loaded] > r(1, 2)) == (states[k - 1] == 1)) as i32;
            }
        }
        assert!(right >= 24, "{right} of 30");
        assert_eq!(class.meaning(&learned.model, "die 200").unwrap(), Meaning::Unsettled);
    }

    /// What is known exactly without anything hidden has to come out of the search too.
    #[test]
    fn with_nothing_to_hide_the_gap_and_the_unseen_are_those_of_the_class() {
        let g = &mut rng(71);
        let space = two("a").times(&two("b")).times(&two("c"));
        for round in 0..20 {
            let often: Vec<u64> = (0..8).map(|_| [0, 1, 3, 20][g.random_range(0..4)] + 1).collect();
            let counts = Counts::drawn(&space, &often).unwrap();
            let extra = Rational::new(1.into(), (1 + round % 3).into());
            let apart = ["a", "b", "c"].iter().fold(ModelClass::new(), |m, n| m.with(&two(n), &[]).unwrap());
            let chain = ModelClass::new().with(&two("a"), &[]).unwrap().with(&two("b"), &["a"]).unwrap().with(&two("c"), &["b"]).unwrap();
            for (hidden, class) in [(apart.hide(&[]).unwrap(), &apart), (chain.hide(&[]).unwrap(), &chain)] {
                let unseen = crate::unseen(|c| hidden.predict(c, &extra, 1, 1), &counts).unwrap().value();
                // the model is rounded to millionths
                assert!((unseen - class.unseen(&counts, &extra).unwrap().value()).abs() < 1e-5);
                let data = counts.frequencies().unwrap();
                let (near, best) = (hidden.gap(&data, 1, 1).unwrap(), class.gap(&data).unwrap().total());
                // only rounded to millionths
                assert!((-1e-15..1e-9).contains(&(near.bits.value() - best.value())), "{} {best}", near.bits);
            }
        }
    }

    #[test]
    fn a_hidden_gap_is_the_distance_of_its_model() {
        let truth = groups();
        let seen = ["a", "b", "c"];
        let signs: Vec<Space> = truth.variables[1..].iter().map(|v| v.space.clone()).collect();
        let class = HiddenClass::mixture(&truth.variables[0].space, &signs).unwrap();
        let near = class.gap(&truth.joint(&seen).unwrap(), 5, 1).unwrap();
        assert!(near.settled && near.bits.value() < 1e-6, "{}", near.bits);

        // three signs that agree in an odd way, which two groups cannot say
        let odd = [4, 0, 0, 4, 0, 4, 4, 0].map(|n| Rational::new(n.into(), 16.into()));
        let odd = Arrow::state(truth.joint(&seen).unwrap().target(), &odd).unwrap();
        let near = class.gap(&odd, 5, 1).unwrap();
        assert!(near.bits.value() > 0.1);
        let cases: Vec<Vec<usize>> = [0, 3, 5, 6].iter().map(|&i| odd.target().split(i)).collect();
        let learned = class.learn(&cases, 5, 1).unwrap();
        assert!((near.bits.value() - (learned.ceiling - learned.score) / std::f64::consts::LN_2).abs() < 1e-9);
        assert_eq!(change(&near.model.joint(&seen).unwrap(), &odd).unwrap().bits(), Some(near.bits));
    }

    #[test]
    fn extra_uses_never_make_a_round_worse() {
        let g = &mut rng(72);
        for _ in 0..20 {
            let (class, model) = some(g);
            let names = class.seen();
            let length = names.len();
            let cases: Vec<Vec<usize>> = (0..30)
                .map(|_| {
                    let sizes = model.variables.iter().filter(|v| names.contains(&v.space.name())).map(|v| v.space.size());
                    sizes.map(|n| g.random_range(0..n)).take(length).collect()
                })
                .collect();
            let cases = class.cases(&cases).unwrap();
            let mut arrows = class.start(g);
            let mut before = f64::NEG_INFINITY;
            for _ in 0..30 {
                let (score, counts) = class.expect(&arrows, &cases);
                let score = score + class.favour(&arrows, 0.5) / cases.total;
                assert!(score > before - 1e-12, "{score} {before}");
                before = score;
                class.correct(&mut arrows, &counts, 0.5);
            }
        }
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let class = HiddenClass::mixture(&two("g"), &[two("a"), two("b")]).unwrap();
        assert!(class.learn(&[], 1, 0).is_err() && class.learn(&[vec![0, 0]], 0, 0).is_err());
        assert!(class.learn(&[vec![0, 2]], 1, 0).is_err() && class.learn(&[vec![0, 0, 0]], 1, 0).is_err());
        assert!(class.class.hide(&["z"]).is_err());
        assert!(class.score(&Diagram::new(), &[vec![0]]).is_err());
        assert_eq!(class.learn(&[vec![]], 1, 0).unwrap().score, 0.0);
        let half = Rational::new(1.into(), 2.into());
        let counts = |n| Counts::drawn(&two("a").times(&two("b")), &[n, 0, 0, 0]).unwrap();
        let unseen = |counts: &Counts, extra: &Rational, tries| crate::unseen(|c| class.predict(c, extra, tries, 0), counts);
        assert!(unseen(&counts(1), &half, 1).is_err());
        assert!(unseen(&counts(2), &half, 0).is_err() && unseen(&counts(2), &half, 1).is_ok());
        let data = counts(1).frequencies().unwrap();
        assert!(class.gap(&data, 0, 0).is_err() && class.gap(&Arrow::uniform(&two("a")).unwrap(), 1, 0).is_err());
        let other = Space::numbered("b", 3).unwrap();
        assert!(class.gap(&Arrow::uniform(&two("a").times(&other)).unwrap(), 1, 0).is_err());
    }
}
