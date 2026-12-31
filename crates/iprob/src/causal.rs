//! What would happen if: causal diagrams, adjustment, and effects that data can
//! only bound.
//!
//! A [`Diagram`] is a set of variables, each with an arrow that makes it from its
//! direct causes. Seeing a value keeps the diagram and conditions on it. Setting
//! a value replaces the arrow that made it, which is a different question with a
//! different answer. (For commutative diagrams, see [`crate::sketch`].)
//!
//! ```rust
//! use iprob::{Diagram, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let yes_no = |name| Space::new(name, &["yes", "no"]).unwrap();
//!
//! // Rain makes people carry umbrellas, and makes the street wet.
//! let day = Diagram::new()
//!     .with(&yes_no("rain"), &[], &[vec![r(1, 4), r(3, 4)]]).unwrap()
//!     .with(&yes_no("umbrella"), &["rain"], &[vec![r(1, 1), r(0, 1)], vec![r(0, 1), r(1, 1)]]).unwrap()
//!     .with(&yes_no("wet"), &["rain"], &[vec![r(1, 1), r(0, 1)], vec![r(0, 1), r(1, 1)]]).unwrap();
//!
//! let seen = day.conditional(&["umbrella"], &["wet"]).unwrap().arrow;
//! assert_eq!(seen.at(0)[0], r(1, 1)); // where there is an umbrella, it is wet
//! let made = day.set("umbrella", "yes").unwrap().joint(&["wet"]).unwrap();
//! assert_eq!(made.at(0)[0], r(1, 4)); // opening one does not wet the street
//! ```

use crate::arrow::{Inverse, MAX_ENTRIES};
use crate::bits::share;
use crate::counts::Interval;
use crate::eliminate::{eliminate, in_whole_numbers, relevant, Number, Table};
use crate::linear::{minimise, Solution};
use crate::{rat_int, rat_one, rat_zero, Arrow, Error, Rational, Result, Space};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Variable {
    pub(crate) space: Space,
    /// Direct causes, all earlier in the diagram.
    pub(crate) causes: Vec<usize>,
    /// From the product of the causes, in that order, to `space`.
    pub(crate) arrow: Arrow,
}

/// Variables, and the arrow that makes each one from its direct causes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Diagram {
    pub(crate) variables: Vec<Variable>,
}

impl Diagram {
    /// Stored local mechanism including unreachable parent rows.
    pub fn mechanism(&self, name: &str) -> Result<&Arrow> {
        Ok(&self.variables[self.find(name)?].arrow)
    }

    /// A diagram without variables.
    pub fn new() -> Self {
        Self::default()
    }

    /// The diagram with one more variable, named after its space. `rows` has one
    /// row per combination of values of the causes, the last varying fastest.
    pub fn with(&self, space: &Space, causes: &[&str], rows: &[Vec<Rational>]) -> Result<Self> {
        let mut out = self.clone();
        out.push(space, causes, rows)?;
        Ok(out)
    }

    /// Append as in [`Diagram::with`] without cloning the existing mechanisms.
    /// Invalid input leaves the diagram unchanged.
    pub fn push(&mut self, space: &Space, causes: &[&str], rows: &[Vec<Rational>]) -> Result<()> {
        if space.factors() != 1 {
            return Err(Error::Malformed(format!("a variable has one factor, unlike `{}`", space.name())));
        }
        if self.find(&space.name()).is_ok() {
            return Err(Error::Malformed(format!("there is a `{}` already", space.name())));
        }
        let variable = self.variable(space, causes, rows, self.variables.len())?;
        self.variables.push(variable);
        Ok(())
    }

    fn variable(&self, space: &Space, causes: &[&str], rows: &[Vec<Rational>], at: usize) -> Result<Variable> {
        let causes = self.distinct(causes)?;
        if let Some(&late) = causes.iter().find(|&&c| c >= at) {
            return Err(Error::Malformed(format!(
                "`{}` comes after `{}`, so it cannot be a cause of it",
                self.variables[late].space.name(),
                space.name()
            )));
        }
        let arrow = Arrow::new(&self.product(&causes), space, rows)?;
        Ok(Variable { space: space.clone(), causes, arrow })
    }

    fn find(&self, name: &str) -> Result<usize> {
        let found = self.variables.iter().position(|v| v.space.name() == name);
        found.ok_or_else(|| Error::Malformed(format!("there is no variable `{name}`")))
    }

    fn distinct(&self, names: &[&str]) -> Result<Vec<usize>> {
        let found: Vec<usize> = names.iter().map(|n| self.find(n)).collect::<Result<_>>()?;
        if found.iter().collect::<BTreeSet<_>>().len() != found.len() {
            return Err(Error::Malformed(format!("a variable is named twice: {}", names.join(", "))));
        }
        Ok(found)
    }

    fn product(&self, variables: &[usize]) -> Space {
        variables.iter().fold(Space::unit(), |s, &v| s.times(&self.variables[v].space))
    }

    /// Make a variable in another way: replace its arrow, and leave every other
    /// one as it is. The new causes must come before it in the diagram.
    pub fn replace(&self, name: &str, causes: &[&str], rows: &[Vec<Rational>]) -> Result<Self> {
        let at = self.find(name)?;
        let mut out = self.clone();
        out.variables[at] = self.variable(&self.variables[at].space, causes, rows, at)?;
        Ok(out)
    }

    /// Set a variable to one value, whatever its causes say: an intervention.
    pub fn set(&self, name: &str, value: &str) -> Result<Self> {
        let space = &self.variables[self.find(name)?].space;
        let value = space.point(value)?;
        let row = (0..space.size()).map(|i| rat_int((i == value) as i64)).collect();
        self.replace(name, &[], &[row])
    }

    /// The variables and their direct causes, in order.
    pub fn causes(&self) -> Vec<(String, Vec<String>)> {
        let name = |v: usize| self.variables[v].space.name();
        let causes = |v: &Variable| v.causes.iter().map(|&c| name(c)).collect();
        self.variables.iter().map(|v| (v.space.name(), causes(v))).collect()
    }

    /// The joint distribution of the named variables, in the order given. The
    /// others are summed out one at a time, so a large diagram is fine as long as
    /// it is loosely connected.
    pub fn joint(&self, names: &[&str]) -> Result<Arrow> {
        let keep = self.distinct(names)?;
        let tables = self.tables(&keep, &[]);
        let shares = match in_whole_numbers(&tables) {
            Some((tables, under)) => self.shares(tables, &keep, Some(under))?,
            None => self.shares(tables, &keep, Some(rat_one()))?,
        };
        Arrow::state(&self.product(&keep), &shares)
    }

    /// The distribution of `targets` when these variables were seen to have these
    /// values. Like [`Diagram::joint`], it suits large diagrams that are loosely
    /// connected, such as a long sequence. Parts that what was seen cuts off from the
    /// targets are left out, however tangled they are.
    pub fn given(&self, seen: &[(&str, &str)], targets: &[&str]) -> Result<Arrow> {
        let names: Vec<&str> = seen.iter().map(|s| s.0).chain(targets.iter().copied()).collect();
        let all = self.distinct(&names)?;
        let (known, keep) = all.split_at(seen.len());
        let value = |(&v, s): (&usize, &(&str, &str))| Ok((v, self.variables[v].space.point(s.1)?));
        let known: Vec<(usize, usize)> = known.iter().zip(seen).map(value).collect::<Result<_>>()?;
        let tables = relevant(self.tables(keep, &known), keep, |v| self.variables[v].space.size());
        let shares = match in_whole_numbers(&tables) {
            Some((tables, _)) => self.shares(tables, keep, None)?,
            None => self.shares(tables, keep, None)?,
        };
        Arrow::state(&self.product(keep), &shares)
    }

    /// The arrows that bear on `keep` and the `known` values, cut down to what agrees with
    /// those values.
    fn tables(&self, keep: &[usize], known: &[(usize, usize)]) -> Vec<Table<Rational>> {
        let value = |v: usize| known.iter().find(|k| k.0 == v).map(|k| k.1);
        let needed = self.ancestors(&keep.iter().copied().chain(known.iter().map(|k| k.0)).collect::<Vec<_>>());
        let table = |v: usize| {
            let rows = self.variables[v].arrow.kernel().rows();
            let (mut cells, mut over, mut by) = (vec![0], vec![], 1);
            for &u in self.variables[v].causes.iter().chain([&v]).rev() {
                let size = self.variables[u].space.size();
                match value(u) {
                    Some(x) => cells.iter_mut().for_each(|c| *c += x * by),
                    None => {
                        cells = (0..size).flat_map(|x| cells.iter().map(move |c| c + x * by)).collect();
                        over.insert(0, u);
                    }
                }
                by *= size;
            }
            let wide = rows[0].len();
            Table { over, values: cells.into_iter().map(|c| rows[c / wide][c % wide].clone()).collect() }
        };
        needed.into_iter().map(table).collect()
    }

    /// The chance of each combination of values of `keep`: what the tables give, divided
    /// by `under`, or by its sum if that is not given.
    fn shares<N: Number>(&self, tables: Vec<Table<N>>, keep: &[usize], under: Option<N>) -> Result<Vec<Rational>> {
        let found = eliminate(tables, keep, |v| self.variables[v].space.size())?;
        let total = under.unwrap_or_else(|| {
            let mut total = N::whole(0);
            found.iter().for_each(|x| total += x);
            total
        });
        if total == N::whole(0) {
            return Err(Error::Malformed("what was seen is impossible in this model".into()));
        }
        Ok(found.into_iter().map(|x| x.part(&total)).collect())
    }

    /// What is seen of `targets` where `known` has been seen: an arrow from the
    /// values of `known`. Values that cannot be seen are listed as impossible, and
    /// the arrow gives the overall distribution there.
    pub fn conditional(&self, known: &[&str], targets: &[&str]) -> Result<Inverse> {
        let joint = self.joint(&[known, targets].concat())?;
        let split = |names: &[&str]| self.distinct(names).map(|v| self.product(&v));
        conditional(joint.at(0), &split(known)?, &split(targets)?)
    }

    /// The variables from which some of these can be reached, and these.
    fn ancestors(&self, of: &[usize]) -> BTreeSet<usize> {
        let mut found: BTreeSet<usize> = of.iter().copied().collect();
        for v in (0..self.variables.len()).rev() {
            if found.contains(&v) {
                found.extend(&self.variables[v].causes);
            }
        }
        found
    }

    /// Whether the shape of the diagram alone makes `a` and `b` independent once
    /// `known` is seen (d-separation). If so they are independent whatever the
    /// numbers in the arrows.
    pub fn separated(&self, a: &str, b: &str, known: &[&str]) -> Result<bool> {
        let (a, b, known) = (self.find(a)?, self.find(b)?, self.distinct(known)?);
        if a == b || known.contains(&a) || known.contains(&b) {
            return Err(Error::Malformed("name different variables, none of them known".into()));
        }
        Ok(self.apart(a, b, &known, None))
    }

    /// Whether `known` separates `a` from `b`, ignoring the effects of `mute`.
    /// Among the ancestors of all of them, join each variable to its causes and
    /// the causes to each other; then every path must pass through `known`.
    fn apart(&self, a: usize, b: usize, known: &[usize], mute: Option<usize>) -> bool {
        let causes = |v: usize| -> Vec<usize> {
            self.variables[v].causes.iter().copied().filter(|&c| Some(c) != mute).collect()
        };
        let mut relevant: BTreeSet<usize> = known.iter().copied().chain([a, b]).collect();
        for v in (0..self.variables.len()).rev() {
            if relevant.contains(&v) {
                relevant.extend(causes(v));
            }
        }
        let groups: Vec<Vec<usize>> =
            relevant.iter().map(|&v| causes(v).into_iter().chain([v]).collect()).collect();
        let (mut seen, mut next) = (BTreeSet::from([a]), vec![a]);
        while let Some(v) = next.pop() {
            for &u in groups.iter().filter(|g| g.contains(&v)).flatten() {
                if !known.contains(&u) && seen.insert(u) {
                    next.push(u);
                }
            }
        }
        !seen.contains(&b)
    }

    /// Variables to adjust for so that data on them give the effect of
    /// `treatment` on `outcome`, chosen from those that are `observed`, with none
    /// to spare. Pass the result to [`adjust`].
    ///
    /// `None` means that no such set exists (the back-door criterion). The effect
    /// may still be found in another way, or be bounded with [`bounds`].
    pub fn adjustment(&self, treatment: &str, outcome: &str, observed: &[&str]) -> Result<Option<Vec<String>>> {
        let (x, y, observed) = (self.find(treatment)?, self.find(outcome)?, self.distinct(observed)?);
        if x == y {
            return Err(Error::Malformed("a variable has no effect on itself to find".into()));
        }
        let after = |v: usize| self.ancestors(&[v]).contains(&x);
        // If any set works, then so do all candidates among the ancestors.
        let candidates = self.ancestors(&[x, y]);
        let mut set: Vec<usize> =
            observed.into_iter().filter(|&v| candidates.contains(&v) && v != y && !after(v)).collect();
        if !self.apart(x, y, &set, Some(x)) {
            return Ok(None);
        }
        for v in set.clone() {
            let fewer: Vec<usize> = set.iter().copied().filter(|&u| u != v).collect();
            if self.apart(x, y, &fewer, Some(x)) {
                set = fewer;
            }
        }
        Ok(Some(set.into_iter().map(|v| self.variables[v].space.name()).collect()))
    }

    /// The diagram as plain text: each variable, its causes, and its table.
    pub fn describe(&self) -> String {
        self.variables.iter().map(|v| v.arrow.describe()).collect::<Vec<_>>().join("\n")
    }
}

/// The second half of a joint distribution given the first.
pub(crate) fn conditional(joint: &[Rational], known: &Space, target: &Space) -> Result<Inverse> {
    let mut overall = vec![rat_zero(); target.size()];
    for row in joint.chunks(target.size()) {
        overall.iter_mut().zip(row).for_each(|(o, p)| *o += p);
    }
    let mut impossible = vec![];
    let rows: Vec<Vec<Rational>> = joint
        .chunks(target.size())
        .enumerate()
        .map(|(k, row)| {
            let mass: Rational = row.iter().sum();
            if mass == rat_zero() {
                impossible.push(k);
                return overall.clone();
            }
            row.iter().map(|p| p / &mass).collect()
        })
        .collect();
    Ok(Inverse { arrow: Arrow::new(known, target, &rows)?, impossible })
}

/// The distribution of `outcome` if `treatment` were set to `value`, from data
/// alone: within each group of the variables `by`, look at those who had that
/// treatment, then weigh the groups by their size.
///
/// `observed` is a joint distribution of at least these variables. The answer is
/// the causal one if `by` came from [`Diagram::adjustment`] on the right diagram;
/// no data can check that part.
pub fn adjust(observed: &Arrow, treatment: &str, value: &str, outcome: &str, by: &[&str]) -> Result<Arrow> {
    let space = observed.target();
    let names: Vec<&str> = by.iter().copied().chain([treatment, outcome]).collect();
    let picks: Vec<usize> = names.iter().map(|n| space.factor(n)).collect::<Result<_>>()?;
    if picks.iter().collect::<BTreeSet<_>>().len() != picks.len() {
        return Err(Error::Malformed("the variables must be different ones".into()));
    }
    let (groups, treated, end) = (space.pick(&picks[..by.len()]), space.only(picks[by.len()]), space.only(picks[by.len() + 1]));
    let value = treated.point(value)?;
    observed.measure()?; // a distribution, not an arrow from somewhere
    let joint = share(observed.at(0), space, &picks);
    let mut out = vec![rat_zero(); end.size()];
    for (g, group) in joint.chunks(treated.size() * end.size()).enumerate() {
        let size: Rational = group.iter().sum();
        if size == rat_zero() {
            continue;
        }
        let row = &group[value * end.size()..(value + 1) * end.size()];
        let with: Rational = row.iter().sum();
        if with == rat_zero() {
            return Err(Error::Malformed(format!(
                "nobody in the group `{}` had `{treatment}` at `{}`, so the data say nothing about it",
                groups.label(g),
                treated.label(value)
            )));
        }
        out.iter_mut().zip(row).for_each(|(o, p)| *o += p * &size / &with);
    }
    Arrow::state(&end, &out)
}

/// What [`bounds`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Bounds {
    /// The effect lies between these, and nothing narrower follows from the data.
    /// The two models prove it: each gives exactly the data, and its own end of
    /// the range. They have an extra variable for everything that is unseen.
    Between {
        /// The smallest effect that fits the data.
        low: Rational,
        /// The largest.
        high: Rational,
        /// A model with the smallest effect.
        low_model: Diagram,
        /// A model with the largest.
        high_model: Diagram,
    },
    /// No model fits, so the instrument is not one: it must affect the outcome in
    /// some other way, or share a cause with it. In every model with a valid
    /// instrument the sum of `weights[instrument][seen] * data.at(instrument)[seen]`
    /// is at most 0, and here it is `excess`.
    Refuted {
        /// The combination of the data that gives it away.
        weights: Vec<Vec<Rational>>,
        /// Its value, more than 0.
        excess: Rational,
    },
}

/// The effects that fit the data when treatment and outcome may share unseen
/// causes, with or without an instrument (Balke and Pearl).
///
/// `data` is an arrow from the instrument to treatment and outcome together. An
/// instrument influences the treatment, has no other influence on the outcome, and
/// shares no causes with either; an assignment by lot is the usual one. Without
/// one, use a distribution, which is an arrow from the one-point space.
///
/// The effect is the sum of `effect[x][y]` times the chance of outcome `y` when
/// the treatment is set to `x`. For how much more likely outcome 0 is under
/// treatment 0 than under treatment 1, that is `[[1, 0], [-1, 0]]`.
pub fn bounds(data: &Arrow, effect: &[Vec<Rational>]) -> Result<Bounds> {
    let known = data.kernel().rows().concat();
    let limits: Vec<Interval> = known.into_iter().map(|p| Interval { low: p.clone(), high: p }).collect();
    respond(data.source(), data.target(), &limits, effect)
}

/// [`bounds`], where the chance of each thing seen, for each value of the
/// instrument, is only known to lie within limits.
pub(crate) fn respond(from: &Space, seen: &Space, limits: &[Interval], effect: &[Vec<Rational>]) -> Result<Bounds> {
    if from.factors() > 1 || seen.factors() != 2 {
        return Err(Error::Malformed(
            "the data must go from at most one instrument to one treatment and one outcome".into(),
        ));
    }
    let (treatment, outcome) = (seen.only(0), seen.only(1));
    let (zs, xs, ys) = (from.size(), treatment.size(), outcome.size());
    if effect.len() != xs {
        return Err(Error::SizeMismatch { got: effect.len(), want: xs });
    }
    if let Some(row) = effect.iter().find(|row| row.len() != ys) {
        return Err(Error::SizeMismatch { got: row.len(), want: ys });
    }
    // Whatever is unseen, it can only decide which treatment follows each value of
    // the instrument, and which outcome follows each treatment. So there are
    // finitely many types of people, and only their shares are unknown.
    let power = |n: usize, k: usize| u32::try_from(k).ok().and_then(|k| n.checked_pow(k));
    let types = power(xs, zs).zip(power(ys, xs)).and_then(|(a, b)| a.checked_mul(b));
    let cells = zs * xs * ys;
    let Some(types) = types.filter(|t| t.saturating_add(4 * cells).saturating_mul(2 * cells) <= 2 * MAX_ENTRIES) else {
        return Err(Error::Malformed("there are too many ways to respond to bound this effect".into()));
    };
    let digit = |i: usize, n: usize, k: usize| i / n.pow(k as u32) % n;
    let answers = power(ys, xs).expect("checked above");
    let takes = |t: usize, z: usize| digit(t / answers, xs, z);
    let ends = |t: usize, x: usize| digit(t % answers, ys, x);

    // One equation for each limit: the types that show up in this cell, with room
    // to spare below an upper limit or above a lower one.
    let mut rules: Vec<(Option<usize>, i64, &Rational)> = vec![];
    for (cell, Interval { low, high }) in limits.iter().enumerate() {
        if low == high {
            rules.push((Some(cell), 0, low));
            continue;
        }
        if *high < rat_one() {
            rules.push((Some(cell), 1, high));
        }
        if *low > rat_zero() {
            rules.push((Some(cell), -1, low));
        }
    }
    let one = rat_one();
    if limits.iter().any(|l| l.low != l.high) {
        rules.push((None, 0, &one)); // the shares add to 1
    }
    let spare: Vec<usize> = (0..rules.len()).filter(|&i| rules[i].1 != 0).collect();
    let a: Vec<Vec<Rational>> = rules
        .iter()
        .enumerate()
        .map(|(i, &(cell, room, _))| {
            let shows = |t: usize| {
                cell.is_none_or(|c| {
                    let (z, x, y) = (c / (xs * ys), c / ys % xs, c % ys);
                    takes(t, z) == x && ends(t, x) == y
                })
            };
            let types = (0..types).map(|t| rat_int(shows(t) as i64));
            types.chain(spare.iter().map(|&k| rat_int(if k == i { room } else { 0 }))).collect()
        })
        .collect();
    let b: Vec<Rational> = rules.iter().map(|r| r.2.clone()).collect();
    let gain: Vec<Rational> =
        (0..types).map(|t| (0..xs).map(|x| &effect[x][ends(t, x)]).sum()).collect();
    let model = |shares: &[Rational]| -> Result<(Rational, Diagram)> {
        let used: Vec<usize> = (0..types).filter(|&t| shares[t] > rat_zero()).collect();
        let value = used.iter().map(|&t| &shares[t] * &gain[t]).sum();
        let mut name = "unseen".to_string();
        while [from, &treatment, &outcome].iter().any(|s| s.name() == name) {
            name.push('\'');
        }
        let unseen = Space::numbered(&name, used.len())?;
        let sure = |n: usize, k: usize| (0..n).map(|i| rat_int((i == k) as i64)).collect::<Vec<_>>();
        let mut diagram = Diagram::new();
        let instrument = from.name();
        let mut before = vec![name.as_str()];
        if from.factors() == 1 {
            diagram = diagram.with(from, &[], &[Arrow::uniform(from)?.at(0).to_vec()])?;
            before.insert(0, &instrument);
        }
        let rows = |n: usize, size: usize, f: &dyn Fn(usize, usize) -> usize| -> Vec<Vec<Rational>> {
            (0..n).flat_map(|i| used.iter().map(move |&t| sure(size, f(t, i)))).collect()
        };
        let shares = used.iter().map(|&t| shares[t].clone()).collect();
        let diagram = diagram
            .with(&unseen, &[], &[shares])?
            .with(&treatment, &before, &rows(zs, xs, &takes))?
            .with(&outcome, &[&treatment.name(), &name], &rows(xs, ys, &ends))?;
        Ok((value, diagram))
    };
    let free = || spare.iter().map(|_| rat_zero());
    let gains: Vec<Rational> = gain.iter().cloned().chain(free()).collect();
    let costs: Vec<Rational> = gains.iter().map(|g| -g).collect();
    match (minimise(a.clone(), &b, &gains), minimise(a, &b, &costs)) {
        (Solution::Best { x: least, .. }, Solution::Best { x: most, .. }) => {
            let ((low, low_model), (high, high_model)) = (model(&least)?, model(&most)?);
            Ok(Bounds::Between { low, high, low_model, high_model })
        }
        (Solution::Impossible { multipliers }, _) | (_, Solution::Impossible { multipliers }) => {
            let excess = multipliers.iter().zip(&b).map(|(m, b)| m * b).sum();
            // Any chances within the limits give at least this much.
            let mut weights = vec![vec![rat_zero(); xs * ys]; zs];
            for (m, (cell, ..)) in multipliers.iter().zip(&rules) {
                match cell {
                    Some(c) => weights[c / (xs * ys)][c % (xs * ys)] += m,
                    None => weights[0].iter_mut().for_each(|w| *w += m),
                }
            }
            Ok(Bounds::Refuted { weights, excess })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    const NAMES: [&str; 6] = ["a", "b", "c", "d", "e", "f"];

    /// `n` variables with random causes and arrows without zeros.
    fn diagram(g: &mut ChaCha8Rng, n: usize) -> Diagram {
        let mut out = Diagram::new();
        for v in 0..n {
            let causes: Vec<&str> = NAMES[..v].iter().copied().filter(|_| g.random_range(0..5) < 2).collect();
            out = out.with(&Space::numbered(NAMES[v], 2).unwrap(), &causes, &rows(g, 1 << causes.len())).unwrap();
        }
        out
    }

    fn rows(g: &mut ChaCha8Rng, n: usize) -> Vec<Vec<Rational>> {
        (0..n).map(|_| g.random_range(1..30)).map(|k| vec![r(k, 30), r(30 - k, 30)]).collect()
    }

    /// The same shape with other numbers.
    fn renumbered(g: &mut ChaCha8Rng, d: &Diagram) -> Diagram {
        d.causes().iter().fold(d.clone(), |d, (name, causes)| {
            let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
            d.replace(name, &causes, &rows(g, 1 << causes.len())).unwrap()
        })
    }

    /// The joint distribution by its definition: multiply along every outcome.
    fn whole(d: &Diagram) -> Vec<Rational> {
        let n = d.variables.len();
        (0..1usize << n)
            .map(|i| {
                let bit = |v: usize| i >> (n - 1 - v) & 1;
                let factor = |(v, x): (usize, &Variable)| {
                    x.arrow.at(x.causes.iter().fold(0, |k, &c| k * 2 + bit(c)))[bit(v)].clone()
                };
                d.variables.iter().enumerate().map(factor).product()
            })
            .collect()
    }

    #[test]
    fn summing_out_step_by_step_gives_the_joint_distribution() {
        let g = &mut rng(9);
        for _ in 0..40 {
            let n = g.random_range(1..7);
            let d = diagram(g, n);
            let all = whole(&d);
            assert_eq!(d.joint(&NAMES[..n]).unwrap().at(0), all);
            // some of them, in another order
            let mut picks: Vec<usize> = (0..n).filter(|_| g.random()).collect();
            picks.reverse();
            let names: Vec<&str> = picks.iter().map(|&v| NAMES[v]).collect();
            let mut want = vec![rat_zero(); 1 << picks.len()];
            for (i, p) in all.iter().enumerate() {
                want[picks.iter().fold(0, |k, &v| k * 2 + (i >> (n - 1 - v) & 1))] += p;
            }
            assert_eq!(d.joint(&names).unwrap().at(0), want);
        }
    }

    #[test]
    fn what_is_seen_in_one_case_agrees_with_the_whole_arrow() {
        let g = &mut rng(14);
        for _ in 0..60 {
            let d = diagram(g, 6);
            let mut order: Vec<usize> = (0..6).collect();
            (0..6).for_each(|i| order.swap(i, g.random_range(i..6)));
            let names: Vec<&str> = order.iter().map(|&v| NAMES[v]).collect();
            let (seen, rest) = names.split_at(g.random_range(0..5));
            let targets = &rest[..g.random_range(1..=rest.len())];
            let arrow = d.conditional(seen, targets).unwrap().arrow;
            for i in 0..arrow.source().size() {
                let at: Vec<String> = arrow.source().split(i).iter().map(|x| x.to_string()).collect();
                let seen: Vec<(&str, &str)> = seen.iter().copied().zip(at.iter().map(String::as_str)).collect();
                assert_eq!(d.given(&seen, targets).unwrap().at(0), arrow.at(i));
            }
            assert!(d.given(&[(names[0], "0")], &[names[0]]).is_err());
        }
    }

    #[test]
    fn a_long_chain_needs_no_large_table() {
        let mut d = Diagram::new().with(&Space::numbered("0", 2).unwrap(), &[], &[vec![r(1, 1), r(0, 1)]]).unwrap();
        for k in 1..60 {
            let flip = [vec![r(2, 3), r(1, 3)], vec![r(1, 3), r(2, 3)]];
            d = d.with(&Space::numbered(&k.to_string(), 2).unwrap(), &[&(k - 1).to_string()], &flip).unwrap();
        }
        let three = |k: u32| Rational::from_integer(3.into()).pow(k as i32);
        let want = (rat_one() + rat_one() / three(59)) / rat_int(2);
        assert_eq!(d.joint(&["59"]).unwrap().at(0)[0], want);
        let names: Vec<String> = (0..60).map(|k| k.to_string()).collect();
        let all: Vec<&str> = names.iter().map(String::as_str).collect();
        assert!(d.joint(&all).unwrap_err().to_string().contains("the limit is"));
    }

    /// Any sizes, many zeros, and answers by adding up every outcome.
    #[test]
    fn leaving_parts_out_changes_no_answer_and_hides_nothing_impossible() {
        let g = &mut rng(15);
        let (mut answered, mut impossible, mut cut) = (0, 0, 0);
        for _ in 0..400 {
            let n = g.random_range(2..7);
            let mut d = Diagram::new();
            for name in &NAMES[..n] {
                let causes: Vec<&str> = d.variables.iter().map(|v| v.space.name()).filter(|_| g.random_range(0..5) < 2)
                    .map(|c| *NAMES.iter().find(|n| **n == c).unwrap()).collect();
                let space = Space::numbered(name, g.random_range(1..4)).unwrap();
                let source = d.product(&d.distinct(&causes).unwrap());
                let arrow = random(g, &source, &space);
                d = d.with(&space, &causes, arrow.kernel().rows()).unwrap();
            }
            let every = d.product(&(0..n).collect::<Vec<_>>());
            let mut order: Vec<usize> = (0..n).collect();
            (0..n).for_each(|i| order.swap(i, g.random_range(i..n)));
            let (known, rest) = order.split_at(g.random_range(1..n));
            let keep = &rest[..g.random_range(0..=rest.len())];
            let at: Vec<usize> = known.iter().map(|&v| g.random_range(0..d.variables[v].space.size())).collect();
            let mut want = vec![rat_zero(); d.product(keep).size()];
            for i in 0..every.size() {
                let x = every.split(i);
                if known.iter().zip(&at).any(|(&v, &a)| x[v] != a) {
                    continue;
                }
                let factor = |v: usize| {
                    let var = &d.variables[v];
                    let row = var.causes.iter().fold(0, |k, &c| k * d.variables[c].space.size() + x[c]);
                    var.arrow.at(row)[x[v]].clone()
                };
                let k = keep.iter().fold(0, |k, &v| k * d.variables[v].space.size() + x[v]);
                want[k] += (0..n).map(factor).product::<Rational>();
            }
            let total: Rational = want.iter().sum();
            let labels: Vec<String> = at.iter().map(|a| a.to_string()).collect();
            let seen: Vec<(&str, &str)> = known.iter().zip(&labels).map(|(&v, l)| (NAMES[v], l.as_str())).collect();
            let names: Vec<&str> = keep.iter().map(|&v| NAMES[v]).collect();
            let known: Vec<(usize, usize)> = known.iter().copied().zip(at).collect();
            let tables = d.tables(keep, &known);
            let size = |v: usize| d.variables[v].space.size();
            // both kinds of number, with nothing left out
            let (ints, under) = in_whole_numbers(&tables).unwrap();
            assert_eq!(d.shares(tables.clone(), keep, Some(rat_one())).unwrap(), want);
            assert_eq!(d.shares(ints, keep, Some(under)).unwrap(), want);
            cut += (relevant(tables.clone(), keep, size).len() < tables.len()) as usize;
            match d.given(&seen, &names) {
                Ok(found) => {
                    answered += 1;
                    assert_eq!(found.at(0), want.iter().map(|w| w / &total).collect::<Vec<_>>());
                }
                Err(_) => {
                    impossible += 1;
                    assert_eq!(total, rat_zero());
                }
            }
        }
        assert!(answered > 100 && impossible > 50 && cut > 50, "{answered} {impossible} {cut}");
    }

    /// A square of variables, each made from the one above and the one to the left.
    fn square(n: usize, first: [i64; 2]) -> Diagram {
        let two = |name: &str| Space::numbered(name, 2).unwrap();
        let mut d = Diagram::new();
        for (i, j) in (0..n * n).map(|k| (k / n, k % n)) {
            let mut causes = vec![];
            (i > 0).then(|| causes.push(format!("{} {j}", i - 1)));
            (j > 0).then(|| causes.push(format!("{i} {}", j - 1)));
            let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
            let rows: Vec<Vec<Rational>> = match causes.len() {
                0 => vec![vec![r(first[0], 7), r(first[1], 7)]],
                1 => vec![vec![r(1, 1), r(0, 1)], vec![r(2, 5), r(3, 5)]],
                _ => vec![vec![r(1, 1), r(0, 1)], vec![r(1, 3), r(2, 3)], vec![r(3, 4), r(1, 4)], vec![r(1, 2), r(1, 2)]],
            };
            d = d.with(&two(&format!("{i} {j}")), &causes, &rows).unwrap();
        }
        let last = format!("{} {}", n - 1, n - 1);
        let copy = [vec![r(1, 1), r(0, 1)], vec![r(0, 1), r(1, 1)]];
        d.with(&two("now"), &[&last], &copy).unwrap()
            .with(&two("next"), &["now"], &[vec![r(1, 4), r(3, 4)], vec![r(2, 9), r(7, 9)]]).unwrap()
    }

    #[test]
    fn a_tangled_past_does_not_matter_once_the_present_is_known() {
        let past = square(30, [3, 4]);
        assert!(past.joint(&["now"]).unwrap_err().to_string().contains("the limit is"));
        assert_eq!(past.given(&[("now", "1")], &["next"]).unwrap().at(0), [r(2, 9), r(7, 9)]);
        // if it starts at 0, all of it is 0, and a 1 now is impossible
        let still = square(6, [7, 0]);
        let error = still.given(&[("now", "1")], &["next"]).unwrap_err().to_string();
        assert!(error.contains("impossible"), "{error}");
        assert_eq!(still.given(&[("now", "0")], &["next"]).unwrap().at(0), [r(1, 4), r(3, 4)]);
    }

    /// Rows with large and unlike denominators, for which there are no whole numbers.
    #[test]
    fn awkward_fractions_give_the_same_answers() {
        let g = &mut rng(16);
        let mut d = Diagram::new().with(&Space::numbered("a", 40).unwrap(), &[], &[vec![r(1, 40); 40]]).unwrap();
        let mut row = || {
            let n = g.random_range(1_000_000_000_000i64..2_000_000_000_000);
            let k = g.random_range(1..n);
            vec![r(k, n), r(n - k, n)]
        };
        let (b, c): (Vec<_>, Vec<_>) = ((0..40).map(|_| row()).collect(), (0..2).map(|_| row()).collect());
        d = d.with(&Space::numbered("b", 2).unwrap(), &["a"], &b).unwrap();
        d = d.with(&Space::numbered("c", 2).unwrap(), &["b"], &c).unwrap();
        assert!(in_whole_numbers(&d.tables(&[2], &[])).is_none());
        let b0 = b.iter().map(|row| &row[0]).sum::<Rational>() / rat_int(40);
        let c0 = &b0 * &c[0][0] + (rat_one() - &b0) * &c[1][0];
        assert_eq!(d.joint(&["c"]).unwrap().at(0)[0], c0);
        assert_eq!(d.given(&[("c", "0")], &["b"]).unwrap().at(0)[0], &b0 * &c[0][0] / c0);
    }

    fn independent(d: &Diagram, a: &str, b: &str, known: &[&str]) -> bool {
        let given = |t: &[&str]| d.conditional(known, t).unwrap().arrow;
        let (both, a, b) = (given(&[a, b]), given(&[a]), given(&[b]));
        both == Arrow::copy(a.source()).unwrap().then(&a.beside(&b).unwrap()).unwrap()
    }

    #[test]
    fn separation_is_independence_for_every_choice_of_numbers() {
        let g = &mut rng(10);
        let (mut yes, mut no) = (0, 0);
        for _ in 0..150 {
            let d = diagram(g, 5);
            let (x, y) = (g.random_range(0..5), g.random_range(0..5));
            if x == y {
                continue;
            }
            let known: Vec<&str> = (0..5).filter(|&v| v != x && v != y && g.random()).map(|v| NAMES[v]).collect();
            let shaped = d.separated(NAMES[x], NAMES[y], &known).unwrap();
            let always = (0..4).all(|_| independent(&renumbered(g, &d), NAMES[x], NAMES[y], &known));
            assert_eq!(shaped, always, "{} and {} given {known:?} in {:?}", NAMES[x], NAMES[y], d.causes());
            if shaped { yes += 1 } else { no += 1 }
        }
        assert!(yes > 20 && no > 20, "{yes} separated, {no} not");
    }

    /// Adjusting must give what setting gives, using the data alone; and where no
    /// set is offered, no set of the observed variables may do so.
    #[test]
    fn adjustment_finds_the_effect_exactly_when_it_can() {
        let g = &mut rng(11);
        let (mut found, mut none, mut used) = (0, 0, 0);
        for _ in 0..200 {
            let d = diagram(g, 5);
            let (x, y) = (g.random_range(0..4), 4);
            let (tx, ty) = (NAMES[x], NAMES[y]);
            let observed: Vec<&str> = (0..4).filter(|&v| v != x && g.random()).map(|v| NAMES[v]).collect();
            let works = |g: &mut ChaCha8Rng, by: &[&str]| {
                (0..3).all(|_| {
                    let d = renumbered(g, &d);
                    let data = d.joint(&NAMES[..5]).unwrap();
                    let made = d.set(tx, "1").unwrap().joint(&[ty]).unwrap();
                    adjust(&data, tx, "1", ty, by).unwrap() == made
                })
            };
            match d.adjustment(tx, ty, &observed).unwrap() {
                Some(by) => {
                    let by: Vec<&str> = by.iter().map(String::as_str).collect();
                    assert!(by.iter().all(|v| observed.contains(v)));
                    assert!(works(g, &by), "{tx} on {ty} by {by:?} in {:?}", d.causes());
                    found += 1;
                    used += !by.is_empty() as i32;
                }
                None => {
                    for set in 0..1usize << observed.len() {
                        let by: Vec<&str> =
                            (0..observed.len()).filter(|k| set >> k & 1 == 1).map(|k| observed[k]).collect();
                        assert!(!works(g, &by), "{tx} on {ty} by {by:?} in {:?}", d.causes());
                    }
                    none += 1;
                }
            }
        }
        assert!(used > 20 && none > 20, "{found} found ({used} not empty), {none} not");
    }

    fn difference() -> Vec<Vec<Rational>> {
        vec![vec![r(0, 1), r(-1, 1)], vec![r(0, 1), r(1, 1)]]
    }

    /// The effect in a model, by setting the treatment.
    fn effect_in(d: &Diagram, weights: &[Vec<Rational>]) -> Rational {
        (0..weights.len())
            .map(|x| {
                let made = d.set("x", &x.to_string()).unwrap().joint(&["y"]).unwrap();
                made.at(0).iter().zip(&weights[x]).map(|(p, w)| p * w).sum::<Rational>()
            })
            .sum()
    }

    fn spaces(z: usize, x: usize, y: usize) -> (Space, Space, Space) {
        let s = |name, n| Space::numbered(name, n).unwrap();
        (s("z", z), s("x", x), s("y", y))
    }

    #[test]
    fn the_bounds_are_reached_by_models_that_fit_and_hold_the_truth() {
        let g = &mut rng(12);
        for round in 0..40 {
            let (z, x, y) = spaces(g.random_range(1..4), g.random_range(1..4), g.random_range(1..4));
            let u = Space::numbered("u", 3).unwrap();
            let z = if round % 4 == 0 { Space::unit() } else { z };
            // a true model, with an unseen common cause
            let (pu, px, py) = (random(g, &Space::unit(), &u), random(g, &z.times(&u), &x), random(g, &x.times(&u), &y));
            let mut truth = Diagram::new();
            let mut before = vec!["u"];
            if z.factors() == 1 {
                truth = truth.with(&z, &[], &[Arrow::uniform(&z).unwrap().at(0).to_vec()]).unwrap();
                before.insert(0, "z");
            }
            let truth = truth.with(&u, &[], pu.kernel().rows()).unwrap()
                .with(&x, &before, px.kernel().rows()).unwrap()
                .with(&y, &["x", "u"], py.kernel().rows()).unwrap();
            let known = &before[..before.len() - 1];
            let data = truth.conditional(known, &["x", "y"]).unwrap().arrow;
            let weights: Vec<Vec<Rational>> =
                (0..x.size()).map(|_| (0..y.size()).map(|_| r(g.random_range(-3..4), 1)).collect()).collect();
            let Bounds::Between { low, high, low_model, high_model } = bounds(&data, &weights).unwrap() else {
                panic!("a true model was refuted");
            };
            let real = effect_in(&truth, &weights);
            assert!(low <= real && real <= high, "{low} <= {real} <= {high}");
            for (end, model) in [(&low, &low_model), (&high, &high_model)] {
                assert_eq!(model.conditional(known, &["x", "y"]).unwrap().arrow, data);
                assert_eq!(&effect_in(model, &weights), end);
            }
        }
    }

    /// For two-valued variables the bounds have a known formula. Here `p(y, x, z)`
    /// is the chance of outcome y and treatment x when the instrument is z.
    #[test]
    fn two_valued_bounds_match_the_published_formula() {
        let g = &mut rng(13);
        let (z, x, y) = spaces(2, 2, 2);
        let (mut fits, mut refuted) = (0, 0);
        for _ in 0..200 {
            let data = random(g, &z, &x.times(&y));
            let p = |y: usize, x: usize, z: usize| data.at(z)[x * 2 + y].clone();
            // the instrumental inequality
            let valid = (0..2).all(|x| {
                (0..2).map(|y| p(y, x, 0).max(p(y, x, 1))).sum::<Rational>() <= rat_one()
            });
            match bounds(&data, &difference()).unwrap() {
                Bounds::Refuted { weights, excess } => {
                    assert!(!valid);
                    assert!(excess > rat_zero());
                    // no type of person can make the combination positive
                    for t in 0..16 {
                        let (takes, ends) = ([t & 1, t >> 1 & 1], [t >> 2 & 1, t >> 3 & 1]);
                        let sum: Rational = (0..2).map(|z| &weights[z][takes[z] * 2 + ends[takes[z]]]).sum();
                        assert!(sum <= rat_zero());
                    }
                    let sum: Rational = (0..2).flat_map(|z| (0..4).map(move |k| (z, k))).map(|(z, k)| &weights[z][k] * &data.at(z)[k]).sum();
                    assert_eq!(sum, excess);
                    refuted += 1;
                }
                Bounds::Between { low, high, .. } => {
                    assert!(valid);
                    let one = rat_one();
                    let lows = [
                        p(1, 1, 1) + p(0, 0, 0) - &one,
                        p(1, 1, 0) + p(0, 0, 1) - &one,
                        p(1, 1, 0) - p(1, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(1, 0, 0),
                        p(1, 1, 1) - p(1, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(1, 0, 1),
                        -p(0, 1, 1) - p(1, 0, 1),
                        -p(0, 1, 0) - p(1, 0, 0),
                        p(0, 0, 1) - p(0, 1, 1) - p(1, 0, 1) - p(0, 1, 0) - p(0, 0, 0),
                        p(0, 0, 0) - p(0, 1, 0) - p(1, 0, 0) - p(0, 1, 1) - p(0, 0, 1),
                    ];
                    let highs = [
                        &one - p(0, 1, 1) - p(1, 0, 0),
                        &one - p(0, 1, 0) - p(1, 0, 1),
                        p(0, 1, 1) + p(0, 0, 1) + p(1, 1, 0) + p(0, 0, 0) - p(0, 1, 0),
                        p(1, 1, 1) + p(0, 0, 1) + p(0, 1, 0) + p(0, 0, 0) - p(0, 1, 1),
                        p(1, 1, 1) + p(0, 0, 1),
                        p(1, 1, 0) + p(0, 0, 0),
                        p(1, 1, 1) + p(0, 0, 1) + p(1, 1, 0) + p(1, 0, 0) - p(1, 0, 1),
                        p(1, 1, 0) + p(0, 0, 0) + p(1, 1, 1) + p(1, 0, 1) - p(1, 0, 0),
                    ];
                    assert_eq!(low, lows.into_iter().max().unwrap());
                    assert_eq!(high, highs.into_iter().min().unwrap());
                    fits += 1;
                }
            }
        }
        assert!(fits > 40 && refuted > 10, "{fits} fit, {refuted} refuted");
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let two = |name| Space::numbered(name, 2).unwrap();
        let half = || vec![r(1, 2), r(1, 2)];
        let d = Diagram::new().with(&two("a"), &[], &[half()]).unwrap()
            .with(&two("b"), &["a"], &[half(), vec![r(0, 1), r(1, 1)]]).unwrap();
        assert!(d.with(&two("a"), &[], &[half()]).is_err());
        assert!(d.with(&two("c").times(&two("d")), &[], &[]).is_err());
        assert!(d.with(&two("c"), &["a", "a"], &vec![half(); 4]).is_err());
        assert!(d.with(&two("c"), &["b"], &[half()]).is_err());
        assert!(d.replace("a", &["b"], &[half(), half()]).unwrap_err().to_string().contains("comes after"));
        assert!(d.replace("a", &["a"], &[half(), half()]).is_err());
        assert!(d.set("a", "7").is_err() && d.set("q", "0").is_err());
        assert!(d.joint(&["a", "a"]).is_err());
        assert!(d.separated("a", "b", &["a"]).is_err() && d.adjustment("a", "a", &[]).is_err());
        // nobody with b = 0 has a = 1
        let data = d.joint(&["a", "b"]).unwrap();
        let why = adjust(&data, "b", "0", "a", &[]).map(|_| ());
        assert_eq!(why, Ok(()));
        let three = d.with(&two("c"), &["a", "b"], &vec![half(); 4]).unwrap().joint(&["a", "b", "c"]).unwrap();
        assert!(adjust(&three, "b", "0", "c", &["a"]).unwrap_err().to_string().contains("nobody"));
        assert!(adjust(&three, "b", "0", "b", &[]).is_err());
        assert!(bounds(&data, &[half()]).is_err() && bounds(&three, &[half(), half()]).is_err());
        assert!(bounds(&data, &[half(), vec![]]).is_err());
        let (z, x, y) = spaces(30, 9, 9);
        let wide = Arrow::uniform(&x.times(&y)).unwrap();
        let wide = Arrow::discard(&z).unwrap().then(&wide).unwrap();
        assert!(bounds(&wide, &vec![vec![r(1, 1); 9]; 9]).unwrap_err().to_string().contains("too many"));
    }
}
