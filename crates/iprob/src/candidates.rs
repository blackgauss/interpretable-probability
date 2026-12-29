//! Which models could still be true: a search over shapes, not over numbers.
//!
//! A [`Shape`] says which causes act together, as in [`crate::order`], and nothing about
//! how much. Its models are all the tables of chances in which no others do. The data give
//! limits that the whole table must keep to, and a shape is *possible* if some table of
//! that shape keeps to all of them. That is decided exactly.
//!
//! If a shape is possible, so is every shape that allows more. So [`Candidates::simplest`]
//! gives only those from which nothing can be left out. There may be several, and then the
//! data do not say which. [`Candidates::needed`] gives the causes that act together in all
//! possible shapes.
//!
//! All shapes are held against the same limits. So however many are tried, the true one is
//! ruled out at most `miss` of the time. Not being ruled out is not the same as being true:
//! without data, everything is possible.
//!
//! ```rust
//! use iprob::{Candidates, Counts, Rational, Space};
//! let causes = Space::new("device", &["desktop", "mobile"]).unwrap()
//!     .times(&Space::new("hour", &["day", "evening"]).unwrap());
//! let click = Space::new("click", &["yes", "no"]).unwrap();
//! let seen = |n: u64| Counts::new(&causes, &click, &[1, 4, 3, 8].map(|yes| vec![yes * n, (10 - yes) * n])).unwrap();
//! let miss = Rational::new(1.into(), 20.into());
//!
//! // With 100 of each, the two could just add up. With 5,000, they cannot.
//! let few = Candidates::of_counts(&seen(10), &miss).unwrap();
//! assert_eq!(few.simplest()[0].groups(), [["device"], ["hour"]]);
//! let many = Candidates::of_counts(&seen(500), &miss).unwrap();
//! assert_eq!(many.simplest()[0].groups(), [["device", "hour"]]);
//! ```

use crate::counts::{table_limits, Interval};
use crate::linear::{minimise, Solution};
use crate::{nearest, rat_abs, rat_int, rat_one, rat_zero, Arrow, Counts, Error, Quantity, Rational, Result, Space, Span};
use std::collections::BTreeSet;

/// A set of causes, one bit for each.
type Set = u32;

/// Limits for a table of chances, and the shapes that fit into them.
#[derive(Debug, Clone)]
pub struct Candidates {
    from: Space,
    to: Space,
    /// For each input and outcome.
    limits: Vec<Interval>,
    /// What was seen or given. `None` for inputs without draws.
    centre: Vec<Option<Rational>>,
    /// The share of the draws at each input, if there were any.
    share: Option<Arrow>,
    simplest: Vec<Vec<Set>>,
    needed: Vec<Set>,
}

/// A choice of which causes may act together, held against the limits of [`Candidates`].
#[derive(Debug, Clone)]
pub struct Shape<'a> {
    of: &'a Candidates,
    /// Every set that is allowed, with all of its subsets.
    sets: Vec<Set>,
}

/// One term of a model: the inputs at which these causes have these values.
type Term = Vec<(usize, usize)>;

impl Candidates {
    /// The shapes that these counts do not rule out. The causes are the factors of the
    /// source, and `miss` is how often you accept that the true shape is ruled out.
    ///
    /// The draws must be independent, given the causes. **Many draws from the same person are
    /// not**, and then causes that do nothing can look needed. Take one draw for each.
    ///
    /// At most 5 causes with more than one value, and 128 combinations of causes and outcome,
    /// as the number of shapes explodes: there are 7,580 for 5 causes, and nearly 8 million
    /// for 6.
    pub fn of_counts(counts: &Counts, miss: &Rational) -> Result<Self> {
        let centre = counts.rows().iter().flat_map(|row| {
            let all: u64 = row.iter().sum();
            row.iter().map(move |&n| (all > 0).then(|| Rational::new(n.into(), all.into())))
        });
        let draws: Vec<u64> = counts.rows().iter().map(|row| row.iter().sum()).collect();
        let all: Rational = draws.iter().map(|&n| Rational::from_integer(n.into())).sum();
        let share = match all > rat_zero() {
            true => {
                let row = draws.iter().map(|&n| Rational::from_integer(n.into()) / &all).collect();
                Some(Arrow::new(&Space::unit(), counts.source(), &[row])?)
            }
            false => None,
        };
        let limits = table_limits(counts, miss)?;
        Ok(Self { share, ..Self::search(counts.source(), counts.target(), limits, centre.collect())? })
    }

    /// The shapes that come within `within` of every chance in a table: ways to make a
    /// known model simpler.
    pub fn near(table: &Arrow, within: &Rational) -> Result<Self> {
        if *within < rat_zero() {
            return Err(Error::Malformed("a distance cannot be negative".into()));
        }
        let all: Vec<&Rational> = table.kernel().rows().iter().flatten().collect();
        let limit = |p: &&Rational| Interval { low: (*p - within).max(rat_zero()), high: (*p + within).min(rat_one()) };
        let limits = all.iter().map(limit).collect();
        Self::search(table.source(), table.target(), limits, all.into_iter().cloned().map(Some).collect())
    }

    fn search(from: &Space, to: &Space, limits: Vec<Interval>, centre: Vec<Option<Rational>>) -> Result<Self> {
        let causes: Vec<usize> = (0..from.factors()).filter(|&k| from.only(k).size() > 1).collect();
        if causes.len() > 5 || from.size().saturating_mul(to.size()) > 128 {
            return Err(Error::Malformed(format!(
                "{} causes and {} combinations are too many to try all shapes; the limits are 5 and 128",
                causes.len(),
                from.size().saturating_mul(to.size())
            )));
        }
        let mut out =
            Self { from: from.clone(), to: to.clone(), limits, centre, share: None, simplest: vec![], needed: vec![] };
        let every: Vec<Set> = subsets(causes.iter().map(|&k| 1 << k).sum());
        if !out.possible(&every) {
            return Err(Error::Malformed("no table of chances keeps to these limits".into()));
        }
        // A set that nothing can do without is in every possible shape.
        let without = |s: Set| every.iter().copied().filter(|t| t & s != s).collect::<Vec<_>>();
        let must: Vec<Set> = every.iter().copied().filter(|&s| s > 0 && !out.possible(&without(s))).collect();
        out.needed = tops(&must);
        // From there, allow one more set at a time, once all of its subsets are allowed.
        // Shapes of the same size cannot hold each other, so the first ones found are the
        // simplest.
        let start: BTreeSet<Set> = must.into_iter().chain([0]).collect();
        let mut level = BTreeSet::from([start]);
        while !level.is_empty() {
            let mut next = BTreeSet::new();
            for shape in level {
                if out.simplest.iter().any(|s| s.iter().all(|t| shape.contains(t))) {
                    continue;
                }
                let sets: Vec<Set> = shape.iter().copied().collect();
                if out.possible(&sets) {
                    out.simplest.push(sets);
                    continue;
                }
                for &s in every.iter().filter(|s| !shape.contains(s)) {
                    if bits(s).all(|k| shape.contains(&(s & !(1 << k)))) {
                        next.insert(shape.iter().copied().chain([s]).collect());
                    }
                }
            }
            level = next;
        }
        Ok(out)
    }

    /// The simplest possible shapes: with less, none of them would be possible.
    pub fn simplest(&self) -> Vec<Shape<'_>> {
        self.simplest.iter().map(|sets| Shape { of: self, sets: sets.clone() }).collect()
    }

    /// The groups of causes that act together in every possible shape. A smaller group
    /// inside one of these is not listed.
    pub fn needed(&self) -> Vec<Vec<String>> {
        self.needed.iter().map(|&s| self.names(s)).collect()
    }

    /// The shape in which these groups may act together, and all parts of them.
    pub fn shape(&self, groups: &[&[&str]]) -> Result<Shape<'_>> {
        let mut sets = BTreeSet::from([0]);
        for group in groups {
            let mut whole = 0;
            for name in *group {
                let k = self.from.factor(name)?;
                if self.from.only(k).size() > 1 {
                    whole |= 1 << k;
                }
            }
            sets.extend(subsets(whole));
        }
        Ok(Shape { of: self, sets: sets.into_iter().collect() })
    }

    /// The shape that allows everything.
    pub fn anything(&self) -> Shape<'_> {
        let all = (0..self.from.factors()).filter(|&k| self.from.only(k).size() > 1).map(|k| 1 << k).sum();
        Shape { of: self, sets: subsets(all) }
    }

    fn names(&self, set: Set) -> Vec<String> {
        bits(set).map(|k| self.from.only(k).name()).collect()
    }

    /// What was found, as plain text.
    pub fn describe(&self) -> String {
        let list = |groups: Vec<Vec<String>>| match groups.is_empty() {
            true => "nothing".to_string(),
            false => groups.iter().map(|g| g.join(" with ")).collect::<Vec<_>>().join(", "),
        };
        let mut out = format!("In every possible model: {}.\nThe simplest possible models:\n", list(self.needed()));
        for shape in self.simplest() {
            out += &format!("  {}\n", list(shape.groups()));
        }
        out
    }

    fn arrow(&self, all: &[Rational]) -> Result<Arrow> {
        let rows: Vec<Vec<Rational>> = all.chunks(self.to.size()).map(<[_]>::to_vec).collect();
        Arrow::new(&self.from, &self.to, &rows)
    }

    /// The terms of a shape. Every table of that shape is a sum of them, with a number for
    /// each, in one way only.
    fn terms(&self, sets: &[Set]) -> Vec<Term> {
        let values = |set: Set| {
            bits(set).fold(vec![vec![]], |terms: Vec<Term>, k| {
                let n = self.from.only(k).size();
                terms.iter().flat_map(|t| (1..n).map(move |v| [&t[..], &[(k, v)]].concat())).collect()
            })
        };
        sets.iter().flat_map(|&s| values(s)).collect()
    }

    /// For each input and outcome, which numbers its chance adds up, and with which sign.
    /// The last outcome gets what the others leave of 1, which is in the second list.
    fn sums(&self, sets: &[Set]) -> (Vec<Vec<i64>>, Vec<i64>) {
        let terms = self.terms(sets);
        let last = self.to.size() - 1;
        let (mut rows, mut rest) = (vec![], vec![]);
        for x in 0..self.from.size() {
            let at = self.from.split(x);
            let on: Vec<i64> = terms.iter().map(|t| t.iter().all(|&(k, v)| at[k] == v) as i64).collect();
            for y in 0..=last {
                let sign = |j: usize| if y == last { -1 } else { (j == y) as i64 };
                rows.push((0..last).flat_map(|j| on.iter().map(move |v| v * sign(j))).collect());
                rest.push((y == last) as i64);
            }
        }
        (rows, rest)
    }

    /// If no table of this shape keeps to the limits, some multiples of the chances add up
    /// to 0 in all of its tables, but not within the limits. Look for those. That is a
    /// program with one equation for each number of the model, so simple shapes are fast.
    fn possible(&self, sets: &[Set]) -> bool {
        let (rows, rest) = self.sums(sets);
        let unknowns = rows[0].len();
        let mut a = both_signs(&rows, unknowns);
        a.push(vec![rat_one(); 2 * rows.len()]);
        let b: Vec<Rational> = (0..=unknowns).map(|i| rat_int((i == unknowns) as i64)).collect();
        let costs = self.costs(&rest);
        match minimise(a, &b, &costs) {
            Solution::Best { x, .. } => x.iter().zip(&costs).map(|(x, c)| x * c).sum::<Rational>() >= rat_zero(),
            // not even multiples that add up to 0: every table is of this shape
            Solution::Impossible { .. } => true,
        }
    }

    /// What it costs to press against each upper limit, and then against each lower one.
    fn costs(&self, rest: &[i64]) -> Vec<Rational> {
        let high = self.limits.iter().zip(rest).map(|(l, r)| &l.high - rat_int(*r));
        let low = self.limits.iter().zip(rest).map(|(l, r)| rat_int(*r) - &l.low);
        high.chain(low).collect()
    }
}

/// One equation for each unknown: its uses in all rows, once added and once taken away.
fn both_signs(rows: &[Vec<i64>], unknowns: usize) -> Vec<Vec<Rational>> {
    let uses = |j: usize, sign: i64| rows.iter().map(move |r| rat_int(sign * r[j]));
    (0..unknowns).map(|j| uses(j, 1).chain(uses(j, -1)).collect()).collect()
}

fn bits(set: Set) -> impl Iterator<Item = usize> {
    (0..Set::BITS as usize).filter(move |k| set >> k & 1 == 1)
}

/// All subsets, with the empty set and the set itself.
fn subsets(set: Set) -> Vec<Set> {
    bits(set).fold(vec![0], |out, k| out.iter().flat_map(|&s| [s, s | 1 << k]).collect())
}

/// The sets that are not inside another one, without the empty set, small ones first.
fn tops(sets: &[Set]) -> Vec<Set> {
    let inside = |s: Set| sets.iter().any(|&t| t != s && t & s == s);
    let mut out: Vec<Set> = sets.iter().copied().filter(|&s| s > 0 && !inside(s)).collect();
    out.sort_by_key(|&s| (s.count_ones(), bits(s).collect::<Vec<_>>()));
    out
}

impl Shape<'_> {
    /// The groups of causes that may act together, small ones first. A smaller group inside
    /// one of these is not listed.
    pub fn groups(&self) -> Vec<Vec<String>> {
        tops(&self.sets).into_iter().map(|s| self.of.names(s)).collect()
    }

    /// How many numbers a model of this shape has.
    pub fn numbers(&self) -> usize {
        self.of.terms(&self.sets).len() * (self.of.to.size() - 1)
    }

    /// Whether some table of this shape keeps to all limits.
    pub fn possible(&self) -> bool {
        self.of.possible(&self.sets)
    }

    /// The table of this shape that is nearest to what was seen. `None` if the shape is not
    /// possible.
    ///
    /// For counts, every draw weighs the same, so inputs with many draws matter more: it is
    /// the least mean square, as in [`nearest()`]. If that breaks a limit, the table goes from
    /// the one with the smallest largest change towards it, as far as the limits allow. For
    /// a known table, it is the one with the smallest largest change.
    pub fn table(&self) -> Result<Option<Arrow>> {
        if !self.possible() {
            return Ok(None);
        }
        let of = self.of;
        let Some(goal) = self.weighted()? else { return self.least_change().map(Some) };
        if goal.iter().zip(&of.limits).all(|(p, l)| l.holds(p)) {
            return of.arrow(&goal).map(Some);
        }
        let start = self.least_change()?;
        let start: Vec<&Rational> = start.kernel().rows().iter().flatten().collect();
        let mut step = rat_one();
        for ((s, g), l) in start.iter().zip(&goal).zip(&of.limits).filter(|((_, g), l)| !l.holds(g)) {
            let end = if *g > l.high { &l.high } else { &l.low };
            step = step.min((end - *s) / (g - *s));
        }
        let all: Vec<Rational> = start.iter().zip(&goal).map(|(s, g)| *s + &step * (g - *s)).collect();
        of.arrow(&all).map(Some)
    }

    /// The least mean square over all draws, whether or not it keeps to the limits.
    fn weighted(&self) -> Result<Option<Vec<Rational>>> {
        let of = self.of;
        let Some(share) = &of.share else { return Ok(None) };
        let points: Vec<Vec<usize>> = (0..of.from.size()).map(|x| of.from.split(x)).collect();
        let has = |t: &Term, x: usize| t.iter().all(|&(k, v)| points[x][k] == v);
        // the first term is there for every input, which a span has already
        let terms = of.terms(&self.sets);
        let made: Vec<Quantity> = terms.iter().filter(|t| !t.is_empty()).map(|t| Quantity::event(&of.from, |x| has(t, x))).collect();
        let shape = Span::of(&of.from, &made)?;
        let outcomes = of.to.size();
        let mut all = vec![rat_zero(); of.limits.len()];
        for y in 0..outcomes {
            // without draws, a value has no weight
            let seen = Quantity::new(&of.from, |x| of.centre[x * outcomes + y].clone().unwrap_or_else(rat_zero));
            let found = nearest(share, &shape, &seen)?;
            found.quantity().values().iter().enumerate().for_each(|(x, p)| all[x * outcomes + y] = p.clone());
        }
        Ok(Some(all))
    }

    /// The table whose largest change to any chance is as small as the limits allow.
    fn least_change(&self) -> Result<Arrow> {
        let of = self.of;
        let (rows, rest) = of.sums(&self.sets);
        let unknowns = rows[0].len();
        // as in `range`, but the goal is a small distance, which gives one more equation
        let near: Vec<usize> = (0..rows.len()).filter(|&i| of.centre[i].is_some()).collect();
        let close: Vec<Vec<i64>> = near.iter().map(|&i| rows[i].clone()).collect();
        let mut a = both_signs(&rows, unknowns);
        a.iter_mut().zip(both_signs(&close, unknowns)).for_each(|(a, more)| a.extend(more));
        let counts = |j: usize| rat_int((j >= 2 * rows.len()) as i64);
        a.push((0..2 * (rows.len() + near.len())).map(counts).collect());
        let b: Vec<Rational> = (0..=unknowns).map(|i| rat_int((i == unknowns && !near.is_empty()) as i64)).collect();
        let away = |i: usize| of.centre[i].clone().expect("seen") - rat_int(rest[i]);
        let mut costs = of.costs(&rest);
        costs.extend(near.iter().map(|&i| away(i)));
        costs.extend(near.iter().map(|&i| -away(i)));
        let Solution::Best { multipliers, .. } = minimise(a, &b, &costs) else {
            return Err(Error::Malformed("no nearest table was found".into()));
        };
        let chance = |i: usize| rows[i].iter().zip(&multipliers).map(|(&r, m)| rat_int(r) * m).sum::<Rational>() + rat_int(rest[i]);
        let all: Vec<Rational> = (0..rows.len()).map(chance).collect();
        of.arrow(&all)
    }

    /// The largest change to any chance in [`Shape::table`].
    pub fn distance(&self) -> Result<Option<Rational>> {
        let Some(table) = self.table()? else { return Ok(None) };
        let all = table.kernel().rows().iter().flatten().zip(&self.of.centre);
        let changes = all.filter_map(|(p, c)| c.as_ref().map(|c| rat_abs(&(p - c))));
        Ok(Some(changes.max().unwrap_or_else(rat_zero)))
    }

    /// The least and the most that the chance of `outcome` can be, over all tables of this
    /// shape within the limits, if the causes have the distribution `state`. `None` if the
    /// shape is not possible.
    ///
    /// This holds only if the shape is right. **A narrow range is no sign of that**: a wrong
    /// shape that is nearly ruled out has few tables left, and so a narrow range. The range
    /// of [`Candidates::anything`] needs no shape to be right.
    pub fn range(&self, state: &Arrow, outcome: &str) -> Result<Option<Interval>> {
        let of = self.of;
        crate::arrow::same_space(state.target(), &of.from, "the state is about something else")?;
        let (weights, y) = (state.measure()?, of.to.point(outcome)?);
        if !self.possible() {
            return Ok(None);
        }
        let (rows, rest) = of.sums(&self.sets);
        let unknowns = rows[0].len();
        let of_rows = || (0..of.from.size()).map(|x| (&weights.weights()[x], x * of.to.size() + y));
        let goal: Vec<Rational> = (0..unknowns).map(|j| of_rows().map(|(w, i)| w * rat_int(rows[i][j])).sum()).collect();
        let fixed: Rational = of_rows().map(|(w, i)| w * rat_int(rest[i])).sum();
        // The most of a sum is the least cost of limits that together hold it down.
        let most = |sign: i64| -> Result<Rational> {
            let mut a = both_signs(&rows, unknowns);
            let mut b: Vec<Rational> = goal.iter().map(|g| g * rat_int(sign)).collect();
            for (row, b) in a.iter_mut().zip(&mut b).filter(|(_, b)| **b < rat_zero()) {
                row.iter_mut().for_each(|v| *v = -v.clone());
                *b = -b.clone();
            }
            let costs = of.costs(&rest);
            match minimise(a, &b, &costs) {
                Solution::Best { x, .. } => Ok(x.iter().zip(&costs).map(|(x, c)| x * c).sum()),
                Solution::Impossible { .. } => Err(Error::Malformed("the limits leave this open".into())),
            }
        };
        Ok(Some(Interval { low: &fixed - most(-1)?, high: &fixed + most(1)? }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn product(sizes: &[usize]) -> Space {
        let names = ["a", "b", "c", "d", "e"];
        sizes.iter().zip(names).fold(Space::unit(), |s, (&n, name)| s.times(&Space::numbered(name, n).unwrap()))
    }

    /// Every shape: all sets of sets that hold their own subsets.
    fn shapes(causes: usize) -> Vec<Vec<Set>> {
        let every = subsets((1 << causes) - 1);
        let all = (0..1u32 << every.len()).map(|pick| every.iter().enumerate().filter(|(i, _)| pick >> i & 1 == 1).map(|(_, &s)| s).collect());
        all.filter(|f: &Vec<Set>| f.contains(&0) && f.iter().all(|&s| subsets(s).iter().all(|t| f.contains(t)))).collect()
    }

    /// The question asked in another way: look for the chances themselves, with an equation
    /// for each interaction that the shape does not allow.
    fn exists(c: &Candidates, sets: &[Set]) -> bool {
        let (xs, ys) = (c.from.size(), c.to.size());
        let cells = xs * ys;
        let (mut a, mut b) = (vec![], vec![]);
        let mut rule = |entries: Vec<(usize, i64)>, total: Rational| {
            // each chance is its lower limit and something on top
            let mut row = vec![rat_zero(); 2 * cells];
            let mut left = total;
            for (i, v) in entries {
                row[i] += rat_int(v);
                if i < cells {
                    left -= rat_int(v) * &c.limits[i].low;
                }
            }
            if left < rat_zero() {
                row.iter_mut().for_each(|v| *v = -v.clone());
                left = -left;
            }
            a.push(row);
            b.push(left);
        };
        (0..cells).for_each(|i| rule(vec![(i, 1), (cells + i, 1)], c.limits[i].high.clone()));
        (0..xs).for_each(|x| rule((0..ys).map(|y| (x * ys + y, 1)).collect(), rat_one()));
        for x in 0..xs {
            let at = c.from.split(x);
            let set: Set = (0..at.len()).filter(|&k| at[k] > 0).map(|k| 1 << k).sum();
            if sets.contains(&set) {
                continue;
            }
            for y in 0..ys {
                let corner = |keep: Set| (0..at.len()).fold(0, |n, k| n * c.from.only(k).size() + if keep >> k & 1 == 1 { at[k] } else { 0 });
                let sign = |keep: Set| if (set.count_ones() - keep.count_ones()) % 2 == 0 { 1 } else { -1 };
                rule(subsets(set).into_iter().map(|keep| (corner(keep) * ys + y, sign(keep))).collect(), rat_zero());
            }
        }
        matches!(minimise(a, &b, &vec![rat_zero(); 2 * cells]), Solution::Best { .. })
    }

    /// Keep the outcome half of the time, and draw a new one otherwise.
    fn blur(n: usize) -> Vec<Vec<Rational>> {
        (0..n).map(|i| (0..n).map(|j| r((i == j) as i64, 2) + r(1, 2 * n as i64)).collect()).collect()
    }

    fn sample(g: &mut ChaCha8Rng, of: &Arrow, draws: u64) -> Counts {
        let rows: Vec<Vec<u64>> = (0..of.source().size())
            .map(|x| {
                let mut row = vec![0; of.target().size()];
                for _ in 0..draws {
                    let mut u = g.random::<f64>();
                    let y = of.at(x).iter().position(|p| { u -= crate::rat_f64(p); u < 0.0 }).unwrap_or(0);
                    row[y] += 1;
                }
                row
            })
            .collect();
        Counts::new(of.source(), of.target(), &rows).unwrap()
    }

    #[test]
    fn a_shape_is_possible_exactly_if_such_a_table_exists() {
        assert_eq!([1, 2, 3, 4].map(|n| shapes(n).len()), [2, 5, 19, 167]);
        let g = &mut rng(31);
        let (mut yes, mut no) = (0, 0);
        for round in 0..36 {
            let sizes = [[2, 2, 2], [2, 3, 1], [3, 2, 2]][round % 3];
            let (from, to) = (product(&sizes), Space::numbered("out", 2 + round % 2).unwrap());
            // half of it is the same for every input, so that some effects are hard to see
            let table = random(g, &from, &to).then(&Arrow::new(&to, &to, &blur(to.size())).unwrap()).unwrap();
            let draws = [5, 100, 400][g.random_range(0..3)];
            let c = match round % 4 {
                0 => Candidates::near(&table, &r(g.random_range(0..40), 100)).unwrap(),
                _ => Candidates::of_counts(&sample(g, &table, draws), &r(1, 10)).unwrap(),
            };
            let simplest = c.simplest();
            let mut all: BTreeSet<Set> = subsets(7).into_iter().collect();
            for sets in shapes(3).into_iter().filter(|f| sizes[2] > 1 || f.iter().all(|s| s & 4 == 0)) {
                let shape = Shape { of: &c, sets: sets.clone() };
                let possible = exists(&c, &sets);
                assert_eq!(shape.possible(), possible);
                assert_eq!(simplest.iter().any(|s| s.sets.iter().all(|t| sets.contains(t))), possible);
                let found = shape.table().unwrap();
                assert_eq!(found.is_some(), possible);
                match found {
                    None => no += 1,
                    Some(table) => {
                        yes += 1;
                        all.retain(|s| sets.contains(s));
                        assert!(table.kernel().rows().iter().flatten().zip(&c.limits).all(|(p, l)| l.holds(p)));
                        let groups = table.order();
                        let inside = |g: &crate::Group| g.causes.iter().map(|n| 1 << from.factor(n).unwrap()).sum::<Set>();
                        assert!(groups.groups().iter().all(|g| sets.contains(&inside(g))));
                    }
                }
            }
            assert_eq!(tops(&all.into_iter().collect::<Vec<_>>()), c.needed);
        }
        assert!(yes > 100 && no > 100, "{yes} {no}");
    }

    #[test]
    fn with_nothing_to_spare_it_is_the_order_of_the_table() {
        let g = &mut rng(32);
        for _ in 0..30 {
            let sizes: Vec<usize> = (0..3).map(|_| g.random_range(1..4)).collect();
            let from = product(&sizes);
            let part = Arrow::wires(&from, &[[0, 1], [1, 2]][g.random_range(0..2)]).unwrap();
            let table = part.then(&random(g, part.target(), &Space::numbered("out", 2).unwrap())).unwrap();
            let c = Candidates::near(&table, &rat_zero()).unwrap();
            let groups: Vec<Vec<String>> = table.order().groups().iter().map(|g| g.causes.clone()).collect();
            assert_eq!(c.simplest().len(), 1);
            assert_eq!(c.simplest()[0].groups(), groups);
            assert_eq!(c.needed(), groups);
            assert_eq!(c.simplest()[0].table().unwrap(), Some(table));
        }
    }

    #[test]
    fn two_causes_with_two_values_can_be_done_by_hand() {
        // The interaction is spread over four chances, so each has to move by a quarter of it.
        let (from, to) = (product(&[2, 2]), Space::new("out", &["yes", "no"]).unwrap());
        let rows = [30, 50, 40, 80].map(|p| vec![r(p, 100), r(100 - p, 100)]); // 20 more than adding up
        let table = Arrow::new(&from, &to, &rows).unwrap();
        let near = |k| Candidates::near(&table, &r(k, 100)).unwrap();
        assert_eq!(near(4).simplest()[0].groups(), [["a", "b"]]);
        let c = near(5);
        let adds_up = &c.simplest()[0];
        assert_eq!(adds_up.groups(), [["a"], ["b"]]);
        assert_eq!((adds_up.distance().unwrap(), adds_up.numbers()), (Some(r(5, 100)), 3));
        // there is only one such table
        let found = adds_up.table().unwrap().unwrap();
        assert_eq!([0, 1, 2, 3].map(|x| found.at(x)[0].clone()), [25, 55, 45, 75].map(|p| r(p, 100)));
        // If the causes only add up, the chances of the four inputs move together, and the
        // range for all of them alike is one number. If anything goes, it is 5 either way.
        let even = Arrow::uniform(&from).unwrap();
        let range = |s: &Shape| s.range(&even, "yes").unwrap().map(|i| (i.low, i.high));
        assert_eq!(range(adds_up), Some((r(50, 100), r(50, 100))));
        assert_eq!(range(&c.anything()), Some((r(45, 100), r(55, 100))));
        assert_eq!(range(&c.shape(&[]).unwrap()), None);
    }

    #[test]
    fn the_true_shape_is_seldom_ruled_out_and_enough_data_find_it() {
        let g = &mut rng(33);
        let from = product(&[2, 2, 2]);
        let to = Space::new("out", &["yes", "no"]).unwrap();
        // a and b act together, c adds to it
        let yes = [10, 25, 30, 45, 20, 35, 65, 80];
        let truth = Arrow::new(&from, &to, &yes.map(|p| vec![r(p, 100), r(100 - p, 100)])).unwrap();
        let even = Arrow::uniform(&from).unwrap();
        let mean = even.then(&truth).unwrap().at(0)[0].clone();
        // How often all limits hold, by adding up every sample of 200 for each input. The
        // inputs are drawn independently, so their chances multiply.
        let holds = |p: i64| -> f64 {
            let limits = |k: u64| table_limits(&Counts::new(&from, &to, &vec![vec![k, 200 - k]; 8]).unwrap(), &r(1, 5)).unwrap();
            let (mut chance, mut sum) = ((1.0 - p as f64 / 100.0).powi(200), 0.0);
            for k in 0..=200u64 {
                if limits(k)[0].holds(&r(p, 100)) && limits(k)[1].holds(&r(100 - p, 100)) {
                    sum += chance;
                }
                chance *= (200 - k) as f64 / (k + 1) as f64 * p as f64 / (100 - p) as f64;
            }
            sum
        };
        let all: f64 = yes.iter().map(|&p| holds(p)).product();
        assert!(all >= 0.8, "{all}");
        let (mut ruled_out, mut held, mut found) = (0, 0, 0);
        for _ in 0..60 {
            let c = Candidates::of_counts(&sample(g, &truth, 200), &r(1, 5)).unwrap();
            let shape = c.shape(&[&["a", "b"], &["c"]]).unwrap();
            ruled_out += !shape.possible() as usize;
            // within the limits, the range has to hold the truth as well
            if c.limits.iter().zip(truth.kernel().rows().iter().flatten()).all(|(l, p)| l.holds(p)) {
                held += 1;
                assert!(shape.possible());
                assert!(shape.range(&even, "yes").unwrap().unwrap().holds(&mean));
                assert!(c.anything().range(&even, "yes").unwrap().unwrap().holds(&mean));
            }
        }
        for _ in 0..20 {
            let c = Candidates::of_counts(&sample(g, &truth, 20_000), &r(1, 20)).unwrap();
            found += (c.simplest().len() == 1 && c.simplest()[0].groups() == [vec!["c"], vec!["a", "b"]]) as usize;
        }
        assert!(ruled_out <= 6 && held > 30 && found >= 19, "{ruled_out} {held} {found}");
    }

    #[test]
    fn every_draw_weighs_the_same() {
        // 1 of 10, and 300 of 1,000: one chance for both is 301 of 1,010, and not halfway
        let (from, to) = (product(&[2]), Space::new("out", &["yes", "no"]).unwrap());
        let c = Candidates::of_counts(&Counts::new(&from, &to, &[vec![1, 9], vec![300, 700]]).unwrap(), &r(1, 20)).unwrap();
        let same = c.simplest()[0].table().unwrap().unwrap();
        assert_eq!([0, 1].map(|x| same.at(x)[0].clone()), [r(301, 1010), r(301, 1010)]);

        // No table of the shape misses by less, and a limit in the way is kept to.
        let g = &mut rng(34);
        let (mut free, mut stopped) = (0, 0);
        for round in 0..150 {
            let (from, to) = (product(&[2, 3]), Space::numbered("out", 2 + round % 2).unwrap());
            let most = [3, 40, 2000];
            let rows: Vec<Vec<u64>> = (0..6)
                .map(|_| { let n = most[g.random_range(0..3)]; (0..to.size()).map(|y| g.random_range(0..=n * (1 + 9 * y as u64))).collect() })
                .collect();
            let counts = Counts::new(&from, &to, &rows).unwrap();
            let c = Candidates::of_counts(&counts, &r(1, 20)).unwrap();
            for shape in c.simplest() {
                let table = shape.table().unwrap().unwrap();
                let flat: Vec<Rational> = table.kernel().rows().iter().flatten().cloned().collect();
                assert!(flat.iter().zip(&c.limits).all(|(p, l)| l.holds(p)));
                let goal = shape.weighted().unwrap().unwrap();
                if goal != flat {
                    stopped += 1;
                    assert!(!goal.iter().zip(&c.limits).all(|(p, l)| l.holds(p)));
                    assert!(flat.iter().zip(&c.limits).any(|(p, l)| *p == l.low || *p == l.high));
                    continue;
                }
                free += 1;
                let n = |i: usize| Rational::from_integer(rows[i / to.size()].iter().sum::<u64>().into());
                let miss = |t: &[Rational]| -> Rational {
                    let off = |i: usize| c.centre[i].as_ref().map_or(rat_zero(), |p| (p - &t[i]) * (p - &t[i]));
                    (0..t.len()).map(|i| n(i) * off(i)).sum()
                };
                let (sums, _) = c.sums(&shape.sets);
                for j in 0..sums[0].len() {
                    for step in [r(1, 1000), r(-1, 1000)] {
                        let moved: Vec<Rational> = flat.iter().zip(&sums).map(|(p, s)| p + rat_int(s[j]) * &step).collect();
                        assert!(miss(&moved) >= miss(&flat));
                    }
                }
            }
        }
        assert!(free > 10 && stopped > 10, "{free} {stopped}");
    }

    #[test]
    fn it_gives_every_way_to_be_simple() {
        // Two small interactions, 4 points up or down each. Leaving out either costs 4
        // points, and leaving out both costs 8.
        let from = product(&[2, 2, 2]);
        let yes = |x: usize| {
            let [a, b, c] = [x >> 2 & 1, x >> 1 & 1, x & 1];
            r(50 + if a == b { 4 } else { -4 } + if b == c { 4 } else { -4 }, 100)
        };
        let rows: Vec<Vec<Rational>> = (0..8).map(|x| vec![yes(x), rat_one() - yes(x)]).collect();
        let table = Arrow::new(&from, &Space::new("out", &["yes", "no"]).unwrap(), &rows).unwrap();
        let groups = |within| {
            let c = Candidates::near(&table, &r(within, 100)).unwrap();
            let all: Vec<Vec<Vec<String>>> = c.simplest().iter().map(Shape::groups).collect();
            (all, c.needed())
        };
        let (ab, bc) = (vec!["a".to_string(), "b".into()], vec!["b".to_string(), "c".into()]);
        assert_eq!(groups(3), (vec![vec![ab.clone(), bc.clone()]], vec![ab.clone(), bc.clone()]));
        let (either, needed) = groups(5);
        assert_eq!(either.len(), 2);
        assert!(either.contains(&vec![ab]) && either.contains(&vec![bc]));
        assert_eq!(needed, [["b"]]); // in both of them
        assert_eq!(groups(8), (vec![vec![]], vec![]));
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let to = Space::numbered("out", 2).unwrap();
        let none = Counts::new(&product(&[2, 2]), &to, &vec![vec![0, 0]; 4]).unwrap();
        let c = Candidates::of_counts(&none, &r(1, 20)).unwrap();
        assert!(c.simplest()[0].groups().is_empty() && c.needed().is_empty()); // nothing is ruled out
        assert!(c.simplest()[0].table().unwrap().is_some());
        assert_eq!(c.simplest()[0].distance().unwrap(), Some(rat_zero()));
        assert!(c.shape(&[&["z"]]).is_err());
        assert!(Candidates::of_counts(&none, &rat_int(1)).is_err());
        assert!(Candidates::near(&Arrow::uniform(&to).unwrap(), &rat_int(-1)).is_err());
        let wide = product(&[2, 2, 2, 2, 2]).times(&Space::numbered("f", 2).unwrap());
        assert!(Candidates::near(&Arrow::discard(&wide).unwrap(), &rat_zero()).is_err());
    }
}
