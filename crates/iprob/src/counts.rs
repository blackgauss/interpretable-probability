//! How sure a sample can make you: intervals and tests from counts.
//!
//! The rest of the library starts from known chances. Here only [`Counts`] are
//! known, of independent draws, and every statement holds for any sample size and
//! whatever the true chances are. Nothing relies on the sample being large.
//!
//! An [`Interval`] comes from a procedure with a promise. `miss` is how often you
//! accept being wrong: with `miss` 1/20, whatever the truth, at least 19 samples
//! in 20 give an interval that holds it. That is a promise about the procedure,
//! made before the data are seen; it is not a probability about one interval. And it
//! covers the luck of the draw only: if the chances themselves change, as from one week
//! to the next, an interval for the first week need not hold those of the second.
//!
//! ```rust
//! use iprob::{fisher, proportion, Counts, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//!
//! // 8 of 10 recovered. The chance could still be below a half.
//! let chance = proportion(8, 10, &r(1, 20)).unwrap();
//! assert!(chance.low < r(1, 2) && r(1, 2) < chance.high);
//!
//! // She tasted 8 cups and named all 4 that had the milk first.
//! let cups = Space::new("cup", &["milk first", "tea first"]).unwrap();
//! let says = Space::new("says", &["milk first", "tea first"]).unwrap();
//! let tasted = Counts::new(&cups, &says, &[vec![4, 0], vec![0, 4]]).unwrap();
//! assert_eq!(fisher(&tasted).unwrap(), r(1, 35)); // 4 and 4, or 0 and 0
//! ```

use crate::causal::{respond, Bounds};
use crate::{rat_int, rat_one, rat_zero, Arrow, Error, Rational, Result, Space};
use std::collections::BTreeMap;
use num_bigint::BigInt;

/// Interval ends are multiples of one over this, rounded outwards.
const GRID: u64 = 1_000_000;
/// More draws than this would overflow the steps below.
const MOST: u64 = 1 << 40;

/// Everything from `low` to `high`, both included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interval {
    /// The lower end.
    pub low: Rational,
    /// The upper end.
    pub high: Rational,
}

impl Interval {
    /// Whether it includes this number.
    pub fn holds(&self, x: &Rational) -> bool {
        self.low <= *x && *x <= self.high
    }
}

/// How often each thing was seen: for every point of `source`, a number of
/// independent draws from its row of an unknown arrow to `target`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Counts {
    source: Space,
    target: Space,
    rows: Vec<Vec<u64>>,
}

impl Counts {
    /// Counts with one row per point of `source`.
    /// Each row must match the target size and the grand total may not
    /// exceed 2^40. A zero row is valid here but has no empirical law.
    /// The table is copied and takes one u64 per source-target pair.
    pub fn new(source: &Space, target: &Space, rows: &[Vec<u64>]) -> Result<Self> {
        if rows.len() != source.size() {
            return Err(Error::SizeMismatch { got: rows.len(), want: source.size() });
        }
        if let Some(row) = rows.iter().find(|r| r.len() != target.size()) {
            return Err(Error::SizeMismatch { got: row.len(), want: target.size() });
        }
        let total = rows.iter().flatten().try_fold(0u64, |t, &c| t.checked_add(c));
        if total.is_none_or(|t| t > MOST) {
            return Err(Error::Malformed(format!("there are more than {MOST} draws")));
        }
        Ok(Self { source: source.clone(), target: target.clone(), rows: rows.to_vec() })
    }

    /// Counts of draws that all come from one distribution.
    pub fn drawn(target: &Space, counts: &[u64]) -> Result<Self> {
        Self::new(&Space::unit(), target, &[counts.to_vec()])
    }

    /// What the draws came from.
    pub fn source(&self) -> &Space {
        &self.source
    }

    /// What was seen.
    pub fn target(&self) -> &Space {
        &self.target
    }

    /// The counts, one row per point of the source.
    pub fn rows(&self) -> &[Vec<u64>] {
        &self.rows
    }

    /// The different cases of these variables, each with how often it came. The counts are
    /// draws of at least these, in any order.
    pub(crate) fn cases(&self, variables: &[&Space]) -> Result<Vec<(Vec<usize>, u64)>> {
        if self.source.size() != 1 {
            return Err(Error::Malformed("the draws must come from one population".into()));
        }
        let mut picks = vec![];
        for v in variables {
            let k = self.target.factor(&v.name())?;
            if self.target.only(k) != **v {
                return Err(Error::Malformed(format!("`{}` has other values here", v.name())));
            }
            picks.push(k);
        }
        let mut often: BTreeMap<Vec<usize>, u64> = BTreeMap::new();
        for (i, &count) in self.rows[0].iter().enumerate().filter(|(_, c)| **c > 0) {
            let at = self.target.split(i);
            *often.entry(picks.iter().map(|&k| at[k]).collect()).or_default() += count;
        }
        Ok(often.into_iter().collect())
    }

    /// The share of each thing among the draws: the likeliest arrow, though not a
    /// certain one. Every row needs at least one draw.
    /// A zero row returns an error even when other rows have support.
    /// Repeated measurements from one source can still be dependent.
    ///
    /// ```
    /// use iprob::{Counts, Space};
    /// let lamp = Space::numbered("lamp", 2)?;
    /// let sample = Counts::drawn(&lamp, &[4, 16])?;
    /// assert_eq!(sample.frequencies()?.at(0)[1].to_string(), "4/5");
    /// # Ok::<(), iprob::Error>(())
    /// ```
    pub fn frequencies(&self) -> Result<Arrow> {
        let share = |row: &Vec<u64>| -> Result<Vec<Rational>> {
            let total: u64 = row.iter().sum();
            if total == 0 {
                return Err(Error::Malformed("a row without draws has no frequencies".into()));
            }
            Ok(row.iter().map(|&c| ratio(c, total)).collect())
        };
        Arrow::new(&self.source, &self.target, &self.rows.iter().map(share).collect::<Result<Vec<_>>>()?)
    }
}

fn ratio(a: u64, b: u64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn allowed(miss: &Rational) -> Result<()> {
    if *miss <= rat_zero() || *miss >= rat_one() {
        return Err(Error::Malformed("the chance of missing must be between 0 and 1".into()));
    }
    Ok(())
}

/// The chance of something that happened in `hits` of `draws` independent draws
/// (Clopper and Pearson). It misses the true chance at most `miss` of the time,
/// half of that on each side.
pub fn proportion(hits: u64, draws: u64, miss: &Rational) -> Result<Interval> {
    allowed(miss)?;
    if hits > draws || draws > MOST {
        return Err(Error::Malformed(format!("{hits} of {draws} is not a possible count")));
    }
    Ok(between(hits, draws, &(miss / rat_int(2))))
}

/// The interval that is too high at most `tail` of the time, and too low at most
/// `tail` of the time.
fn between(hits: u64, draws: u64, tail: &Rational) -> Interval {
    Interval { low: lowest(hits, draws, tail), high: rat_one() - lowest(draws - hits, draws, tail) }
}

/// The largest chance, on the grid, at which `hits` or more would still be as rare
/// as `tail`. Any smaller chance would make them rarer.
fn lowest(hits: u64, draws: u64, tail: &Rational) -> Rational {
    if hits == 0 {
        return rat_zero();
    }
    let (mut yes, mut no) = (0, (hits as u128 * GRID as u128 / draws as u128) as u64 + 1);
    while no - yes > 1 {
        let middle = (yes + no) / 2;
        if rare(hits, draws, middle, tail) {
            yes = middle;
        } else {
            no = middle;
        }
    }
    ratio(yes, GRID)
}

/// Proves that `hits` or more of `draws` have a chance of at most `tail`, when each
/// is a hit with chance `p / GRID`, at most `hits / draws`. `false` means no proof.
///
/// Take the chance of exactly `hits` as the unit. Then every other count follows by
/// a simple ratio from the one beside it, and all of them add up to certainty. The
/// counts above are rounded up and those below down, so rounding cannot help.
fn rare(hits: u64, draws: u64, p: u64, tail: &Rational) -> bool {
    let q = GRID - p;
    if p == 0 || q == 0 {
        return p == 0;
    }
    const UNIT: u128 = 1 << 63;
    let ratio = |a: u64, p: u64, b: u64, q: u64| (a as u128 * p as u128, b as u128 * q as u128);
    let (mut above, mut term) = (UNIT, UNIT);
    for i in hits..draws {
        // At most 2^60, so times a term it fits. Below 1, and falling from here on.
        let (up, down) = ratio(draws - i, p, i + 1, q);
        // So all the rest add up to at most a geometric series.
        let rest = term * up / (down - up) + 1;
        if rest <= above >> 40 {
            above += rest;
            break;
        }
        term = (term * up).div_ceil(down);
        above += term;
    }
    let needed = (BigInt::from(above) * (tail.denom() - tail.numer()) + tail.numer() - 1) / tail.numer();
    let Ok(needed) = u128::try_from(needed) else { return false };
    let (mut below, mut term) = (0u128, UNIT);
    for i in (1..=hits).rev() {
        let (mut up, mut down) = ratio(i, q, draws - i + 1, p);
        let rest = if up < down { term.checked_mul(up).map(|t| t / (down - up) + 1) } else { None };
        if rest.is_some_and(|rest| below + rest < needed) {
            return false; // the rest cannot make up for it
        }
        // Where the product would not fit, use a slightly smaller ratio.
        let excess = (256 - term.leading_zeros() - up.leading_zeros()).saturating_sub(127);
        if excess > 0 {
            (up, down) = (up >> excess, (down >> excess) + 1);
        }
        term = term * up / down;
        below = below.saturating_add(term);
        if below >= needed {
            return true;
        }
    }
    false
}

/// How many ways a row of `cells` chances has of leaving its limits. With two
/// cells, one is too high exactly when the other is too low.
fn ways(cells: usize) -> usize {
    match cells {
        0 | 1 => 0,
        2 => 2,
        n => 2 * n,
    }
}

/// Limits for all chances in a row, each side of each being wrong at most `tail`
/// of the time.
fn limits(row: &[u64], tail: &Rational) -> Vec<Interval> {
    let draws: u64 = row.iter().sum();
    if row.len() == 1 {
        return vec![Interval { low: rat_one(), high: rat_one() }];
    }
    if draws == 0 {
        return vec![Interval { low: rat_zero(), high: rat_one() }; row.len()];
    }
    row.iter().map(|&hits| between(hits, draws, tail)).collect()
}

/// Limits for all chances in the table, which leave out some of the true ones at most `miss`
/// of the time. A row without draws has none to miss.
pub(crate) fn table_limits(counts: &Counts, miss: &Rational) -> Result<Vec<Interval>> {
    allowed(miss)?;
    let drawn = counts.rows.iter().filter(|row| row.iter().any(|&n| n > 0)).count();
    let tail = miss / rat_int((drawn * ways(counts.target.size())).max(2) as i64);
    Ok(counts.rows.iter().flat_map(|row| limits(row, &tail)).collect())
}

/// Whether the rows differ by more than luck: Fisher's exact test, for a table of
/// any shape. The answer is the chance of a table at most as likely as this one, if
/// the row made no difference. A small one speaks against that.
///
/// If the row makes no difference, the totals are sufficient: given them, the
/// chance of each table is known, whatever the unknown chances are. So the test
/// needs no approximation. If the rows are the same, the answer is at most 1/20 in
/// at most 1 of 20 samples, and likewise for any other level.
pub fn fisher(counts: &Counts) -> Result<Rational> {
    const TABLES: usize = 200_000;
    const DRAWS: u64 = 5_000;
    let totals: Vec<u64> = counts.rows.iter().map(|r| r.iter().sum()).collect();
    let all: u64 = totals.iter().sum();
    if all > DRAWS {
        return Err(Error::Malformed(format!("the exact test takes at most {DRAWS} draws, not {all}")));
    }
    let mut factorials = vec![BigInt::from(1)];
    for n in 1..=all {
        factorials.push(&factorials[n as usize - 1] * n);
    }
    let ways = |total: u64, row: &[u64]| -> BigInt {
        row.iter().fold(factorials[total as usize].clone(), |w, &c| w / &factorials[c as usize])
    };
    let seen: BigInt = counts.rows.iter().zip(&totals).map(|(row, &t)| ways(t, row)).product();
    let left: Vec<u64> = (0..counts.target.size()).map(|j| counts.rows.iter().map(|r| r[j]).sum()).collect();
    let every = ways(all, &left);

    // Fill the table row by row. The last row takes what is left.
    let (last, first) = totals.split_last().expect("a space has a point");
    let (mut sum, mut tables) = (BigInt::from(0), 0);
    let mut open = vec![(0usize, left, BigInt::from(1))];
    while let Some((i, left, so_far)) = open.pop() {
        if i == first.len() {
            let table = so_far * ways(*last, &left);
            if table <= seen {
                sum += table;
            }
            tables += 1;
        } else {
            let mut rows = vec![(vec![], first[i])];
            for (j, &most) in left.iter().enumerate() {
                let after: u64 = left[j + 1..].iter().sum();
                rows = rows
                    .into_iter()
                    .flat_map(|(row, need)| {
                        (need.saturating_sub(after)..=need.min(most)).map(move |c| {
                            let mut row = row.clone();
                            row.push(c);
                            (row, need - c)
                        })
                    })
                    .take(TABLES + 1)
                    .collect();
            }
            for (row, _) in rows {
                let left = left.iter().zip(&row).map(|(l, c)| l - c).collect();
                open.push((i + 1, left, &so_far * ways(first[i], &row)));
            }
        }
        if tables + open.len() > TABLES {
            return Err(Error::Malformed(format!("there are over {TABLES} tables with these totals")));
        }
    }
    Ok(Rational::new(sum, every))
}

/// The least that `weights` can average to, with chances within these limits.
fn least(weights: &[Rational], limits: &[Interval]) -> Rational {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&i, &j| weights[i].cmp(&weights[j]));
    let mut spare = rat_one() - limits.iter().map(|l| &l.low).sum::<Rational>();
    let mut sum = rat_zero();
    for i in order {
        let more = (&limits[i].high - &limits[i].low).min(spare.clone());
        sum += &weights[i] * (&limits[i].low + &more);
        spare -= more;
    }
    sum
}

/// The effect of `treatment` on `outcome` from a sample, adjusting for the
/// variables `by`: [`crate::adjust`] with the sampling error included.
///
/// `counts` are draws of people from one population, with [`Counts::drawn`], of at
/// least these variables. `effect` is as in [`crate::bounds`]. If `by` came from
/// [`crate::Diagram::adjustment`] on the right diagram, the interval misses the
/// true effect at most `miss` of the time. A group in which nobody had some
/// treatment widens it, as that says nothing about them.
///
/// The number of groups matters little: luck in one group makes up for luck in another.
/// The interval is about the population that was drawn from. If chances change with
/// time, it does not say what they will be later.
pub fn adjusted_effect(
    counts: &Counts,
    treatment: &str,
    outcome: &str,
    by: &[&str],
    effect: &[Vec<Rational>],
    miss: &Rational,
) -> Result<Interval> {
    allowed(miss)?;
    if counts.source.size() != 1 {
        return Err(Error::Malformed("the draws must come from one population".into()));
    }
    let space = &counts.target;
    let names: Vec<&str> = by.iter().copied().chain([treatment, outcome]).collect();
    let picks: Vec<usize> = names.iter().map(|n| space.factor(n)).collect::<Result<_>>()?;
    if (1..picks.len()).any(|i| picks[..i].contains(&picks[i])) {
        return Err(Error::Malformed("the variables must be different ones".into()));
    }
    let sizes: Vec<usize> = picks.iter().map(|&k| space.only(k).size()).collect();
    let (gs, xs, ys) = (sizes[..by.len()].iter().product::<usize>(), sizes[by.len()], sizes[by.len() + 1]);
    if effect.len() != xs {
        return Err(Error::SizeMismatch { got: effect.len(), want: xs });
    }
    if let Some(row) = effect.iter().find(|row| row.len() != ys) {
        return Err(Error::SizeMismatch { got: row.len(), want: ys });
    }
    let mut table = vec![vec![0u64; ys]; gs * xs];
    for (i, &count) in counts.rows[0].iter().enumerate() {
        let at = space.split(i);
        let cell = picks.iter().zip(&sizes).fold(0, |c, (&k, &n)| c * n + at[k]);
        table[cell / ys][cell % ys] += count;
    }
    // Share the misses among everything that has to be right at once. A treatment
    // whose outcomes all weigh the same needs no chances.
    let matters = effect.iter().filter(|w| w.iter().any(|v| *v != w[0])).count();
    // Half of the misses go to this, and half to `summed`, which looks at the groups
    // together. The effect is in both ranges.
    let half = miss / rat_int(2);
    let tail = &half / rat_int((ways(gs) + gs * matters * ways(ys)).max(3) as i64);
    let groups: Vec<u64> = table.chunks(xs).map(|rows| rows.iter().flatten().sum()).collect();
    let groups = limits(&groups, &tail);
    let rows: Vec<Vec<Interval>> = table.iter().map(|row| limits(row, &tail)).collect();
    let signed = |sign: i64| -> Vec<Vec<Rational>> {
        effect.iter().map(|w| w.iter().map(|v| v * rat_int(sign)).collect()).collect()
    };
    let low = |sign: i64| {
        let weights = signed(sign);
        let inside: Vec<Rational> =
            rows.chunks(xs).map(|rows| rows.iter().zip(&weights).map(|(l, w)| least(w, l)).sum()).collect();
        least(&inside, &groups)
    };
    let one_by_one = Interval { low: low(1), high: -low(-1) };
    let side = half / rat_int(2);
    let above = |sign: i64| summed(&table, &signed(sign), &rows, &side);
    let (Some(high), Some(low)) = (above(1), above(-1)) else { return Ok(one_by_one) };
    let both = Interval { low: (-low).max(one_by_one.low.clone()), high: high.min(one_by_one.high.clone()) };
    // apart only if one of them missed, which is counted
    Ok(if both.low <= both.high { both } else { one_by_one })
}

/// An upper limit for `sum of p(g) p(y | x, g) weights[x][y]`, too low at most `miss` of
/// the time as long as all chances are inside `limits`. `table` has a row for each group
/// `g` and treatment `x`. `None` without any draws.
///
/// Limits for each chance on its own would all have to fail in the same direction for
/// the sum to be as far off as they allow. This looks at the sum itself, where luck in
/// one group makes up for luck in another. Take a draw that counts `a[y]` if it comes out
/// as `y`, and any `s` with all `s a[y] < 1`. Then `1 - s a[y]` is `1 - s A` on average,
/// for `A` the average of `a[y]`, and that is at most `exp(-s A)`. So the product of
/// `(1 - s a[y]) exp(s A)` over all draws is at most 1 on average, whatever the chances
/// are, and more than `1 / miss` at most `miss` of the time (Markov). Otherwise
///
/// ```text
/// s (sum of A)  <=  sum of -log(1 - s a[y])  +  log(1 / miss)
/// ```
///
/// No sample size is assumed. `s` may not depend on the outcomes, so a list of them is
/// tried and they share the misses.
fn summed(table: &[Vec<u64>], weights: &[Vec<Rational>], limits: &[Vec<Interval>], miss: &Rational) -> Option<Rational> {
    /// Enough halvings of `s` for any sample that is allowed.
    const STEPS: i64 = 40;
    let xs = weights.len();
    let sizes: Vec<u64> = table.iter().map(|row| row.iter().sum()).collect();
    let groups: Vec<u64> = sizes.chunks(xs).map(|n| n.iter().sum()).collect();
    let all: u64 = groups.iter().sum();
    if all == 0 {
        return None;
    }
    let ends: Vec<(&Rational, &Rational)> =
        weights.iter().map(|w| (w.iter().min().expect("outcomes"), w.iter().max().expect("outcomes"))).collect();
    // Try s = 1 / (2 most), then half of that and so on, until it gets worse. The j-th
    // one gets 1 / (j (j + 1)) of the misses, which add up to less than all.
    let search = |most: &Rational, value: &dyn Fn(&Rational, Rational) -> Rational, miss: Rational| {
        let mut best: Option<Rational> = None;
        for j in 1..=STEPS {
            let s = Rational::new(1.into(), BigInt::from(1) << j as usize) / most;
            let now = value(&s, log(&(rat_int(j * (j + 1)) / &miss)));
            match &best {
                Some(b) if now >= *b => break,
                _ => best = Some(now),
            }
        }
        best.expect("at least one")
    };

    // First the groups as they were drawn: given how many of each group had each
    // treatment, only the outcomes are luck. A draw counts its weight, times the share of
    // its group, over the number of draws like it.
    let mut fixed = rat_zero();
    let mut draws: Vec<Vec<(Rational, Rational, &Vec<u64>)>> = vec![vec![]; xs];
    for (c, row) in table.iter().enumerate() {
        let (share, x) = (ratio(groups[c / xs], all), c % xs);
        if ends[x].0 == ends[x].1 || sizes[c] == 0 {
            fixed += share * ends[x].1; // certain, or nothing is known
        } else {
            draws[x].push((&share / ratio(sizes[c], 1), share, row));
        }
    }
    let reach = |x: usize| Some(draws[x].iter().map(|d| &d.0).max()? * (ends[x].1 - ends[x].0));
    if let Some(most) = (0..xs).filter_map(reach).max() {
        // Counting from the least weight is best if that is what nearly always happens,
        // from the largest one likewise, and from the middle if it is in between. The
        // three ways for each treatment share the misses, too.
        let choices = draws.iter().filter(|d| !d.is_empty()).fold(1, |n, _| n * 3);
        let value = |s: &Rational, spare: Rational| {
            let from = |x: usize, k: i64| -> Rational {
                let start = ends[x].0 + (ends[x].1 - ends[x].0) * ratio(k as u64, 2);
                let cell = |(each, share, row): &(Rational, Rational, &Vec<u64>)| {
                    let seen = row.iter().zip(&weights[x]).filter(|(&n, _)| n > 0);
                    let logs = seen.map(|(&n, w)| log(&(rat_one() / (rat_one() - s * each * (w - &start)))) * ratio(n, 1));
                    share * &start + logs.sum::<Rational>() / s
                };
                draws[x].iter().map(cell).sum()
            };
            let best = (0..xs).map(|x| (0..3).map(|k| from(x, k)).min().expect("three"));
            best.sum::<Rational>() + spare / s
        };
        fixed += search(&most, &value, miss * ratio(9, 10) / rat_int(choices));
    }

    // Then the sizes of the groups. Each draw counts the effect in its group, which is
    // only known to be inside its limits; but that matters little, as it only comes in
    // with how far the groups are from each other.
    let width: Rational = ends.iter().map(|e| e.1 - e.0).sum();
    if groups.len() > 1 && width > rat_zero() {
        const CENTRES: u64 = 9;
        let bottom: Rational = ends.iter().map(|e| e.0).sum();
        let negative: Vec<Vec<Rational>> = weights.iter().map(|w| w.iter().map(|v| -v).collect()).collect();
        let edge = |rows: &[Vec<Interval>], w: &[Vec<Rational>]| rows.iter().zip(w).map(|(l, w)| least(w, l)).sum::<Rational>();
        let effects: Vec<[Rational; 2]> =
            limits.chunks(xs).map(|rows| [edge(rows, weights), -edge(rows, &negative)]).collect();
        let value = |s: &Rational, spare: Rational| {
            let from = |k: u64| -> Rational {
                let centre = &bottom + &width * ratio(k, CENTRES - 1);
                // this curves upwards, so it is largest at an end
                let excess = |e: &Rational| log(&(rat_one() / (rat_one() - s * (e - &centre)))) / s + &centre - e;
                let group = |(n, e): (&u64, &[Rational; 2])| ratio(*n, all) * excess(&e[0]).max(excess(&e[1]));
                groups.iter().zip(&effects).filter(|(n, _)| **n > 0).map(group).sum()
            };
            (0..CENTRES).map(from).min().expect("some") + spare / (s * ratio(all, 1))
        };
        fixed += search(&width, &value, miss / rat_int(10 * CENTRES as i64));
    }
    let fine = rat_int(1_000_000_000);
    Some((fixed * &fine).ceil() / fine)
}

/// The natural logarithm of `x` > 0, or a little more: less than 1e-25 for any `x` with
/// under a million digits.
fn log(x: &Rational) -> Rational {
    const BITS: usize = 128;
    static TWO: std::sync::OnceLock<BigInt> = std::sync::OnceLock::new();
    // For x = a / b and u = (a - b) / (a + b), log x = 2 (u + u^3 / 3 + u^5 / 5 + ...).
    // With |u| at most 1/3, each step is off by at most a few units in the last place,
    // and what is left out after 50 terms is less than one.
    let series = |a: &BigInt, b: &BigInt| -> BigInt {
        let u: BigInt = ((a - b) << BITS) / (a + b);
        let square: BigInt = (&u * &u) >> BITS;
        let (mut power, mut sum) = (u.clone(), u);
        for k in 1..50 {
            power = (&power * &square) >> BITS;
            sum += &power / (2 * k + 1);
        }
        sum * 2
    };
    // x = 2^twos rest, with the rest between 1/2 and 2
    let twos = x.numer().bits() as i64 - x.denom().bits() as i64;
    let rest = series(&(x.numer() << (-twos).max(0) as usize), &(x.denom() << twos.max(0) as usize));
    let two = TWO.get_or_init(|| series(&2.into(), &1.into()));
    let sum = rest + two * twos + (BigInt::from(1 + twos.abs()) << 20);
    Rational::new(sum, BigInt::from(1) << BITS)
}

/// The effects that a sample does not rule out when treatment and outcome may share
/// unseen causes: [`crate::bounds`] with the sampling error included.
///
/// `counts` go from the instrument to treatment and outcome together, or are
/// [`Counts::drawn`] without one. If the instrument is valid, the range misses the
/// true effect, or the instrument is refuted, at most `miss` of the time in all.
///
/// The two models give chances that the sample does not rule out, instead of the
/// exact data. If the instrument is refuted, `excess` is the least that the
/// combination comes to with such chances.
pub fn effect_bounds(counts: &Counts, effect: &[Vec<Rational>], miss: &Rational) -> Result<Bounds> {
    allowed(miss)?;
    let tail = miss / rat_int((counts.source.size() * ways(counts.target.size())).max(3) as i64);
    let all: Vec<Interval> = counts.rows.iter().flat_map(|row| limits(row, &tail)).collect();
    respond(&counts.source, &counts.target, &all, effect)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{rat_f64, Diagram};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    /// The chance of each number of hits, by the definition.
    fn hits(n: u64, p: &Rational) -> Vec<Rational> {
        let mut out = vec![rat_one()];
        for _ in 0..n {
            let q = rat_one() - p;
            let mut next = vec![rat_zero(); out.len() + 1];
            for (k, v) in out.iter().enumerate() {
                next[k] += v * &q;
                next[k + 1] += v * p;
            }
            out = next;
        }
        out
    }

    #[test]
    fn interval_ends_are_right_to_the_last_step_of_the_grid() {
        for (n, tail) in [(1, r(1, 40)), (7, r(1, 40)), (12, r(1, 200)), (30, r(1, 40)), (30, r(2, 5))] {
            for k in 1..=n {
                let low = lowest(k, n, &tail);
                let chance = |p: &Rational| hits(n, p)[k as usize..].iter().sum::<Rational>();
                assert!(chance(&low) <= tail, "{k} of {n}");
                assert!(chance(&(low + ratio(1, GRID))) > tail, "{k} of {n}");
            }
        }
    }

    #[test]
    fn intervals_match_known_values() {
        let close = |x: &Rational, y: f64| assert!((rat_f64(x) - y).abs() < 2e-6, "{} and {y}", rat_f64(x));
        // nobody in n: the upper end is 1 - (miss / 2)^(1 / n)
        for n in [1u64, 10, 1_000, 1_000_000] {
            let none = proportion(0, n, &r(1, 20)).unwrap();
            assert_eq!(none.low, rat_zero());
            close(&none.high, 1.0 - 0.025f64.powf(1.0 / n as f64));
        }
        // a large sample: close to the normal approximation
        let half = proportion(500_000_000, 1_000_000_000, &r(1, 20)).unwrap();
        close(&half.low, 0.5 - 1.959964 * (0.25f64 / 1e9).sqrt());
        assert_eq!(&half.low + &half.high, rat_one());
        assert_eq!(proportion(0, 0, &r(1, 20)).unwrap(), Interval { low: rat_zero(), high: rat_one() });
        assert!(proportion(3, 2, &r(1, 20)).is_err() && proportion(1, 2, &r(0, 1)).is_err());
        assert!(proportion(1, 2, &r(1, 1)).is_err());
    }

    /// The promise itself, added up over every possible sample.
    #[test]
    fn intervals_hold_the_truth_as_often_as_promised() {
        for miss in [r(1, 20), r(1, 3)] {
            for n in 1..=12 {
                let all: Vec<Interval> = (0..=n).map(|k| proportion(k, n, &miss).unwrap()).collect();
                for p in (0..=60).map(|k| r(k, 60)).chain(all.iter().map(|i| i.low.clone())) {
                    let held: Rational =
                        hits(n, &p).iter().zip(&all).filter(|(_, i)| i.holds(&p)).map(|(c, _)| c).sum();
                    assert!(held >= rat_one() - &miss, "n = {n}, p = {p}: {held}");
                }
            }
        }
    }

    #[test]
    fn logarithms_are_a_little_too_large_at_most() {
        let tiny = Rational::new(1.into(), BigInt::from(10).pow(25));
        let known = |digits: &str| Rational::new(digits.parse().unwrap(), BigInt::from(10).pow(35));
        let last = known("1");
        for (x, digits) in [
            (r(2, 1), "69314718055994530941723212145817656"),
            (r(10, 1), "230258509299404568401799145468436420"),
            (r(1, 3), "-109861228866810969139524523692252570"),
            (r(1001, 1000), "99950033308353316680939892"),
        ] {
            let (low, high) = if digits.len() < 30 { (rat_zero(), r(1, 1000)) } else { (known(digits) - &last, known(digits) + &last) };
            let got = log(&x);
            assert!(low <= got && got <= high + &tiny, "{x}: {got}");
            assert!((rat_f64(&got) - rat_f64(&x).ln()).abs() < 1e-15 * 4.0);
        }
        let g = &mut rng(33);
        for _ in 0..200 {
            let (a, b) = (r(g.random_range(1..1 << 40), g.random_range(1..1 << 40)), r(g.random_range(1..99), 7));
            // log a + log b = log (a b), so none of these is ever too small by much
            let gap = log(&a) + log(&b) - log(&(&a * &b));
            assert!(crate::rat_abs(&gap) < tiny);
            let around = log(&a) + log(&(rat_one() / &a));
            assert!(rat_zero() <= around && around < tiny);
        }
    }

    /// The promise of the limit for a whole sum, on its own and added up over every
    /// possible sample. It is only tested where chances are not certain to be in reach.
    #[test]
    fn limits_for_a_sum_hold_as_often_as_promised() {
        fn samples(cells: usize, n: u64) -> Vec<Vec<u64>> {
            if cells == 1 {
                return vec![vec![n]];
            }
            let with = |c| samples(cells - 1, n - c).into_iter().map(move |s| [vec![c], s].concat());
            (0..=n).flat_map(with).collect()
        }
        let open = vec![vec![Interval { low: rat_zero(), high: rat_one() }; 2]; 2];
        let (mut worst, mut cuts) = (rat_one(), 0);
        for miss in [r(1, 2), r(9, 10)] {
            // two groups with one treatment, and one group with two of them
            for (gs, weights) in [(2, vec![vec![r(0, 1), r(1, 1)]]), (1, vec![vec![r(0, 1), r(1, 1)], vec![r(1, 1), r(0, 1)]])] {
                let xs = weights.len();
                // a limit depends on the sample only, not on the truth
                let all: Vec<(Vec<u64>, Rational)> = samples(4, 14)
                    .into_iter()
                    .map(|s| {
                        let rows: Vec<Vec<u64>> = s.chunks(2).map(<[u64]>::to_vec).collect();
                        let limit = summed(&rows, &weights, &open, &miss).unwrap();
                        (s, limit)
                    })
                    .collect();
                cuts += all.iter().filter(|(_, limit)| *limit < rat_int(xs as i64)).count();
                for p in [[1, 9, 2, 8], [5, 5, 9, 1], [1, 1, 17, 1], [10, 0, 5, 5], [19, 1, 19, 1]] {
                    let p: Vec<Rational> = p.iter().map(|&v| r(v, p.iter().sum())).collect();
                    let within = |c: usize| &p[2 * c + 1] / (&p[2 * c] + &p[2 * c + 1]);
                    let truth: Rational = match gs {
                        2 => &p[1] + &p[3],
                        _ => within(0) + rat_one() - within(1),
                    };
                    let mut held = rat_zero();
                    for (s, limit) in &all {
                        if truth <= *limit {
                            let f = |n: u64| (1..=n).map(|k| ratio(k, 1)).product::<Rational>();
                            held += s.iter().zip(&p).fold(f(14), |c, (&k, p)| (0..k).fold(c, |c, _| c * p) / f(k));
                        }
                    }
                    assert!(held >= rat_one() - &miss, "{p:?} {held}");
                    worst = worst.min(held);
                }
            }
        }
        assert!(cuts > 100, "{cuts} limits say something");
        assert!(worst < rat_one(), "it never misses, so this tested nothing");
    }

    /// Many groups with rare outcomes, drawn at random: the ranges hold, and are within
    /// a few times of what a large sample would give at best.
    #[test]
    fn many_groups_do_not_make_the_range_useless() {
        let g = &mut rng(34);
        let space = Space::numbered("g", 25).unwrap()
            .times(&Space::numbered("x", 2).unwrap()).times(&Space::numbered("y", 2).unwrap());
        for _ in 0..10 {
            let (mut counts, mut sizes, mut effects, mut spread) = (vec![], vec![], vec![], vec![]);
            for _ in 0..25 {
                let share = g.random_range(1.0..30.0);
                let p = [g.random_range(0.001..0.02), g.random_range(0.001..0.02)];
                let mut size = 0.0;
                let mut noise = 0.0;
                for p in p {
                    // a normal draw is close enough to a count of hundreds
                    let n = (share * 1500.0 * g.random_range(0.5..1.5f64)).round();
                    let luck: f64 = (0..12).map(|_| g.random_range(0.0..1.0)).sum::<f64>() - 6.0;
                    let hits = (n * p + luck * (n * p * (1.0 - p)).sqrt()).round().max(0.0);
                    counts.extend([n as u64 - hits as u64, hits as u64]);
                    size += n;
                    noise += p * (1.0 - p) / n;
                }
                sizes.push(size);
                effects.push(p[1] - p[0]);
                spread.push(noise);
            }
            let all: f64 = sizes.iter().sum();
            let truth: f64 = sizes.iter().zip(&effects).map(|(n, e)| n / all * e).sum();
            let usual = 1.96 * sizes.iter().zip(&spread).map(|(n, v)| (n / all).powi(2) * v).sum::<f64>().sqrt();
            let i = adjusted_effect(&Counts::drawn(&space, &counts).unwrap(), "x", "y", &["g"], &difference(), &r(1, 20)).unwrap();
            let (low, high) = (rat_f64(&i.low), rat_f64(&i.high));
            assert!(low <= truth && truth <= high);
            assert!(high - low < 3.0 * 2.0 * usual, "{low} to {high}, usually {usual} each way");
        }
    }

    fn table(rows: &[Vec<u64>]) -> Counts {
        let s = |name, n| Space::numbered(name, n).unwrap();
        Counts::new(&s("row", rows.len()), &s("column", rows[0].len()), rows).unwrap()
    }

    /// Hand the outcomes round to the people in every possible order, and count.
    #[test]
    fn the_exact_test_is_what_shuffling_every_way_gives() {
        fn shuffle(left: &mut [u64], at: usize, groups: &[usize], t: &mut Vec<Vec<u64>>, out: &mut Vec<Vec<Vec<u64>>>) {
            if at == groups.len() {
                return out.push(t.clone());
            }
            for j in 0..left.len() {
                if left[j] > 0 {
                    left[j] -= 1;
                    t[groups[at]][j] += 1;
                    shuffle(left, at + 1, groups, t, out);
                    t[groups[at]][j] -= 1;
                    left[j] += 1;
                }
            }
        }
        let g = &mut rng(30);
        for _ in 0..60 {
            let (n, m) = (g.random_range(1..4), g.random_range(1..4));
            let mut rows = vec![vec![0u64; m]; n];
            (0..g.random_range(0..9)).for_each(|_| rows[g.random_range(0..n)][g.random_range(0..m)] += 1);
            let groups: Vec<usize> =
                (0..n).flat_map(|i| vec![i; rows[i].iter().sum::<u64>() as usize]).collect();
            let mut left: Vec<u64> = (0..m).map(|j| rows.iter().map(|r| r[j]).sum()).collect();
            let mut all = vec![];
            shuffle(&mut left, 0, &groups, &mut vec![vec![0; m]; n], &mut all);
            let often = |t: &Vec<Vec<u64>>| all.iter().filter(|u| *u == t).count();
            let seen = often(&rows);
            let want = ratio(all.iter().filter(|t| often(t) <= seen).count() as u64, all.len() as u64);
            assert_eq!(fisher(&table(&rows)).unwrap(), want, "{rows:?}");
        }
    }

    #[test]
    fn the_exact_test_matches_known_values_and_has_limits() {
        assert_eq!(fisher(&table(&[vec![3, 1], vec![1, 3]])).unwrap(), r(17, 35));
        assert_eq!(fisher(&table(&[vec![5, 0], vec![5, 0]])).unwrap(), rat_one());
        assert_eq!(fisher(&table(&[vec![2, 3]])).unwrap(), rat_one());
        assert!(fisher(&table(&[vec![3_000, 0], vec![0, 3_000]])).is_err());
        assert!(fisher(&table(&vec![vec![20; 5]; 5])).unwrap_err().to_string().contains("tables"));
        assert!(Counts::new(&Space::unit(), &Space::unit(), &[vec![1], vec![2]]).is_err());
        assert!(table(&[vec![1, 1], vec![0, 0]]).frequencies().is_err());
        assert!(Counts::drawn(&Space::numbered("a", 2).unwrap(), &[u64::MAX, 1]).is_err());
    }

    fn difference() -> Vec<Vec<Rational>> {
        vec![vec![r(0, 1), r(-1, 1)], vec![r(0, 1), r(1, 1)]]
    }

    fn world(g: &mut ChaCha8Rng) -> (Diagram, Rational) {
        let two = |name| Space::numbered(name, 2).unwrap();
        let (z, u, x, y) = (two("z"), two("u"), two("x"), two("y"));
        let world = Diagram::new()
            .with(&z, &[], &[vec![r(1, 2), r(1, 2)]]).unwrap()
            .with(&u, &[], random(g, &Space::unit(), &u).kernel().rows()).unwrap()
            .with(&x, &["z", "u"], random(g, &z.times(&u), &x).kernel().rows()).unwrap()
            .with(&y, &["x", "u"], random(g, &x.times(&u), &y).kernel().rows()).unwrap();
        let made = |v| world.set("x", v).unwrap().joint(&["y"]).unwrap().at(0)[1].clone();
        let effect = made("1") - made("0");
        (world, effect)
    }

    /// The promise for both causal ranges, added up over every possible sample of a
    /// few people. `miss` is large, or such samples would never rule anything out.
    #[test]
    fn effect_ranges_hold_the_truth_as_often_as_promised() {
        fn samples(cells: usize, n: u64) -> Vec<Vec<u64>> {
            if cells == 1 {
                return vec![vec![n]];
            }
            let with = |c| samples(cells - 1, n - c).into_iter().map(move |s| [vec![c], s].concat());
            (0..=n).flat_map(with).collect()
        }
        let chance = |p: &[Rational], s: &[u64]| -> Rational {
            let n: u64 = s.iter().sum();
            let f = |n: u64| (1..=n).map(|k| ratio(k, 1)).product::<Rational>();
            s.iter().zip(p).fold(f(n), |c, (&k, p)| (0..k).fold(c, |c, _| c * p) / f(k))
        };
        let g = &mut rng(31);
        let miss = r(9, 10);
        let worlds: Vec<(Diagram, Rational)> = (0..4).map(|_| world(g)).collect();
        // a range depends on the sample only, not on the world
        let space = worlds[0].0.joint(&["u", "x", "y"]).unwrap().target().clone();
        let adjusted: Vec<(Vec<u64>, Interval)> = samples(8, 5)
            .into_iter()
            .map(|s| {
                let counts = Counts::drawn(&space, &s).unwrap();
                let range = adjusted_effect(&counts, "x", "y", &["u"], &difference(), &miss).unwrap();
                (s, range)
            })
            .collect();
        let arms = worlds[0].0.conditional(&["z"], &["x", "y"]).unwrap().arrow;
        let all = samples(4, 3);
        let bounded: Vec<(&Vec<u64>, &Vec<u64>, Bounds)> = all
            .iter()
            .flat_map(|s| all.iter().map(move |t| (s, t)))
            .map(|(s, t)| {
                let counts = Counts::new(arms.source(), arms.target(), &[s.clone(), t.clone()]).unwrap();
                (s, t, effect_bounds(&counts, &difference(), &miss).unwrap())
            })
            .collect();
        for (world, truth) in &worlds {
            let data = world.joint(&["u", "x", "y"]).unwrap();
            assert_eq!(*data.target(), space);
            let held: Rational =
                adjusted.iter().filter(|(_, i)| i.holds(truth)).map(|(s, _)| chance(data.at(0), s)).sum();
            assert!(held >= rat_one() - &miss);

            let data = world.conditional(&["z"], &["x", "y"]).unwrap().arrow;
            assert_eq!((data.source(), data.target()), (arms.source(), arms.target()));
            let mut held = rat_zero();
            for (s, t, range) in &bounded {
                if let Bounds::Between { low, high, .. } = range {
                    if low <= truth && truth <= high {
                        held += chance(data.at(0), s) * chance(data.at(1), t);
                    }
                }
            }
            assert!(held >= rat_one() - &miss);
        }
    }

    /// With more people the ranges close in on what full knowledge would give.
    #[test]
    fn ranges_shrink_to_the_exact_answers() {
        let g = &mut rng(32);
        let mut gaps = 0;
        for _ in 0..10 {
            let (world, truth) = world(g);
            let all = world.joint(&["u", "x", "y"]).unwrap();
            let arms = world.conditional(&["z"], &["x", "y"]).unwrap().arrow;
            let Bounds::Between { low, high, .. } = crate::bounds(&arms, &difference()).unwrap() else { panic!() };
            let scaled = |a: &Arrow, n: u64| {
                let row = |r: &Vec<Rational>| r.iter().map(|p| (p * ratio(n, 1)).round().to_integer().try_into().unwrap()).collect();
                Counts::new(a.source(), a.target(), &a.kernel().rows().iter().map(row).collect::<Vec<_>>()).unwrap()
            };
            let mut before = rat_int(3);
            for n in [100, 10_000, 1_000_000_000] {
                let i = adjusted_effect(&scaled(&all, n), "x", "y", &["u"], &difference(), &r(1, 20)).unwrap();
                assert!(i.holds(&truth));
                assert!(&i.high - &i.low < before);
                before = &i.high - &i.low;
                let b = effect_bounds(&scaled(&arms, n), &difference(), &r(1, 20)).unwrap();
                let Bounds::Between { low: l, high: h, low_model, high_model } = b else { panic!() };
                assert!(l <= low && high <= h);
                for (end, model) in [(&l, &low_model), (&h, &high_model)] {
                    let made = |v| model.set("x", v).unwrap().joint(&["y"]).unwrap().at(0)[1].clone();
                    assert_eq!(*end, made("1") - made("0"));
                    // its chances are ones that the sample allows
                    let gives = model.conditional(&["z"], &["x", "y"]).unwrap().arrow;
                    for (row, counts) in gives.kernel().rows().iter().zip(scaled(&arms, n).rows()) {
                        assert!(limits(counts, &r(1, 320)).iter().zip(row).all(|(l, p)| l.holds(p)));
                    }
                }
                if n > 1_000_000 {
                    // unless there is a group in which everybody, or nobody, has the treatment
                    let groups = world.joint(&["u", "x"]).unwrap();
                    let gap = groups.at(0).chunks(2).any(|g| (g[0] == rat_zero()) != (g[1] == rat_zero()));
                    assert_eq!(before < r(1, 100), !gap);
                    gaps += gap as i32;
                    assert!(&low - &l < r(1, 100) && &h - &high < r(1, 100));
                }
            }
        }
        assert!(0 < gaps && gaps < 10, "{gaps} worlds with a gap");
    }

    #[test]
    fn a_bad_instrument_is_refuted_only_with_enough_people() {
        // the instrument changes the outcome while the treatment stays the same
        let two = |name| Space::numbered(name, 2).unwrap();
        let counts = |n: u64| {
            let rows = [vec![9 * n, n, 0, 0], vec![n, 9 * n, 0, 0]];
            Counts::new(&two("z"), &two("x").times(&two("y")), &rows).unwrap()
        };
        let few = effect_bounds(&counts(1), &difference(), &r(1, 20)).unwrap();
        assert!(matches!(few, Bounds::Between { .. }));
        let Bounds::Refuted { weights, excess } = effect_bounds(&counts(20), &difference(), &r(1, 20)).unwrap() else {
            panic!("not refuted");
        };
        assert!(excess > rat_zero());
        for t in 0..16usize {
            let (takes, ends) = ([t & 1, t >> 1 & 1], [t >> 2 & 1, t >> 3 & 1]);
            let sum: Rational = (0..2).map(|z| &weights[z][takes[z] * 2 + ends[takes[z]]]).sum();
            assert!(sum <= rat_zero());
        }
        let seen = counts(20).frequencies().unwrap();
        let sum: Rational = (0..2).flat_map(|z| (0..4).map(move |k| (z, k))).map(|(z, k)| &weights[z][k] * &seen.at(z)[k]).sum();
        assert!(sum >= excess);
    }

    #[test]
    fn a_group_without_treated_people_widens_the_range() {
        let two = |name| Space::numbered(name, 2).unwrap();
        let space = two("g").times(&two("x")).times(&two("y"));
        let whole = Counts::drawn(&space, &[50; 8]).unwrap();
        let gap = Counts::drawn(&space, &[100, 100, 0, 0, 50, 50, 50, 50]).unwrap();
        let of = |c: &Counts| adjusted_effect(c, "x", "y", &["g"], &difference(), &r(1, 20)).unwrap();
        let (full, gap) = (of(&whole), of(&gap));
        assert!(gap.low < full.low && full.high < gap.high);
        assert!(adjusted_effect(&whole, "x", "x", &[], &difference(), &r(1, 20)).is_err());
        assert!(adjusted_effect(&whole, "x", "q", &[], &difference(), &r(1, 20)).is_err());
        assert!(adjusted_effect(&whole, "x", "y", &[], &[], &r(1, 20)).is_err());
        assert!(adjusted_effect(&whole, "x", "y", &[], &difference(), &r(2, 1)).is_err());
    }
}
