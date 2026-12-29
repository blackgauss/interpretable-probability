//! How sure a sample can make you: intervals and tests from counts.
//!
//! The rest of the library starts from known chances. Here only [`Counts`] are
//! known, of independent draws, and every statement holds for any sample size and
//! whatever the true chances are. Nothing relies on the sample being large.
//!
//! An [`Interval`] comes from a procedure with a promise. `miss` is how often you
//! accept being wrong: with `miss` 1/20, whatever the truth, at least 19 samples
//! in 20 give an interval that holds it. That is a promise about the procedure,
//! made before the data are seen; it is not a probability about one interval.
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

    /// The share of each thing among the draws: the likeliest arrow, though not a
    /// certain one. Every row needs at least one draw.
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
    let size = |picks: &[usize]| Arrow::wires(space, picks).map(|w| w.target().size());
    let (gs, xs, ys) = (size(&picks[..by.len()])?, size(&[picks[by.len()]])?, size(&[picks[by.len() + 1]])?);
    if effect.len() != xs {
        return Err(Error::SizeMismatch { got: effect.len(), want: xs });
    }
    if let Some(row) = effect.iter().find(|row| row.len() != ys) {
        return Err(Error::SizeMismatch { got: row.len(), want: ys });
    }
    let sizes: Vec<usize> = picks.iter().map(|&k| size(&[k])).collect::<Result<_>>()?;
    let mut table = vec![vec![0u64; ys]; gs * xs];
    for (i, &count) in counts.rows[0].iter().enumerate() {
        let at = space.split(i);
        let cell = picks.iter().zip(&sizes).fold(0, |c, (&k, &n)| c * n + at[k]);
        table[cell / ys][cell % ys] += count;
    }
    // Share the misses among everything that has to be right at once. A treatment
    // whose outcomes all weigh the same needs no chances.
    let matters = effect.iter().filter(|w| w.iter().any(|v| *v != w[0])).count();
    let tail = miss / rat_int((ways(gs) + gs * matters * ways(ys)).max(3) as i64);
    let groups: Vec<u64> = table.chunks(xs).map(|rows| rows.iter().flatten().sum()).collect();
    let groups = limits(&groups, &tail);
    let rows: Vec<Vec<Interval>> = table.iter().map(|row| limits(row, &tail)).collect();
    let low = |sign: i64| {
        let weights: Vec<Vec<Rational>> =
            effect.iter().map(|w| w.iter().map(|v| v * rat_int(sign)).collect()).collect();
        let inside: Vec<Rational> =
            rows.chunks(xs).map(|rows| rows.iter().zip(&weights).map(|(l, w)| least(w, l)).sum()).collect();
        least(&inside, &groups)
    };
    Ok(Interval { low: low(1), high: -low(-1) })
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
        for _ in 0..4 {
            let (world, truth) = world(g);
            let data = world.joint(&["u", "x", "y"]).unwrap();
            let held: Rational = samples(8, 5)
                .iter()
                .filter(|s| {
                    let counts = Counts::drawn(data.target(), s).unwrap();
                    adjusted_effect(&counts, "x", "y", &["u"], &difference(), &miss).unwrap().holds(&truth)
                })
                .map(|s| chance(data.at(0), s))
                .sum();
            assert!(held >= rat_one() - &miss);

            let data = world.conditional(&["z"], &["x", "y"]).unwrap().arrow;
            let all = samples(4, 3);
            let mut held = rat_zero();
            for (s, t) in all.iter().flat_map(|s| all.iter().map(move |t| (s, t))) {
                let counts = Counts::new(data.source(), data.target(), &[s.clone(), t.clone()]).unwrap();
                if let Bounds::Between { low, high, .. } = effect_bounds(&counts, &difference(), &miss).unwrap() {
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
