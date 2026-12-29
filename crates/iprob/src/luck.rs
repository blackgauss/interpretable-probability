//! Whether a gap between a model and a sample is more than luck.
//!
//! [`ModelClass::gap`] says how far a class is from the data, and which of the things it
//! takes for granted that comes from. In a sample each of them is a little off, even if it
//! is true. [`Independence::luck`] says how often luck alone gives at least such a distance,
//! and [`ModelClass::test`] does that for all of them.
//!
//! If two variables are independent among the cases that are alike in some others, then
//! shuffling one of them among those cases changes nothing. So the sample is one of many
//! shuffled ones, and as likely to be the most extreme as any other. This needs no large
//! sample, and nothing has to be known about the chances.
//!
//! ```rust
//! use iprob::{Counts, ModelClass, Rational, Space};
//! let two = |name| Space::new(name, &["no", "yes"]).unwrap();
//! let (tea, sleep) = (two("tea"), two("sleep"));
//! let apart = ModelClass::new().with(&tea, &[]).unwrap().with(&sleep, &[]).unwrap();
//!
//! // Tea and sleep go together as often in both samples, but the second is 10 times as large.
//! let seen = |n: u64| Counts::drawn(&tea.times(&sleep), &[6 * n, 4 * n, 4 * n, 6 * n]).unwrap();
//! let miss = Rational::new(1.into(), 20.into());
//! assert!(apart.test(&seen(1), 999, 1).unwrap().ruled_out(&miss).is_empty());
//! let test = apart.test(&seen(10), 999, 1).unwrap();
//! assert_eq!(test.ruled_out(&miss)[0].rule.to_string(), "sleep and tea are independent");
//! ```

use crate::sample::chunk_seed;
use crate::{rat_f64, rat_int, Assumption, Counts, Error, Gap, Independence, ModelClass, Rational, Result, Rule, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// How often two variables had each pair of values, among cases that are alike.
struct Group {
    /// The side with less to draw comes first.
    rows: Vec<u64>,
    columns: Vec<u64>,
}

impl Group {
    fn new(table: &[Vec<u64>]) -> Self {
        let rows: Vec<u64> = table.iter().map(|r| r.iter().sum()).collect();
        let columns: Vec<u64> = (0..table[0].len()).map(|v| table.iter().map(|r| r[v]).sum()).collect();
        let most = |side: &[u64]| side.iter().copied().max().unwrap_or(0);
        if most(&rows) >= most(&columns) { Self { rows, columns } } else { Self { rows: columns, columns: rows } }
    }

    /// The sum of [`weight`] over a table with these totals, in which the pairs were formed
    /// at random. The largest row gets what the others leave.
    fn shuffled(&self, g: &mut ChaCha8Rng) -> f64 {
        let last = (0..self.rows.len()).max_by_key(|&u| self.rows[u]).expect("a space has a point");
        let mut left = self.columns.clone();
        let mut all: u64 = left.iter().sum();
        let mut sum = 0.0;
        for (_, &n) in self.rows.iter().enumerate().filter(|(u, _)| *u != last) {
            let mut row = vec![0; left.len()];
            for _ in 0..n {
                let mut at = g.random_range(0..all);
                let v = left.iter().position(|&l| if at < l { true } else { at -= l; false }).expect("some are left");
                left[v] -= 1;
                row[v] += 1;
                all -= 1;
            }
            sum += row.into_iter().map(weight).sum::<f64>();
        }
        sum + left.into_iter().map(weight).sum::<f64>()
    }
}

/// With fixed totals, the distance from independence grows with the sum of these.
fn weight(n: u64) -> f64 {
    if n == 0 { 0.0 } else { n as f64 * (n as f64).ln() }
}

impl Independence {
    /// How often luck alone would give a sample at least as far from this independence, if
    /// it were true. The distance is that of [`ModelClass::gap`].
    ///
    /// The answer is at most 1/20 in at most 1 of 20 samples in which it is true, and
    /// likewise for any other level, however few `shuffles` there are. But it is never less
    /// than one over `shuffles + 1`, so many are needed to be very sure. The same `seed` gives
    /// the same answer.
    ///
    /// `counts` are independent draws from one population ([`Counts::drawn`]) of at least
    /// these variables. **Many draws from the same person are not independent.** The time
    /// grows with the shuffles and with how many draws do not have the commonest value.
    pub fn luck(&self, counts: &Counts, shuffles: usize, seed: u64) -> Result<Rational> {
        if shuffles == 0 {
            return Err(Error::Malformed("it takes at least one shuffle".into()));
        }
        let names: Vec<&String> = self.given.iter().chain([&self.a, &self.b]).collect();
        if (1..names.len()).any(|i| names[..i].contains(&names[i])) {
            return Err(Error::Malformed("the variables must be different ones".into()));
        }
        let space = counts.target();
        let spaces: Vec<Space> = names.iter().map(|n| Ok(space.only(space.factor(n)?))).collect::<Result<_>>()?;
        let known = self.given.len();
        let mut tables: BTreeMap<Vec<usize>, Vec<Vec<u64>>> = BTreeMap::new();
        for (case, n) in counts.cases(&spaces.iter().collect::<Vec<_>>())? {
            let table = tables.entry(case[..known].to_vec());
            let table = table.or_insert_with(|| vec![vec![0; spaces[known + 1].size()]; spaces[known].size()]);
            table[case[known]][case[known + 1]] += n;
        }
        let seen: f64 = tables.values().flatten().flatten().map(|&n| weight(n)).sum();
        // A shuffle that comes out the same has to count, whatever the rounding does.
        let enough = seen - 1e-12 * (1.0 + seen);
        let groups: Vec<Group> = tables.values().map(|t| Group::new(t)).collect();
        let as_far = (0..shuffles)
            .into_par_iter()
            .filter(|&i| {
                let g = &mut ChaCha8Rng::seed_from_u64(chunk_seed(seed, i));
                groups.iter().map(|group| group.shuffled(g)).sum::<f64>() >= enough
            })
            .count();
        Ok(Rational::new((as_far + 1).into(), (shuffles + 1).into()))
    }
}

/// Those of several tested things whose chance is small enough, the clearest first, so that
/// anything true is among them at most `miss` of the time (Holm).
pub(crate) fn clearest<'a, T>(mut tested: Vec<(&Rational, &'a T)>, miss: &Rational) -> Vec<&'a T> {
    tested.sort_by(|a, b| a.0.cmp(b.0));
    let n = tested.len();
    let clear = |(k, (chance, _)): &(usize, (&Rational, &'a T))| *chance * rat_int((n - k) as i64) <= *miss;
    tested.into_iter().enumerate().take_while(clear).map(|(_, (_, thing))| thing).collect()
}

/// What [`ModelClass::test`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Test {
    gap: Gap,
    chances: Vec<Option<Rational>>,
}

impl ModelClass {
    /// How far this class is from a sample, and for each thing that it takes for granted, how
    /// often luck alone would give at least that. See [`Independence::luck`].
    ///
    /// That two variables are made by the same arrow is not tested: the places where an arrow
    /// is used can depend on each other, and then shuffling them is no longer fair.
    pub fn test(&self, counts: &Counts, shuffles: usize, seed: u64) -> Result<Test> {
        let gap = self.gap(&counts.frequencies()?)?;
        // The same seed for each, so that a claim gets the same answer in every class.
        let chance = |part: &Assumption| match &part.rule {
            Rule::Independent(i) => i.luck(counts, shuffles, seed).map(Some),
            Rule::Same { .. } => Ok(None),
        };
        let chances = gap.parts().iter().map(chance).collect::<Result<_>>()?;
        Ok(Test { gap, chances })
    }
}

impl Test {
    /// The distance and its parts.
    pub fn gap(&self) -> &Gap {
        &self.gap
    }

    /// For each part of the gap, how often luck alone would give at least that. `None` if it
    /// was not tested.
    pub fn chances(&self) -> &[Option<Rational>] {
        &self.chances
    }

    /// What the sample rules out, the clearest first. At most `miss` of the time, anything
    /// true is among it, however many things were tested (Holm).
    ///
    /// The rest is not shown to be true.
    pub fn ruled_out(&self, miss: &Rational) -> Vec<&Assumption> {
        let tested = self.chances.iter().zip(self.gap.parts());
        clearest(tested.filter_map(|(c, part)| c.as_ref().map(|c| (c, part))).collect(), miss)
    }

    /// The parts of the gap as plain text, with the chance of each.
    pub fn describe(&self) -> String {
        let mut out = format!("{} from the sample\n", self.gap.total());
        for (part, chance) in self.gap.parts().iter().zip(&self.chances) {
            let luck = match chance {
                Some(c) => format!("luck {:.4}", rat_f64(c)),
                None => "not tested".into(),
            };
            out += &format!("  {} against, {luck}: {}\n", part.bits, part.rule);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use crate::{rat_one, rat_zero};

    fn space(sizes: &[usize]) -> Space {
        sizes.iter().zip(["g", "x", "y"]).fold(Space::unit(), |s, (&n, name)| s.times(&Space::numbered(name, n).unwrap()))
    }

    fn claim() -> Independence {
        Independence { a: "y".into(), b: "x".into(), given: vec!["g".into()] }
    }

    fn choose(n: u64, k: u64) -> f64 {
        (0..k).map(|i| (n - i) as f64 / (i + 1) as f64).product()
    }

    /// The chance over all shuffles of two tables of 2 by 2, one by one.
    fn exactly(tables: [[u64; 4]; 2]) -> f64 {
        let ways = |[a, b, c, d]: [u64; 4]| -> Vec<(f64, f64)> {
            let (row, column, all) = (a + b, a + c, a + b + c + d);
            ((row + column).saturating_sub(all)..=row.min(column))
                .map(|a| {
                    let sum = [a, row - a, column - a, all + a - row - column].map(weight).iter().sum();
                    (choose(column, a) * choose(all - column, row - a) / choose(all, row), sum)
                })
                .collect()
        };
        let seen: f64 = tables.iter().flatten().map(|&n| weight(n)).sum();
        let (one, two) = (ways(tables[0]), ways(tables[1]));
        let pairs = one.iter().flat_map(|a| two.iter().map(move |b| (a.0 * b.0, a.1 + b.1)));
        pairs.filter(|(_, sum)| *sum >= seen - 1e-9).map(|(p, _)| p).sum::<f64>().min(1.0)
    }

    #[test]
    fn it_agrees_with_adding_up_all_shuffles() {
        let g = &mut rng(51);
        let mut apart = 0;
        for round in 0..40 {
            let tables = [0, 1].map(|_| [0; 4].map(|_| g.random_range(0..[4, 12, 30][round % 3])));
            if tables.iter().any(|t| t.iter().sum::<u64>() == 0) {
                continue;
            }
            let counts = Counts::drawn(&space(&[2, 2, 2]), &tables.concat()).unwrap();
            let (p, all) = (rat_f64(&claim().luck(&counts, 19_999, round as u64).unwrap()), exactly(tables));
            // five standard errors
            assert!((p - all).abs() < 5.0 * (all * (1.0 - all) / 2e4).sqrt() + 2e-4, "{p} {all} {tables:?}");
            apart += (all < 0.05) as usize;
        }
        assert!(apart > 3, "{apart}");
    }

    #[test]
    fn it_keeps_its_promise_and_sees_what_is_there() {
        // y depends on g, and x does too. With `extra`, y also depends on x.
        let g = &mut rng(52);
        let whole = space(&[2, 3, 2]);
        let mut sample = |n: u64, extra: f64| {
            let mut cells = vec![0; 12];
            for _ in 0..n {
                let c = g.random_range(0..2usize);
                let x = if g.random_bool(0.6) { c } else { g.random_range(0..3) };
                let y = g.random_bool([0.05, 0.4][c] + if x == 2 { extra } else { 0.0 }) as usize;
                cells[c * 6 + x * 2 + y] += 1;
            }
            Counts::drawn(&whole, &cells).unwrap()
        };
        for (n, shuffles) in [(15, 19), (60, 99), (400, 19)] {
            let low = (0..1000).filter(|&s| claim().luck(&sample(n, 0.0), shuffles, s).unwrap() <= r(1, 20)).count();
            assert!(low <= 85, "{low} of 1000 with {n}"); // 50 are allowed, and 35 more are 5 standard errors
        }
        let seen = (0..100).filter(|&s| claim().luck(&sample(1000, 0.25), 99, s).unwrap() <= r(1, 20)).count();
        assert!(seen > 90, "{seen}");
    }

    #[test]
    fn a_class_is_tested_part_by_part() {
        let two = |name| Space::numbered(name, 2).unwrap();
        let (a, b, c) = (two("a"), two("b"), two("c"));
        // a and b go together, and c has nothing to do with them
        let counts = Counts::drawn(&a.times(&b).times(&c), &[40, 40, 10, 10, 10, 10, 40, 40]).unwrap();
        let class = [&a, &b, &c].into_iter().fold(ModelClass::new(), |m, s| m.with(s, &[]).unwrap());
        let test = class.test(&counts, 999, 7).unwrap();
        assert_eq!(test, class.test(&counts, 999, 7).unwrap());
        assert_eq!(test.gap(), &class.gap(&counts.frequencies().unwrap()).unwrap());
        assert_eq!(test.chances(), [Some(r(1, 1000)), Some(rat_one()), Some(rat_one())]);
        let out = test.ruled_out(&r(1, 20));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].rule.to_string(), "b and a are independent");
        // the same claim gets the same answer in another class, and on its own
        let linked = ModelClass::new().with(&a, &[]).unwrap().with(&b, &["a"]).unwrap().with(&c, &[]).unwrap();
        assert_eq!(linked.test(&counts, 999, 7).unwrap().chances(), &test.chances()[1..]);
        let Rule::Independent(claim) = &out[0].rule else { panic!() };
        assert_eq!(test.chances()[0], Some(claim.luck(&counts, 999, 7).unwrap()));
        // three were tested, so 1/1000 is not enough for 1/500
        assert!(test.ruled_out(&r(1, 500)).is_empty() && test.ruled_out(&r(3, 1000)).len() == 1);
        assert!(test.ruled_out(&rat_zero()).is_empty());

        let chain = ModelClass::chain(&two("day"), 3).unwrap();
        let days = [1, 2, 3].iter().fold(Space::unit(), |s, k| s.times(&Space::numbered(&format!("day {k}"), 2).unwrap()));
        let test = chain.test(&Counts::drawn(&days, &[9, 1, 2, 5, 3, 4, 1, 8]).unwrap(), 99, 1).unwrap();
        assert_eq!(test.chances().iter().filter(|c| c.is_none()).count(), 1);
        assert!(test.describe().contains("not tested: day 3 given day 2 behaves as day 2 given day 1"));
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let counts = Counts::drawn(&space(&[2, 2, 2]), &[1; 8]).unwrap();
        assert!(claim().luck(&counts, 0, 1).is_err());
        assert!(Independence { b: "y".into(), ..claim() }.luck(&counts, 9, 1).is_err());
        assert!(Independence { b: "z".into(), ..claim() }.luck(&counts, 9, 1).is_err());
        let two = Counts::new(&Space::numbered("w", 2).unwrap(), &space(&[2, 2, 2]), &vec![vec![1; 8]; 2]).unwrap();
        assert!(claim().luck(&two, 9, 1).is_err());
        // where nothing can be shuffled, everything is luck
        let one = Counts::drawn(&space(&[2, 2, 2]), &[5, 0, 0, 0, 0, 0, 0, 3]).unwrap();
        assert_eq!(claim().luck(&one, 9, 1).unwrap(), rat_one());
    }
}
