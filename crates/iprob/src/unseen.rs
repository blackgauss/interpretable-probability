//! How well a class of models does on draws that it has not seen.
//!
//! A model that was learned from a sample can fall short of the truth for two reasons. Its
//! shape may be too simple, so that even the best model of the class is some way off. And
//! the sample is small, so that what was learned is not the best model of the class. More
//! links make the first part smaller, but there is more to learn, so they mostly make the
//! second one larger. A class that leaves out something real can therefore do better.
//!
//! [`ModelClass::shortfall`] gives both parts, if the truth is known. If there is only a
//! sample, [`ModelClass::unseen`] leaves out each draw in turn, learns from the others and
//! sees how well that does. That estimates each class fairly, but the smallest of several
//! noisy numbers can be the smallest by luck, and [`ModelClass::test`] is a check on that.
//!
//! ```rust
//! use iprob::{Arrow, ModelClass, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let two = |name| Space::new(name, &["no", "yes"]).unwrap();
//! let (tea, sleep) = (two("tea"), two("sleep"));
//! let apart = ModelClass::new().with(&tea, &[]).unwrap().with(&sleep, &[]).unwrap();
//! let linked = ModelClass::new().with(&tea, &[]).unwrap().with(&sleep, &["tea"]).unwrap();
//!
//! // Tea does help a little: 55% sleep well with it, and 45% without.
//! let truth = Arrow::state(&tea.times(&sleep), &[r(11, 40), r(9, 40), r(9, 40), r(11, 40)]).unwrap();
//! let short = |class: &ModelClass, days| class.shortfall(&truth, days, &r(1, 2)).unwrap().total();
//! assert!(short(&apart, 30) < short(&linked, 30)); // too few days to learn how much
//! assert!(short(&apart, 300) > short(&linked, 300));
//! ```

use crate::bits::share;
use crate::{rat_f64, rat_int, rat_zero, Arrow, Bits, Counts, Error, ModelClass, Rational, Result, Space};
use std::collections::BTreeMap;

/// How far a learned model is from the truth on average, in bits for each new draw. See
/// [`ModelClass::shortfall`].
#[derive(Debug, Clone, PartialEq)]
pub struct Shortfall {
    /// What even the best model of the class misses. More draws do not help.
    pub shape: Bits,
    /// What is lost because the best model has to be learned from a sample. It is rounded.
    pub sample: f64,
}

impl Shortfall {
    /// Both together.
    pub fn total(&self) -> f64 {
        self.shape.value() + self.sample
    }
}

fn some_extra(extra: &Rational) -> Result<()> {
    if *extra <= rat_zero() {
        // One draw of something that was never seen would count without limit.
        return Err(Error::Malformed("the extra counts must be more than 0".into()));
    }
    Ok(())
}

impl ModelClass {
    /// How far a model is from the truth, on average over all samples of so many `draws` from
    /// it, if it is learned with [`ModelClass::learn_counts`] and this `extra`.
    ///
    /// Nothing is simulated: how often each thing comes up is binomial, and the average is
    /// summed over that. `extra` must be more than 0, and no arrow may be shared, as its
    /// counts from several places are not binomial.
    pub fn shortfall(&self, truth: &Arrow, draws: u64, extra: &Rational) -> Result<Shortfall> {
        const MOST: u64 = 1 << 40;
        some_extra(extra)?;
        if draws > MOST {
            return Err(Error::Malformed(format!("there are more than {MOST} draws")));
        }
        if self.same.iter().enumerate().any(|(at, &first)| at != first) {
            return Err(Error::Malformed("an arrow is shared, and its counts are not binomial".into()));
        }
        let shape = self.gap(truth)?.total();
        let extra = rat_f64(extra);
        let space = truth.target();
        let mut sample = 0.0;
        for (name, causes) in self.causes() {
            let picks: Vec<usize> = causes.iter().chain([&name]).map(|n| space.factor(n)).collect::<Result<_>>()?;
            let own = space.only(*picks.last().expect("the variable itself")).size();
            let often = share(truth.at(0), space, &picks);
            for row in often.chunks(own) {
                let total: Rational = row.iter().sum();
                if total == rat_zero() {
                    continue;
                }
                // The best model gives p / total, and the learned one (k + extra) / (n + own * extra).
                let rows = mean_log(draws, rat_f64(&total), own as f64 * extra);
                for p in row.iter().filter(|p| **p > rat_zero()).map(rat_f64) {
                    sample += p * (rows - mean_log(draws, p, extra));
                }
            }
        }
        Ok(Shortfall { shape, sample: sample / std::f64::consts::LN_2 })
    }

    /// How many bits it takes on average to tell a draw that the model has not seen, using a
    /// model of this class that was learned from all the others. Less is better.
    ///
    /// This counts **all variables of the draw**. For how well one of them can be told from the
    /// others, use [`crate::unseen()`] with [`ModelClass::predict`]. The two are not comparable.
    ///
    /// Each draw is left out in turn, exactly and without chance. On average over samples,
    /// this is what a model learned from one draw less needs for a new one: the uncertainty
    /// of the truth itself, and [`ModelClass::shortfall`]. The first is the same for all
    /// classes with the same variables, so the differences show which class predicts better.
    /// **A small difference can be luck**, above all if the sample is small or what matters is
    /// rare. The same goes for choosing `extra`.
    ///
    /// `counts` are independent draws from one population ([`Counts::drawn`]), at least 2, of
    /// at least these variables. It says nothing about draws from another one, or from a time
    /// when the chances have changed.
    pub fn unseen(&self, counts: &Counts, extra: &Rational) -> Result<Bits> {
        some_extra(extra)?;
        let variables = &self.shape.variables;
        let cases = counts.cases(&variables.iter().map(|v| &v.space).collect::<Vec<&Space>>())?;
        let draws: u64 = cases.iter().map(|(_, often)| often).sum();
        if draws < 2 {
            return Err(Error::Malformed("it takes at least two draws to leave one out".into()));
        }
        // For each arrow, how often each row was used, and with which value.
        type Row = (usize, usize);
        let used = |case: &[usize]| -> Vec<(Row, usize)> {
            let row = |at: usize| variables[at].causes.iter().fold(0, |k, &c| k * variables[c].space.size() + case[c]);
            (0..case.len()).map(|at| ((self.same[at], row(at)), case[at])).collect()
        };
        let (mut rows, mut cells): (BTreeMap<Row, u64>, BTreeMap<(Row, usize), u64>) = Default::default();
        for (case, often) in &cases {
            for cell in used(case) {
                *rows.entry(cell.0).or_default() += often;
                *cells.entry(cell).or_default() += often;
            }
        }
        let mut terms: BTreeMap<Rational, u64> = BTreeMap::new();
        for (case, often) in &cases {
            let own = used(case); // a shared arrow can be used several times by one draw
            for (at, cell) in own.iter().enumerate() {
                let row = rows[&cell.0] - own.iter().filter(|o| o.0 == cell.0).count() as u64;
                let hits = cells[cell] - own.iter().filter(|o| *o == cell).count() as u64;
                let whole = |n: u64| Rational::from_integer(n.into());
                let all = whole(row) + extra * rat_int(variables[at].space.size() as i64);
                *terms.entry(all / (whole(hits) + extra)).or_default() += often;
            }
        }
        Ok(Bits::sum(terms.into_iter().map(|(of, often)| (Rational::new(often.into(), draws.into()), of))))
    }
}

/// The average of `ln((k + extra) / (n * p))`, where `k` counts how many of `n` draws have
/// something of chance `p`. For `n = 0`, the `n` is left out.
fn mean_log(n: u64, p: f64, extra: f64) -> f64 {
    if n == 0 {
        return (extra / p).ln();
    }
    let middle = n as f64 * p;
    let log = |k: u64| ((k as f64 - middle + extra) / middle).ln_1p();
    if p >= 1.0 {
        return log(n);
    }
    // Go up and down from the likeliest number, until what is left does not count.
    let odds = p / (1.0 - p);
    let start = ((n as f64 + 1.0) * p).min(n as f64) as u64;
    let (mut sum, mut weight) = (log(start), 1.0);
    let (mut k, mut w) = (start, 1.0);
    while k < n && w > 1e-20 {
        w *= (n - k) as f64 / (k + 1) as f64 * odds;
        k += 1;
        sum += w * log(k);
        weight += w;
    }
    (k, w) = (start, 1.0);
    while k > 0 && w > 1e-20 {
        w *= k as f64 / (n - k + 1) as f64 / odds;
        k -= 1;
        sum += w * log(k);
        weight += w;
    }
    sum / weight
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::change;
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    const NAMES: [&str; 3] = ["a", "b", "c"];

    fn class(g: &mut ChaCha8Rng, sizes: &[usize], share: bool) -> ModelClass {
        let mut out = ModelClass::new();
        for (at, &n) in sizes.iter().enumerate() {
            let space = Space::numbered(NAMES[at], n).unwrap();
            let causes: Vec<&str> = NAMES[..at].iter().copied().filter(|_| g.random_bool(0.5)).collect();
            let same = NAMES[..at].iter().find_map(|l| out.with_same(&space, &causes, l).ok());
            out = match same {
                Some(same) if share => same,
                _ => out.with(&space, &causes).unwrap(),
            };
        }
        out
    }

    fn all(sizes: &[usize]) -> Space {
        sizes.iter().zip(NAMES).fold(Space::unit(), |s, (&n, name)| s.times(&Space::numbered(name, n).unwrap()))
    }

    /// Every sample of `n` draws, with its chance.
    fn samples(truth: &Arrow, n: u64) -> Vec<(Rational, Counts)> {
        let p = truth.at(0);
        let mut out = vec![(r(1, 1), vec![], n)];
        for (i, p) in p.iter().enumerate() {
            let last = i + 1 == truth.target().size();
            let mut next = vec![];
            for (chance, counts, left) in out {
                let mut chance: Rational = chance;
                for k in 0..=left {
                    if k > 0 {
                        chance = chance * p * r((left - k + 1) as i64, k as i64);
                    }
                    if !last || k == left {
                        let counts: Vec<u64> = [&counts[..], &[k]].concat();
                        next.push((chance.clone(), counts, left - k));
                    }
                }
            }
            out = next;
        }
        out.into_iter().map(|(p, c, _)| (p, Counts::drawn(truth.target(), &c).unwrap())).collect()
    }

    fn away(truth: &Arrow, model: &crate::Diagram) -> f64 {
        change(&model.joint(&NAMES[..truth.target().factors()]).unwrap(), truth).unwrap().bits().unwrap().value()
    }

    #[test]
    fn the_shortfall_is_the_average_over_every_sample() {
        let g = &mut rng(61);
        for round in 0..24 {
            let sizes = [vec![2, 2], vec![2, 3], vec![2, 2, 2]][round % 3].clone();
            let (class, truth) = (class(g, &sizes, false), random(g, &Space::unit(), &all(&sizes)));
            let extra = [r(1, 2), r(1, 1), r(1, 7)][round / 3 % 3].clone();
            for n in [0, 1, 4] {
                let every = samples(&truth, n);
                assert_eq!(every.iter().map(|s| &s.0).sum::<Rational>(), r(1, 1));
                let mean: f64 = every.iter().map(|(p, s)| rat_f64(p) * away(&truth, &class.learn_counts(s, &extra).unwrap())).sum();
                let short = class.shortfall(&truth, n, &extra).unwrap();
                assert!((short.total() - mean).abs() < 1e-10, "{n} {short:?} {mean}");
                assert_eq!(short.shape, class.gap(&truth).unwrap().total());
            }
        }
    }

    #[test]
    fn leaving_out_is_what_a_new_draw_takes() {
        let g = &mut rng(62);
        for round in 0..12 {
            let sizes = [vec![2, 2], vec![2, 3], vec![2, 2, 2]][round % 3].clone();
            let (class, truth) = (class(g, &sizes, false), random(g, &Space::unit(), &all(&sizes)));
            let extra = r(1, 1 + round as i64 % 3);
            let own = Bits::sum(truth.at(0).iter().filter(|p| **p > rat_zero()).map(|p| (p.clone(), p.recip()))).value();
            let mean: f64 = samples(&truth, 4).iter().map(|(p, s)| rat_f64(p) * class.unseen(s, &extra).unwrap().value()).sum();
            let short = class.shortfall(&truth, 3, &extra).unwrap().total();
            assert!((mean - own - short).abs() < 1e-10, "{mean} {own} {short}");
        }
    }

    #[test]
    fn it_leaves_out_one_by_one() {
        let g = &mut rng(63);
        let mut shared = 0;
        for round in 0..60 {
            let sizes = [vec![2, 2, 2], vec![3, 3, 3], vec![2, 3, 2]][round % 3].clone();
            let class = class(g, &sizes, round % 2 == 0);
            shared += class.same.iter().enumerate().any(|(at, &s)| at != s) as usize;
            let space = all(&sizes);
            let often: Vec<u64> = (0..space.size()).map(|_| [0, 0, 1, 2, 9][g.random_range(0..5)]).collect();
            let draws: u64 = often.iter().sum();
            let extra = r(1, 1 + round as i64 % 4);
            let mut terms = vec![];
            for (i, &n) in often.iter().enumerate().filter(|(_, n)| **n > 0) {
                let mut rest = often.clone();
                rest[i] -= 1;
                let model = class.learn_counts(&Counts::drawn(&space, &rest).unwrap(), &extra).unwrap();
                terms.push((r(n as i64, draws as i64), model.joint(&NAMES).unwrap().at(0)[i].recip()));
            }
            assert_eq!(class.unseen(&Counts::drawn(&space, &often).unwrap(), &extra).unwrap(), Bits::sum(terms));
        }
        assert!(shared > 10, "{shared}");
    }

    /// With many draws, each parameter costs half a unit of `1 / draws`, in natural logarithms.
    #[test]
    fn in_large_samples_only_the_number_of_parameters_counts() {
        let g = &mut rng(64);
        for _ in 0..10 {
            let sizes = [2, 3, 2];
            let (class, truth) = (class(g, &sizes, false), random(g, &Space::unit(), &all(&sizes)));
            let used = truth.at(0).iter().all(|p| *p > rat_zero());
            for n in [1_000_000u64, 1 << 36] {
                let short = class.shortfall(&truth, n, &r(1, 2)).unwrap().sample * 2.0 * n as f64 * std::f64::consts::LN_2;
                assert!(!used || (short / class.parameters() as f64 - 1.0).abs() < 0.01, "{short} {}", class.parameters());
            }
        }
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let two = |name| Space::numbered(name, 2).unwrap();
        let class = ModelClass::new().with(&two("a"), &[]).unwrap();
        let (truth, half) = (Arrow::uniform(&two("a")).unwrap(), r(1, 2));
        let counts = |n: u64| Counts::drawn(&two("a"), &[n, 0]).unwrap();
        assert!(class.shortfall(&truth, 5, &rat_zero()).is_err() && class.shortfall(&truth, 1 << 41, &half).is_err());
        assert!(class.unseen(&counts(5), &rat_zero()).is_err() && class.unseen(&counts(1), &half).is_err());
        assert!(class.unseen(&counts(2), &half).is_ok());
        let chain = ModelClass::chain(&two("day"), 3).unwrap();
        let days = [1, 2, 3].iter().fold(Space::unit(), |s, k| s.times(&Space::numbered(&format!("day {k}"), 2).unwrap()));
        assert!(chain.shortfall(&Arrow::uniform(&days).unwrap(), 5, &half).is_err());
        // a sure thing is learned too
        let sure = Arrow::state(&two("a"), &[r(1, 1), r(0, 1)]).unwrap();
        assert!((class.shortfall(&sure, 9, &half).unwrap().sample - (10f64 / 9.5).log2()).abs() < 1e-12);
    }
}
