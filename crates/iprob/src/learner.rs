//! The same questions for every kind of model.
//!
//! Whatever a model is made of, learning turns [`Counts`] of draws from some source to some
//! target into an [`Arrow`] between the two. So any function that does this is a model here,
//! and [`misfit`] and [`unseen`] work for all of them, also for one that you write yourself.
//!
//! If the source is a single point, a model describes everything that is seen. If not, it
//! predicts the target from the source. [`ModelClass::predict`], [`HiddenClass::predict`] and
//! [`Logistic::predict`] can be compared on the same counts, although the first two describe
//! how everything comes about, and the last one only the target.
//!
//! [`check`] says where a model fails, and whether that is more than luck.
//!
//! ```rust
//! use iprob::{misfit, unseen, Arrow, Counts, Logistic, Space};
//! let yes_no = |name| Space::new(name, &["yes", "no"]).unwrap();
//! let people = yes_no("smokes").times(&yes_no("exercises"));
//! let seen = Counts::new(&people, &yes_no("ill"), &[vec![6, 34], vec![15, 25], vec![2, 58], vec![9, 51]]).unwrap();
//!
//! let weights = |c: &Counts| Logistic::predict(c, 0.0);
//! // the same chance for everybody, as a model of one's own
//! let flat = |c: &Counts| {
//!     let ill: u64 = c.rows().iter().map(|r| r[0]).sum();
//!     let all: u64 = c.rows().iter().flatten().sum();
//!     let share = iprob::Rational::new(ill.into(), all.into());
//!     let row = vec![share.clone(), iprob::rat_int(1) - share];
//!     Arrow::new(c.source(), c.target(), &vec![row; c.source().size()])
//! };
//! assert!(misfit(weights, &seen).unwrap().value() < misfit(flat, &seen).unwrap().value());
//! assert!(unseen(weights, &seen).unwrap().value() < unseen(flat, &seen).unwrap().value());
//! ```

use crate::luck::clearest;
use crate::sample::chunk_seed;
use crate::{rat_f64, rat_zero, Arrow, Bits, Counts, Diagram, Error, HiddenClass, Logistic, ModelClass, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// Learn, and check that the result is about the same things.
fn learned(learn: impl Fn(&Counts) -> Result<Arrow>, counts: &Counts) -> Result<Arrow> {
    let arrow = learn(counts)?;
    if arrow.source() != counts.source() || arrow.target() != counts.target() {
        return Err(Error::Malformed("the learned arrow is not between the spaces of the counts".into()));
    }
    Ok(arrow)
}

/// The cells with draws in them, as row, column and number.
fn cells(counts: &Counts) -> Result<(Vec<(usize, usize, u64)>, u64)> {
    let row = |(x, row): (usize, &Vec<u64>)| row.iter().enumerate().map(|(y, &n)| (x, y, n)).collect::<Vec<_>>();
    let cells: Vec<_> = counts.rows().iter().enumerate().flat_map(row).filter(|c| c.2 > 0).collect();
    let draws = cells.iter().map(|c| c.2).sum();
    if draws == 0 {
        return Err(Error::Malformed("there are no draws".into()));
    }
    Ok((cells, draws))
}

fn ruled_out() -> Error {
    Error::Malformed("the model rules out something that was drawn, so no number of bits is enough".into())
}

/// How far a learned model is from the draws that it was learned from: how many bits each
/// of them counts against it, on average.
///
/// If the model learns the likeliest arrow of its kind, that is the distance to the nearest
/// one, as in [`ModelClass::gap`]. A richer model always looks better here, so compare
/// different ones with [`unseen`]. It is an error if the model rules out something that was
/// drawn.
pub fn misfit(learn: impl Fn(&Counts) -> Result<Arrow>, counts: &Counts) -> Result<Bits> {
    let (cells, draws) = cells(counts)?;
    let arrow = learned(learn, counts)?;
    let term = |&(x, y, n): &(usize, usize, u64)| {
        let (chance, all) = (&arrow.at(x)[y], counts.rows()[x].iter().sum::<u64>());
        if *chance == rat_zero() {
            return Err(ruled_out());
        }
        Ok((Rational::new(n.into(), draws.into()), Rational::new(n.into(), all.into()) / chance))
    };
    Ok(Bits::sum(cells.iter().map(term).collect::<Result<Vec<_>>>()?))
}

/// How many bits it takes on average to tell the target of a draw, given its source, that the
/// model has not seen. ([`ModelClass::unseen`] counts all variables, so do not compare the two.) Each draw is left out in turn, and the model learns from all the others. Less is
/// better, and any models can be compared on the same counts.
///
/// Draws that are alike are done together, so the model learns once for each cell with draws
/// in it. **A model that was made up after looking at the draws is flattered**, as it has seen
/// them all in that way. It should not rule anything out for good: if it does, and that is what was left
/// out, the result is an error. **A small difference can be luck.** And the same function
/// must give the same arrow for the same counts, so a search needs a fixed seed.
pub fn unseen(learn: impl Fn(&Counts) -> Result<Arrow> + Sync, counts: &Counts) -> Result<Bits> {
    let (cells, draws) = cells(counts)?;
    if draws < 2 {
        return Err(Error::Malformed("it takes at least two draws to leave one out".into()));
    }
    let term = |&(x, y, n): &(usize, usize, u64)| {
        let mut rows = counts.rows().to_vec();
        rows[x][y] -= 1;
        let arrow = learned(&learn, &Counts::new(counts.source(), counts.target(), &rows)?)?;
        let chance = &arrow.at(x)[y];
        if *chance == rat_zero() {
            return Err(ruled_out());
        }
        Ok((Rational::new(n.into(), draws.into()), chance.recip()))
    };
    Ok(Bits::sum(cells.par_iter().map(term).collect::<Result<Vec<_>>>()?))
}

/// Where a model is off, and how often luck alone gives as much. See [`check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    /// How far the model is from the draws, as in [`misfit`].
    pub misfit: Bits,
    /// How often a sample from the model itself is at least as far from what is learned
    /// from it. This is an estimate.
    pub luck: Rational,
    /// The same for each point of the source with draws, in their order. The bits add up to
    /// `misfit`.
    pub cases: Vec<Place>,
}

/// One point of the source, in a [`Check`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    /// The point.
    pub label: String,
    /// What it adds to the misfit.
    pub bits: Bits,
    /// How often luck alone gives at least that, here.
    pub luck: Rational,
}

impl Check {
    /// The places where the model fails by more than luck, the clearest first. If the model is
    /// right, there is one at most about `miss` of the time, however many places there are
    /// (Holm).
    ///
    /// With too few samples it can never find any: no chance is below one over `samples + 1`,
    /// and for 8 places and a `miss` of 1/20, one of them needs 1/160.
    pub fn fails(&self, miss: &Rational) -> Vec<&Place> {
        clearest(self.cases.iter().map(|c| (&c.luck, c)).collect(), miss)
    }

    /// The misfit as plain text, with the places that add most to it first.
    pub fn describe(&self) -> String {
        let mut out = format!("{} from the sample, luck {:.4}\n", self.misfit, rat_f64(&self.luck));
        let mut cases: Vec<&Place> = self.cases.iter().collect();
        cases.sort_by(|a, b| b.bits.value().total_cmp(&a.bits.value()));
        for c in cases {
            out += &format!("  {}, luck {:.4}: {}\n", c.bits, rat_f64(&c.luck), c.label);
        }
        out
    }
}

/// Where a model fails, and whether that is more than luck.
///
/// This learns from the counts, draws `samples` new ones of the same size from what was
/// learned, and learns from each of those again. If the model were right, the misfit of the
/// real counts would look like theirs.
///
/// **The chances are not exact**, unlike those of [`crate::Independence::luck`]: what was
/// learned stands in for the truth, which nobody knows. In trials with weights, diagrams and
/// hidden groups, a right model came out below 1/20 in 5 to 7 of 100 samples, and less often
/// if there were only a few hundred draws of something rare. The draws have to be independent, and a model that was made up after
/// looking at them passes too easily. That a model passes does not show that it is right.
///
/// The number of draws from each point of the source is kept. If the source is a single point,
/// there is only one place. Move variables from the target to the source to see more.
/// `learn` should give the likeliest arrow, or one close to it.
pub fn check(learn: impl Fn(&Counts) -> Result<Arrow> + Sync, counts: &Counts, samples: usize, seed: u64) -> Result<Check> {
    if samples == 0 {
        return Err(Error::Malformed("it takes at least one sample".into()));
    }
    let (cells, draws) = cells(counts)?;
    let arrow = learned(&learn, counts)?;
    let totals: Vec<u64> = counts.rows().iter().map(|r| r.iter().sum()).collect();
    let used: Vec<usize> = (0..totals.len()).filter(|&x| totals[x] > 0).collect();
    let decimals = |a: &Arrow| -> Vec<Vec<f64>> { used.iter().map(|&x| a.at(x).iter().map(rat_f64).collect()).collect() };
    // For each place, what it adds to the misfit.
    let far = |rows: &[Vec<u64>], arrow: &[Vec<f64>]| -> Vec<f64> {
        let place = |(&x, chances): (&usize, &Vec<f64>)| {
            let term = |(&n, q): (&u64, &f64)| if n == 0 { 0.0 } else { n as f64 * (n as f64 / totals[x] as f64 / q).log2() };
            rows[x].iter().zip(chances).map(term).sum::<f64>() / draws as f64
        };
        used.iter().zip(arrow).map(place).collect()
    };
    let chances = decimals(&arrow);
    let seen = far(counts.rows(), &chances);
    let again = |i: usize| -> Result<Vec<f64>> {
        let g = &mut ChaCha8Rng::seed_from_u64(chunk_seed(seed, i));
        let mut rows = vec![vec![0; counts.target().size()]; totals.len()];
        used.iter().zip(&chances).for_each(|(&x, chances)| rows[x] = drawn(g, totals[x], chances));
        let arrow = learned(&learn, &Counts::new(counts.source(), counts.target(), &rows)?)?;
        Ok(far(&rows, &decimals(&arrow)))
    };
    let others: Vec<Vec<f64>> = (0..samples).into_par_iter().map(again).collect::<Result<_>>()?;
    // Arrows can be rounded to millionths. Differences from that must not count.
    let luck = |seen: f64, other: &dyn Fn(&Vec<f64>) -> f64| {
        let as_far = others.iter().filter(|o| other(o) >= seen - 1e-9).count();
        Rational::new((as_far + 1).into(), (samples + 1).into())
    };
    let bits = |x: usize| {
        Bits::sum(cells.iter().filter(|c| c.0 == x).map(|&(_, y, n)| {
            (Rational::new(n.into(), draws.into()), Rational::new(n.into(), totals[x].into()) / &arrow.at(x)[y])
        }))
    };
    if cells.iter().any(|&(x, y, _)| arrow.at(x)[y] == rat_zero()) {
        return Err(ruled_out());
    }
    let place = |(k, &x): (usize, &usize)| Place { label: counts.source().label(x), bits: bits(x), luck: luck(seen[k], &|o| o[k]) };
    let cases: Vec<Place> = used.iter().enumerate().map(place).collect();
    let misfit = cases.iter().fold(Bits::default(), |sum, c| sum.plus(&c.bits));
    Ok(Check { misfit, luck: luck(seen.iter().sum(), &|o| o.iter().sum()), cases })
}

/// How often each thing comes in `n` draws. The time grows with how often it is not the
/// likeliest one.
fn drawn(g: &mut ChaCha8Rng, n: u64, chances: &[f64]) -> Vec<u64> {
    let mut order: Vec<usize> = (0..chances.len()).collect();
    order.sort_by(|&a, &b| chances[a].total_cmp(&chances[b]));
    let last = order.pop().expect("a space has a point");
    let (mut out, mut left, mut rest) = (vec![0; chances.len()], n, chances.iter().sum::<f64>());
    for y in order {
        // of those that are left, jump from one hit to the next
        let miss = (-chances[y] / rest).ln_1p(); // also right if the chance is tiny
        let mut at = 0u64;
        while chances[y] > 0.0 {
            at = at.saturating_add(((g.random::<f64>().ln() / miss) as u64).saturating_add(1));
            if at > left {
                break;
            }
            out[y] += 1;
        }
        left -= out[y];
        rest -= chances[y];
    }
    out[last] = left;
    out
}

/// The draws with what they came from, as draws from one population.
fn together(counts: &Counts) -> Result<Counts> {
    Counts::drawn(&counts.source().times(counts.target()), &counts.rows().concat())
}

/// What a model of everything says about the target, given the source.
fn read_off(model: &Diagram, counts: &Counts) -> Result<Arrow> {
    let names = |space: &Space| (0..space.factors()).map(|k| space.only(k).name()).collect::<Vec<_>>();
    let (from, to) = (names(counts.source()), names(counts.target()));
    let from: Vec<&str> = from.iter().map(String::as_str).collect();
    let to: Vec<&str> = to.iter().map(String::as_str).collect();
    Ok(model.conditional(&from, &to)?.arrow)
}

impl ModelClass {
    /// Learn a model of everything with [`ModelClass::learn_counts`], and read off what it
    /// says about the target of the counts, given their source. Together these must be
    /// variables of the class. If the source is a single point, this is the joint
    /// distribution of the target.
    pub fn predict(&self, counts: &Counts, extra: &Rational) -> Result<Arrow> {
        read_off(&self.learn_counts(&together(counts)?, extra)?, counts)
    }
}

impl HiddenClass {
    /// As [`ModelClass::predict`], with [`HiddenClass::learn_counts`]. What is hidden is
    /// inferred from the source.
    pub fn predict(&self, counts: &Counts, extra: &Rational, tries: usize, seed: u64) -> Result<Arrow> {
        read_off(&self.learn_counts(&together(counts)?, extra, tries, seed)?, counts)
    }
}

impl Logistic {
    /// The table of the best weights, with [`Logistic::fit_counts`]. It is rounded to about a
    /// millionth, but nothing is ruled out.
    pub fn predict(counts: &Counts, price: f64) -> Result<Arrow> {
        Self::fit_counts(counts, price)?.model.table(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use crate::rat_int;
    use rand::Rng;

    fn two(name: &str) -> Space {
        Space::numbered(name, 2).unwrap()
    }

    /// Any class on a, b and c.
    fn class(g: &mut rand_chacha::ChaCha8Rng) -> ModelClass {
        let names = ["a", "b", "c"];
        (0..3).fold(ModelClass::new(), |class, at| {
            let causes: Vec<&str> = names[..at].iter().copied().filter(|_| g.random_bool(0.5)).collect();
            class.with(&two(names[at]), &causes).unwrap()
        })
    }

    #[test]
    fn for_diagrams_it_is_what_they_know_exactly() {
        let g = &mut rng(81);
        let all = two("a").times(&two("b")).times(&two("c"));
        for _ in 0..40 {
            let class = class(g);
            let often: Vec<u64> = (0..8).map(|_| [0, 1, 2, 9][g.random_range(0..4)] + 1).collect();
            let counts = Counts::drawn(&all, &often).unwrap();
            let extra = r(1, g.random_range(1..4));
            let predict = |c: &Counts| class.predict(c, &extra);
            assert_eq!(unseen(predict, &counts).unwrap(), class.unseen(&counts, &extra).unwrap());
            let nearest = |c: &Counts| class.predict(c, &rat_zero());
            assert_eq!(misfit(nearest, &counts).unwrap(), class.gap(&counts.frequencies().unwrap()).unwrap().total());

            // Predicting c from a and b, and telling a and b first, is telling everything.
            let pairs = two("a").times(&two("b"));
            let split = Counts::new(&pairs, &two("c"), &often.chunks(2).map(<[u64]>::to_vec).collect::<Vec<_>>()).unwrap();
            let first = Counts::drawn(&all, &often).unwrap();
            let before = |c: &Counts| class.predict(c, &extra)?.then(&Arrow::wires(&all, &[0, 1])?);
            let mut told = vec![];
            for (i, &n) in often.iter().enumerate() {
                let mut rest = first.rows()[0].clone();
                rest[i] -= 1;
                let there = before(&Counts::drawn(&all, &rest).unwrap()).unwrap();
                told.push((r(n as i64, often.iter().sum::<u64>() as i64), there.at(0)[i / 2].recip()));
            }
            assert_eq!(unseen(predict, &split).unwrap().plus(&Bits::sum(told)), class.unseen(&counts, &extra).unwrap());
        }
    }

    #[test]
    fn hidden_groups_agree_with_their_own_score() {
        let class = HiddenClass::mixture(&two("g"), &[two("a"), two("b"), two("c")]).unwrap();
        let all = two("a").times(&two("b")).times(&two("c"));
        let counts = Counts::drawn(&all, &[30, 9, 7, 12, 6, 11, 10, 40]).unwrap();
        let own = class.unseen(&counts, &r(1, 2), 5, 3).unwrap();
        let general = unseen(|c: &Counts| class.predict(c, &r(1, 2), 5, 3), &counts).unwrap().value();
        assert!((own - general).abs() < 1e-5, "{own} {general}"); // rounded to millionths
    }

    /// With one choice as input, weights can give any table. Then they are frequencies.
    #[test]
    fn weights_agree_with_a_table_where_they_can_say_the_same() {
        let (from, to) = (Space::numbered("x", 4).unwrap(), Space::numbered("y", 3).unwrap());
        let rows = [vec![5, 9, 2], vec![3, 3, 8], vec![20, 4, 4], vec![2, 7, 7]];
        let counts = Counts::new(&from, &to, &rows).unwrap();
        let table = |c: &Counts| Ok(c.frequencies().unwrap());
        let weights = |c: &Counts| Logistic::predict(c, 0.0);
        assert_eq!(misfit(table, &counts).unwrap(), Bits::default());
        assert!(misfit(weights, &counts).unwrap().value().abs() < 1e-9);
        let (a, b) = (unseen(table, &counts).unwrap().value(), unseen(weights, &counts).unwrap().value());
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }

    #[test]
    fn samples_have_the_right_chances() {
        let g = &mut rng(82);
        for chances in [vec![0.02, 0.9, 0.08], vec![0.5, 0.5, 0.0], vec![0.3, 0.3, 0.4], vec![1.0, 0.0, 0.0]] {
            let (n, rounds) = (50u64, 20_000);
            let (mut sum, mut squares) = ([0.0; 3], [0.0; 3]);
            for _ in 0..rounds {
                let out = drawn(g, n, &chances);
                assert_eq!(out.iter().sum::<u64>(), n);
                (0..3).for_each(|k| { sum[k] += out[k] as f64; squares[k] += (out[k] as f64).powi(2) });
            }
            for (k, p) in chances.iter().enumerate() {
                let (mean, var) = (n as f64 * p, n as f64 * p * (1.0 - p));
                let (m, v) = (sum[k] / rounds as f64, squares[k] / rounds as f64 - (sum[k] / rounds as f64).powi(2));
                assert!((m - mean).abs() <= 5.0 * (var / rounds as f64).sqrt(), "{m} {mean}");
                assert!((v - var).abs() <= 0.06 * var + 1e-9, "{v} {var}");
            }
        }
    }

    #[test]
    fn a_check_finds_where_a_model_fails() {
        // the inputs add up, except in the last row
        let from = two("a").times(&Space::numbered("b", 3).unwrap());
        let counts = Counts::new(&from, &two("y"), &[vec![100, 300], vec![200, 200], vec![100, 300], vec![100, 300], vec![200, 200], vec![300, 100]]).unwrap();
        let weights = |c: &Counts| Logistic::predict(c, 0.0);
        let found = check(weights, &counts, 199, 1).unwrap();
        assert_eq!(found, check(weights, &counts, 199, 1).unwrap());
        assert_eq!(found.misfit, misfit(weights, &counts).unwrap());
        assert_eq!(found.luck, r(1, 200));
        assert!(!found.fails(&r(1, 20)).is_empty());
        // a table can say everything, so nothing is off
        let table = check(|c: &Counts| c.frequencies(), &counts, 99, 1).unwrap();
        assert!(table.luck == r(1, 1) && table.fails(&r(1, 20)).is_empty() && table.misfit == Bits::default());
        // the same if rounding is all there is
        let one = Counts::new(&Space::numbered("x", 3).unwrap(), &two("y"), &[vec![5, 90], vec![31, 11], vec![7, 9]]).unwrap();
        assert_eq!(check(weights, &one, 99, 1).unwrap().luck, r(1, 1));
    }

    /// Shuffling is exact, and with many draws both must say the same.
    #[test]
    fn a_check_agrees_with_shuffling() {
        let (g, n) = (&mut rng(83), 999);
        let class = ModelClass::new().with(&two("a"), &[]).unwrap().with(&two("b"), &["a"]).unwrap().with(&two("c"), &["b"]).unwrap();
        let from = two("b").times(&two("a"));
        for _ in 0..12 {
            let rows: Vec<Vec<u64>> = (0..4).map(|x| (0..2).map(|_| 150 + 40 * (x / 2) + g.random_range(0..60)).collect()).collect();
            let counts = Counts::new(&from, &two("c"), &rows).unwrap();
            let p = rat_f64(&check(|c: &Counts| class.predict(c, &rat_zero()), &counts, n, 1).unwrap().luck);
            let claim = crate::Independence { a: "c".into(), b: "a".into(), given: vec!["b".into()] };
            let q = rat_f64(&claim.luck(&together(&counts).unwrap(), n, 2).unwrap());
            assert!((p - q).abs() < 0.03 + 5.0 * (2.0 * q * (1.0 - q) / n as f64).sqrt(), "{p} {q}");
        }
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let counts = |n: u64| Counts::drawn(&two("a"), &[n, 1]).unwrap();
        let shares = |c: &Counts| c.frequencies();
        assert!(misfit(shares, &counts(3)).is_ok());
        // the second value came once, so without it, it is ruled out
        assert!(unseen(shares, &counts(3)).is_err() && unseen(shares, &counts(0)).is_err());
        assert!(misfit(shares, &Counts::drawn(&two("a"), &[0, 0]).unwrap()).is_err());
        let sure = |c: &Counts| Arrow::state(c.target(), &[rat_int(1), rat_zero()]);
        assert!(misfit(sure, &counts(3)).is_err() && check(sure, &counts(3), 9, 1).is_err());
        assert!(check(shares, &counts(3), 0, 1).is_err());
        let other = |_: &Counts| Arrow::uniform(&two("b"));
        assert!(misfit(other, &counts(3)).is_err() && unseen(other, &counts(3)).is_err());
        let class = ModelClass::new().with(&two("a"), &[]).unwrap();
        let split = Counts::new(&two("z"), &two("a"), &[vec![1, 2], vec![2, 1]]).unwrap();
        assert!(class.predict(&split, &r(1, 2)).is_err()); // it knows nothing about z
    }

    /// Something nearly impossible hardly ever comes, however small its chance is.
    #[test]
    fn nearly_impossible_things_are_not_drawn() {
        let g = &mut rng(3);
        for tiny in [1e-9, 1e-16, 1e-17, 1e-21, 1e-300, f64::MIN_POSITIVE, 5e-324] {
            assert_eq!(drawn(g, 1000, &[0.5, 0.5, tiny])[2], 0, "{tiny}");
        }
        let counts = Counts::new(&two("s"), &Space::numbered("t", 3).unwrap(), &[vec![6, 4, 0], vec![4, 6, 0]]).unwrap();
        let luck = |zeros: usize| {
            let tiny: Rational = format!("1/1{}", "0".repeat(zeros)).parse().unwrap();
            let same = |c: &Counts| {
                let sum = |y: usize| Rational::from_integer(c.rows().iter().map(|r| r[y]).sum::<u64>().into()) + &tiny;
                let all: Rational = (0..3).map(sum).sum();
                Arrow::new(c.source(), c.target(), &vec![(0..3).map(|y| sum(y) / &all).collect::<Vec<_>>(); 2])
            };
            check(same, &counts, 199, 1).unwrap().luck
        };
        assert_eq!(luck(12), luck(20));
        assert!(luck(20) > r(3, 10));
    }
}
