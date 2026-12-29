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

use crate::{rat_zero, Arrow, Bits, Counts, Diagram, Error, HiddenClass, Logistic, ModelClass, Rational, Result, Space};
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

/// How many bits it takes on average to tell the target of a draw that the model has not
/// seen. Each draw is left out in turn, and the model learns from all the others. Less is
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
    fn it_refuses_what_makes_no_sense() {
        let counts = |n: u64| Counts::drawn(&two("a"), &[n, 1]).unwrap();
        let shares = |c: &Counts| c.frequencies();
        assert!(misfit(shares, &counts(3)).is_ok());
        // the second value came once, so without it, it is ruled out
        assert!(unseen(shares, &counts(3)).is_err() && unseen(shares, &counts(0)).is_err());
        assert!(misfit(shares, &Counts::drawn(&two("a"), &[0, 0]).unwrap()).is_err());
        let sure = |c: &Counts| Arrow::state(c.target(), &[rat_int(1), rat_zero()]);
        assert!(misfit(sure, &counts(3)).is_err());
        let other = |_: &Counts| Arrow::uniform(&two("b"));
        assert!(misfit(other, &counts(3)).is_err() && unseen(other, &counts(3)).is_err());
        let class = ModelClass::new().with(&two("a"), &[]).unwrap();
        let split = Counts::new(&two("z"), &two("a"), &[vec![1, 2], vec![2, 1]]).unwrap();
        assert!(class.predict(&split, &r(1, 2)).is_err()); // it knows nothing about z
    }
}
