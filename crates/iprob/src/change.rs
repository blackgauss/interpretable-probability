//! Change of measure: one distribution as a reweighting of another.
//!
//! [`change`] compares two distributions on the same space. Where the first can land,
//! the second is a multiple of it, and that multiple is the *ratio* (the likelihood
//! ratio, importance weight or Radon-Nikodym derivative). Where the first cannot land
//! there is nothing to multiply, and what the second puts there is *lost*: no reweighting
//! of the first can show it. [`reweigh`] goes the other way, from weights to a
//! distribution.
//!
//! | from | to | the ratio |
//! |---|---|---|
//! | the prior | the posterior | how likely the data are at each point, over the average |
//! | data in one state | data in the other | what the most powerful test looks at |
//! | what is seen | what an intervention would do | 1 over the chance of the treatment |
//! | the people asked | everyone | the survey weight |
//!
//! It fits with [`crate::given()`]: through a view, the ratio becomes its own conditional mean.
//! And a conditional mean is itself such a ratio, since weighing a distribution by
//! `f >= 0` multiplies what a view shows by `E[f | view] / E[f]`.
//!
//! ```rust
//! use iprob::{change, rat_int, Arrow, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let age = Space::new("age", &["young", "old"]).unwrap();
//! let asked = Arrow::state(&age, &[r(4, 5), r(1, 5)]).unwrap();
//! let everyone = Arrow::state(&age, &[r(1, 2), r(1, 2)]).unwrap();
//!
//! let weights = change(&asked, &everyone).unwrap();
//! assert_eq!(weights.ratio(1), Some(&r(5, 2))); // each old answer counts 5/2 times
//! assert_eq!(weights.mean(&[rat_int(0), rat_int(1)]).unwrap(), r(1, 2));
//! assert_eq!(weights.worth(), r(16, 25)); // 100 answers are worth 64
//! ```

use crate::explain::table;
use crate::{rat_one, rat_zero, Arrow, Error, Rational, Result};

/// How to get from one distribution to another by reweighting. See [`change`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    from: Arrow,
    to: Arrow,
    /// 0 where `from` cannot land.
    ratios: Vec<Rational>,
}

/// The change of measure from one distribution to another on the same space.
pub fn change(from: &Arrow, to: &Arrow) -> Result<Change> {
    let (mu, nu) = (from.measure()?, to.measure()?);
    // the same points, not only as many of them
    from.agrees(to, &Arrow::identity(from.source())?)?;
    let ratio = |(p, q): (&Rational, &Rational)| if *p == rat_zero() { rat_zero() } else { q / p };
    let ratios = mu.weights().iter().zip(nu.weights()).map(ratio).collect();
    Ok(Change { from: from.clone(), to: to.clone(), ratios })
}

/// The distribution in which every point counts `weights` times as much as in `state`,
/// scaled to add to 1.
pub fn reweigh(state: &Arrow, weights: &[Rational]) -> Result<Arrow> {
    let mu = state.measure()?;
    if weights.len() != mu.n() {
        return Err(Error::SizeMismatch { got: weights.len(), want: mu.n() });
    }
    if let Some(bad) = weights.iter().find(|w| **w < rat_zero()) {
        return Err(Error::Malformed(format!("a weight cannot be negative, like {bad}")));
    }
    let total = mu.expectation(weights);
    if total == rat_zero() {
        return Err(Error::Malformed("every point that can occur has weight 0".into()));
    }
    let new: Vec<Rational> = mu.weights().iter().zip(weights).map(|(p, w)| p * w / &total).collect();
    Arrow::state(state.target(), &new)
}

impl Change {
    /// The distribution that is reweighted.
    pub fn from(&self) -> &Arrow {
        &self.from
    }

    /// The one it should become.
    pub fn to(&self) -> &Arrow {
        &self.to
    }

    /// How many times as likely the point `x` becomes. `None` if it cannot occur at the
    /// start, or if there is no such point.
    pub fn ratio(&self, x: usize) -> Option<&Rational> {
        let start = self.from.at(0).get(x)?;
        (*start != rat_zero()).then(|| &self.ratios[x])
    }

    /// How much of the new distribution lies where the old one cannot land. Reweighting
    /// gives the new one exactly if this is 0.
    pub fn lost(&self) -> Rational {
        self.missing().map(|x| &self.to.at(0)[x]).sum()
    }

    fn missing(&self) -> impl Iterator<Item = usize> + '_ {
        let (from, to) = (self.from.at(0), self.to.at(0));
        (0..from.len()).filter(|&x| from[x] == rat_zero() && to[x] != rat_zero())
    }

    /// The mean of `f` under the new distribution, as a weighted mean under the old one.
    /// An error if that takes a value of `f` at a point which the old one never shows.
    pub fn mean(&self, f: &[Rational]) -> Result<Rational> {
        if f.len() != self.ratios.len() {
            return Err(Error::SizeMismatch { got: f.len(), want: self.ratios.len() });
        }
        if let Some(x) = self.missing().find(|&x| f[x] != rat_zero()) {
            return Err(Error::Malformed(format!(
                "`{}` never occurs at the start, so no reweighting can say what it adds",
                self.from.target().label(x)
            )));
        }
        Ok(self.from.at(0).iter().zip(&self.ratios).zip(f).map(|((p, w), v)| p * w * v).sum())
    }

    /// What one observation from the old distribution is worth, compared with one from
    /// the new: 1 over the mean square of the ratio. It is 1 if nothing changes, small if
    /// a few observations have to speak for many, and 0 if something is lost. It is the
    /// usual rule of thumb for the size of a weighted sample, not a guarantee.
    pub fn worth(&self) -> Rational {
        if self.missing().next().is_some() {
            return rat_zero();
        }
        let square: Rational = self.from.at(0).iter().zip(&self.ratios).map(|(p, w)| p * w * w).sum();
        rat_one() / square
    }

    /// The same change, seen through a view. If nothing is lost, the new ratio is the
    /// conditional mean of the old one given the view.
    pub fn through(&self, view: &Arrow) -> Result<Change> {
        change(&self.from.then(view)?, &self.to.then(view)?)
    }

    /// Both distributions and the ratio as a table, in plain text.
    pub fn describe(&self) -> String {
        let space = self.from.target();
        let mut rows = vec![[space.name().as_str(), "from", "to", "ratio"].map(String::from).to_vec()];
        rows.extend((0..space.size()).map(|x| {
            let (from, to) = (&self.from.at(0)[x], &self.to.at(0)[x]);
            let ratio = match self.ratio(x) {
                Some(ratio) => ratio.to_string(),
                None if *to == rat_zero() => "-".into(),
                None => "lost".into(),
            };
            vec![space.label(x), from.to_string(), to.to_string(), ratio]
        }));
        format!("{}\nLost: {}. Worth of one observation: {}.\n", table(&rows), self.lost(), self.worth())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use crate::{adjust, given, most_powerful_test, rat_int, sufficient, Comparison, Diagram, Space};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn values(g: &mut ChaCha8Rng, n: usize, low: i64) -> Vec<Rational> {
        (0..n).map(|_| rat_int(g.random_range(low..7))).collect()
    }

    fn state(g: &mut ChaCha8Rng, a: &Space) -> Arrow {
        random(g, &Space::unit(), a)
    }

    #[test]
    fn it_rebuilds_the_new_distribution_and_says_what_it_cannot() {
        let g = &mut rng(81);
        let (mut whole, mut partly) = (0, 0);
        for _ in 0..120 {
            let a = space(g, "a");
            let (p, q) = (state(g, &a), state(g, &a));
            let c = change(&p, &q).unwrap();
            let mut lost = rat_zero();
            for x in 0..a.size() {
                match c.ratio(x) {
                    Some(w) => assert_eq!(&p.at(0)[x] * w, q.at(0)[x]),
                    None => lost += &q.at(0)[x],
                }
            }
            assert_eq!(c.lost(), lost);
            let f = values(g, a.size(), 1); // nowhere 0
            if lost == rat_zero() {
                whole += 1;
                assert_eq!(reweigh(&p, &c.ratios).unwrap(), q);
                assert_eq!(c.mean(&f).unwrap(), q.measure().unwrap().expectation(&f));
                assert!(c.worth() > rat_zero() && c.worth() <= rat_one());
                assert_eq!(c.worth() == rat_one(), p == q);
            } else {
                partly += 1;
                assert!(c.mean(&f).is_err());
                assert_eq!(c.worth(), rat_zero());
            }
        }
        assert!(whole > 20 && partly > 20, "{whole} whole, {partly} partly");
    }

    #[test]
    fn steps_multiply_and_going_back_divides() {
        let g = &mut rng(82);
        for _ in 0..80 {
            let a = space(g, "a");
            let p = state(g, &a);
            let step = |g: &mut ChaCha8Rng, p: &Arrow| reweigh(p, &values(g, a.size(), 1)).unwrap();
            let q = step(g, &p);
            let s = step(g, &q);
            let (first, second) = (change(&p, &q).unwrap(), change(&q, &s).unwrap());
            let (both, back) = (change(&p, &s).unwrap(), change(&q, &p).unwrap());
            for x in (0..a.size()).filter(|&x| p.at(0)[x] != rat_zero()) {
                assert_eq!(first.ratio(x).unwrap() * second.ratio(x).unwrap(), *both.ratio(x).unwrap());
                assert_eq!(first.ratio(x).unwrap() * back.ratio(x).unwrap(), rat_one());
            }
        }
    }

    #[test]
    fn through_a_view_it_is_conditional_expectation() {
        let g = &mut rng(83);
        for _ in 0..80 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let (p, view) = (state(g, &a), random(g, &a, &b));
            let q = reweigh(&p, &values(g, a.size(), 1)).unwrap();
            let c = change(&p, &q).unwrap();
            let (seen, ratio) = (c.through(&view).unwrap(), given(&p, &view, &c.ratios).unwrap());
            // a coarser view makes two distributions harder to tell apart
            assert!(seen.worth() >= c.worth());
            // E_q[f | view] = E_p[ratio f | view] / E_p[ratio | view]
            let f = values(g, a.size(), 1);
            let weighed: Vec<Rational> = f.iter().zip(&c.ratios).map(|(f, w)| f * w).collect();
            let (new, top) = (given(&q, &view, &f).unwrap(), given(&p, &view, &weighed).unwrap());
            // and a conditional mean is a ratio
            let (plain, by_f) = (given(&p, &view, &f).unwrap(), reweigh(&p, &f).unwrap());
            let as_ratio = change(&p, &by_f).unwrap().through(&view).unwrap();
            for y in 0..b.size() {
                assert_eq!(seen.ratio(y), ratio.at(y));
                assert_eq!(new.at(y).cloned(), top.at(y).map(|t| t / ratio.at(y).unwrap()));
                assert_eq!(plain.at(y).cloned(), as_ratio.ratio(y).map(|w| w * plain.mean()));
            }
        }
    }

    #[test]
    fn learning_and_testing_are_cases_of_it() {
        let g = &mut rng(84);
        let (mut enough, mut not) = (0, 0);
        for _ in 0..150 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            // from prior to posterior: how likely the data are, over the average
            let (prior, model) = (state(g, &a), random(g, &a, &b));
            let (back, evidence) = (model.invert(&prior).unwrap(), prior.then(&model).unwrap());
            for y in (0..b.size()).filter(|y| !back.impossible.contains(y)) {
                let learned = change(&prior, &Arrow::state(&a, back.arrow.at(y)).unwrap()).unwrap();
                assert_eq!(learned.lost(), rat_zero());
                for x in (0..a.size()).filter(|&x| prior.at(0)[x] != rat_zero()) {
                    assert_eq!(*learned.ratio(x).unwrap(), &model.at(x)[y] / &evidence.at(0)[y]);
                }
            }
            // the best test rejects at the highest ratios, and where the null cannot land
            let two = random(g, &Space::numbered("state", 2).unwrap(), &b);
            let (null, other) = (Arrow::state(&b, two.at(0)).unwrap(), Arrow::state(&b, two.at(1)).unwrap());
            let c = change(&null, &other).unwrap();
            let test = most_powerful_test(&two, &r(g.random_range(0..21), 20)).unwrap();
            for x in (0..b.size()).filter(|&x| other.at(0)[x] != rat_zero()) {
                match c.ratio(x) {
                    None => assert_eq!(test.at(x)[1], rat_one()),
                    Some(low) => {
                        for y in (0..b.size()).filter(|&y| c.ratio(y).is_some_and(|high| high > low)) {
                            assert!(test.at(x)[1] == rat_zero() || test.at(y)[1] == rat_one());
                        }
                    }
                }
            }
            // a statistic is enough exactly if it still shows the ratio to the average
            let labels: Vec<usize> = (0..b.size()).map(|_| g.random_range(0..2)).collect();
            let sort = Arrow::function(&b, &Space::numbered("sort", 2).unwrap(), |x| labels[x]).unwrap();
            let average = Arrow::uniform(two.source()).unwrap().then(&two).unwrap();
            let c = change(&average, &null).unwrap();
            let seen = c.through(&sort).unwrap();
            let same = (0..b.size()).all(|x| c.ratio(x).is_none_or(|w| Some(w) == seen.ratio(labels[x])));
            assert_eq!(same, matches!(sufficient(&two, &sort).unwrap(), Comparison::Imitates(_)));
            if same { enough += 1 } else { not += 1 }
        }
        assert!(enough > 20 && not > 20, "{enough} enough, {not} not");
    }

    /// From what is seen to what an intervention would do: the ratio is 1 over the chance
    /// of the treatment in the group, and something is lost exactly when `adjust` refuses.
    #[test]
    fn stepping_in_is_a_case_of_it() {
        let g = &mut rng(85);
        let (mut found, mut refused) = (0, 0);
        for _ in 0..80 {
            let [z, t, y] = [("z", 3), ("t", 2), ("y", 2)].map(|(n, k)| Space::numbered(n, k).unwrap());
            let (groups, treat, end) = (state(g, &z), random(g, &z, &t), random(g, &z.times(&t), &y));
            let world = Diagram::new()
                .with(&z, &[], groups.kernel().rows()).unwrap()
                .with(&t, &["z"], treat.kernel().rows()).unwrap()
                .with(&y, &["z", "t"], end.kernel().rows()).unwrap();
            let all = ["z", "t", "y"];
            let seen = world.joint(&all).unwrap();
            let c = change(&seen, &world.set("t", "0").unwrap().joint(&all).unwrap()).unwrap();
            for x in 0..12 {
                if let Some(w) = c.ratio(x) {
                    let want = if x / 2 % 2 == 0 { rat_one() / &treat.at(x / 4)[0] } else { rat_zero() };
                    assert_eq!(*w, want);
                }
            }
            let ends = adjust(&seen, "t", "0", "y", &["z"]);
            assert_eq!(ends.is_err(), c.lost() != rat_zero());
            if let Ok(ends) = ends {
                let zero: Vec<Rational> = (0..12).map(|x| rat_int((x % 2 == 0) as i64)).collect();
                assert_eq!(c.mean(&zero).unwrap(), ends.at(0)[0]);
                found += 1;
            } else {
                refused += 1;
            }
        }
        assert!(found > 10 && refused > 10, "{found} found, {refused} refused");
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let coin = Space::new("coin", &["heads", "tails"]).unwrap();
        let other = Space::new("coin", &["head", "tail"]).unwrap();
        let (toss, id) = (Arrow::uniform(&coin).unwrap(), Arrow::identity(&coin).unwrap());
        assert!(change(&toss, &Arrow::uniform(&other).unwrap()).is_err());
        assert!(change(&toss, &id).is_err() && change(&id, &id).is_err());
        assert!(reweigh(&toss, &[r(1, 1)]).is_err());
        assert!(reweigh(&toss, &[r(2, 1), r(-1, 1)]).is_err());
        assert!(reweigh(&toss, &[r(0, 1), r(0, 1)]).is_err());
        let sure = reweigh(&toss, &[r(3, 1), r(0, 1)]).unwrap();
        let c = change(&sure, &toss).unwrap();
        assert!(c.mean(&[r(1, 1)]).is_err());
        assert!(c.mean(&[r(1, 1), r(1, 1)]).unwrap_err().to_string().contains("`tails` never occurs"));
        assert_eq!(c.mean(&[r(1, 1), r(0, 1)]), Ok(r(1, 2))); // tails add nothing
        assert!(c.describe().contains("lost"));
        assert_eq!((c.ratio(1), c.ratio(2)), (None, None));
    }
}
