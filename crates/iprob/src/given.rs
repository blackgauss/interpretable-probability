//! Conditional expectation: the best account of a quantity from a coarser view.
//!
//! A *view* is any arrow out of the space: a function that merges points, a projection
//! that forgets a factor, or a noisy measurement. One without noise can also be given as
//! [`crate::Information`], which needs no table. [`given`] finds `E[f | view]`, a
//! function on what the view shows. It is the only one, up to what never shows, with
//! `E[g(view) f] = E[g(view) E[f | view]]` for every `g`, and of all functions of the
//! view it is the nearest to `f` in mean square.
//!
//! | the view | the conditional mean |
//! |---|---|
//! | [`Arrow::discard`], nothing | the plain mean |
//! | [`Arrow::identity`], everything | `f` itself |
//! | a function, or [`crate::Information`] | the mean over each of its level sets |
//! | an experiment, from the truth to the data | the posterior mean (Bayes) |
//! | a view of a view | the conditional mean of the conditional mean |
//!
//! [`crate::conditional_expectation`] is the case of a function, given as a partition,
//! and [`crate::explain()`] is a single point of a view, with its working.
//! [`crate::Gauss::conditional`] does the same for normal distributions.
//!
//! ```rust
//! use iprob::{given, rat_int, Arrow, Rational, Space};
//! let die = Space::new("die", &["1", "2", "3", "4", "5", "6"]).unwrap();
//! let parity = Space::new("parity", &["even", "odd"]).unwrap();
//! let view = Arrow::function(&die, &parity, |i| (i + 1) % 2).unwrap();
//! let score: Vec<Rational> = (1..7).map(rat_int).collect();
//!
//! let mean = given(&Arrow::uniform(&die).unwrap(), &view, &score).unwrap();
//! assert_eq!(mean.at(0), Some(&rat_int(4))); // (2 + 4 + 6) / 3
//! assert_eq!(mean.at(1), Some(&rat_int(3))); // (1 + 3 + 5) / 3
//! ```

use crate::explain::table;
use crate::{rat_zero, Arrow, Rational, Result, Space, Values};

/// Something to look at a space through: an [`Arrow`] or [`crate::Information`].
pub trait View {
    /// How likely each thing is to be shown, and the mean of `f` when it is. For what is
    /// never shown, the mean without looking. `f` has a number for each point of the space.
    fn look(&self, state: &Arrow, f: &[Rational]) -> Result<(Arrow, Vec<Rational>)>;
}

impl View for Arrow {
    fn look(&self, state: &Arrow, f: &[Rational]) -> Result<(Arrow, Vec<Rational>)> {
        Ok((state.then(self)?, self.invert(state)?.arrow.average(f)?))
    }
}

/// `E[f | view]`, as a function on what the view shows. See [`given`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Given {
    shown: Arrow,
    means: Vec<Rational>,
    spread: Rational,
}

/// The conditional expectation of `f` given a view, when the point it looks at has the
/// distribution `state`. For a conditional probability, let `f` be an event, which is 1 where
/// it happens and 0 elsewhere.
pub fn given(state: &Arrow, view: &impl View, f: &(impl Values + ?Sized)) -> Result<Given> {
    let mu = state.measure()?;
    let f = f.on(state.target())?;
    let (shown, means) = view.look(state, f)?;
    let mean = mu.expectation(f);
    let squares: Vec<Rational> = f.iter().map(|v| v * v).collect();
    Ok(Given { shown, means, spread: mu.expectation(&squares) - &mean * &mean })
}

impl Given {
    /// What the view can show.
    pub fn view(&self) -> &Space {
        self.shown.target()
    }

    /// How likely the view is to show each of its points.
    pub fn shown(&self) -> &Arrow {
        &self.shown
    }

    /// The mean of `f` when the view shows the point `y`. `None` if it never does, or if
    /// there is no such point: then nothing determines an answer.
    pub fn at(&self, y: usize) -> Option<&Rational> {
        let chance = self.shown.at(0).get(y)?;
        (*chance != rat_zero()).then(|| &self.means[y])
    }

    /// The mean of `f` without any view.
    pub fn mean(&self) -> Rational {
        self.shown.at(0).iter().zip(&self.means).map(|(p, m)| p * m).sum()
    }

    /// The variance of the conditional mean: how much of the variance of `f` the view
    /// accounts for.
    pub fn explained(&self) -> Rational {
        let mean = self.mean();
        self.shown.at(0).iter().zip(&self.means).map(|(p, m)| p * (m - &mean) * (m - &mean)).sum()
    }

    /// The mean conditional variance: what no function of the view can account for.
    /// Together with [`Given::explained`] it is the variance of `f`.
    pub fn left_over(&self) -> Rational {
        &self.spread - self.explained()
    }

    /// Look at the view through another one. This is the conditional mean of `f` given
    /// both in turn, found without going back to `f` (the tower property).
    pub fn through(&self, next: &impl View) -> Result<Given> {
        let coarser = given(&self.shown, next, &self.means)?;
        Ok(Given { spread: self.spread.clone(), ..coarser })
    }

    /// The function as a table, as plain text.
    pub fn describe(&self) -> String {
        let name = self.view().name();
        let mut rows = vec![vec![if name == "1" { "nothing".into() } else { name }, "chance".into(), "mean".into()]];
        rows.extend((0..self.view().size()).map(|y| {
            let mean = self.at(y).map_or("never shown".into(), |m| m.to_string());
            vec![self.view().label(y), self.shown.at(0)[y].to_string(), mean]
        }));
        format!("{}\nExplained: {}. Left over: {}.\n", table(&rows), self.explained(), self.left_over())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use crate::{best_linear_predictor, classification, conditional_expectation, explain, rat_int, Gauss, Measure};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn values(g: &mut ChaCha8Rng, n: usize) -> Vec<Rational> {
        (0..n).map(|_| r(g.random_range(-9..10), g.random_range(1..4))).collect()
    }

    /// `E[(f - h(view))^2]`, from the joint distribution and nothing else.
    fn miss(mu: &Measure, view: &Arrow, f: &[Rational], h: &[Rational]) -> Rational {
        let one = |x: usize| -> Rational {
            view.at(x).iter().zip(h).map(|(p, h)| p * (&f[x] - h) * (&f[x] - h)).sum()
        };
        mu.expectation(&(0..f.len()).map(one).collect::<Vec<_>>())
    }

    #[test]
    fn it_has_the_property_that_defines_it_and_is_the_nearest() {
        let g = &mut rng(71);
        let mut never = 0;
        for _ in 0..80 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let (state, view) = (random(g, &Space::unit(), &a), random(g, &a, &b));
            let f = values(g, a.size());
            let mu = state.measure().unwrap();
            let found = given(&state, &view, &f).unwrap();
            // for g = 1 at one point of the view and 0 elsewhere; the rest are sums of these
            for y in 0..b.size() {
                let both: Rational = (0..a.size()).map(|x| &mu.weights()[x] * &view.at(x)[y] * &f[x]).sum();
                let chance: Rational = (0..a.size()).map(|x| &mu.weights()[x] * &view.at(x)[y]).sum();
                match found.at(y) {
                    Some(mean) => assert_eq!(chance * mean, both),
                    None => {
                        assert_eq!(chance, rat_zero());
                        never += 1;
                    }
                }
            }
            // any other function of the view misses by more, by exactly how far off it is
            let h = values(g, b.size());
            let off: Rational = (0..b.size())
                .map(|y| &found.shown().at(0)[y] * (&h[y] - &found.means[y]) * (&h[y] - &found.means[y]))
                .sum();
            assert_eq!(miss(&mu, &view, &f, &found.means), found.left_over());
            assert_eq!(miss(&mu, &view, &f, &h), found.left_over() + off);
            assert_eq!(found.at(b.size()), None);
        }
        assert!(never > 5, "only {never} points were never shown");
    }

    #[test]
    fn a_view_of_a_view_only_loses() {
        let g = &mut rng(72);
        for _ in 0..80 {
            let [a, b, c] = ["a", "b", "c"].map(|n| space(g, n));
            let (state, view, next) = (random(g, &Space::unit(), &a), random(g, &a, &b), random(g, &b, &c));
            let f = values(g, a.size());
            let (fine, coarse) = (given(&state, &view, &f).unwrap(), given(&state, &view.then(&next).unwrap(), &f).unwrap());
            let through = fine.through(&next).unwrap();
            assert_eq!((through.shown(), through.left_over()), (coarse.shown(), coarse.left_over()));
            assert!((0..c.size()).all(|z| through.at(z) == coarse.at(z)));
            assert!(coarse.explained() <= fine.explained());
            // the two ends: seeing everything and seeing nothing
            let all = given(&state, &Arrow::identity(&a).unwrap(), &f).unwrap();
            let none = given(&state, &Arrow::discard(&a).unwrap(), &f).unwrap();
            assert!((0..a.size()).all(|x| all.at(x).is_none_or(|m| *m == f[x])));
            assert_eq!(all.left_over(), rat_zero());
            assert_eq!((none.at(0), none.explained()), (Some(&fine.mean()), rat_zero()));
        }
    }

    #[test]
    fn what_was_here_before_are_cases_of_it() {
        let g = &mut rng(73);
        for _ in 0..60 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let state = random(g, &Space::unit(), &a);
            let (mu, f) = (state.measure().unwrap(), values(g, a.size()));
            let labels: Vec<usize> = (0..a.size()).map(|_| g.random_range(0..b.size())).collect();
            let found = given(&state, &Arrow::function(&a, &b, |x| labels[x]).unwrap(), &f).unwrap();
            // a partition, and a single event with its working
            let atoms = classification(&labels);
            let means = conditional_expectation(&mu, &f, &atoms).unwrap();
            for (atom, mean) in atoms.atoms().iter().zip(means) {
                let why = explain(&mu, &f, atom).ok().map(|w| w.answer);
                assert_eq!(found.at(labels[atom[0]]), why.as_ref());
                assert!(why.is_none_or(|w| w == mean));
            }
        }
    }

    /// A straight line is the nearest one to `y`, and also to `E[y | x]`. If `x` takes two
    /// values, every function of it is a line, and all three ways agree.
    #[test]
    fn regression_is_a_further_projection() {
        let g = &mut rng(74);
        for round in 0..40 {
            let levels = if round % 2 == 0 { 2 } else { 4 };
            let rows: Vec<(usize, Rational)> =
                (0..12).map(|i| (i % levels, rat_int(g.random_range(-9..10)))).collect();
            let cases = Space::numbered("case", rows.len()).unwrap();
            let state = Arrow::uniform(&cases).unwrap();
            let view = Arrow::function(&cases, &Space::numbered("x", levels).unwrap(), |i| rows[i].0).unwrap();
            let (xs, y): (Vec<Rational>, Vec<Rational>) =
                rows.iter().map(|(x, y)| (rat_int(*x as i64), y.clone())).unzip();
            let found = given(&state, &view, &y).unwrap();
            let smooth: Vec<Rational> = rows.iter().map(|(x, _)| found.at(*x).unwrap().clone()).collect();
            let mu = state.measure().unwrap();
            let line = best_linear_predictor(&mu, &y, &[xs.clone()]).unwrap();
            assert_eq!(line, best_linear_predictor(&mu, &smooth, &[xs.clone()]).unwrap());
            if levels == 2 {
                let data: Vec<Vec<Rational>> = xs.iter().zip(&y).map(|(x, y)| vec![x.clone(), y.clone()]).collect();
                let normal = Gauss::of_data(&["x", "y"], &data).unwrap();
                for x in 0..2 {
                    let at = rat_int(x as i64);
                    assert_eq!(*found.at(x).unwrap(), &line.alpha + &line.beta[0] * &at);
                    assert_eq!(normal.given(&[("x", at)], &["y"]).unwrap().shift(), [found.at(x).unwrap().clone()]);
                }
            }
        }
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (coin, die) = (Space::numbered("coin", 2).unwrap(), Space::numbered("die", 6).unwrap());
        let (toss, id) = (Arrow::uniform(&coin).unwrap(), Arrow::identity(&coin).unwrap());
        assert!(given(&toss, &Arrow::identity(&die).unwrap(), &[r(1, 1), r(0, 1)]).is_err());
        assert!(given(&id, &id, &[r(1, 1), r(0, 1)]).is_err());
        assert!(given(&toss, &id, &[r(1, 1)]).is_err());
        assert!(given(&toss, &id, &[r(1, 1), r(0, 1)]).unwrap().through(&Arrow::identity(&die).unwrap()).is_err());
        let sure = Arrow::state(&coin, &[r(1, 1), r(0, 1)]).unwrap();
        assert!(given(&sure, &id, &[r(1, 1), r(0, 1)]).unwrap().describe().contains("never shown"));
    }
}
