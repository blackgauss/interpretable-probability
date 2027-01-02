//! Spaces, and the arrows between them.
//!
//! An [`Arrow`] is a Markov kernel that knows where it starts and ends: for each
//! point of its source, a distribution on its target. A distribution is an arrow
//! from the one-point space, a function is an arrow without randomness, and a
//! statistical model is an arrow from parameters to data. Everything is built
//! from a few operations:
//!
//! | operation | meaning |
//! |---|---|
//! | [`Arrow::then`] | do one, then the other |
//! | [`Arrow::beside`] | do both, independently |
//! | [`Arrow::copy`], [`Arrow::discard`], [`Arrow::wires`] | reuse, forget or reorder |
//! | [`Arrow::invert`] | from effects back to causes, given a prior |
//!
//! Finite spaces with these arrows form a Markov category, and [`Arrow::invert`]
//! is Bayes' rule. It is also the adjoint of the arrow between the spaces of
//! square-integrable functions, which is how conditional expectation, and with
//! it regression, meets the same picture; see [`Arrow::average`].
//!
//! ```rust
//! use iprob::{Arrow, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//!
//! let health = Space::new("health", &["ill", "well"]).unwrap();
//! let result = Space::new("result", &["positive", "negative"]).unwrap();
//! let people = Arrow::state(&health, &[r(1, 100), r(99, 100)]).unwrap();
//! let test = Arrow::new(&health, &result, &[
//!     vec![r(9, 10), r(1, 10)],
//!     vec![r(1, 20), r(19, 20)],
//! ]).unwrap();
//!
//! let diagnosis = test.invert(&people).unwrap().arrow; // result -> health
//! assert_eq!(diagnosis.at(0)[0], r(2, 13)); // ill, given a positive result
//! ```

use crate::explain::table;
use crate::{kron, rat_one, rat_zero, Error, Kernel, Measure, Rational, Result, Values};

/// Arrows with more numbers than this are refused.
pub const MAX_ENTRIES: usize = 1_000_000;

/// A finite space: a product of named factors, each with labelled points.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Space {
    factors: Vec<(String, Vec<String>)>,
}

impl Space {
    /// A space with one factor. The labels must be distinct, and at least one.
    pub fn new(name: &str, labels: &[&str]) -> Result<Self> {
        let distinct: std::collections::BTreeSet<_> = labels.iter().collect();
        if labels.is_empty() || distinct.len() != labels.len() {
            return Err(Error::Malformed(format!("`{name}` needs distinct labels, at least one")));
        }
        Ok(Self { factors: vec![(name.into(), labels.iter().map(|l| l.to_string()).collect())] })
    }

    /// The space `0, 1, ..., n - 1`.
    pub fn numbered(name: &str, n: usize) -> Result<Self> {
        let labels: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        Self::new(name, &labels.iter().map(String::as_str).collect::<Vec<_>>())
    }

    /// The one-point space. An arrow from it is a distribution.
    pub fn unit() -> Self {
        Self { factors: vec![] }
    }

    /// The product: a point of this space together with a point of `other`.
    pub fn times(&self, other: &Space) -> Space {
        Space { factors: [&self.factors[..], &other.factors].concat() }
    }

    /// How many points there are.
    pub fn size(&self) -> usize {
        self.factors.iter().fold(1, |n, f| n.saturating_mul(f.1.len()))
    }

    /// How many factors the product has.
    pub fn factors(&self) -> usize {
        self.factors.len()
    }

    /// The names of the factors, or `1` for the one-point space.
    pub fn name(&self) -> String {
        if self.factors.is_empty() {
            return "1".into();
        }
        self.factors.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(" x ")
    }

    /// Which factor has this name.
    pub fn factor(&self, name: &str) -> Result<usize> {
        let found = self.factors.iter().position(|f| f.0 == name);
        found.ok_or_else(|| Error::Malformed(format!("`{}` has no factor `{name}`", self.name())))
    }

    /// A checked projection to one factor's space, preserving its ordered labels.
    pub fn component(&self, k: usize) -> Result<Space> {
        if k >= self.factors() {
            return Err(Error::IndexOutOfBounds(k));
        }
        Ok(self.only(k))
    }

    /// One factor on its own.
    pub(crate) fn only(&self, k: usize) -> Space {
        Space { factors: vec![self.factors[k].clone()] }
    }

    /// The space of some of the factors, in the order given.
    pub(crate) fn pick(&self, picks: &[usize]) -> Space {
        Space { factors: picks.iter().map(|&k| self.factors[k].clone()).collect() }
    }

    /// The point with this label.
    pub fn point(&self, label: &str) -> Result<usize> {
        let found = (0..self.size()).find(|&i| self.label(i) == label);
        found.ok_or_else(|| Error::Malformed(format!("`{}` has no point `{label}`", self.name())))
    }

    /// Which point of each factor the point `i` is. The last factor varies fastest.
    pub(crate) fn split(&self, mut i: usize) -> Vec<usize> {
        let mut out = vec![0; self.factors.len()];
        for (slot, factor) in out.iter_mut().zip(&self.factors).rev() {
            *slot = i % factor.1.len();
            i /= factor.1.len();
        }
        out
    }

    /// What the point `i` is called.
    pub fn label(&self, i: usize) -> String {
        let parts = self.split(i).into_iter().zip(&self.factors);
        parts.map(|(k, f)| f.1[k].as_str()).collect::<Vec<_>>().join(", ")
    }
}

/// A Markov kernel between two spaces: a distribution on `target` for each point
/// of `source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Arrow {
    source: Space,
    target: Space,
    kernel: Kernel,
}

/// What [`Arrow::invert`] gives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inverse {
    /// The arrow from effects back to causes.
    pub arrow: Arrow,
    /// Effects of probability 0. Nothing determines the answer there, so the
    /// arrow gives the prior; two inverses may differ on these and nowhere else.
    pub impossible: Vec<usize>,
}

fn fits(source: &Space, target: &Space) -> Result<()> {
    if source.size().saturating_mul(target.size()) > MAX_ENTRIES {
        return Err(Error::Malformed(format!(
            "an arrow from {} points to {} has more than {MAX_ENTRIES} numbers",
            source.size(),
            target.size()
        )));
    }
    Ok(())
}

pub(crate) fn same_space(got: &Space, want: &Space, what: &str) -> Result<()> {
    if got == want {
        return Ok(());
    }
    let why = if got.name() == want.name() { " (their points differ)" } else { "" };
    Err(Error::Malformed(format!("{what}: `{}` is not `{}`{why}", got.name(), want.name())))
}

impl Arrow {
    /// An arrow from its table: one row per point of `source`, each adding to 1.
    pub fn new(source: &Space, target: &Space, rows: &[Vec<Rational>]) -> Result<Self> {
        fits(source, target)?;
        if rows.len() != source.size() {
            return Err(Error::SizeMismatch { got: rows.len(), want: source.size() });
        }
        if let Some(row) = rows.iter().find(|row| row.len() != target.size()) {
            return Err(Error::SizeMismatch { got: row.len(), want: target.size() });
        }
        Ok(Self { source: source.clone(), target: target.clone(), kernel: Kernel::new(rows)? })
    }

    /// A distribution on `target`: an arrow from the one-point space.
    pub fn state(target: &Space, weights: &[Rational]) -> Result<Self> {
        Self::new(&Space::unit(), target, &[weights.to_vec()])
    }

    /// The distribution that gives every point the same weight.
    pub fn uniform(target: &Space) -> Result<Self> {
        let n = Rational::from_integer(target.size().into());
        fits(&Space::unit(), target)?;
        Self::state(target, &vec![rat_one() / n; target.size()])
    }

    /// A function, as an arrow without randomness.
    pub fn function(source: &Space, target: &Space, f: impl Fn(usize) -> usize) -> Result<Self> {
        fits(source, target)?;
        let mut rows = vec![vec![rat_zero(); target.size()]; source.size()];
        for (x, row) in rows.iter_mut().enumerate() {
            let y = f(x);
            *row.get_mut(y).ok_or(Error::IndexOutOfBounds(y))? = rat_one();
        }
        Self::new(source, target, &rows)
    }

    /// The function that builds its output from the factors of its input, in the
    /// order given. Naming one twice copies it and leaving one out forgets it, so
    /// `[1, 0]` swaps a pair and `[0]` keeps its first half.
    pub fn wires(source: &Space, picks: &[usize]) -> Result<Self> {
        if let Some(&bad) = picks.iter().find(|&&k| k >= source.factors()) {
            return Err(Error::IndexOutOfBounds(bad));
        }
        let target = source.pick(picks);
        fits(source, &target)?;
        Self::function(source, &target, |x| {
            let at = source.split(x);
            picks.iter().fold(0, |y, &k| y * source.factors[k].1.len() + at[k])
        })
    }

    /// Do nothing.
    pub fn identity(space: &Space) -> Result<Self> {
        Self::wires(space, &(0..space.factors()).collect::<Vec<_>>())
    }

    /// Use the same outcome twice.
    pub fn copy(space: &Space) -> Result<Self> {
        let n = space.factors();
        Self::wires(space, &(0..n).chain(0..n).collect::<Vec<_>>())
    }

    /// Forget the outcome.
    pub fn discard(space: &Space) -> Result<Self> {
        Self::wires(space, &[])
    }

    /// Where the arrow starts.
    pub fn source(&self) -> &Space {
        &self.source
    }

    /// Where it ends.
    pub fn target(&self) -> &Space {
        &self.target
    }

    /// The matrix without its spaces.
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// The distribution on the target, starting from the point `x`.
    ///
    /// # Panics
    ///
    /// When `x` is not a point of the source.
    pub fn at(&self, x: usize) -> &[Rational] {
        &self.kernel.rows()[x]
    }

    /// This arrow, then `next`: average over what happens in between.
    pub fn then(&self, next: &Arrow) -> Result<Arrow> {
        same_space(&next.source, &self.target, "the next arrow starts somewhere else")?;
        fits(&self.source, &next.target)?;
        Ok(Arrow {
            source: self.source.clone(),
            target: next.target.clone(),
            kernel: self.kernel.compose(&next.kernel)?,
        })
    }

    /// Both arrows side by side, independently.
    pub fn beside(&self, other: &Arrow) -> Result<Arrow> {
        let (source, target) = (self.source.times(&other.source), self.target.times(&other.target));
        fits(&source, &target)?;
        let kernel = Kernel::new(&kron(self.kernel.rows(), other.kernel.rows()))?;
        Ok(Arrow { source, target, kernel })
    }

    /// The input together with the outcome: copy, then apply this to one copy.
    /// After a prior it gives the joint distribution.
    pub fn graph(&self) -> Result<Arrow> {
        Arrow::copy(&self.source)?.then(&Arrow::identity(&self.source)?.beside(self)?)
    }

    /// Whether the arrow is a function. These are exactly the arrows for which
    /// copying the input and running twice is the same as running once and
    /// copying the outcome.
    pub fn is_function(&self) -> bool {
        self.kernel.rows().iter().flatten().all(|p| *p == rat_zero() || *p == rat_one())
    }

    fn prior<'a>(&self, prior: &'a Arrow) -> Result<&'a [Rational]> {
        same_space(&prior.source, &Space::unit(), "a prior is a distribution")?;
        same_space(&prior.target, &self.source, "the prior is about something else")?;
        Ok(prior.at(0))
    }

    /// Bayes' rule: the arrow from outcomes back to inputs, when the input has
    /// the distribution `prior`.
    ///
    /// Inspect [`Inverse::impossible`] before using a row. An outcome with
    /// zero predictive probability has no uniquely determined posterior.
    /// Its stored fallback is the input prior. A mismatched space returns
    /// an error. Inversion visits each cell of the finite table.
    ///
    /// ```
    /// use iprob::{Arrow, Space};
    /// let x = Space::numbered("state", 2)?;
    /// let y = Space::numbered("signal", 2)?;
    /// let constant = Arrow::function(&x, &y, |_| 0)?;
    /// let inverse = constant.invert(&Arrow::uniform(&x)?)?;
    /// assert_eq!(inverse.impossible, vec![1]);
    /// # Ok::<(), iprob::Error>(())
    /// ```
    pub fn invert(&self, prior: &Arrow) -> Result<Inverse> {
        let p = self.prior(prior)?;
        let evidence = prior.then(self)?;
        let mut impossible = vec![];
        let rows: Vec<Vec<Rational>> = (0..self.target.size())
            .map(|y| {
                let total = &evidence.at(0)[y];
                if *total == rat_zero() {
                    impossible.push(y);
                    return p.to_vec();
                }
                p.iter().enumerate().map(|(x, p)| p * &self.at(x)[y] / total).collect()
            })
            .collect();
        Ok(Inverse { arrow: Arrow::new(&self.target, &self.source, &rows)?, impossible })
    }

    /// Whether two arrows agree wherever `prior` can land. This is the equality
    /// under which an inverse is unique.
    pub fn agrees(&self, other: &Arrow, prior: &Arrow) -> Result<bool> {
        let p = self.prior(prior)?;
        same_space(&other.source, &self.source, "the arrows start apart")?;
        same_space(&other.target, &self.target, "the arrows end apart")?;
        Ok((0..p.len()).all(|x| p[x] == rat_zero() || self.at(x) == other.at(x)))
    }

    /// The arrow acting on functions, backwards: `f` on the target becomes "the
    /// mean of `f` from here" on the source.
    ///
    /// For the inverse of a function this is conditional expectation given that
    /// function, and in general an arrow and its inverse are adjoint:
    /// `E[g * k.average(f)] = E[k_inverse.average(g) * f]`.
    pub fn average(&self, f: &(impl Values + ?Sized)) -> Result<Vec<Rational>> {
        let f = f.on(&self.target)?;
        let mean = |row: &Vec<Rational>| row.iter().zip(f).map(|(p, v)| p * v).sum();
        Ok(self.kernel.rows().iter().map(mean).collect())
    }

    /// The distribution as a [`Measure`], if this is one.
    pub fn measure(&self) -> Result<Measure> {
        same_space(&self.source, &Space::unit(), "only a distribution is a measure")?;
        Measure::new(self.at(0))
    }

    /// The table with its labels, as plain text.
    pub fn describe(&self) -> String {
        let mut head = vec![format!("{} -> {}", self.source.name(), self.target.name())];
        head.extend((0..self.target.size()).map(|y| self.target.label(y)));
        let mut rows = vec![head];
        rows.extend((0..self.source.size()).map(|x| {
            let numbers = self.at(x).iter().map(|p| p.to_string());
            std::iter::once(self.source.label(x)).chain(numbers).collect()
        }));
        table(&rows)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{classification, conditional_expectation, rat_int};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    pub(crate) fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    pub(crate) fn rng(seed: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(seed)
    }

    /// A random arrow, with plenty of zeros.
    pub(crate) fn random(g: &mut ChaCha8Rng, source: &Space, target: &Space) -> Arrow {
        let row = |g: &mut ChaCha8Rng| loop {
            let w: Vec<i64> = (0..target.size()).map(|_| (g.random_range(-3..6i64)).max(0)).collect();
            let total: i64 = w.iter().sum();
            if total > 0 {
                return w.iter().map(|&v| r(v, total)).collect::<Vec<_>>();
            }
        };
        let rows: Vec<_> = (0..source.size()).map(|_| row(g)).collect();
        Arrow::new(source, target, &rows).unwrap()
    }

    pub(crate) fn space(g: &mut ChaCha8Rng, name: &str) -> Space {
        Space::numbered(name, g.random_range(1..5)).unwrap()
    }

    #[test]
    fn composing_and_pairing_obey_their_laws() {
        let g = &mut rng(1);
        for _ in 0..40 {
            let [a, b, c, d] = ["a", "b", "c", "d"].map(|n| space(g, n));
            let (f, h, k) = (random(g, &a, &b), random(g, &b, &c), random(g, &c, &d));
            let id = |s| Arrow::identity(s).unwrap();
            assert_eq!(f.then(&h).unwrap().then(&k), f.then(&h.then(&k).unwrap()));
            assert_eq!(id(&a).then(&f).unwrap(), f);
            assert_eq!(f.then(&id(&b)).unwrap(), f);
            // side by side, then side by side, is each line on its own
            let (f2, h2) = (random(g, &c, &d), random(g, &d, &a));
            let both = f.beside(&f2).unwrap().then(&h.beside(&h2).unwrap());
            assert_eq!(both, f.then(&h).unwrap().beside(&f2.then(&h2).unwrap()));
            assert_eq!(f.beside(&id(&Space::unit())).unwrap(), f);
            // crossing wires and running is running and crossing wires
            let swap = |s: &Space, t: &Space| Arrow::wires(&s.times(t), &[1, 0]).unwrap();
            let crossed = f.beside(&f2).unwrap().then(&swap(&b, &d));
            assert_eq!(crossed, swap(&a, &c).then(&f2.beside(&f).unwrap()));
        }
    }

    #[test]
    fn copying_and_forgetting_obey_their_laws() {
        let g = &mut rng(2);
        let (mut functions, mut others) = (0, 0);
        for _ in 0..60 {
            // products too: a copy must keep the factors of a pair together
            let pair = Space::numbered("a2", g.random_range(1..3)).unwrap();
            let a = space(g, "a").times(&pair);
            let b = space(g, "b");
            let (copy, id) = (Arrow::copy(&a).unwrap(), Arrow::identity(&a).unwrap());
            let forget = Arrow::discard(&a).unwrap();
            assert_eq!(copy.then(&forget.beside(&id).unwrap()).unwrap(), id);
            assert_eq!(copy.then(&id.beside(&forget).unwrap()).unwrap(), id);
            assert_eq!(
                copy.then(&copy.beside(&id).unwrap()).unwrap(),
                copy.then(&id.beside(&copy).unwrap()).unwrap()
            );
            // forgetting an outcome is the same as never running
            let f = random(g, &a, &b);
            assert_eq!(f.then(&Arrow::discard(&b).unwrap()).unwrap(), forget);
            // copying commutes with functions, and with nothing else
            let twice = copy.then(&f.beside(&f).unwrap()).unwrap();
            let commutes = twice == f.then(&Arrow::copy(&b).unwrap()).unwrap();
            assert_eq!(commutes, f.is_function());
            if commutes { functions += 1 } else { others += 1 }
        }
        assert!(functions > 5 && others > 5, "{functions} functions, {others} others");
    }

    #[test]
    fn inversion_gives_the_same_joint_distribution_from_the_other_side() {
        let g = &mut rng(3);
        let mut gaps = 0;
        for _ in 0..80 {
            let [a, b, c] = ["a", "b", "c"].map(|n| space(g, n));
            let (prior, f) = (random(g, &Space::unit(), &a), random(g, &a, &b));
            let evidence = prior.then(&f).unwrap();
            let back = f.invert(&prior).unwrap();
            gaps += back.impossible.len();
            let forwards = prior.then(&f.graph().unwrap()).unwrap();
            let swap = Arrow::wires(&b.times(&a), &[1, 0]).unwrap();
            let backwards = evidence.then(&back.arrow.graph().unwrap()).unwrap().then(&swap);
            assert_eq!(Ok(forwards), backwards);
            // inverting twice returns, wherever the prior can land
            let again = back.arrow.invert(&evidence).unwrap().arrow;
            assert!(again.agrees(&f, &prior).unwrap());
            // the inverse of two steps is their inverses in the other order
            let h = random(g, &b, &c);
            let whole = f.then(&h).unwrap();
            let steps = h.invert(&evidence).unwrap().arrow.then(&back.arrow).unwrap();
            let end = prior.then(&whole).unwrap();
            assert!(whole.invert(&prior).unwrap().arrow.agrees(&steps, &end).unwrap());
        }
        assert!(gaps > 5, "only {gaps} impossible outcomes were seen");
    }

    #[test]
    fn the_inverse_is_the_adjoint_and_gives_conditional_expectation() {
        let g = &mut rng(4);
        for _ in 0..80 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let (prior, f) = (random(g, &Space::unit(), &a), random(g, &a, &b));
            let (mu, nu) = (prior.measure().unwrap(), prior.then(&f).unwrap().measure().unwrap());
            let values = |g: &mut ChaCha8Rng, n| -> Vec<Rational> {
                (0..n).map(|_| rat_int(g.random_range(-5..6))).collect()
            };
            let (u, v) = (values(g, a.size()), values(g, b.size()));
            let times = |x: &[Rational], y: &[Rational]| -> Vec<Rational> {
                x.iter().zip(y).map(|(x, y)| x * y).collect()
            };
            let back = f.invert(&prior).unwrap().arrow;
            assert_eq!(
                mu.expectation(&times(&u, &f.average(&v).unwrap())),
                nu.expectation(&times(&back.average(&u).unwrap(), &v))
            );
            // for a function, averaging over the inverse is E[u | f]
            let labels: Vec<usize> = (0..a.size()).map(|_| g.random_range(0..b.size())).collect();
            let sort = Arrow::function(&a, &b, |x| labels[x]).unwrap();
            let mean = sort.invert(&prior).unwrap().arrow.average(&u).unwrap();
            let atoms = classification(&labels);
            let want = conditional_expectation(&mu, &u, &atoms).unwrap();
            for (atom, want) in atoms.atoms().iter().zip(want) {
                if mu.mass_of(atom) != rat_zero() {
                    assert_eq!(mean[labels[atom[0]]], want);
                }
            }
        }
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let coin = Space::new("coin", &["heads", "tails"]).unwrap();
        let other = Space::new("coin", &["head", "tail"]).unwrap();
        let die = Space::numbered("die", 6).unwrap();
        let (toss, id) = (Arrow::uniform(&coin).unwrap(), |s| Arrow::identity(s).unwrap());
        assert!(toss.then(&id(&die)).unwrap_err().to_string().contains("`die` is not `coin`"));
        assert!(toss.then(&id(&other)).unwrap_err().to_string().contains("points differ"));
        assert!(id(&die).invert(&toss).is_err());
        assert!(id(&coin).invert(&id(&coin)).is_err());
        assert!(id(&coin).measure().is_err());
        assert!(Space::new("none", &[]).is_err());
        assert!(Space::new("twice", &["a", "a"]).is_err());
        assert_eq!(Arrow::wires(&coin, &[1]), Err(Error::IndexOutOfBounds(1)));
        assert_eq!(Arrow::function(&coin, &die, |_| 6), Err(Error::IndexOutOfBounds(6)));
        assert!(Arrow::state(&coin, &[r(1, 2), r(1, 3)]).is_err());
        assert!(Arrow::state(&coin, &[r(3, 2), r(-1, 2)]).is_err());
        assert_eq!(Arrow::state(&coin, &[r(1, 1)]), Err(Error::SizeMismatch { got: 1, want: 2 }));
        let huge = Space::numbered("huge", 2_000).unwrap();
        assert!(Arrow::identity(&huge).is_err());
        assert!(Arrow::uniform(&huge.times(&huge).times(&huge).times(&huge).times(&huge).times(&huge)).is_err());
    }

    #[test]
    fn it_names_the_points_of_a_product() {
        let pair = Space::new("coin", &["h", "t"]).unwrap().times(&Space::numbered("die", 3).unwrap());
        assert_eq!((pair.size(), pair.name().as_str()), (6, "coin x die"));
        assert_eq!((0..6).map(|i| pair.label(i)).collect::<Vec<_>>(), ["h, 0", "h, 1", "h, 2", "t, 0", "t, 1", "t, 2"]);
        assert_eq!(Space::unit().name(), "1");
    }
}
