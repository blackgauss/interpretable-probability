//! Quantities: a number for each point of a space.
//!
//! A [`Quantity`] is a random variable, and an *event* is a quantity that is only ever 0
//! or 1. Neither says anything about chances: the same quantity can be averaged under any
//! distribution on its space.
//!
//! | in logic | in numbers |
//! |---|---|
//! | A and B | `A * B` |
//! | not A | `1 - A` |
//! | A or B | `A + B - A * B` |
//! | A is an event | `A * A = A` |
//! | the chance of A | the mean of `A` |
//!
//! A quantity knows its space, so one that belongs to another space is refused, even if
//! that has the same number of points. It is a list of numbers and a reference to the
//! space, nothing more. Where a function takes [`Values`], a plain list will do as well, and
//! then only its length is checked.
//!
//! ```rust
//! use iprob::{rat_int, Arrow, Quantity, Rational, Space};
//! let die = Space::new("die", &["1", "2", "3", "4", "5", "6"]).unwrap();
//! let score = Quantity::new(&die, |i| rat_int(i as i64 + 1));
//! let even = Quantity::event(&die, |i| i % 2 == 1);
//! let high = Quantity::event(&die, |i| i >= 3);
//!
//! let fair = Arrow::uniform(&die).unwrap();
//! assert_eq!(score.mean(&fair).unwrap(), Rational::new(7.into(), 2.into()));
//! assert_eq!(even.and(&high).unwrap().mean(&fair).unwrap(), Rational::new(1.into(), 3.into()));
//! ```

use std::borrow::Cow;

use crate::arrow::same_space;
use crate::explain::table;
use crate::{rat_one, rat_zero, Arrow, Error, Rational, Result, Space};

/// Numbers for the points of a space: a [`Quantity`], or a plain list of them in order.
pub trait Values {
    /// The numbers, if they are for this space.
    fn on(&self, space: &Space) -> Result<&[Rational]>;
}

impl Values for [Rational] {
    fn on(&self, space: &Space) -> Result<&[Rational]> {
        if self.len() != space.size() {
            return Err(Error::SizeMismatch { got: self.len(), want: space.size() });
        }
        Ok(self)
    }
}

impl Values for Vec<Rational> {
    fn on(&self, space: &Space) -> Result<&[Rational]> {
        self.as_slice().on(space)
    }
}

impl<const N: usize> Values for [Rational; N] {
    fn on(&self, space: &Space) -> Result<&[Rational]> {
        self.as_slice().on(space)
    }
}

impl Values for Quantity<'_> {
    fn on(&self, space: &Space) -> Result<&[Rational]> {
        same_space(self.space, space, "the quantity is about something else")?;
        Ok(&self.values)
    }
}

/// A number for each point of a space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantity<'a> {
    space: &'a Space,
    values: Cow<'a, [Rational]>,
}

impl<'a> Quantity<'a> {
    /// The quantity that is `f(i)` at the point `i`.
    pub fn new(space: &'a Space, f: impl FnMut(usize) -> Rational) -> Self {
        Self { space, values: (0..space.size()).map(f).collect() }
    }

    /// Numbers that are already in a list, in the order of the points. They are not copied.
    pub fn of(space: &'a Space, values: &'a [Rational]) -> Result<Self> {
        Ok(Self { space, values: Cow::Borrowed(values.on(space)?) })
    }

    /// The same for a list made here, of the right length.
    pub(crate) fn from_vec(space: &'a Space, values: Vec<Rational>) -> Self {
        Self { space, values: values.into() }
    }

    /// The event of all points for which `holds` is true: 1 there and 0 elsewhere.
    pub fn event(space: &'a Space, mut holds: impl FnMut(usize) -> bool) -> Self {
        Self::new(space, |i| if holds(i) { rat_one() } else { rat_zero() })
    }

    /// The space it is about.
    pub fn space(&self) -> &'a Space {
        self.space
    }

    /// The numbers, in the order of the points.
    pub fn values(&self) -> &[Rational] {
        &self.values
    }

    /// Whether it is an event: 0 or 1 everywhere.
    pub fn is_event(&self) -> bool {
        self.values.iter().all(|v| *v == rat_zero() || *v == rat_one())
    }

    /// The same change made to every number.
    pub fn map(&self, f: impl FnMut(&Rational) -> Rational) -> Self {
        Self { space: self.space, values: self.values.iter().map(f).collect() }
    }

    fn with(&self, other: &Quantity, f: impl Fn(&Rational, &Rational) -> Rational) -> Result<Self> {
        let others = other.on(self.space)?;
        Ok(Self { space: self.space, values: self.values.iter().zip(others).map(|(a, b)| f(a, b)).collect() })
    }

    /// The sum, point by point.
    pub fn plus(&self, other: &Quantity) -> Result<Self> {
        self.with(other, |a, b| a + b)
    }

    /// The difference, point by point.
    pub fn minus(&self, other: &Quantity) -> Result<Self> {
        self.with(other, |a, b| a - b)
    }

    /// The product, point by point.
    pub fn times(&self, other: &Quantity) -> Result<Self> {
        self.with(other, |a, b| a * b)
    }

    fn must_be_event(&self) -> Result<()> {
        if self.is_event() {
            return Ok(());
        }
        Err(Error::Malformed("not an event: it is something other than 0 or 1".into()))
    }

    /// Both events happen.
    pub fn and(&self, other: &Quantity) -> Result<Self> {
        self.must_be_event()?;
        other.must_be_event()?;
        self.times(other)
    }

    /// At least one of the events happens.
    pub fn or(&self, other: &Quantity) -> Result<Self> {
        self.not()?.and(&other.not()?)?.not()
    }

    /// The event does not happen.
    pub fn not(&self) -> Result<Self> {
        self.must_be_event()?;
        Ok(self.map(|v| rat_one() - v))
    }

    /// The mean under a distribution on the space. For an event it is its chance.
    pub fn mean(&self, state: &Arrow) -> Result<Rational> {
        Ok(state.measure()?.expectation(self.on(state.target())?))
    }

    /// The quantity seen from where `arrow` starts: its mean after following the arrow. If
    /// the arrow is a function, this is the quantity at the place where the point is sent.
    pub fn before<'b>(&self, arrow: &'b Arrow) -> Result<Quantity<'b>> {
        Ok(Quantity { space: arrow.source(), values: arrow.average(self)?.into() })
    }

    /// The numbers beside the points they belong to, as plain text.
    pub fn describe(&self) -> String {
        let mut rows = vec![vec![self.space.name(), "value".into()]];
        rows.extend(self.values.iter().enumerate().map(|(i, v)| vec![self.space.label(i), v.to_string()]));
        table(&rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use crate::{change, given, reweigh};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn any<'a>(g: &mut ChaCha8Rng, space: &'a Space) -> Quantity<'a> {
        Quantity::new(space, |_| r(g.random_range(-4..5), g.random_range(1..4)))
    }

    #[test]
    fn logic_on_events_is_arithmetic() {
        let g = &mut rng(81);
        for _ in 0..60 {
            let s = space(g, "s");
            let [a, b]: [Vec<bool>; 2] = [0, 1].map(|_| (0..s.size()).map(|_| g.random()).collect());
            let event = |f: &dyn Fn(usize) -> bool| Quantity::event(&s, f);
            let (x, y) = (event(&|i| a[i]), event(&|i| b[i]));
            assert_eq!(x.and(&y).unwrap(), event(&|i| a[i] && b[i]));
            assert_eq!(x.or(&y).unwrap(), event(&|i| a[i] || b[i]));
            assert_eq!(x.not().unwrap(), event(&|i| !a[i]));
            assert_eq!(x.or(&y).unwrap(), x.plus(&y).unwrap().minus(&x.times(&y).unwrap()).unwrap());
            // events are exactly the quantities that are their own square
            let q = any(g, &s);
            for q in [&x, &y, &q] {
                assert_eq!(q.is_event(), q.times(q).unwrap() == *q);
            }
        }
    }

    /// A function sends quantities backwards and keeps sums, products and 1. An arrow with
    /// chance in it keeps sums and 1 only.
    #[test]
    fn functions_carry_quantities_backwards_with_their_arithmetic() {
        let g = &mut rng(82);
        let mut broken = 0;
        for _ in 0..60 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let sent: Vec<usize> = (0..a.size()).map(|_| g.random_range(0..b.size())).collect();
            let f = Arrow::function(&a, &b, |x| sent[x]).unwrap();
            let k = random(g, &a, &b);
            let (p, q) = (any(g, &b), any(g, &b));
            let one = |s| Quantity::event(s, |_| true);
            for arrow in [&f, &k] {
                let back = |q: &Quantity| q.before(arrow).unwrap().values().to_vec();
                assert_eq!(back(&p.plus(&q).unwrap()), p.before(arrow).unwrap().plus(&q.before(arrow).unwrap()).unwrap().values());
                assert_eq!(back(&one(&b)), one(&a).values());
                let kept = back(&p.times(&q).unwrap()) == p.before(arrow).unwrap().times(&q.before(arrow).unwrap()).unwrap().values();
                assert!(kept || !arrow.is_function());
                broken += !kept as usize;
            }
            assert_eq!(p.before(&f).unwrap(), Quantity::new(&a, |x| p.values()[sent[x]].clone()));
            // the mean is the same, whether the quantity goes back or the chances go forward
            let state = random(g, &Space::unit(), &a);
            assert_eq!(p.before(&k).unwrap().mean(&state).unwrap(), p.mean(&state.then(&k).unwrap()).unwrap());
        }
        assert!(broken > 5, "only {broken} random arrows broke a product");
    }

    #[test]
    fn a_plain_list_gives_the_same_answers() {
        let g = &mut rng(83);
        for _ in 0..40 {
            let (a, b) = (space(g, "a"), space(g, "b"));
            let (state, other, view) = (random(g, &Space::unit(), &a), random(g, &Space::unit(), &a), random(g, &a, &b));
            let q = any(g, &a);
            assert_eq!(given(&state, &view, &q).unwrap(), given(&state, &view, q.values()).unwrap());
            assert_eq!(Quantity::of(&a, q.values()).unwrap(), q);
            let c = change(&state, &other).unwrap();
            assert_eq!(c.mean(&q), c.mean(q.values()));
            let weights = q.times(&q).unwrap();
            assert_eq!(reweigh(&state, &weights), reweigh(&state, weights.values()));
        }
    }

    #[test]
    fn it_refuses_a_space_that_is_not_its_own() {
        let (coin, side) = (Space::numbered("coin", 2).unwrap(), Space::numbered("side", 2).unwrap());
        let (x, y) = (Quantity::event(&coin, |i| i == 0), Quantity::event(&side, |i| i == 0));
        let toss = Arrow::uniform(&coin).unwrap();
        // the same number of points, so a plain list would pass
        assert!(given(&toss, &Arrow::identity(&coin).unwrap(), y.values()).is_ok());
        assert!(given(&toss, &Arrow::identity(&coin).unwrap(), &y).is_err());
        assert!(x.plus(&y).is_err() && x.and(&y).is_err() && y.mean(&toss).is_err());
        assert!(reweigh(&toss, &y).is_err() && change(&toss, &toss).unwrap().mean(&y).is_err());
        assert!(y.before(&toss).is_err());
        assert!(Quantity::of(&coin, &[r(1, 1)]).is_err());
        let two = x.plus(&x).unwrap();
        assert!(two.not().is_err() && two.and(&x).is_err() && x.or(&two).is_err());
        assert!(x.describe().contains("coin"));
    }
}
