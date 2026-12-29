//! How far a model is from the data, and which of its missing links that comes from.
//!
//! The distance is the relative entropy (Kullback and Leibler): how many bits each draw
//! counts against the model, on average. The likeliest model of a class is the one at the
//! smallest distance, and that is what [`ModelClass::fit`] finds. [`ModelClass::gap`] says
//! how large the distance is, and splits it into one part for each thing that the class
//! takes for granted. A part is 0 exactly if the data agree with it.
//!
//! ```rust
//! use iprob::{Arrow, ModelClass, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let two = |name| Space::new(name, &["no", "yes"]).unwrap();
//! let (rain, wet) = (two("rain"), two("wet"));
//! let seen = Arrow::state(&rain.times(&wet), &[r(1, 2), r(0, 1), r(0, 1), r(1, 2)]).unwrap();
//!
//! let apart = ModelClass::new().with(&rain, &[]).unwrap().with(&wet, &[]).unwrap();
//! let gap = apart.gap(&seen).unwrap();
//! assert_eq!(gap.parts()[0].rule.to_string(), "wet and rain are independent");
//! assert_eq!(gap.total().value(), 1.0); // each day is one bit against it
//! ```
//!
//! # When distances add up
//!
//! Let `q` be another model of the class. If no two causes of a variable are without a link
//! between them, and no arrow is shared, then the way from the data to `q` is as long as the
//! way to the nearest model and from there to `q`. It is the theorem of Pythagoras, with
//! relative entropy in place of squares. For other classes the nearest model is still the
//! nearest, but the two ways can differ.

use crate::classes::{Independence, ModelClass, Rule};
use crate::{rat_f64, rat_one, rat_zero, Arrow, Change, Diagram, Error, Rational, Result, Space};
use num_bigint::BigInt;
use num_integer::Integer;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// An exact amount of information: a sum of fractions times logarithms of fractions.
///
/// Two of them are compared exactly, although their values are not fractions.
#[derive(Debug, Clone, Default)]
pub struct Bits {
    /// How often the logarithm of each number counts. The numbers are above 1.
    terms: BTreeMap<Rational, Rational>,
}

impl Bits {
    /// The sum of `times * log2(of)` over some pairs `(times, of)`.
    ///
    /// # Panics
    ///
    /// When an `of` is not above 0.
    pub fn sum(terms: impl IntoIterator<Item = (Rational, Rational)>) -> Self {
        let mut out = Self::default();
        for (times, of) in terms {
            assert!(of > rat_zero(), "only numbers above 0 have a logarithm");
            let (times, of) = if of < rat_one() { (-times, of.recip()) } else { (times, of) };
            if of > rat_one() {
                *out.terms.entry(of).or_insert_with(rat_zero) += times;
            }
        }
        out.terms.retain(|_, times| *times != rat_zero());
        out
    }

    /// Both together.
    pub fn plus(&self, other: &Bits) -> Self {
        Self::sum(self.terms.iter().chain(&other.terms).map(|(of, times)| (times.clone(), of.clone())))
    }

    /// This without the other.
    pub fn minus(&self, other: &Bits) -> Self {
        let less = other.terms.iter().map(|(of, times)| (-times, of.clone()));
        Self::sum(self.terms.iter().map(|(of, times)| (times.clone(), of.clone())).chain(less))
    }

    /// The value as a decimal number, which is rounded.
    pub fn value(&self) -> f64 {
        self.parts().sum::<f64>() + 0.0 // an empty sum is -0
    }

    fn parts(&self) -> impl Iterator<Item = f64> + '_ {
        // near 1, the logarithm depends on what is above 1
        self.terms.iter().map(|(of, times)| rat_f64(times) * rat_f64(&(of - rat_one())).ln_1p() / std::f64::consts::LN_2)
    }

    /// Whether it is exactly 0. With thousands of different numbers this can take seconds.
    ///
    /// Write all numbers as products of a few that have no factor in common. Then their
    /// logarithms cannot cancel each other, so each has to be used 0 times in all.
    pub fn is_zero(&self) -> bool {
        // far more than rounding can do
        if self.value().abs() > 1e-9 * self.parts().map(f64::abs).sum::<f64>() {
            return false;
        }
        let whole = self.terms.keys().flat_map(|of| [of.numer().clone(), of.denom().clone()]);
        base(whole.collect()).iter().all(|b| {
            let mut sum = rat_zero();
            for (of, times) in &self.terms {
                match uses(of.numer(), b) - uses(of.denom(), b) {
                    0 => {}
                    n => sum += times * Rational::from_integer(n.into()),
                }
            }
            sum == rat_zero()
        })
    }
}

impl PartialEq for Bits {
    fn eq(&self, other: &Self) -> bool {
        self.minus(other).is_zero()
    }
}

impl Eq for Bits {}

impl fmt::Display for Bits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let places = f.precision().unwrap_or(4);
        write!(f, "{:.places$} bits", self.value())
    }
}

/// Numbers without common factors, from which all of these can be made by multiplying.
fn base(mut open: Vec<BigInt>) -> Vec<BigInt> {
    let one = BigInt::from(1);
    let mut done: Vec<BigInt> = vec![];
    // Small primes first. That is not needed, but it leaves few numbers for the slow part.
    for p in (2..1000).filter(|p| (2..*p).take_while(|d| d * d <= *p).all(|d| p % d != 0)) {
        let p = BigInt::from(p);
        let mut found = false;
        for x in &mut open {
            while x.is_multiple_of(&p) {
                *x /= &p;
                found = true;
            }
        }
        if found {
            done.push(p);
        }
    }
    let small = done.len();
    let mut open: Vec<BigInt> = open.into_iter().collect::<BTreeSet<_>>().into_iter().collect();
    while let Some(x) = open.pop() {
        if x == one {
            continue;
        }
        match done[small..].iter().position(|b| b.gcd(&x) != one).map(|i| i + small) {
            None => done.push(x),
            Some(i) if done[i] == x => {}
            Some(i) => {
                let b = done.swap_remove(i);
                let shared = b.gcd(&x);
                open.extend([b / &shared, x / &shared, shared]);
            }
        }
    }
    done
}

/// How often `x` can be divided by `b`.
fn uses(x: &BigInt, b: &BigInt) -> i64 {
    let (mut x, mut n) = (x.clone(), 0);
    loop {
        let (part, rest) = x.div_rem(b);
        if rest != BigInt::ZERO {
            return n;
        }
        (x, n) = (part, n + 1);
    }
}

impl Change {
    /// How many bits each draw from the new distribution counts against the old one, on
    /// average. `None` if the old one cannot land somewhere where the new one does: then one
    /// draw can rule it out for good.
    ///
    /// Seen [`Change::through`] a view, it is never more.
    pub fn bits(&self) -> Option<Bits> {
        if self.lost() > rat_zero() {
            return None;
        }
        let to = self.to().at(0).iter().enumerate().filter(|(_, p)| **p > rat_zero());
        Some(Bits::sum(to.map(|(x, p)| (p.clone(), self.ratio(x).expect("nothing is lost").clone()))))
    }
}

/// One thing that a class takes for granted, and what that costs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assumption {
    /// What is taken for granted.
    pub rule: Rule,
    /// How many bits each draw counts against it. 0 exactly if the data agree.
    pub bits: Bits,
}

/// The way from the data to the nearest model of a class. See [`ModelClass::gap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gap {
    model: Diagram,
    parts: Vec<Assumption>,
}

impl Gap {
    /// The nearest model, which is that of [`ModelClass::fit`].
    pub fn model(&self) -> &Diagram {
        &self.model
    }

    /// The parts of the distance, in the order of the variables. They add up to it.
    pub fn parts(&self) -> &[Assumption] {
        &self.parts
    }

    /// The distance from the data to the nearest model.
    pub fn total(&self) -> Bits {
        self.parts.iter().fold(Bits::default(), |sum, part| sum.plus(&part.bits))
    }

    /// The parts as plain text, the largest first.
    pub fn describe(&self) -> String {
        let mut parts: Vec<&Assumption> = self.parts.iter().filter(|p| !p.bits.is_zero()).collect();
        parts.sort_by(|a, b| b.bits.value().total_cmp(&a.bits.value()));
        let mut out = format!("{} from the data\n", self.total());
        for part in parts {
            out += &format!("  {} against: {}\n", part.bits, part.rule);
        }
        out
    }
}

impl Independence {
    /// Where the distance from this independence comes from: how much each case of what is
    /// known adds to it, with the largest first. Together they are the part of
    /// [`ModelClass::gap`] with this rule. Cases that never happen are left out.
    ///
    /// The case lists the values in the order of `given`.
    pub fn cases(&self, data: &Arrow) -> Result<Vec<(Vec<String>, Bits)>> {
        data.measure()?; // a distribution, not an arrow from somewhere
        let names = self.given.iter().chain([&self.b, &self.a]);
        let picks: Vec<usize> = names.map(|n| data.target().factor(n)).collect::<Result<_>>()?;
        if (1..picks.len()).any(|i| picks[..i].contains(&picks[i])) {
            return Err(Error::Malformed("the variables must be different ones".into()));
        }
        let spaces: Vec<Space> = picks.iter().map(|&k| data.target().only(k)).collect();
        let known = &spaces[..self.given.len()];
        let (b, a) = (spaces[known.len()].size(), spaces[known.len() + 1].size());
        let all = share(data.at(0), data.target(), &picks);
        let mut out = vec![];
        for (i, part) in all.chunks(a * b).enumerate().filter(|(_, part)| part.iter().any(|p| *p > rat_zero())) {
            let (mut left, mut case) = (i, vec![]);
            for space in known.iter().rev() {
                case.push(space.label(left % space.size()));
                left /= space.size();
            }
            case.reverse();
            out.push((case, tells(part, b, a)));
        }
        out.sort_by(|a, b| b.1.value().total_cmp(&a.1.value()));
        Ok(out)
    }
}

impl ModelClass {
    /// How far the nearest model of this class is from a distribution, and why. Variables
    /// that the class does not have are left out.
    ///
    /// There is one part for each variable and each earlier one that it is not made from:
    /// what that one still tells about it, given its causes and those named before. So the
    /// parts depend on the order, but their sum does not. Where an arrow is shared, there is
    /// one more part for each further place, for how differently things go there.
    pub fn gap(&self, data: &Arrow) -> Result<Gap> {
        let model = self.fit(data)?; // which checks that the variables are the same
        let causes = self.causes();
        let share = |names: &[&String]| -> Result<Vec<Rational>> {
            let picks: Vec<usize> = names.iter().map(|n| data.target().factor(n)).collect::<Result<_>>()?;
            Ok(share(data.at(0), data.target(), &picks))
        };
        let size = |name: &String| data.target().factor(name).map(|k| data.target().only(k).size());
        let mut parts = vec![];
        for (at, (name, from)) in causes.iter().enumerate() {
            let mut known: Vec<&String> = from.iter().collect();
            for (other, _) in causes[..at].iter().filter(|(other, _)| !from.contains(other)) {
                let all = share(&known.iter().copied().chain([other, name]).collect::<Vec<_>>())?;
                let rule = Rule::Independent(Independence {
                    a: name.clone(),
                    b: other.clone(),
                    given: known.iter().map(|k| k.to_string()).collect(),
                });
                parts.push(Assumption { rule, bits: tells(&all, size(other)?, size(name)?) });
                known.push(other);
            }
            // The first place of a shared arrow has nothing to agree with yet.
            let first = self.same[at];
            if first != at {
                let place = |k: usize| share(&causes[k].1.iter().chain([&causes[k].0]).collect::<Vec<_>>());
                let mut before = place(first)?;
                for k in (first + 1..at).filter(|&k| self.same[k] == first) {
                    before.iter_mut().zip(place(k)?).for_each(|(b, p)| *b += p);
                }
                let rule = Rule::Same { first: causes[first].clone(), second: causes[at].clone() };
                parts.push(Assumption { rule, bits: differs(&before, &place(at)?, size(name)?) });
            }
        }
        Ok(Gap { model, parts })
    }
}

/// The distribution of some of the factors, without a table from all points to theirs.
pub(crate) fn share(all: &[Rational], space: &Space, picks: &[usize]) -> Vec<Rational> {
    let sizes: Vec<usize> = picks.iter().map(|&k| space.only(k).size()).collect();
    let mut out = vec![rat_zero(); sizes.iter().product()];
    for (i, p) in all.iter().enumerate().filter(|(_, p)| **p > rat_zero()) {
        let at = space.split(i);
        out[picks.iter().zip(&sizes).fold(0, |n, (&k, size)| n * size + at[k])] += p;
    }
    out
}

/// What the second last of some variables tells about the last, given the others.
fn tells(all: &[Rational], others: usize, own: usize) -> Bits {
    let mut terms = vec![];
    for known in all.chunks(others * own) {
        let total: Rational = known.iter().sum();
        let row = |u: usize| known[u * own..(u + 1) * own].iter().sum::<Rational>();
        let rows: Vec<Rational> = (0..others).map(row).collect();
        let columns: Vec<Rational> = (0..own).map(|v| known.iter().skip(v).step_by(own).sum()).collect();
        for (i, p) in known.iter().enumerate().filter(|(_, p)| **p > rat_zero()) {
            terms.push((p.clone(), p * &total / (&rows[i / own] * &columns[i % own])));
        }
    }
    Bits::sum(terms)
}

/// What is lost if two tables of how often each value follows each cause share their rows.
fn differs(one: &[Rational], two: &[Rational], own: usize) -> Bits {
    let mut terms = vec![];
    for (a, b) in one.chunks(own).zip(two.chunks(own)) {
        let totals = [a, b].map(|row| row.iter().sum::<Rational>());
        let total = &totals[0] + &totals[1];
        for v in 0..own {
            let both = &a[v] + &b[v];
            for (p, row) in [(&a[v], &totals[0]), (&b[v], &totals[1])] {
                if *p > rat_zero() {
                    terms.push((p.clone(), p / row * &total / &both));
                }
            }
        }
    }
    Bits::sum(terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{change, rat_int};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    const NAMES: [&str; 4] = ["a", "b", "c", "d"];

    /// Some data, now and then with things that never happen.
    fn data(g: &mut ChaCha8Rng, sizes: &[usize]) -> Arrow {
        let space = sizes.iter().zip(NAMES).fold(Space::unit(), |s, (&n, name)| s.times(&Space::numbered(name, n).unwrap()));
        let weights: Vec<i64> = (0..space.size()).map(|_| [0, 1, 2, 3, 5, 12][g.random_range(0..6)]).collect();
        let total: i64 = weights.iter().sum::<i64>() + 1;
        let shares: Vec<Rational> = weights.iter().enumerate().map(|(i, w)| r(w + (i == 0) as i64, total)).collect();
        Arrow::state(&space, &shares).unwrap()
    }

    /// Any class on these variables. Arrows are shared where they can be, if `share`.
    fn class(g: &mut ChaCha8Rng, sizes: &[usize], share: bool) -> ModelClass {
        let mut out = ModelClass::new();
        for (at, &n) in sizes.iter().enumerate() {
            let space = Space::numbered(NAMES[at], n).unwrap();
            let causes: Vec<&str> = NAMES[..at].iter().copied().filter(|_| g.random_bool(0.5)).collect();
            let like = NAMES[..at].iter().find_map(|l| out.with_same(&space, &causes, l).ok());
            out = match like {
                Some(same) if share => same,
                _ => out.with(&space, &causes).unwrap(),
            };
        }
        out
    }

    fn away(data: &Arrow, model: &Diagram) -> Option<Bits> {
        change(&model.joint(&NAMES[..data.target().factors()]).unwrap(), data).unwrap().bits()
    }

    #[test]
    fn the_parts_add_up_to_the_distance() {
        let g = &mut rng(41);
        let (mut shared, mut none, mut some) = (0, 0, 0);
        for round in 0..150 {
            let sizes = [vec![2, 2, 2], vec![2, 3, 2], vec![2, 2, 2, 2], vec![3, 3]][round % 4].clone();
            let class = class(g, &sizes, round % 3 == 0);
            // now and then, something that the class can say
            let data = match round % 5 {
                0 => class.fit(&data(g, &sizes)).unwrap().joint(&NAMES[..sizes.len()]).unwrap(),
                _ => data(g, &sizes),
            };
            let gap = class.gap(&data).unwrap();
            assert_eq!(gap.model(), &class.fit(&data).unwrap());
            assert_eq!(Some(gap.total()), away(&data, gap.model()));
            shared += gap.parts().iter().filter(|p| matches!(p.rule, Rule::Same { .. })).count();
            // everything, as a diagram that can say it all
            let whole = sizes.iter().enumerate().fold(ModelClass::new(), |m, (at, &n)| {
                m.with(&Space::numbered(NAMES[at], n).unwrap(), &NAMES[..at]).unwrap()
            });
            let whole = whole.fit(&data).unwrap();
            for part in gap.parts() {
                assert!(part.bits.value() > -1e-12);
                if let Rule::Independent(claim) = &part.rule {
                    let cases = claim.cases(&data).unwrap();
                    assert_eq!(cases.iter().fold(Bits::default(), |sum, c| sum.plus(&c.1)), part.bits);
                    // each case adds what it would alone, as often as it happens
                    for (case, bits) in &cases {
                        let seen: Vec<(&str, &str)> = claim.given.iter().zip(case).map(|(n, v)| (n.as_str(), v.as_str())).collect();
                        let often = data.at(0).iter().enumerate().filter(|(i, _)| {
                            let at = data.target().split(*i);
                            seen.iter().all(|(n, v)| {
                                let k = data.target().factor(n).unwrap();
                                data.target().only(k).label(at[k]) == *v
                            })
                        });
                        let often: Rational = often.map(|(_, p)| p).sum();
                        let here = whole.given(&seen, &[&claim.b, &claim.a]).unwrap();
                        let alone = Independence { given: vec![], ..claim.clone() }.cases(&here).unwrap();
                        assert_eq!(*bits, Bits::sum(alone[0].1.terms.iter().map(|(of, times)| (times * &often, of.clone()))));
                    }
                    assert_eq!(part.bits.is_zero(), part.rule.holds(&whole).unwrap(), "{}", part.rule);
                    if part.bits.is_zero() { none += 1 } else { some += 1 }
                }
            }
            if round % 5 == 0 {
                assert_eq!(gap.total(), Bits::default());
            }
        }
        assert!(shared > 20 && none > 20 && some > 20, "{shared} {none} {some}");
    }

    #[test]
    fn nothing_in_the_class_is_nearer_and_sometimes_distances_add_up() {
        let g = &mut rng(42);
        let (mut square, mut skew) = (0, 0);
        for round in 0..120 {
            let sizes = [2, 2, 2 + round % 2];
            let class = class(g, &sizes, round % 4 == 0);
            let (data, gap) = { let d = data(g, &sizes); let gap = class.gap(&d).unwrap(); (d, gap) };
            // another model of the class, in which nothing is impossible
            let other = class.fit(&random(g, &Space::unit(), data.target())).unwrap();
            let other = match away(&data, &other) { Some(_) => other, None => continue };
            let direct = away(&data, &other).unwrap();
            assert!(direct.value() >= gap.total().value() - 1e-12);
            let on = change(&other.joint(&NAMES[..3]).unwrap(), &gap.model().joint(&NAMES[..3]).unwrap()).unwrap().bits().unwrap();
            let adds_up = direct == gap.total().plus(&on);
            let causes = class.causes();
            let joined = |a: &String, b: &String| causes.iter().any(|(v, c)| (v == a && c.contains(b)) || (v == b && c.contains(a)));
            let flat = causes.iter().all(|(_, c)| c.iter().all(|a| c.iter().all(|b| a == b || joined(a, b))));
            let shares = class.rules().iter().any(|r| matches!(r, Rule::Same { .. }));
            if flat && !shares {
                assert!(adds_up);
                square += 1;
            } else {
                skew += !adds_up as usize;
            }
        }
        assert!(square > 20 && skew > 5, "{square} {skew}");
    }

    #[test]
    fn a_view_never_shows_more() {
        let g = &mut rng(43);
        let (from, to) = (Space::numbered("x", 4).unwrap(), Space::numbered("y", 3).unwrap());
        for _ in 0..60 {
            let (p, q) = (random(g, &Space::unit(), &from), random(g, &Space::unit(), &from));
            let whole = change(&p, &q).unwrap();
            let Some(all) = whole.bits() else { continue };
            let seen = whole.through(&random(g, &from, &to)).unwrap().bits().unwrap();
            assert!(seen.value() <= all.value() + 1e-12);
            assert_eq!(whole.through(&Arrow::discard(&from).unwrap()).unwrap().bits(), Some(Bits::default()));
        }
    }

    #[test]
    fn they_are_compared_exactly() {
        let log = |times: Rational, a: i64, b: i64| Bits::sum([(times, r(a, b))]);
        let one = |a, b| log(rat_int(1), a, b);
        assert_eq!(one(6, 1), one(2, 1).plus(&one(3, 1)));
        assert_eq!(log(r(1, 2), 12, 1), one(2, 1).plus(&log(r(1, 2), 3, 1)));
        assert_eq!(one(3, 2).plus(&one(2, 3)), Bits::default());
        assert_eq!(one(8, 1), log(rat_int(3), 2, 1));
        assert!(one(1 << 40, (1 << 40) + 1) != Bits::default()); // about a millionth of a millionth
        assert!(one(3, 1) != one(4, 1));
        // 2^84 and 3^53 are 0.2% apart, so the same up to that in their logarithms
        assert!(log(rat_int(84), 2, 1) != log(rat_int(53), 3, 1));
        assert_eq!(one(1, 4).value(), -2.0);
        assert_eq!(format!("{:.1}", one(8, 1)), "3.0 bits");
        // a coin that always lands on one side, against a fair one, and the other way round
        let coin = Space::numbered("coin", 2).unwrap();
        let (fair, sure) = (Arrow::uniform(&coin).unwrap(), Arrow::state(&coin, &[rat_int(1), rat_int(0)]).unwrap());
        assert_eq!(change(&fair, &sure).unwrap().bits(), Some(one(2, 1)));
        assert_eq!(change(&sure, &fair).unwrap().bits(), None);
    }
}
