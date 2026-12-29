//! Partial pooling: many groups, each with a chance of its own, that learn from each other.
//!
//! The chances of the groups are drawn from one shared distribution, and the data from the
//! chances: shared, then chance, then data. Turning that round with Bayes' rule pulls each
//! group towards what is typical, strongly if it has few data and hardly at all if it has
//! many. Nobody picks how hard to pull: [`pool`] weighs several shared distributions by how
//! well they explain all groups together, and what stays unsure about that stays in the
//! answer.
//!
//! A shared distribution is a [`Beta`], which acts like results seen beforehand. With only
//! one of them, pooling is the usual rule of thumb, "add some typical results to each
//! group":
//!
//! ```rust
//! use iprob::{pool, rat_int, Beta, Rational};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let shared = Beta::around(&r(1, 10), &rat_int(20)).unwrap(); // 2 of 20, beforehand
//! let shops = pool(&[(shared, rat_int(1))], &[(3, 5), (300, 1000)]).unwrap();
//! assert_eq!(shops.group(0).unwrap().mean(), r(3 + 2, 5 + 20)); // from 3/5 to 1/5
//! assert_eq!(shops.group(1).unwrap().mean(), r(300 + 2, 1000 + 20)); // hardly moves
//! ```
//!
//! For numbers with normal noise, [`crate::Gauss`] arrows composed in the same way pool
//! their means, for a given strength.

use crate::explain::table;
use crate::{rat_f64, rat_one, rat_zero, Error, Rational, Result};
use num_bigint::BigInt;
use rayon::prelude::*;

/// Results times shared distributions; more than this are refused.
const MOST: u128 = 1_000_000_000;
/// Products are exact up to this many binary digits,
const EXACT: u64 = 1024;
/// and are cut to this many beyond it.
const KEPT: u64 = 256;
/// Chances are then multiples of 2 to the minus this.
const DIGITS: usize = 128;

/// A distribution of an unknown chance (the beta distribution). It acts like `yes` and `no`
/// results seen beforehand; they need not be whole numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Beta {
    yes: Rational,
    no: Rational,
}

impl Beta {
    /// From results seen beforehand. Both must be positive. `1, 1` is the uniform
    /// distribution.
    pub fn new(yes: Rational, no: Rational) -> Result<Self> {
        if yes <= rat_zero() || no <= rat_zero() {
            return Err(Error::Malformed(format!("`{yes}` and `{no}` must both be positive")));
        }
        Ok(Self { yes, no })
    }

    /// Around a mean, as firmly as after seeing `strength` results.
    pub fn around(mean: &Rational, strength: &Rational) -> Result<Self> {
        Self::new(mean * strength, (rat_one() - mean) * strength)
    }

    /// The mean of the chance, which is also the chance that the next result is a yes.
    pub fn mean(&self) -> Rational {
        &self.yes / self.strength()
    }

    /// How many results it acts like.
    pub fn strength(&self) -> Rational {
        &self.yes + &self.no
    }

    /// The variance of the chance.
    pub fn variance(&self) -> Rational {
        self.mean() * (rat_one() - self.mean()) / (self.strength() + rat_one())
    }

    /// What is known after `yes` of `of` new results were a yes.
    pub fn after(&self, yes: u64, of: u64) -> Result<Self> {
        let no = of.checked_sub(yes).ok_or_else(|| too_many(yes, of))?;
        Ok(Self { yes: &self.yes + whole(yes), no: &self.no + whole(no) })
    }
}

fn whole(n: u64) -> Rational {
    Rational::from_integer(n.into())
}

fn too_many(yes: u64, of: u64) -> Error {
    Error::Malformed(format!("there cannot be {yes} of {of}"))
}

/// A product of positive whole numbers, `digits * 2^twos`, with the lowest digits cut off
/// once it is long.
struct Product {
    digits: BigInt,
    twos: i64,
    exact: bool,
}

impl Product {
    /// `start (start + step) (start + 2 step) ...`, with `count` factors, for each count.
    fn rising(runs: &[(&BigInt, u64)], step: &BigInt) -> Self {
        let mut out = Self { digits: 1.into(), twos: 0, exact: true };
        for (start, count) in runs {
            let mut factor = (*start).clone();
            for _ in 0..*count {
                out.digits *= &factor;
                factor += step;
                let long = out.digits.bits();
                if long > EXACT {
                    out.digits >>= long - KEPT;
                    out.twos += (long - KEPT) as i64;
                    out.exact = false;
                }
            }
        }
        out
    }
}

/// How likely all the groups are together, as a fraction of two products.
fn evidence(shared: &Beta, groups: &[(u64, u64)]) -> (Product, Product) {
    // over a common bottom, which then cancels
    let step = shared.yes.denom() * shared.no.denom();
    let (yes, no) = (shared.yes.numer() * shared.no.denom(), shared.no.numer() * shared.yes.denom());
    let both = &yes + &no;
    let top: Vec<_> = groups.iter().flat_map(|&(s, n)| [(&yes, s), (&no, n - s)]).collect();
    let bottom: Vec<_> = groups.iter().map(|&(_, n)| (&both, n)).collect();
    (Product::rising(&top, &step), Product::rising(&bottom, &step))
}

/// Groups that learn from each other. See [`pool`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pool {
    shared: Vec<(Beta, Rational)>,
    groups: Vec<(u64, u64)>,
    exact: bool,
}

/// What is known about one chance: a mixture of [`Beta`] distributions, one for each shared
/// distribution that may be right.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chance {
    parts: Vec<(Beta, Rational)>,
}

/// Pool groups, each given as `(yes, of)`: how many of its results were a yes.
///
/// `shared` lists the distributions that the chances of the groups may come from, and how
/// much each one is believed beforehand; the beliefs need not add to 1. List several
/// strengths, from loose to firm. If the data end up at the end of the list, extend it.
///
/// The groups must be alike as far as anyone knows beforehand. What is known to set some
/// apart belongs in the model, not in the pool.
pub fn pool(shared: &[(Beta, Rational)], groups: &[(u64, u64)]) -> Result<Pool> {
    if let Some(&(yes, of)) = groups.iter().find(|(yes, of)| yes > of) {
        return Err(too_many(yes, of));
    }
    if shared.iter().any(|s| s.1 < rat_zero()) || shared.iter().all(|s| s.1 == rat_zero()) {
        return Err(Error::Malformed("beliefs cannot be negative, and one must be positive".into()));
    }
    let shared: Vec<_> = shared.iter().filter(|s| s.1 != rat_zero()).cloned().collect();
    let results: u128 = groups.iter().map(|g| g.1 as u128).sum();
    if results * shared.len() as u128 > MOST {
        return Err(Error::Malformed(format!("{results} results are too many for {} shared distributions", shared.len())));
    }
    let found: Vec<(Product, Product)> = shared.par_iter().map(|s| evidence(&s.0, groups)).collect();
    let exact = found.iter().all(|(top, bottom)| top.exact && bottom.exact);
    let chances = if exact {
        let weights: Vec<Rational> = found
            .into_iter()
            .zip(&shared)
            .map(|((top, bottom), s)| Rational::new(top.digits, bottom.digits) * &s.1)
            .collect();
        let total: Rational = weights.iter().sum();
        weights.into_iter().map(|w| w / &total).collect()
    } else {
        rounded(found, &shared)
    };
    let shared = shared.into_iter().map(|s| s.0).zip(chances).collect();
    Ok(Pool { shared, groups: groups.to_vec(), exact })
}

/// The chances from evidence that is not exact, as multiples of a tiny number that still
/// add to 1.
fn rounded(found: Vec<(Product, Product)>, shared: &[(Beta, Rational)]) -> Vec<Rational> {
    let parts: Vec<(BigInt, BigInt, i64)> = found
        .into_iter()
        .zip(shared)
        .map(|((top, bottom), s)| (top.digits * s.1.numer(), bottom.digits * s.1.denom(), top.twos - bottom.twos))
        .collect();
    let size = |(top, bottom, twos): &(BigInt, BigInt, i64)| top.bits() as i64 - bottom.bits() as i64 + twos;
    let largest = parts.iter().map(size).max().expect("there is a shared distribution");
    // whole numbers with the largest about 2^KEPT; what is far smaller becomes 0
    let weights: Vec<BigInt> = parts
        .iter()
        .map(|part| {
            if largest - size(part) > KEPT as i64 {
                return BigInt::default();
            }
            let shift = KEPT as i64 + part.2 - largest;
            (&part.0 << shift.max(0) as usize) / (&part.1 << (-shift).max(0) as usize)
        })
        .collect();
    let total: BigInt = weights.iter().sum();
    let unit = BigInt::from(1) << DIGITS;
    let mut chances: Vec<BigInt> = weights.iter().map(|w| (w << DIGITS) / &total).collect();
    let rest = &unit - chances.iter().sum::<BigInt>();
    *chances.iter_mut().max().expect("not empty") += rest;
    chances.into_iter().map(|c| Rational::new(c, unit.clone())).collect()
}

impl Pool {
    /// The shared distributions, and how likely each is after all groups are seen.
    pub fn shared(&self) -> &[(Beta, Rational)] {
        &self.shared
    }

    /// Whether those chances are exact. With many data the exact fractions would be too
    /// long, and the chances are rounded, to more than 30 decimals.
    pub fn exact(&self) -> bool {
        self.exact
    }

    fn known(&self, yes: u64, of: u64) -> Result<Chance> {
        let part = |(b, p): &(Beta, Rational)| Ok((b.after(yes, of)?, p.clone()));
        Ok(Chance { parts: self.shared.iter().filter(|s| s.1 != rat_zero()).map(part).collect::<Result<_>>()? })
    }

    /// What is known about the chance of one of the groups.
    pub fn group(&self, k: usize) -> Result<Chance> {
        let &(yes, of) = self.groups.get(k).ok_or(Error::IndexOutOfBounds(k))?;
        self.known(yes, of)
    }

    /// What is known about a group without any data yet, if it is like the others.
    pub fn newcomer(&self) -> Chance {
        self.known(0, 0).expect("0 of 0 is possible")
    }

    /// Every group alone and pooled, as plain text. `name` says what each one is called.
    pub fn describe(&self, name: impl Fn(usize) -> String) -> String {
        let about = |r: &Rational| format!("{:.3}", rat_f64(r));
        let sd = |c: &Chance| format!("{:.3}", rat_f64(&c.variance()).sqrt());
        let mut rows = vec![["group", "data", "alone", "pooled", "give or take"].map(String::from).to_vec()];
        for (k, &(yes, of)) in self.groups.iter().enumerate() {
            let chance = self.group(k).expect("it is one of the groups");
            let alone = if of == 0 { "-".into() } else { about(&(whole(yes) / whole(of))) };
            rows.push(vec![name(k), format!("{yes} of {of}"), alone, about(&chance.mean()), sd(&chance)]);
        }
        let new = self.newcomer();
        rows.push(vec!["a newcomer".into(), "none".into(), "-".into(), about(&new.mean()), sd(&new)]);
        table(&rows)
    }
}

impl Chance {
    /// The parts of the mixture, and how likely each is.
    pub fn parts(&self) -> &[(Beta, Rational)] {
        &self.parts
    }

    /// The mean, which is also the chance that the next result is a yes.
    pub fn mean(&self) -> Rational {
        self.parts.iter().map(|(b, p)| p * b.mean()).sum()
    }

    /// The variance. It includes what is unsure about the shared distribution.
    pub fn variance(&self) -> Rational {
        self.parts.iter().map(|(b, p)| p * b.variance()).sum::<Rational>() + self.unsettled()
    }

    /// The part of the variance that comes from not knowing the shared distribution, and
    /// with it how hard to pull. It would be missing if one had simply been picked.
    pub fn unsettled(&self) -> Rational {
        let mean = self.mean();
        self.parts.iter().map(|(b, p)| p * (b.mean() - &mean) * (b.mean() - &mean)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use crate::{given, rat_abs, rat_int, Arrow, Gauss, Space};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn some_shared(g: &mut ChaCha8Rng, n: usize) -> Vec<(Beta, Rational)> {
        let one = |g: &mut ChaCha8Rng| r(g.random_range(1..9), g.random_range(1..4));
        (0..n).map(|_| (Beta::new(one(g), one(g)).unwrap(), one(g))).collect()
    }

    /// The whole model as arrows: the shared distribution, then every single result, then
    /// one more result of the first group. Bayes' rule on those gives the same answers.
    #[test]
    fn it_is_bayes_rule_on_composed_arrows() {
        let g = &mut rng(91);
        for _ in 0..25 {
            let shared = some_shared(g, 3);
            let sizes = [g.random_range(0..4usize), g.random_range(0..4), g.random_range(0..3)];
            let which = Space::numbered("shared", 3).unwrap();
            // which group each result belongs to; the last is the one to predict
            let owner: Vec<usize> =
                (0..3).flat_map(|k| vec![k; sizes[k]]).chain([0]).collect();
            let results = Space::numbered("results", 1 << owner.len()).unwrap();
            let is_yes = |all: usize, at: usize| all >> at & 1 == 1;
            let row = |s: &Beta| -> Vec<Rational> {
                (0..results.size())
                    .map(|all| {
                        let (mut seen, mut chance) = ([(0, 0); 3], rat_one());
                        for (at, &k) in owner.iter().enumerate() {
                            let next = s.after(seen[k].0, seen[k].1).unwrap().mean();
                            chance *= if is_yes(all, at) { next } else { rat_one() - next };
                            seen[k] = (seen[k].0 + is_yes(all, at) as u64, seen[k].1 + 1);
                        }
                        chance
                    })
                    .collect()
            };
            let model = Arrow::new(&which, &results, &shared.iter().map(|s| row(&s.0)).collect::<Vec<_>>()).unwrap();
            let total: Rational = shared.iter().map(|s| &s.1).sum();
            let prior = Arrow::state(&which, &shared.iter().map(|s| &s.1 / &total).collect::<Vec<_>>()).unwrap();
            let last = owner.len() - 1;
            let before = Space::numbered("before", 1 << last).unwrap();
            let forget = Arrow::function(&results, &before, |all| all & (before.size() - 1)).unwrap();
            let back = model.then(&forget).unwrap().invert(&prior).unwrap().arrow;
            let next: Vec<Rational> = (0..results.size()).map(|all| rat_int(is_yes(all, last) as i64)).collect();
            let next = given(&prior.then(&model).unwrap(), &forget, &next).unwrap();
            for all in 0..before.size() {
                let mut groups = sizes.map(|n| (0, n as u64));
                (0..last).for_each(|at| groups[owner[at]].0 += is_yes(all, at) as u64);
                let found = pool(&shared, &groups).unwrap();
                assert!(found.exact());
                assert_eq!(found.shared().iter().map(|s| s.1.clone()).collect::<Vec<_>>(), back.at(all));
                assert_eq!(Some(&found.group(0).unwrap().mean()), next.at(all));
            }
        }
    }

    /// Against the integral that defines the distribution, for whole numbers.
    #[test]
    fn a_beta_is_what_its_integral_says() {
        // the integral of x^a (1 - x)^b from 0 to 1, by writing out the power
        let area = |a: i64, b: i64| -> Rational {
            let (mut sum, mut choose) = (rat_zero(), rat_one());
            for k in 0..=b {
                let term = &choose / rat_int(a + k + 1);
                sum += if k % 2 == 0 { term } else { -term };
                choose = choose * rat_int(b - k) / rat_int(k + 1);
            }
            sum
        };
        for (a, b) in [(1, 1), (2, 5), (7, 3)] {
            let beta = Beta::new(rat_int(a), rat_int(b)).unwrap();
            let moment = |s: i64, f: i64| area(a - 1 + s, b - 1 + f) / area(a - 1, b - 1);
            assert_eq!(beta.mean(), moment(1, 0));
            assert_eq!(beta.variance(), moment(2, 0) - moment(1, 0) * moment(1, 0));
            for (s, f) in [(0, 0), (3, 1), (4, 6)] {
                assert_eq!(beta.after(s, s + f).unwrap().mean(), moment(s as i64 + 1, f as i64) / moment(s as i64, f as i64));
                let (top, bottom) = evidence(&beta, &[(s, s + f)]);
                assert_eq!(Rational::new(top.digits, bottom.digits), moment(s as i64, f as i64));
            }
        }
    }

    #[test]
    fn one_shared_distribution_adds_typical_results() {
        let g = &mut rng(92);
        for _ in 0..50 {
            let (mean, strength) = (r(g.random_range(1..10), 10), r(g.random_range(1..90), 2));
            let of = g.random_range(1..500);
            let yes = g.random_range(0..=of);
            let shared = Beta::around(&mean, &strength).unwrap();
            assert_eq!((shared.mean(), shared.strength()), (mean.clone(), strength.clone()));
            let found = pool(&[(shared, r(1, 1))], &[(yes, of), (0, 9)]).unwrap();
            let chance = found.group(0).unwrap();
            assert_eq!(chance.mean(), (whole(yes) + &mean * &strength) / (whole(of) + &strength));
            // so it lies between alone and typical, nearer to typical with fewer data
            let share = &strength / (whole(of) + &strength);
            assert_eq!(chance.mean(), &share * &mean + (rat_one() - &share) * whole(yes) / whole(of));
            assert_eq!((chance.unsettled(), found.newcomer().mean()), (rat_zero(), mean));
        }
    }

    #[test]
    fn it_learns_how_hard_to_pull() {
        let half = |strength| (Beta::around(&r(1, 2), &rat_int(strength)).unwrap(), r(1, 1));
        let shared = [half(2), half(20), half(2000)];
        let (alike, apart) = (vec![(50, 100); 12], [(5, 100), (95, 100)].repeat(6));
        let (alike, apart) = (pool(&shared, &alike).unwrap(), pool(&shared, &apart).unwrap());
        assert!(alike.shared()[2].1 > r(9, 10));
        assert!(apart.shared()[0].1 > r(9, 10));
        // the same data in a group mean different things in different company
        let with = |company: &[(u64, u64)]| {
            pool(&shared, &[company, &[(8, 10)]].concat()).unwrap().group(company.len()).unwrap().mean()
        };
        assert!(with(&[(50, 100); 12]) < r(52, 100));
        assert!(with(&[(5, 100), (95, 100)].repeat(6)) > r(70, 100));
        let unsure = pool(&shared, &[(5, 10), (8, 10)]).unwrap().group(1).unwrap();
        assert!(unsure.unsettled() > rat_zero() && unsure.unsettled() < unsure.variance());
    }

    /// Rounded chances against exact ones, on data just long enough to be rounded.
    #[test]
    fn rounding_is_far_below_what_anyone_sees() {
        let g = &mut rng(93);
        for _ in 0..10 {
            let shared = some_shared(g, 5);
            let groups: Vec<(u64, u64)> = (0..12)
                .map(|_| {
                    let of = g.random_range(20..150);
                    (g.random_range(0..=of), of)
                })
                .collect();
            let found = pool(&shared, &groups).unwrap();
            assert!(!found.exact());
            // the exact ones, one result at a time
            let weights: Vec<Rational> = shared
                .iter()
                .map(|(s, belief)| {
                    let up = |start: &Rational, n: u64| (0..n).map(|i| start + whole(i)).product::<Rational>();
                    let one = |&(y, n): &(u64, u64)| up(&s.yes, y) * up(&s.no, n - y) / up(&s.strength(), n);
                    belief * groups.iter().map(one).product::<Rational>()
                })
                .collect();
            let total: Rational = weights.iter().sum();
            let tiny = Rational::new(1.into(), BigInt::from(10).pow(30));
            for ((_, chance), weight) in found.shared().iter().zip(&weights) {
                assert!(rat_abs(&(chance - weight / &total)) < tiny);
            }
            assert_eq!(found.shared().iter().map(|s| &s.1).sum::<Rational>(), rat_one());
        }
    }

    /// The same shape with normal noise needs nothing new: a common mean, then the means of
    /// the groups, then their averages.
    #[test]
    fn normal_groups_pool_by_composing() {
        let one = |v: Rational| vec![vec![v]];
        let common = Gauss::state(&["common"], &[r(50, 1)], &one(r(100, 1))).unwrap();
        let diagonal = |a: Rational, b: Rational| vec![vec![a, r(0, 1)], vec![r(0, 1), b]];
        let ones = [vec![r(1, 1)], vec![r(1, 1)]];
        let zeros = [r(0, 1), r(0, 1)];
        let means = Gauss::new(&["common"], &["a", "b"], &ones, &zeros, &diagonal(r(4, 1), r(4, 1))).unwrap();
        // 36 is the variance of one result; `a` has 3 of them, and `b` has 900
        let eye = diagonal(r(1, 1), r(1, 1));
        let averages = Gauss::new(&["a", "b"], &["seen a", "seen b"], &eye, &zeros, &diagonal(r(12, 1), r(1, 25))).unwrap();
        let all = common.then(&means).unwrap().then(&averages.graph().unwrap()).unwrap();
        let seen = [("seen a", r(70, 1)), ("seen b", r(60, 1))];
        let now = all.given(&seen, &["a", "b"]).unwrap();
        assert!(now.shift()[0] > r(60, 1) && now.shift()[0] < r(64, 1)); // pulled most of the way
        assert!(rat_abs(&(&now.shift()[1] - r(60, 1))) < r(1, 10)); // stays
        // by hand, for a common mean that is known: weights 1/12 and 1/4
        let known = Gauss::state(&["common"], &[r(50, 1)], &one(r(0, 1))).unwrap();
        let all = known.then(&means).unwrap().then(&averages.graph().unwrap()).unwrap();
        assert_eq!(all.given(&seen, &["a"]).unwrap().shift(), [(r(70, 12) + r(50, 4)) / (r(1, 12) + r(1, 4))]);
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let flat = Beta::new(r(1, 1), r(1, 1)).unwrap();
        assert!(Beta::new(r(0, 1), r(1, 1)).is_err() && Beta::around(&r(1, 1), &r(5, 1)).is_err());
        assert!(flat.after(3, 2).is_err());
        assert!(pool(&[], &[(1, 2)]).is_err());
        assert!(pool(&[(flat.clone(), r(0, 1))], &[(1, 2)]).is_err());
        assert!(pool(&[(flat.clone(), r(-1, 1)), (flat.clone(), r(2, 1))], &[(1, 2)]).is_err());
        assert!(pool(&[(flat.clone(), r(1, 1))], &[(3, 2)]).is_err());
        assert!(pool(&[(flat.clone(), r(1, 1))], &[(1, u64::MAX), (1, u64::MAX)]).is_err());
        let none = pool(&[(flat, r(1, 1))], &[]).unwrap();
        assert!(none.group(0).is_err());
        assert_eq!(none.newcomer().mean(), r(1, 2));
        assert!(none.describe(|k| k.to_string()).contains("a newcomer"));
    }
}
