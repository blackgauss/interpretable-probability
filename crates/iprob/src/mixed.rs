//! Arrows that carry a finite value and some numbers at once.
//!
//! A [`Mixed`] arrow takes a point of a finite space together with numbers, and gives
//! another point together with other numbers. For each point that goes in it has a list
//! of [`Part`]s: with some chance, this point comes out and the numbers go through that
//! [`Gauss`] arrow. Finite [`Arrow`]s and [`Gauss`] arrows are both of this kind, so all
//! of them now live in one category. Joining is exact, and two of these arrows are the
//! same exactly if they are equal here: different normal distributions never add up to
//! the same thing in two ways.
//!
//! What goes in as a number cannot change the chances of what comes out as a point. So
//! Bayes' rule leaves this category: which group a measurement comes from depends on the
//! measurement, by a formula with square roots and exponentials. These are no fractions,
//! so [`Mixed::which`] gives ranges that are certain to hold the chances, not rounded
//! numbers. (Without chance, numbers can decide: see [`crate::regions`].)
//!
//! ```rust
//! use iprob::{Arrow, Gauss, Mixed, Rational, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let kind = Space::new("kind", &["cat", "dog"]).unwrap();
//! let kinds = Arrow::state(&kind, &[r(1, 2), r(1, 2)]).unwrap();
//! let weight = |mean, variance| Gauss::state(&["kg"], &[r(mean, 1)], &[vec![r(variance, 1)]]).unwrap();
//! let weigh = Mixed::switch(&kind, &[weight(4, 1), weight(20, 64)]).unwrap();
//! let pets = Mixed::from(&kinds).then(&weigh.graph().unwrap()).unwrap();
//!
//! assert_eq!(pets.moments().unwrap().whole.shift(), [r(12, 1)]); // exact
//! let which = pets.which(&[("kg", r(6, 1))]).unwrap();
//! assert!(which[0].low > r(4, 5) && which[0].high < r(9, 10)); // a cat, likely
//! assert!(&which[0].high - &which[0].low < r(1, 100_000_000_000));
//! ```

use crate::explain::table;
use crate::{rat_int, rat_one, rat_zero, Arrow, Error, Gauss, Interval, Rational, Result, Space};
use num_bigint::BigInt;
use std::collections::BTreeMap;

/// More parts than this are refused.
const MOST: usize = 100_000;
/// Ranges are rounded outwards to multiples of one over this.
const GRID: i64 = 1_000_000_000_000;
/// Binary digits after the point in the working of ranges.
const BITS: usize = 160;

/// One way for a [`Mixed`] arrow to go.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// How likely it is.
    pub chance: Rational,
    /// The point that comes out.
    pub to: usize,
    /// What happens to the numbers.
    pub numbers: Gauss,
}

/// An arrow from a point and some numbers to a point and some numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mixed {
    source: Space,
    from: Vec<String>,
    target: Space,
    to: Vec<String>,
    rows: Vec<Vec<Part>>,
}

/// The mean and spread of the numbers in a [`Mixed`] distribution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moments {
    /// The normal distribution with the same mean and covariance.
    pub whole: Gauss,
    /// The part of the covariance that is left when the point is known, on average.
    pub within: Vec<Vec<Rational>>,
    /// The part that comes from different points having different means. The two add up
    /// to the covariance.
    pub between: Vec<Vec<Rational>>,
}

fn strs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

fn too_many() -> Error {
    Error::Malformed(format!("there would be more than {MOST} parts"))
}

impl From<&Arrow> for Mixed {
    fn from(arrow: &Arrow) -> Self {
        let nothing = Gauss::identity(&[]).expect("no numbers");
        let part = |(to, p): (usize, &Rational)| Part { chance: p.clone(), to, numbers: nothing.clone() };
        let rows = arrow.kernel().rows().iter().map(|row| row.iter().enumerate().map(part).collect());
        Self::made((arrow.source(), &[]), (arrow.target(), &[]), rows.collect())
    }
}

impl From<&Gauss> for Mixed {
    fn from(gauss: &Gauss) -> Self {
        let (one, part) = (Space::unit(), Part { chance: rat_one(), to: 0, numbers: gauss.clone() });
        Self::made((&one, gauss.from()), (&one, gauss.to()), vec![vec![part]])
    }
}

impl Mixed {
    /// The arrow with these parts for each point of `source`. Its numbers are named
    /// `from` where they go in and `to` where they come out.
    pub fn new(source: &Space, from: &[&str], target: &Space, to: &[&str], rows: &[Vec<Part>]) -> Result<Self> {
        if rows.len() != source.size() {
            return Err(Error::SizeMismatch { got: rows.len(), want: source.size() });
        }
        if rows.iter().map(Vec::len).sum::<usize>() > MOST {
            return Err(too_many());
        }
        for (i, row) in rows.iter().enumerate() {
            for part in row {
                if part.to >= target.size() {
                    return Err(Error::IndexOutOfBounds(part.to));
                }
                if part.numbers.from() != from || part.numbers.to() != to {
                    return Err(Error::Malformed("a part has other numbers than the arrow".into()));
                }
            }
            let fine = row.iter().all(|p| p.chance >= rat_zero());
            if !fine || row.iter().map(|p| &p.chance).sum::<Rational>() != rat_one() {
                return Err(Error::Malformed(format!("the chances for `{}` do not add up to 1", source.label(i))));
            }
        }
        let own = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        Ok(Self::made((source, &own(from)), (target, &own(to)), rows.to_vec()))
    }

    /// Put the parts in order, and equal ones together.
    fn made(from: (&Space, &[String]), to: (&Space, &[String]), rows: Vec<Vec<Part>>) -> Self {
        let tidy = |row: Vec<Part>| {
            let mut all: BTreeMap<(usize, Gauss), Rational> = BTreeMap::new();
            for part in row.into_iter().filter(|p| p.chance != rat_zero()) {
                *all.entry((part.to, part.numbers)).or_default() += part.chance;
            }
            all.into_iter().map(|((to, numbers), chance)| Part { chance, to, numbers }).collect()
        };
        Self {
            source: from.0.clone(),
            from: from.1.to_vec(),
            target: to.0.clone(),
            to: to.1.to_vec(),
            rows: rows.into_iter().map(tidy).collect(),
        }
    }

    /// For each point, another arrow between numbers. The point itself is not kept; for
    /// that, use [`Mixed::graph`].
    pub fn switch(points: &Space, each: &[Gauss]) -> Result<Self> {
        let Some(first) = each.first() else {
            return Err(Error::SizeMismatch { got: 0, want: points.size() });
        };
        let row = |g: &Gauss| vec![Part { chance: rat_one(), to: 0, numbers: g.clone() }];
        let rows: Vec<_> = each.iter().map(row).collect();
        Self::new(points, &strs(first.from()), &Space::unit(), &strs(first.to()), &rows)
    }

    /// The groups and numbers under which these cases are likeliest: each group is as
    /// frequent as it was seen, and normal with the mean and covariance of its cases.
    pub fn of_data(groups: &Space, to: &[&str], cases: &[(usize, Vec<Rational>)]) -> Result<Self> {
        let mut each = vec![vec![]; groups.size()];
        for (group, numbers) in cases {
            each.get_mut(*group).ok_or(Error::IndexOutOfBounds(*group))?.push(numbers.clone());
        }
        let part = |(to_point, rows): (usize, &Vec<Vec<Rational>>)| {
            let chance = rat_int(rows.len() as i64) / rat_int(cases.len() as i64);
            Ok(Part { chance, to: to_point, numbers: Gauss::of_data(to, rows)? })
        };
        let parts: Result<Vec<_>> = each.iter().enumerate().filter(|(_, rows)| !rows.is_empty()).map(part).collect();
        Self::new(&Space::unit(), &[], groups, to, &[parts?])
    }

    /// Do nothing.
    pub fn identity(points: &Space, names: &[&str]) -> Result<Self> {
        Mixed::from(&Arrow::identity(points)?).beside(&Mixed::from(&Gauss::identity(names)?))
    }

    /// Use the point and the numbers twice.
    pub fn copy(points: &Space, names: &[&str]) -> Result<Self> {
        Mixed::from(&Arrow::copy(points)?).beside(&Mixed::from(&Gauss::copy(names)?))
    }

    /// Forget everything.
    pub fn discard(points: &Space, names: &[&str]) -> Result<Self> {
        Mixed::from(&Arrow::discard(points)?).beside(&Mixed::from(&Gauss::discard(names)?))
    }

    /// The points that go in, and the names of the numbers.
    pub fn source(&self) -> (&Space, &[String]) {
        (&self.source, &self.from)
    }

    /// The points that come out, and the names of the numbers.
    pub fn target(&self) -> (&Space, &[String]) {
        (&self.target, &self.to)
    }

    /// The parts for each point that goes in. No two of a row are alike.
    pub fn rows(&self) -> &[Vec<Part>] {
        &self.rows
    }

    /// First this arrow, then `next`.
    pub fn then(&self, next: &Mixed) -> Result<Self> {
        if self.target() != next.source() {
            return Err(Error::Malformed(format!(
                "{} ({}) goes out, but {} ({}) is needed",
                self.target.name(),
                self.to.join(", "),
                next.source.name(),
                next.from.join(", ")
            )));
        }
        if self.rows.iter().flatten().map(|p| next.rows[p.to].len()).sum::<usize>() > MOST {
            return Err(too_many());
        }
        let join = |row: &Vec<Part>| {
            let pairs = row.iter().flat_map(|a| next.rows[a.to].iter().map(move |b| (a, b)));
            pairs
                .map(|(a, b)| {
                    Ok(Part { chance: &a.chance * &b.chance, to: b.to, numbers: a.numbers.then(&b.numbers)? })
                })
                .collect::<Result<Vec<_>>>()
        };
        let rows = self.rows.iter().map(join).collect::<Result<_>>()?;
        Ok(Self::made(self.source(), next.target(), rows))
    }

    /// Both arrows at once, separately.
    pub fn beside(&self, other: &Mixed) -> Result<Self> {
        let count = |m: &Mixed| m.rows.iter().map(Vec::len).sum::<usize>();
        if count(self).saturating_mul(count(other)) > MOST {
            return Err(too_many());
        }
        let n = other.target.size();
        let mut rows = vec![];
        for one in &self.rows {
            for two in &other.rows {
                let pairs = one.iter().flat_map(|a| two.iter().map(move |b| (a, b)));
                let part = |(a, b): (&Part, &Part)| {
                    let numbers = a.numbers.beside(&b.numbers)?;
                    Ok(Part { chance: &a.chance * &b.chance, to: a.to * n + b.to, numbers })
                };
                rows.push(pairs.map(part).collect::<Result<Vec<_>>>()?);
            }
        }
        let names = |a: &[String], b: &[String]| [a, b].concat();
        Ok(Self::made(
            (&self.source.times(&other.source), &names(&self.from, &other.from)),
            (&self.target.times(&other.target), &names(&self.to, &other.to)),
            rows,
        ))
    }

    /// Keep what goes in, next to what comes out.
    pub fn graph(&self) -> Result<Self> {
        let names = strs(&self.from);
        Self::copy(&self.source, &names)?.then(&Self::identity(&self.source, &names)?.beside(self)?)
    }

    /// The distribution of what comes out for this point and these numbers.
    pub fn at(&self, point: usize, numbers: &[Rational]) -> Result<Self> {
        let row = self.rows.get(point).ok_or(Error::IndexOutOfBounds(point))?;
        let part = |p: &Part| Ok(Part { numbers: p.numbers.at(numbers)?, ..p.clone() });
        let row = row.iter().map(part).collect::<Result<_>>()?;
        Ok(Self::made((&Space::unit(), &[]), self.target(), vec![row]))
    }

    /// Only these of the numbers that come out.
    pub fn only(&self, wanted: &[&str]) -> Result<Self> {
        let part = |p: &Part| Ok(Part { numbers: p.numbers.only(wanted)?, ..p.clone() });
        let rows = self.rows.iter().map(|row| row.iter().map(part).collect::<Result<_>>()).collect::<Result<_>>()?;
        let names: Vec<String> = wanted.iter().map(|n| n.to_string()).collect();
        Ok(Self::made(self.source(), (&self.target, &names), rows))
    }

    /// Only the points, without the numbers. No number changes their chances, so this is
    /// an arrow between finite spaces.
    pub fn arrow(&self) -> Result<Arrow> {
        let row = |row: &Vec<Part>| {
            let mut chances = vec![rat_zero(); self.target.size()];
            row.iter().for_each(|p| chances[p.to] += &p.chance);
            chances
        };
        Arrow::new(&self.source, &self.target, &self.rows.iter().map(row).collect::<Vec<_>>())
    }

    /// The parts of a distribution, which nothing goes into.
    fn parts(&self) -> Result<&[Part]> {
        if self.source.size() != 1 || !self.from.is_empty() {
            return Err(Error::Malformed("this is not a distribution, as something goes in".into()));
        }
        Ok(&self.rows[0])
    }

    /// The mean and covariance of the numbers in a distribution, and how much of the
    /// covariance is within points and between them. All of it is exact, but the shape is
    /// lost: a distribution with two peaks has the same moments as one with a single one.
    pub fn moments(&self) -> Result<Moments> {
        let parts = self.parts()?;
        let n = self.to.len();
        let mut groups: BTreeMap<usize, (Rational, Vec<Rational>)> = BTreeMap::new();
        let mut whole = vec![vec![rat_zero(); n]; n];
        let mut mean = vec![rat_zero(); n];
        for p in parts {
            let group = groups.entry(p.to).or_insert_with(|| (rat_zero(), vec![rat_zero(); n]));
            group.0 += &p.chance;
            let (m, s) = (p.numbers.shift(), p.numbers.noise());
            for i in 0..n {
                group.1[i] += &p.chance * &m[i];
                mean[i] += &p.chance * &m[i];
                for j in 0..n {
                    whole[i][j] += &p.chance * (&s[i][j] + &m[i] * &m[j]);
                }
            }
        }
        let mut between = vec![vec![rat_zero(); n]; n];
        for i in 0..n {
            for j in 0..n {
                let square = &mean[i] * &mean[j];
                let sum: Rational = groups.values().map(|(chance, m)| &m[i] * &m[j] / chance).sum();
                between[i][j] = sum - &square;
                whole[i][j] -= square;
            }
        }
        let less = |(a, b): (&Vec<Rational>, &Vec<Rational>)| a.iter().zip(b).map(|(a, b)| a - b).collect();
        let within = whole.iter().zip(&between).map(less).collect();
        Ok(Moments { whole: Gauss::state(&strs(&self.to), &mean, &whole)?, within, between })
    }

    /// A distribution, once it is known that the factor `name` of the points is `label`.
    /// This is exact.
    pub fn when(&self, name: &str, label: &str) -> Result<Self> {
        let parts = self.parts()?;
        let factor = (0..self.target.factors()).map(|k| Arrow::wires(&self.target, &[k]));
        let factor = factor.collect::<Result<Vec<_>>>()?.into_iter().find(|w| w.target().name() == name);
        let factor = factor.ok_or_else(|| Error::Malformed(format!("there is no `{name}`")))?;
        let at = factor.target().point(label)?;
        let kept: Vec<&Part> = parts.iter().filter(|p| factor.at(p.to)[at] == rat_one()).collect();
        let total: Rational = kept.iter().map(|p| &p.chance).sum();
        if total == rat_zero() {
            return Err(Error::Malformed(format!("`{name}` is never `{label}`")));
        }
        let row = kept.into_iter().map(|p| Part { chance: &p.chance / &total, ..p.clone() }).collect();
        Ok(Self::made(self.source(), self.target(), vec![row]))
    }

    /// In a distribution, how likely each point is once these numbers were seen. The
    /// chance itself is certain to lie in the range, whose ends are at most a few
    /// trillionths apart.
    ///
    /// Each part needs noise in every direction of what was seen. Otherwise a value may
    /// have probability 0 with a density for some points and not for others.
    pub fn which(&self, seen: &[(&str, Rational)]) -> Result<Vec<Interval>> {
        let names: Vec<&str> = seen.iter().map(|s| s.0).collect();
        let values: Vec<Rational> = seen.iter().map(|s| s.1.clone()).collect();
        let mut sizes = vec![];
        for part in self.parts()? {
            let (spread, far) = part.numbers.only(&names)?.density(&values)?;
            sizes.push((part, spread, far));
        }
        // The density of a part is exp(-far / 2) / sqrt(spread), up to a common factor.
        // Compare all with the nearest one, so that nothing vanishes by being small.
        let (_, spread, far) = sizes.iter().min_by(|a, b| a.2.cmp(&b.2)).expect("the chances add up to 1");
        let mut low = vec![rat_zero(); self.target.size()];
        let mut high = low.clone();
        for (part, s, f) in &sizes {
            let (root, fall) = (root(&(spread / s)), fall(&((f - far) / rat_int(2))));
            low[part.to] += &part.chance * &root.low * &fall.low;
            high[part.to] += &part.chance * &root.high * &fall.high;
        }
        let (all_low, all_high): (Rational, Rational) = (low.iter().sum(), high.iter().sum());
        let grid = rat_int(GRID);
        let range = |(l, h): (&Rational, &Rational)| {
            // least if this one is small and all others are large, and the other way round
            let least = &all_high - h + l;
            let most = &all_low - l + h;
            let ends = Interval { low: l / least, high: h / most };
            if ends.low == ends.high {
                return ends;
            }
            Interval { low: (ends.low * &grid).floor() / &grid, high: (ends.high * &grid).ceil() / &grid }
        };
        Ok(low.iter().zip(&high).map(range).collect())
    }

    /// The parts as plain text, one to a line.
    pub fn describe(&self) -> String {
        let mut rows = vec![vec![format!("{} -> {}", self.source.name(), self.target.name()), "chance".into(), "numbers".into()]];
        for (i, row) in self.rows.iter().enumerate() {
            for p in row {
                let numbers = (0..self.to.len()).map(|k| {
                    let times = p.numbers.matrix()[k].iter().zip(&self.from).filter(|(m, _)| **m != rat_zero());
                    let times: String = times.map(|(m, name)| format!("{m} {name} + ")).collect();
                    format!("{} = {times}{}, variance {}", self.to[k], p.numbers.shift()[k], p.numbers.noise()[k][k])
                });
                let way = format!("{} -> {}", self.source.label(i), self.target.label(p.to));
                rows.push(vec![way, p.chance.to_string(), numbers.collect::<Vec<_>>().join("; ")]);
            }
        }
        table(&rows)
    }
}

/// The square root of `x` > 0, exact if it is a fraction with a small enough bottom.
fn root(x: &Rational) -> Interval {
    // sqrt(a / b) = sqrt(a b) / b
    let square = x.numer() * x.denom();
    let below = square.sqrt();
    if &below * &below == square {
        let exact = Rational::new(below, x.denom().clone());
        return Interval { low: exact.clone(), high: exact };
    }
    let below: BigInt = (square << (2 * BITS)).sqrt();
    let bottom = x.denom() << BITS;
    Interval { low: Rational::new(below.clone(), bottom.clone()), high: Rational::new(below + 1, bottom) }
}

/// `exp(-x)` for `x` >= 0.
fn fall(x: &Rational) -> Interval {
    const FAR: i64 = 4096;
    if *x == rat_zero() {
        return Interval { low: rat_one(), high: rat_one() };
    }
    if *x > rat_int(FAR) {
        // 1 / 2^FAR is more than exp(-FAR)
        return Interval { low: rat_zero(), high: Rational::new(BigInt::from(1), BigInt::from(1) << FAR as usize) };
    }
    // Halve x until it is at most 1/2, add up the series of exp there, and square the
    // result as often. All numbers are whole multiples of 1 / 2^BITS, rounded outwards.
    let one = BigInt::from(1) << BITS;
    let (mut halvings, mut small) = (0, x.clone());
    while small > Rational::new(1.into(), 2.into()) {
        small /= rat_int(2);
        halvings += 1;
    }
    let down: BigInt = (small.numer() << BITS) / small.denom();
    let up: BigInt = &down + 1;
    let (mut low, mut high) = (one.clone(), one.clone());
    let (mut term_low, mut term_high) = (one.clone(), one.clone());
    for k in 1..=40 {
        term_low = ((&term_low * &down) >> BITS) / k;
        term_high = ((&term_high * &up) >> BITS) / k + 2;
        low += &term_low;
        high += &term_high;
    }
    // each later term is less than half of the one before
    high += &term_high;
    for _ in 0..halvings {
        low = (&low * &low) >> BITS;
        high = ((&high * &high) >> BITS) + 1;
    }
    Interval { low: Rational::new(one.clone(), high), high: Rational::new(one, low) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{rat_f64, Input, Logistic};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;
    use std::str::FromStr;

    fn s(name: &str, n: usize) -> Space {
        Space::numbered(name, n).unwrap()
    }

    /// Small whole numbers, so that equal parts do come up.
    fn gauss(g: &mut ChaCha8Rng, from: &[&str], to: &[&str]) -> Gauss {
        let n = to.len();
        let mut few = |n: usize| -> Vec<Rational> { (0..n).map(|_| rat_int(g.random_range(-1..2))).collect() };
        let matrix: Vec<Vec<Rational>> = (0..n).map(|_| few(from.len())).collect();
        let (shift, root) = (few(n), few(n));
        let noise: Vec<Vec<Rational>> = root.iter().map(|a| root.iter().map(|b| a * b).collect()).collect();
        Gauss::new(from, to, &matrix, &shift, &noise).unwrap()
    }

    fn mixed(g: &mut ChaCha8Rng, source: &Space, from: &[&str], target: &Space, to: &[&str]) -> Mixed {
        let rows: Vec<Vec<Part>> = (0..source.size())
            .map(|_| {
                let k = g.random_range(1..4);
                let part = |g: &mut ChaCha8Rng| Part {
                    chance: r(1, k),
                    to: g.random_range(0..target.size()),
                    numbers: gauss(g, from, to),
                };
                (0..k).map(|_| part(g)).collect()
            })
            .collect();
        Mixed::new(source, from, target, to, &rows).unwrap()
    }

    #[test]
    fn they_form_one_category_with_both_kinds_in_it() {
        let g = &mut rng(80);
        let one = Space::unit();
        for _ in 0..40 {
            let (a, b, c, d) = (s("a", 2), s("b", 3), s("c", 2), s("d", 2));
            let f = mixed(g, &a, &["p", "q"], &b, &["u"]);
            let h = mixed(g, &b, &["u"], &c, &["v", "w"]);
            let k = mixed(g, &c, &["v", "w"], &d, &["z"]);
            let fh = f.then(&h).unwrap();
            assert_eq!(fh.then(&k).unwrap(), f.then(&h.then(&k).unwrap()).unwrap());
            assert_eq!(Mixed::identity(&a, &["p", "q"]).unwrap().then(&f).unwrap(), f);
            assert_eq!(f.then(&Mixed::identity(&b, &["u"]).unwrap()).unwrap(), f);
            assert_eq!(f.then(&Mixed::discard(&b, &["u"]).unwrap()).unwrap(), Mixed::discard(&a, &["p", "q"]).unwrap());
            let across = f.beside(&k).unwrap().then(&h.beside(&Mixed::identity(&d, &["z"]).unwrap()).unwrap()).unwrap();
            assert_eq!(across, fh.beside(&k).unwrap());

            // finite arrows and normal ones join in here as they do on their own
            let (x, y) = (random(g, &a, &b), random(g, &b, &c));
            assert_eq!(Mixed::from(&x).then(&Mixed::from(&y)).unwrap(), Mixed::from(&x.then(&y).unwrap()));
            assert_eq!(Mixed::from(&x).beside(&Mixed::from(&y)).unwrap(), Mixed::from(&x.beside(&y).unwrap()));
            assert_eq!(Mixed::from(&x).arrow().unwrap(), x);
            let (m, n) = (gauss(g, &["p"], &["u"]), gauss(g, &["u"], &["v", "w"]));
            assert_eq!(Mixed::from(&m).then(&Mixed::from(&n)).unwrap(), Mixed::from(&m.then(&n).unwrap()));
            assert_eq!(Mixed::from(&m).graph().unwrap(), Mixed::from(&m.graph().unwrap()));
            // the points on their own form a chain of finite arrows
            assert_eq!(fh.arrow().unwrap(), f.arrow().unwrap().then(&h.arrow().unwrap()).unwrap());

            // means and covariances of a distribution follow those of what it is made from
            let state = mixed(g, &one, &[], &one, &["u"]);
            let whole = state.then(&Mixed::from(&n)).unwrap().moments().unwrap().whole;
            assert_eq!(whole, state.moments().unwrap().whole.then(&n).unwrap());
        }
    }

    /// Taking the groups apart and putting them together again gives the numbers for all
    /// cases at once.
    #[test]
    fn the_spread_is_that_within_groups_and_between_them() {
        let g = &mut rng(81);
        for _ in 0..40 {
            let groups = s("group", 3);
            let few = |g: &mut ChaCha8Rng| -> Vec<Rational> { (0..2).map(|_| rat_int(g.random_range(-5..6))).collect() };
            let cases: Vec<(usize, Vec<Rational>)> = (0..12).map(|_| (g.random_range(0..3), few(g))).collect();
            let rows: Vec<Vec<Rational>> = cases.iter().map(|c| c.1.clone()).collect();
            let all = Mixed::of_data(&groups, &["x", "y"], &cases).unwrap();
            let moments = all.moments().unwrap();
            assert_eq!(moments.whole, Gauss::of_data(&["x", "y"], &rows).unwrap());
            // each case replaced by the mean of its group, and by its distance from that
            let mean = |c: &(usize, Vec<Rational>)| {
                let part = all.rows()[0].iter().find(|p| p.to == c.0).unwrap();
                part.numbers.shift().to_vec()
            };
            let means: Vec<Vec<Rational>> = cases.iter().map(mean).collect();
            let away: Vec<Vec<Rational>> =
                rows.iter().zip(&means).map(|(x, m)| x.iter().zip(m).map(|(x, m)| x - m).collect()).collect();
            assert_eq!(moments.between, Gauss::of_data(&["x", "y"], &means).unwrap().noise());
            assert_eq!(moments.within, Gauss::of_data(&["x", "y"], &away).unwrap().noise());
        }
    }

    #[test]
    fn roots_and_exponentials_are_inside_their_ranges() {
        // known digits, cut off
        let known = |digits: &str| {
            let bottom = Rational::new(1.into(), BigInt::from(10).pow(40));
            let low = Rational::new(BigInt::from_str(digits).unwrap(), 1.into()) * &bottom;
            Interval { high: &low + bottom, low }
        };
        let fits = |x: Interval, digits: &str| {
            let k = known(digits);
            assert!(x.low <= k.high && k.low <= x.high && x.low <= x.high, "{digits}");
            assert!(&x.high - &x.low < Rational::new(1.into(), BigInt::from(10).pow(35)));
        };
        fits(fall(&r(1, 1)), "3678794411714423215955237701614608674458");
        fits(fall(&r(1, 2)), "6065306597126334236037995349911804534419");
        fits(fall(&r(10, 1)), "453999297624848515355915155605506102");
        fits(root(&r(2, 1)), "14142135623730950488016887242096980785696");
        assert_eq!(root(&r(9, 4)), Interval { low: r(3, 2), high: r(3, 2) });
        let g = &mut rng(82);
        for _ in 0..200 {
            let (x, y) = (r(g.random_range(1..90_000), g.random_range(1..90)), r(g.random_range(1..900), 7));
            let (a, b, both) = (fall(&x), fall(&y), fall(&(&x + &y)));
            // exp(-x) exp(-y) = exp(-x - y), also where these are tiny
            assert!(&a.low * &b.low <= both.high && both.low <= &a.high * &b.high);
            if x < r(4000, 1) {
                assert!(a.high < &a.low * r(1_000_000_001, 1_000_000_000));
            }
            let root = root(&x);
            assert!(&root.low * &root.low <= x && x <= &root.high * &root.high);
        }
        assert!(fall(&r(4097, 1)).high > rat_zero());
    }

    #[test]
    fn which_group_agrees_with_the_formula() {
        let g = &mut rng(83);
        for _ in 0..60 {
            let groups = s("group", 3);
            let mut parts = vec![];
            let mut plain = [0.0; 3];
            let at = [g.random_range(-3..4), g.random_range(-3..4)];
            for k in 0..5i64 {
                let (m, v, c) = ([g.random_range(-3..4), g.random_range(-3..4)], [g.random_range(2..6), g.random_range(2..6)], g.random_range(-1..2));
                let noise = [vec![r(v[0], 1), r(c, 1)], vec![r(c, 1), r(v[1], 1)]];
                let numbers = Gauss::state(&["x", "y"], &[r(m[0], 1), r(m[1], 1)], &noise).unwrap();
                let to = g.random_range(0..3);
                parts.push(Part { chance: r(k + 1, 15), to, numbers });
                let (dx, dy) = ((at[0] - m[0]) as f64, (at[1] - m[1]) as f64);
                let det = (v[0] * v[1] - c * c) as f64;
                let far = (v[1] as f64 * dx * dx - 2.0 * c as f64 * dx * dy + v[0] as f64 * dy * dy) / det;
                plain[to] += (k + 1) as f64 * (-far / 2.0).exp() / det.sqrt();
            }
            let state = Mixed::new(&Space::unit(), &[], &groups, &["x", "y"], &[parts]).unwrap();
            let seen = [("y", r(at[1], 1)), ("x", r(at[0], 1))];
            let which = state.which(&seen).unwrap();
            for (range, p) in which.iter().zip(&plain) {
                assert!((rat_f64(&range.low) - p / plain.iter().sum::<f64>()).abs() < 1e-9);
                assert!(range.low <= range.high && &range.high - &range.low <= r(3, GRID));
            }
            // nothing seen, nothing learned, and then the answer is exact
            let before = state.which(&[]).unwrap();
            let chances = state.arrow().unwrap();
            assert!(before.iter().zip(chances.at(0)).all(|(b, p)| b.low == *p && b.high == *p));
        }
    }

    /// Two groups with the same noise: turned round, they are logistic regression.
    #[test]
    fn groups_with_equal_noise_are_a_logistic_regression() {
        let two = Space::new("group", &["a", "b"]).unwrap();
        let noise = [vec![r(2, 1), r(1, 1)], vec![r(1, 1), r(3, 1)]];
        let group = |x, y| Gauss::state(&["x", "y"], &[r(x, 1), r(y, 1)], &noise).unwrap();
        let state = Mixed::from(&Arrow::state(&two, &[r(1, 4), r(3, 4)]).unwrap())
            .then(&Mixed::switch(&two, &[group(2, 1), group(-1, 0)]).unwrap().graph().unwrap()).unwrap();
        // the slopes are the inverse noise times (3, 1): exactly (8/5, -1/5)
        let base = (1.0f64 / 3.0).ln() - (8.0 / 5.0 * 0.5 - 1.0 / 5.0 * 0.5);
        let inputs = [Input::Number("x".into()), Input::Number("y".into())];
        let probe = Logistic::new(&two, &inputs, &[vec![0.0; 3]]).unwrap().terms();
        let weights = probe.iter().map(|t| match t.as_str() { "x" => 1.6, "y" => -0.2, _ => base }).collect();
        let line = Logistic::new(&two, &inputs, &[weights]).unwrap();
        for (x, y) in [(0, 0), (1, 2), (-3, 1), (5, -4), (0, 7)] {
            let which = state.which(&[("x", r(x, 1)), ("y", r(y, 1))]).unwrap();
            let p = line.chances(&[x as f64, y as f64]).unwrap();
            assert!((rat_f64(&which[0].low) - p[0]).abs() < 1e-9, "{which:?} {p:?}");
        }
    }

    /// With finite evidence only, this is Bayes' rule for finite arrows. Finite and
    /// numerical evidence can come in any order.
    #[test]
    fn finite_evidence_is_exact() {
        let g = &mut rng(84);
        let (h, e) = (s("h", 3), s("e", 2));
        for _ in 0..40 {
            let (prior, test) = (random(g, &Space::unit(), &h), random(g, &h, &e));
            let joint = Mixed::from(&prior).then(&Mixed::from(&test).graph().unwrap()).unwrap();
            let back = test.invert(&prior).unwrap();
            for i in 0..2 {
                match joint.when("e", &i.to_string()) {
                    Err(_) => assert!(back.impossible.contains(&i)),
                    Ok(now) => {
                        let now = now.arrow().unwrap().then(&Arrow::wires(joint.target().0, &[0]).unwrap()).unwrap();
                        assert_eq!(now.at(0), back.arrow.at(i));
                    }
                }
            }
        }
    }

    #[test]
    fn far_away_and_even_cases() {
        let two = s("group", 2);
        let at = |m: i64, v: i64| Gauss::state(&["x"], &[r(m, 1)], &[vec![r(v, 1)]]).unwrap();
        let half = Mixed::from(&Arrow::uniform(&two).unwrap());
        let pair = |a, b| half.then(&Mixed::switch(&two, &[a, b]).unwrap().graph().unwrap()).unwrap();
        // in the middle it is even, and that is exact
        let even = pair(at(-1, 1), at(1, 1)).which(&[("x", r(0, 1))]).unwrap();
        assert_eq!(even, vec![Interval { low: r(1, 2), high: r(1, 2) }; 2]);
        // both are absurdly far, but one is much further
        let far = pair(at(-1, 1), at(1, 1)).which(&[("x", r(1_000_000, 1))]).unwrap();
        assert!(far[1].low > r(999_999, 1_000_000) && far[1].high <= rat_one() && far[0].low == rat_zero());
        // a wide group wins on both sides
        let wide = pair(at(0, 1), at(0, 100));
        for x in [-9, 9] {
            assert!(wide.which(&[("x", r(x, 1))]).unwrap()[1].low > r(99, 100));
        }
        // equal groups come together once nobody looks at the group
        let same = half.then(&Mixed::switch(&two, &[at(0, 1), at(0, 1)]).unwrap()).unwrap();
        assert_eq!(same, Mixed::from(&at(0, 1)));
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (one, two) = (Space::unit(), s("group", 2));
        let sure = |v: i64| Gauss::state(&["x"], &[r(0, 1)], &[vec![r(v, 1)]]).unwrap();
        let part = |chance: Rational, to| Part { chance, to, numbers: sure(1) };
        let new = |row: Vec<Part>| Mixed::new(&one, &[], &two, &["x"], &[row]);
        assert!(new(vec![part(r(1, 2), 0)]).is_err() && new(vec![part(r(1, 1), 2)]).is_err());
        assert!(new(vec![part(r(3, 2), 0), part(r(-1, 2), 1)]).is_err() && new(vec![]).is_err());
        assert!(Mixed::new(&one, &[], &two, &["y"], &[vec![part(r(1, 1), 0)]]).is_err());
        assert!(Mixed::switch(&two, &[sure(1)]).is_err() && Mixed::switch(&two, &[]).is_err());
        let fine = new(vec![part(r(1, 1), 0)]).unwrap();
        assert!(fine.then(&fine).is_err() && fine.which(&[("z", r(0, 1))]).is_err());
        assert!(fine.when("group", "1").is_err() && fine.when("other", "1").is_err());
        assert!(Mixed::from(&sure(0)).which(&[("x", r(0, 1))]).is_err()); // no noise
        assert!(Mixed::identity(&two, &[]).unwrap().moments().is_err());
        assert!(Mixed::of_data(&two, &["x"], &[(2, vec![r(1, 1)])]).is_err());
        assert!(Mixed::of_data(&two, &["x"], &[]).is_err());
    }
}
