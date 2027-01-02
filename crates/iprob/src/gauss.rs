//! Arrows between numbers instead of finite sets: linear with normal noise.
//!
//! A [`Gauss`] arrow takes some numbers `x` and gives `A x + b`, plus normal noise with
//! a covariance matrix. Such arrows form a category like the finite ones: they can be
//! joined, put side by side, copied, and turned round by Bayes' rule, and the result is
//! again such an arrow. Means and covariances only need fractions, so all of this is
//! exact. The noise may be 0 in some directions, or in all.
//!
//! Regression, measuring the same thing twice and tracking something that moves are all
//! the same operation here: [`Gauss::conditional`].
//!
//! ```rust
//! use iprob::{Gauss, Rational};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! // a temperature around 20, and a thermometer with variance 1
//! let room = Gauss::state(&["room"], &[r(20, 1)], &[vec![r(4, 1)]]).unwrap();
//! let read = Gauss::new(&["room"], &["shown"], &[vec![r(1, 1)]], &[r(0, 1)], &[vec![r(1, 1)]]).unwrap();
//! let both = room.then(&read.graph().unwrap()).unwrap();
//! let now = both.given(&[("shown", r(25, 1))], &["room"]).unwrap();
//! assert_eq!(now.shift(), [r(24, 1)]); // closer to the reading than to the habit
//! assert_eq!(now.noise(), [vec![r(4, 5)]]);
//! ```

use crate::explain::table;
use crate::linear::solve;
use crate::{rat_int, rat_one, rat_zero, Error, Rational, Result};

type Matrix = Vec<Vec<Rational>>;

/// Maximum input or output dimension of a materialized Gaussian arrow.
pub const WIDEST: usize = 300;

/// An arrow `x -> A x + b + noise` between named numbers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Gauss {
    from: Vec<String>,
    to: Vec<String>,
    matrix: Matrix,
    shift: Vec<Rational>,
    noise: Matrix,
}

/// An arrow found by Bayes' rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussInverse {
    /// From what is known to the rest.
    pub arrow: Gauss,
    /// Whether it is the only such arrow. If not, what is known can only take some
    /// values, as when one number is the sum of two others, and all such arrows agree on
    /// those.
    pub unique: bool,
}

/// Which of two Gaussian experiments is better: see [`Gauss::compare`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GaussComparison {
    /// The first can do whatever the second can: this arrow turns its result into one
    /// that is distributed as the second's, whatever the truth.
    Imitates(Gauss),
    /// The second is better at telling some truths apart.
    Fails {
        /// Two truths that differ by this much are told apart better by the second.
        direction: Vec<Rational>,
        /// How far apart they are for the first: the square of the number of standard
        /// deviations between the two results, where they differ most.
        first: Rational,
        /// The same for the second. It is larger.
        second: Rational,
    },
}

/// `a b`, where `b` has `wide` columns.
fn times(a: &[Vec<Rational>], b: &[Vec<Rational>], wide: usize) -> Matrix {
    let row = |row: &Vec<Rational>| {
        let mut out = vec![rat_zero(); wide];
        for (x, line) in row.iter().zip(b).filter(|(x, _)| **x != rat_zero()) {
            out.iter_mut().zip(line).for_each(|(o, y)| *o += x * y);
        }
        out
    };
    a.iter().map(row).collect()
}

fn turned(a: &[Vec<Rational>], wide: usize) -> Matrix {
    (0..wide).map(|j| a.iter().map(|row| row[j].clone()).collect()).collect()
}

fn plus(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> Matrix {
    a.iter().zip(b).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect()).collect()
}

fn minus(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> Matrix {
    a.iter().zip(b).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect()).collect()
}

/// `a s a'`, for a symmetric `s`.
fn around(a: &[Vec<Rational>], s: &[Vec<Rational>]) -> Matrix {
    times(&times(a, s, s.len()), &turned(a, s.len()), a.len())
}

fn unit(n: usize) -> Matrix {
    (0..n).map(|i| (0..n).map(|j| rat_int((i == j) as i64)).collect()).collect()
}

fn part(a: &[Vec<Rational>], rows: &[usize], columns: &[usize]) -> Matrix {
    rows.iter().map(|&i| columns.iter().map(|&j| a[i][j].clone()).collect()).collect()
}

/// How far a symmetric matrix `m` stretches `v`: `v' m v`.
fn stretch(m: &[Vec<Rational>], v: &[Rational]) -> Rational {
    m.iter().zip(v).map(|(row, x)| x * row.iter().zip(v).map(|(a, y)| a * y).sum::<Rational>()).sum()
}

/// A `v` with `v' m v < 0`, if there is one. Then `m` is no covariance.
fn below_zero(m: &[Vec<Rational>]) -> Option<Vec<Rational>> {
    let n = m.len();
    let mut m = m.to_vec();
    // `m` is always `ways` times the original times `ways` turned
    let mut ways = unit(n);
    for k in 0..n {
        if m[k][k] < rat_zero() {
            return Some(ways[k].clone());
        }
        if m[k][k] == rat_zero() {
            if let Some(j) = (k + 1..n).find(|&j| m[k][j] != rat_zero()) {
                let by = -(&m[j][j] + rat_one()) / (rat_int(2) * &m[k][j]);
                return Some(ways[k].iter().zip(&ways[j]).map(|(a, b)| &by * a + b).collect());
            }
            continue;
        }
        for i in k + 1..n {
            let by = &m[i][k] / &m[k][k];
            if by != rat_zero() {
                let (line, way) = (m[k].clone(), ways[k].clone());
                m[i].iter_mut().zip(&line).for_each(|(x, l)| *x -= &by * l);
                ways[i].iter_mut().zip(&way).for_each(|(x, w)| *x -= &by * w);
            }
        }
        // the columns follow from the rows
        (k + 1..n).for_each(|i| m[k][i] = rat_zero());
    }
    None
}

fn names(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

impl Gauss {
    /// The arrow `x -> matrix x + shift + noise`, with one row of `matrix` for each
    /// number that comes out. `noise` is a covariance matrix.
    pub fn new(from: &[&str], to: &[&str], matrix: &[Vec<Rational>], shift: &[Rational], noise: &[Vec<Rational>]) -> Result<Self> {
        let n = to.len();
        let got = from.len().max(n);
        if got > WIDEST {
            return Err(Error::Malformed(format!("{got} numbers are too many; the limit is {WIDEST}")));
        }
        let sizes = [matrix.len(), shift.len(), noise.len()];
        if let Some(&got) = sizes.iter().find(|&&s| s != n) {
            return Err(Error::SizeMismatch { got, want: n });
        }
        for (rows, want) in [(matrix, from.len()), (noise, n)] {
            if let Some(row) = rows.iter().find(|r| r.len() != want) {
                return Err(Error::SizeMismatch { got: row.len(), want });
            }
        }
        if (0..n).any(|i| (0..i).any(|j| noise[i][j] != noise[j][i])) || below_zero(noise).is_some() {
            return Err(Error::Malformed("the noise is not a covariance matrix".into()));
        }
        Ok(Self::made(names(from), names(to), matrix.to_vec(), shift.to_vec(), noise.to_vec()))
    }

    fn made(from: Vec<String>, to: Vec<String>, matrix: Matrix, shift: Vec<Rational>, noise: Matrix) -> Self {
        Self { from, to, matrix, shift, noise }
    }

    /// A normal distribution, as an arrow from nothing.
    pub fn state(to: &[&str], mean: &[Rational], covariance: &[Vec<Rational>]) -> Result<Self> {
        Self::new(&[], to, &vec![vec![]; to.len()], mean, covariance)
    }

    /// The normal distribution under which these rows of numbers are likeliest: with
    /// their mean, and their covariance divided by the number of rows.
    pub fn of_data(to: &[&str], rows: &[Vec<Rational>]) -> Result<Self> {
        if rows.is_empty() {
            return Err(Error::Malformed("there are no rows".into()));
        }
        if let Some(row) = rows.iter().find(|r| r.len() != to.len()) {
            return Err(Error::SizeMismatch { got: row.len(), want: to.len() });
        }
        let count = rat_int(rows.len() as i64);
        let mean: Vec<Rational> =
            (0..to.len()).map(|j| rows.iter().map(|r| &r[j]).sum::<Rational>() / &count).collect();
        let away: Matrix = rows.iter().map(|r| r.iter().zip(&mean).map(|(x, m)| x - m).collect()).collect();
        let mut spread = times(&turned(&away, to.len()), &away, to.len());
        spread.iter_mut().flatten().for_each(|x| *x /= &count);
        Self::state(to, &mean, &spread)
    }

    /// Pass on some of the numbers, by their places, in any order and as often as wanted.
    pub fn wires(from: &[&str], picks: &[usize]) -> Result<Self> {
        if let Some(&bad) = picks.iter().find(|&&k| k >= from.len()) {
            return Err(Error::IndexOutOfBounds(bad));
        }
        let to: Vec<&str> = picks.iter().map(|&k| from[k]).collect();
        let all = unit(from.len());
        let matrix: Matrix = picks.iter().map(|&k| all[k].clone()).collect();
        Self::new(from, &to, &matrix, &vec![rat_zero(); to.len()], &vec![vec![rat_zero(); to.len()]; to.len()])
    }

    /// Do nothing.
    pub fn identity(names: &[&str]) -> Result<Self> {
        Self::wires(names, &(0..names.len()).collect::<Vec<_>>())
    }

    /// Use the same numbers twice.
    pub fn copy(names: &[&str]) -> Result<Self> {
        Self::wires(names, &(0..names.len()).chain(0..names.len()).collect::<Vec<_>>())
    }

    /// Forget the numbers.
    pub fn discard(names: &[&str]) -> Result<Self> {
        Self::wires(names, &[])
    }

    /// The names of the numbers that go in.
    pub fn from(&self) -> &[String] {
        &self.from
    }

    /// The names of the numbers that come out.
    pub fn to(&self) -> &[String] {
        &self.to
    }

    /// What the numbers that go in are multiplied by.
    pub fn matrix(&self) -> &[Vec<Rational>] {
        &self.matrix
    }

    /// What is added. For a distribution, this is its mean.
    pub fn shift(&self) -> &[Rational] {
        &self.shift
    }

    /// The covariance of the noise. For a distribution, this is its covariance.
    pub fn noise(&self) -> &[Vec<Rational>] {
        &self.noise
    }

    /// Change the names on either boundary in place order. No permutation or resampling.
    pub fn renamed(&self, from: &[&str], to: &[&str]) -> Result<Self> {
        for (got, want) in [(from.len(), self.from.len()), (to.len(), self.to.len())] {
            if got != want {
                return Err(Error::SizeMismatch { got, want });
            }
        }
        Ok(Self {
            from: names(from),
            to: names(to),
            ..self.clone()
        })
    }

    /// Keep the current outputs and append a mechanism reading them by name.
    /// A repeated argument reads the same draw. Each referenced name must be unique.
    pub fn onward(&self, next: &Self) -> Result<Self> {
        let n = self.to.len();
        if n + next.to.len() > WIDEST {
            return Err(Error::Malformed(format!("more than {WIDEST} outputs")));
        }
        let mut select = Vec::new();
        for name in &next.from {
            let mut hits = self.to.iter().enumerate().filter(|(_, x)| *x == name);
            let (i, _) = hits
                .next()
                .ok_or_else(|| Error::Malformed(format!("missing input {name}")))?;
            if hits.next().is_some() {
                return Err(Error::Malformed(format!("ambiguous input {name}")));
            }
            select.push(i);
        }
        self.route_then(&(0..n).collect::<Vec<_>>(), &select, next)
    }

    /// Retain selected outputs and append a channel applied to indexed outputs.
    /// Equivalent to wiring followed by identity beside the channel. Selection
    /// is positional so repeated names can be disambiguated explicitly.
    pub fn route_then(&self, keep: &[usize], select: &[usize], next: &Self) -> Result<Self> {
        let n = self.to.len();
        if keep.len() > WIDEST - next.to.len() {
            return Err(Error::Malformed(format!("more than {WIDEST} outputs")));
        }
        if let Some(&i) = keep.iter().chain(select).find(|&&i| i >= n) {
            return Err(Error::IndexOutOfBounds(i));
        }
        if select.iter().map(|&i| &self.to[i]).ne(next.from.iter()) {
            return Err(Error::Malformed(
                "ordered channel inputs do not match".into(),
            ));
        }
        // Expand only the new rows. Cov(old, new) = Cov(old) A^T.
        let mut rows = vec![vec![rat_zero(); n]; next.to.len()];
        for (out, row) in rows.iter_mut().zip(&next.matrix) {
            for (&i, a) in select.iter().zip(row) {
                out[i] += a;
            }
        }
        let step = Self::made(
            self.to.clone(),
            next.to.clone(),
            rows,
            next.shift.clone(),
            next.noise.clone(),
        );
        let added = self.then(&step)?;
        let cross = times(&step.matrix, &self.noise, n);
        let mut all = Self::made(
            self.from.clone(),
            keep.iter().map(|&i| self.to[i].clone()).collect(),
            keep.iter().map(|&i| self.matrix[i].clone()).collect(),
            keep.iter().map(|&i| self.shift[i].clone()).collect(),
            part(&self.noise, keep, keep),
        );
        all.to.extend(added.to);
        all.matrix.extend(added.matrix);
        all.shift.extend(added.shift);
        for (&i, row) in keep.iter().zip(&mut all.noise) {
            row.extend(cross.iter().map(|r| r[i].clone()));
        }
        for (row, right) in cross.into_iter().zip(added.noise) {
            all.noise
                .push(keep.iter().map(|&i| row[i].clone()).chain(right).collect());
        }
        Ok(all)
    }

    /// First this arrow, then `next`.
    pub fn then(&self, next: &Gauss) -> Result<Self> {
        if self.to != next.from {
            return Err(Error::Malformed(format!(
                "({}) goes out, but ({}) is needed",
                self.to.join(", "),
                next.from.join(", ")
            )));
        }
        let column: Matrix = self.shift.iter().map(|s| vec![s.clone()]).collect();
        let moved = times(&next.matrix, &column, 1);
        Ok(Self::made(
            self.from.clone(),
            next.to.clone(),
            times(&next.matrix, &self.matrix, self.from.len()),
            moved.iter().zip(&next.shift).map(|(m, s)| &m[0] + s).collect(),
            plus(&around(&next.matrix, &self.noise), &next.noise),
        ))
    }

    /// Both arrows at once, on separate numbers, with separate noise.
    pub fn beside(&self, other: &Gauss) -> Result<Self> {
        if (self.from.len() + other.from.len()).max(self.to.len() + other.to.len()) > WIDEST {
            return Err(Error::Malformed(format!("there are more than {WIDEST} numbers side by side")));
        }
        let blocks = |a: &Matrix, b: &Matrix, left: usize, right: usize| -> Matrix {
            let first = a.iter().map(|r| r.iter().cloned().chain((0..right).map(|_| rat_zero())).collect());
            let second = b.iter().map(|r| (0..left).map(|_| rat_zero()).chain(r.iter().cloned()).collect());
            first.chain(second).collect()
        };
        Ok(Self::made(
            [self.from.as_slice(), &other.from].concat(),
            [self.to.as_slice(), &other.to].concat(),
            blocks(&self.matrix, &other.matrix, self.from.len(), other.from.len()),
            [self.shift.as_slice(), &other.shift].concat(),
            blocks(&self.noise, &other.noise, self.to.len(), other.to.len()),
        ))
    }

    /// Keep the numbers that go in, next to those that come out.
    pub fn graph(&self) -> Result<Self> {
        let from: Vec<&str> = self.from.iter().map(String::as_str).collect();
        Self::copy(&from)?.then(&Self::identity(&from)?.beside(self)?)
    }

    /// The distribution of what comes out for these numbers.
    pub fn at(&self, x: &[Rational]) -> Result<Self> {
        if x.len() != self.from.len() {
            return Err(Error::SizeMismatch { got: x.len(), want: self.from.len() });
        }
        let from: Vec<&str> = self.from.iter().map(String::as_str).collect();
        Self::state(&from, x, &vec![vec![rat_zero(); x.len()]; x.len()])?.then(self)
    }

    fn places(&self, wanted: &[&str]) -> Result<Vec<usize>> {
        let mut places = vec![];
        for name in wanted {
            let found = self.to.iter().position(|n| n == name);
            let at = found.ok_or_else(|| Error::Malformed(format!("there is no number `{name}`")))?;
            if places.contains(&at) {
                return Err(Error::Malformed(format!("`{name}` is named twice")));
            }
            places.push(at);
        }
        Ok(places)
    }

    /// Only these of the numbers that come out.
    pub fn only(&self, wanted: &[&str]) -> Result<Self> {
        let to: Vec<&str> = self.to.iter().map(String::as_str).collect();
        self.then(&Self::wires(&to, &self.places(wanted)?)?)
    }

    /// In a distribution, what `known` says about `targets`: an arrow from the one to
    /// the other. This is regression, exactly: its matrix has the coefficients.
    pub fn conditional(&self, known: &[&str], targets: &[&str]) -> Result<GaussInverse> {
        if !self.from.is_empty() {
            return Err(Error::Malformed("this is not a distribution, as numbers go in".into()));
        }
        let all = self.places(&[known, targets].concat())?;
        let (k, t) = all.split_at(known.len());
        // The covariance of the targets with what is known is always in reach of that of
        // what is known with itself, or the whole would be no covariance.
        let across = part(&self.noise, k, t);
        let (found, rank) = solve(&part(&self.noise, k, k), &across, t.len()).expect("a covariance matrix");
        let matrix = turned(&found, t.len());
        let shift = t.iter().zip(&matrix).map(|(&i, row)| {
            &self.shift[i] - row.iter().zip(k).map(|(m, &j)| m * &self.shift[j]).sum::<Rational>()
        });
        let shift = shift.collect();
        let noise = minus(&part(&self.noise, t, t), &times(&matrix, &across, t.len()));
        let arrow = Self::made(names(known), names(targets), matrix, shift, noise);
        Ok(GaussInverse { arrow, unique: rank == k.len() })
    }

    /// The distribution of `targets` when these numbers were seen.
    pub fn given(&self, seen: &[(&str, Rational)], targets: &[&str]) -> Result<Self> {
        let known: Vec<&str> = seen.iter().map(|s| s.0).collect();
        let found = self.conditional(&known, targets)?;
        if !found.unique {
            let k = self.places(&known)?;
            let away: Matrix = seen.iter().zip(&k).map(|(s, &i)| vec![&s.1 - &self.shift[i]]).collect();
            if solve(&part(&self.noise, &k, &k), &away, 1).is_none() {
                return Err(Error::Malformed("what was seen is impossible here".into()));
            }
        }
        found.arrow.at(&seen.iter().map(|s| s.1.clone()).collect::<Vec<_>>())
    }

    /// Bayes' rule: turn this arrow round, for a `prior` distribution of what goes in.
    pub fn invert(&self, prior: &Gauss) -> Result<GaussInverse> {
        // names may be the same on both sides, so use places instead
        let (n, m) = (self.from.len(), self.to.len());
        let mut joint = prior.then(&self.graph()?)?;
        joint.to = (0..n + m).map(|i| i.to_string()).collect();
        let place: Vec<&str> = joint.to.iter().map(String::as_str).collect();
        let mut found = joint.conditional(&place[n..], &place[..n])?;
        found.arrow.from.clone_from(&self.to);
        found.arrow.to.clone_from(&self.from);
        Ok(found)
    }

    /// How much a result says about what went in: `A' S^-1 A` for matrix `A` and noise
    /// `S`. Fisher's information, which here does not depend on the truth.
    pub fn information(&self) -> Result<Vec<Vec<Rational>>> {
        Ok(times(&turned(&self.matrix, self.from.len()), &self.weighed()?, self.from.len()))
    }

    /// `S^-1 A`.
    fn weighed(&self) -> Result<Matrix> {
        match solve(&self.noise, &self.matrix, self.from.len()) {
            Some((x, rank)) if rank == self.to.len() => Ok(x),
            _ => Err(Error::Malformed("there has to be noise in every direction".into())),
        }
    }

    /// What the density of a distribution at `x` is made of: the determinant of its
    /// covariance `S`, and `(x - mean)' S^-1 (x - mean)`. It is the exponential of minus
    /// half the second, over the square root of the first, up to a constant.
    pub(crate) fn density(&self, x: &[Rational]) -> Result<(Rational, Rational)> {
        let n = self.to.len();
        let away: Vec<Rational> = x.iter().zip(&self.shift).map(|(x, m)| x - m).collect();
        // clearing the column below each number of the diagonal does both at once
        let mut rows: Matrix = self.noise.iter().zip(&away).map(|(r, a)| [r.as_slice(), std::slice::from_ref(a)].concat()).collect();
        let (mut spread, mut far) = (rat_one(), rat_zero());
        for k in 0..n {
            let line = rows[k].clone();
            if line[k] == rat_zero() {
                return Err(Error::Malformed("there has to be noise in every direction of what was seen".into()));
            }
            spread *= &line[k];
            far += &line[n] * &line[n] / &line[k];
            for row in &mut rows[k + 1..] {
                let by = &row[k] / &line[k];
                row.iter_mut().zip(&line).for_each(|(x, l)| *x -= &by * l);
            }
        }
        Ok((spread, far))
    }

    /// Whether the experiment `self` is at least as good as `other`, for the same truth
    /// and for every use that can be made of the results.
    ///
    /// It is exactly if it has at least as much information in every direction (Hansen
    /// and Torgersen). Then it can imitate the other. If not, there are two truths that
    /// the other tells apart better. Both need noise in every direction.
    pub fn compare(&self, other: &Gauss) -> Result<GaussComparison> {
        if self.from != other.from {
            return Err(Error::Malformed("the experiments are about different truths".into()));
        }
        let (first, second) = (self.information()?, other.information()?);
        if let Some(direction) = below_zero(&minus(&first, &second)) {
            let (first, second) = (stretch(&first, &direction), stretch(&second, &direction));
            return Ok(GaussComparison::Fails { direction, first, second });
        }
        // Estimate from the first result what the second would show on average, then add
        // the noise that is still missing.
        let n = self.from.len();
        let (estimate, _) = solve(&first, &turned(&self.weighed()?, n), self.to.len()).expect("in reach");
        let matrix = times(&other.matrix, &estimate, self.to.len());
        let noise = minus(&other.noise, &around(&matrix, &self.noise));
        let moved = times(&matrix, &self.shift.iter().map(|s| vec![s.clone()]).collect::<Matrix>(), 1);
        let shift = other.shift.iter().zip(&moved).map(|(s, m)| s - &m[0]).collect();
        Ok(GaussComparison::Imitates(Self::made(self.to.clone(), other.to.clone(), matrix, shift, noise)))
    }

    /// The arrow as plain text: for each number that comes out, what the others are
    /// multiplied by, what is added, and the covariance of the noise.
    pub fn describe(&self) -> String {
        let head = [String::new()].into_iter().chain(self.from.iter().cloned());
        let head = head.chain(["plus".to_string()]).chain(self.to.iter().map(|n| format!("noise {n}")));
        let mut rows = vec![head.collect::<Vec<_>>()];
        for (i, name) in self.to.iter().enumerate() {
            let numbers = self.matrix[i].iter().chain([&self.shift[i]]).chain(&self.noise[i]);
            rows.push([name.clone()].into_iter().chain(numbers.map(|x| x.to_string())).collect());
        }
        table(&rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn numbers(g: &mut ChaCha8Rng, n: usize, m: usize) -> Matrix {
        (0..n).map(|_| (0..m).map(|_| r(g.random_range(-4..5), g.random_range(1..4))).collect()).collect()
    }

    /// A random arrow, whose noise has `rank` directions.
    fn some(g: &mut ChaCha8Rng, from: &[&str], to: &[&str], rank: usize) -> Gauss {
        let n = to.len();
        let root = numbers(g, n, rank);
        let noise = times(&root, &turned(&root, rank), n);
        let (matrix, shift) = (numbers(g, n, from.len()), numbers(g, 1, n).remove(0));
        Gauss::new(from, to, &matrix, &shift, &noise).unwrap()
    }

    /// Joining agrees with adding up over points: a few equally likely values for what
    /// goes in and for the noise have means and covariances of their own.
    #[test]
    fn joining_gives_the_means_and_covariances_of_the_numbers_themselves() {
        let g = &mut rng(70);
        for _ in 0..40 {
            let points = numbers(g, 4, 2);
            let noises = numbers(g, 3, 2);
            let (matrix, shift) = (numbers(g, 2, 2), numbers(g, 1, 2).remove(0));
            let x = Gauss::of_data(&["a", "b"], &points).unwrap();
            let e = Gauss::of_data(&["y", "z"], &noises).unwrap();
            let shift_all: Vec<Rational> = shift.iter().zip(e.shift()).map(|(s, m)| s + m).collect();
            let f = Gauss::new(&["a", "b"], &["y", "z"], &matrix, &shift_all, e.noise()).unwrap();
            let mut every = vec![];
            for p in &points {
                for e in &noises {
                    let y = (0..2).map(|i| &matrix[i][0] * &p[0] + &matrix[i][1] * &p[1] + &shift[i] + &e[i]);
                    every.push(p.iter().cloned().chain(y).collect::<Vec<_>>());
                }
            }
            let joint = Gauss::of_data(&["a", "b", "y", "z"], &every).unwrap();
            assert_eq!(x.then(&f.graph().unwrap()).unwrap(), joint);
            assert_eq!(x.then(&f).unwrap(), joint.only(&["y", "z"]).unwrap());
        }
    }

    #[test]
    fn they_form_a_category_with_copying() {
        let g = &mut rng(71);
        for round in 0..40 {
            let k = round % 3;
            let (f, h) = (some(g, &["a", "b"], &["c"], k), some(g, &["c"], &["d", "e"], k));
            let (l, m) = (some(g, &["d", "e"], &["f"], 1), some(g, &["f"], &["g"], k));
            let then = |a: &Gauss, b: &Gauss| a.then(b).unwrap();
            let beside = |a: &Gauss, b: &Gauss| a.beside(b).unwrap();
            assert_eq!(then(&then(&f, &h), &l), then(&f, &then(&h, &l)));
            assert_eq!(then(&Gauss::identity(&["a", "b"]).unwrap(), &f), f);
            assert_eq!(then(&f, &Gauss::identity(&["c"]).unwrap()), f);
            // first side by side or first one after the other
            assert_eq!(beside(&then(&f, &h), &then(&l, &m)), then(&beside(&f, &l), &beside(&h, &m)));
            assert_eq!(then(&f, &Gauss::discard(&["c"]).unwrap()), Gauss::discard(&["a", "b"]).unwrap());
            // copying first gives fresh noise twice; without noise there is no difference
            let twice = then(&Gauss::copy(&["a", "b"]).unwrap(), &beside(&f, &f));
            let same = then(&f, &Gauss::copy(&["c"]).unwrap()) == twice;
            assert_eq!(same, f.noise() == [vec![rat_zero()]]);
        }
    }

    /// Turning round is defined by giving the same joint distribution from the other
    /// side.
    #[test]
    fn an_arrow_turned_round_gives_the_same_joint_distribution() {
        let g = &mut rng(72);
        let (mut only, mut many) = (0, 0);
        for _ in 0..80 {
            let k = g.random_range(0..3);
            let prior = some(g, &[], &["a", "b"], k);
            let k = g.random_range(0..3);
            let f = some(g, &["a", "b"], &["x", "y"], k);
            let back = f.invert(&prior).unwrap();
            let there = prior.then(&f.graph().unwrap()).unwrap();
            let again = prior.then(&f).unwrap().then(&back.arrow.graph().unwrap()).unwrap();
            assert_eq!(again.only(&["a", "b", "x", "y"]).unwrap(), there);
            // the noise that is left has to be a covariance
            assert!(below_zero(back.arrow.noise()).is_none());
            if back.unique { only += 1 } else { many += 1 }
        }
        assert!(only > 10 && many > 10, "{only} only, {many} many");
    }

    #[test]
    fn a_negative_direction_is_found_exactly_when_there_is_one() {
        let g = &mut rng(73);
        let (mut found, mut none) = (0, 0);
        for _ in 0..300 {
            let n = g.random_range(1..5);
            let mut m = vec![vec![rat_zero(); n]; n];
            if g.random() {
                let k = g.random_range(1..4);
                let root = numbers(g, n, k);
                m = times(&root, &turned(&root, k), n);
                assert!(below_zero(&m).is_none());
                none += 1;
                m[0][0] = r(-1, g.random_range(1..9));
            } else {
                for i in 0..n {
                    for j in 0..=i {
                        m[i][j] = rat_int(g.random_range(-2..3));
                        m[j][i] = m[i][j].clone();
                    }
                }
            }
            if let Some(v) = below_zero(&m) {
                assert!(stretch(&m, &v) < rat_zero());
                found += 1;
            }
        }
        assert!(found > 100 && none > 50, "{found} found, {none} none");
    }

    /// Either the imitation is exact, or the two truths really are further apart for the
    /// second. Results that are made from the first can never be better.
    #[test]
    fn experiments_are_compared_with_proof() {
        let g = &mut rng(74);
        let (mut yes, mut no) = (0, 0);
        for round in 0..120 {
            let first = some(g, &["s", "t"], &["x", "y"], 4);
            let second = match round % 2 {
                0 => first.then(&some(g, &["x", "y"], &["u"], 2)).unwrap(),
                _ => some(g, &["s", "t"], &["u"], 3),
            };
            let answer = match first.compare(&second) {
                Ok(answer) => answer,
                Err(_) => continue, // no noise in some direction
            };
            match answer {
                GaussComparison::Imitates(by) => {
                    assert_eq!(first.then(&by).unwrap(), second);
                    assert!(below_zero(by.noise()).is_none());
                    yes += 1;
                }
                GaussComparison::Fails { direction, first: a, second: b } => {
                    assert!(round % 2 == 1 && a < b);
                    // the distance between the results for truth 0 and this one
                    for (f, d) in [(&first, &a), (&second, &b)] {
                        let step: Matrix = f.matrix.iter()
                            .map(|row| vec![row.iter().zip(&direction).map(|(m, v)| m * v).sum()]).collect();
                        let (w, _) = solve(&f.noise, &step, 1).unwrap();
                        assert_eq!(step.iter().zip(&w).map(|(s, w)| &s[0] * &w[0]).sum::<Rational>(), *d);
                    }
                    no += 1;
                }
            }
        }
        assert!(yes > 40 && no > 10, "{yes} yes, {no} no");
    }

    /// Following something that moves, by the textbook formulas for one number.
    #[test]
    fn tracking_is_conditioning() {
        let (stay, push, blur) = (r(9, 10), r(1, 4), r(1, 2));
        let one = |from: &str, to: &str, a: &Rational, v: &Rational| {
            Gauss::new(&[from], &[to], &[vec![a.clone()]], &[rat_zero()], &[vec![v.clone()]]).unwrap()
        };
        let mut now = Gauss::state(&["p0"], &[r(1, 1)], &[vec![r(2, 1)]]).unwrap();
        let mut all = now.clone();
        let (mut mean, mut spread) = (r(1, 1), r(2, 1));
        let mut seen: Vec<(String, Rational)> = vec![];
        for k in 1..8 {
            let (before, here, shown) = (format!("p{}", k - 1), format!("p{k}"), format!("z{k}"));
            let z = r(k * k % 5 - 1, 2);
            let step = one(&before, &here, &stay, &push);
            let look = one(&here, &shown, &rat_one(), &blur).graph().unwrap();
            now = now.then(&step).unwrap().then(&look).unwrap().given(&[(&shown, z.clone())], &[&here]).unwrap();
            // the textbook: predict, then correct by the gain
            (mean, spread) = (&stay * &mean, &stay * &stay * &spread + &push);
            let gain = &spread / (&spread + &blur);
            (mean, spread) = (&mean + &gain * (&z - &mean), (rat_one() - &gain) * &spread);
            assert_eq!((&now.shift[0], &now.noise[0][0]), (&mean, &spread));
            // everything at once
            let kept: Vec<&str> = all.to.iter().map(String::as_str).collect();
            let grown = Gauss::copy(&kept).unwrap().only(&kept).unwrap();
            let last = Gauss::wires(&kept, &[kept.iter().position(|n| *n == before).unwrap()]).unwrap();
            let next = last.then(&step).unwrap().then(&look).unwrap();
            all = all.then(&Gauss::copy(&kept).unwrap().then(&grown.beside(&next).unwrap()).unwrap()).unwrap();
            seen.push((shown, z));
            let seen: Vec<(&str, Rational)> = seen.iter().map(|(n, z)| (n.as_str(), z.clone())).collect();
            assert_eq!(all.given(&seen, &[&here]).unwrap(), now);
        }
    }

    #[test]
    fn it_refuses_what_makes_no_sense() {
        let one = |v: i64| vec![vec![r(v, 1)]];
        assert!(Gauss::state(&["a"], &[r(0, 1)], &one(-1)).is_err());
        assert!(Gauss::state(&["a"], &[], &one(1)).is_err());
        let skew = [vec![r(1, 1), r(1, 2)], vec![r(0, 1), r(1, 1)]];
        assert!(Gauss::state(&["a", "b"], &[r(0, 1), r(0, 1)], &skew).is_err());
        let two = [vec![r(1, 1), r(2, 1)], vec![r(2, 1), r(1, 1)]];
        assert!(Gauss::state(&["a", "b"], &[r(0, 1), r(0, 1)], &two).is_err());
        // b is always twice a
        let tied = [vec![r(1, 1), r(2, 1)], vec![r(2, 1), r(4, 1)]];
        let tied = Gauss::state(&["a", "b"], &[r(0, 1), r(0, 1)], &tied).unwrap();
        assert!(tied.given(&[("a", r(1, 1)), ("b", r(3, 1))], &[]).is_err());
        assert!(tied.given(&[("a", r(1, 1)), ("b", r(2, 1))], &[]).is_ok());
        assert_eq!(tied.given(&[("a", r(3, 1))], &["b"]).unwrap().shift(), [r(6, 1)]);
        assert!(tied.conditional(&["a"], &["a"]).is_err() && tied.only(&["z"]).is_err());
        assert!(tied.compare(&tied).is_err());
        let copy = Gauss::copy(&["a"]).unwrap();
        assert!(copy.then(&copy).is_err() && copy.conditional(&["a"], &[]).is_err());
        assert!(copy.at(&[]).is_err() && Gauss::of_data(&["a"], &[]).is_err());
        let many = vec!["a"; WIDEST + 1];
        assert!(Gauss::identity(&many).unwrap_err().to_string().contains("too many"));
    }
}
