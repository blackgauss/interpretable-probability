//! Arrows that cut space into regions: decision trees and small neural networks.
//!
//! A [`Regions`] arrow takes a point of a finite space and some numbers, and gives
//! another point and other numbers. Flat cuts divide the numbers into regions, and in
//! each region the result is a point and a plain linear formula. There is no chance in
//! it. Such arrows can be joined, exactly, and the result is another list of regions. A
//! network of `max(0, x)` units is of this kind, so [`Regions::network`] writes down all
//! that it does, everywhere.
//!
//! Questions about all inputs at once are then linear programs, and get exact answers:
//! [`Regions::highest`] says how large a number can get, with a proof, [`Regions::can`]
//! whether some point ever comes out, and [`Regions::differ`] whether two arrows are the
//! same function.
//!
//! ```rust
//! use iprob::{Cut, Rational, Regions};
//! let v = |row: &[i64]| row.iter().map(|&x| Rational::from_integer(x.into())).collect::<Vec<_>>();
//! // max(0, x) + max(0, -x), and max(x, -x) by a cut
//! let net = Regions::network(&["x"], &["y"], &[(vec![v(&[1]), v(&[-1])], v(&[0, 0])), (vec![v(&[1, 1])], v(&[0]))]).unwrap();
//! let line = |slope| Regions::network(&["x"], &["y"], &[(vec![v(&[slope])], v(&[0]))]).unwrap();
//! let cut = Regions::split(&Cut::above(&v(&[1]), &v(&[0])[0]), &line(1), &line(-1)).unwrap();
//! assert_eq!(net.differ(&cut, &[]).unwrap(), None); // the same for every x
//! assert_eq!(net.differ(&line(1), &[]).unwrap().unwrap().1[0] < v(&[0])[0], true);
//! ```

use crate::linear::{minimise, Solution};
use crate::{rat_int, rat_one, rat_zero, Arrow, Error, Gauss, Rational, Result, Space};
use std::collections::BTreeSet;

/// More regions than this are refused.
const MOST: usize = 20_000;

/// A condition on some numbers `x`: `weights x + plus` is more than 0, or at least 0.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Cut {
    /// What the numbers are multiplied by.
    pub weights: Vec<Rational>,
    /// What is added.
    pub plus: Rational,
    /// Whether exactly 0 is left out.
    pub strict: bool,
}

/// A region, and what happens in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    /// All of these hold in the region.
    pub cuts: Vec<Cut>,
    /// The point that comes out.
    pub to: usize,
    /// What happens to the numbers. It has no noise.
    pub numbers: Gauss,
}

/// A point and some numbers that go into an arrow.
pub type Input = (usize, Vec<Rational>);

/// An arrow without chance that does something else in each region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regions {
    source: Space,
    from: Vec<String>,
    target: Space,
    to: Vec<String>,
    rows: Vec<Vec<Piece>>,
}

/// How far a number that comes out can go: see [`Regions::highest`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Extreme {
    /// It never goes beyond `value`, and comes as close as you like.
    Is {
        /// The limit.
        value: Rational,
        /// Where it is.
        at: Input,
        /// Whether `value` itself comes out there. If not, it does not come out anywhere
        /// inside the limits, and is only approached.
        reached: bool,
        /// A proof, one for each region. Every input is in one of them.
        proof: Vec<Reason>,
    },
    /// There is no limit: starting at `at` and going on along `along`, it never stops.
    Endless {
        /// Where to start.
        at: Input,
        /// Which way to go.
        along: Vec<Rational>,
    },
}

/// Why a number cannot go beyond a limit in one region. How far it is from the limit
/// equals `spare` plus the sum of each weight times what its cut says is not below 0.
/// None of these is negative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reason {
    /// The point that goes in.
    pub point: usize,
    /// The conditions of the region.
    pub cuts: Vec<Cut>,
    /// A weight for each of them.
    pub weights: Vec<Rational>,
    /// What is always left.
    pub spare: Rational,
}

fn dot(a: &[Rational], b: &[Rational]) -> Rational {
    a.iter().zip(b).filter(|(a, _)| **a != rat_zero()).map(|(a, b)| a * b).sum()
}

impl Cut {
    /// `weights x + plus > 0`.
    pub fn above(weights: &[Rational], plus: &Rational) -> Self {
        Self { weights: weights.to_vec(), plus: plus.clone(), strict: true }
    }

    /// `weights x + plus >= 0`.
    pub fn at_least(weights: &[Rational], plus: &Rational) -> Self {
        Self { weights: weights.to_vec(), plus: plus.clone(), strict: false }
    }

    /// The conditions for each number to be from `low` to `high`, both included.
    pub fn within(ranges: &[(Rational, Rational)]) -> Vec<Self> {
        let one = |k: usize, by: i64| (0..ranges.len()).map(|i| rat_int(if i == k { by } else { 0 })).collect::<Vec<_>>();
        let both = |(k, (low, high)): (usize, &(Rational, Rational))| {
            [Self::at_least(&one(k, 1), &-low), Self::at_least(&one(k, -1), high)]
        };
        ranges.iter().enumerate().flat_map(both).collect()
    }

    /// Exactly when this does not hold.
    pub fn opposite(&self) -> Self {
        Self { weights: self.weights.iter().map(|w| -w).collect(), plus: -&self.plus, strict: !self.strict }
    }

    /// Whether it holds for these numbers.
    pub fn holds(&self, x: &[Rational]) -> bool {
        let value = dot(&self.weights, x) + &self.plus;
        value > rat_zero() || (!self.strict && value == rat_zero())
    }

    /// The same condition with a first weight of 1 or -1.
    fn scaled(&self) -> Self {
        let Some(first) = self.weights.iter().find(|w| **w != rat_zero()) else { return self.clone() };
        let by = crate::rat_abs(first);
        Self { weights: self.weights.iter().map(|w| w / &by).collect(), plus: &self.plus / &by, strict: self.strict }
    }

    /// The condition on what goes into `numbers` for this to hold for what comes out.
    fn before(&self, numbers: &Gauss) -> Self {
        let column = |k: usize| self.weights.iter().zip(numbers.matrix()).map(|(w, row)| w * &row[k]).sum();
        Self {
            weights: (0..numbers.from().len()).map(column).collect(),
            plus: dot(&self.weights, numbers.shift()) + &self.plus,
            strict: self.strict,
        }
    }

    fn describe(&self, names: &[String]) -> String {
        format!("{} {} 0", formula(&self.weights, &self.plus, names), if self.strict { ">" } else { ">=" })
    }
}

/// `2 a - b + 1` and the like.
fn formula(weights: &[Rational], plus: &Rational, names: &[String]) -> String {
    let mut out = String::new();
    let terms = weights.iter().zip(names).map(|(w, n)| (w, n.as_str())).chain([(plus, "")]);
    for (w, name) in terms.filter(|(w, _)| **w != rat_zero()) {
        let size = crate::rat_abs(w);
        out += match (out.is_empty(), *w < rat_zero()) {
            (true, false) => "",
            (true, true) => "-",
            (false, false) => " + ",
            (false, true) => " - ",
        };
        out += &match (size == rat_one(), name) {
            (_, "") => size.to_string(),
            (true, name) => name.to_string(),
            (false, name) => format!("{size} {name}"),
        };
    }
    if out.is_empty() { "0".into() } else { out }
}

/// How large `aim x` gets where some cuts hold, or are at least not below 0.
enum Top {
    /// The limit, a point where it is, and weights for the cuts that prove it.
    At { value: Rational, x: Vec<Rational>, weights: Vec<Rational> },
    /// None, going this way.
    Endless(Vec<Rational>),
}

/// Needs some `x` where no cut is below 0.
fn top(cuts: &[Cut], aim: &[Rational]) -> Top {
    // Look for the proof: weights >= 0 with  sum of weight times cut  =  limit - aim x,
    // for the least limit. The multipliers of that program are the point, up to signs.
    let flip: Vec<bool> = aim.iter().map(|a| *a > rat_zero()).collect();
    let sign = |k: usize, v: &Rational| if flip[k] { -v } else { v.clone() };
    let a = (0..aim.len()).map(|k| cuts.iter().map(|c| sign(k, &c.weights[k])).collect()).collect();
    let b: Vec<Rational> = aim.iter().map(crate::rat_abs).collect();
    let cost: Vec<Rational> = cuts.iter().map(|c| c.plus.clone()).collect();
    let point = |m: Vec<Rational>| m.iter().enumerate().map(|(k, m)| -sign(k, m)).collect::<Vec<_>>();
    match minimise(a, &b, &cost) {
        Solution::Best { x: weights, multipliers } => {
            Top::At { value: dot(&weights, &cost), x: point(multipliers), weights }
        }
        Solution::Impossible { multipliers } => Top::Endless(point(multipliers)),
    }
}

/// Some numbers for which all cuts hold, if there are any.
fn inside(cuts: &[Cut], n: usize) -> Option<Vec<Rational>> {
    // How far above 0 can all cuts be at once, up to 1? If not at all, how far can the
    // strict ones be, while the others are not below 0?
    let depth = |counts: &dyn Fn(&Cut) -> bool| {
        let add = |c: &Cut| {
            let last = rat_int(-(counts(c) as i64));
            Cut { weights: [c.weights.as_slice(), &[last]].concat(), ..c.clone() }
        };
        let aim: Vec<Rational> = (0..=n).map(|k| rat_int((k == n) as i64)).collect();
        let roof = Cut::at_least(&aim.iter().map(|a| -a).collect::<Vec<_>>(), &rat_one());
        let Top::At { value, mut x, .. } = top(&cuts.iter().map(add).chain([roof]).collect::<Vec<_>>(), &aim) else {
            unreachable!("it is at most 1")
        };
        x.pop();
        (value, x)
    };
    let (value, x) = depth(&|_| true);
    if value > rat_zero() || (value == rat_zero() && cuts.iter().all(|c| !c.strict)) {
        return Some(x);
    }
    if value < rat_zero() {
        return None;
    }
    let (value, x) = depth(&|c| c.strict);
    (value > rat_zero()).then_some(x)
}

/// The cuts of both kinds together, without repeats and those that always hold. `None`
/// if they never all hold.
fn joined(cuts: &[Cut], more: impl IntoIterator<Item = Cut>, n: usize) -> Option<Vec<Cut>> {
    let mut all = cuts.to_vec();
    let mut seen: BTreeSet<Cut> = cuts.iter().map(Cut::scaled).collect();
    for cut in more {
        if cut.weights.iter().all(|w| *w == rat_zero()) {
            if !cut.holds(&vec![rat_zero(); n]) {
                return None;
            }
        } else if seen.insert(cut.scaled()) {
            all.push(cut.scaled());
        }
    }
    (all.len() == cuts.len() || inside(&all, n).is_some()).then_some(all)
}

fn flat(from: &[String], to: &[String], matrix: &[Vec<Rational>], shift: &[Rational]) -> Result<Gauss> {
    Gauss::new(&strs(from), &strs(to), matrix, shift, &vec![vec![rat_zero(); to.len()]; to.len()])
}

fn strs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}

fn own(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn few(count: usize) -> Result<()> {
    match count > MOST {
        true => Err(Error::Malformed(format!("there would be more than {MOST} regions"))),
        false => Ok(()),
    }
}

impl Regions {
    /// The arrow with these regions for each point of `source`. For each point, every
    /// choice of numbers has to be in exactly one region, which is checked.
    pub fn new(source: &Space, from: &[&str], target: &Space, to: &[&str], rows: &[Vec<Piece>]) -> Result<Self> {
        if rows.len() != source.size() {
            return Err(Error::SizeMismatch { got: rows.len(), want: source.size() });
        }
        few(rows.iter().map(Vec::len).sum())?;
        let n = from.len();
        for piece in rows.iter().flatten() {
            if piece.to >= target.size() {
                return Err(Error::IndexOutOfBounds(piece.to));
            }
            if piece.numbers.from() != from || piece.numbers.to() != to {
                return Err(Error::Malformed("a region has other numbers than the arrow".into()));
            }
            still(&piece.numbers)?;
            fits(&piece.cuts, n)?;
        }
        for (i, row) in rows.iter().enumerate() {
            let wrong = |what: &str, x: Vec<Rational>| {
                let x: Vec<String> = x.iter().map(Rational::to_string).collect();
                Err(Error::Malformed(format!("for `{}`, ({}) is in {what}", source.label(i), x.join(", "))))
            };
            for (k, piece) in row.iter().enumerate() {
                for other in &row[..k] {
                    if let Some(x) = inside(&[piece.cuts.as_slice(), &other.cuts].concat(), n) {
                        return wrong("two regions", x);
                    }
                }
            }
            // take the regions away one by one; what is left is a list of regions, too
            let mut left: Vec<Vec<Cut>> = vec![vec![]];
            for piece in row {
                let mut rest = vec![];
                for region in left {
                    for (k, cut) in piece.cuts.iter().enumerate() {
                        let more = piece.cuts[..k].iter().cloned().chain([cut.opposite()]);
                        rest.extend(joined(&region, more, n));
                    }
                }
                left = rest;
                few(left.len())?;
            }
            if let Some(region) = left.first() {
                return wrong("no region", inside(region, n).expect("only those with something in them"));
            }
        }
        Ok(Self { source: source.clone(), from: own(from), target: target.clone(), to: own(to), rows: rows.to_vec() })
    }

    /// A finite arrow that is a function.
    pub fn finite(arrow: &Arrow) -> Result<Self> {
        if !arrow.is_function() {
            return Err(Error::Malformed("this arrow has chance in it".into()));
        }
        let numbers = Gauss::identity(&[])?;
        let to = |row: &Vec<Rational>| row.iter().position(|p| *p == rat_one()).expect("a function");
        let piece = |row| vec![Piece { cuts: vec![], to: to(row), numbers: numbers.clone() }];
        let rows = arrow.kernel().rows().iter().map(piece).collect();
        Ok(Self { source: arrow.source().clone(), from: vec![], target: arrow.target().clone(), to: vec![], rows })
    }

    /// A linear formula: a [`Gauss`] arrow without noise.
    pub fn straight(numbers: &Gauss) -> Result<Self> {
        still(numbers)?;
        let (from, to) = (numbers.from().to_vec(), numbers.to().to_vec());
        let piece = Piece { cuts: vec![], to: 0, numbers: numbers.clone() };
        Ok(Self { source: Space::unit(), from, target: Space::unit(), to, rows: vec![vec![piece]] })
    }

    /// Do nothing.
    pub fn identity(points: &Space, names: &[&str]) -> Result<Self> {
        Self::finite(&Arrow::identity(points)?)?.beside(&Self::straight(&Gauss::identity(names)?)?)
    }

    /// Use the point and the numbers twice.
    pub fn copy(points: &Space, names: &[&str]) -> Result<Self> {
        Self::finite(&Arrow::copy(points)?)?.beside(&Self::straight(&Gauss::copy(names)?)?)
    }

    /// Whether `cut` holds, as an arrow from the numbers to the points of `answer`: the
    /// first if it does, and the second if not.
    pub fn ask(names: &[&str], cut: &Cut, answer: &Space) -> Result<Self> {
        if answer.size() != 2 {
            return Err(Error::SizeMismatch { got: answer.size(), want: 2 });
        }
        let forget = Self::straight(&Gauss::discard(names)?)?;
        let say = |k: usize| forget.beside(&Self::finite(&Arrow::function(&Space::unit(), answer, |_| k)?)?);
        Self::split(cut, &say(0)?, &say(1)?)
    }

    /// Do what `yes` does where `cut` holds, and what `no` does elsewhere. Decision trees
    /// are made of this.
    pub fn split(cut: &Cut, yes: &Regions, no: &Regions) -> Result<Self> {
        if yes.source() != no.source() || yes.target() != no.target() {
            return Err(Error::Malformed("the two sides do not have the same ends".into()));
        }
        let n = yes.from.len();
        fits(std::slice::from_ref(cut), n)?;
        let part = |row: &Vec<Piece>, cut: Cut| -> Vec<Piece> {
            let narrow = |p: &Piece| Some(Piece { cuts: joined(&p.cuts, [cut.clone()], n)?, ..p.clone() });
            row.iter().filter_map(narrow).collect()
        };
        let both = yes.rows.iter().zip(&no.rows);
        let rows: Vec<Vec<Piece>> =
            both.map(|(y, n)| [part(y, cut.clone()), part(n, cut.opposite())].concat()).collect();
        few(rows.iter().map(Vec::len).sum())?;
        Ok(Self { rows, ..yes.clone() })
    }

    /// A neural network: multiply by a matrix and add, replace what is below 0 by 0, and
    /// so on for each layer. The last layer does not replace anything.
    pub fn network(from: &[&str], to: &[&str], layers: &[(Vec<Vec<Rational>>, Vec<Rational>)]) -> Result<Self> {
        let Some(((matrix, shift), hidden)) = layers.split_last() else {
            return Err(Error::Malformed("a network needs a layer".into()));
        };
        let mut all = Self::identity(&Space::unit(), from)?;
        for (matrix, shift) in hidden {
            let names: Vec<String> = (1..=shift.len()).map(|k| format!("unit {k}")).collect();
            all = all.then(&Self::straight(&flat(&all.to, &names, matrix, shift)?)?)?.relu()?;
        }
        all.then(&Self::straight(&flat(&all.to, &own(to), matrix, shift)?)?)?.simplify()
    }

    /// Replace each number that comes out by 0 if it is below 0.
    pub fn relu(&self) -> Result<Self> {
        let n = self.from.len();
        let mut rows = self.rows.clone();
        for k in 0..self.to.len() {
            for row in &mut rows {
                let mut next = vec![];
                for piece in std::mem::take(row) {
                    let cut = Cut::above(&piece.numbers.matrix()[k], &piece.numbers.shift()[k]);
                    let above = joined(&piece.cuts, [cut.clone()], n);
                    let below = Cut { strict: true, ..cut.opposite() };
                    if above.is_some() && joined(&piece.cuts, [below], n).is_none() {
                        // never below 0 in this region, so there is nothing to replace
                        next.push(piece);
                        continue;
                    }
                    if let Some(cuts) = joined(&piece.cuts, [cut.opposite()], n) {
                        let (mut matrix, mut shift) = (piece.numbers.matrix().to_vec(), piece.numbers.shift().to_vec());
                        matrix[k] = vec![rat_zero(); n];
                        shift[k] = rat_zero();
                        let numbers = flat(&self.from, &self.to, &matrix, &shift)?;
                        next.push(Piece { cuts, to: piece.to, numbers });
                    }
                    if let Some(cuts) = above {
                        next.push(Piece { cuts, ..piece });
                    }
                }
                *row = next;
            }
            few(rows.iter().map(Vec::len).sum())?;
        }
        Ok(Self { rows, ..self.clone() })
    }

    /// The points that go in, and the names of the numbers.
    pub fn source(&self) -> (&Space, &[String]) {
        (&self.source, &self.from)
    }

    /// The points that come out, and the names of the numbers.
    pub fn target(&self) -> (&Space, &[String]) {
        (&self.target, &self.to)
    }

    /// The regions for each point that goes in.
    pub fn rows(&self) -> &[Vec<Piece>] {
        &self.rows
    }

    /// What comes out for this point and these numbers.
    pub fn at(&self, point: usize, x: &[Rational]) -> Result<(usize, Vec<Rational>)> {
        let row = self.rows.get(point).ok_or(Error::IndexOutOfBounds(point))?;
        if x.len() != self.from.len() {
            return Err(Error::SizeMismatch { got: x.len(), want: self.from.len() });
        }
        let piece = row.iter().find(|p| p.cuts.iter().all(|c| c.holds(x))).expect("a region for everything");
        let each = piece.numbers.matrix().iter().zip(piece.numbers.shift());
        Ok((piece.to, each.map(|(row, s)| dot(row, x) + s).collect()))
    }

    /// First this arrow, then `next`.
    pub fn then(&self, next: &Regions) -> Result<Self> {
        if self.target() != next.source() {
            return Err(Error::Malformed(format!(
                "{} ({}) goes out, but {} ({}) is needed",
                self.target.name(),
                self.to.join(", "),
                next.source.name(),
                next.from.join(", ")
            )));
        }
        let (n, mut count, mut rows) = (self.from.len(), 0, vec![]);
        for row in &self.rows {
            let mut out = vec![];
            for a in row {
                for b in &next.rows[a.to] {
                    let more = b.cuts.iter().map(|c| c.before(&a.numbers));
                    if let Some(cuts) = joined(&a.cuts, more, n) {
                        out.push(Piece { cuts, to: b.to, numbers: a.numbers.then(&b.numbers)? });
                    }
                }
                few(count + out.len())?;
            }
            count += out.len();
            rows.push(out);
        }
        Ok(Self { source: self.source.clone(), from: self.from.clone(), target: next.target.clone(), to: next.to.clone(), rows })
    }

    /// Both arrows at once, separately.
    pub fn beside(&self, other: &Regions) -> Result<Self> {
        let count = |r: &Regions| r.rows.iter().map(Vec::len).sum::<usize>();
        few(count(self).saturating_mul(count(other)))?;
        let (left, right, size) = (self.from.len(), other.from.len(), other.target.size());
        let widen = |c: &Cut, before: usize, after: usize| {
            let zeros = |n| std::iter::repeat_with(rat_zero).take(n);
            Cut { weights: zeros(before).chain(c.weights.iter().cloned()).chain(zeros(after)).collect(), ..c.clone() }
        };
        let mut rows = vec![];
        for one in &self.rows {
            for two in &other.rows {
                let mut out = vec![];
                for (a, b) in one.iter().flat_map(|a| two.iter().map(move |b| (a, b))) {
                    let cuts = a.cuts.iter().map(|c| widen(c, 0, right));
                    let cuts = cuts.chain(b.cuts.iter().map(|c| widen(c, left, 0))).collect();
                    out.push(Piece { cuts, to: a.to * size + b.to, numbers: a.numbers.beside(&b.numbers)? });
                }
                rows.push(out);
            }
        }
        Ok(Self {
            source: self.source.times(&other.source),
            from: [self.from.as_slice(), &other.from].concat(),
            target: self.target.times(&other.target),
            to: [self.to.as_slice(), &other.to].concat(),
            rows,
        })
    }

    /// Keep what goes in, next to what comes out.
    pub fn graph(&self) -> Result<Self> {
        let names = strs(&self.from);
        Self::copy(&self.source, &names)?.then(&Self::identity(&self.source, &names)?.beside(self)?)
    }

    /// The same function with fewer regions and cuts, where that is easy: regions that
    /// one cut divides for no reason come together, and cuts go that follow from others.
    pub fn simplify(&self) -> Result<Self> {
        let n = self.from.len();
        let trim = |piece: &mut Piece| {
            let mut k = 0;
            while k < piece.cuts.len() {
                let mut others = piece.cuts.clone();
                let cut = others.remove(k);
                others.push(cut.opposite());
                match inside(&others, n) {
                    Some(_) => k += 1,
                    None => drop(piece.cuts.remove(k)),
                }
            }
        };
        let tidy = |row: &Vec<Piece>| {
            let mut row = row.clone();
            row.iter_mut().for_each(trim);
            while let Some((i, j, cuts)) = (0..row.len()).find_map(|i| {
                (0..i).find_map(|j| Some((i, j, together(&row[i], &row[j])?)))
            }) {
                row[j].cuts = cuts;
                trim(&mut row[j]);
                row.remove(i);
            }
            row
        };
        Ok(Self { rows: self.rows.iter().map(tidy).collect(), ..self.clone() })
    }

    /// Some input inside `limits` for which the point `to` comes out, if there is any.
    pub fn can(&self, to: usize, limits: &[Cut]) -> Result<Option<Input>> {
        fits(limits, self.from.len())?;
        if to >= self.target.size() {
            return Err(Error::IndexOutOfBounds(to));
        }
        let find = |(i, p): (usize, &Piece)| {
            Some((i, inside(&[p.cuts.as_slice(), limits].concat(), self.from.len())?))
        };
        Ok(self.pieces().filter(|(_, p)| p.to == to).find_map(find))
    }

    fn pieces(&self) -> impl Iterator<Item = (usize, &Piece)> {
        self.rows.iter().enumerate().flat_map(|(i, row)| row.iter().map(move |p| (i, p)))
    }

    /// How large the number `name` can get for inputs inside `limits`, with a proof.
    pub fn highest(&self, name: &str, limits: &[Cut]) -> Result<Extreme> {
        self.extreme(name, limits, &rat_one())
    }

    /// How small the number `name` can get for inputs inside `limits`, with a proof.
    pub fn lowest(&self, name: &str, limits: &[Cut]) -> Result<Extreme> {
        self.extreme(name, limits, &-rat_one())
    }

    fn extreme(&self, name: &str, limits: &[Cut], way: &Rational) -> Result<Extreme> {
        let n = self.from.len();
        fits(limits, n)?;
        let k = self.to.iter().position(|t| t == name);
        let k = k.ok_or_else(|| Error::Malformed(format!("there is no number `{name}`")))?;
        let mut best: Option<(Rational, Input, bool)> = None;
        let mut proof = vec![];
        for (point, piece) in self.pieces() {
            let cuts = [piece.cuts.as_slice(), limits].concat();
            let Some(start) = inside(&cuts, n) else { continue };
            let aim: Vec<Rational> = piece.numbers.matrix()[k].iter().map(|m| m * way).collect();
            match top(&cuts, &aim) {
                Top::Endless(along) => return Ok(Extreme::Endless { at: (point, start), along }),
                Top::At { value, x, weights } => {
                    let value = value + &piece.numbers.shift()[k] * way;
                    if best.as_ref().is_none_or(|(b, _, reached)| value > *b || (value == *b && !reached)) {
                        // The point can be on an edge that is left out. Is there another?
                        let shift = &piece.numbers.shift()[k] * way - &value;
                        let here = inside(&[cuts.as_slice(), &[Cut::at_least(&aim, &shift)]].concat(), n);
                        let reached = here.is_some();
                        best = Some((value.clone(), (point, here.unwrap_or(x)), reached));
                    }
                    // for now, `spare` is the limit in this region
                    proof.push(Reason { point, cuts, weights, spare: value });
                }
            }
        }
        let Some((value, at, reached)) = best else {
            return Err(Error::Malformed("there is nothing inside these limits".into()));
        };
        proof.iter_mut().for_each(|r| r.spare = &value - &r.spare);
        Ok(Extreme::Is { value: value * way, at, reached, proof })
    }

    /// Some input inside `limits` for which the two arrows do not give the same. `None`
    /// means that they are the same function there.
    pub fn differ(&self, other: &Regions, limits: &[Cut]) -> Result<Option<Input>> {
        if self.source() != other.source() || self.target() != other.target() {
            return Err(Error::Malformed("the two arrows do not have the same ends".into()));
        }
        let n = self.from.len();
        fits(limits, n)?;
        for (point, a) in self.pieces() {
            for b in &other.rows[point] {
                if a.to == b.to && a.numbers == b.numbers {
                    continue;
                }
                let cuts = [a.cuts.as_slice(), &b.cuts, limits].concat();
                let Some(x) = inside(&cuts, n) else { continue };
                if self.at(point, &x)? != other.at(point, &x)? {
                    return Ok(Some((point, x)));
                }
                // The same at one point. If the formulas differ in some direction in which
                // there is room, going there shows it.
                for (p, q) in a.numbers.matrix().iter().zip(b.numbers.matrix()) {
                    for way in [1, -1] {
                        let aim: Vec<Rational> = p.iter().zip(q).map(|(p, q)| (p - q) * rat_int(way)).collect();
                        let far = match top(&cuts, &aim) {
                            Top::Endless(along) => x.iter().zip(&along).map(|(x, d)| x + d).collect::<Vec<_>>(),
                            // half way, to stay off the edge
                            Top::At { x: end, .. } => x.iter().zip(&end).map(|(x, e)| (x + e) / rat_int(2)).collect(),
                        };
                        if dot(&aim, &far) > dot(&aim, &x) {
                            return Ok(Some((point, far)));
                        }
                    }
                }
            }
        }
        Ok(None)
    }

    /// Every region as plain text, with what comes out in it.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        for (point, piece) in self.pieces() {
            let mut when: Vec<String> = piece.cuts.iter().map(|c| c.describe(&self.from)).collect();
            if self.source.size() > 1 {
                when.insert(0, self.source.label(point));
            }
            let numbers = piece.numbers.matrix().iter().zip(piece.numbers.shift()).zip(&self.to);
            let mut then: Vec<String> =
                numbers.map(|((row, s), name)| format!("{name} = {}", formula(row, s, &self.from))).collect();
            if self.target.size() > 1 {
                then.insert(0, self.target.label(piece.to));
            }
            let when = if when.is_empty() { "always".into() } else { format!("if {}", when.join(" and ")) };
            out += &format!("  {when}:\n      {}\n", then.join(", "));
        }
        out
    }
}

/// The cuts of two regions with the same result as one, if only one cut divides them.
fn together(a: &Piece, b: &Piece) -> Option<Vec<Cut>> {
    if a.to != b.to || a.cuts.len() != b.cuts.len() || a.numbers != b.numbers {
        return None;
    }
    let set = |p: &Piece| p.cuts.iter().map(Cut::scaled).collect::<BTreeSet<_>>();
    let (one, two) = (set(a), set(b));
    let (mut only_a, mut only_b) = (one.difference(&two), two.difference(&one));
    let (x, y) = (only_a.next()?, only_b.next()?);
    let fine = only_a.next().is_none() && only_b.next().is_none() && x.opposite() == *y;
    fine.then(|| one.intersection(&two).cloned().collect())
}

fn still(numbers: &Gauss) -> Result<()> {
    match numbers.noise().iter().flatten().all(|v| *v == rat_zero()) {
        true => Ok(()),
        false => Err(Error::Malformed("there is noise in the numbers".into())),
    }
}

fn fits(cuts: &[Cut], n: usize) -> Result<()> {
    match cuts.iter().find(|c| c.weights.len() != n) {
        Some(c) => Err(Error::SizeMismatch { got: c.weights.len(), want: n }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    type Layer = (Vec<Vec<Rational>>, Vec<Rational>);

    fn whole(g: &mut ChaCha8Rng, n: usize, size: i64) -> Vec<Rational> {
        (0..n).map(|_| rat_int(g.random_range(-size..=size))).collect()
    }

    fn layers(g: &mut ChaCha8Rng, widths: &[usize]) -> Vec<Layer> {
        widths.windows(2).map(|w| ((0..w[1]).map(|_| whole(g, w[0], 2)).collect(), whole(g, w[1], 2))).collect()
    }

    /// The network, worked out directly.
    fn run(layers: &[Layer], x: &[Rational]) -> Vec<Rational> {
        let mut x = x.to_vec();
        for (k, (matrix, shift)) in layers.iter().enumerate() {
            x = matrix.iter().zip(shift).map(|(row, s)| dot(row, &x) + s).collect();
            if k + 1 < layers.len() {
                x.iter_mut().filter(|v| **v < rat_zero()).for_each(|v| *v = rat_zero());
            }
        }
        x
    }

    /// Points on a small grid, so that many are exactly on a cut.
    fn some_points(g: &mut ChaCha8Rng, n: usize) -> Vec<Vec<Rational>> {
        (0..40).map(|_| whole(g, n, 6).iter().map(|v| v / rat_int(2)).collect()).collect()
    }

    #[test]
    fn a_network_is_its_list_of_regions() {
        let g = &mut rng(90);
        for round in 0..30 {
            let n = round % 2 + 1;
            let net = layers(g, &[n, 3, 2, 1]);
            let arrow = Regions::network(&["a", "b"][..n], &["y"], &net).unwrap();
            for x in some_points(g, n) {
                assert_eq!(arrow.at(0, &x).unwrap(), (0, run(&net, &x)));
                // exactly one region for each
                let holding = arrow.rows[0].iter().filter(|p| p.cuts.iter().all(|c| c.holds(&x)));
                assert_eq!(holding.count(), 1);
            }
            // the full check that these are regions, by taking them away one by one
            let rows = arrow.rows.clone();
            Regions::new(&Space::unit(), &["a", "b"][..n], &Space::unit(), &["y"], &rows).unwrap();
        }
    }

    /// Lines of which no two are parallel and no three meet cut a plane into
    /// 1 + n + n (n - 1) / 2 parts.
    #[test]
    fn a_layer_cuts_the_plane_as_lines_do() {
        for n in 1..7i64 {
            let units = (1..=n).map(|i| vec![r(i, 1), r(1, 1)]).collect();
            let shift = (1..=n).map(|i| r(i * i, 1)).collect();
            let net = [(units, shift), (vec![vec![r(1, 1); n as usize]], vec![r(0, 1)])];
            let arrow = Regions::network(&["a", "b"], &["y"], &net).unwrap();
            assert_eq!(arrow.rows[0].len() as i64, 1 + n + n * (n - 1) / 2);
        }
    }

    #[test]
    fn they_form_a_category_with_copying() {
        let g = &mut rng(91);
        let same = |a: &Regions, b: &Regions| assert_eq!(a.differ(b, &[]).unwrap(), None);
        let sign = Space::new("sign", &["up", "down"]).unwrap();
        let one = Space::unit();
        for _ in 0..12 {
            let net = |g: &mut ChaCha8Rng, from: &str, to: &str| {
                Regions::network(&[from], &[to], &layers(g, &[1, 2, 1])).unwrap()
            };
            let (f, h, k) = (net(g, "a", "b"), net(g, "b", "c"), net(g, "c", "d"));
            let fh = f.then(&h).unwrap();
            same(&fh.then(&k).unwrap(), &f.then(&h.then(&k).unwrap()).unwrap());
            same(&f.then(&Regions::identity(&one, &["b"]).unwrap()).unwrap(), &f);
            same(&f.beside(&k).unwrap().then(&h.beside(&Regions::identity(&one, &["d"]).unwrap()).unwrap()).unwrap(),
                &fh.beside(&k).unwrap());
            // nothing here has chance, so copying before or after is the same
            let twice = Regions::copy(&one, &["a"]).unwrap().then(&f.beside(&f).unwrap()).unwrap();
            same(&f.then(&Regions::copy(&one, &["b"]).unwrap()).unwrap(), &twice);
            // asking first, keeping the numbers, and then acting on the answer is a split
            let cut = Cut::above(&[r(2, 1)], &whole(g, 1, 3)[0]);
            let ask = Regions::ask(&["a"], &cut, &sign).unwrap();
            let kept = Regions::copy(&one, &["a"]).unwrap()
                .then(&ask.beside(&Regions::identity(&one, &["a"]).unwrap()).unwrap()).unwrap();
            let other = net(g, "a", "b");
            let rows = vec![f.rows[0].clone(), other.rows[0].clone()];
            let act = Regions::new(&sign, &["a"], &one, &["b"], &rows).unwrap();
            same(&kept.then(&act).unwrap(), &Regions::split(&cut, &f, &other).unwrap());
        }
    }

    /// Whatever is found lies inside, and where nothing is found no point of a fine grid
    /// lies inside either.
    #[test]
    fn a_region_is_empty_exactly_if_nothing_is_in_it() {
        let g = &mut rng(92);
        let (mut found, mut thin, mut none) = (0, 0, 0);
        for _ in 0..400 {
            let k = g.random_range(1..6);
            let cuts: Vec<Cut> = (0..k)
                .map(|_| Cut { weights: whole(g, 2, 1), plus: whole(g, 1, 1).remove(0), strict: g.random() })
                .collect();
            match inside(&cuts, 2) {
                Some(x) => {
                    assert!(cuts.iter().all(|c| c.holds(&x)));
                    let open: Vec<Cut> = cuts.iter().map(|c| Cut { strict: true, ..c.clone() }).collect();
                    if inside(&open, 2).is_some() { found += 1 } else { thin += 1 }
                }
                None => {
                    for (i, j) in (-12..=12).flat_map(|i| (-12..=12).map(move |j| (i, j))) {
                        assert!(!cuts.iter().all(|c| c.holds(&[r(i, 4), r(j, 4)])), "{cuts:?}");
                    }
                    none += 1;
                }
            }
        }
        assert!(found > 50 && thin > 10 && none > 50, "{found} {thin} {none}");
    }

    /// The proof is checked by itself: it is an identity between formulas.
    #[test]
    fn limits_come_with_proof() {
        let g = &mut rng(93);
        for round in 0..30 {
            let n = round % 2 + 1;
            let arrow = Regions::network(&["a", "b"][..n], &["y"], &layers(g, &[n, 3, 1])).unwrap();
            let limits = Cut::within(&vec![(r(-2, 1), r(3, 1)); n]);
            for way in [1, -1] {
                let found = if way == 1 { arrow.highest("y", &limits) } else { arrow.lowest("y", &limits) };
                let Extreme::Is { value, at, reached, proof } = found.unwrap() else { panic!("a box") };
                assert!(reached && limits.iter().all(|c| c.holds(&at.1)));
                assert_eq!(arrow.at(0, &at.1).unwrap().1[0], value);
                for reason in &proof {
                    assert!(reason.spare >= rat_zero() && reason.weights.iter().all(|w| *w >= rat_zero()));
                    // three points that are not on a line settle a formula in two numbers
                    let x = inside(&reason.cuts, n).unwrap();
                    let piece = arrow.rows[0].iter().find(|p| p.cuts.iter().all(|c| c.holds(&x))).unwrap();
                    let mut test = vec![vec![rat_zero(); n]];
                    test.extend((0..n).map(|k| (0..n).map(|i| rat_int((i == k) as i64)).collect()));
                    for x in test {
                        let y = dot(&piece.numbers.matrix()[0], &x) + &piece.numbers.shift()[0];
                        let each = reason.cuts.iter().zip(&reason.weights);
                        let sum: Rational = each.map(|(c, w)| w * (dot(&c.weights, &x) + &c.plus)).sum();
                        assert_eq!((&value - y) * rat_int(way), sum + &reason.spare);
                    }
                }
                for x in some_points(g, n).iter().filter(|x| limits.iter().all(|c| c.holds(x))) {
                    assert!(proof.iter().any(|p| p.cuts.iter().all(|c| c.holds(x))));
                }
            }
        }
    }

    #[test]
    fn limits_that_are_not_reached_and_no_limits_at_all() {
        let line = |a: i64, b: i64| Regions::network(&["x"], &["y"], &[(vec![vec![r(a, 1)]], vec![r(b, 1)])]).unwrap();
        let below = |t: i64| Cut::above(&[r(-1, 1)], &r(t, 1));
        // x below 1, and 0 from there on
        let saw = Regions::split(&below(1), &line(1, 0), &line(0, 0)).unwrap();
        let Extreme::Is { value, at, reached, .. } = saw.highest("y", &[]).unwrap() else { panic!() };
        assert_eq!((value, at, reached), (r(1, 1), (0, vec![r(1, 1)]), false));
        let Extreme::Endless { at, along } = saw.lowest("y", &[]).unwrap() else { panic!() };
        for t in [0, 1, 1000] {
            let x = &at.1[0] + &along[0] * r(t, 1);
            assert_eq!(saw.at(0, std::slice::from_ref(&x)).unwrap().1, [x]);
        }
        assert!(along[0] < rat_zero());
        // reached in one region and only approached in another one
        let step = Regions::split(&below(1), &line(1, 0), &line(-1, 2)).unwrap();
        assert!(matches!(step.highest("y", &[]).unwrap(), Extreme::Is { reached: true, .. }));
        // a flat piece without its edge
        let flat = Regions::split(&below(1), &line(0, 5), &line(0, 0)).unwrap();
        for limits in [vec![], vec![Cut::at_least(&[r(1, 1)], &r(0, 1))]] {
            let Extreme::Is { value, at, reached: true, .. } = flat.highest("y", &limits).unwrap() else { panic!() };
            assert_eq!(flat.at(0, &at.1).unwrap().1, [value]);
        }
        // the limit itself is not allowed
        assert!(matches!(line(1, 0).highest("y", &[below(1)]).unwrap(), Extreme::Is { reached: false, .. }));
        assert!(line(1, 0).highest("y", &[below(0), Cut::above(&[r(1, 1)], &r(0, 1))]).is_err());
        assert!(line(1, 0).highest("z", &[]).is_err());
    }

    /// The same function in another form is recognised, and any change is found.
    #[test]
    fn two_networks_are_compared_everywhere() {
        let g = &mut rng(94);
        let (mut same, mut other) = (0, 0);
        for _ in 0..40 {
            let net = layers(g, &[2, 3, 1]);
            // the units in another order, one of them twice as strong and used half as much
            let mut twin = net.clone();
            twin[0].0.rotate_left(1);
            twin[0].1.rotate_left(1);
            twin[1].0[0].rotate_left(1);
            twin[0].0[0].iter_mut().for_each(|w| *w *= r(2, 1));
            twin[0].1[0] *= r(2, 1);
            twin[1].0[0][0] *= r(1, 2);
            let build = |net: &[Layer]| Regions::network(&["a", "b"], &["y"], net).unwrap();
            assert_eq!(build(&net).differ(&build(&twin), &[]).unwrap(), None);
            let k = g.random_range(0..3);
            twin[0].1[k] += r(1, 50);
            match build(&net).differ(&build(&twin), &[]).unwrap() {
                Some((0, x)) => {
                    assert_ne!(run(&net, &x), run(&twin, &x));
                    other += 1;
                }
                Some(_) => panic!("there is one point only"),
                // the unit has no use
                None => {
                    assert!(some_points(g, 2).iter().all(|x| run(&net, x) == run(&twin, x)));
                    same += 1;
                }
            }
        }
        assert!(same > 3 && other > 15, "{same} {other}");
        // a difference in a single point
        let say = Space::new("answer", &["yes", "no"]).unwrap();
        let ask = |strict| Regions::ask(&["x"], &Cut { weights: vec![r(3, 1)], plus: r(-1, 1), strict }, &say).unwrap();
        assert_eq!(ask(true).differ(&ask(false), &[]).unwrap(), Some((0, vec![r(1, 3)])));
        assert_eq!(ask(true).can(0, &[Cut::at_least(&[r(-1, 1)], &r(1, 3))]).unwrap(), None);
        assert_eq!(ask(false).can(0, &[Cut::at_least(&[r(-1, 1)], &r(1, 3))]).unwrap(), Some((0, vec![r(1, 3)])));
    }

    #[test]
    fn simplifying_changes_nothing_but_the_length() {
        let g = &mut rng(95);
        let mut shorter = 0;
        for _ in 0..15 {
            let net = Regions::network(&["a", "b"], &["y"], &layers(g, &[2, 3, 1])).unwrap();
            let long = net.relu().unwrap();
            let short = long.simplify().unwrap();
            assert_eq!(long.differ(&short, &[]).unwrap(), None);
            let size = |r: &Regions| r.rows[0].iter().map(|p| p.cuts.len() + 1).sum::<usize>();
            assert!(size(&short) <= size(&long));
            shorter += (size(&short) < size(&long)) as i32;
        }
        assert!(shorter > 3);
        // x = max(0, x) - max(0, -x) has a cut without a reason
        let v = |row: &[i64]| row.iter().map(|&x| rat_int(x)).collect::<Vec<_>>();
        let long = [(vec![v(&[1]), v(&[-1])], v(&[0, 0])), (vec![v(&[1, -1])], v(&[0]))];
        assert_eq!(Regions::network(&["x"], &["y"], &long).unwrap().describe(), "  always:\n      y = x\n");
    }

    #[test]
    fn it_refuses_gaps_overlaps_and_noise() {
        let one = Space::unit();
        let piece = |cuts: Vec<Cut>| Piece { cuts, to: 0, numbers: Gauss::identity(&["x"]).unwrap() };
        let new = |row: Vec<Piece>| Regions::new(&one, &["x"], &one, &["x"], &[row]);
        let up = |strict| Cut { weights: vec![r(1, 1)], plus: r(-2, 1), strict };
        let down = |strict| Cut { weights: vec![r(-1, 1)], plus: r(2, 1), strict };
        assert!(new(vec![piece(vec![up(true)]), piece(vec![down(false)])]).is_ok());
        let gap = new(vec![piece(vec![up(true)]), piece(vec![down(true)])]).unwrap_err().to_string();
        assert!(gap.contains("(2) is in no region"), "{gap}");
        let twice = new(vec![piece(vec![up(false)]), piece(vec![down(false)])]).unwrap_err().to_string();
        assert!(twice.contains("(2) is in two regions"), "{twice}");
        assert!(new(vec![]).is_err() && new(vec![piece(vec![Cut::above(&[], &r(1, 1))])]).is_err());
        let noisy = Gauss::state(&["x"], &[r(0, 1)], &[vec![r(1, 1)]]).unwrap();
        assert!(Regions::straight(&noisy).is_err());
        assert!(Regions::finite(&Arrow::uniform(&Space::numbered("c", 2).unwrap()).unwrap()).is_err());
        let fine = Regions::identity(&one, &["x"]).unwrap();
        assert!(fine.can(1, &[]).is_err() && fine.at(0, &[]).is_err() && fine.at(1, &[r(0, 1)]).is_err());
        assert!(fine.differ(&Regions::identity(&one, &["y"]).unwrap(), &[]).is_err());
        assert!(Regions::network(&["x"], &["y"], &[]).is_err());
    }
}
