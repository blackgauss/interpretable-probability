//! Commutative diagrams of arrows: draw one, check it, or find what is missing.
//!
//! Finite spaces and [`Arrow`]s form a category. A [`Sketch`] is a drawing in it:
//! named objects, arrows between them, and the demand that every two paths with the
//! same ends come to the same arrow. Many notions of statistics say that some drawing
//! can be completed:
//!
//! | the drawing | the missing arrow | what it means |
//! |---|---|---|
//! | truth to X, truth to Y | X to Y | the experiment X is at least as good as Y |
//! | truth to X, truth to T(X) | T to X | the statistic T is sufficient |
//! | 1 to E, E to E x E, 1 to E x H | E to H, beside E | Bayes: the hypothesis given the evidence |
//!
//! [`Sketch::fill`] finds the missing arrow and says whether it is the only one, or
//! proves that there is none.
//!
//! ```rust
//! use iprob::{Arrow, Filled, Rational, Sketch, Space};
//! let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
//! let two = |name| Space::numbered(name, 2).unwrap();
//! let sharp = [vec![r(9, 10), r(1, 10)], vec![r(2, 10), r(8, 10)]];
//! let sharp = Arrow::new(&two("truth"), &two("x"), &sharp).unwrap();
//! let coin = Arrow::uniform(&two("y")).unwrap();
//! let coin = Arrow::discard(&two("truth")).unwrap().then(&coin).unwrap();
//!
//! let better = Sketch::new()
//!     .arrow("first", "truth", "X", &sharp).unwrap()
//!     .arrow("second", "truth", "Y", &coin).unwrap()
//!     .missing("imitate", "X", "Y").unwrap();
//! let Filled::Only(found) = better.fill().unwrap() else { panic!() };
//! assert_eq!(found["imitate"].at(0), [r(1, 2), r(1, 2)]);
//! assert!(better.with(&found).unwrap().check().unwrap().is_none()); // it commutes
//! ```

use crate::arrow::MAX_ENTRIES;
use crate::linear::{minimise, Solution};
use crate::{rat_abs, rat_int, rat_one, rat_zero, Arrow, Error, Rational, Result, Space};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Two paths, each as the places of its arrows.
type Pair = (Vec<usize>, Vec<usize>);

/// Named objects and arrows, and which paths have to be equal.
#[derive(Debug, Clone, Default)]
pub struct Sketch {
    objects: Vec<(String, Space)>,
    edges: Vec<Edge>,
    /// Paths that have to be equal, if they were given one by one.
    equal: Vec<Pair>,
}

#[derive(Debug, Clone)]
struct Edge {
    name: String,
    from: usize,
    to: usize,
    kind: Kind,
}

#[derive(Debug, Clone)]
enum Kind {
    Known(Arrow),
    /// An arrow that is not known. It acts next to this many untouched values.
    Missing { keep: usize, from: Space, to: Space },
}

/// Two paths that should be the same arrow and are not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    /// The names of the arrows along one path.
    pub left: Vec<String>,
    /// Along the other.
    pub right: Vec<String>,
    /// A point of the object where they start.
    pub from: String,
    /// A point of the object where they end.
    pub to: String,
    /// The chances of getting from the one to the other along each path.
    pub chances: (Rational, Rational),
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "from `{}` to `{}` the chance is {} by {} and {} by {}",
            self.from, self.to, self.chances.0, path(&self.left), self.chances.1, path(&self.right)
        )
    }
}

fn path(names: &[String]) -> String {
    if names.is_empty() { "staying".into() } else { names.join(", ") }
}

/// What [`Sketch::fill`] finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Filled {
    /// These arrows make the drawing commute, and no others do.
    Only(BTreeMap<String, Arrow>),
    /// These do, and so do the second ones.
    Many(BTreeMap<String, Arrow>, BTreeMap<String, Arrow>),
    /// None do.
    Never(Never),
}

/// Why a drawing cannot be completed: a weighing of the differences between paths
/// that cannot come to 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Never {
    /// The names along each two paths that have to be equal.
    pub paths: Vec<(Vec<String>, Vec<String>)>,
    /// For each of these pairs, a weight for every start and end. Whatever the missing
    /// arrows are, the sum of weight times (chance along the first path minus chance
    /// along the second) is at least `gap`.
    pub weights: Vec<Vec<Vec<Rational>>>,
    /// More than 0.
    pub gap: Rational,
}

/// A number that may depend on entries of the missing arrows: a constant, and how much
/// of each entry is added.
#[derive(Debug, Clone, Default)]
struct Sum {
    fixed: Rational,
    of: BTreeMap<usize, Rational>,
}

impl Sum {
    fn add(&mut self, a: &Sum, b: &Sum) -> Result<()> {
        if !a.of.is_empty() && !b.of.is_empty() {
            return Err(Error::Malformed(
                "a path goes through missing arrows twice, which is beyond linear equations".into(),
            ));
        }
        self.fixed += &a.fixed * &b.fixed;
        let (some, by) = if a.of.is_empty() { (b, a) } else { (a, b) };
        if by.fixed != rat_zero() {
            for (k, v) in &some.of {
                *self.of.entry(*k).or_default() += v * &by.fixed;
            }
        }
        Ok(())
    }
}

/// The entries of an arrow, row by row.
struct Table {
    wide: usize,
    cells: Vec<Sum>,
}

impl Table {
    fn then(&self, next: &Table) -> Result<Table> {
        let rows = self.cells.len() / self.wide;
        if rows.saturating_mul(next.wide) > MAX_ENTRIES {
            return Err(Error::Malformed("a path is too large to write out".into()));
        }
        let mut cells = vec![Sum::default(); rows * next.wide];
        for (i, row) in self.cells.chunks(self.wide).enumerate() {
            for (a, next_row) in row.iter().zip(next.cells.chunks(next.wide)) {
                if a.fixed == rat_zero() && a.of.is_empty() {
                    continue;
                }
                for (k, b) in next_row.iter().enumerate() {
                    cells[i * next.wide + k].add(a, b)?;
                }
            }
        }
        Ok(Table { wide: next.wide, cells })
    }
}

fn number(fixed: Rational) -> Sum {
    Sum { fixed, of: BTreeMap::new() }
}

impl Sketch {
    /// A drawing without anything in it.
    pub fn new() -> Self {
        Self::default()
    }

    /// The drawing with one more object. [`Sketch::arrow`] adds the ends of an arrow by
    /// itself, so this is only for the ends of missing ones.
    pub fn object(&self, name: &str, space: &Space) -> Result<Self> {
        let mut out = self.clone();
        out.place(name, space)?;
        Ok(out)
    }

    fn place(&mut self, name: &str, space: &Space) -> Result<usize> {
        if let Some(at) = self.objects.iter().position(|o| o.0 == name) {
            if self.objects[at].1 != *space {
                return Err(Error::Malformed(format!(
                    "`{name}` is {} already, not {}",
                    self.objects[at].1.name(),
                    space.name()
                )));
            }
            return Ok(at);
        }
        self.objects.push((name.into(), space.clone()));
        Ok(self.objects.len() - 1)
    }

    fn draw(&mut self, name: &str, from: usize, to: usize, kind: Kind) -> Result<()> {
        if self.edges.iter().any(|e| e.name == name) {
            return Err(Error::Malformed(format!("there is an arrow `{name}` already")));
        }
        self.edges.push(Edge { name: name.into(), from, to, kind });
        Ok(())
    }

    /// The drawing with one more arrow, between two objects.
    pub fn arrow(&self, name: &str, from: &str, to: &str, arrow: &Arrow) -> Result<Self> {
        let mut out = self.clone();
        let (from, to) = (out.place(from, arrow.source())?, out.place(to, arrow.target())?);
        out.draw(name, from, to, Kind::Known(arrow.clone()))?;
        Ok(out)
    }

    /// The drawing with an arrow that is not known, between two objects that are there.
    pub fn missing(&self, name: &str, from: &str, to: &str) -> Result<Self> {
        self.missing_beside(name, &Space::unit(), from, to)
    }

    /// The drawing with an unknown arrow that acts next to `keep`, whose value it does
    /// not see or change. So `from` is `keep` times what the arrow starts from, and `to`
    /// is `keep` times where it ends.
    pub fn missing_beside(&self, name: &str, keep: &Space, from: &str, to: &str) -> Result<Self> {
        let find = |name: &str| {
            let at = self.objects.iter().position(|o| o.0 == name);
            at.ok_or_else(|| Error::Malformed(format!("there is no object `{name}`")))
        };
        let (from, to) = (find(from)?, find(to)?);
        let rest = |at: usize| {
            let (name, whole) = &self.objects[at];
            let picks = |r: std::ops::Range<usize>| {
                Ok(Arrow::wires(whole, &r.collect::<Vec<_>>())?.target().clone())
            };
            if whole.factors() < keep.factors() || picks(0..keep.factors())? != *keep {
                return Err(Error::Malformed(format!("`{name}` does not begin with {}", keep.name())));
            }
            picks(keep.factors()..whole.factors())
        };
        let kind = Kind::Missing { keep: keep.size(), from: rest(from)?, to: rest(to)? };
        let mut out = self.clone();
        out.draw(name, from, to, kind)?;
        Ok(out)
    }

    /// Demand that two paths are equal, each given by the names of its arrows. An empty
    /// path stays where it is. Once this is used, only the paths given in this way have
    /// to be equal, and the drawing may contain cycles.
    pub fn equal(&self, left: &[&str], right: &[&str]) -> Result<Self> {
        let follow = |names: &[&str]| -> Result<Vec<usize>> {
            let find = |n: &&str| {
                let at = self.edges.iter().position(|e| e.name == **n);
                at.ok_or_else(|| Error::Malformed(format!("there is no arrow `{n}`")))
            };
            let path: Vec<usize> = names.iter().map(find).collect::<Result<_>>()?;
            if let Some(w) = path.windows(2).find(|w| self.edges[w[0]].to != self.edges[w[1]].from) {
                return Err(Error::Malformed(format!(
                    "`{}` does not start where `{}` ends",
                    self.edges[w[1]].name, self.edges[w[0]].name
                )));
            }
            Ok(path)
        };
        let (left, right) = (follow(left)?, follow(right)?);
        let ends = |p: &[usize]| Some((self.edges[*p.first()?].from, self.edges[*p.last()?].to));
        let fine = match (ends(&left), ends(&right)) {
            (Some(l), Some(r)) => l == r,
            (Some((a, b)), None) | (None, Some((a, b))) => a == b,
            (None, None) => false,
        };
        if !fine {
            return Err(Error::Malformed("the two paths do not have the same ends".into()));
        }
        let mut out = self.clone();
        out.equal.push((left, right));
        Ok(out)
    }

    /// The drawing with missing arrows filled in.
    pub fn with(&self, found: &BTreeMap<String, Arrow>) -> Result<Self> {
        let mut out = self.clone();
        for (name, arrow) in found {
            let edge = out.edges.iter_mut().find(|e| e.name == *name);
            let edge = edge.ok_or_else(|| Error::Malformed(format!("there is no arrow `{name}`")))?;
            let Kind::Missing { keep, from, to } = &edge.kind else {
                return Err(Error::Malformed(format!("`{name}` is not missing")));
            };
            if arrow.source() != from || arrow.target() != to {
                return Err(Error::Malformed(format!("`{name}` goes from {} to {}", from.name(), to.name())));
            }
            let arrow = if *keep == 1 {
                arrow.clone()
            } else {
                let whole = &out.objects[edge.from].1;
                let kept: Vec<usize> = (0..whole.factors() - from.factors()).collect();
                Arrow::identity(Arrow::wires(whole, &kept)?.target())?.beside(arrow)?
            };
            edge.kind = Kind::Known(arrow);
        }
        Ok(out)
    }

    /// The paths that have to be equal, two by two.
    fn demands(&self) -> Result<Vec<Pair>> {
        const PATHS: usize = 2_000;
        if !self.equal.is_empty() {
            return Ok(self.equal.clone());
        }
        // take away objects that no arrow leads to, until none are left
        let mut left: BTreeSet<usize> = (0..self.objects.len()).collect();
        while let Some(&free) =
            left.iter().find(|&&o| !self.edges.iter().any(|e| e.to == o && left.contains(&e.from)))
        {
            left.remove(&free);
        }
        if !left.is_empty() {
            return Err(Error::Malformed(
                "the arrows go round in a circle, so say which paths have to be equal".into(),
            ));
        }
        let mut found: BTreeMap<(usize, usize), Vec<Vec<usize>>> = BTreeMap::new();
        let mut open: Vec<Vec<usize>> = (0..self.edges.len()).rev().map(|e| vec![e]).collect();
        let mut count = 0;
        while let Some(path) = open.pop() {
            count += 1;
            if count > PATHS {
                return Err(Error::Malformed(format!("there are more than {PATHS} paths")));
            }
            let end = self.edges[path[path.len() - 1]].to;
            let next = (0..self.edges.len()).rev().filter(|&e| self.edges[e].from == end);
            open.extend(next.map(|e| [path.as_slice(), &[e]].concat()));
            found.entry((self.edges[path[0]].from, end)).or_default().push(path);
        }
        let pairs = found.into_values().flat_map(|mut paths| {
            let first = paths.remove(0);
            paths.into_iter().map(move |p| (first.clone(), p))
        });
        Ok(pairs.collect())
    }

    /// Where the entries of each missing arrow start among all unknowns, and how many
    /// there are in all.
    fn unknowns(&self) -> (BTreeMap<usize, usize>, usize) {
        let mut starts = BTreeMap::new();
        let mut total = 0;
        for (e, edge) in self.edges.iter().enumerate() {
            if let Kind::Missing { from, to, .. } = &edge.kind {
                starts.insert(e, total);
                total += from.size() * to.size();
            }
        }
        (starts, total)
    }

    fn table(&self, e: usize, starts: &BTreeMap<usize, usize>) -> Result<Table> {
        let edge = &self.edges[e];
        let (tall, wide) = (self.objects[edge.from].1.size(), self.objects[edge.to].1.size());
        let cells = match &edge.kind {
            Kind::Known(arrow) => arrow.kernel().rows().iter().flatten().cloned().map(number).collect(),
            Kind::Missing { to, .. } => {
                if tall.saturating_mul(wide) > MAX_ENTRIES {
                    return Err(Error::Malformed(format!("`{}` is too large to look for", edge.name)));
                }
                let n = to.size();
                let mut cells = vec![Sum::default(); tall * wide];
                let inner = tall / (wide / n);
                for (i, row) in cells.chunks_mut(wide).enumerate() {
                    let kept = i / inner;
                    for y in 0..n {
                        row[kept * n + y].of.insert(starts[&e] + i % inner * n + y, rat_one());
                    }
                }
                cells
            }
        };
        Ok(Table { wide, cells })
    }

    /// The entries along a path. An empty one stays at `at`.
    fn follow(&self, path: &[usize], at: usize, starts: &BTreeMap<usize, usize>) -> Result<Table> {
        let Some((&first, rest)) = path.split_first() else {
            let n = self.objects[at].1.size();
            let cells = (0..n * n).map(|i| number(rat_int((i / n == i % n) as i64))).collect();
            return Ok(Table { wide: n, cells });
        };
        rest.iter().try_fold(self.table(first, starts)?, |table, &e| table.then(&self.table(e, starts)?))
    }

    /// Both sides of a demand, and the objects at the ends.
    fn sides(&self, demand: &Pair, starts: &BTreeMap<usize, usize>) -> Result<(Table, Table, usize, usize)> {
        let (left, right) = demand;
        let some = if left.is_empty() { right } else { left };
        let (from, to) = (self.edges[some[0]].from, self.edges[some[some.len() - 1]].to);
        Ok((self.follow(left, from, starts)?, self.follow(right, from, starts)?, from, to))
    }

    fn names(&self, path: &[usize]) -> Vec<String> {
        path.iter().map(|&e| self.edges[e].name.clone()).collect()
    }

    /// Check that the drawing commutes. `None` means that it does. Otherwise this is
    /// where two paths differ most.
    pub fn check(&self) -> Result<Option<Mismatch>> {
        let (starts, _) = self.unknowns();
        if let Some(&e) = starts.keys().next() {
            return Err(Error::Malformed(format!("`{}` is missing; look for it with fill", self.edges[e].name)));
        }
        let mut worst: Option<Mismatch> = None;
        for demand in self.demands()? {
            let (left, right, from, to) = self.sides(&demand, &starts)?;
            for (i, (l, r)) in left.cells.iter().zip(&right.cells).enumerate() {
                let by = rat_abs(&(&l.fixed - &r.fixed));
                let known = worst.as_ref().map_or(rat_zero(), |w| rat_abs(&(&w.chances.0 - &w.chances.1)));
                if by > known {
                    worst = Some(Mismatch {
                        left: self.names(&demand.0),
                        right: self.names(&demand.1),
                        from: self.objects[from].1.label(i / left.wide),
                        to: self.objects[to].1.label(i % left.wide),
                        chances: (l.fixed.clone(), r.fixed.clone()),
                    });
                }
            }
        }
        Ok(worst)
    }

    /// Find the missing arrows that make the drawing commute, say whether there are
    /// others, or prove that there are none.
    ///
    /// Each path may go through missing arrows once. Then all demands are linear in
    /// their entries, and exact linear programming settles them.
    pub fn fill(&self) -> Result<Filled> {
        const LARGEST: usize = 400_000;
        let (starts, unknowns) = self.unknowns();
        if starts.is_empty() {
            return Err(Error::Malformed("no arrow is missing; use check".into()));
        }
        let demands = self.demands()?;
        // For each equation: what is added up, what it has to be, and its place among
        // the demands. First, every row of a missing arrow adds up to 1.
        let mut rows: Vec<(BTreeMap<usize, Rational>, Rational)> = vec![];
        for (e, start) in &starts {
            let Kind::Missing { from, to, .. } = &self.edges[*e].kind else { unreachable!("only missing ones") };
            let row = |i: usize| (0..to.size()).map(|y| (start + i * to.size() + y, rat_one())).collect();
            rows.extend((0..from.size()).map(|i| (row(i), rat_one())));
        }
        let sums = rows.len();
        let mut wides = vec![];
        for demand in &demands {
            let (left, right, ..) = self.sides(demand, &starts)?;
            wides.push((left.cells.len(), left.wide));
            for (mut l, r) in left.cells.into_iter().zip(right.cells) {
                for (k, v) in r.of {
                    *l.of.entry(k).or_default() -= v;
                }
                l.of.retain(|_, v| *v != rat_zero());
                rows.push((l.of, r.fixed - l.fixed));
            }
            if rows.len().saturating_mul(unknowns + rows.len()) > LARGEST {
                return Err(Error::Malformed("there are too many equations to solve exactly".into()));
            }
        }
        // the solver wants no negative number on the right
        let flipped: Vec<bool> = rows.iter().map(|r| r.1 < rat_zero()).collect();
        let sign = |i: usize, v: &Rational| if flipped[i] { -v } else { v.clone() };
        let a: Vec<Vec<Rational>> = rows
            .iter()
            .enumerate()
            .map(|(i, (of, _))| (0..unknowns).map(|k| of.get(&k).map_or(rat_zero(), |v| sign(i, v))).collect())
            .collect();
        let b: Vec<Rational> = rows.iter().enumerate().map(|(i, r)| sign(i, &r.1)).collect();

        let arrows = |x: &[Rational]| -> Result<BTreeMap<String, Arrow>> {
            let one = |(e, start): (&usize, &usize)| {
                let Kind::Missing { from, to, .. } = &self.edges[*e].kind else { unreachable!("only missing ones") };
                let part = &x[*start..start + from.size() * to.size()];
                let rows: Vec<Vec<Rational>> = part.chunks(to.size()).map(<[Rational]>::to_vec).collect();
                Ok((self.edges[*e].name.clone(), Arrow::new(from, to, &rows)?))
            };
            starts.iter().map(one).collect()
        };
        match minimise(a.clone(), &b, &vec![rat_zero(); unknowns]) {
            Solution::Best { x, .. } => {
                // The entries above 0 are settled by the equations if the others are 0.
                // So there is another solution exactly if some of those can be more.
                let more: Vec<Rational> = x.iter().map(|v| rat_int(-((*v == rat_zero()) as i64))).collect();
                let Solution::Best { x: other, .. } = minimise(a, &b, &more) else {
                    unreachable!("there is a solution")
                };
                let differs = other.iter().zip(&more).any(|(v, m)| *m != rat_zero() && *v > rat_zero());
                Ok(match differs {
                    true => Filled::Many(arrows(&x)?, arrows(&other)?),
                    false => Filled::Only(arrows(&x)?),
                })
            }
            Solution::Impossible { multipliers } => {
                let gap = multipliers.iter().zip(&b).map(|(m, b)| m * b).sum();
                let each: Vec<Rational> = multipliers.iter().enumerate().map(|(i, m)| -sign(i, m)).collect();
                let mut at = sums;
                let weights = wides.iter().map(|&(cells, wide)| {
                    at += cells;
                    each[at - cells..at].chunks(wide).map(<[Rational]>::to_vec).collect()
                });
                Ok(Filled::Never(Never {
                    weights: weights.collect(),
                    paths: demands.iter().map(|(l, r)| (self.names(l), self.names(r))).collect(),
                    gap,
                }))
            }
        }
    }

    /// The drawing as plain text, one arrow to a line.
    pub fn describe(&self) -> String {
        let line = |e: &Edge| {
            let missing = matches!(e.kind, Kind::Missing { .. });
            let (a, b) = if missing { ("- -", "- ->") } else { ("---", "--->") };
            format!("{} {a} {} {b} {}\n", self.objects[e.from].0, e.name, self.objects[e.to].0)
        };
        self.edges.iter().map(line).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng};
    use crate::{compare, sufficient, Comparison};
    use rand::Rng;

    fn s(name: &str, n: usize) -> Space {
        Space::numbered(name, n).unwrap()
    }

    /// Every way to send each point of one space to a point of another.
    fn functions(from: &Space, to: &Space) -> Vec<Arrow> {
        let n = to.size();
        (0..n.pow(from.size() as u32))
            .map(|code| {
                let row = |i: usize| (0..n).map(|y| rat_int((code / n.pow(i as u32) % n == y) as i64)).collect();
                Arrow::new(from, to, &(0..from.size()).map(row).collect::<Vec<_>>()).unwrap()
            })
            .collect()
    }

    /// What the weighing in a proof comes to, for a drawing that is complete.
    fn weigh(sketch: &Sketch, never: &Never) -> Rational {
        let (starts, _) = sketch.unknowns();
        let demands = sketch.demands().unwrap();
        assert_eq!(demands.len(), never.weights.len());
        let one = |(d, w): (&Pair, &Vec<Vec<Rational>>)| -> Rational {
            let (left, right, ..) = sketch.sides(d, &starts).unwrap();
            let both = left.cells.iter().zip(&right.cells);
            both.zip(w.iter().flatten()).map(|((l, r), w)| w * (&l.fixed - &r.fixed)).sum()
        };
        demands.iter().zip(&never.weights).map(one).sum()
    }

    /// Check an answer about a drawing with one missing arrow by its own evidence.
    fn checked(sketch: &Sketch, name: &str, from: &Space, to: &Space) -> &'static str {
        match sketch.fill().unwrap() {
            Filled::Only(found) => {
                assert_eq!(sketch.with(&found).unwrap().check().unwrap(), None);
                "only"
            }
            Filled::Many(one, other) => {
                assert_ne!(one, other);
                for found in [one, other] {
                    assert_eq!(sketch.with(&found).unwrap().check().unwrap(), None);
                }
                "many"
            }
            Filled::Never(never) => {
                assert!(never.gap > rat_zero());
                // the weighing is linear in the arrow, so functions are enough
                for f in functions(from, to) {
                    let full = sketch.with(&BTreeMap::from([(name.to_string(), f)])).unwrap();
                    assert!(weigh(&full, &never) >= never.gap);
                    assert!(full.check().unwrap().is_some());
                }
                "never"
            }
        }
    }

    #[test]
    fn a_square_commutes_exactly_when_its_sides_agree() {
        let g = &mut rng(60);
        for _ in 0..60 {
            let (a, b, c, d) = (s("a", 2), s("b", 3), s("c", 2), s("d", 3));
            let (f, h) = (random(g, &a, &b), random(g, &b, &d));
            let k = random(g, &a, &c);
            let l = random(g, &c, &d);
            let square = Sketch::new()
                .arrow("f", "A", "B", &f).unwrap()
                .arrow("h", "B", "D", &h).unwrap()
                .arrow("k", "A", "C", &k).unwrap()
                .arrow("l", "C", "D", &l).unwrap();
            let (one, two) = (f.then(&h).unwrap(), k.then(&l).unwrap());
            match square.check().unwrap() {
                None => assert_eq!(one, two),
                Some(m) => {
                    let (i, j) = (a.point(&m.from).unwrap(), d.point(&m.to).unwrap());
                    assert_eq!(m.chances, (one.at(i)[j].clone(), two.at(i)[j].clone()));
                    assert_eq!((m.left.join(" "), m.right.join(" ")), ("f h".into(), "k l".into()));
                    let gap = rat_abs(&(&m.chances.0 - &m.chances.1));
                    let all = (0..2).flat_map(|i| (0..3).map(move |j| (i, j)));
                    assert!(all.into_iter().all(|(i, j)| rat_abs(&(&one.at(i)[j] - &two.at(i)[j])) <= gap));
                }
            }
            // two triangles that share a side: three paths from A to D
            let both = square.arrow("across", "A", "D", &one).unwrap();
            assert_eq!(both.check().unwrap().is_none(), one == two);
        }
    }

    /// The two questions that the library could already answer, asked as drawings.
    #[test]
    fn comparison_and_sufficiency_are_missing_arrows() {
        let g = &mut rng(61);
        let mut seen: BTreeMap<&str, i32> = BTreeMap::new();
        for round in 0..120 {
            let (t, x, y) = (s("t", g.random_range(2..4)), s("x", g.random_range(2..4)), s("y", g.random_range(2..4)));
            let first = random(g, &t, &x);
            let second = match round % 2 {
                0 => first.then(&random(g, &x, &y)).unwrap(),
                _ => random(g, &t, &y),
            };
            let better = Sketch::new()
                .arrow("first", "truth", "X", &first).unwrap()
                .arrow("second", "truth", "Y", &second).unwrap()
                .missing("imitate", "X", "Y").unwrap();
            let answer = checked(&better, "imitate", &x, &y);
            let imitates = matches!(compare(&first, &second).unwrap(), Comparison::Imitates(_));
            assert_eq!(answer != "never", imitates);
            *seen.entry(answer).or_default() += 1;

            let statistic = &functions(&x, &y)[g.random_range(0..y.size())];
            let rebuild = Sketch::new()
                .arrow("model", "truth", "X", &first).unwrap()
                .arrow("statistic", "truth", "T", &first.then(statistic).unwrap()).unwrap()
                .missing("rebuild", "T", "X").unwrap();
            let answer = checked(&rebuild, "rebuild", &y, &x);
            let enough = matches!(sufficient(&first, statistic).unwrap(), Comparison::Imitates(_));
            assert_eq!(answer != "never", enough);
        }
        assert!(seen.len() == 3 && seen.values().all(|&n| n > 5), "{seen:?}");
    }

    /// Turning an arrow round is a missing arrow, too. It is the only one, unless some
    /// evidence cannot occur.
    #[test]
    fn bayes_is_a_missing_arrow() {
        let g = &mut rng(62);
        let (mut only, mut many) = (0, 0);
        for _ in 0..80 {
            let (h, e) = (s("h", g.random_range(2..4)), s("e", g.random_range(2..5)));
            let (prior, test) = (random(g, &Space::unit(), &h), random(g, &h, &e));
            let evidence = prior.then(&test).unwrap();
            // hypothesis and evidence together, with the evidence first
            let joint = prior.then(&Arrow::copy(&h).unwrap()).unwrap()
                .then(&test.beside(&Arrow::identity(&h).unwrap()).unwrap()).unwrap();
            let bayes = Sketch::new()
                .arrow("evidence", "1", "E", &evidence).unwrap()
                .arrow("copy", "E", "E x E", &Arrow::copy(&e).unwrap()).unwrap()
                .arrow("joint", "1", "E x H", &joint).unwrap()
                .missing_beside("given", &e, "E x E", "E x H").unwrap();
            let known = test.invert(&prior).unwrap();
            let found = match bayes.fill().unwrap() {
                Filled::Only(found) => {
                    assert!(known.impossible.is_empty());
                    assert_eq!(found["given"], known.arrow);
                    only += 1;
                    found
                }
                Filled::Many(found, other) => {
                    assert!(!known.impossible.is_empty());
                    for i in (0..e.size()).filter(|i| !known.impossible.contains(i)) {
                        assert_eq!(found["given"].at(i), known.arrow.at(i));
                        assert_eq!(other["given"].at(i), known.arrow.at(i));
                    }
                    many += 1;
                    other
                }
                Filled::Never(_) => panic!("it always exists"),
            };
            assert_eq!(bayes.with(&found).unwrap().check().unwrap(), None);
        }
        assert!(only > 10 && many > 5, "{only} only, {many} many");
    }

    /// "Only" means that no entry can be anything else, one entry at a time.
    #[test]
    fn only_really_means_only() {
        let g = &mut rng(63);
        let (mut only, mut many) = (0, 0);
        for _ in 0..80 {
            let (a, x, y) = (s("a", g.random_range(1..4)), s("x", g.random_range(2..4)), s("y", 2));
            let (f, k) = (random(g, &a, &x), random(g, &x, &y));
            let sketch = Sketch::new()
                .arrow("f", "A", "X", &f).unwrap()
                .arrow("fk", "A", "Y", &f.then(&k).unwrap()).unwrap()
                .missing("k", "X", "Y").unwrap();
            // the same equations, written out here
            let n = x.size() * 2;
            let mut rows: Vec<Vec<Rational>> =
                (0..x.size()).map(|i| (0..n).map(|v| rat_int((v / 2 == i) as i64)).collect()).collect();
            let mut b = vec![rat_one(); x.size()];
            for i in 0..a.size() {
                for j in 0..2 {
                    rows.push((0..n).map(|v| if v % 2 == j { f.at(i)[v / 2].clone() } else { rat_zero() }).collect());
                    b.push(f.then(&k).unwrap().at(i)[j].clone());
                }
            }
            let end = |v: usize, by: i64| {
                let cost: Vec<Rational> = (0..n).map(|w| rat_int(if w == v { by } else { 0 })).collect();
                let Solution::Best { x, .. } = minimise(rows.clone(), &b, &cost) else { panic!() };
                x[v].clone()
            };
            let fixed = (0..n).all(|v| end(v, 1) == end(v, -1));
            let answer = checked(&sketch, "k", &x, &y);
            assert_eq!(answer, if fixed { "only" } else { "many" });
            if fixed { only += 1 } else { many += 1 }
        }
        assert!(only > 10 && many > 10, "{only} only, {many} many");
    }

    /// An arrow can be undone exactly if it only shuffles, or spreads points apart.
    #[test]
    fn an_inverse_is_a_missing_arrow_in_a_circle() {
        let (a, b) = (s("a", 2), s("b", 3));
        let undo = |f: &Arrow| {
            let circle = Sketch::new().arrow("f", "A", "B", f).unwrap().missing("undo", "B", "A").unwrap();
            assert!(circle.fill().unwrap_err().to_string().contains("circle"));
            checked(&circle.equal(&["f", "undo"], &[]).unwrap(), "undo", f.target(), f.source())
        };
        let spread = |p: Rational| Arrow::new(&a, &b, &[vec![p.clone(), rat_one() - p, rat_zero()], vec![rat_zero(), rat_zero(), rat_one()]]).unwrap();
        assert_eq!(undo(&spread(r(1, 3))), "only");
        assert_eq!(undo(&spread(rat_one())), "many"); // the middle point never comes up
        let blur = Arrow::new(&a, &a, &[vec![r(9, 10), r(1, 10)], vec![rat_zero(), rat_one()]]).unwrap();
        assert_eq!(undo(&blur), "never");
    }

    #[test]
    fn several_arrows_can_be_missing_if_no_path_has_two() {
        let g = &mut rng(64);
        let (a, x, y) = (s("a", 2), s("x", 2), s("y", 2));
        let (f, h) = (random(g, &a, &x), random(g, &a, &y));
        let drawn = Sketch::new().arrow("f", "A", "X", &f).unwrap().arrow("h", "A", "Y", &h).unwrap()
            .object("Z", &s("z", 3)).unwrap()
            .missing("p", "X", "Z").unwrap()
            .missing("q", "Y", "Z").unwrap();
        // sending everything to one point always works
        let Filled::Many(one, _) = drawn.fill().unwrap() else { panic!() };
        assert_eq!(one.len(), 2);
        assert_eq!(drawn.with(&one).unwrap().check().unwrap(), None);
        let chain = Sketch::new().arrow("h", "A", "Y", &h).unwrap().object("X", &x).unwrap()
            .missing("p", "A", "X").unwrap().missing("q", "X", "Y").unwrap();
        assert!(chain.fill().unwrap_err().to_string().contains("twice"));
    }

    #[test]
    fn it_refuses_drawings_that_do_not_fit() {
        let g = &mut rng(65);
        let (a, b) = (s("a", 2), s("b", 3));
        let f = random(g, &a, &b);
        let one = Sketch::new().arrow("f", "A", "B", &f).unwrap();
        assert!(one.arrow("f", "A", "B", &f).is_err() && one.arrow("g", "B", "A", &f).is_err());
        assert!(one.missing("g", "A", "C").is_err() && one.object("A", &b).is_err());
        assert!(one.missing_beside("g", &b, "A", "B").is_err());
        assert!(one.equal(&["f"], &[]).is_err() && one.equal(&[], &[]).is_err() && one.equal(&["f", "f"], &["f"]).is_err());
        assert!(one.fill().is_err());
        assert_eq!(one.check().unwrap(), None); // a single arrow has nothing to agree with
        let gap = one.missing("g", "A", "B").unwrap();
        assert!(gap.check().is_err());
        assert!(gap.with(&BTreeMap::from([("f".into(), f.clone())])).is_err());
        assert!(gap.with(&BTreeMap::from([("g".into(), Arrow::identity(&a).unwrap())])).is_err());
        assert_eq!(gap.fill().unwrap(), Filled::Only(BTreeMap::from([("g".into(), f)])));
        assert_eq!(gap.describe(), "A --- f ---> B\nA - - g - -> B\n");
    }
}
