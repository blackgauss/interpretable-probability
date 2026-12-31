//! Exact symmetries of finite relations.
//!
//! A [`Relation`] has points with colors, and colors on ordered pairs of points. A
//! [`Permutation`] is a symmetry of it if it keeps every color. This crate finds such
//! permutations ([`solver`]) and turns them into maps that forget only what may be forgotten
//! ([`quotient`]).
//!
//! # Conventions
//!
//! - A permutation `p` sends `i` to `p[i]`.
//! - `p.compose(&q)` is `q` first, then `p`: it sends `i` to `p[q[i]]`.
//! - Acting on a point `x` moves the value at place `i` to place `p[i]`, so `(p.x)[p[i]] = x[i]`.
//!   Then `p.compose(&q)` acts like `q` followed by `p`.
//! - A relation is preserved if `color(p[i], p[j]) = color(i, j)` for all ordered pairs, loops and
//!   absent edges included, and every point keeps its color.
//! - Blocks of a [`Partition`] are numbered in the order in which they first appear.
//!
//! # What a result means
//!
//! Every generator in a [`SearchResult`] was checked against the relation. Its orbits are always
//! orbits of real symmetries. Only [`Status::Complete`] says that there are no others.
//!
//! ```rust
//! use iprob_symmetry::{Permutation, PermutationGroup, Relation};
//! // four places in a ring, each pointing to the next
//! let ring = Relation::new(&[0; 4], (0..4).map(|i| (i, (i + 1) % 4, "next")))?;
//! let turn = Permutation::from_cycles(4, &[&[0, 1, 2, 3]])?;
//! let swap = Permutation::from_cycles(4, &[&[0, 1]])?;
//! assert!(ring.check(&turn).is_ok());
//! assert!(ring.check(&swap).is_err());
//! assert_eq!(turn.apply(&["a", "b", "c", "d"])?, ["d", "a", "b", "c"]);
//! assert_eq!(PermutationGroup::new(4, vec![turn])?.orbits().blocks(), 1);
//! # Ok::<(), iprob_symmetry::Error>(())
//! ```

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

pub mod quotient;
pub mod solver;

pub use solver::automorphisms;

pub type Result<T> = std::result::Result<T, Error>;

/// Why something was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not every place is hit exactly once. Holds the first image that repeats or is too large.
    NotAPermutation(usize),
    SizeMismatch { got: usize, want: usize },
    /// A point that does not exist.
    NoSuchPoint { point: usize, points: usize },
    /// A color was given twice for one ordered pair.
    EdgeTwice(usize, usize),
    /// The permutation is not a symmetry, and this is where it fails.
    NotPreserved(Violation),
    /// The parts of a result contradict each other.
    Inconsistent(&'static str),
    /// This is not something the crate can do. Never a claim that it cannot be done.
    Unsupported(&'static str),
}

/// Where a permutation breaks a relation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// The point goes to one of another color.
    Point(usize),
    /// The ordered pair goes to one of another color, or to one without an edge.
    Pair(usize, usize),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Self::NotAPermutation(i) => write!(f, "not a permutation: {i} is there twice or too large"),
            Self::SizeMismatch { got, want } => write!(f, "got {got} entries, not {want}"),
            Self::NoSuchPoint { point, points } => write!(f, "there is no point {point} among {points}"),
            Self::EdgeTwice(i, j) => write!(f, "the edge from {i} to {j} is there twice"),
            Self::NotPreserved(Violation::Point(i)) => write!(f, "not a symmetry: point {i} changes color"),
            Self::NotPreserved(Violation::Pair(i, j)) => write!(f, "not a symmetry: the pair ({i}, {j}) changes color"),
            Self::Inconsistent(what) => write!(f, "inconsistent: {what}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

fn same_size(got: usize, want: usize) -> Result<()> {
    if got == want { Ok(()) } else { Err(Error::SizeMismatch { got, want }) }
}

/// A way to rearrange the places `0..degree`. Can only be made from a valid list of images.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Permutation(Vec<usize>);

impl Permutation {
    /// The permutation that sends `i` to `images[i]`.
    pub fn new(images: Vec<usize>) -> Result<Self> {
        let mut hit = vec![false; images.len()];
        for &i in &images {
            if i >= hit.len() || std::mem::replace(&mut hit[i], true) {
                return Err(Error::NotAPermutation(i));
            }
        }
        Ok(Self(images))
    }

    pub fn identity(degree: usize) -> Self {
        Self((0..degree).collect())
    }

    /// Each cycle sends every place in it to the next one, and the last to the first. The cycles
    /// must not share a place.
    pub fn from_cycles(degree: usize, cycles: &[&[usize]]) -> Result<Self> {
        let mut images: Vec<usize> = (0..degree).collect();
        let mut used = vec![false; degree];
        for cycle in cycles {
            for (k, &i) in cycle.iter().enumerate() {
                if i >= degree {
                    return Err(Error::NoSuchPoint { point: i, points: degree });
                }
                if std::mem::replace(&mut used[i], true) {
                    return Err(Error::NotAPermutation(i));
                }
                images[i] = cycle[(k + 1) % cycle.len()];
            }
        }
        Self::new(images)
    }

    pub fn degree(&self) -> usize {
        self.0.len()
    }

    /// Where `i` goes. Panics if there is no such place.
    pub fn image(&self, i: usize) -> usize {
        self.0[i]
    }

    pub fn images(&self) -> &[usize] {
        &self.0
    }

    pub fn is_identity(&self) -> bool {
        self.0.iter().enumerate().all(|(i, &j)| i == j)
    }

    pub fn inverse(&self) -> Self {
        let mut back = vec![0; self.0.len()];
        self.0.iter().enumerate().for_each(|(i, &j)| back[j] = i);
        Self(back)
    }

    /// `first`, then this.
    pub fn compose(&self, first: &Self) -> Result<Self> {
        same_size(first.degree(), self.degree())?;
        Ok(Self(first.0.iter().map(|&i| self.0[i]).collect()))
    }

    /// Move the value at place `i` to place `self[i]`.
    pub fn apply<T: Clone>(&self, x: &[T]) -> Result<Vec<T>> {
        same_size(x.len(), self.degree())?;
        Ok(self.inverse().0.into_iter().map(|i| x[i].clone()).collect())
    }
}

/// Points in groups that do not overlap. As a map it sends each point to the number of its block.
/// Blocks are numbered as they first appear, so two of these are equal exactly if the groups are.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Partition {
    ids: Vec<usize>,
    blocks: usize,
}

impl Partition {
    /// Points with the same key are together.
    pub fn by<K: Ord>(points: usize, key: impl FnMut(usize) -> K) -> Self {
        let mut names = BTreeMap::new();
        let ids = (0..points)
            .map(key)
            .map(|k| {
                let next = names.len();
                *names.entry(k).or_insert(next)
            })
            .collect();
        Self { ids, blocks: names.len() }
    }

    /// The finest partition in which both points of each pair are together.
    pub fn joining(points: usize, pairs: impl IntoIterator<Item = (usize, usize)>) -> Result<Self> {
        Self::joining_with(points, pairs, |_, _, _| {})
    }

    /// As in [Self::joining], visiting each successful join in input order.
    /// The callback gets the zero-based edge position and the representatives
    /// (smallest member) of the two blocks immediately before joining them.
    /// These edges alone suffice to reproduce the same partition at each prefix.
    pub fn joining_with(
        points: usize,
        pairs: impl IntoIterator<Item = (usize, usize)>,
        mut visit: impl FnMut(usize, usize, usize),
    ) -> Result<Self> {
        let mut up: Vec<usize> = (0..points).collect();
        for (index, (i, j)) in pairs.into_iter().enumerate() {
            if let Some(&point) = [i, j].iter().find(|&&i| i >= points) {
                return Err(Error::NoSuchPoint { point, points });
            }
            let (a, b) = (top(&mut up, i), top(&mut up, j));
            if a != b {
                visit(index, a, b);
                up[a.max(b)] = a.min(b);
            }
        }
        Ok(Self::by(points, |i| top(&mut up, i)))
    }

    /// The block of each point.
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// How many points there are.
    pub fn points(&self) -> usize {
        self.ids.len()
    }

    /// How many blocks there are.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// The points of each block, in order.
    pub fn members(&self) -> Vec<Vec<usize>> {
        let mut out = vec![vec![]; self.blocks];
        self.ids.iter().enumerate().for_each(|(i, &b)| out[b].push(i));
        out
    }

    /// Whether every block of this lies inside a block of `other`. A partition refines itself.
    pub fn refines(&self, other: &Self) -> Result<bool> {
        same_size(other.points(), self.points())?;
        let mut first = vec![None; self.blocks];
        Ok(self.ids.iter().zip(&other.ids).all(|(&mine, &theirs)| *first[mine].get_or_insert(theirs) == theirs))
    }
}

fn top(up: &mut [usize], mut i: usize) -> usize {
    while up[i] != i {
        up[i] = up[up[i]];
        i = up[i];
    }
    i
}

/// All that can be made from some permutations by composing them. Only the generators are stored.
/// (Named so as not to be confused with `iprob::Group`.)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PermutationGroup {
    degree: usize,
    generators: Vec<Permutation>,
}

impl PermutationGroup {
    /// Leaves out the identity and repeats.
    pub fn new(degree: usize, generators: Vec<Permutation>) -> Result<Self> {
        let mut kept: Vec<Permutation> = vec![];
        for p in generators {
            same_size(p.degree(), degree)?;
            if !p.is_identity() && !kept.contains(&p) {
                kept.push(p);
            }
        }
        Ok(Self { degree, generators: kept })
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn generators(&self) -> &[Permutation] {
        &self.generators
    }

    /// Which places can be sent to which. The elements of the group are not listed: two places
    /// are in one orbit exactly if generators connect them, because the inverse of a permutation
    /// is one of its powers.
    pub fn orbits(&self) -> Partition {
        let pairs = self.generators.iter().flat_map(|p| p.images().iter().copied().enumerate());
        Partition::joining(self.degree, pairs).expect("the images are places")
    }

    /// The orbits on another set of `points` that the group acts on, where `act(p, x)` is the
    /// point that `p` sends `x` to. For rows of values these are not decided by the orbits on
    /// the places. This refuses an `act` that does not permute the points under a generator. It
    /// does not check that `act` respects composition: that is up to the caller.
    pub fn orbits_on(&self, points: usize, act: impl Fn(&Permutation, usize) -> usize) -> Result<Partition> {
        let mut pairs = vec![];
        for p in &self.generators {
            let images = Permutation::new((0..points).map(|x| act(p, x)).collect())?;
            pairs.extend(images.images().iter().copied().enumerate());
        }
        Partition::joining(points, pairs)
    }
}

/// Which places of an axis may change places at all.
#[derive(Clone, Copy, Debug)]
pub enum Axis<'a> {
    /// None. This is right for named inputs and outputs.
    Fixed,
    /// Any.
    Free,
    /// Only those with the same label.
    Within(&'a [usize]),
}

impl Axis<'_> {
    fn labels(&self, size: usize) -> Result<Vec<usize>> {
        match self {
            Axis::Fixed => Ok((0..size).collect()),
            Axis::Free => Ok(vec![0; size]),
            Axis::Within(labels) => same_size(labels.len(), size).map(|()| labels.to_vec()),
        }
    }
}

/// How the rows and columns of a table may be exchanged.
#[derive(Clone, Copy, Debug)]
pub enum Moves<'a> {
    /// A row and the column with the same number are one state, and move together. This is right
    /// for the transitions of a chain.
    States(Axis<'a>),
    /// Rows and columns are different things, and move on their own.
    Separate { rows: Axis<'a>, columns: Axis<'a> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Graph,
    States,
    /// Rows are the points `0..rows`, and the columns come after them.
    Separate { rows: usize },
}

/// Points with colors, and colors on some ordered pairs of points. A pair without an edge is not
/// the same as one with any color, zero included.
///
/// Colors are compared by equality alone. The values need a total order, so floats cannot be
/// used: give exact numbers.
#[derive(Clone, Debug)]
pub struct Relation {
    points: Vec<u32>,
    /// For each point, where its edges go and their colors, in order of the other end.
    from: Vec<Vec<(usize, u32)>>,
    /// The same edges by where they end.
    into: Vec<Vec<(usize, u32)>>,
    shape: Shape,
}

impl Relation {
    /// One value for each point, and `(from, to, value)` for each edge. A loop is an edge from a
    /// point to itself. An undirected edge has to be given in both directions.
    pub fn new<V: Ord, E: Ord>(points: &[V], edges: impl IntoIterator<Item = (usize, usize, E)>) -> Result<Self> {
        Self::shaped(points, edges.into_iter().collect(), Shape::Graph)
    }

    /// A table of values, such as the weights of a layer or the transitions of a chain. With
    /// [`Moves::Separate`] the points are the rows and then the columns, and
    /// [`Relation::split`] takes a permutation of them apart.
    ///
    /// The table of a function of several bits also fits: rows are the possible inputs, `Within`
    /// their outputs, columns are the bits, and the values are the bits. What the columns do is
    /// then a symmetry of the function.
    pub fn table<V: Ord>(rows: &[Vec<V>], moves: &Moves) -> Result<Self> {
        let columns = rows.first().map_or(0, Vec::len);
        rows.iter().try_for_each(|row| same_size(row.len(), columns))?;
        let cells = |shift: usize| rows.iter().enumerate().flat_map(move |(i, row)| row.iter().enumerate().map(move |(j, v)| (i, shift + j, v))).collect();
        match moves {
            Moves::States(axis) => {
                same_size(columns, rows.len())?;
                Self::shaped(&axis.labels(columns)?, cells(0), Shape::States)
            }
            Moves::Separate { rows: up, columns: across } => {
                let up = up.labels(rows.len())?.into_iter().map(|label| (0, label));
                let across = across.labels(columns)?.into_iter().map(|label| (1, label));
                Self::shaped(&up.chain(across).collect::<Vec<_>>(), cells(rows.len()), Shape::Separate { rows: rows.len() })
            }
        }
    }

    fn shaped<V: Ord, E: Ord>(points: &[V], edges: Vec<(usize, usize, E)>, shape: Shape) -> Result<Self> {
        let n = points.len();
        let mut from = vec![vec![]; n];
        let mut into = vec![vec![]; n];
        for (i, j, _) in &edges {
            if let Some(&point) = [*i, *j].iter().find(|&&i| i >= n) {
                return Err(Error::NoSuchPoint { point, points: n });
            }
        }
        let colors = number(edges.iter().map(|(_, _, value)| value));
        for ((i, j, _), color) in edges.iter().zip(colors) {
            from[*i].push((*j, color));
            into[*j].push((*i, color));
        }
        from.iter_mut().chain(&mut into).for_each(|ends| ends.sort_unstable());
        for (i, ends) in from.iter().enumerate() {
            if let Some(pair) = ends.windows(2).find(|pair| pair[0].0 == pair[1].0) {
                return Err(Error::EdgeTwice(i, pair[0].0));
            }
        }
        Ok(Self { points: number(points.iter()), from, into, shape })
    }

    /// How many points there are.
    pub fn degree(&self) -> usize {
        self.points.len()
    }

    /// The color of a point. Colors are numbered in the order of the values.
    pub fn point(&self, i: usize) -> u32 {
        self.points[i]
    }

    /// The color of an ordered pair, or nothing if there is no edge.
    pub fn color(&self, i: usize, j: usize) -> Option<u32> {
        let ends = &self.from[i];
        ends.binary_search_by_key(&j, |&(j, _)| j).ok().map(|k| ends[k].1)
    }

    /// Where the edges of `i` go, with their colors.
    pub fn from(&self, i: usize) -> &[(usize, u32)] {
        &self.from[i]
    }

    /// Where the edges to `j` come from, with their colors.
    pub fn into(&self, j: usize) -> &[(usize, u32)] {
        &self.into[j]
    }

    /// Whether the permutation keeps every color. If not, the error says where it fails.
    ///
    /// It is enough to look at pairs with an edge. If each of them goes to an edge, then all edges
    /// are taken, because different pairs go to different pairs. So no other pair goes to one. A
    /// pair whose two points stay goes to itself.
    pub fn check(&self, p: &Permutation) -> Result<()> {
        same_size(p.degree(), self.degree())?;
        for i in 0..self.degree() {
            if self.points[p.image(i)] != self.points[i] {
                return Err(Error::NotPreserved(Violation::Point(i)));
            }
            for &(j, color) in &self.from[i] {
                if p.image(i) == i && p.image(j) == j {
                    continue;
                }
                if self.color(p.image(i), p.image(j)) != Some(color) {
                    return Err(Error::NotPreserved(Violation::Pair(i, j)));
                }
            }
        }
        Ok(())
    }

    /// What a symmetry of a table does to its rows and to its columns, each numbered from 0.
    pub fn split(&self, p: &Permutation) -> Result<(Permutation, Permutation)> {
        same_size(p.degree(), self.degree())?;
        match self.shape {
            Shape::Graph => Err(Error::Unsupported("this relation was not made from a table")),
            Shape::States => Ok((p.clone(), p.clone())),
            Shape::Separate { rows } => {
                let (up, across) = p.images().split_at(rows);
                if up.iter().any(|&i| i >= rows) {
                    return Err(Error::Inconsistent("a row goes to a column"));
                }
                Ok((Permutation::new(up.to_vec())?, Permutation::new(across.iter().map(|j| j - rows).collect())?))
            }
        }
    }
}

/// Number the values in their own order. Equal values get the same number.
fn number<'a, T: Ord + 'a>(values: impl Iterator<Item = &'a T> + Clone) -> Vec<u32> {
    let mut names: BTreeMap<&T, u32> = values.clone().map(|v| (v, 0)).collect();
    names.values_mut().zip(0..).for_each(|(name, k)| *name = k);
    values.map(|v| names[v]).collect()
}

/// How long a search may go on. Both limits hold at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// How many nodes of the search tree may be visited.
    pub nodes: u64,
    pub time: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self { nodes: 1_000_000, time: Duration::from_secs(10) }
    }
}

/// Which limit was reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    Nodes,
    Time,
}

/// Whether the search got to its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Every case was covered, or left out for a proved reason. The generators make all symmetries.
    Complete,
    /// Stopped early. The generators are symmetries, but there may be more.
    BudgetExhausted(Limit),
}

/// What a search for symmetries found. Can only be made by [`SearchResult::checked`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResult {
    group: PermutationGroup,
    orbits: Partition,
    unresolved: Vec<Vec<usize>>,
    nodes: u64,
    status: Status,
}

impl SearchResult {
    /// Checks every generator against the relation, and works out the orbits.
    ///
    /// `cells` are groups of points that no symmetry can leave, as found by refining colors. A
    /// cell can still be larger than an orbit. `status` is the claim of the caller: only say
    /// [`Status::Complete`] after covering every case.
    pub fn checked(relation: &Relation, generators: Vec<Permutation>, cells: &Partition, nodes: u64, status: Status) -> Result<Self> {
        same_size(cells.points(), relation.degree())?;
        generators.iter().try_for_each(|p| relation.check(p))?;
        let group = PermutationGroup::new(relation.degree(), generators)?;
        let orbits = group.orbits();
        if !orbits.refines(cells)? {
            return Err(Error::Inconsistent("a symmetry leaves a cell"));
        }
        let more = |cell: &Vec<usize>| cell.iter().any(|&i| orbits.ids()[i] != orbits.ids()[cell[0]]);
        let unresolved = if status == Status::Complete { vec![] } else { cells.members().into_iter().filter(more).collect() };
        Ok(Self { group, orbits, unresolved, nodes, status })
    }

    /// The symmetries found, each of them checked.
    pub fn group(&self) -> &PermutationGroup {
        &self.group
    }

    /// The orbits of the symmetries found. Without [`Status::Complete`] the true ones may be larger.
    pub fn orbits(&self) -> &Partition {
        &self.orbits
    }

    /// Cells that hold several of these orbits, where it is not known whether a further symmetry
    /// connects them. Empty if the search is complete. If it is empty after a stopped search, the
    /// orbits are still the true ones, as no symmetry leaves a cell, but symmetries can be missing.
    pub fn unresolved(&self) -> &[Vec<usize>] {
        &self.unresolved
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    pub fn status(&self) -> Status {
        self.status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(images: &[usize]) -> Permutation {
        Permutation::new(images.to_vec()).unwrap()
    }

    /// All permutations of a few places.
    fn all(n: usize) -> Vec<Permutation> {
        let mut out = vec![vec![]];
        for k in 0..n {
            out = out.iter().flat_map(|start: &Vec<usize>| (0..=k).map(move |at| [&start[..at], &[k], &start[at..]].concat())).collect();
        }
        out.into_iter().map(|images| Permutation::new(images).unwrap()).collect()
    }

    #[test]
    fn only_permutations_are_accepted() {
        assert_eq!(Permutation::new(vec![0, 2, 2]), Err(Error::NotAPermutation(2)));
        assert_eq!(Permutation::new(vec![0, 3, 1]), Err(Error::NotAPermutation(3)));
        assert_eq!(Permutation::from_cycles(4, &[&[0, 1], &[1, 2]]), Err(Error::NotAPermutation(1)));
        assert_eq!(Permutation::from_cycles(2, &[&[0, 2]]), Err(Error::NoSuchPoint { point: 2, points: 2 }));
        assert!(Permutation::new(vec![]).unwrap().is_identity());
        assert_eq!(p(&[1, 0]).compose(&Permutation::identity(3)), Err(Error::SizeMismatch { got: 3, want: 2 }));
        assert_eq!(p(&[1, 0]).apply(&[1, 2, 3]), Err(Error::SizeMismatch { got: 3, want: 2 }));
    }

    #[test]
    fn the_conventions_hold_for_all_pairs_of_four_places() {
        let every = all(4);
        assert_eq!(every.len(), 24);
        let x = ["a", "b", "c", "d"];
        for a in &every {
            let moved = a.apply(&x).unwrap();
            assert!((0..4).all(|i| moved[a.image(i)] == x[i]));
            assert!(a.compose(&a.inverse()).unwrap().is_identity() && a.inverse().compose(a).unwrap().is_identity());
            for b in &every {
                let both = a.compose(b).unwrap();
                assert!((0..4).all(|i| both.image(i) == a.image(b.image(i))));
                assert_eq!(both.apply(&x).unwrap(), a.apply(&b.apply(&x).unwrap()).unwrap());
            }
        }
        // One where the order matters, by hand: 0 goes to 1 and then to 2.
        let (turn, swap) = (p(&[1, 2, 0]), p(&[1, 0, 2]));
        assert_eq!(turn.compose(&swap).unwrap(), p(&[2, 1, 0]));
        assert_eq!(swap.compose(&turn).unwrap(), p(&[0, 2, 1]));
        assert_eq!(turn.apply(&[7, 8, 9]).unwrap(), [9, 7, 8]);
    }

    #[test]
    fn orbits_need_no_list_of_elements() {
        // The full group on 40 places has more elements than could be listed.
        let turn = p(&(0..40).map(|i| (i + 1) % 40).collect::<Vec<_>>());
        let swap = Permutation::from_cycles(40, &[&[0, 1]]).unwrap();
        assert_eq!(PermutationGroup::new(40, vec![turn, swap.clone()]).unwrap().orbits().blocks(), 1);
        let some = PermutationGroup::new(5, vec![p(&[0, 3, 2, 1, 4]), p(&[0, 1, 2, 4, 3]), Permutation::identity(5)]).unwrap();
        assert_eq!(some.generators().len(), 2);
        assert_eq!(some.orbits().members(), [vec![0], vec![1, 3, 4], vec![2]]);
        assert_eq!(some.orbits().ids(), [0, 1, 2, 1, 1]);
        assert_eq!(PermutationGroup::new(3, vec![]).unwrap().orbits().blocks(), 3);
        assert!(PermutationGroup::new(3, vec![swap]).is_err());
    }

    #[test]
    fn orbits_of_rows_are_not_decided_by_orbits_of_places() {
        let turn = PermutationGroup::new(4, vec![p(&[1, 2, 3, 0])]).unwrap();
        assert_eq!(turn.orbits().blocks(), 1);
        let bits = |x: usize| [x >> 3 & 1, x >> 2 & 1, x >> 1 & 1, x & 1];
        let act = |p: &Permutation, x: usize| p.apply(&bits(x)).unwrap().iter().fold(0, |n, bit| 2 * n + bit);
        let orbits = turn.orbits_on(16, act).unwrap();
        // 0000, 1111, one on, three on, two neighbours and two opposite ones.
        assert_eq!(orbits.blocks(), 6);
        assert_ne!(orbits.ids()[0b1100], orbits.ids()[0b1010]);
        assert_eq!(orbits.ids()[0b1100], orbits.ids()[0b1001]);
        assert_eq!(turn.orbits_on(16, |_, _| 0), Err(Error::NotAPermutation(0)));
    }

    #[test]
    fn partitions_are_compared_by_their_groups() {
        assert_eq!(Partition::by(4, |i| ["b", "a", "b", "c"][i]), Partition::by(4, |i| [5, 9, 5, 1][i]));
        let (fine, coarse) = (Partition::by(4, |i| i / 2), Partition::by(4, |_| ()));
        assert!(fine.refines(&coarse).unwrap() && !coarse.refines(&fine).unwrap() && fine.refines(&fine).unwrap());
        assert!(!fine.refines(&Partition::by(4, |i| i % 2)).unwrap());
        assert!(fine.refines(&Partition::by(3, |i| i)).is_err());
        assert!(Partition::joining(2, [(0, 2)]).is_err());
        assert_eq!(Partition::joining(5, [(3, 4), (4, 1)]).unwrap().ids(), [0, 1, 2, 1, 1]);
    }

    #[test]
    fn loops_directions_and_absent_edges_count() {
        let swap = p(&[1, 0]);
        let holds = |edges: &[(usize, usize, i32)]| Relation::new(&[0, 0], edges.to_vec()).unwrap().check(&swap).is_ok();
        assert!(holds(&[]) && holds(&[(0, 1, 5), (1, 0, 5)]) && holds(&[(0, 0, 1), (1, 1, 1)]));
        assert!(!holds(&[(0, 1, 5)]) && !holds(&[(0, 1, 5), (1, 0, 6)]) && !holds(&[(0, 0, 1)]) && !holds(&[(0, 0, 1), (1, 1, 2)]));
        // An edge with the value zero is not the same as no edge.
        assert!(!holds(&[(0, 0, 0)]));
        assert_eq!(Relation::new(&[0, 1], [(0, 1, 0)]).unwrap().check(&swap), Err(Error::NotPreserved(Violation::Point(0))));
        assert_eq!(Relation::new(&[0, 0], [(0, 1, 0)]).unwrap().check(&swap), Err(Error::NotPreserved(Violation::Pair(0, 1))));
        assert!(matches!(Relation::new(&[0, 0], [(0, 1, 0), (0, 1, 0)]), Err(Error::EdgeTwice(0, 1))));
        assert!(matches!(Relation::new(&[0, 0], [(0, 2, 0)]), Err(Error::NoSuchPoint { point: 2, points: 2 })));
    }

    #[test]
    fn the_check_agrees_with_all_ordered_pairs() {
        // Every relation on three points with no edge or one of two colors on each pair.
        let every = all(3);
        for code in 0..3usize.pow(9) {
            let value = |i: usize, j: usize| code / 3usize.pow((3 * i + j) as u32) % 3;
            let pairs = (0..9).map(|k| (k / 3, k % 3));
            let relation = Relation::new(&[0; 3], pairs.clone().filter(|&(i, j)| value(i, j) > 0).map(|(i, j)| (i, j, value(i, j)))).unwrap();
            for q in &every {
                let direct = pairs.clone().all(|(i, j)| value(q.image(i), q.image(j)) == value(i, j));
                assert_eq!(relation.check(q).is_ok(), direct);
            }
        }
    }

    #[test]
    fn tables_move_only_as_allowed() {
        let rows = vec![vec![1, 2], vec![2, 1]];
        let free = Moves::Separate { rows: Axis::Free, columns: Axis::Free };
        let table = Relation::table(&rows, &free).unwrap();
        let both = p(&[1, 0, 3, 2]);
        assert!(table.check(&both).is_ok() && table.check(&p(&[1, 0, 2, 3])).is_err());
        assert!(table.check(&p(&[2, 3, 0, 1])).is_err(), "a row is not a column");
        assert_eq!(table.split(&both).unwrap(), (p(&[1, 0]), p(&[1, 0])));
        for moves in [Moves::Separate { rows: Axis::Free, columns: Axis::Fixed }, Moves::Separate { rows: Axis::Within(&[0, 1]), columns: Axis::Free }] {
            assert!(Relation::table(&rows, &moves).unwrap().check(&both).is_err());
        }
        // The rows of this one can be exchanged on their own, but not as states of a chain.
        let same = vec![vec![1, 2], vec![1, 2]];
        assert!(Relation::table(&same, &free).unwrap().check(&p(&[1, 0, 2, 3])).is_ok());
        assert!(Relation::table(&same, &Moves::States(Axis::Free)).unwrap().check(&p(&[1, 0])).is_err());
        assert!(Relation::table(&rows, &Moves::States(Axis::Free)).unwrap().check(&p(&[1, 0])).is_ok());
        assert!(Relation::table(&rows, &Moves::States(Axis::Fixed)).unwrap().check(&p(&[1, 0])).is_err());
        assert!(Relation::table(&[vec![1, 2]], &Moves::States(Axis::Free)).is_err());
        assert!(Relation::table(&[vec![1, 2], vec![1]], &free).is_err());
    }

    #[test]
    fn a_function_of_bits_fits_in_a_table() {
        // (a and b) or c: a and b can be exchanged, a and c cannot.
        let bits: Vec<Vec<usize>> = (0..8).map(|x| vec![x >> 2 & 1, x >> 1 & 1, x & 1]).collect();
        let output: Vec<usize> = bits.iter().map(|x| x[0] & x[1] | x[2]).collect();
        let table = Relation::table(&bits, &Moves::Separate { rows: Axis::Within(&output), columns: Axis::Free }).unwrap();
        let on_everything = |places: &Permutation| {
            let row = |x: usize| places.apply(&bits[x]).unwrap().iter().fold(0, |n, bit| 2 * n + bit);
            Permutation::new((0..8).map(row).chain(places.images().iter().map(|j| 8 + j)).collect()).unwrap()
        };
        assert!(table.check(&on_everything(&p(&[1, 0, 2]))).is_ok());
        assert!(table.check(&on_everything(&p(&[2, 1, 0]))).is_err());
    }

    #[test]
    fn a_result_is_checked_and_does_not_claim_too_much() {
        let two = Relation::new(&[0; 4], [(0, 1, 0), (1, 0, 0), (2, 3, 0), (3, 2, 0)]).unwrap();
        let cells = Partition::by(4, |_| ());
        let stopped = Status::BudgetExhausted(Limit::Nodes);
        let part = SearchResult::checked(&two, vec![p(&[1, 0, 2, 3])], &cells, 3, stopped).unwrap();
        assert_eq!(part.unresolved(), [vec![0, 1, 2, 3]]);
        assert_eq!(part.orbits().ids(), [0, 0, 1, 2]);
        let more = SearchResult::checked(&two, vec![p(&[1, 0, 2, 3]), p(&[2, 3, 0, 1])], &cells, 9, stopped).unwrap();
        assert!(more.unresolved().is_empty() && more.status() != Status::Complete);
        assert_eq!(SearchResult::checked(&two, vec![p(&[0, 2, 1, 3])], &cells, 0, stopped), Err(Error::NotPreserved(Violation::Pair(0, 1))));
        assert!(SearchResult::checked(&two, vec![p(&[1, 0, 2, 3])], &Partition::by(4, |i| i), 0, stopped).is_err());
    }
}
