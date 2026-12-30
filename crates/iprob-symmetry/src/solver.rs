//! Finding the symmetries of a relation.
//!
//! # How the search works
//!
//! 1. **Refine.** Start from the colors of the points. While two points of a cell have different
//!    numbers of edges of some color to or from some cell, split them. No symmetry can leave a
//!    cell, because it keeps all these numbers. The converse is false: in two rings of different
//!    lengths all points are alike to these counts, and no symmetry takes one ring to the other.
//! 2. **Go down once.** While a cell has several points, give one of them, the base point of this
//!    level, a cell of its own, and refine again. At the end every point is alone. Everything that
//!    was seen while splitting is written down.
//! 3. **Go back up.** On each level, from the last to the first, try to send the base point to
//!    each other point of its cell, while the base points of the levels above stay where they are.
//!    That means to split the same cells again with the other point, compare with what was
//!    written down, and so on for the levels below. If every point is alone again, the two orders
//!    of the points give one permutation. Often a simple guess for the cells that are left works
//!    before that. Either way the permutation is checked against the relation.
//!
//! # Why nothing is missed
//!
//! Let `G(l)` be the symmetries that fix the first `l` base points. On the last level only the
//! identity is left, as every point is alone. Now assume that the generators found so far make all
//! of `G(l + 1)`, and look at level `l`, with base point `b`.
//!
//! - Any symmetry in `G(l)` keeps `b` in its cell, so all points it can go to are tried.
//! - For one such point `c` the search below covers every symmetry in `G(l)` with `b -> c`. Such a
//!   symmetry takes each step of the first way down to a step of the second, so what is seen is
//!   the same, and it takes the next base point to a point of the matching cell. All points of
//!   that cell are tried. A branch is only given up when something different was seen.
//! - A point is left out for one reason only: symmetries that were found and checked connect it to
//!   a point that was already decided. If `g` fixes all points chosen so far and `g[x] = y`, then
//!   any symmetry `h` that makes these choices and sends `b` to `x` gives `g` after `h`, which
//!   makes the same choices and sends `b` to `y`. So both work or none does.
//!
//! After level `l` the found generators make a group `H` inside `G(l)` that contains `G(l + 1)` and
//! sends `b` to every point that `G(l)` can send it to. Take any `g` in `G(l)`, and an `h` in `H`
//! with the same image of `b`. The inverse of `h` after `g` fixes `b`, so it is in `G(l + 1)`, and
//! `g` is in `H`. So `H` is all of `G(l)`, and after the first level it is the whole group.
//!
//! This only holds if every level was finished. A search that is stopped says so, and claims
//! nothing but the generators it has checked.
//!
//! The time can grow exponentially with the number of points on relations made to be hard. That is
//! what the limits are for.

use crate::{Limit, Limits, Partition, Permutation, Relation, Result, SearchResult, Status, top};
use std::collections::VecDeque;
use std::time::Instant;

/// The coarsest partition of the points that refines their colors, and in which all points of a
/// block have equally many edges of each color to and from each block. No symmetry can leave a
/// block, but a block is not always an orbit.
pub fn refine(relation: &Relation) -> Result<Partition> {
    let mut cells = Cells::new(relation);
    cells.settle(relation, &mut Seen::Write(&mut vec![]), || Ok(())).expect("nothing stops this");
    Ok(cells.partition())
}

/// The symmetries of a relation, as far as the limits allow.
///
/// A node is one refinement: the first one, and one for each point that is given its own cell.
/// The clock is read for each cell that is used for splitting, so a search can go over its time
/// by one such step, and by one last check of the generators found.
///
/// ```rust
/// use iprob_symmetry::{Limits, Relation, Status, automorphisms, solver::refine};
/// // a ring of three points and a ring of four
/// let ring = |start: usize, n: usize| (0..n).map(move |i| (start + i, start + (i + 1) % n, ()));
/// let two = Relation::new(&[0; 7], ring(0, 3).chain(ring(3, 4)))?;
/// assert_eq!(refine(&two)?.blocks(), 1);
/// let found = automorphisms(&two, &Limits::default())?;
/// assert_eq!(found.status(), Status::Complete);
/// assert_eq!(found.orbits().members(), [vec![0, 1, 2], vec![3, 4, 5, 6]]);
/// # Ok::<(), iprob_symmetry::Error>(())
/// ```
pub fn automorphisms(relation: &Relation, limits: &Limits) -> Result<SearchResult> {
    let mut search = Search {
        relation,
        limits: *limits,
        start: Instant::now(),
        nodes: 0,
        cells: Cells::new(relation),
        levels: vec![],
        last: vec![],
        found: vec![],
        orbits: (0..relation.degree()).collect(),
    };
    // Splitting that was stopped early is still right: it has only split what no symmetry joins.
    let first = search.first();
    let known = search.cells.partition();
    let status = match first.and_then(|()| search.down()).and_then(|()| search.up()) {
        Ok(()) => Status::Complete,
        Err(limit) => Status::BudgetExhausted(limit),
    };
    SearchResult::checked(relation, search.found, &known, search.nodes, status)
}

/// Something, unless a limit was reached first.
type Stop<T> = std::result::Result<T, Limit>;

/// What was seen while splitting: written down on the first way down, compared on all others.
///
/// It holds only places of cells, sizes and colors, never names of points. So two ways down that a
/// symmetry takes to each other look the same.
enum Seen<'a> {
    Write(&'a mut Vec<u64>),
    Compare(&'a [u64]),
}

impl Seen<'_> {
    /// Whether this is no different from the first way down.
    fn is(&mut self, what: u64) -> bool {
        match self {
            Seen::Write(all) => {
                all.push(what);
                true
            }
            Seen::Compare(rest) => match rest.split_first() {
                Some((&next, after)) if next == what => {
                    *rest = after;
                    true
                }
                _ => false,
            },
        }
    }

    fn is_over(&self) -> bool {
        matches!(self, Seen::Write(_) | Seen::Compare([]))
    }
}

/// The points in a row, cut into cells. A cell is named by the place where it starts. Splitting
/// only moves points inside their cell, so a cell of an earlier level is still one stretch.
struct Cells {
    order: Vec<usize>,
    /// Where each point is in `order`.
    place: Vec<usize>,
    /// The cell of each point.
    cell: Vec<usize>,
    /// The size of the cell that starts at each place.
    size: Vec<usize>,
    /// Each split so far, as the new cell and the one it was cut from.
    splits: Vec<(usize, usize)>,
    /// Cells that others still have to be compared with.
    queue: VecDeque<usize>,
    queued: Vec<bool>,
}

impl Cells {
    /// One cell for each color, in the order of the colors.
    fn new(relation: &Relation) -> Self {
        let n = relation.degree();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| relation.point(i));
        let mut cells = Self { place: vec![0; n], cell: vec![0; n], size: vec![0; n], splits: vec![], queue: VecDeque::new(), queued: vec![false; n], order };
        let mut start = 0;
        for k in 0..n {
            let i = cells.order[k];
            if relation.point(i) != relation.point(cells.order[start]) {
                start = k;
            }
            cells.place[i] = k;
            cells.cell[i] = start;
            cells.size[start] += 1;
            if start == k {
                cells.push(start);
            }
        }
        cells
    }

    fn partition(&self) -> Partition {
        Partition::by(self.cell.len(), |i| self.cell[i])
    }

    fn members(&self, cell: usize) -> &[usize] {
        &self.order[cell..cell + self.size[cell]]
    }

    fn push(&mut self, cell: usize) {
        if !std::mem::replace(&mut self.queued[cell], true) {
            self.queue.push_back(cell);
        }
    }

    fn put(&mut self, point: usize, place: usize) {
        let (other, old) = (self.order[place], self.place[point]);
        self.order.swap(old, place);
        self.place[other] = old;
        self.place[point] = place;
    }

    /// Cut the points at `new..new + size` off the end of a cell.
    fn cut(&mut self, cell: usize, new: usize, size: usize) {
        for k in new..new + size {
            self.cell[self.order[k]] = new;
        }
        self.size[new] = size;
        self.size[cell] -= size;
        self.splits.push((new, cell));
    }

    /// Give a point a cell of its own, behind the rest of its cell.
    ///
    /// The cells must be settled. Then only the new cell has to be compared with, because the
    /// numbers for the rest are those for the old cell minus those for the point.
    fn single_out(&mut self, point: usize) {
        let cell = self.cell[point];
        let new = cell + self.size[cell] - 1;
        self.put(point, new);
        self.cut(cell, new, 1);
        self.push(new);
    }

    /// Join cells again until only the first `splits` splits are left.
    fn undo(&mut self, splits: usize) {
        while self.splits.len() > splits {
            let (new, cell) = self.splits.pop().expect("there are more");
            for k in new..new + self.size[new] {
                self.cell[self.order[k]] = cell;
            }
            self.size[cell] += self.size[new];
        }
    }

    /// Split cells until all points of each have the same numbers of edges to and from each cell.
    /// This stops as soon as something is not as it was on the first way down, and then says no.
    ///
    /// The order of the steps depends only on places, sizes and colors, not on names of points.
    fn settle(&mut self, relation: &Relation, seen: &mut Seen, clock: impl Fn() -> Stop<()>) -> Stop<bool> {
        while let Some(by) = self.queue.pop_front() {
            self.queued[by] = false;
            clock()?;
            if !self.split_by(relation, by, seen) {
                self.queue.drain(..).for_each(|cell| self.queued[cell] = false);
                return Ok(false);
            }
        }
        Ok(seen.is_over())
    }

    /// Split every cell by the edges between its points and one cell.
    fn split_by(&mut self, relation: &Relation, by: usize, seen: &mut Seen) -> bool {
        // One entry for each edge: the point at the other end, and the color with the direction.
        let mut edges: Vec<(usize, u64)> = vec![];
        for &i in self.members(by) {
            edges.extend(relation.into(i).iter().map(|&(j, color)| (j, 2 * u64::from(color))));
            edges.extend(relation.from(i).iter().map(|&(j, color)| (j, 2 * u64::from(color) + 1)));
        }
        edges.sort_unstable();
        // Points with the same sorted list of entries have the same number of edges of each kind.
        let mut touched: Vec<(usize, &[(usize, u64)])> = edges.chunk_by(|a, b| a.0 == b.0).map(|list| (self.cell[list[0].0], list)).collect();
        let kinds = |list: &[(usize, u64)]| list.iter().map(|&(_, kind)| kind).collect::<Vec<_>>();
        let same = |a: &[(usize, u64)], b: &[(usize, u64)]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.1 == y.1);
        touched.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.iter().map(|e| e.1).cmp(b.1.iter().map(|e| e.1))));
        for parts in touched.chunk_by(|a, b| a.0 == b.0) {
            let cell = parts[0].0;
            let (size, waiting) = (self.size[cell], self.queued[cell]);
            let parts: Vec<_> = parts.chunk_by(|a, b| same(a.1, b.1)).collect();
            // Compare before anything is split, so that all cells stay where they were expected.
            for what in [by, cell, parts.len()] {
                if !seen.is(what as u64) {
                    return false;
                }
            }
            for part in &parts {
                if !seen.is(part.len() as u64) || !seen.is(part[0].1.len() as u64) || !kinds(part[0].1).into_iter().all(|kind| seen.is(kind)) {
                    return false;
                }
            }
            // Points without an edge stay in front, and the others follow in the order of their lists.
            let mut end = cell + size;
            let mut new = vec![];
            for part in parts.iter().rev() {
                for (_, list) in *part {
                    end -= 1;
                    self.put(list[0].0, end);
                }
                if end > cell {
                    self.cut(cell, end, part.len());
                    new.push(end);
                }
            }
            if new.is_empty() {
                continue;
            }
            // The numbers for one part follow from those for the whole cell and the other parts. So
            // if the whole was already compared with, the largest part can be left out.
            new.push(cell);
            new.sort_unstable();
            let largest = *new.iter().rev().max_by_key(|&&part| self.size[part]).expect("there are parts");
            for part in new {
                if waiting || part != largest {
                    self.push(part);
                }
            }
        }
        true
    }
}

/// One step of the first way down.
struct Level {
    /// The cell that had several points.
    cell: usize,
    /// The one that got its own cell.
    base: usize,
    /// How many splits there were before.
    splits: usize,
    seen: Vec<u64>,
}

/// A level on another way down.
struct Try {
    splits: usize,
    /// The points tried in place of the base point. The last one is in use.
    tried: Vec<usize>,
}

struct Search<'a> {
    relation: &'a Relation,
    limits: Limits,
    start: Instant,
    nodes: u64,
    cells: Cells,
    levels: Vec<Level>,
    /// The order of the points at the end of the first way down.
    last: Vec<usize>,
    found: Vec<Permutation>,
    /// The orbits of what was found, as trees for [`top`].
    orbits: Vec<usize>,
}

impl Search<'_> {
    /// Refine, as one node.
    fn node(&mut self, seen: &mut Seen) -> Stop<bool> {
        if self.nodes >= self.limits.nodes {
            return Err(Limit::Nodes);
        }
        self.nodes += 1;
        let (start, time) = (self.start, self.limits.time);
        self.cells.settle(self.relation, seen, || if start.elapsed() < time { Ok(()) } else { Err(Limit::Time) })
    }

    fn first(&mut self) -> Stop<()> {
        self.node(&mut Seen::Write(&mut vec![])).map(|_| ())
    }

    /// The first way down. Any choice of cells would do. Small ones leave less to try.
    fn down(&mut self) -> Stop<()> {
        let n = self.relation.degree();
        loop {
            let on = |cell: usize| Some(cell).filter(|&cell| cell < n);
            let cells = std::iter::successors(on(0), |&cell| on(cell + self.cells.size[cell]));
            let Some(cell) = cells.filter(|&cell| self.cells.size[cell] > 1).min_by_key(|&cell| self.cells.size[cell]) else { break };
            let base = *self.cells.members(cell).iter().min().expect("a cell has points");
            let splits = self.cells.splits.len();
            let mut seen = vec![];
            self.cells.single_out(base);
            self.node(&mut Seen::Write(&mut seen))?;
            self.levels.push(Level { cell, base, splits, seen });
        }
        self.last = self.cells.order.clone();
        Ok(())
    }

    /// Finish all levels, from the last to the first.
    fn up(&mut self) -> Stop<()> {
        for level in (0..self.levels.len()).rev() {
            let Level { cell, base, splits, .. } = self.levels[level];
            self.cells.undo(splits);
            let mut points = self.cells.members(cell).to_vec();
            points.sort_unstable();
            let mut never: Vec<usize> = vec![];
            for point in points {
                let orbit = top(&mut self.orbits, point);
                if orbit == top(&mut self.orbits, base) || never.iter().any(|&other| top(&mut self.orbits, other) == orbit) {
                    continue;
                }
                match self.send(level, point)? {
                    Some(p) => {
                        for (i, &j) in p.images().iter().enumerate() {
                            let (a, b) = (top(&mut self.orbits, i), top(&mut self.orbits, j));
                            self.orbits[a.max(b)] = a.min(b);
                        }
                        self.found.push(p);
                    }
                    None => never.push(point),
                }
                self.cells.undo(splits);
            }
        }
        Ok(())
    }

    /// A symmetry that sends the base point of a level to `point` and fixes those of the levels
    /// above. Nothing means that there is none.
    fn send(&mut self, level: usize, point: usize) -> Stop<Option<Permutation>> {
        if !self.step(level, point)? {
            return Ok(None);
        }
        let mut below: Vec<Try> = vec![];
        loop {
            let p = self.guess();
            if self.relation.check(&p).is_ok() {
                return Ok(Some(p));
            }
            if level + 1 + below.len() < self.levels.len() {
                below.push(Try { splits: self.cells.splits.len(), tried: vec![] });
            }
            // Go on with the next point on the deepest level that has one.
            loop {
                let Some(last) = below.last() else { return Ok(None) };
                self.cells.undo(last.splits);
                let at = level + below.len();
                match self.next(at, point, &below) {
                    Some(next) => {
                        below.last_mut().expect("it is there").tried.push(next);
                        if self.step(at, next)? {
                            break;
                        }
                    }
                    None => {
                        below.pop();
                    }
                }
            }
        }
    }

    /// A permutation that takes each cell to the matching one. The cells of the first way down are
    /// the same stretches of the order it ended with. A point that is in both cells stays, and
    /// the others go in order. If every point is alone this is the only one there is. Before that
    /// it is a guess, which saves most of the way if the rest does not have to move. It is
    /// checked like any other, and nothing is concluded if it is wrong.
    fn guess(&self) -> Permutation {
        let mut images: Vec<usize> = (0..self.last.len()).collect();
        let goes = |place: usize| self.cells.cell[self.cells.order[place]];
        let mut from: Vec<(usize, usize)> = self.last.iter().enumerate().map(|(place, &i)| (goes(place), i)).filter(|&(cell, i)| self.cells.cell[i] != cell).collect();
        let mut to: Vec<(usize, usize)> = from.iter().map(|&(_, i)| (self.cells.cell[i], i)).collect();
        from.sort_unstable();
        to.sort_unstable();
        from.iter().zip(&to).for_each(|(&(_, i), &(_, j))| images[i] = j);
        Permutation::new(images).expect("the points that move go to each other")
    }

    /// Put `point` in place of the base point of a level. Says no if this looks different.
    fn step(&mut self, level: usize, point: usize) -> Stop<bool> {
        self.cells.single_out(point);
        let seen = std::mem::take(&mut self.levels[level].seen);
        let same = self.node(&mut Seen::Compare(&seen));
        self.levels[level].seen = seen;
        same
    }

    /// The next point to try on the deepest level in use. The base point itself comes first, as
    /// that tends to give symmetries that move little.
    ///
    /// Points are left out if one that was tried goes to them under a symmetry that was found and
    /// that fixes all points chosen above. Everything found so far fixes the base points above
    /// the level where this way down began, so only the choices since then need a look.
    fn next(&self, level: usize, point: usize, below: &[Try]) -> Option<usize> {
        let Level { cell, base, .. } = self.levels[level];
        let (last, above) = below.split_last()?;
        let points = self.cells.members(cell);
        if last.tried.is_empty() {
            return if self.cells.cell[base] == cell { Some(base) } else { points.iter().copied().min() };
        }
        let fixes = |p: &Permutation| p.image(point) == point && above.iter().filter_map(|t| t.tried.last()).all(|&i| p.image(i) == i);
        let pairs = self.found.iter().filter(|p| fixes(p)).flat_map(|p| p.images().iter().copied().enumerate());
        let orbits = Partition::joining(self.relation.degree(), pairs).expect("the images are points");
        let mut decided = vec![false; orbits.blocks()];
        last.tried.iter().for_each(|&i| decided[orbits.ids()[i]] = true);
        points.iter().copied().filter(|&i| !decided[orbits.ids()[i]]).min()
    }
}
