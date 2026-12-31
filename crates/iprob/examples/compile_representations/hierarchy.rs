//! From one table to a whole expression: which map each wire gets, and the expression on the blocks.
//!
//! The maps are found going back from what is asked. No wire is ever put together with one that no
//! table has together with it, so nothing here depends on how many points the whole model has. The
//! wiring is that of the expression, so a tree is **supplied** and not found.
//!
//! **Draws.** Finding the maps and making the smaller tables needs no draw to be independent of another: a map has no
//! chance in it, and a wire that is read twice needs what both readers need. [`cut`] does need it. It puts
//! a law in the place of a part, and that is right only if nothing outside knows more about the draws inside. A part
//! that has no inputs and one output is like that by the way an [`Expr`] is written: whoever wants a value from it
//! has to read that output. A part with an input is never cut out, so a draw that two branches
//! share stays one draw in one proof, and if that proof gets too large the answer is no.
//!
//! **How much work, for a tree of N leaves**, where every wire has at most d labels and b blocks. It has N - 1 gates,
//! N laws and one table at the end, so 2N tables.
//!
//! | what | how often | each time |
//! |---|---|---|
//! | [`discover`] | once for each gate | 3 d^3 numbers read: the totals, and the rows once for each input |
//! | [`rebuild`] | once for each gate | 2 d^3 numbers read, b^3 written |
//! | [`cut`] | once for each table and each `then` or `beside` | a few steps, and the way from the root, which is 2 log2 N long |
//! | [`piece`] | every table once, all pieces together | b^3 numbers |
//! | both checkers | every gate as given once, every smaller one once | d^3 and b^3 numbers, and the products of the plan |
//!
//! So for a fixed d all of this is O(N) visits, and the largest table has d^3 numbers whatever N is. A `repeat` goes
//! over its body once for each round, and there are at most as many rounds as the wires of its state have points. If a wire
//! that goes into a `repeat` is needed for more elsewhere, all is gone through again, at most once for each point of such
//! wires. That does not happen in a tree.
//!
//! **This does not make the time linear.** If the chances of a leaf have a common denominator of B bits, a law over m leaves
//! can have fractions of mB bits. All laws at one height together have at most 2bNB bits, so the answer and
//! the record have O(bNB log N) bits of laws at most, and with pieces only the laws at the cuts are written. The products
//! at one height cost b^3 N/m products of numbers of mB bits, which is most at the root.


use crate::expr::{Expr, Flat, Op, What, Wire};
use crate::local::{both, everything, is_everything, needs, nothing, reduce, totals};
use crate::plan::{refuse, Code, Outcome, Refusal, Q};
use crate::record::{Part, Places};
use crate::refine::stable;
use crate::work::Work;
use iprob::{Arrow, Rational, Space};
use iprob_symmetry::Partition;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Who told points of a wire apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum By {
    /// It is an output that is asked for, or an input of the whole expression. Both stay as they are.
    Asked,
    /// The table of this node needs it.
    Node(usize),
    /// The step of this `repeat` needs it, in this round of splitting.
    Round(usize, usize),
    /// Somebody proposed it.
    Supplied,
}

/// A map for every wire of a [`Flat`], and for the wires inside of each `repeat`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maps {
    pub of: Vec<Partition>,
    pub inside: BTreeMap<usize, Maps>,
    /// Each time a map of this level got finer: the wire, who did it and the map after it. This is for
    /// a reader. No proof rests on it.
    pub splits: Vec<(usize, By, Partition)>,
}

impl Maps {
    fn split(&mut self, wire: usize, need: &Partition, by: By) {
        let next = both(&self.of[wire], need);
        if next != self.of[wire] {
            self.splits.push((wire, by, next.clone()));
            self.of[wire] = next;
        }
    }

    /// The most blocks and the most points of any wire of this level.
    pub fn widest(&self) -> (usize, usize) {
        (self.of.iter().map(Partition::blocks).max().unwrap_or(0), self.of.iter().map(Partition::points).max().unwrap_or(0))
    }

    /// The same in the form of a record. Equal maps are written once, in the order they come up.
    pub fn places(&self, maps: &mut Vec<Vec<usize>>, seen: &mut HashMap<Vec<usize>, usize>) -> Places {
        let mut place = |m: &Partition| {
            *seen.entry(m.ids().to_vec()).or_insert_with(|| {
                maps.push(m.ids().to_vec());
                maps.len() - 1
            })
        };
        let of = self.of.iter().map(&mut place).collect();
        Places { of, inside: self.inside.iter().map(|(&k, m)| (k, m.places(maps, seen))).collect() }
    }
}

/// The coarsest map for each wire for which every table is exact, going back from the wires `asked`,
/// which stay as they are. It reads tables and wiring, and nothing about where they come from. A wire that nothing
/// needs gets one block, so what is not asked is left out without a rule of its own. For wiring that is
/// not a tree the maps are right, and nobody says that they are the smallest.
pub fn discover(flat: &Flat, asked: &[usize], work: &mut Work) -> Outcome<Maps> {
    let mut maps = Maps { of: flat.wires.iter().map(|w| nothing(w.size())).collect(), inside: BTreeMap::new(), splits: vec![] };
    for w in (0..flat.inputs).chain(asked.iter().copied()) {
        maps.split(w, &everything(flat.wires[w].size()), By::Asked);
    }
    back(flat, maps, work)
}

/// What the same table needed before, for the same maps of its outputs. The table is known by its place in memory.
type Seen = HashMap<(*const Arrow, Vec<Partition>), Vec<Partition>>;

/// Go back again and again, until the state of every `repeat` has the same blocks before the first step and
/// after the last. If a wire that goes into one is needed for more elsewhere, its end gets these blocks too. Maps only
/// get finer on the way, so this stops, and it is the coarsest that has the same blocks all the time.
fn back(flat: &Flat, mut maps: Maps, work: &mut Work) -> Outcome<Maps> {
    loop {
        maps = once(flat, maps, work)?;
        let ends = flat.nodes.iter().enumerate().filter(|(_, n)| matches!(n.what, What::Repeat(..))).flat_map(|(k, n)| n.from.iter().zip(&n.to).map(move |(&a, &b)| (k, a, b)));
        let more: Vec<_> = ends.filter(|&(_, a, b)| maps.of[a] != maps.of[b]).collect();
        if more.is_empty() {
            return Ok(maps);
        }
        for (k, a, b) in more {
            let need = maps.of[a].clone();
            maps.split(b, &need, By::Node(k));
        }
    }
}

/// Go back over all nodes one time.
fn once(flat: &Flat, mut maps: Maps, work: &mut Work) -> Outcome<Maps> {
    let mut seen = Seen::new();
    for (k, node) in flat.nodes.iter().enumerate().rev() {
        let out: Vec<Partition> = node.to.iter().map(|&w| maps.of[w].clone()).collect();
        match &node.what {
            What::Table(table) => {
                let key = (Arc::as_ptr(table), out);
                if !seen.contains_key(&key) {
                    let sizes: Vec<usize> = node.from.iter().map(|&w| flat.wires[w].size()).collect();
                    let found = needs(&totals(table, &key.1.iter().collect::<Vec<_>>(), work)?, &sizes, work)?;
                    seen.insert(key.clone(), found);
                }
                for (&w, need) in node.from.iter().zip(&seen[&key]) {
                    maps.split(w, need, By::Node(k));
                }
            }
            What::Repeat(body, _) => {
                let body = body.flat();
                let mut inner = None;
                let rounds = stable(out, |now| {
                    let mut start = Maps { of: body.wires.iter().map(|w| nothing(w.size())).collect(), inside: BTreeMap::new(), splits: vec![] };
                    (0..body.inputs).chain(body.outputs.iter().copied()).zip(now.iter().chain(now)).for_each(|(w, m)| start.split(w, m, By::Asked));
                    let found = back(&body, start, work)?;
                    // A wire that ends the step can be needed for more inside of it.
                    let next = body.outputs.iter().enumerate().map(|(i, &w)| both(&found.of[i], &found.of[w])).collect();
                    inner = Some(found);
                    Ok(next)
                })?;
                let last = rounds.last().expect("it has a start");
                maps.inside.insert(k, inner.expect("there was a round"));
                for (round, now) in rounds.iter().enumerate() {
                    node.to.iter().zip(now).for_each(|(&w, m)| maps.split(w, m, By::Round(k, round)));
                }
                node.from.iter().zip(last).for_each(|(&w, m)| maps.split(w, m, By::Node(k)));
            }
        }
    }
    Ok(maps)
}

// ------------------------------------------------------------------ the expression on the blocks

/// Two points that a table tells apart although their blocks are the same.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Witness {
    /// The `repeat` nodes the table is in, and its number there.
    pub within: Vec<usize>,
    pub node: usize,
    /// For each point the label of each input of the table.
    pub points: [Vec<(String, String)>; 2],
    /// For each output of the table the labels in the block.
    pub block: Vec<(String, Vec<String>)>,
    pub chances: [Q; 2],
}

/// The expression with every wire replaced by its blocks, or where that is not exact.
pub enum Rebuilt {
    Exact(Expr),
    Differs(Witness),
}

enum Stop {
    No(Refusal),
    Differs(Witness),
}

impl<E: Into<Refusal>> From<E> for Stop {
    fn from(why: E) -> Self {
        Stop::No(why.into())
    }
}

/// The labels of a map: those of the wire if every point stays on its own, and the numbers of the
/// blocks if not. The name stays the same.
pub fn blocks_of(wire: &Wire, map: &Partition) -> Outcome<Wire> {
    Ok(if is_everything(map) { wire.clone() } else { Space::numbered(&wire.name(), map.blocks())? })
}

/// Make the smaller expression from the given one and any maps, found here or proposed by others. It has
/// the same form, so its wires and nodes have the same numbers. Every table is checked against its
/// maps on the way. A table whose wires all stay as they are is shared and not copied.
pub fn rebuild(expr: &Expr, maps: &Maps, work: &mut Work) -> Outcome<Rebuilt> {
    let from: Vec<usize> = (0..expr.from().len()).collect();
    let mut walk = Walk { maps, within: vec![], wires: from.len(), nodes: 0, made: HashMap::new() };
    match walk.go(expr, from, work) {
        Ok((small, _)) => Ok(Rebuilt::Exact(small)),
        Err(Stop::Differs(w)) => Ok(Rebuilt::Differs(w)),
        Err(Stop::No(why)) => Err(why),
    }
}

/// Goes through an expression in the order of [`Flat`].
struct Walk<'a> {
    maps: &'a Maps,
    within: Vec<usize>,
    wires: usize,
    nodes: usize,
    /// The smaller tables that are there already, by the place of the given one, its maps and names.
    made: HashMap<(*const Arrow, Vec<Partition>), Arc<Arrow>>,
}

impl Walk<'_> {
    fn go(&mut self, expr: &Expr, at: Vec<usize>, work: &mut Work) -> Result<(Expr, Vec<usize>), Stop> {
        let maps = self.maps;
        let map = |&w: &usize| maps.of.get(w).ok_or(Refusal { code: Code::Malformed, why: format!("wire {w} has no map") });
        let small = |wires: &[Wire], at: &[usize]| -> Outcome<Vec<Wire>> {
            wires.iter().zip(at).map(|(wire, w)| map(w).and_then(|m| if m.points() == wire.size() { blocks_of(wire, m) } else { refuse(Code::Malformed, format!("the map of wire {w} is for another size")) })).collect()
        };
        let from = small(expr.from(), &at)?;
        match expr.op() {
            Op::Then(steps) => {
                let (mut out, mut at) = (vec![], at);
                for step in steps {
                    let (step, next) = self.go(step, at, work)?;
                    out.push(step);
                    at = next;
                }
                Ok((Expr::then(out)?, at))
            }
            Op::Beside(parts) => {
                let (mut out, mut ends, mut rest) = (vec![], vec![], &at[..]);
                for part in parts {
                    let (mine, others) = rest.split_at(part.from().len());
                    let (part, end) = self.go(part, mine.to_vec(), work)?;
                    out.push(part);
                    ends.extend(end);
                    rest = others;
                }
                Ok((Expr::beside(out)?, ends))
            }
            Op::Pick(picks) => {
                let names: Vec<(String, String)> = expr.to().iter().zip(picks).map(|(new, &k)| (new.name(), from[k].name())).collect();
                let names: Vec<(&str, &str)> = names.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                Ok((Expr::pick(&from, &names)?, picks.iter().map(|&k| at[k]).collect()))
            }
            Op::Table(table) => {
                let ends = self.next(expr);
                let to = small(expr.to(), &ends)?;
                let all: Vec<Partition> = at.iter().chain(&ends).map(|w| map(w).cloned()).collect::<Outcome<_>>()?;
                let (node, key) = (self.nodes - 1, (Arc::as_ptr(table), all));
                if !self.made.contains_key(&key) {
                    let made = if key.1.iter().all(is_everything) {
                        table.clone()
                    } else {
                        let (high, wide) = key.1.split_at(at.len());
                        let (high, wide) = (high.iter().collect::<Vec<_>>(), wide.iter().collect::<Vec<_>>());
                        let rows = match reduce(table, &high, &wide, work)? {
                            Ok(rows) => rows,
                            Err(d) => return Err(Stop::Differs(self.witness(expr, node, &wide, d))),
                        };
                        let space = |wires: &[Wire]| wires.iter().fold(Space::unit(), |s, w| s.times(w));
                        Arc::new(Arrow::new(&space(&from), &space(&to), &rows)?)
                    };
                    self.made.insert(key.clone(), made);
                }
                Ok((Expr::arrow(&from, &to, self.made[&key].clone())?, ends))
            }
            Op::Repeat(body, times) => {
                let ends = self.next(expr);
                let node = self.nodes - 1;
                let Some(inside) = self.maps.inside.get(&node) else { return Err(Refusal { code: Code::Malformed, why: format!("node {node} has no maps inside") }.into()) };
                let same = at.iter().chain(&ends).zip((0..at.len()).chain(0..at.len())).all(|(&w, i)| self.maps.of[w] == inside.of[i]);
                if !same {
                    return Err(Refusal { code: Code::Unsupported, why: format!("a wire of the `repeat` at node {node} needs more blocks somewhere else") }.into());
                }
                let within = [&self.within[..], &[node]].concat();
                let mut walk = Walk { maps: inside, within, wires: at.len(), nodes: 0, made: HashMap::new() };
                let (body, _) = walk.go(body, (0..at.len()).collect(), work)?;
                Ok((Expr::repeat(body, *times)?, ends))
            }
        }
    }

    /// The numbers of the wires that the next node makes.
    fn next(&mut self, expr: &Expr) -> Vec<usize> {
        let first = self.wires;
        self.wires += expr.to().len();
        self.nodes += 1;
        (first..self.wires).collect()
    }

    fn witness(&self, expr: &Expr, node: usize, wide: &[&Partition], d: crate::local::Differs) -> Witness {
        let sizes = |wires: &[Wire]| wires.iter().map(Space::size).collect::<Vec<_>>();
        let point = |x: usize| expr.from().iter().zip(crate::plan::digits(x, &sizes(expr.from()))).map(|(w, v)| (w.name(), w.label(v))).collect();
        let at = crate::plan::digits(d.block, &wide.iter().map(|m| m.blocks()).collect::<Vec<_>>());
        let block = |((w, m), b): ((&Wire, &&Partition), usize)| (w.name(), (0..w.size()).filter(|&v| m.ids()[v] == b).map(|v| w.label(v)).collect());
        Witness { within: self.within.clone(), node, points: d.points.map(point), block: expr.to().iter().zip(wide).zip(at).map(block).collect(), chances: d.chances.map(Q) }
    }
}

impl std::fmt::Display for Witness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let point = |p: &[(String, String)]| p.iter().map(|(w, v)| format!("{w} = {v}")).collect::<Vec<_>>().join(", ");
        let block: Vec<String> = self.block.iter().map(|(w, v)| format!("{w} in {{{}}}", v.join(", "))).collect();
        write!(f, "{} and {} are in one block, but {} has chance {} from the first and {} from the second", point(&self.points[0]), point(&self.points[1]), block.join(", "), self.chances[0].0, self.chances[1].0)
    }
}

// ------------------------------------------------------------------ one proof or many

/// How deep the brackets of the text of one piece may go. `serde_json` reads 127, and the record and the proof
/// have three around the model.
const DEEP: usize = 120;
/// The brackets of a table or a `pick` in that text, with those for the labels of a wire.
const LEAF: usize = 5;

/// Where to cut the reduced expression, so that every piece has at most `most` tables and its text can be
/// read. The pieces come in the order in which they are proved, those inside before those around them, and the last
/// is what is left of the whole. Each has a proof of its own. See [`crate::record`] for what a cut means.
///
/// Whenever something gets too large, the largest draw inside of it is cut out. So in a tree every piece but the last has at
/// least `(most - 1) / 2` tables, unless it was too deep. If nothing can be cut out, it is refused. This is so for a
/// draw that several branches read, as the branches are no draws of their own.
pub fn cut(small: &Expr, most: usize) -> Outcome<Vec<Part>> {
    let mut cut = Cut { most, parts: vec![], at: vec![] };
    let all = cut.go(small)?.closed(vec![]);
    cut.part(all);
    Ok(cut.parts)
}

/// A part that is a draw of its own and is not cut out so far. `place` is how many brackets there are around it.
struct Open {
    at: Vec<usize>,
    tables: usize,
    deep: usize,
    place: usize,
    uses: Vec<usize>,
}

/// What one operation has: the tables, brackets and pieces outside of all `open` parts, and these.
#[derive(Default)]
struct Kept {
    tables: usize,
    deep: usize,
    uses: Vec<usize>,
    open: Vec<Open>,
}

impl Kept {
    fn tables(&self) -> usize {
        self.tables + self.open.iter().map(|o| o.tables).sum::<usize>()
    }

    fn deep(&self) -> usize {
        self.open.iter().map(|o| o.deep).fold(self.deep, usize::max)
    }

    /// All of it as one part.
    fn closed(self, at: Vec<usize>) -> Open {
        let (tables, deep) = (self.tables(), self.deep());
        Open { at, tables, deep, place: 0, uses: self.uses.into_iter().chain(self.open.into_iter().flat_map(|o| o.uses)).collect() }
    }
}

struct Cut {
    most: usize,
    parts: Vec<Part>,
    at: Vec<usize>,
}

impl Cut {
    fn part(&mut self, open: Open) -> usize {
        let mut uses = open.uses;
        uses.sort_by(|&a, &b| self.parts[a].at.cmp(&self.parts[b].at));
        self.parts.push(Part { at: open.at, uses, proof: self.parts.len() });
        self.parts.len() - 1
    }

    fn go(&mut self, expr: &Expr) -> Outcome<Kept> {
        let mut here = Kept::default();
        match expr.op() {
            Op::Table(_) => (here.tables, here.deep) = (1, LEAF),
            Op::Pick(_) => here.deep = LEAF,
            // Nothing inside of a step can be cut out: it is drawn again each time.
            Op::Repeat(body, _) => {
                let inside = Cut { most: usize::MAX, parts: vec![], at: vec![] }.go(body)?;
                (here.tables, here.deep) = (1 + inside.tables(), 2 + inside.deep());
            }
            Op::Then(parts) | Op::Beside(parts) => {
                for (k, part) in parts.iter().enumerate() {
                    self.at.push(k);
                    let inside = self.go(part)?;
                    self.at.pop();
                    here.tables += inside.tables;
                    here.deep = here.deep.max(2 + inside.deep);
                    here.uses.extend(inside.uses);
                    here.open.extend(inside.open.into_iter().map(|o| Open { deep: o.deep + 2, place: o.place + 2, ..o }));
                }
            }
        }
        self.fit(&mut here)?;
        if expr.from().is_empty() && expr.to().len() == 1 && (here.tables() > 1 || here.deep() > LEAF) {
            let all = here.closed(self.at.clone());
            here = Kept { open: vec![all], ..Kept::default() };
        }
        Ok(here)
    }

    /// Cut out the largest or the deepest parts until the rest is small enough.
    fn fit(&mut self, here: &mut Kept) -> Outcome<()> {
        loop {
            let (tables, deep) = (here.tables(), here.deep());
            let open = here.open.iter().enumerate();
            let next = if tables > self.most {
                open.filter(|(_, o)| o.tables > 1).max_by_key(|(_, o)| o.tables)
            } else if deep > DEEP && self.most < usize::MAX {
                open.filter(|(_, o)| o.deep > o.place + LEAF).max_by_key(|(_, o)| o.deep)
            } else {
                return Ok(());
            };
            let Some((k, _)) = next else {
                return refuse(Code::Unsupported, format!("a part with {tables} tables, {deep} brackets deep, needs several proofs, and nothing in it is a draw of its own that can be cut out; a proof may have {} tables and {DEEP} brackets", self.most));
            };
            let open = here.open.swap_remove(k);
            here.tables += 1;
            here.deep = here.deep.max(open.place + LEAF);
            let part = self.part(open);
            here.uses.push(part);
        }
    }
}

/// The model of part `k` of [`cut`]: what is at its place, with a law in the place of each part that it uses. `laws` has
/// the answers of all parts before it.
pub fn piece(small: &Expr, parts: &[Part], k: usize, laws: &[Vec<Rational>]) -> Outcome<Expr> {
    let no = || Refusal { code: Code::Malformed, why: format!("part {k} is not in this expression") };
    let mut here = small;
    for &j in &parts[k].at {
        here = match here.op() {
            Op::Then(all) | Op::Beside(all) => all.get(j).ok_or_else(no)?,
            _ => return Err(no()),
        };
    }
    let one = |&j: &usize| Some((parts.get(j)?.at.strip_prefix(&parts[k].at[..])?, laws.get(j)?));
    put(here, &parts[k].uses.iter().map(one).collect::<Option<Vec<_>>>().ok_or_else(no)?)
}

/// The expression with laws at some places in it.
fn put(expr: &Expr, laws: &[(&[usize], &Vec<Rational>)]) -> Outcome<Expr> {
    if laws.is_empty() {
        return Ok(expr.clone());
    }
    if let Some((_, law)) = laws.iter().find(|l| l.0.is_empty()) {
        return match (laws.len(), expr.from(), expr.to()) {
            (1, [], [to]) => Expr::state(to, law),
            _ => refuse(Code::Malformed, "a part is no draw of its own, or has another one inside of it"),
        };
    }
    let one = |(k, part): (usize, &Expr)| put(part, &laws.iter().filter(|l| l.0.first() == Some(&k)).map(|l| (&l.0[1..], l.1)).collect::<Vec<_>>());
    match expr.op() {
        Op::Then(parts) => Expr::then(parts.iter().enumerate().map(one).collect::<Outcome<_>>()?),
        Op::Beside(parts) => Expr::beside(parts.iter().enumerate().map(one).collect::<Outcome<_>>()?),
        _ => refuse(Code::Malformed, "a part is at no place of this expression"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::{tree, Case};
    use crate::compile::{compile, Certificate, Mode};
    use crate::expr::{bit, wire};
    use crate::finite;
    use crate::plan::{Answer, Counts, Limits, Question, Rules};
    use crate::record::Program;
    use crate::verify::Verdict;
    use crate::work::Caps;
    use iprob::rat_int;
    use rand::{seq::SliceRandom, Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::cell::RefCell;

    const LABELS: [&str; 6] = ["p", "q", "r", "s", "t", "u"];

    fn work() -> Work {
        Work::new(Caps::default())
    }

    fn weights(g: &mut ChaCha8Rng, n: usize, may: impl Fn(usize) -> bool) -> Vec<Rational> {
        let w: Vec<i64> = (0..n).map(|x| if may(x) { g.random_range(1..12) } else { 0 }).collect();
        w.iter().map(|&x| Rational::new(x.into(), w.iter().sum::<i64>().into())).collect()
    }

    fn law(expr: &Expr, name: &str) -> Vec<Rational> {
        let (_, ready) = finite::compile(expr, &Question::about(&[name]), &Rules::all(), &Limits::default()).unwrap();
        let Answer::Table { rows, .. } = ready.run(&mut Counts::default()).unwrap() else { panic!("a finite model") };
        rows[0].iter().map(|p| p.0.clone()).collect()
    }

    fn eager(expr: &Expr, name: &str) -> Vec<Rational> {
        let Answer::Table { rows, .. } = expr.eager_answer(&expr.eager(&Limits::default()).unwrap(), &Question::about(&[name])).unwrap() else { panic!() };
        rows[0].iter().map(|p| p.0.clone()).collect()
    }

    fn found(expr: &Expr, name: &str) -> (Maps, Expr) {
        let flat = expr.flat();
        let k = expr.places(&Question::about(&[name])).unwrap()[0];
        let maps = discover(&flat, &[flat.outputs[k]], &mut work()).unwrap();
        let Rebuilt::Exact(small) = rebuild(expr, &maps, &mut work()).unwrap() else { panic!("the maps that were found are wrong") };
        (maps, small)
    }

    /// Answer the parts one after the other, each with the laws of those before it.
    fn in_pieces(small: &Expr, name: &str, parts: &[Part]) -> Vec<Rational> {
        let mut laws = vec![];
        for k in 0..parts.len() {
            let model = piece(small, parts, k, &laws).unwrap();
            assert!(model.from().is_empty());
            let name = if k + 1 == parts.len() { name.to_string() } else { model.to()[0].name() };
            laws.push(law(&model, &name));
        }
        laws.pop().unwrap()
    }

    /// Six labels on every wire. With `planted`, each wire has its own hidden map to two blocks of any sizes, and a gate
    /// goes to a block with a chance that depends on the two blocks before it. Where it goes in the block depends on
    /// everything. No gate adds anything up. Without `planted` the rows of the gates are any laws. The end says the block and the label.
    /// Gives the hidden maps by wire too.
    fn gates(leaves: usize, planted: bool, seed: u64) -> (Expr, Vec<Partition>) {
        let g = RefCell::new(ChaCha8Rng::seed_from_u64(seed));
        let (open, all) = (RefCell::new(Vec::<Vec<usize>>::new()), RefCell::new(vec![]));
        let hidden = || {
            let first = g.borrow_mut().random_range(1..6);
            let mut block: Vec<usize> = (0..6).map(|x| (x < first) as usize).collect();
            block.shuffle(&mut *g.borrow_mut());
            all.borrow_mut().push(Partition::by(6, |x| block[x]));
            open.borrow_mut().push(block);
        };
        let mut leaf = |_: usize, end: &Wire| {
            hidden();
            Expr::state(end, &weights(&mut g.borrow_mut(), 6, |_| true))
        };
        let mut gate = |two: &[Wire], end: &Wire| {
            let [b, a] = [0, 1].map(|_| open.borrow_mut().pop().unwrap());
            hidden();
            let out = open.borrow().last().unwrap().clone();
            let mut g = g.borrow_mut();
            // four chances of block 1 that are not all the same from either side
            let ones = [[1, 2], [3, 5]].map(|row| row.map(|k| Rational::new((k * 10 + g.random_range(0..10)).into(), 61.into())));
            let row = |x: usize| {
                if !planted {
                    return weights(&mut g, 6, |_| true);
                }
                let one = ones[a[x / 6]][b[x % 6]].clone();
                let [no, yes] = [0, 1].map(|k| weights(&mut g, 6, |y| out[y] == k));
                no.iter().zip(&yes).map(|(n, y)| n * (rat_int(1) - &one) + y * &one).collect()
            };
            Expr::table(two, std::slice::from_ref(end), &(0..36).map(row).collect::<Vec<_>>())
        };
        let all_gates = tree(leaves, &LABELS, &mut leaf, &mut gate).unwrap();
        let root = open.borrow_mut().pop().unwrap();
        let says = |x: usize| (0..12).map(|y| rat_int((y == root[x] * 6 + x) as i64)).collect();
        let last = Expr::table(all_gates.to(), &[bit("block"), wire("label", &LABELS).unwrap()], &(0..6).map(says).collect::<Vec<_>>()).unwrap();
        (Expr::then(vec![all_gates, last]).unwrap(), all.into_inner())
    }

    /// Hidden blocks are found on every wire, with chances in the gates and blocks of any sizes. For the label itself, and for gates
    /// without a hidden map, every wire keeps all its points and the smaller model is the given one.
    #[test]
    fn hidden_blocks_are_found_and_random_gates_have_none() {
        for (leaves, seed) in [(2, 910), (3, 911), (4, 912), (4, 913), (33, 914), (100, 915)] {
            let (expr, hidden) = gates(leaves, true, seed);
            let (maps, small) = found(&expr, "block");
            assert_eq!(maps.of[..hidden.len()], hidden, "{leaves} {seed}");
            assert!(small.flat().nodes[..hidden.len()].iter().all(|n| matches!(&n.what, What::Table(t) if t.source().size() * t.target().size() <= 8)));
            assert_eq!(law(&small, "block"), law(&expr, "block"));
            let (random, _) = gates(leaves, false, seed);
            for (expr, name) in [(&expr, "label"), (&random, "label"), (&random, "block")] {
                let (maps, small) = found(expr, name);
                let all = if name == "label" { hidden.len() } else { hidden.len() - 1 };
                assert!(maps.of[..all].iter().all(is_everything), "{name}");
                assert_eq!(law(&small, name), law(expr, name));
                assert!(name == "block" || rebuilt_is_shared(expr, &small, all));
            }
            if leaves <= 4 {
                assert_eq!(law(&small, "block"), eager(&expr, "block"));
                assert_eq!(law(&random, "label"), eager(&random, "label"));
            }
        }
    }

    /// The first tables are the same memory.
    fn rebuilt_is_shared(expr: &Expr, small: &Expr, tables: usize) -> bool {
        let (a, b) = (expr.flat(), small.flat());
        a.nodes.iter().zip(&b.nodes).take(tables).all(|(a, b)| matches!((&a.what, &b.what), (What::Table(a), What::Table(b)) if Arc::ptr_eq(a, b)))
    }

    /// All maps for the five wires of a tree with three leaves of three labels, 5^5 choices: every one that is exact
    /// tells apart on every wire what the maps that were found do. So these are the coarsest in this tree.
    #[test]
    fn the_maps_of_a_small_tree_are_the_coarsest() {
        let labels = ["0", "1", "2"];
        let mut all: Vec<Partition> = (0..27).map(|c| Partition::by(3, |x| c / 3usize.pow(x as u32) % 3)).collect();
        all.sort();
        all.dedup();
        for seed in 920..924 {
            let g = RefCell::new(ChaCha8Rng::seed_from_u64(seed));
            let mut leaf = |_: usize, end: &Wire| Expr::state(end, &weights(&mut g.borrow_mut(), 3, |_| true));
            // few different rows, so that some points are alike
            let mut gate = |two: &[Wire], end: &Wire| {
                let mut g = g.borrow_mut();
                let kinds = [0, 1].map(|_| weights(&mut g, 3, |_| true));
                let (a, b) = ([0, 1, g.random_range(0..2)], [0, 1, g.random_range(0..2)]);
                Expr::table(two, std::slice::from_ref(end), &(0..9).map(|x| kinds[a[x / 3] & b[x % 3]].clone()).collect::<Vec<_>>())
            };
            let part = tree(3, &labels, &mut leaf, &mut gate).unwrap();
            let last = Expr::table(part.to(), &[bit("y")], &[0, 1, 1].map(|k: usize| (0..2).map(|y| rat_int((y == k) as i64)).collect::<Vec<_>>())).unwrap();
            let expr = Expr::then(vec![part, last]).unwrap();
            let (maps, _) = found(&expr, "y");
            assert!(maps.of[..5].iter().any(|m| m.blocks() == 2));
            for code in 0..5usize.pow(5) {
                let mut other = maps.clone();
                (0..5).for_each(|w| other.of[w] = all[code / 5usize.pow(w as u32) % 5].clone());
                let exact = matches!(rebuild(&expr, &other, &mut work()).unwrap(), Rebuilt::Exact(_));
                let finer = other.of.iter().zip(&maps.of).all(|(a, b)| a.refines(b).unwrap());
                assert!(!exact || finer, "{seed} {code}");
            }
        }
    }

    /// A state that a `repeat` starts from is also read by another table. The state gets the blocks that both need, all
    /// the time. It is one draw, and the answer is that of the whole table.
    #[test]
    fn a_state_that_is_needed_elsewhere() {
        let state = |name: &str| wire(name, &["a", "b", "c", "d"]).unwrap();
        let r = |n: i64| Rational::new(n.into(), 4.into());
        // ab | cd is kept by the step, and so is ac | bd
        let step = [[2, 1, 1, 0], [0, 3, 0, 1], [1, 0, 2, 1], [0, 1, 0, 3]].map(|row| row.map(r).to_vec());
        let read = |from: &str, to: &str, f: fn(usize) -> usize| Expr::table(&[state(from)], &[bit(to)], &(0..4).map(|x| (0..2).map(|y| rat_int((f(x) == y) as i64)).collect()).collect::<Vec<_>>()).unwrap();
        let both = Expr::table(&[bit("u"), bit("v")], &[bit("y")], &(0..4usize).map(|x| (0..2).map(|y| rat_int((x.count_ones() as usize % 2 == y) as i64)).collect()).collect::<Vec<_>>()).unwrap();
        let build = |early: fn(usize) -> usize| {
            Expr::then(vec![
                Expr::state(&state("x"), &[2, 1, 0, 1].map(r)).unwrap(),
                Expr::pick(&[state("x")], &[("l", "x"), ("r", "x")]).unwrap(),
                Expr::beside(vec![Expr::repeat(Expr::table(&[state("l")], &[state("l")], &step).unwrap(), 3).unwrap(), read("r", "v", early)]).unwrap(),
                Expr::beside(vec![read("l", "u", |x| x / 2), Expr::identity(&[bit("v")]).unwrap()]).unwrap(),
                both.clone(),
            ])
            .unwrap()
        };
        for (early, blocks) in [((|x| x / 2) as fn(usize) -> usize, 2), (|x| x % 2, 4), (|x| (x == 0) as usize, 4), (|_| 0, 2)] {
            let expr = build(early);
            let (maps, small) = found(&expr, "y");
            assert_eq!((maps.of[0].blocks(), &maps.of[0]), (blocks, &maps.of[1]));
            assert_eq!(law(&small, "y"), eager(&expr, "y"));
            let done = compile(&Program::Expr(expr.clone()), &Question::about(&["y"]), Mode::On, &mut work()).unwrap();
            let Certificate::Reduced(record) = done.certificate else { panic!("maps are switched on") };
            assert!(matches!(crate::recheck::replay(&record.text(&mut work()).unwrap()), Verdict::Accepted(_)));
            // It is one draw, so it is never cut in two.
            assert_eq!(cut(&small, 4).unwrap_err().code, Code::Unsupported);
        }
        // A `repeat` in the step of another one. The table after it swaps b and c, so {a, b} needs all points, and without it two blocks do.
        let table = Expr::table(&[state("l")], &[state("l")], &step).unwrap();
        for (swap, blocks) in [(true, 4), (false, 2)] {
            let after = |x: usize| if swap { [0, 2, 1, 3][x] } else { x };
            let after = Expr::table(&[state("l")], &[state("l")], &(0..4).map(|x| (0..4).map(|y| rat_int((after(x) == y) as i64)).collect()).collect::<Vec<_>>()).unwrap();
            let body = Expr::then(vec![Expr::repeat(table.clone(), 2).unwrap(), after]).unwrap();
            let expr = Expr::then(vec![Expr::state(&state("l"), &[2, 1, 0, 1].map(r)).unwrap(), Expr::repeat(body, 3).unwrap(), read("l", "u", |x| x / 2)]).unwrap();
            let (maps, small) = found(&expr, "u");
            assert_eq!(maps.of[0].blocks(), blocks);
            assert_eq!(law(&small, "u"), eager(&expr, "u"));
        }
    }

    fn rules(parts: &[Part]) {
        let mut used = vec![0; parts.len()];
        for (k, part) in parts.iter().enumerate() {
            assert!(part.uses.iter().all(|&u| u < k && parts[u].at.starts_with(&part.at) && parts[u].at != part.at));
            assert!(part.uses.windows(2).all(|w| parts[w[0]].at < parts[w[1]].at));
            part.uses.iter().for_each(|&u| used[u] += 1);
        }
        assert!(used[..parts.len() - 1].iter().all(|&n| n == 1) && *used.last().unwrap() == 0);
        assert_eq!(parts.last().unwrap().at, Vec::<usize>::new());
    }

    /// The pieces have the law of the whole, whatever their size, and follow the rules of the record.
    #[test]
    fn pieces_have_the_law_of_the_whole() {
        for leaves in [1, 2, 3, 7, 12] {
            let (expr, _) = gates(leaves, true, 930);
            let (_, small) = found(&expr, "block");
            let whole = law(&small, "block");
            for most in 3..=2 * leaves + 1 {
                let parts = cut(&small, most).unwrap();
                rules(&parts);
                assert_eq!(parts.len() == 1, most >= 2 * leaves, "{leaves} {most}");
                let tables = |k: usize| piece(&small, &parts, k, &vec![vec![rat_int(1), rat_int(0)]; k]).unwrap().flat().nodes.len();
                assert!((0..parts.len()).all(|k| tables(k) <= most && (k + 1 == parts.len() || tables(k) >= (most - 1) / 2)));
                assert_eq!(in_pieces(&small, "block", &parts), whole);
            }
        }
        // a gate with two inputs and its end do not fit into two tables
        assert_eq!(cut(&gates(4, true, 930).0, 2).unwrap_err().code, Code::Unsupported);
    }

    /// 1,024 leaves in eight or more proofs, each of which can be read. No table has more than eight numbers.
    #[test]
    fn a_large_tree_in_pieces() {
        let given = Case::read("tree/mod8/n1024/s900/parity").unwrap().make().unwrap();
        let expr = given.program.expr().unwrap();
        let (maps, small) = found(expr, "parity");
        assert!(maps.of[..2_047].iter().all(|m| (m.points(), m.blocks()) == (8, 2)));
        let parts = cut(&small, 256).unwrap();
        rules(&parts);
        assert!(parts.len() >= 8);
        assert_eq!(in_pieces(&small, "parity", &parts), law(&small, "parity"));
    }

    /// A chain is cut so that the text of every proof can be read back, with the lines around it.
    #[test]
    fn a_deep_expression_can_be_read_in_pieces() {
        let step = |end: &str| Expr::table(&[bit("a"), bit("b")], &[bit(end)], &(0..4usize).map(|x| (0..2).map(|y| rat_int((x.count_ones() as usize % 2 == y) as i64)).collect()).collect::<Vec<_>>()).unwrap();
        let draw = |name: &str, n: i64| Expr::state(&bit(name), &[Rational::new(n.into(), 7.into()), Rational::new((7 - n).into(), 7.into())]).unwrap();
        let chain = (0..200).fold(draw("a", 3), |all, k| Expr::then(vec![Expr::beside(vec![all, draw("b", 1 + k % 6)]).unwrap(), step("a")]).unwrap());
        let parts = cut(&chain, usize::MAX - 1).unwrap();
        rules(&parts);
        assert!((7..=9).contains(&parts.len()), "{}", parts.len());
        for k in 0..parts.len() {
            let model = piece(&chain, &parts, k, &vec![vec![rat_int(1), rat_int(0)]; k]).unwrap();
            let line = format!(r#"{{"proof":{{"model":{{"finite":{}}}}}}}"#, model.to_json());
            assert!(serde_json::from_str::<serde_json::Value>(&line).is_ok(), "{k}");
        }
        assert!(serde_json::from_str::<serde_json::Value>(&chain.to_json().to_string()).is_err());
        assert_eq!(in_pieces(&chain, "a", &parts), law(&chain, "a"));
    }
}
