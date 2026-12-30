//! Separate checks. The answers here are worked out again from the brief, mostly by trying
//! everything, and then compared with what the other files say.
//!
//! The first half does not call the code that it checks. It uses the file format of `record.rs`,
//! and exact fractions. The second half calls the other files and compares. What was tried, and
//! what is not checked, is in `REVIEW.md`.

use crate::record::{refuse, require, structure, Certificate, Code, Graph, Manifest, Origin, Outcome, Record, Stage, Status, Summary, Written, FORMAT};
use iprob::{rat_int, Rational};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

fn wrong<T>(what: impl std::fmt::Display) -> Outcome<T> {
    refuse(Code::BadCertificate, what)
}

fn sure(holds: bool, what: impl std::fmt::Display) -> Outcome<()> {
    if holds { Ok(()) } else { wrong(what) }
}

// ---------------------------------------------------------------------------------------------
// Permutations as lists of images. `p[i]` is where `i` goes.

type Images = Vec<usize>;

/// Every permutation of `n` places, in order. There are 40,320 for 8 places.
fn every(n: usize) -> Vec<Images> {
    fn go(left: &mut Vec<usize>, start: &mut Images, out: &mut Vec<Images>) {
        if left.is_empty() {
            out.push(start.clone());
        }
        for k in 0..left.len() {
            let it = left.remove(k);
            start.push(it);
            go(left, start, out);
            start.pop();
            left.insert(k, it);
        }
    }
    let mut out = vec![];
    go(&mut (0..n).collect(), &mut vec![], &mut out);
    out
}

fn is_permutation(p: &[usize], n: usize) -> bool {
    p.len() == n && p.iter().collect::<BTreeSet<_>>().len() == n && p.iter().all(|&i| i < n)
}

/// `first`, then `next`.
fn after(next: &[usize], first: &[usize]) -> Images {
    first.iter().map(|&i| next[i]).collect()
}

fn back(p: &[usize]) -> Images {
    let mut out = vec![0; p.len()];
    p.iter().enumerate().for_each(|(i, &j)| out[j] = i);
    out
}

/// Everything that can be made from the generators. Only for few places.
fn closure(n: usize, generators: &[Images]) -> BTreeSet<Images> {
    let start: Images = (0..n).collect();
    let (mut found, mut left) = (BTreeSet::from([start.clone()]), vec![start]);
    while let Some(p) = left.pop() {
        for q in generators {
            let made = after(q, &p);
            if found.insert(made.clone()) {
                left.push(made);
            }
        }
    }
    found
}

/// The group of each point, numbered as they first appear, if `pairs` are put together.
fn joined(n: usize, pairs: impl Iterator<Item = (usize, usize)>) -> Vec<usize> {
    let mut group: Vec<usize> = (0..n).collect();
    for (i, j) in pairs {
        let (keep, gone) = (group[i], group[j]);
        group.iter_mut().filter(|g| **g == gone).for_each(|g| *g = keep);
    }
    numbered(&group)
}

pub fn numbered<K: PartialEq>(keys: &[K]) -> Vec<usize> {
    let mut seen: Vec<&K> = vec![];
    let mut place = |key| {
        seen.iter().position(|&k| k == key).unwrap_or_else(|| {
            seen.push(key);
            seen.len() - 1
        })
    };
    keys.iter().map(&mut place).collect()
}

fn orbits(n: usize, permutations: &[Images]) -> Vec<usize> {
    joined(n, permutations.iter().flat_map(|p| p.iter().copied().enumerate()))
}

// ---------------------------------------------------------------------------------------------
// Graphs, as a full table of colors.

pub struct Colors {
    pub points: Vec<usize>,
    /// 0 is no edge.
    pub pairs: Vec<Vec<usize>>,
}

impl Colors {
    pub fn new(graph: &Graph) -> Outcome<Self> {
        let n = graph.points.len();
        let mut names = BTreeMap::new();
        let mut pairs = vec![vec![0; n]; n];
        for (i, j, value) in &graph.edges {
            sure(*i < n && *j < n, "an edge goes to a point that is not there")?;
            sure(pairs[*i][*j] == 0, "an edge is there twice")?;
            let next = names.len() + 1;
            pairs[*i][*j] = *names.entry(value.clone()).or_insert(next);
        }
        Ok(Self { points: numbered(&graph.points), pairs })
    }

    fn size(&self) -> usize {
        self.points.len()
    }

    /// The same graph with more colors for its points: twice, each point gets what it sees at all
    /// others, in sorted order. A symmetry keeps that too, so none is lost. It does not split
    /// further when a point is fixed, as the search of the package does.
    pub fn sharper(mut self) -> Self {
        for _ in 0..2 {
            let sees = |i: usize| {
                let mut all: Vec<_> = (0..self.size()).map(|j| (self.pairs[i][j], self.pairs[j][i], self.points[j], i == j)).collect();
                all.sort_unstable();
                (self.points[i], all)
            };
            self.points = numbered(&(0..self.size()).map(sees).collect::<Vec<_>>());
        }
        self
    }

    /// All ordered pairs, also those without an edge.
    pub fn kept_by(&self, p: &[usize]) -> bool {
        let n = self.size();
        (0..n).all(|i| self.points[p[i]] == self.points[i] && (0..n).all(|j| self.pairs[p[i]][p[j]] == self.pairs[i][j]))
    }

    /// Every symmetry, by trying every permutation.
    fn symmetries(&self) -> BTreeSet<Images> {
        every(self.size()).into_iter().filter(|p| self.kept_by(p)).collect()
    }

    /// All places, starting with `first`, each next to an earlier one if there is such a place.
    fn order(&self, first: usize) -> Vec<usize> {
        let mut order = vec![first];
        while order.len() < self.size() {
            let near = |j: &usize| order.iter().any(|&i| self.pairs[i][*j] != 0 || self.pairs[*j][i] != 0);
            let left = || (0..self.size()).filter(|j| !order.contains(j));
            order.push(left().find(near).or_else(|| left().next()).expect("one is left"));
        }
        order
    }

    /// A symmetry that sends `order[k]` to `start[k]` for all `k` that `start` has, or none if
    /// there is none. It fills in the places in this order and only compares colors.
    /// `one` and `two` are colors of the points before and after: a symmetry has to take each point
    /// to one of the same color.
    fn extend(&self, order: &[usize], start: &[usize], [one, two]: [&[usize]; 2], left: &mut u64) -> Outcome<Option<Images>> {
        let fits = |to: &[usize]| {
            let k = to.len() - 1;
            let (i, x) = (order[k], to[k]);
            let pair = |m: usize| self.pairs[order[m]][i] == self.pairs[to[m]][x] && self.pairs[i][order[m]] == self.pairs[x][to[m]];
            !to[..k].contains(&x) && one[i] == two[x] && (0..=k).all(pair)
        };
        // Places at the start that stay where they are fit each other already.
        let stay = if one == two { order.iter().zip(start).take_while(|(i, x)| i == x).count() } else { 0 };
        if !(stay + 1..=start.len()).all(|k| fits(&start[..k])) {
            return Ok(None);
        }
        let mut to = start.to_vec();
        // The next place to try at each depth.
        let mut next = vec![0];
        while let Some(x) = next.last_mut() {
            if to.len() == order.len() {
                let mut out = vec![0; order.len()];
                order.iter().zip(&to).for_each(|(&i, &x)| out[i] = x);
                return Ok(Some(out));
            }
            if *x == order.len() {
                next.pop();
                if !next.is_empty() {
                    to.pop();
                }
                continue;
            }
            to.push(*x);
            *x += 1;
            if *left == 0 {
                return refuse(Code::NodeLimit, "the separate search was stopped, so it is not known whether all symmetries are there");
            }
            *left -= 1;
            if fits(&to) {
                next.push(0);
            } else {
                to.pop();
            }
        }
        Ok(None)
    }
}

impl Colors {
    /// What a symmetry that sends `order[k]` to `start[k]` has to keep. Both sides get colors of
    /// their own for these points, and then every point gets what it sees at all others, until
    /// nothing splits any more. Nothing if the two sides differ, as then there is no symmetry.
    /// This does the same as `refine` in the package, but was written apart from it.
    fn sides(&self, order: &[usize], start: &[usize]) -> Option<[Vec<usize>; 2]> {
        let n = self.size();
        let mut sides = [order, start].map(|fixed| {
            let place = |i| fixed[..start.len()].iter().position(|&j| i == j).map_or(0, |k| k + 1);
            (0..n).map(|i| (n + 1) * self.points[i] + place(i)).collect::<Vec<_>>()
        });
        let mut kinds = 0;
        loop {
            let keys = sides.each_ref().map(|colors| {
                let sees = |i: usize| {
                    let mut all: Vec<_> = (0..n).map(|j| (self.pairs[i][j], self.pairs[j][i], colors[j])).collect();
                    all.sort_unstable();
                    (colors[i], all)
                };
                (0..n).map(sees).collect::<Vec<_>>()
            });
            let mut names: BTreeMap<_, [usize; 2]> = BTreeMap::new();
            (0..2).for_each(|side| keys[side].iter().for_each(|key| names.entry(key).or_default()[side] += 1));
            if names.values().any(|[one, two]| one != two) {
                return None;
            }
            let number: BTreeMap<_, usize> = names.keys().enumerate().map(|(k, key)| (*key, k)).collect();
            sides = keys.each_ref().map(|keys| keys.iter().map(|key| number[key]).collect());
            if number.len() == kinds {
                return Some(sides);
            }
            kinds = number.len();
        }
    }

    /// A symmetry that sends `order[k]` to `start[k]`, or none if there is none.
    fn find(&self, order: &[usize], start: &[usize], left: &mut u64) -> Outcome<Option<Images>> {
        match self.sides(order, start) {
            Some([one, two]) => self.extend(order, start, [&one, &two], left),
            None => Ok(None),
        }
    }
}

/// For more places than can be listed. At level `k` it holds permutations made from the
/// generators that leave the first `k` places of an order alone, one for each place that they
/// send the next one to. Every element is a product of one from each level.
struct Levels {
    order: Vec<usize>,
    /// What makes the permutations of each level.
    makers: Vec<Vec<Images>>,
    held: Vec<BTreeMap<usize, Images>>,
}

impl Levels {
    /// Random products are taken apart and what is missing is added, until 64 in a row add
    /// nothing. If the levels made fewer than the generators, at least every second random
    /// element would show it, so to miss it is very unlikely. What is held is right in any case.
    fn new(order: Vec<usize>, generators: &[Images]) -> Self {
        let n = order.len();
        let held = order.iter().map(|&i| BTreeMap::from([(i, (0..n).collect())])).collect();
        let mut it = Self { makers: vec![vec![]; n], held, order };
        if generators.is_empty() {
            return it;
        }
        let mut mixed: Vec<Images> = generators.iter().cycle().take(generators.len().max(10)).cloned().collect();
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as usize % below
        };
        for p in generators {
            it.add(p.clone());
        }
        let (mut quiet, mut made, mut product) = (0, 0, (0..n).collect::<Images>());
        while quiet < 64 || made < 200 {
            let (i, j) = (random(mixed.len()), random(mixed.len()));
            if i != j {
                let other = if random(2) == 0 { mixed[j].clone() } else { back(&mixed[j]) };
                mixed[i] = if random(2) == 0 { after(&mixed[i], &other) } else { after(&other, &mixed[i]) };
            }
            product = after(&product, &mixed[i]);
            made += 1;
            quiet = if it.add(product.clone()) { 0 } else { quiet + 1 };
        }
        it
    }

    /// What is left of a permutation after the parts that are held are taken off, and the first
    /// level that has no part for it. Nothing if it is a product of what is held.
    fn rest(&self, mut p: Images) -> Option<(usize, Images)> {
        for (k, held) in self.held.iter().enumerate() {
            match held.get(&p[self.order[k]]) {
                Some(q) => p = after(&back(q), &p),
                None => return Some((k, p)),
            }
        }
        None
    }

    /// Add what is missing to make this one. False if nothing was.
    fn add(&mut self, p: Images) -> bool {
        let Some((last, rest)) = self.rest(p) else { return false };
        for k in 0..=last {
            // It leaves the first `last` places alone, so it belongs to all of these levels.
            self.makers[k].push(rest.clone());
            let held = &mut self.held[k];
            let mut left: Vec<usize> = held.keys().copied().collect();
            while let Some(i) = left.pop() {
                for q in &self.makers[k] {
                    if !held.contains_key(&q[i]) {
                        held.insert(q[i], after(q, &held[&i]));
                        left.push(q[i]);
                    }
                }
            }
        }
        true
    }
}

/// How many steps the separate search may take for one certificate.
const STEPS: u64 = 20_000_000;

/// Whether `generators` make every symmetry of the graph.
fn makes_all(colors: &Colors, generators: &[Images]) -> Outcome<()> {
    let n = colors.size();
    if n <= 8 {
        return sure(closure(n, generators) == colors.symmetries(), "the generators do not make all symmetries");
    }
    let order = colors.order(0);
    let levels = Levels::new(order.clone(), generators);
    let mut left = STEPS;
    for k in 0..n {
        let [one, _] = colors.sides(&order, &order[..k]).expect("both sides are the same");
        for x in 0..n {
            // Where place `k` can go if the ones before it stay. What is held is there already.
            if one[x] != one[order[k]] || levels.held[k].contains_key(&x) {
                continue;
            }
            let start = [&order[..k], &[x]].concat();
            if let Some(p) = colors.find(&order, &start, &mut left)? {
                sure(levels.rest(p.clone()).is_none(), format!("the generators do not make the symmetry {p:?}"))?;
            }
        }
    }
    Ok(())
}

fn symmetry(graph: &Graph, generators: &[Images], given: &[usize], unresolved: &[Vec<usize>], complete: bool) -> Outcome<()> {
    let colors = Colors::new(graph)?;
    let n = colors.size();
    for p in generators {
        sure(is_permutation(p, n), format!("{p:?} is not a permutation"))?;
        sure(colors.kept_by(p), format!("{p:?} does not keep the graph"))?;
    }
    sure(given == orbits(n, generators), "the orbits are not those of the generators")?;
    let mut used = BTreeSet::new();
    for cell in unresolved {
        sure(cell.iter().all(|&i| i < n && used.insert(i)), "a point that is not known is there twice, or does not exist")?;
        sure(cell.iter().any(|&i| given[i] != given[cell[0]]), "a group that is not known is one orbit")?;
    }
    if complete {
        sure(unresolved.is_empty(), "a complete search leaves nothing unknown")?;
        return makes_all(&colors, generators);
    }
    // What is not in `unresolved` is a claim too: no symmetry connects those orbits.
    let mut left = STEPS;
    for i in 0..n {
        let first = |x: usize| (0..x).all(|y| given[y] != given[x]);
        for x in (0..i).filter(|&x| first(i) && first(x)) {
            if unresolved.iter().any(|cell| cell.iter().any(|&y| given[y] == given[i]) && cell.iter().any(|&y| given[y] == given[x])) {
                continue;
            }
            let found = colors.find(&colors.order(i), &[x], &mut left)?;
            sure(found.is_none(), format!("a symmetry sends {i} to {x}, and the search does not say that it does not know"))?;
        }
    }
    Ok(())
}

/// Find generators in a plain way, to compare the search of the package with. Colors are made
/// sharper once at the start and never again. Then, from the last place of an order to the first,
/// look for a symmetry that leaves all places before it alone and sends it to one that no
/// generator reaches yet. Gives the generators, the steps, and whether it got to the end.
pub fn plain_search(graph: &Graph, steps: u64) -> Outcome<(Vec<Images>, u64, bool)> {
    let colors = Colors::new(graph)?.sharper();
    let n = colors.size();
    let order = if n == 0 { vec![] } else { colors.order(0) };
    let (mut found, mut left): (Vec<Images>, u64) = (vec![], steps);
    // The places that generators connect. All generators so far leave the first `k` places alone.
    let mut reached: Vec<usize> = (0..n).collect();
    for k in (0..n).rev() {
        for x in 0..n {
            if reached[x] == reached[order[k]] || order[..k].contains(&x) {
                continue;
            }
            match colors.extend(&order, &[&order[..k], &[x]].concat(), [&colors.points, &colors.points], &mut left) {
                Ok(None) => {}
                Ok(Some(p)) => {
                    for (i, &j) in p.iter().enumerate().filter(|(i, j)| i != *j) {
                        let (keep, gone) = (reached[i], reached[j]);
                        if keep != gone {
                            reached.iter_mut().filter(|r| **r == gone).for_each(|r| *r = keep);
                        }
                    }
                    found.push(p);
                }
                Err(why) if why.code == Code::NodeLimit => return Ok((found, steps - left, false)),
                Err(why) => return Err(why),
            }
        }
    }
    Ok((found, steps - left, true))
}

// ---------------------------------------------------------------------------------------------
// Programs, tables and partitions.

fn number(text: &str) -> Outcome<Rational> {
    // The library refuses a denominator of zero.
    text.parse().or_else(|_| wrong(format!("`{text}` is not an exact number")))
}

struct Tree {
    inputs: usize,
    nodes: Vec<[usize; 2]>,
    gates: Vec<u8>,
    rates: [Rational; 2],
}

impl Tree {
    fn read(w: &Written) -> Outcome<Self> {
        sure(!w.nodes.is_empty() && w.nodes.len() == w.gates.len(), "not one gate for each node")?;
        sure(w.gates.iter().all(|&g| g < 16), "a gate has a number above 15")?;
        let earlier = |(k, node): (usize, &[usize; 2])| node.iter().all(|&i| i < w.inputs + k);
        sure(w.nodes.iter().enumerate().all(earlier), "a node uses a later one")?;
        let rates = [number(&w.rates[0])?, number(&w.rates[1])?];
        sure(rates.iter().all(|r| *r >= rat_int(0) && *r <= rat_int(1)), "a rate is not between 0 and 1")?;
        Ok(Self { inputs: w.inputs, nodes: w.nodes.clone(), gates: w.gates.clone(), rates })
    }

    /// The root for one row. The first input is the highest bit of the number of the row.
    fn root(&self, row: usize) -> usize {
        let mut values: Vec<usize> = (0..self.inputs).map(|i| row >> (self.inputs - 1 - i) & 1).collect();
        for (node, gate) in self.nodes.iter().zip(&self.gates) {
            let entry = 2 * values[node[0]] + values[node[1]];
            values.push(usize::from(*gate) >> entry & 1);
        }
        values[values.len() - 1]
    }

    /// Flip the output of a node, and every side of a gate that uses it.
    fn flip(&mut self, node: usize) -> Outcome<()> {
        sure(node < self.nodes.len(), "there is no such node")?;
        // Entry `e` of the new gate is entry `from(e)` of the old one.
        let moved = |gate: u8, from: &dyn Fn(usize) -> usize| (0..4).fold(0, |g, e| g | (gate >> from(e) & 1) << e);
        self.gates[node] = 15 - self.gates[node];
        for k in 0..self.nodes.len() {
            let sides = self.nodes[k].map(|i| usize::from(i == self.inputs + node));
            self.gates[k] = moved(self.gates[k], &|e| e ^ (2 * sides[0] + sides[1]));
        }
        if node + 1 == self.nodes.len() {
            self.rates.swap(0, 1);
        }
        Ok(())
    }
}

/// The most inputs for which every row is tried.
const WIDEST: usize = 16;

fn transport(from: &Written, to: &Written, key: &str, blocks: [usize; 2]) -> Outcome<()> {
    let (one, two) = (Tree::read(from)?, Tree::read(to)?);
    sure(one.inputs == two.inputs, "the programs have different inputs")?;
    if one.inputs > WIDEST {
        return refuse(Code::TooLarge, "too many inputs to try every row");
    }
    sure(blocks == [0, 1] || blocks == [1, 0], "the two rates do not go to two places")?;
    let roots: Vec<usize> = (0..1 << one.inputs).map(|row| two.root(row)).collect();
    sure(roots.iter().map(usize::to_string).collect::<String>() == key, "the key is not the table of the second program")?;
    sure(roots[0] == 0, "the key does not start with 0")?;
    for (row, &root) in roots.iter().enumerate() {
        sure(blocks[one.root(row)] == root, format!("row {row} goes to the wrong place"))?;
    }
    sure((0..2).all(|b| one.rates[b] == two.rates[blocks[b]]), "a rate goes to the wrong place")
}

fn flips(from: &Written, to: &Written, nodes: &[usize]) -> Outcome<()> {
    let (mut one, two) = (Tree::read(from)?, Tree::read(to)?);
    nodes.iter().try_for_each(|&k| one.flip(k))?;
    sure(one.inputs == two.inputs && one.nodes == two.nodes, "the programs are wired differently")?;
    sure(one.gates == two.gates, "a gate is not what the flips make")?;
    sure(one.rates == two.rates, "a rate is not where the flips put it")
}

fn read_table(rows: &[Vec<String>]) -> Outcome<Vec<Vec<Rational>>> {
    sure(rows.windows(2).all(|two| two[0].len() == two[1].len()), "the rows are not equally long")?;
    rows.iter().map(|row| row.iter().map(|text| number(text)).collect()).collect()
}

/// Refuses blocks that are not numbered as they first appear. Gives how many there are.
fn read_blocks(blocks: &[usize], points: usize) -> Outcome<usize> {
    sure(blocks.len() == points, "not one block for each point")?;
    sure(numbered(blocks) == blocks, "the blocks are not numbered as they first appear")?;
    Ok(blocks.iter().max().map_or(0, |b| b + 1))
}

/// The total of each row over the points of each block.
fn totals(rows: &[Vec<Rational>], blocks: &[usize], count: usize) -> Vec<Vec<Rational>> {
    let total = |row: &Vec<Rational>, b| row.iter().zip(blocks).filter(|(_, c)| **c == b).map(|(x, _)| x).fold(rat_int(0), |sum, x| sum + x);
    rows.iter().map(|row| (0..count).map(|b| total(row, b)).collect()).collect()
}

fn factor(rows: &[Vec<Rational>], blocks: &[usize], reduced: &[Vec<Rational>], count: usize) -> Outcome<()> {
    sure(reduced.len() == count, "not one row for each block")?;
    let differs = (0..rows.len()).find(|&x| rows[x] != reduced[blocks[x]]);
    sure(differs.is_none(), format!("row {differs:?} is not the row of its block"))
}

/// Check a certificate from what is in it alone. An error with [`Code::NodeLimit`] or
/// [`Code::TooLarge`] says that it could not be checked, and not that it is wrong.
pub fn accept(certificate: &Certificate) -> Outcome<()> {
    match certificate {
        Certificate::Symmetry { graph, generators, orbits, unresolved, complete, .. } => symmetry(graph, generators, orbits, unresolved, *complete),
        Certificate::Transport { from, to, key, blocks } => transport(from, to, key, *blocks),
        Certificate::Flips { from, to, flips: nodes } => flips(from, to, nodes),
        Certificate::Factor { rows, blocks, reduced } => {
            let count = read_blocks(blocks, rows.len())?;
            factor(&read_table(rows)?, blocks, &read_table(reduced)?, count)
        }
        Certificate::Lumped { rows, blocks, reduced } => {
            let (table, count) = (read_table(rows)?, read_blocks(blocks, rows.len())?);
            sure(table.iter().all(|row| row.len() == table.len()), "a chain needs as many columns as rows")?;
            factor(&totals(&table, blocks, count), blocks, &read_table(reduced)?, count)
        }
        Certificate::NotAFactor { rows, blocks, points: [x, y], output } => {
            read_blocks(blocks, rows.len())?;
            let table = read_table(rows)?;
            sure(*x < table.len() && *y < table.len() && *output < table[0].len(), "the witness is not in the table")?;
            sure(blocks[*x] == blocks[*y], "the two points are not in one block")?;
            sure(table[*x][*output] != table[*y][*output], "the two points do not differ there")
        }
        Certificate::Incomparable { one, other, first, second } => {
            read_blocks(one, one.len())?;
            read_blocks(other, one.len())?;
            sure(first.iter().chain(second).all(|&i| i < one.len()), "a point is not there")?;
            let same = |ids: &[usize], [i, j]: [usize; 2]| ids[i] == ids[j];
            sure(same(one, *first) && !same(other, *first), "the first two points do not show it")?;
            sure(!same(one, *second) && same(other, *second), "the last two points do not show it")
        }
    }
}

fn not_checked(why: &crate::record::Refusal) -> bool {
    matches!(why.code, Code::NodeLimit | Code::TooLarge | Code::NotBuilt)
}

// ---------------------------------------------------------------------------------------------
// The four bits again, by another way.

/// How often the answer was no and yes, for each row.
type Seen = [[u32; 2]; 16];

/// The value of a table at a row. The first row is the highest bit.
fn on(table: u16, row: usize) -> bool {
    table & (0x8000 >> row) != 0
}

/// All tables that some program makes, without making a program. Write the 16 values as a square,
/// with A and B down and C and D across. A program can only do this if the square has at most
/// two different rows and at most two different columns. The other way round, two kinds of rows
/// give the first gate, two kinds of columns the second, and these decide the value.
fn squares() -> Vec<u16> {
    let few = |lines: [u16; 4]| lines.iter().collect::<BTreeSet<_>>().len() <= 2;
    let rows = |t: u16| [12, 8, 4, 0].map(|shift| t >> shift & 15);
    let columns = |t: u16| [0, 1, 2, 3].map(|c| (0..4).fold(0, |n, r| 2 * n + u16::from(on(t, 4 * r + c))));
    (0..=u16::MAX).filter(|&t| few(rows(t)) && few(columns(t))).collect()
}

/// The two rates, and the product of the chances of all answers seen, over one denominator.
fn fitted(table: u16, seen: &Seen) -> ([Rational; 2], Rational) {
    let mut counts = [[0u32; 2]; 2];
    for (row, answers) in seen.iter().enumerate() {
        (0..2).for_each(|a| counts[usize::from(on(table, row))][a] += answers[a]);
    }
    let whole = |n: u32| num_bigint::BigInt::from(n);
    let rates = counts.map(|[no, yes]| Rational::new(whole(2 * yes + 1), whole(2 * (no + yes) + 2)));
    let (mut up, mut down) = (whole(1), whole(1));
    for [no, yes] in counts {
        up *= whole(2 * no + 1).pow(no) * whole(2 * yes + 1).pow(yes);
        down *= whole(2 * (no + yes) + 2).pow(no + yes);
    }
    (rates, Rational::new(up, down))
}

struct Best {
    keys: Vec<u16>,
    score: Rational,
    predictions: Vec<Rational>,
}

/// The best of all partitions. Ties go to the smallest key.
fn best(squares: &[u16], seen: &Seen) -> Best {
    let scored: Vec<_> = squares.iter().filter(|&&t| !on(t, 0)).map(|&t| (t, fitted(t, seen).1)).collect();
    let score = scored.iter().map(|(_, s)| s).max().expect("there are tables").clone();
    let keys: Vec<u16> = scored.into_iter().filter(|(_, s)| *s == score).map(|(t, _)| t).collect();
    let rates = fitted(keys[0], seen).0;
    Best { predictions: (0..16).map(|row| rates[usize::from(on(keys[0], row))].clone()).collect(), keys, score }
}

fn text(table: u16) -> String {
    (0..16).map(|row| if on(table, row) { '1' } else { '0' }).collect()
}

fn texts(numbers: &[Rational]) -> Vec<String> {
    numbers.iter().map(Rational::to_string).collect()
}

/// Work out the answer of a record again from its settings alone. False if there is no other way
/// here, so that the record only rests on being run again and on its certificates.
fn recount(record: &Record) -> Outcome<bool> {
    let same = |what: &str, want: Value| {
        let got = &record.result[what];
        sure(*got == want, format!("`{what}` is {got}, and here it is {want}"))
    };
    if record.status != Status::Complete {
        return Ok(false);
    }
    match record.id.as_str() {
        "demo/first" | "demo/second" | "demo/crossing" => {
            let seen: Seen = serde_json::from_value(record.settings["counts"].clone())?;
            let found = best(&squares(), &seen);
            same("best", json!(found.keys.iter().map(|&t| text(t)).collect::<Vec<_>>()))?;
            same("score", json!(found.score.to_string()))?;
            same("predictions", json!(texts(&found.predictions)))?;
            let chosen = Tree::read(&serde_json::from_value(record.result["chosen"].clone())?)?;
            sure((0..16).all(|row| chosen.rates[chosen.root(row)] == found.predictions[row]), "the program does not predict this")?;
            Ok(true)
        }
        "demo/fixed" => {
            let seen: Seen = serde_json::from_value(record.settings["counts"].clone())?;
            let rates: [String; 2] = serde_json::from_value(record.settings["rates"].clone())?;
            let rates = [number(&rates[0])?, number(&rates[1])?];
            let score = |t: u16| {
                let chance = |row: usize, answer: usize| if answer == 1 { rates[usize::from(on(t, row))].clone() } else { rat_int(1) - &rates[usize::from(on(t, row))] };
                (0..32).fold(rat_int(1), |all, k| all * chance(k / 2, k % 2).pow(seen[k / 2][k % 2] as i32))
            };
            for (merged, keys, name) in [(false, "best", "score"), (true, "best_if_merged", "score_if_merged")] {
                let all: Vec<_> = squares().into_iter().filter(|&t| !merged || !on(t, 0)).map(|t| (t, score(t))).collect();
                let top = all.iter().map(|(_, s)| s).max().expect("there are tables").clone();
                same(name, json!(top.to_string()))?;
                same(keys, json!(all.iter().filter(|(_, s)| *s == top).map(|(t, _)| text(*t)).collect::<Vec<_>>()))?;
            }
            Ok(true)
        }
        "demo/orbits" => {
            // Turn the text of each row around until it comes back, and take the smallest.
            let turns = |x: usize| (0..4).map(|k| (x << k | x >> (4 - k)) & 15).min();
            let ids = numbered(&(0..16).map(turns).collect::<Vec<_>>());
            same("orbits_of_rows", json!(ids.iter().max().map(|b| b + 1)))?;
            same("orbit_of_each_row", json!(ids))?;
            Ok(true)
        }
        // Eight inputs, two halves of four. With a constant left out there are 259 ways to cut the
        // rows of a half, and as above the root is one half alone or one of 10 / 2 gates.
        id if id.starts_with("models/whole/") => {
            let halves = squares().len() / 2 - 1;
            let last = record.result["ways"].as_array().and_then(|ways| ways.last());
            sure(last.is_some_and(|way| way["fits"] == 1 + 2 * halves + 5 * halves * halves), "another number of functions was fitted than there are")?;
            Ok(true)
        }
        id if id.starts_with("learners/") && record.result["models"].is_object() => learned(record).map(|()| true),
        _ => Ok(false),
    }
}

/// The order that decides between models of equal loss and size.
const MODELS: [&str; 8] = ["constant", "single", "count", "grouped", "table", "fixed", "proposed", "tree"];

/// The chance of yes from a model as it is written, and the bytes it takes if that is easy to say:
/// 2 for a reference, 1 for a gate or a count, 8 for a chance.
type Read = (Box<dyn Fn(&[bool]) -> f64>, Option<usize>);

fn read_model(name: &str, model: &Value) -> Outcome<Read> {
    fn down(at: &Value, row: &[bool]) -> f64 {
        match at.as_array() {
            Some(split) => down(&split[1 + usize::from(row[split[0].as_u64().unwrap_or(u64::MAX) as usize])], row),
            None => at.as_f64().unwrap_or(f64::NAN),
        }
    }
    let list = |value: &Value| -> Outcome<Vec<usize>> { Ok(serde_json::from_value(value.clone())?) };
    let rates = |value: &Value| -> Outcome<[f64; 2]> { Ok(serde_json::from_value(value.clone())?) };
    Ok(match name {
        "constant" => {
            let chance: f64 = serde_json::from_value(model.clone())?;
            (Box::new(move |_| chance), Some(8))
        }
        "single" => {
            let (input, rates) = (model["input"].as_u64().unwrap_or(u64::MAX) as usize, rates(&model["rates"])?);
            (Box::new(move |row| rates[usize::from(row[input])]), Some(2 + 16))
        }
        "tree" => {
            let model = model.clone();
            (Box::new(move |row| down(&model, row)), None)
        }
        "fixed" | "proposed" | "true_wiring" => {
            let nodes: Vec<[usize; 2]> = serde_json::from_value(model["wiring"]["nodes"].clone())?;
            let (gates, rates) = (list(&model["gates"])?, rates(&model["rates"])?);
            let bytes = 4 * nodes.len() + gates.len() + 16;
            let chance = move |row: &[bool]| {
                let mut values: Vec<usize> = row.iter().map(|&on| usize::from(on)).collect();
                for ([l, r], gate) in nodes.iter().zip(&gates) {
                    values.push(gate >> (2 * values[*l] + values[*r]) & 1);
                }
                rates[values[values.len() - 1]]
            };
            (Box::new(chance), Some(bytes))
        }
        _ => {
            let groups: Vec<Vec<usize>> = serde_json::from_value(model["groups"].clone())?;
            let lines: Vec<String> = serde_json::from_value(model["seen"].clone())?;
            let mut seen = BTreeMap::new();
            for line in &lines {
                let words: Vec<&str> = line.split(' ').collect();
                let count = |k: usize| words.get(k).and_then(|word| word.parse::<f64>().ok());
                let (Some(no), Some(yes)) = (count(1), count(2)) else { return wrong(format!("`{line}` is not a line of counts")) };
                seen.insert(words[0].to_string(), (yes + 0.5) / (no + yes + 1.0));
            }
            let bytes = 2 * groups.iter().map(Vec::len).sum::<usize>() + (groups.len() + 8) * seen.len();
            let chance = move |row: &[bool]| {
                let on = |group: &Vec<usize>| char::from_digit(group.iter().filter(|&&i| row[i]).count() as u32, 36).unwrap_or('?');
                seen.get(&groups.iter().map(on).collect::<String>()).copied().unwrap_or(0.5)
            };
            (Box::new(chance), Some(bytes))
        }
    })
}

/// The choice again from the numbers in the record, and the test loss of every model that is
/// written out. The test rows are made again by `samples`, so those are not checked here.
fn learned(record: &Record) -> Outcome<()> {
    let models = &record.result["models"];
    let score = |name: &str| (models[name]["validation"]["bits"].as_f64().unwrap_or(f64::NAN), models[name]["bytes"].as_u64());
    sure(models.as_object().is_some_and(|all| all.len() == MODELS.len()) && MODELS.iter().all(|name| score(name).0.is_finite() && score(name).1.is_some()), "a model or its score is missing")?;
    let low = MODELS.iter().map(|name| score(name).0).fold(f64::INFINITY, f64::min);
    let choice = MODELS.iter().filter(|name| score(name).0 <= low + 1e-12).min_by_key(|name| score(name).1).expect("one is lowest");
    sure(record.result["selected"] == **choice, format!("`{choice}` should have been selected"))?;
    sure(record.result["selected_test"] == models[*choice]["test"], "the test loss of the selected model is that of another one")?;
    let settings: crate::samples::Settings = serde_json::from_value(record.settings["rows"].clone())?;
    let test = crate::samples::make(&settings)?.splits.test;
    let known = &record.result["oracle"]["true_wiring"];
    for (name, fitted) in MODELS.iter().map(|name| (*name, &models[*name])).chain([("true_wiring", known)]) {
        if fitted["model"].is_null() {
            continue;
        }
        let (chance, bytes) = read_model(name, &fitted["model"])?;
        sure(bytes.is_none_or(|n| fitted["bytes"] == n), format!("{name} takes {bytes:?} bytes"))?;
        let (mut row, mut bits) = (vec![], 0.0);
        for r in 0..test.count() {
            test.read(r, &mut row);
            let yes = test.answer()[r / 64] >> (r % 64) & 1 == 1;
            bits -= if yes { chance(&row) } else { 1.0 - chance(&row) }.log2();
        }
        let (mine, theirs) = (bits / test.count() as f64, fitted["test"]["bits"].as_f64().unwrap_or(f64::NAN));
        sure((mine - theirs).abs() < 1e-9, format!("the test loss of {name} is {mine} and not {theirs}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// From here on the other files are called.

/// Check a finished run. The records must be the ones that were written, there must be one for
/// each case, the answers that can be worked out in another way must be the same there, a second
/// run must give the same, and every certificate must hold.
pub fn verify(directory: &Path) -> Outcome<()> {
    let read = |name: &str| std::fs::read_to_string(directory.join(name));
    let manifest: Manifest = serde_json::from_str(&read("manifest.json")?)?;
    require(manifest.format == FORMAT, format!("the format is {} and not {FORMAT}", manifest.format))?;
    if !directory.join("summary.json").exists() {
        return refuse(Code::Broken, "there is no summary.json, so this run did not end");
    }
    let summary: Summary = serde_json::from_str(&read("summary.json")?)?;
    require(summary.records == crate::bench::sha256(&directory.join("records.jsonl"))?, "records.jsonl is not the file that was written")?;
    require(summary.manifest == crate::bench::sha256(&directory.join("manifest.json"))?, "manifest.json is not the file that was written")?;
    if manifest.files != crate::bench::files()? {
        println!("The files here are not those of the run, so a difference can come from that.");
    }
    let records = read("records.jsonl")?.lines().map(serde_json::from_str).collect::<Result<Vec<Record>, _>>()?;
    require(records.iter().map(|r| &r.id).eq(&manifest.cases), "the records are not about the cases of the manifest")?;
    let mut statuses = BTreeMap::new();
    records.iter().for_each(|r| *statuses.entry(r.status).or_insert(0) += 1);
    require(statuses == summary.statuses, "the summary counts other statuses than the records")?;
    let (mut bad, mut again, mut stopped, mut held, mut unchecked, mut recounted) = (0, 0, 0, 0, 0, 0);
    for record in &records {
        let mut say = |what: String| {
            println!("{}: {what}", record.id);
            bad += 1;
        };
        if record.format != FORMAT || (record.status == Status::Complete) != record.refusal.is_none() {
            say("the format or the reason does not fit the status".into());
        }
        // The clock decides where these end, so they need not come out the same.
        let clock = |r: &Record| r.status == Status::TimedOut || r.refusal.as_ref().is_some_and(|r| r.code == Code::TimeLimit);
        if clock(record) {
            stopped += 1;
        } else {
            let second = crate::bench::process(&record.id, &manifest.limits)?;
            if serde_json::to_string(&second.lasting())? == serde_json::to_string(&record.lasting())? {
                again += 1;
            } else if clock(&second) {
                say("the second run took too long, so it is not known whether it gives the same".into());
            } else {
                say("a second run gave something else".into());
            }
        }
        match recount(record) {
            Ok(done) => recounted += usize::from(done),
            Err(why) => say(format!("the answer is wrong: {}", why.detail)),
        }
        for (k, certificate) in record.certificates.iter().enumerate() {
            match accept(certificate) {
                Ok(()) => held += 1,
                Err(why) if not_checked(&why) => {
                    println!("{}: certificate {k} was not checked: {}", record.id, why.detail);
                    unchecked += 1;
                }
                Err(why) => say(format!("certificate {k} is wrong: {}", why.detail)),
            }
        }
    }
    println!("{} records: {again} came out the same again, {stopped} were stopped by the clock.", records.len());
    println!("The answers of {recounted} were also worked out in another way.");
    println!("Certificates: {held} hold, {unchecked} were not checked.");
    require(bad == 0, format!("{bad} things are wrong"))?;
    require(unchecked == 0, "nothing is wrong, but not every certificate was checked")
}

/// An answer that is not there because the function is still empty, apart from a real refusal.
fn built<T>(answer: iprob_symmetry::Result<T>) -> Outcome<T> {
    match answer {
        Err(iprob_symmetry::Error::Unsupported(what)) if what.contains("not built") => refuse(Code::NotBuilt, what),
        other => Ok(other?),
    }
}

/// Small random numbers for test cases, from the library that the rest uses too.
fn random(seed: u64) -> impl FnMut(usize) -> usize {
    let mut g = crate::data::random(seed, crate::data::Stream::Search);
    move |below| rand::Rng::random_range(&mut g, 0..below)
}

fn graph(points: &[usize], edges: impl IntoIterator<Item = (usize, usize, usize)>) -> Graph {
    let edges = edges.into_iter().map(|(i, j, value)| (i, j, value.to_string())).collect();
    Graph { points: points.iter().map(usize::to_string).collect(), edges }
}

/// Both directions of each pair, with the same value.
fn both(pairs: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, usize, usize)> {
    pairs.into_iter().flat_map(|(i, j)| [(i, j, 1), (j, i, 1)]).collect()
}

fn ring(first: usize, size: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..size).map(move |k| (first + k, first + (k + 1) % size))
}

fn forward(pairs: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize, usize)> {
    pairs.map(|(i, j)| (i, j, 1)).collect()
}

/// The same graph with other names for its points. Point `i` is now called `names[i]`.
fn renamed(g: &Graph, names: &[usize]) -> Graph {
    let mut edges: Vec<_> = g.edges.iter().map(|(i, j, value)| (names[*i], names[*j], value.clone())).collect();
    edges.sort_unstable();
    Graph { points: back(names).iter().map(|&i| g.points[i].clone()).collect(), edges }
}

/// Square tables as graphs: a row and a column with the same number are one state.
fn chain(rows: &[[usize; 4]; 4]) -> Graph {
    graph(&[0; 4], (0..16).map(|k| (k / 4, k % 4, rows[k / 4][k % 4])))
}

/// Rows and columns that move on their own. The rows are the first points.
fn layer(rows: &[Vec<usize>]) -> Graph {
    let points: Vec<usize> = (0..rows.len() + rows[0].len()).map(|k| usize::from(k >= rows.len())).collect();
    graph(&points, rows.iter().enumerate().flat_map(|(i, row)| row.iter().enumerate().map(move |(j, &v)| (i, rows.len() + j, v))))
}

/// Graphs that the brief asks for, with at most 8 points, and how many symmetries each has if
/// that is known without a computer.
fn named() -> Vec<(&'static str, Graph, Option<usize>)> {
    let two = || ring(0, 3).chain(ring(3, 4));
    let six = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (2, 5)];
    let names = [5, 2, 6, 0, 3, 1, 4];
    let pairs = |n: usize| (0..n * n).map(move |k| (k / n, k % n));
    vec![
        ("one weight, 7 points", graph(&[0; 7], pairs(7).map(|(i, j)| (i, j, 1))), Some(5040)),
        ("no edges, 8 points", graph(&[0; 8], []), Some(40320)),
        ("weights repeat in pairs", graph(&[0; 6], pairs(6).map(|(i, j)| (i, j, usize::from(i / 2 == j / 2)))), Some(48)),
        ("all weights differ", graph(&[0; 5], pairs(5).map(|(i, j)| (i, j, 5 * i + j))), Some(1)),
        ("ring of 7, one way", graph(&[0; 7], forward(ring(0, 7))), Some(7)),
        ("ring of 8, both ways", graph(&[0; 8], both(ring(0, 8))), Some(16)),
        ("rings of 3 and 4, both ways", graph(&[0; 7], both(two())), Some(48)),
        ("rings of 3 and 4, one way", graph(&[0; 7], forward(two())), Some(12)),
        ("rings of 3 and 4, other names", renamed(&graph(&[0; 7], both(two())), &names), Some(48)),
        ("two rings of 4, both ways", graph(&[0; 8], both(ring(0, 4).chain(ring(4, 4)))), Some(128)),
        ("no symmetry, 6 points", graph(&[0; 6], both(six)), None),
        ("no symmetry, 7 points", graph(&[0; 7], both((0..6).map(|i| (i, i + 1)).chain([(2, 4), (1, 4), (3, 6)]))), None),
        ("cube", graph(&[0; 8], (0..24).map(|k| (k / 3, k / 3 ^ 1 << (k % 3), 1))), Some(48)),
        ("ring of 6 with a loop", graph(&[0; 6], both(ring(0, 6)).into_iter().chain([(0, 0, 1)])), Some(2)),
        ("ring of 6 with two colors of points", graph(&[0, 1, 0, 1, 0, 1], both(ring(0, 6))), Some(6)),
        ("zero is not absent", graph(&[0; 3], [(0, 1, 0), (1, 0, 0)]), Some(2)),
        ("one point", graph(&[0], []), Some(1)),
        ("chain of 4 states", chain(&[[2, 1, 0, 1], [1, 2, 1, 0], [0, 1, 2, 1], [1, 0, 1, 2]]), Some(8)),
        ("layer, 4 by 4", layer(&[vec![1, 1, 0, 0], vec![1, 1, 0, 0], vec![0, 0, 1, 1], vec![0, 0, 1, 1]]), None),
        ("layer, 3 by 5", layer(&[vec![1, 2, 2, 0, 0], vec![2, 1, 2, 0, 0], vec![2, 2, 1, 0, 0]]), Some(12)),
    ]
}

fn relation(g: &Graph) -> Outcome<iprob_symmetry::Relation> {
    Ok(iprob_symmetry::Relation::new(&g.points, g.edges.iter().cloned())?)
}

/// What a search returned, in the form that [`accept`] reads.
pub fn certificate(g: &Graph, found: &iprob_symmetry::SearchResult) -> Certificate {
    Certificate::Symmetry {
        graph: g.clone(),
        generators: found.group().generators().iter().map(|p| p.images().to_vec()).collect(),
        orbits: found.orbits().ids().to_vec(),
        unresolved: found.unresolved().to_vec(),
        nodes: found.nodes(),
        complete: found.status() == iprob_symmetry::Status::Complete,
    }
}

fn search(g: &Graph, nodes: u64) -> Outcome<Certificate> {
    let limits = iprob_symmetry::Limits { nodes, ..Default::default() };
    Ok(certificate(g, &built(iprob_symmetry::automorphisms(&relation(g)?, &limits))?))
}

fn is_complete(c: &Certificate) -> bool {
    matches!(c, Certificate::Symmetry { complete: true, .. })
}

fn good(name: &str, c: &Certificate) -> Outcome<()> {
    accept(c).or_else(|why| refuse(Code::Broken, format!("{name}: {}", why.detail)))
}

/// The search against all permutations, on the graphs of [`named`].
fn solver_named(record: &mut Record) -> Outcome<()> {
    let mut lines = vec![];
    for (name, g, known) in named() {
        let all = Colors::new(&g)?.symmetries();
        require(known.is_none_or(|n| n == all.len()), format!("{name}: {} symmetries were counted here, not {known:?}", all.len()))?;
        require(!name.starts_with("no symmetry") || all.len() == 1, format!("{name}: there is one"))?;
        let found = search(&g, 1_000_000)?;
        require(is_complete(&found), format!("{name}: the search did not end"))?;
        good(name, &found)?;
        let Certificate::Symmetry { nodes, generators, .. } = &found else { unreachable!() };
        lines.push(json!({ "graph": name, "symmetries": all.len(), "generators": generators.len(), "nodes": nodes }));
        record.certificates.push(found);
    }
    record.result = json!({ "graphs": lines });
    Ok(())
}

/// All graphs on 5 points without directions, and random ones with directions, loops and colors.
fn solver_many(record: &mut Record) -> Outcome<()> {
    let pairs: Vec<_> = (0..25).map(|k| (k / 5, k % 5)).filter(|(i, j)| i < j).collect();
    let mut symmetric = 0;
    for code in 0..1024 {
        let g = graph(&[0; 5], both(pairs.iter().enumerate().filter(|(k, _)| code >> k & 1 == 1).map(|(_, &pair)| pair)));
        let found = search(&g, 1_000_000)?;
        require(is_complete(&found), "the search did not end on 5 points")?;
        good(&format!("graph {code} on 5 points"), &found)?;
        symmetric += usize::from(matches!(&found, Certificate::Symmetry { generators, .. } if !generators.is_empty()));
    }
    let mut draw = random(1);
    for k in 0..400 {
        let n = 3 + k % 4;
        let points: Vec<usize> = (0..n).map(|_| draw(4) / 3).collect();
        // Few values, so that some of them have symmetries. Value 0 is no edge.
        let edges: Vec<_> = (0..n * n).map(|e| (e / n, e % n, draw(2 + k % 2))).filter(|e| e.2 > 0).collect();
        let g = graph(&points, edges);
        let found = search(&g, 1_000_000)?;
        require(is_complete(&found), "the search did not end on a random graph")?;
        good(&format!("random graph {k}"), &found)?;
    }
    record.result = json!({ "all_on_5_points": 1024, "with_a_symmetry": symmetric, "random": 400, "agree": true });
    Ok(())
}

/// Stop the search after 0, 1, 2 and more nodes. What it has by then must be right, and it must
/// not say that it is complete if it is not.
fn solver_stopped(record: &mut Record) -> Outcome<()> {
    let (mut stopped, mut lines) = (0, vec![]);
    let all = named();
    for (name, g, _) in all.iter().filter(|(_, g, _)| g.points.len() > 3) {
        let mut ended = None;
        for limit in (0..40).chain([50, 100, 200, 400, 1000, 10_000]) {
            let found = search(g, limit)?;
            good(&format!("{name}, stopped after {limit}"), &found)?;
            let Certificate::Symmetry { nodes, .. } = &found else { unreachable!() };
            require(*nodes <= limit, format!("{name}: {nodes} nodes were visited with a limit of {limit}"))?;
            if is_complete(&found) {
                ended = Some(limit);
                break;
            }
            stopped += 1;
        }
        lines.push(json!({ "graph": name, "ends_with_limit": ended }));
    }
    require(stopped > 0, "no search was stopped, so this shows nothing")?;
    // No time at all. This is the only case where the clock decides, and it always decides the same.
    let limits = iprob_symmetry::Limits { nodes: 1_000_000, time: std::time::Duration::ZERO };
    let g = &all[0].1;
    let found = certificate(g, &built(iprob_symmetry::automorphisms(&relation(g)?, &limits))?);
    good("no time", &found)?;
    record.result = json!({ "stopped": stopped, "graphs": lines, "complete_without_time": is_complete(&found) });
    Ok(())
}

/// The check of a single permutation, against all ordered pairs, for every permutation there is.
/// And what cannot be a result must not become one.
fn generators(record: &mut Record) -> Outcome<()> {
    use iprob_symmetry::{Partition, Permutation, PermutationGroup, SearchResult, Status};
    let (mut tried, mut kept, mut refused) = (0, 0, 0);
    for (name, g, _) in named() {
        let (colors, relation, n) = (Colors::new(&g)?, relation(&g)?, g.points.len());
        let cells = Partition::by(n, |_| ());
        for (k, images) in every(n).into_iter().enumerate() {
            let direct = colors.kept_by(&images);
            let p = Permutation::new(images.clone())?;
            require(relation.check(&p).is_ok() == direct, format!("{name}: the check of {images:?} is wrong"))?;
            tried += 1;
            kept += usize::from(direct);
            if !direct && k % 97 == 0 {
                let made = SearchResult::checked(&relation, vec![p], &cells, 0, Status::Complete);
                require(made.is_err(), format!("{name}: {images:?} was taken as a generator"))?;
                refused += 1;
            }
        }
    }
    // Orbits against the full list of elements.
    let mut draw = random(2);
    let six = every(6);
    for _ in 0..200 {
        let some: Vec<Images> = (0..1 + draw(2)).map(|_| six[draw(720)].clone()).collect();
        let all: Vec<Images> = closure(6, &some).into_iter().collect();
        let group = PermutationGroup::new(6, some.iter().cloned().map(Permutation::new).collect::<Result<_, _>>()?)?;
        require(group.orbits().ids() == orbits(6, &all), format!("the orbits of {some:?} are wrong"))?;
    }
    record.result = json!({ "permutations": tried, "kept": kept, "false_generators_refused": refused, "groups": 200 });
    Ok(())
}

/// The counts and the search on four bits, against [`squares`].
fn four_bits(record: &mut Record) -> Outcome<()> {
    use crate::demo::{entries, search, Table, Way};
    let squares = squares();
    let keys: Vec<u16> = squares.iter().copied().filter(|&t| !on(t, 0)).collect();
    // By hand: a constant, one side alone, or both sides. A gate that needs both is one of 10, and
    // each side is one of 14 / 2 = 7 up to its opposite.
    require(squares.len() == 2 + 14 + 14 + 10 * 7 * 7 && 2 * keys.len() == squares.len(), "the count by hand is another one")?;
    // How many programs make each key, one row and one gate at a time.
    let mut programs = BTreeMap::new();
    for code in 0..4096usize {
        let gates = vec![(code >> 8) as u8, (code >> 4 & 15) as u8, (code & 15) as u8];
        let tree = Tree { inputs: 4, nodes: vec![[0, 1], [2, 3], [4, 5]], gates, rates: [rat_int(0), rat_int(1)] };
        let table = (0..16).fold(0u16, |t, row| t << 1 | tree.root(row) as u16);
        *programs.entry(table.min(!table)).or_insert(0u32) += 1;
    }
    require(programs.keys().copied().eq(keys.iter().copied()), "programs make other keys than the squares")?;
    let as_keys = |way| entries(way).1.into_iter().map(|e| (e.table.0, e.programs)).collect::<Vec<_>>();
    require(as_keys(Way::Keys) == programs.clone().into_iter().collect::<Vec<_>>(), "all programs give other keys or other numbers of programs")?;
    require(as_keys(Way::Children) == programs.into_iter().collect::<Vec<_>>(), "the smaller search gives other keys or other numbers of programs")?;
    require(as_keys(Way::Tables).iter().map(|e| e.0).eq(squares.iter().copied()), "all programs give other functions")?;
    // Data of all kinds: none at all, few, many, and with one answer only.
    let mut draw = random(3);
    let (sets, mut ties) = (40, 0);
    for k in 0..sets {
        let most = [1, 2, 4, 9][k % 4];
        let seen: Seen = std::array::from_fn(|_| [draw(most), if k % 5 == 0 { 0 } else { draw(most) }].map(|n| n as u32));
        let want = best(&squares, &seen);
        ties += usize::from(want.keys.len() > 1);
        for way in [Way::Tables, Way::Keys, Way::Children] {
            let got = search(way, &seen);
            let same = got.best == want.keys.iter().map(|&t| Table(t)).collect::<Vec<_>>() && got.score == want.score && got.predictions == want.predictions;
            require(same, format!("{way:?} gives another answer on data set {k}"))?;
        }
    }
    let small = search(Way::Children, &[[1, 1]; 16]);
    require(small.made <= 512 && small.fits <= 260, "more programs were made or fitted than allowed")?;
    record.result = json!({ "functions": squares.len(), "keys": keys.len(), "made": small.made, "fits": small.fits, "data_sets": sets, "with_ties": ties, "agree": true });
    Ok(())
}

/// All ways to put `n` points into blocks, numbered as they first appear.
fn partitions(n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![vec![]];
    for _ in 0..n {
        let next = |ids: &Vec<usize>| ids.iter().max().map_or(0, |b| b + 1);
        out = out.iter().flat_map(|ids| (0..=next(ids)).map(|b| [&ids[..], &[b]].concat()).collect::<Vec<_>>()).collect();
    }
    out
}

/// Factors, chains, sums and one map after the other, on every small case of a kind.
fn quotients(record: &mut Record) -> Outcome<()> {
    use iprob_symmetry::quotient::{compose, factor, lump, sum_rows, Factored};
    use iprob_symmetry::Partition;
    let blocks_of = |ids: &[usize]| Partition::by(ids.len(), |i| ids[i]);
    let direct = |rows: &[Vec<u32>], ids: &[usize]| (0..ids.len()).all(|x| (0..x).all(|y| ids[x] != ids[y] || rows[x] == rows[y]));
    // `seen` is what must be equal inside a block: the rows, or their totals.
    let agree = |found: Factored<u32>, seen: &[Vec<u32>], ids: &[usize]| match found {
        Factored::Exact(reduced) => direct(seen, ids) && Some(reduced.len()) == ids.iter().max().map(|b| b + 1) && (0..ids.len()).all(|x| reduced[ids[x]] == seen[x]),
        Factored::Differs(w) => {
            let [x, y] = w.points;
            !direct(seen, ids) && ids[x] == ids[y] && seen[x][w.output] != seen[y][w.output]
        }
    };
    let (mut tables, mut exact) = (0, 0);
    for code in 0..256u32 {
        let rows: Vec<Vec<u32>> = (0..4).map(|x| (0..2).map(|y| code >> (2 * x + y) & 1).collect()).collect();
        for ids in partitions(4) {
            let blocks = blocks_of(&ids);
            require(agree(built(factor(&rows, &blocks))?, &rows, &ids), format!("factor of {rows:?} by {ids:?}"))?;
            let sums: Vec<Vec<u32>> = (0..blocks.blocks()).map(|b| (0..2).map(|y| (0..4).filter(|&x| ids[x] == b).map(|x| rows[x][y]).sum()).collect()).collect();
            require(built(sum_rows(&rows, &blocks))? == sums, format!("sums of {rows:?} by {ids:?}"))?;
            tables += 1;
            exact += usize::from(direct(&rows, &ids));
        }
    }
    // Every chain on 4 states whose chances are 0, 1/2 or 1, in halves.
    let steps: Vec<Vec<u32>> = (0..81).map(|c| (0..4).map(|k| c / 3u32.pow(k) % 3).collect::<Vec<_>>()).filter(|row: &Vec<u32>| row.iter().sum::<u32>() == 2).collect();
    let (mut chains, mut lumped, mut only_in_total) = (0, 0, 0);
    let ways: Vec<_> = partitions(4).into_iter().map(|ids| (blocks_of(&ids), ids)).collect();
    for code in 0..steps.len().pow(4) {
        let rows: Vec<Vec<u32>> = (0..4).map(|k| steps[code / steps.len().pow(k) % steps.len()].clone()).collect();
        for (blocks, ids) in &ways {
            let seen: Vec<Vec<u32>> = rows.iter().map(|row| (0..blocks.blocks()).map(|b| (0..4).filter(|&j| ids[j] == b).map(|j| row[j]).sum()).collect()).collect();
            let found = built(lump(&rows, blocks))?;
            if let Factored::Exact(small) = &found {
                // Two steps and then the block, against the block and then two steps.
                let step = |at: &[u32], rows: &[Vec<u32>]| (0..rows[0].len()).map(|j| at.iter().zip(rows).map(|(p, row)| p * row[j]).sum()).collect::<Vec<u32>>();
                let project = |at: &[u32]| (0..blocks.blocks()).map(|b| (0..4).filter(|&j| ids[j] == b).map(|j| at[j]).sum()).collect::<Vec<u32>>();
                let start = [1, 2, 3, 5];
                let (large, reduced) = (step(&step(&start, &rows), &rows), step(&step(&project(&start), small), small));
                require(project(&large) == reduced, format!("{rows:?} by {ids:?}: two steps differ"))?;
                lumped += 1;
                only_in_total += usize::from(!direct(&rows, ids));
            }
            require(agree(found, &seen, ids), format!("chain {rows:?} by {ids:?}"))?;
            chains += 1;
        }
    }
    let mut maps = 0;
    for first in partitions(5) {
        for second in partitions(first.iter().max().map_or(0, |b| b + 1)) {
            let want = numbered(&first.iter().map(|&b| second[b]).collect::<Vec<_>>());
            require(built(compose(&blocks_of(&first), &blocks_of(&second)))?.ids() == want, format!("{first:?} and then {second:?}"))?;
            maps += 1;
        }
    }
    record.result = json!({
        "tables": tables, "tables_that_factor": exact, "chains": chains, "chains_that_reduce": lumped,
        "chains_whose_rows_differ_but_not_their_totals": only_in_total, "maps_in_a_row": maps, "agree": true,
    });
    Ok(())
}

/// Counts in blocks of bits, for every graph on 4 places and every way to block them.
fn counts(record: &mut Record) -> Outcome<()> {
    use iprob_symmetry::quotient::BlockCounts;
    use iprob_symmetry::Partition;
    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let (mut taken, mut refused) = (0, 0);
    for code in 0..64 {
        let g = graph(&[0; 4], both(pairs.iter().enumerate().filter(|(k, _)| code >> k & 1 == 1).map(|(_, &pair)| pair)));
        let (colors, relation) = (Colors::new(&g)?, relation(&g)?);
        for ids in partitions(4) {
            // Each place with the one before it in its block.
            let swaps: Vec<_> = (0..4).filter_map(|j| (0..j).rev().find(|&i| ids[i] == ids[j]).map(|i| (i, j))).collect();
            let as_images = |&(i, j): &(usize, usize)| (0..4).map(|k| if k == i { j } else if k == j { i } else { k }).collect::<Images>();
            let images: Vec<Images> = swaps.iter().map(as_images).collect();
            let right = images.iter().all(|p| colors.kept_by(p));
            let blocks = Partition::by(4, |i| ids[i]);
            match BlockCounts::certified(&relation, &blocks, &swaps) {
                Err(iprob_symmetry::Error::Unsupported(what)) if what.contains("not built") => return refuse(Code::NotBuilt, what),
                Err(_) => {
                    require(!right, format!("graph {code} by {ids:?} was refused"))?;
                    refused += 1;
                }
                Ok(made) => {
                    require(right, format!("graph {code} by {ids:?} was taken"))?;
                    taken += 1;
                    let bits = |x: usize| (0..4).map(|i| x >> (3 - i) & 1 == 1).collect::<Vec<_>>();
                    let keys = (0..16).map(|x| made.key(&bits(x))).collect::<Result<Vec<_>, _>>()?;
                    let act = |p: &Images, x: usize| (0..4).filter(|&i| bits(x)[i]).fold(0, |y, i| y | 1 << (3 - p[i]));
                    let orbits = joined(16, images.iter().flat_map(|p| (0..16).map(move |x| (x, act(p, x)))));
                    require(numbered(&keys) == orbits, format!("the keys of {ids:?} are not the orbits of rows"))?;
                    let count = |x: usize, b: usize| (0..4).filter(|&i| ids[i] == b && bits(x)[i]).count() as u32;
                    require((0..16).all(|x| keys[x] == (0..blocks.blocks()).map(|b| count(x, b)).collect::<Vec<_>>()), "the key is not the counts")?;
                    require(made.key(&[true; 3]).is_err(), "a row of the wrong length was taken")?;
                    // Without one of the exchanges, a block is not connected any more.
                    if !swaps.is_empty() {
                        require(BlockCounts::certified(&relation, &blocks, &swaps[1..]).is_err(), "blocks that are not connected were taken")?;
                    }
                }
            }
        }
    }
    record.result = json!({ "taken": taken, "refused": refused, "agree": true });
    Ok(())
}

/// Keys for exchanges within exchanges, for every row of four values out of three.
fn nested(record: &mut Record) -> Outcome<()> {
    use iprob_symmetry::quotient::{Nested, Tree};
    let pair = |ordered: bool, i: usize, j: usize| if ordered { Tree::Ordered(vec![Tree::Place(i), Tree::Place(j)]) } else { Tree::Unordered(vec![Tree::Place(i), Tree::Place(j)]) };
    let free = graph(&[0; 4], []);
    let arrows = graph(&[0; 4], [(0, 1, 1), (2, 3, 1)]);
    let edges = graph(&[0; 4], both([(0, 1), (2, 3)]));
    let [inner, other, whole]: [Images; 3] = [vec![1, 0, 2, 3], vec![0, 1, 3, 2], vec![2, 3, 0, 1]];
    let all = [vec![1, 0, 2, 3], vec![0, 2, 1, 3], vec![0, 1, 3, 2]];
    // A tree, the exchanges it stands for, and the graphs that have all of them.
    let trees = [
        ("two pairs, all of it", Tree::Unordered(vec![pair(false, 0, 1), pair(false, 2, 3)]), vec![inner.clone(), other.clone(), whole.clone()], [true, false, true]),
        ("two pairs as wholes", Tree::Unordered(vec![pair(true, 0, 1), pair(true, 2, 3)]), vec![whole], [true, true, true]),
        ("two pairs that stay", Tree::Ordered(vec![pair(false, 0, 1), pair(false, 2, 3)]), vec![inner.clone(), other], [true, false, true]),
        ("one pair", Tree::Ordered(vec![pair(false, 0, 1), pair(true, 2, 3)]), vec![inner], [true, false, true]),
        ("nothing moves", Tree::Ordered((0..4).map(Tree::Place).collect()), vec![], [true, true, true]),
        ("all four", Tree::Unordered((0..4).map(Tree::Place).collect()), all.to_vec(), [true, false, false]),
    ];
    let rows: Vec<Vec<usize>> = (0..81).map(|x| (0..4).map(|i| x / 3usize.pow(i) % 3).collect()).collect();
    let mut refused = 0;
    for (name, tree, swaps, holds) in trees {
        for (g, holds) in [&free, &arrows, &edges].into_iter().zip(holds) {
            let made = Nested::certified(&relation(g)?, tree.clone());
            require(made.is_ok() == holds, format!("{name}: taken is {}, and not {holds}", made.is_ok()))?;
            let Ok(made) = made else {
                refused += 1;
                continue;
            };
            let keys = rows.iter().map(|row| made.key(row)).collect::<Result<Vec<_>, _>>()?;
            let moved = |p: &Images, x: usize| (0..4).map(|i| rows[x][i] * 3usize.pow(p[i] as u32)).sum::<usize>();
            let orbits = joined(81, swaps.iter().flat_map(|p| (0..81).map(move |x| (x, moved(p, x)))));
            require(numbered(&keys) == orbits, format!("{name}: the keys are not the orbits of rows"))?;
        }
    }
    let uneven = Tree::Unordered(vec![pair(false, 0, 1), Tree::Place(2), Tree::Place(3)]);
    require(Nested::certified(&relation(&free)?, uneven).is_err(), "parts of different sizes were exchanged")?;
    record.result = json!({ "trees": 6, "graphs": 3, "refused": refused, "rows": 81, "agree": true });
    Ok(())
}

/// The proposed tree, by the words of the brief, on tasks where the profiles say something.
fn proposal(record: &mut Record) -> Outcome<()> {
    /// The groups of each level as sets of inputs, and how close the closest call was.
    fn build(rows: &crate::data::Rows) -> (BTreeSet<BTreeSet<usize>>, f64) {
        let n = rows.width();
        let mut seen = vec![vec![[0.0; 2]; n]; n];
        let mut row = vec![];
        for r in 0..rows.count() {
            rows.read(r, &mut row);
            let yes = rows.answer()[r / 64] >> (r % 64) & 1;
            (0..n * n).filter(|k| row[k / n] && row[k % n]).for_each(|k| {
                seen[k / n][k % n][0] += 1.0;
                seen[k / n][k % n][1] += yes as f64;
            });
        }
        let mut means: Vec<Vec<f64>> = seen.iter().map(|line| line.iter().map(|[n, yes]| (yes + 0.5) / (n + 1.0)).collect()).collect();
        let mut groups: Vec<BTreeSet<usize>> = (0..n).map(|i| BTreeSet::from([i])).collect();
        let (mut all, mut closest) = (BTreeSet::new(), f64::INFINITY);
        while groups.len() > 2 {
            let g = groups.len();
            let apart = |a: usize, b: usize| (0..g).filter(|&c| c != a && c != b).map(|c| (means[a][c] - means[b][c]) * (means[a][c] - means[b][c])).sum::<f64>();
            let mut order: Vec<(f64, usize, usize)> = (0..g).flat_map(|b| (0..b).map(move |a| (a, b))).map(|(a, b)| (apart(a, b), a, b)).collect();
            order.sort_by(|x, y| x.0.total_cmp(&y.0));
            order.windows(2).for_each(|two| closest = f64::min(closest, two[1].0 - two[0].0));
            let mut pairs: Vec<(usize, usize)> = vec![];
            for (_, a, b) in order {
                if pairs.iter().all(|&(c, d)| ![c, d].contains(&a) && ![c, d].contains(&b)) {
                    pairs.push((a, b));
                }
            }
            // The mean of four means, as all groups of a level are equally large.
            means = pairs.iter().map(|&(a, b)| pairs.iter().map(|&(c, d)| (means[a][c] + means[a][d] + means[b][c] + means[b][d]) / 4.0).collect()).collect();
            groups = pairs.iter().map(|&(a, b)| &groups[a] | &groups[b]).collect();
            all.extend(groups.iter().cloned());
        }
        (all, closest)
    }
    let (mut same, mut close) = (0, 0);
    for task in ["shuffled", "noisy", "biased", "mixed", "random"] {
        for (inputs, seed) in [(8, 9101), (8, 9102), (16, 9103)] {
            let made = crate::samples::make(&crate::samples::Settings { task: task.into(), inputs, seed, train: 1024, validation: 64, test: 1 })?;
            let fitted = crate::learners::fit(&made.splits.train, &made.splits.validation, seed)?;
            let order: Vec<usize> = serde_json::from_value(fitted["proposal"]["order"].clone())?;
            let sizes = (1..).map(|k| 1usize << k).take_while(|&size| size < inputs);
            let theirs: BTreeSet<BTreeSet<usize>> = sizes.flat_map(|size| order.chunks(size).map(|part| part.iter().copied().collect()).collect::<Vec<_>>()).collect();
            let (mine, closest) = build(&made.splits.train);
            // Two orders of adding up can decide a tie differently, and then nothing is shown.
            if closest < 1e-12 {
                close += 1;
                continue;
            }
            require(mine == theirs, format!("{task}, {inputs} inputs, seed {seed}: another tree is proposed"))?;
            same += 1;
        }
    }
    require(same > 0, "every case had a tie, so this shows nothing")?;
    record.result = json!({ "same_tree": same, "left_out_for_a_tie": close });
    Ok(())
}

/// One right certificate of each kind, and changes that make it wrong.
fn mutants() -> Vec<(&'static str, Certificate, Vec<(&'static str, Certificate)>)> {
    let table = |rows: &[&[&str]]| rows.iter().map(|row| row.iter().map(|x| x.to_string()).collect()).collect::<Vec<Vec<String>>>();
    let program = |gates: [u8; 3], rates: [&str; 2]| Written { inputs: 4, nodes: vec![[0, 1], [2, 3], [4, 5]], gates: gates.to_vec(), rates: rates.map(String::from) };
    // not ((A or B) and (C or D)), and the same without the not.
    let (one, two) = (program([14, 14, 7], ["1/3", "3/4"]), program([14, 14, 8], ["3/4", "1/3"]));
    let key = "0000011101110111";
    let moved = |from: &Written, to: &Written, key: &str, blocks| Certificate::Transport { from: from.clone(), to: to.clone(), key: key.into(), blocks };
    let square = graph(&[0; 4], both(ring(0, 4)));
    let (turn, mirror) = (vec![1, 2, 3, 0], vec![0, 3, 2, 1]);
    let found = |g: &Graph, generators: &[&Images], orbits: [usize; 4], unresolved: &[Vec<usize>], complete| Certificate::Symmetry {
        graph: g.clone(),
        generators: generators.iter().map(|p| p.to_vec()).collect(),
        orbits: orbits.to_vec(),
        unresolved: unresolved.to_vec(),
        nodes: 1,
        complete,
    };
    let mut open = square.clone();
    open.edges.pop();
    let (rows, small) = (table(&[&["1/2", "1/2"], &["1/3", "2/3"], &["1/2", "1/2"]]), table(&[&["1/2", "1/2"], &["1/3", "2/3"]]));
    let factor = |rows: &[Vec<String>], blocks: &[usize], reduced: &[Vec<String>]| Certificate::Factor { rows: rows.to_vec(), blocks: blocks.to_vec(), reduced: reduced.to_vec() };
    // From 0 or 1 it goes to block {0, 1} with 1/2, but not to the same state.
    let steps = table(&[&["1/2", "0", "1/2"], &["0", "1/2", "1/2"], &["1/4", "1/4", "1/2"]]);
    let halves = table(&[&["1/2", "1/2"], &["1/2", "1/2"]]);
    let lumped = |rows: &[Vec<String>], blocks: &[usize], reduced: &[Vec<String>]| Certificate::Lumped { rows: rows.to_vec(), blocks: blocks.to_vec(), reduced: reduced.to_vec() };
    let apart = |points, output, blocks: &[usize]| Certificate::NotAFactor { rows: rows.clone(), blocks: blocks.to_vec(), points, output };
    let flipped = |to: &Written, flips: &[usize]| Certificate::Flips { from: one.clone(), to: to.clone(), flips: flips.to_vec() };
    // Both sides of the root flipped, by hand: not (l and r) becomes l or r.
    let below = program([1, 1, 14], ["1/3", "3/4"]);
    let cross = |first, second| Certificate::Incomparable { one: vec![0, 0, 1, 1], other: vec![0, 1, 0, 1], first, second };
    vec![
        ("transport", moved(&one, &two, key, [1, 0]), vec![
            ("one character of the key", moved(&one, &two, "0000011101110110", [1, 0])),
            ("the opposite key", moved(&one, &two, "1111100010001000", [1, 0])),
            ("a key that is too short", moved(&one, &two, &key[1..], [1, 0])),
            ("the opposite program and key", moved(&one, &one, "1111100010001000", [0, 1])),
            ("rates that stay", moved(&one, &two, key, [0, 1])),
            ("both rates to one place", moved(&one, &two, key, [1, 1])),
            ("a rate to nowhere", moved(&one, &two, key, [2, 0])),
            ("rates of the second program not moved", moved(&one, &program([14, 14, 8], ["1/3", "3/4"]), key, [1, 0])),
            ("another rate", moved(&one, &program([14, 14, 8], ["3/4", "2/3"]), key, [1, 0])),
            ("a rate above 1", moved(&program([14, 14, 7], ["4/3", "3/4"]), &program([14, 14, 8], ["3/4", "4/3"]), key, [1, 0])),
            ("another gate at the root", moved(&one, &program([14, 14, 6], ["3/4", "1/3"]), key, [1, 0])),
            ("another gate below", moved(&program([8, 14, 7], ["1/3", "3/4"]), &two, key, [1, 0])),
        ]),
        ("flips", flipped(&below, &[0, 1]), vec![
            ("one flip missing", flipped(&below, &[0])),
            ("a flip too much", flipped(&below, &[0, 1, 2])),
            ("a node that is not there", flipped(&below, &[0, 1, 3])),
            ("the root not adjusted", flipped(&program([1, 1, 7], ["1/3", "3/4"]), &[0, 1])),
            ("rates exchanged without the root", flipped(&program([1, 1, 14], ["3/4", "1/3"]), &[0, 1])),
            ("other wiring", flipped(&Written { nodes: vec![[0, 2], [1, 3], [4, 5]], ..below.clone() }, &[0, 1])),
        ]),
        ("symmetry", found(&square, &[&turn, &mirror], [0; 4], &[], true), vec![
            ("a generator that breaks an edge", found(&square, &[&turn, &vec![1, 0, 2, 3]], [0; 4], &[], true)),
            ("a generator that is no permutation", found(&square, &[&turn, &vec![0, 0, 2, 3]], [0; 4], &[], true)),
            ("a generator that is too short", found(&square, &[&turn, &vec![1, 0]], [0; 4], &[], true)),
            ("a generator missing, but complete", found(&square, &[&turn], [0; 4], &[], true)),
            ("no generators, but complete", found(&square, &[], [0, 1, 2, 3], &[], true)),
            ("orbits that are too small", found(&square, &[&turn, &mirror], [0, 1, 0, 1], &[], true)),
            ("orbits that are too large", found(&square, &[&mirror], [0; 4], &[], false)),
            ("a stopped search that does not say what it does not know", found(&square, &[&mirror], [0, 1, 2, 1], &[], false)),
            ("a stopped search that names too little", found(&square, &[&mirror], [0, 1, 2, 1], &[vec![0, 2]], false)),
            ("an edge taken away", found(&open, &[&turn, &mirror], [0; 4], &[], true)),
        ]),
        ("stopped search", found(&square, &[&mirror], [0, 1, 2, 1], &[vec![0, 1, 2, 3]], false), vec![
            ("the same, but complete", found(&square, &[&mirror], [0, 1, 2, 1], &[], true)),
            ("a point twice", found(&square, &[&mirror], [0, 1, 2, 1], &[vec![0, 1, 2, 3, 0]], false)),
        ]),
        ("factor", factor(&rows, &[0, 1, 0], &small), vec![
            ("one number", factor(&rows, &[0, 1, 0], &table(&[&["1/2", "1/2"], &["1/3", "1/3"]]))),
            ("another block", factor(&rows, &[0, 1, 1], &small)),
            ("blocks numbered otherwise", factor(&rows, &[1, 0, 1], &[small[1].clone(), small[0].clone()])),
            ("a row too many", factor(&rows, &[0, 1, 0], &[&small[..], &small[..1]].concat())),
            ("a number that is rounded", factor(&rows, &[0, 1, 0], &table(&[&["1/2", "1/2"], &["0.333", "0.667"]]))),
        ]),
        ("chain", lumped(&steps, &[0, 0, 1], &halves), vec![
            ("one number", lumped(&steps, &[0, 0, 1], &table(&[&["1/2", "1/2"], &["1/4", "1/2"]]))),
            ("blocks that do not fit", lumped(&steps, &[0, 1, 1], &halves)),
            ("the rows taken as they are", factor(&steps, &[0, 0, 1], &halves)),
        ]),
        ("no factor", apart([0, 1], 0, &[0, 0, 0]), vec![
            ("points that do not differ", apart([0, 2], 0, &[0, 0, 0])),
            ("points of two blocks", apart([0, 1], 0, &[0, 1, 0])),
            ("an output that is not there", apart([0, 1], 2, &[0, 0, 0])),
        ]),
        ("incomparable", cross([0, 1], [0, 2]), vec![
            ("the pairs exchanged", cross([0, 2], [0, 1])),
            ("points that show nothing", cross([0, 3], [0, 2])),
        ]),
    ]
}

fn mutations(record: &mut Record) -> Outcome<()> {
    let mut lines = vec![];
    for (name, right, others) in mutants() {
        good(name, &right)?;
        for (what, other) in &others {
            let refused = accept(other).is_err_and(|why| !not_checked(&why));
            require(refused, format!("{name}: `{what}` was not found to be wrong"))?;
        }
        lines.push(json!({ "certificate": name, "wrong_ones_refused": others.iter().map(|(what, _)| what).collect::<Vec<_>>() }));
        record.certificates.push(right);
    }
    // The same for the check that the demonstration has itself: every map with one thing changed.
    use crate::demo::{settle, Setting, Transport};
    let mut maps = 0;
    for from in Setting::all().step_by(7) {
        let right = Transport::between(from, settle(from).0)?;
        let [a, b] = right.blocks;
        let turned = Transport { blocks: [b, a], ..right.clone() };
        let opposite = Transport { to: Setting { root: 15 - right.to.root, ..right.to }, blocks: [b, a], ..right.clone() };
        let twice = Transport { blocks: [a, a], ..right.clone() };
        for (what, other) in [("the rates turned", turned), ("a key that starts with 1", opposite), ("both rates to one place", twice)] {
            require(other.check().is_err(), format!("{from:?}: {what} was taken"))?;
            maps += 1;
        }
    }
    record.result = json!({ "certificates": lines, "maps_of_the_demonstration_refused": maps });
    Ok(())
}

/// Turn every answer around.
fn replaced(rows: &crate::data::Rows) -> Outcome<crate::data::Rows> {
    let answer = rows.answer().iter().enumerate().map(|(w, bits)| !bits & crate::data::used(rows.count(), w)).collect();
    Ok(crate::data::Rows::new(rows.count(), rows.inputs().to_vec(), answer)?)
}

/// Replace the answers of the test rows, and then their number. Models and choices must stay the
/// same. The same change to the training rows must be noticed, or this would show nothing.
fn labels(record: &mut Record) -> Outcome<()> {
    let mut lines = vec![];
    for (task, seed) in [("shuffled", 9001), ("noisy", 9002), ("random", 9003)] {
        let settings = crate::samples::Settings { task: task.into(), inputs: 8, seed, train: 1024, validation: 512, test: 1024 };
        let mut made = crate::samples::make(&settings)?;
        let first = crate::learners::fit(&made.splits.train, &made.splits.validation, seed)?;
        made.splits.test = replaced(&made.splits.test)?;
        let second = crate::learners::fit(&made.splits.train, &made.splits.validation, seed)?;
        require(first == second, format!("{task}: other test answers gave other models"))?;
        let more = crate::samples::make(&crate::samples::Settings { test: 333, ..settings.clone() })?;
        let third = crate::learners::fit(&more.splits.train, &more.splits.validation, seed)?;
        require(first == third, format!("{task}: another number of test rows gave other models"))?;
        let other = crate::learners::fit(&replaced(&made.splits.train)?, &made.splits.validation, seed)?;
        require(first != other, format!("{task}: other training answers gave the same models"))?;
        lines.push(json!({ "task": task, "seed": seed, "same_with_other_test_answers": true, "same_with_other_test_size": true, "other_with_other_training_answers": true }));
    }
    record.result = json!({ "tasks": lines });
    Ok(())
}

type Work = fn(&mut Record) -> Outcome<()>;

/// What each case compares, and what it rests on.
const CASES: [(&str, Work, &str); 11] = [
    ("oracle/four-bits", four_bits, "all 65536 tables of 16 values were looked at"),
    ("oracle/generators", generators, "every permutation of up to 8 places was compared on all ordered pairs"),
    ("oracle/solver/named", solver_named, "every permutation of up to 8 places was tried"),
    ("oracle/solver/many", solver_many, "every permutation of up to 6 places was tried"),
    ("oracle/solver/stopped", solver_stopped, "every permutation of up to 8 places was tried"),
    ("oracle/quotients", quotients, "every small table, chain and partition of a kind was tried"),
    ("oracle/counts", counts, "every graph on 4 places and every partition of them was tried"),
    ("oracle/nested", nested, "every row of four values was tried, for six trees and three graphs"),
    ("oracle/proposal", proposal, "the tree was built again from the rows"),
    ("oracle/mutations", mutations, "each wrong one is wrong by construction"),
    ("oracle/labels", labels, "the models were fitted again with other test rows"),
];

/// The same in a small and in a full run, as they are all small.
pub fn cases(_stage: Stage) -> Outcome<Vec<String>> {
    Ok(CASES.iter().map(|case| case.0.to_string()).collect())
}

pub fn run(id: &str) -> Outcome<Record> {
    let Some((_, work, how)) = CASES.iter().find(|case| case.0 == id) else {
        return refuse(Code::Malformed, format!("there is no case `{id}`"));
    };
    let mut record = Record::new(id, json!({ "seeds": "fixed in the code" }));
    let start = std::time::Instant::now();
    work(&mut record)?;
    record.cost["seconds"] = json!({ "total": start.elapsed().as_secs_f64() });
    record.structure = vec![structure("the comparison", Origin::Proved, how)];
    if id == "oracle/labels" {
        record.structure[0] = structure("the test rows are not used", Origin::Assumed, how);
    }
    Ok(record)
}

pub fn check() -> Outcome<String> {
    let mut missing = vec![];
    for (id, ..) in CASES {
        match run(id) {
            Ok(record) => {
                recheck(&record)?;
            }
            Err(why) if why.code == Code::NotBuilt => missing.push(format!("{id} ({})", why.detail)),
            Err(why) => return refuse(why.code, format!("{id}: {}", why.detail)),
        }
    }
    for id in crate::demo::cases(Stage::Full)? {
        recheck(&crate::demo::run(&id)?)?;
    }
    if !missing.is_empty() {
        return refuse(Code::NotBuilt, missing.join(", "));
    }
    Ok("counts, searches, maps and certificates agree with trying everything, and wrong ones are refused".into())
}

fn recheck(record: &Record) -> Outcome<()> {
    recount(record)?;
    record.certificates.iter().try_for_each(|c| good(&record.id, c))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs a case, or says that the code it is about is not there yet.
    fn passes(id: &str) {
        match run(id) {
            Ok(record) => recheck(&record).unwrap(),
            Err(why) if why.code == Code::NotBuilt => println!("{id} was not checked: {}", why.detail),
            Err(why) => panic!("{id}: {why:?}"),
        }
    }

    #[test]
    fn four_bits_agree() {
        passes("oracle/four-bits");
    }

    #[test]
    fn generators_agree() {
        passes("oracle/generators");
    }

    #[test]
    fn the_search_agrees() {
        ["oracle/solver/named", "oracle/solver/many", "oracle/solver/stopped"].into_iter().for_each(passes);
    }

    #[test]
    fn quotients_agree() {
        ["oracle/quotients", "oracle/counts", "oracle/nested"].into_iter().for_each(passes);
    }

    #[test]
    fn wrong_certificates_are_refused() {
        passes("oracle/mutations");
    }

    #[test]
    fn the_proposed_tree_is_the_one_of_the_brief() {
        passes("oracle/proposal");
    }

    #[test]
    fn test_rows_change_nothing() {
        passes("oracle/labels");
    }

    /// The two ways to find all symmetries here agree with each other. The second one is the only
    /// one for more than 8 places.
    #[test]
    fn both_searches_here_agree() {
        for (name, g, _) in named().into_iter().filter(|(_, g, _)| g.points.len() < 8) {
            let colors = Colors::new(&g).unwrap();
            let all = colors.symmetries();
            for i in 0..g.points.len() {
                for x in 0..g.points.len() {
                    let order = colors.order(i);
                    let plain = colors.extend(&order, &[x], [&colors.points, &colors.points], &mut 1_000_000).unwrap();
                    for found in [plain, colors.find(&order, &[x], &mut 1_000_000).unwrap()] {
                        assert_eq!(found.is_some(), all.iter().any(|p| p[i] == x), "{name}");
                        assert!(found.is_none_or(|p| all.contains(&p) && p[i] == x));
                    }
                }
            }
            let sharper = Colors::new(&g).unwrap().sharper();
            assert!(all.iter().all(|p| sharper.kept_by(p)), "{name}");
            // The plain search finds enough of them.
            let (some, _, ended) = plain_search(&g, 1_000_000).unwrap();
            assert!(ended && closure(g.points.len(), &some) == all, "{name}");
            // The number of products of what is held is the number of symmetries.
            let some: Vec<Images> = all.iter().cloned().collect();
            let levels = Levels::new(colors.order(0), &some);
            assert_eq!(levels.held.iter().map(BTreeMap::len).product::<usize>(), all.len(), "{name}");
        }
    }

    #[test]
    fn more_than_eight_places_are_checked_too() {
        let g = graph(&[0; 20], both(ring(0, 9).chain(ring(9, 11))));
        let turn = |first: usize, size: usize| (0..20).map(|i| if (first..first + size).contains(&i) { first + (i - first + 1) % size } else { i }).collect::<Images>();
        let mirror = |first: usize, size: usize| (0..20).map(|i| if (first..first + size).contains(&i) { first + (size - (i - first)) % size } else { i }).collect::<Images>();
        let all = vec![turn(0, 9), mirror(0, 9), turn(9, 11), mirror(9, 11)];
        let claim = |generators: &[Images]| Certificate::Symmetry { graph: g.clone(), generators: generators.to_vec(), orbits: orbits(20, generators), unresolved: vec![], nodes: 0, complete: true };
        accept(&claim(&all)).unwrap();
        for k in 0..4 {
            let mut some = all.clone();
            some.remove(k);
            assert_eq!(accept(&claim(&some)).unwrap_err().code, Code::BadCertificate);
        }
        // Everything may be exchanged. There are far too many symmetries to list.
        let free = graph(&[0; 30], []);
        let step: Images = (0..30).map(|i| (i + 1) % 30).collect();
        let swap: Images = (0..30).map(|i| [1, 0].get(i).copied().unwrap_or(i)).collect();
        let claim = |generators: Vec<Images>| Certificate::Symmetry { graph: free.clone(), orbits: orbits(30, &generators), generators, unresolved: vec![], nodes: 0, complete: true };
        accept(&claim(vec![step.clone(), swap])).unwrap();
        assert_eq!(accept(&claim(vec![step])).unwrap_err().code, Code::BadCertificate);
    }

    #[test]
    fn a_changed_record_is_found() {
        let right = crate::demo::run("demo/crossing").unwrap();
        assert!(recount(&right).unwrap());
        let mut fewer = right.clone();
        fewer.result["best"].as_array_mut().unwrap().pop();
        let mut other = right.clone();
        other.result["predictions"][3] = json!("1/2");
        let mut counts = right.clone();
        counts.settings["counts"][0] = json!([0, 5]);
        for changed in [fewer, other, counts] {
            assert_eq!(recount(&changed).unwrap_err().code, Code::BadCertificate);
        }
    }
}
