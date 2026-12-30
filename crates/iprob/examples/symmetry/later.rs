//! A trial that was added when the results of the full run were known. It asks how much of them is
//! due to symmetry, by simple rivals that do not use it. It has seeds that nobody had run, and
//! [`expected`] was written before they were. It changes no decision of the full run.
//!
//! | cases | what is asked |
//! |---|---|
//! | `search/...` | all 4,096 programs with quick scores in floats, and exact numbers only for near ties |
//! | `solver/...` | a better plain search for symmetries, on the graphs of `bench/solver` |
//! | `trees/...` | three other ways to propose a tree, on the tasks of `learners` that have one |
//!
//! The ways to propose a tree are these. All of them assume that it is balanced, and all are
//! followed by the same search for gates.
//!
//! | way | which two groups are put together |
//! |---|---|
//! | `profiles` | the closest profiles, as in the full run |
//! | `up to a factor` | profiles that point the same way, so that one may be a multiple of the other |
//! | `layer by layer` | as in `profiles`, but a gate is chosen for each pair, and its output is what is paired next |
//! | `no symmetry` | those where one gate can keep nearly all that both say about the answer. It never asks whether they can change places |
//!
//! `negated` is `shuffled` where each input is turned around or not, by a coin. The tree is the
//! same, and all inputs are still on half of the time.

use crate::bench::{drawn, graph, whole_search, GRAPHS};
use crate::data::{used, Column, Rows, Wiring};
use crate::demo::{entries, fit, predictions, tally, Counts, Entry, Way};
use crate::learners::{below, best, gates, learn, propose, smallest, Model, Pairs, DEPTHS, TEST, VALIDATION};
use crate::oracle::{certificate, numbered, plain_search, Colors};
use crate::program::apply;
use crate::record::{refuse, require, structure, Code, Graph, Origin, Outcome, Record, Stage};
use crate::samples::{self, Settings};
use crate::score::{self, loss, Tree};
use iprob_symmetry::{automorphisms, Relation, Status};
use rand::Rng;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::Instant;

const SEEDS: std::ops::Range<u64> = 1500..1520;
const TASKS: [&str; 8] = ["shuffled", "negated", "noisy", "biased", "mixed", "xor_first", "masked", "chain"];

/// After the streams of `samples`, which are 0 to 6.
const NEGATED_STREAM: u64 = 7;

/// What should come out, written before any of the seeds here was run.
pub fn expected() -> BTreeMap<String, String> {
    let all = [
        ("quick_search", "In all cases of later/search the quick search has the same best keys, score and predictions, and for both numbers of rows the interval of `gates up to flips first` minus `all, in floats` is above zero."),
        ("no_symmetry_needed", "On shuffled, 32 inputs and 65536 rows, the interval of the test loss of `no symmetry` minus `profiles` ends below 0.01 bits."),
        ("no_symmetry_wider", "On biased and on xor_first, 32 inputs and 65536 rows, the interval of the test loss of `profiles` minus `no symmetry` is above zero."),
        ("names_of_values", "On negated, 32 inputs and 65536 rows, the interval of the test loss of `profiles` minus `up to a factor` is above zero."),
    ];
    all.map(|(name, text)| (name.to_string(), text.to_string())).into()
}

pub fn cases(stage: Stage) -> Outcome<Vec<String>> {
    if stage != Stage::Later {
        return Ok(vec![]);
    }
    let mut out: Vec<String> = [64, 256].iter().flat_map(|rows| SEEDS.map(move |seed| format!("later/search/n{rows}/s{seed}"))).collect();
    out.extend(GRAPHS.iter().flat_map(|(name, sizes)| sizes.iter().map(move |n| format!("later/solver/{name}/{n}"))));
    for task in TASKS {
        for (width, train) in [(16, 4096), (16, 65536), (32, 4096), (32, 65536)] {
            out.extend(SEEDS.map(|seed| format!("later/trees/{task}/{width}/{train}/{seed}")));
        }
    }
    Ok(out)
}

pub fn run(id: &str) -> Outcome<Record> {
    let whole = |text: &str| text.parse::<usize>().or_else(|_| refuse(Code::Malformed, format!("`{text}` in `{id}` is not a number")));
    match id.split('/').collect::<Vec<_>>()[..] {
        ["later", "search", rows, seed] => search(id, whole(rows.trim_start_matches('n'))?, whole(seed.trim_start_matches('s'))? as u64),
        ["later", "solver", name, n] => solver(id, name, whole(n)?),
        ["later", "trees", task, inputs, train, seed] => trees(id, task, whole(inputs)?, whole(train)?, whole(seed)? as u64),
        _ => refuse(Code::Malformed, format!("there is no case `{id}`")),
    }
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

// ---------------------------------------------------------------- the search on four bits

/// The same answer as [`whole_search`], but each table is scored with logarithms first. Only those
/// within `NEAR` of the best are scored with exact numbers. Gives the seconds, how many tables were
/// scored in floats and how many exactly, and the answer.
///
/// With at most 256 rows a score is a sum of six products below 1,600. If each logarithm is right
/// to 15 digits the sum is wrong by less than 1e-11, so no best table is lost.
fn quick(way: Way, counts: &Counts) -> (f64, usize, usize, String) {
    const NEAR: f64 = 1e-9;
    let start = Instant::now();
    let rows: u32 = counts.iter().flatten().sum();
    let ln: Vec<f64> = (0..=2 * rows + 2).map(|k| f64::from(k).ln()).collect();
    let part = |[no, yes]: &[u32; 2]| {
        let term = |n: u32, of: u32| f64::from(n) * ln[of as usize];
        term(*no, 2 * no + 1) + term(*yes, 2 * yes + 1) - term(no + yes, 2 * (no + yes) + 2)
    };
    let all = entries(way).1;
    let scores: Vec<f64> = all.iter().map(|entry| tally(entry.table, counts).iter().map(part).sum()).collect();
    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let near: Vec<&Entry> = all.iter().zip(&scores).filter(|(_, score)| **score > top - NEAR).map(|(entry, _)| entry).collect();
    let tables: BTreeSet<_> = near.iter().map(|entry| entry.table.key()).collect();
    let exact: Vec<_> = tables.into_iter().map(|table| (fit(table, counts), table)).collect();
    let score = exact.iter().map(|(fit, _)| &fit.score).max().expect("there are programs").clone();
    let ties: Vec<_> = exact.iter().filter(|(fit, _)| fit.score == score).collect();
    let (chosen, table) = ties[0];
    let program = near.iter().find(|entry| entry.table.key() == *table).expect("it is near").setting;
    let texts: Vec<String> = predictions(*table, &chosen.rates).iter().map(ToString::to_string).collect();
    let best: Vec<String> = ties.iter().map(|(_, table)| table.text()).collect();
    let answer = json!({ "best": best, "score": score.to_string(), "predictions": texts }).to_string();
    std::hint::black_box(json!({ "program": format!("{program:?}"), "rates": chosen.rates.each_ref().map(ToString::to_string) }).to_string());
    (start.elapsed().as_secs_f64(), all.len(), exact.len(), answer)
}

fn search(id: &str, rows: usize, seed: u64) -> Outcome<Record> {
    const TIMES: usize = 5;
    if !(1..=256).contains(&rows) {
        return refuse(Code::Malformed, "from 1 to 256 rows");
    }
    let counts = drawn(rows, seed);
    let ways: [(&str, bool, Way); 5] = [
        ("each pair of groups", false, Way::Keys),
        ("gates up to flips first", false, Way::Children),
        ("all, in floats", true, Way::Each),
        ("each pair of groups, in floats", true, Way::Keys),
        ("gates up to flips first, in floats", true, Way::Children),
    ];
    let (mut times, mut found, mut answers) = (vec![vec![]; ways.len()], vec![Value::Null; ways.len()], BTreeSet::new());
    // As in `bench/search`: the first round only warms up, and each one starts with another way.
    for round in 0..=TIMES {
        for k in (0..ways.len()).map(|k| (k + round) % ways.len()) {
            let (name, floats, way) = ways[k];
            let (seconds, in_floats, exact, answer) = if floats {
                quick(way, &counts)
            } else {
                let (seconds, _, fits, answer) = whole_search(way, &counts);
                (seconds, 0, fits, answer)
            };
            if round > 0 {
                times[k].push(seconds);
            }
            found[k] = json!({ "way": name, "scores_in_floats": in_floats, "exact_scores": exact });
            answers.insert(answer);
        }
    }
    require(answers.len() == 1, "the ways do not give the same answer")?;
    let mut record = Record::new(id, json!({ "rows": rows, "seed": seed, "times": TIMES, "counts": counts.as_slice() }));
    record.structure = vec![structure("wiring", Origin::Supplied, "A meets B, C meets D")];
    record.result = json!({ "ways": found, "answer": serde_json::from_str::<Value>(&answers.pop_first().expect("there is one"))? });
    record.cost["seconds"] = ways.iter().zip(times).map(|(way, times)| (way.0.to_string(), json!(median(times)))).collect::<serde_json::Map<_, _>>().into();
    Ok(record)
}

// ---------------------------------------------------------------- a better plain search

/// For each point, how many points there are at each distance and how many edges between those.
/// Directions and colors do not count here. Every symmetry keeps this.
fn distances(near: &[Vec<usize>]) -> Vec<Vec<(usize, usize)>> {
    let from = |start: usize| {
        let mut far = vec![usize::MAX; near.len()];
        far[start] = 0;
        let (mut next, mut out) = (VecDeque::from([start]), vec![]);
        while let Some(i) = next.pop_front() {
            if out.len() == far[i] {
                out.push((0, 0));
            }
            out[far[i]].0 += 1;
            for &j in &near[i] {
                if far[j] == usize::MAX {
                    far[j] = far[i] + 1;
                    next.push_back(j);
                }
                out[far[i]].1 += usize::from(far[j] == far[i]);
            }
        }
        out
    };
    (0..near.len()).map(from).collect()
}

/// A place for each point of `order`, filled in one after the other.
struct Walk<'a> {
    colors: &'a Colors,
    near: &'a [Vec<usize>],
    order: &'a [usize],
    /// For each place of `order`, one before it that is a neighbour, if there is one.
    parent: &'a [Option<usize>],
    to: Vec<usize>,
    left: &'a mut u64,
}

impl Walk<'_> {
    fn fits(&self, x: usize) -> bool {
        let (i, colors) = (self.order[self.to.len()], self.colors);
        let pair = |(&j, &y): (&usize, &usize)| colors.pairs[i][j] == colors.pairs[x][y] && colors.pairs[j][i] == colors.pairs[y][x];
        !self.to.contains(&x) && colors.points[i] == colors.points[x] && colors.pairs[i][i] == colors.pairs[x][x] && self.order.iter().zip(&self.to).all(pair)
    }

    /// Whether the rest can be filled in. Nothing if there are no steps left.
    fn finish(&mut self) -> Option<bool> {
        if self.to.len() == self.order.len() {
            return Some(true);
        }
        // An image has to be next to the image of the parent.
        let near = self.near;
        let all: Vec<usize>;
        let candidates = match self.parent[self.to.len()] {
            Some(k) => &near[self.to[k]],
            None => {
                all = (0..self.order.len()).collect();
                &all
            }
        };
        for &x in candidates {
            if *self.left == 0 {
                return None;
            }
            *self.left -= 1;
            if self.fits(x) {
                self.to.push(x);
                match self.finish() {
                    Some(false) => self.to.pop(),
                    done => return done,
                };
            }
        }
        Some(false)
    }
}

/// [`plain_search`] with four simple changes. Points start with colors from their distances. The
/// next point is the one with the most neighbours already placed. Only neighbours of a placed
/// image are tried. If a point cannot be reached, neither can those that generators connect to it.
/// Gives the generators, the points they connect, the steps, and whether it got to the end.
fn better_search(graph: &Graph, steps: u64) -> Outcome<(Vec<Vec<usize>>, Vec<usize>, u64, bool)> {
    let mut colors = Colors::new(graph)?.sharper();
    let n = colors.points.len();
    let near: Vec<Vec<usize>> =
        (0..n).map(|i| (0..n).filter(|&j| j != i && (colors.pairs[i][j] != 0 || colors.pairs[j][i] != 0)).collect()).collect();
    colors.points = numbered(&colors.points.iter().zip(distances(&near)).collect::<Vec<_>>());
    let alike = |i: usize| colors.points.iter().filter(|&&color| color == colors.points[i]).count();
    let mut left_over: Vec<(usize, usize)> = (0..n).map(|i| (alike(i), i)).collect();
    let (mut order, mut parent): (Vec<usize>, Vec<Option<usize>>) = (vec![], vec![]);
    while !left_over.is_empty() {
        let placed = |i: usize| order.iter().filter(|j| near[i].contains(j)).count();
        let k = (0..left_over.len()).min_by_key(|&k| (n - placed(left_over[k].1), left_over[k])).expect("one is left");
        let (_, i) = left_over.remove(k);
        parent.push(order.iter().position(|j| near[i].contains(j)));
        order.push(i);
    }
    let (mut found, mut left) = (vec![], steps);
    let mut reached: Vec<usize> = (0..n).collect();
    for k in (0..n).rev() {
        let mut never = vec![];
        for x in 0..n {
            if reached[x] == reached[order[k]] || order[..k].contains(&x) || never.contains(&reached[x]) {
                continue;
            }
            let mut walk = Walk { colors: &colors, near: &near, order: &order, parent: &parent, to: order[..k].to_vec(), left: &mut left };
            let done = if walk.fits(x) {
                walk.to.push(x);
                walk.finish()
            } else {
                Some(false)
            };
            match done {
                None => return Ok((found, numbered(&reached), steps - left, false)),
                Some(false) => never.push(reached[x]),
                Some(true) => {
                    let mut p = vec![0; n];
                    order.iter().zip(&walk.to).for_each(|(&i, &x)| p[i] = x);
                    require(colors.kept_by(&p), "the better search found a false symmetry")?;
                    for (i, &j) in p.iter().enumerate() {
                        let (keep, gone) = (reached[i], reached[j]);
                        reached.iter_mut().filter(|r| **r == gone).for_each(|r| *r = keep);
                    }
                    found.push(p);
                }
            }
        }
    }
    Ok((found, numbered(&reached), steps - left, true))
}

/// What `f` gives, and the median time of up to five rounds, or fewer if they take over a second.
fn rounds<T>(mut f: impl FnMut() -> Outcome<T>) -> Outcome<(T, f64)> {
    let (begin, mut times) = (Instant::now(), vec![]);
    loop {
        let start = Instant::now();
        let out = f()?;
        times.push(start.elapsed().as_secs_f64());
        if times.len() == 5 || begin.elapsed().as_secs_f64() > 1.0 {
            return Ok((out, median(times)));
        }
    }
}

/// All three searches with the same clock, from the edges to the written generators.
fn solver(id: &str, name: &str, n: usize) -> Outcome<Record> {
    const STEPS: u64 = 3_000_000;
    let graph = graph(name, n)?;
    let ((found, written), package) = rounds(|| {
        let relation = Relation::new(&graph.points, graph.edges.iter().cloned())?;
        let found = automorphisms(&relation, &iprob_symmetry::Limits::default())?;
        let written = certificate(&graph, &found);
        std::hint::black_box(serde_json::to_string(&written)?);
        Ok((found, written))
    })?;
    require(found.status() == Status::Complete, "the search of the package was stopped")?;
    let (plain, plain_time) = rounds(|| {
        let out = plain_search(&graph, STEPS)?;
        std::hint::black_box(serde_json::to_string(&out.0)?);
        Ok(out)
    })?;
    let (better, better_time) = rounds(|| {
        let out = better_search(&graph, STEPS)?;
        std::hint::black_box(serde_json::to_string(&(&out.0, &out.1))?);
        Ok(out)
    })?;
    require(!better.3 || better.1 == found.orbits().ids(), "the better search found other orbits")?;
    let mut record = Record::new(id, json!({ "graph": name, "points": n, "steps_at_most": STEPS }));
    record.structure = vec![structure("symmetries", Origin::Proved, "each one is compared with every edge")];
    record.result = json!({
        "nodes": found.nodes(),
        "orbits": found.orbits().blocks(),
        "plain": { "steps": plain.1, "complete": plain.2 },
        "better": { "steps": better.2, "complete": better.3 },
    });
    record.certificates = vec![written];
    record.cost["seconds"] = json!({ "package": package, "plain": plain_time, "better": better_time });
    Ok(record)
}

// ---------------------------------------------------------------- other ways to propose a tree

fn ones(columns: &[&[u64]]) -> f64 {
    (0..columns[0].len()).map(|w| columns.iter().fold(u64::MAX, |all, column| all & column[w]).count_ones()).sum::<u32>().into()
}

/// The closest two of these pairs, then the closest two of the rest, and so on. The first of
/// equals wins. What comes with a pair is handed on.
fn closest<T>(mut pairs: Vec<(f64, usize, usize, T)>) -> Vec<(usize, usize, T)> {
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut taken, mut out) = (BTreeSet::new(), vec![]);
    for (_, a, b, with) in pairs {
        if !taken.contains(&a) && !taken.contains(&b) {
            taken.extend([a, b]);
            out.push((a, b, with));
        }
    }
    out
}

fn joined(groups: &[Vec<usize>], a: usize, b: usize) -> Vec<usize> {
    [&groups[a][..], &groups[b]].concat()
}

/// What two inputs say about the answer together and not alone: the mean of
/// `(answer - its mean) * (one - its mean) * (other - its mean)`, over both variances. If the
/// inputs are independent, the two sides of a node have the same row of this up to a factor,
/// whatever their gates and chances are.
fn together(train: &Rows) -> Vec<Vec<f64>> {
    let (x, y, count) = (train.inputs(), train.answer(), train.count() as f64);
    let share = |columns: &[&[u64]]| ones(columns) / count;
    let yes = share(&[y]);
    let on: Vec<f64> = x.iter().map(|column| share(&[column])).collect();
    let spread = |i: usize| (on[i] * (1.0 - on[i])).max(1.0 / count);
    let one = |i: usize, j: usize| {
        if i == j {
            return 0.0;
        }
        let (with, both) = (share(&[&x[i], &x[j], y]), share(&[&x[i], &x[j]]));
        let alone = on[j] * share(&[&x[i], y]) + on[i] * share(&[&x[j], y]);
        (with - alone - yes * both + 2.0 * yes * on[i] * on[j]) / (spread(i) * spread(j))
    };
    (0..x.len()).map(|i| (0..x.len()).map(|j| one(i, j)).collect()).collect()
}

fn up_to_a_factor(train: &Rows) -> Vec<usize> {
    let mut say = together(train);
    let mut groups: Vec<Vec<usize>> = (0..say.len()).map(|i| vec![i]).collect();
    while groups.len() > 1 {
        let g = groups.len();
        let dot = |a: usize, b: usize, one: usize, two: usize| -> f64 { (0..g).filter(|c| ![a, b].contains(c)).map(|c| say[one][c] * say[two][c]).sum() };
        // One minus the squared cosine of the angle, and the sign of the factor.
        let pair = |a: usize, b: usize| {
            let (both, lengths) = (dot(a, b, a, b), dot(a, b, a, a) * dot(a, b, b, b));
            (1.0 - both * both / lengths.max(1e-30), a, b, if both < 0.0 { -1.0 } else { 1.0 })
        };
        let mut pairs = closest((0..g).flat_map(|a| (a + 1..g).map(move |b| (a, b))).map(|(a, b)| pair(a, b)).collect());
        pairs.sort_by_key(|pair| pair.0);
        let mean = |&(a, b, s): &(usize, usize, f64), &(c, d, t): &(usize, usize, f64)| if a == c { 0.0 } else { (say[a][c] + s * say[b][c] + t * say[a][d] + s * t * say[b][d]) / 4.0 };
        let next = pairs.iter().map(|one| pairs.iter().map(|two| mean(one, two)).collect()).collect();
        groups = pairs.iter().map(|&(a, b, _)| joined(&groups, a, b)).collect();
        say = next;
    }
    groups.swap_remove(0)
}

fn output(gate: u8, left: &Column, right: &Column, rows: usize) -> Column {
    left.iter().zip(right).enumerate().map(|(w, (l, r))| apply(gate, *l, *r) & used(rows, w)).collect()
}

fn layer_by_layer(train: &Rows) -> Outcome<Vec<usize>> {
    let mut rows = Rows::new(train.count(), train.inputs().to_vec(), train.answer().to_vec())?;
    let mut groups: Vec<Vec<usize>> = (0..rows.width()).map(|i| vec![i]).collect();
    while groups.len() > 1 {
        let (mut columns, mut next) = (vec![], vec![]);
        for pair in propose(&Pairs::count(&rows).chance)?.order.chunks(2) {
            let sides = [0, 1].map(|k| &rows.inputs()[pair[k]]);
            // The gate whose output alone says most about the answer. An opposite says the same.
            let made = (0..16).step_by(2).map(|gate| output(gate, sides[0], sides[1], rows.count()));
            let scored = made.map(|column| {
                let t = score::tally(&column, &rows);
                (score::tally_loss(&t, &score::rates(&t)), column)
            });
            columns.push(scored.min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are 8 gates").1);
            next.push(joined(&groups, pair[0], pair[1]));
        }
        rows = Rows::new(rows.count(), columns, rows.answer().to_vec())?;
        groups = next;
    }
    Ok(groups.swap_remove(0))
}

/// How many bits are missing about the answers of these rows, given how many are no and yes.
fn missing([no, yes]: [f64; 2]) -> f64 {
    let part = |n: f64| if n > 0.0 { -n * (n / (no + yes)).log2() } else { 0.0 };
    part(no) + part(yes)
}

/// The rows by the values of `a` and `b` together, then of `c`, then of the answer.
fn split(rows: &Rows, [a, b, c]: [usize; 3]) -> [[[f64; 2]; 2]; 4] {
    let x = rows.inputs();
    let count = |yes: bool| -> [[f64; 2]; 4] {
        let some = |of: &[usize]| -> f64 {
            let mut columns: Vec<&[u64]> = of.iter().map(|&i| &x[i][..]).collect();
            if yes {
                columns.push(rows.answer());
            }
            if columns.is_empty() { rows.count() as f64 } else { ones(&columns) }
        };
        let (none, all) = (some(&[]), some(&[a, b, c]));
        let ([i, j, k], [ij, ik, jk]) = ([some(&[a]), some(&[b]), some(&[c])], [some(&[a, b]), some(&[a, c]), some(&[b, c])]);
        [[none - i - j - k + ij + ik + jk - all, k - ik - jk + all], [j - ij - jk + all, jk - all], [i - ij - ik + all, ik - all], [ij - all, all]]
    };
    let (every, yes) = (count(false), count(true));
    std::array::from_fn(|z| std::array::from_fn(|c| [every[z][c] - yes[z][c], yes[z][c]]))
}

/// For each pair, the gate that loses least if only its output is known and not both values, next
/// to each third column. Only the 5 gates that use both sides are tried, one of each two opposites.
fn no_symmetry(train: &Rows) -> Outcome<Vec<usize>> {
    let mut rows = Rows::new(train.count(), train.inputs().to_vec(), train.answer().to_vec())?;
    let mut groups: Vec<Vec<usize>> = (0..rows.width()).map(|i| vec![i]).collect();
    while groups.len() > 1 {
        let g = groups.len();
        let mut pairs = vec![];
        for (a, b) in (0..g).flat_map(|a| (a + 1..g).map(move |b| (a, b))) {
            let mut thirds: Vec<usize> = (0..g).filter(|c| ![a, b].contains(c)).collect();
            if thirds.is_empty() {
                thirds.push(a);
            }
            let cells: Vec<_> = thirds.iter().map(|&c| split(&rows, [a, b, c])).collect();
            let known: f64 = cells.iter().flatten().flatten().map(|cell| missing(*cell)).sum();
            let lost = |gate: u8| {
                let side = |cell: &[[[f64; 2]; 2]; 4], value: u8, c: usize| {
                    (0..4).filter(|z| gate >> z & 1 == value).fold([0.0; 2], |sum, z| [sum[0] + cell[z][c][0], sum[1] + cell[z][c][1]])
                };
                cells.iter().map(|cell| (0..4).map(|k| missing(side(cell, k & 1, usize::from(k >> 1)))).sum::<f64>()).sum::<f64>() - known
            };
            let (least, gate) = [1, 2, 4, 6, 8].map(|gate| (lost(gate), gate)).into_iter().reduce(|best, one| if one.0 < best.0 { one } else { best }).expect("there are 5");
            pairs.push((least, a, b, gate));
        }
        let pairs = closest(pairs);
        let columns = pairs.iter().map(|&(a, b, gate)| output(gate, &rows.inputs()[a], &rows.inputs()[b], rows.count())).collect();
        groups = pairs.iter().map(|&(a, b, _)| joined(&groups, a, b)).collect();
        rows = Rows::new(rows.count(), columns, rows.answer().to_vec())?;
    }
    Ok(groups.swap_remove(0))
}

/// The same rows with some inputs turned around.
fn negated(rows: &Rows, turned: &[bool]) -> Outcome<Rows> {
    let turn = |(column, turned): (&Column, &bool)| column.iter().enumerate().map(|(w, bits)| if *turned { !bits & used(rows.count(), w) } else { *bits }).collect();
    Ok(Rows::new(rows.count(), rows.inputs().iter().zip(turned).map(turn).collect(), rows.answer().to_vec())?)
}

fn trees(id: &str, task: &str, inputs: usize, count: usize, seed: u64) -> Outcome<Record> {
    if !TASKS.contains(&task) {
        return refuse(Code::Malformed, format!("`{task}` has no tree to find"));
    }
    let from = if task == "negated" { "shuffled" } else { task };
    let settings = Settings { task: from.into(), inputs, seed, train: count, validation: VALIDATION, test: TEST };
    let mut made = samples::make(&settings)?;
    if task == "negated" {
        let mut coins = samples::stream(seed, NEGATED_STREAM);
        let turned: Vec<bool> = (0..inputs).map(|_| coins.random()).collect();
        for rows in [&mut made.splits.train, &mut made.splits.validation, &mut made.splits.test] {
            *rows = negated(rows, &turned)?;
        }
    }
    let (train, validation, test) = (&made.splits.train, &made.splits.validation, &made.splits.test);

    // All fitting and choosing is over after this block.
    let learned = learn(train, validation, seed)?;
    let mut orders = vec![("profiles", learned.proposal.order.clone())];
    let (mut models, mut seconds): (Vec<(&str, Model)>, _) = (vec![], json!({}));
    for (name, propose) in [("up to a factor", (|rows| Ok(up_to_a_factor(rows))) as fn(&Rows) -> Outcome<Vec<usize>>), ("layer by layer", layer_by_layer), ("no symmetry", no_symmetry)] {
        let start = Instant::now();
        let order = propose(train)?;
        seconds[name] = json!(start.elapsed().as_secs_f64());
        models.push((name, gates(&Wiring::balanced(&order), train, validation, seed)?.0));
        orders.push((name, order));
    }
    let deeper = DEPTHS.into_iter().chain([16, 20]).map(|depth| (Model::Tree(Tree::fit(train, depth)), json!(depth))).collect();
    let (deeper, depth) = best(deeper, validation)?;
    models.push(("deeper tree", deeper));

    // From here on the evaluator, with the true tree and the test rows.
    let Some(wiring) = &made.wiring else { return refuse(Code::Malformed, "this task has no tree with so few inputs") };
    models.push(("true wiring", gates(wiring, train, validation, seed)?.0));
    let mut losses = json!({});
    for (name, fitted) in &learned.models {
        losses[if *name == "proposed" { "profiles" } else { *name }] = json!(loss(&fitted.model, test)?.bits);
    }
    for (name, model) in &models {
        losses[*name] = json!(loss(model, test)?.bits);
    }
    let selected = learned.models[learned.selected].0;
    let mut truth = below(wiring);
    truth.retain(|set| (smallest(task)..inputs).contains(&set.len()));
    let whole = |order: &[usize]| truth.is_subset(&below(&Wiring::balanced(order)));
    let found: serde_json::Map<_, _> = orders.iter().map(|(name, order)| (name.to_string(), json!(whole(order)))).collect();
    let mut record = Record::new(id, json!({ "task": task, "inputs": inputs, "train": count, "seed": seed, "validation": VALIDATION, "test": TEST }));
    record.structure = vec![
        structure("balanced shape of the tree", Origin::Assumed, "by all four ways"),
        structure("wiring", Origin::Inferred, "on training rows, not certified"),
        structure("gates", Origin::Inferred, "searched on training rows, the start chosen on validation rows"),
        structure("wiring of `true wiring`", Origin::Supplied, "to the reference only"),
    ];
    let proposed: serde_json::Map<_, _> = orders.into_iter().map(|(name, order)| (name.to_string(), json!(order))).collect();
    record.result = json!({ "test_bits": losses, "found": found, "orders": proposed, "selected": if selected == "proposed" { "profiles" } else { selected }, "depth": depth });
    record.cost["seconds"] = seconds;
    Ok(record)
}

pub fn check() -> Outcome<String> {
    // Quick scores against exact ones, with data that has ties too.
    for name in ["first", "second", "crossing"] {
        let counts = crate::demo::counts(name).expect("it is there");
        for way in Way::ALL {
            require(quick(way, &counts).3 == whole_search(Way::Each, &counts).3, format!("quick scores change the answer on {name}"))?;
        }
    }
    // Both plain searches end on small graphs, with the orbits of the package.
    for (name, sizes) in GRAPHS {
        for &n in sizes.iter().filter(|n| **n <= 32) {
            require(solver("later/solver", name, n)?.result["better"]["complete"] == json!(true), format!("{name} {n} was stopped"))?;
        }
    }
    // The cells of three columns, by going through the rows.
    let settings = Settings { task: "biased".into(), inputs: 8, seed: 905, train: 777, validation: 64, test: 64 };
    let rows = samples::make(&settings)?.splits.train;
    let mut row = vec![];
    let mut slow = [[[0.0; 2]; 2]; 4];
    for r in 0..rows.count() {
        rows.read(r, &mut row);
        slow[2 * usize::from(row[5]) + usize::from(row[2])][usize::from(row[7])][usize::from(crate::data::bit(rows.answer(), r))] += 1.0;
    }
    require(split(&rows, [5, 2, 7]) == slow, "the counts of three columns are wrong")?;
    // On all rows of `shuffled`, each once, every way finds the tree. Turned inputs only stop `profiles`.
    let settings = Settings { task: "shuffled".into(), inputs: 8, seed: 905, train: 64, validation: 64, test: 64 };
    let rule = samples::rule(&settings)?.expect("it has a tree");
    let every = samples::every_row(8, |_| false)?;
    let all = Rows::new(every.count(), every.inputs().to_vec(), samples::answers(&rule, &every)?)?;
    let found = |rows: &Rows, order: Vec<usize>| -> bool { rows.width() == 8 && below(&Wiring::balanced(&order)) == below(&rule.wiring) };
    let turned = negated(&all, &[true, false, false, true, true, false, true, false])?;
    for rows in [&all, &turned] {
        require(found(rows, up_to_a_factor(rows)) && found(rows, no_symmetry(rows)?), "exact counts do not give the tree")?;
    }
    require(found(&all, layer_by_layer(&all)?), "layer by layer does not give the tree")?;
    Ok("quick scores with exact ones, a second plain search with the package, and other ways to propose a tree on whole truth tables".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_checks() {
        check().unwrap();
    }

    #[test]
    fn cases_are_only_in_the_later_trial_and_have_their_own_seeds() {
        assert!(cases(Stage::Full).unwrap().is_empty() && cases(Stage::Pilot).unwrap().is_empty());
        let mine = cases(Stage::Later).unwrap();
        assert_eq!(mine.iter().collect::<BTreeSet<_>>().len(), mine.len());
        assert!(run("later/trees/parity/8/64/1").is_err() && run("later/search/n0/s1").is_err() && run("later/x").is_err());
    }

    #[test]
    fn a_stopped_search_says_so() {
        let graph = graph("cube", 16).unwrap();
        let (_, _, steps, ended) = better_search(&graph, 20).unwrap();
        assert_eq!((steps, ended), (20, false));
    }
}
