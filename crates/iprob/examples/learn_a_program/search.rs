//! Two ways to find the gates of a program from rows alone.

use crate::data::{bit, random, used, Budget, Column, Rows, Stream, Training, Wiring};
use crate::program::{apply, Gate, Program, AND, OR, XOR};
use crate::score::{loss, rates, tally, tally_loss, Tally, TIE};
use iprob::{Error, Result};
use rand::seq::SliceRandom;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use std::collections::HashSet;
use std::time::Instant;

/// How many tables a gate can have.
const GATES: usize = 16;

/// One start of a search, up to where it stopped.
#[derive(Clone, Debug, Serialize)]
pub struct Start {
    /// `greedy` or `random`.
    pub from: &'static str,
    /// Bits per training row. For `replace`, the loss of the whole program at the start and
    /// after each pass. For `bottom_up`, what is unknown about the answer after the gate chosen
    /// at each node, without smoothing.
    pub trace: Vec<f64>,
    /// Passes over the nodes, with the last one that changed nothing. 0 for `bottom_up`.
    pub passes: usize,
    /// How many different root columns were seen on the training rows among the programs scored.
    /// A column and its opposite count as two. For `bottom_up` this is 1, the final one. Nothing
    /// if they were not counted: that takes about as long as the search, and more memory.
    pub distinct_outputs: Option<usize>,
    /// Of the final program, with smoothed root rates.
    pub training_loss: f64,
    pub validation_loss: f64,
}

/// What a search found, and what it took.
#[derive(Clone, Debug, Serialize)]
pub struct Found {
    /// The program of the chosen start, with root rates from the training rows.
    pub program: Program,
    pub starts: Vec<Start>,
    /// Which start was chosen: the lowest validation loss, or the first of those.
    pub chosen: usize,
    /// How many gates were tried at a node, each time against all training rows. This includes
    /// trying the gate that is already there, and the work for a greedy start.
    pub evaluations: usize,
    /// Starts after the first.
    pub restarts: usize,
    /// Passes over all starts.
    pub passes: usize,
    /// Different root columns, as in [`Start`], over all starts together.
    pub distinct_outputs: Option<usize>,
    /// Of the chosen program.
    pub training_loss: f64,
}

/// A program on the training rows, with the column of every node kept. After a change only the
/// nodes that depend on it are worked out again: in a tree, those on the way to the root.
struct Cached<'a> {
    wiring: &'a Wiring,
    train: &'a Rows,
    gates: Vec<Gate>,
    columns: Vec<Column>,
    /// For each node, the later nodes that depend on it, in order.
    above: Vec<Vec<usize>>,
}

impl<'a> Cached<'a> {
    fn new(wiring: &'a Wiring, train: &'a Rows, gates: Vec<Gate>) -> Self {
        let n = wiring.nodes.len();
        let above = |k: usize| {
            let mut changed = vec![false; wiring.inputs + n];
            changed[wiring.inputs + k] = true;
            for j in k + 1..n {
                changed[wiring.inputs + j] = wiring.nodes[j].iter().any(|&side| changed[side]);
            }
            (k + 1..n).filter(|j| changed[wiring.inputs + j]).collect()
        };
        let columns = vec![vec![0; train.answer().len()]; n];
        let mut new = Self { wiring, train, gates, columns, above: (0..n).map(above).collect() };
        (0..n).for_each(|k| new.refresh(k));
        new
    }

    /// Work out one node from its two sides.
    fn refresh(&mut self, k: usize) {
        let (inputs, gate) = (self.wiring.inputs, self.gates[k]);
        let (before, rest) = self.columns.split_at_mut(k);
        let side = |i: usize| if i < inputs { &self.train.inputs()[i] } else { &before[i - inputs] };
        let [left, right] = self.wiring.nodes[k].map(side);
        for ((out, l), r) in rest[0].iter_mut().zip(left).zip(right) {
            *out = apply(gate, *l, *r);
        }
        if let Some(last) = rest[0].last_mut() {
            *last &= used(self.train.count(), left.len() - 1);
        }
    }

    fn set(&mut self, k: usize, gate: Gate) {
        if self.gates[k] == gate {
            return;
        }
        self.gates[k] = gate;
        self.refresh(k);
        for i in 0..self.above[k].len() {
            self.refresh(self.above[k][i]);
        }
    }

    fn root(&self) -> &Column {
        &self.columns[self.columns.len() - 1]
    }

    /// Bits per training row, with the root rates fitted to these gates.
    fn loss(&self) -> f64 {
        let t = tally(self.root(), self.train);
        tally_loss(&t, &rates(&t))
    }

    fn program(&self) -> Result<Program> {
        Program::new(self.wiring.clone(), self.gates.clone(), rates(&tally(self.root(), self.train)))
    }
}

/// What is unknown about the answer once the value is known, in bits, without smoothing.
fn unknown(t: &Tally) -> f64 {
    tally_loss(t, &t.map(|[no, yes]| yes as f64 / (no + yes) as f64))
}

/// The gates chosen from the inputs up, and what is unknown after each. Tries 16 per node.
fn greedy<'a>(wiring: &'a Wiring, train: &'a Rows) -> (Cached<'a>, Vec<f64>) {
    let mut found = Cached::new(wiring, train, vec![0; wiring.nodes.len()]);
    let mut trace = vec![];
    for k in 0..wiring.nodes.len() {
        let mut best = (0, f64::INFINITY);
        for gate in 0..GATES as Gate {
            found.gates[k] = gate;
            found.refresh(k);
            let left = unknown(&tally(&found.columns[k], train));
            if left < best.1 - TIE {
                best = (gate, left);
            }
        }
        found.gates[k] = best.0;
        found.refresh(k);
        trace.push(best.1);
    }
    (found, trace)
}

/// What one start of [`climb`] did.
struct Climb {
    trace: Vec<f64>,
    passes: usize,
    evaluations: usize,
    seen: HashSet<Column>,
}

/// Go over the groups of nodes in a new order each pass. For each group try all gates on all its
/// nodes together, and keep the best if it is better than what is there. Stops after a pass that
/// changed nothing, or when the next group could take more than `most` evaluations.
/// This has the training rows only, so the validation rows cannot affect any gate. The different
/// outputs are kept in `seen` only if `count` is set, which changes nothing else.
fn climb(at: &mut Cached, groups: &mut [Vec<usize>], passes: usize, most: usize, random: &mut ChaCha8Rng, count: bool) -> Climb {
    let mut now = at.loss();
    let mut c = Climb { trace: vec![now], passes: 0, evaluations: 0, seen: HashSet::from([at.root().clone()]) };
    let mut out_of_budget = false;
    while c.passes < passes && !out_of_budget {
        let before = now;
        groups.shuffle(random);
        for group in groups.iter() {
            let tries = GATES.pow(group.len() as u32);
            if c.evaluations + tries > most {
                out_of_budget = true;
                break;
            }
            let mut best: Vec<Gate> = group.iter().map(|&k| at.gates[k]).collect();
            for t in 0..tries {
                for (i, &k) in group.iter().enumerate() {
                    at.set(k, (t >> (4 * i) & 15) as Gate);
                }
                if count && !c.seen.contains(at.root()) {
                    c.seen.insert(at.root().clone());
                }
                let loss = at.loss();
                if loss < now - TIE {
                    now = loss;
                    best = group.iter().map(|&k| at.gates[k]).collect();
                }
            }
            c.evaluations += tries;
            group.iter().zip(best).for_each(|(&k, gate)| at.set(k, gate));
        }
        c.passes += 1;
        c.trace.push(now);
        if now == before {
            break;
        }
    }
    c
}

/// Refuse wiring that is not a program, and rows that do not fit it or are missing.
fn fits(given: &Training) -> Result<()> {
    Program::new(given.wiring.clone(), vec![0; given.wiring.nodes.len()], [0.5; 2])?;
    for rows in [given.train, given.validation] {
        if rows.width() != given.wiring.inputs {
            return Err(Error::SizeMismatch { got: rows.width(), want: given.wiring.inputs });
        }
        if rows.count() == 0 {
            return Err(Error::Malformed("there are no rows to learn from".into()));
        }
    }
    Ok(())
}

/// From the inputs up, give each node the gate after which the least is unknown about the
/// answer, and never change it again. The first such gate wins a tie.
pub fn bottom_up(given: &Training) -> Result<Found> {
    fits(given)?;
    let (found, trace) = greedy(given.wiring, given.train);
    let (program, training_loss) = (found.program()?, found.loss());
    let validation_loss = loss(&program, given.validation)?.bits;
    let start = Start { from: "greedy", trace, passes: 0, distinct_outputs: Some(1), training_loss, validation_loss };
    let evaluations = GATES * given.wiring.nodes.len();
    Ok(Found {
        program,
        starts: vec![start],
        chosen: 0,
        evaluations,
        restarts: 0,
        passes: 0,
        distinct_outputs: Some(1),
        training_loss,
    })
}

/// Start with a whole program and change one gate at a time, whenever that lowers the training
/// loss with refitted root rates. The random numbers come from `Stream::Search`.
/// `count` is whether to count the different outputs. It does not change what is found.
pub fn replace(given: &Training, budget: &Budget, random: &mut ChaCha8Rng, count: bool) -> Result<Found> {
    search(given, 1, 1 + budget.random_starts, budget.passes, usize::MAX, random, count)
}

/// The most passes for each start of [`matched`].
pub const PASSES: usize = 10;

/// Like [`replace`], but `together` gates change at a time, and new random starts are made until
/// `evaluations` are used up. Trying one setting of all gates in a group is one evaluation. This
/// compares changing one gate with changing two at equal cost. It is not the main learner.
pub fn matched(given: &Training, together: usize, evaluations: usize, random: &mut ChaCha8Rng, count: bool) -> Result<Found> {
    search(given, together, usize::MAX, PASSES, evaluations, random, count)
}

fn search(
    given: &Training,
    together: usize,
    most_starts: usize,
    passes: usize,
    most: usize,
    random: &mut ChaCha8Rng,
    count: bool,
) -> Result<Found> {
    fits(given)?;
    let n = given.wiring.nodes.len();
    let mut groups: Vec<Vec<usize>> = match together {
        1 => (0..n).map(|k| vec![k]).collect(),
        2 => (0..n).flat_map(|a| (a + 1..n).map(move |b| vec![a, b])).collect(),
        _ => return Err(Error::Malformed("change one or two gates at a time".into())),
    };
    let tries = GATES.pow(together as u32);
    let mut evaluations = GATES * n;
    if groups.is_empty() || most < evaluations {
        return Err(Error::Malformed("too few nodes or evaluations for this search".into()));
    }
    let (mut starts, mut programs, mut seen) = (vec![], vec![], HashSet::new());
    while starts.len() < most_starts && (starts.is_empty() || most - evaluations >= tries) {
        let (from, mut at) = if starts.is_empty() {
            ("greedy", greedy(given.wiring, given.train).0)
        } else {
            let gates = (0..n).map(|_| random.random_range(0..GATES as Gate)).collect();
            ("random", Cached::new(given.wiring, given.train, gates))
        };
        let c = climb(&mut at, &mut groups, passes, most - evaluations, random, count);
        evaluations += c.evaluations;
        let program = at.program()?;
        starts.push(Start {
            from,
            trace: c.trace,
            passes: c.passes,
            distinct_outputs: count.then_some(c.seen.len()),
            training_loss: at.loss(),
            validation_loss: loss(&program, given.validation)?.bits,
        });
        programs.push(program);
        seen.extend(c.seen);
    }
    let mut chosen = 0;
    for (i, start) in starts.iter().enumerate() {
        if start.validation_loss < starts[chosen].validation_loss - TIE {
            chosen = i;
        }
    }
    Ok(Found {
        program: programs.swap_remove(chosen),
        chosen,
        evaluations,
        restarts: starts.len() - 1,
        passes: starts.iter().map(|s| s.passes).sum(),
        distinct_outputs: count.then_some(seen.len()),
        training_loss: starts[chosen].training_loss,
        starts,
    })
}

/// Every node for one row, the plain way. Shares nothing with the columns, to check them.
fn by_row(wiring: &Wiring, gates: &[Gate], row: &[bool]) -> Vec<bool> {
    let mut values = row.to_vec();
    for ([left, right], gate) in wiring.nodes.iter().zip(gates) {
        values.push(gate >> (2 * usize::from(values[*left]) + usize::from(values[*right])) & 1 == 1);
    }
    values.split_off(row.len())
}

/// Small teachers for the checks: which gate each layer has, the lowest first and then in turn.
const TEACHERS: [(&str, [Gate; 2]); 2] = [("or/and", [OR, AND]), ("parity", [XOR, XOR])];

/// Fair inputs with the answers of a teacher on neighbouring pairs.
fn example(width: usize, count: usize, layers: [Gate; 2], random: &mut ChaCha8Rng) -> Result<Rows> {
    let wiring = Wiring::balanced(&(0..width).collect::<Vec<_>>());
    let mut layer = vec![0; width];
    for [left, right] in &wiring.nodes {
        layer.push(1 + layer[*left].max(layer[*right]));
    }
    let gates: Vec<Gate> = layer[width..].iter().map(|l| layers[(l - 1) % 2]).collect();
    let words = count.div_ceil(64);
    let mut inputs: Vec<Column> = (0..width).map(|_| (0..words).map(|_| random.random()).collect()).collect();
    inputs.iter_mut().for_each(|column| column[words - 1] &= used(count, words - 1));
    let mut answer = vec![0; words];
    for r in 0..count {
        let row: Vec<bool> = inputs.iter().map(|column| bit(column, r)).collect();
        answer[r / 64] |= u64::from(by_row(&wiring, &gates, &row)[wiring.nodes.len() - 1]) << (r % 64);
    }
    Rows::new(count, inputs, answer)
}

fn examples(width: usize, seed: u64, layers: [Gate; 2]) -> Result<(Wiring, Rows, Rows)> {
    let train = example(width, 4096, layers, &mut random(seed, Stream::Train))?;
    let validation = example(width, 1024, layers, &mut random(seed, Stream::Validation))?;
    Ok((Wiring::balanced(&(0..width).collect::<Vec<_>>()), train, validation))
}

/// The lowest training loss of all 16^3 programs on four inputs. Counts the rows of each of the
/// 16 possible inputs once, and then runs every program on those.
fn exhaustive(wiring: &Wiring, train: &Rows) -> f64 {
    let (mut counts, mut row) = ([[0; 2]; 16], vec![]);
    for r in 0..train.count() {
        train.read(r, &mut row);
        let which = row.iter().fold(0, |w, &on| 2 * w + usize::from(on));
        counts[which][usize::from(bit(train.answer(), r))] += 1;
    }
    let one = |p: usize| {
        let gates = [0, 4, 8].map(|shift| (p >> shift & 15) as Gate);
        let mut t = [[0; 2]; 2];
        for (which, [no, yes]) in counts.iter().enumerate() {
            let row = [3, 2, 1, 0].map(|i| which >> i & 1 == 1);
            let root = usize::from(by_row(wiring, &gates, &row)[2]);
            t[root][0] += no;
            t[root][1] += yes;
        }
        tally_loss(&t, &rates(&t))
    };
    (0..GATES.pow(3)).map(one).fold(f64::INFINITY, f64::min)
}

/// Change random gates, and compare every kept column and the loss with a fresh evaluation.
fn check_cache(wiring: &Wiring, train: &Rows, changes: usize, random: &mut ChaCha8Rng) -> Result<()> {
    let n = wiring.nodes.len();
    let mut rows = vec![vec![]; train.count()];
    rows.iter_mut().enumerate().for_each(|(r, row)| train.read(r, row));
    let mut at = Cached::new(wiring, train, vec![0; n]);
    for _ in 0..changes {
        at.set(random.random_range(0..n), random.random_range(0..GATES as Gate));
        let mut fresh = vec![vec![0u64; train.answer().len()]; n];
        for (r, row) in rows.iter().enumerate() {
            for (column, on) in fresh.iter_mut().zip(by_row(wiring, &at.gates, row)) {
                column[r / 64] |= u64::from(on) << (r % 64);
            }
        }
        let program = at.program()?;
        if at.columns != fresh || program.columns(train)? != fresh {
            return Err(Error::Malformed("a kept column differs from a fresh one".into()));
        }
        if (at.loss() - loss(&program, train)?.bits).abs() > 1e-9 {
            return Err(Error::Malformed("the loss from counts differs from the loss by row".into()));
        }
    }
    Ok(())
}

/// Compare the search with all programs at width 4, and any shortcut in scoring with scoring
/// from scratch. An error says which check failed. Also prints how far the searches stay from
/// the best program, and the time at width 32. All losses are on training rows.
pub fn check() -> Result<()> {
    let mut g = random(0, Stream::Search);
    for (width, count) in [(4, 100), (8, 1000), (32, 257)] {
        let train = example(width, count, [OR, AND], &mut g)?;
        check_cache(&Wiring::balanced(&(0..width).collect::<Vec<_>>()), &train, 200, &mut g)?;
    }
    // Inputs and nodes used more than once, on both sides, and a node that leads nowhere.
    let reused = Wiring { inputs: 4, nodes: vec![[0, 1], [4, 4], [4, 2], [0, 3], [5, 6], [8, 0]] };
    check_cache(&reused, &example(4, 130, [OR, AND], &mut g)?, 200, &mut g)?;
    println!("kept columns agree with fresh ones after 800 random changes");

    let budget = Budget { random_starts: 7, passes: 10 };
    for (name, layers) in TEACHERS {
        for seed in 0..2 {
            let (wiring, train, validation) = examples(4, seed, layers)?;
            let given = Training { wiring: &wiring, train: &train, validation: &validation };
            let best = exhaustive(&wiring, &train);
            let up = bottom_up(&given)?.training_loss - best;
            let one = replace(&given, &budget, &mut random(seed, Stream::Search), false)?.training_loss - best;
            if up.min(one) < -1e-9 {
                return Err(Error::Malformed("a search beats the best of all programs".into()));
            }
            println!("width 4, {name}, seed {seed}: best {best:.4} bits, bottom_up +{up:.4}, replace +{one:.4}");
        }
    }
    for width in [8, 16] {
        for seed in 0..2 {
            let (wiring, train, validation) = examples(width, seed, [XOR, XOR])?;
            let given = Training { wiring: &wiring, train: &train, validation: &validation };
            let [one, two] = [1, 2].map(|n| matched(&given, n, 10_000, &mut random(seed, Stream::Search), false));
            let (one, two) = (one?, two?);
            println!(
                "width {width}, parity, seed {seed}: one gate at a time {:.4} bits after {}, two {:.4} after {}",
                one.training_loss, one.evaluations, two.training_loss, two.evaluations
            );
        }
    }
    for seed in 0..2 {
        let (wiring, train, validation) = examples(32, seed, [OR, AND])?;
        let given = Training { wiring: &wiring, train: &train, validation: &validation };
        let clock = Instant::now();
        let up = bottom_up(&given)?;
        let first = clock.elapsed();
        let one = replace(&given, &budget, &mut random(seed, Stream::Search), false)?;
        println!(
            "width 32, or/and, seed {seed}: bottom_up {:.4} bits in {first:.1?}, replace {:.4} in {:.1?} for {} gates",
            up.training_loss,
            one.training_loss,
            clock.elapsed() - first,
            one.evaluations
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(found: &Found) -> String {
        serde_json::to_string(found).unwrap()
    }

    #[test]
    fn searches_agree_with_scoring_from_scratch_and_with_all_programs() {
        check().unwrap();
    }

    #[test]
    fn a_seed_gives_one_result() {
        let (wiring, train, validation) = examples(16, 3, [OR, AND]).unwrap();
        let given = Training { wiring: &wiring, train: &train, validation: &validation };
        let budget = Budget { random_starts: 7, passes: 10 };
        let run = |seed| replace(&given, &budget, &mut random(seed, Stream::Search), true).unwrap();
        // Not counting the outputs leaves all else as it was.
        let (mut counted, plain) = (run(3), replace(&given, &budget, &mut random(3, Stream::Search), false).unwrap());
        assert!(counted.distinct_outputs.is_some() && plain.distinct_outputs.is_none());
        counted.distinct_outputs = None;
        counted.starts.iter_mut().for_each(|start| start.distinct_outputs = None);
        assert_eq!(json(&counted), json(&plain));
        assert_eq!(json(&run(3)), json(&run(3)));
        assert_ne!(json(&run(3)), json(&run(4)));
        let two = || matched(&given, 2, 40_000, &mut random(3, Stream::Search), true).unwrap();
        assert_eq!(json(&two()), json(&two()));
    }

    #[test]
    fn a_search_reports_what_it_did() {
        let (wiring, train, validation) = examples(8, 5, [OR, AND]).unwrap();
        let given = Training { wiring: &wiring, train: &train, validation: &validation };
        let budget = Budget { random_starts: 7, passes: 10 };
        let found = replace(&given, &budget, &mut random(5, Stream::Search), true).unwrap();
        assert_eq!((found.starts.len(), found.restarts), (8, 7));
        assert_eq!(found.evaluations, 16 * 7 * (1 + found.passes));
        for start in &found.starts {
            assert_eq!(start.trace.len(), start.passes + 1);
            assert!(start.trace.windows(2).all(|w| w[1] <= w[0]));
            // It stopped for one of the two reasons only.
            let [.., before, last] = start.trace[..] else { panic!() };
            assert!(before == last || start.passes == 10);
            assert_eq!(start.trace[start.passes], start.training_loss);
            assert!(found.starts[found.chosen].validation_loss <= start.validation_loss + TIE);
        }
        assert!((loss(&found.program, &train).unwrap().bits - found.training_loss).abs() < 1e-9);
        // The last gate that `bottom_up` picks decides what is unknown at the root.
        let up = bottom_up(&given).unwrap();
        assert_eq!((up.evaluations, up.starts[0].trace.len()), (112, 7));
        assert!(up.starts[0].trace[6] <= up.training_loss);
        for together in [1, 2] {
            let found = matched(&given, together, 10_000, &mut random(5, Stream::Search), true).unwrap();
            assert!(found.evaluations <= 10_000 && found.evaluations + 16usize.pow(together as u32) > 10_000);
        }
    }

    #[test]
    fn validation_answers_only_choose_the_start() {
        let (wiring, train, validation) = examples(16, 1, [OR, AND]).unwrap();
        let words = validation.answer().len();
        let opposite = (0..words).map(|w| !validation.answer()[w] & used(1024, w)).collect();
        let other = Rows::new(1024, validation.inputs().to_vec(), opposite).unwrap();
        let budget = Budget { random_starts: 7, passes: 10 };
        let run = |validation| {
            let given = Training { wiring: &wiring, train: &train, validation };
            let up = bottom_up(&given).unwrap();
            (replace(&given, &budget, &mut random(1, Stream::Search), true).unwrap(), up)
        };
        let ((a, up_a), (b, up_b)) = (run(&validation), run(&other));
        assert_eq!(up_a.program, up_b.program);
        assert_eq!((a.evaluations, a.passes, a.distinct_outputs), (b.evaluations, b.passes, b.distinct_outputs));
        for (x, y) in a.starts.iter().zip(&b.starts) {
            assert_eq!((&x.trace, x.distinct_outputs), (&y.trace, y.distinct_outputs));
        }
        assert_ne!(a.chosen, b.chosen);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let (wiring, train, validation) = examples(4, 0, [OR, AND]).unwrap();
        let (_, wide, _) = examples(8, 0, [OR, AND]).unwrap();
        let none = Rows::new(0, vec![vec![]; 4], vec![]).unwrap();
        let later = Wiring { inputs: 4, nodes: vec![[0, 5], [1, 2]] };
        let refused = |wiring, train, validation| bottom_up(&Training { wiring, train, validation }).is_err();
        assert!(refused(&wiring, &wide, &validation) && refused(&wiring, &train, &wide));
        assert!(refused(&wiring, &none, &validation) && refused(&wiring, &train, &none));
        assert!(refused(&later, &train, &validation));
        let given = Training { wiring: &wiring, train: &train, validation: &validation };
        let mut g = random(0, Stream::Search);
        assert!(matched(&given, 3, 1000, &mut g, true).is_err() && matched(&given, 1, 47, &mut g, true).is_err());
    }
}
