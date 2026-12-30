//! Which models have to be fitted, and which say the same as another one.
//!
//! | cases | what is asked |
//! |---|---|
//! | `order` | the 15 ways to group four inputs, and which of them tells more |
//! | `partitions/...` | which of the 15 predicts best, if each fits a rate to every list of counts |
//! | `diagrams` | the same joint distributions is not the same as the same predictions |
//! | `relabel/...` | may models be merged if they are the same after renaming the inputs? |
//! | `average/...` | an average over all programs, from one program of each kind |
//! | `whole/...` | every program on 8 inputs, by putting together those on 4 |
//! | `flips/...` | rewriting wide programs one gate at a time, without a truth table |
//! | `climb/...` | what these rewrites save in a real search on 16 and 32 inputs |
//!
//! The wiring of all programs is supplied. Nothing here looks for symmetries by search: each
//! merge follows from a fact about gates that is given and checked.

use crate::adapters::information;
use crate::data::{self, random, Column, Config, Rows, Stream, Task, Training, Wiring};
use crate::demo::{self, entries, flip_left, flip_right, negate, Counts, Setting, Table, Way};
use crate::program::{apply, Gate, Program};
use crate::record::{refuse, require, structure, Certificate, Code, Origin, Outcome, Record, Stage, Written};
use crate::score::{rates, tally, tally_loss, Tally, TIE};
use crate::search::{bottom_up, replace};
use iprob::{rat_f64, rat_int, Containment, Diagram, Information, ModelClass, Rational, Space};
use iprob_symmetry::{Partition, Permutation, PermutationGroup, Relation};
use rand::seq::SliceRandom;
use rand::Rng;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

const ROWS: usize = 16;
const NAMES: [&str; 4] = ["A", "B", "C", "D"];

fn ratio(a: u32, b: u32) -> Rational {
    Rational::new(a.into(), b.into())
}

/// The four bits of a row, the first input first.
fn row(x: usize) -> [usize; 4] {
    [3, 2, 1, 0].map(|k| x >> k & 1)
}

/// The middle of some times.
fn middle(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// What `f` gives, and the middle of the times it takes.
fn timed<T>(times: usize, mut f: impl FnMut() -> T) -> (T, f64) {
    let mut seconds = vec![];
    loop {
        let start = Instant::now();
        let out = f();
        seconds.push(start.elapsed().as_secs_f64());
        if seconds.len() == times {
            return (out, middle(seconds));
        }
    }
}

// ------------------------------------------------------------------ groups of inputs

/// All ways to put four inputs in groups. The first has one group, the last has four.
pub fn groupings() -> Vec<Partition> {
    let mut all = vec![vec![0]];
    for _ in 1..4 {
        let longer = |ids: &Vec<usize>| {
            let new = ids.iter().max().expect("it is not empty") + 1;
            (0..=new).map(|id| [&ids[..], &[id]].concat()).collect::<Vec<_>>()
        };
        all = all.iter().flat_map(longer).collect();
    }
    all.into_iter().map(|ids| Partition::by(4, |i| ids[i])).collect()
}

/// `AB|CD`
fn name(groups: &Partition) -> String {
    let one = |group: Vec<usize>| group.into_iter().map(|i| NAMES[i]).collect::<String>();
    groups.members().into_iter().map(one).collect::<Vec<_>>().join("|")
}

/// The rows that have the same number of ones in every group. This is a proposal: that the
/// answer does not depend on more is an assumption, so it has no certificate.
pub fn counted(groups: &Partition) -> Partition {
    Partition::by(ROWS, |x| {
        let mut on = vec![0; groups.blocks()];
        row(x).iter().zip(groups.ids()).for_each(|(bit, &group)| on[group] += bit);
        on
    })
}

/// Two points that are together in `one` and apart in `other`.
fn torn(one: &Partition, other: &Partition) -> Option<[usize; 2]> {
    let pairs = (0..one.points()).flat_map(|a| (a + 1..one.points()).map(move |b| [a, b]));
    let same = |p: &Partition, [a, b]: [usize; 2]| p.ids()[a] == p.ids()[b];
    pairs.into_iter().find(|&pair| same(one, pair) && !same(other, pair))
}

fn four_bits() -> Outcome<Space> {
    let bits = NAMES.map(|name| Space::new(name, &["0", "1"]));
    let mut all = Space::unit();
    for bit in bits {
        all = all.times(&bit?);
    }
    Ok(all)
}

/// The 15 groupings, and which of them tells at least as much as which.
fn order(id: &str) -> Outcome<Record> {
    let (groups, space) = (groupings(), four_bits()?);
    let rows: Vec<_> = groups.iter().map(counted).collect();
    let different: BTreeSet<_> = rows.iter().map(|p| p.ids().to_vec()).collect();
    require(groups.len() == 15 && different.len() == 15, "15 groupings should give 15 partitions of the rows")?;
    let known = rows.iter().map(|p| information(&space, p)).collect::<Outcome<Vec<_>>>()?;
    let mut record = Record::new(id, json!({ "inputs": NAMES }));
    // `below[a][b]`: a can tell apart all that b can, so every model of b is one of a.
    let mut below = vec![vec![false; 15]; 15];
    let mut apart = vec![];
    for a in 0..15 {
        for b in 0..15 {
            // Four ways: on the inputs, on the rows, by the library, and pair by pair.
            below[a][b] = rows[a].refines(&rows[b])?;
            let ways = [groups[a].refines(&groups[b])?, known[a].tells(&known[b])?, torn(&rows[a], &rows[b]).is_none()];
            require(ways == [below[a][b]; 3], format!("{} and {}: the ways to compare differ", name(&groups[a]), name(&groups[b])))?;
        }
    }
    for a in 0..15 {
        for b in a + 1..15 {
            if let (Some(first), Some(second)) = (torn(&rows[a], &rows[b]), torn(&rows[b], &rows[a])) {
                apart.push(json!({ "one": name(&groups[a]), "other": name(&groups[b]), "together_in_one": first.map(|x| format!("{x:04b}")), "together_in_other": second.map(|x| format!("{x:04b}")) }));
                let [one, other] = [a, b].map(|k| rows[k].ids().to_vec());
                record.certificates.push(Certificate::Incomparable { one, other, first, second });
            }
        }
    }
    let strict = |a: usize, b: usize| a != b && below[a][b];
    let next = |a: usize, b: usize| strict(a, b) && !(0..15).any(|c| strict(a, c) && strict(c, b));
    let steps: Vec<_> = (0..225).filter(|k| next(k / 15, k % 15)).map(|k| [name(&groups[k / 15]), name(&groups[k % 15])]).collect();
    record.structure = vec![
        structure("groupings", Origin::Supplied, "all 15, none left out"),
        structure("which tells more", Origin::Proved, "all pairs of the 16 rows were compared"),
    ];
    record.result = json!({
        "groupings": groups.iter().zip(&rows).map(|(g, p)| json!({ "groups": name(g), "blocks": p.blocks(), "block_of_each_row": p.ids() })).collect::<Vec<_>>(),
        "different_partitions_of_rows": different.len(),
        "one_tells_more": (0..225).filter(|k| strict(k / 15, k % 15)).count(),
        "neither_tells_more": apart.len(),
        "finer_and_next_coarser": steps,
        "witnesses": apart,
    });
    Ok(record)
}

/// What is true, as the chance of yes for each row. No learner sees it.
fn truth(task: &str, seed: u64) -> Outcome<[f64; ROWS]> {
    let mut g = random(seed, Stream::Teacher);
    let mut draw = || f64::from(g.random_range(1..16u32)) / 16.0;
    Ok(match task {
        // One of the 15 groupings, AB|CD, is exactly right. So this is planted.
        "grouped" => {
            let by: [f64; 9] = std::array::from_fn(|_| draw());
            std::array::from_fn(|x| by[3 * (row(x)[0] + row(x)[1]) + row(x)[2] + row(x)[3]])
        }
        // A rate of its own for each row. Only the finest grouping is right.
        "unplanned" => std::array::from_fn(|_| draw()),
        // (A and C) or (B and D). AC|BD happens to be right.
        "crossing" => std::array::from_fn(|x| if matches!(row(x), [1, _, 1, _] | [_, 1, _, 1]) { 0.875 } else { 0.125 }),
        _ => return refuse(Code::Malformed, format!("there is no task `{task}`")),
    })
}

/// How often each input is on. They are independent, and not equally common.
const ON: [f64; 4] = [0.25, 0.5, 0.5, 0.75];

fn sample(truth: &[f64; ROWS], count: usize, seed: u64, stream: Stream) -> Counts {
    let mut g = random(seed, stream);
    let mut counts = [[0; 2]; ROWS];
    for _ in 0..count {
        let x = ON.iter().fold(0, |x, &p| 2 * x + usize::from(g.random_bool(p)));
        counts[x][usize::from(g.random_bool(truth[x]))] += 1;
    }
    counts
}

/// The counts of each block, added up.
fn sums(blocks: &Partition, counts: &Counts) -> Vec<[u32; 2]> {
    let mut out = vec![[0; 2]; blocks.blocks()];
    for (&b, [no, yes]) in blocks.ids().iter().zip(counts) {
        out[b][0] += no;
        out[b][1] += yes;
    }
    out
}

/// Bits per answer if row `x` has the chance `p[x]`, for weights of no and yes that add to `n`.
fn bits(p: &[f64], weights: impl Iterator<Item = [f64; 2]>, n: f64) -> f64 {
    let one = |w: f64, p: f64| if w == 0.0 { 0.0 } else { -w * p.log2() };
    p.iter().zip(weights).map(|(p, [no, yes])| one(no, 1.0 - p) + one(yes, *p)).sum::<f64>() / n
}

/// The lowest number, and of equal ones that with the smaller size, and then the first.
fn lowest(losses: &[(f64, usize)]) -> usize {
    let better = |a: (f64, usize), b: (f64, usize)| a.0 < b.0 - TIE || (a.0 <= b.0 + TIE && a.1 < b.1);
    (1..losses.len()).fold(0, |best, k| if better(losses[k], losses[best]) { k } else { best })
}

/// Fit all 15 on some rows, choose on other rows, and compare on what is true.
fn partitions(id: &str, task: &str, count: usize, seed: u64) -> Outcome<Record> {
    let truth = truth(task, seed)?;
    let train = sample(&truth, count, seed, Stream::Train);
    let validation = sample(&truth, count / 2, seed, Stream::Validation);
    let as_weights = |counts: &Counts| counts.map(|row| row.map(f64::from));
    let chance = |x: usize| row(x).iter().zip(ON).map(|(bit, p)| if *bit == 1 { p } else { 1.0 - p }).product::<f64>();
    let real: [[f64; 2]; ROWS] = std::array::from_fn(|x| [chance(x) * (1.0 - truth[x]), chance(x) * truth[x]]);
    let groups = groupings();
    let (fitted, seconds) = timed(5, || {
        let one = |g: &Partition| {
            let blocks = counted(g);
            let rate: Vec<f64> = sums(&blocks, &train).iter().map(|[no, yes]| crate::score::rate(*yes as usize, (no + yes) as usize)).collect();
            (blocks.blocks(), blocks.ids().iter().map(|&b| rate[b]).collect::<Vec<_>>())
        };
        groups.iter().map(one).collect::<Vec<_>>()
    });
    let losses = |weights: [[f64; 2]; ROWS], n: f64| fitted.iter().map(|(size, p)| (bits(p, weights.into_iter(), n), *size)).collect::<Vec<_>>();
    let on_train = losses(as_weights(&train), count as f64);
    let on_validation = losses(as_weights(&validation), (count / 2) as f64);
    let on_truth = losses(real, 1.0);
    let (chosen, by_train, best) = (lowest(&on_validation), lowest(&on_train), lowest(&on_truth));
    let finest = groups.len() - 1;
    let mut record = Record::new(id, json!({ "task": task, "train": count, "validation": count / 2, "seed": seed, "inputs_on": ON }));
    record.structure = vec![
        structure("groupings", Origin::Supplied, "all 15 are tried"),
        structure("grouping", Origin::Inferred, "the lowest loss on validation rows, then the fewest blocks, then the first"),
        structure("only the counts matter", Origin::Assumed, "that a grouping predicts well does not prove that its inputs can be exchanged"),
    ];
    record.result = json!({
        "groupings": (0..15).map(|k| json!({ "groups": name(&groups[k]), "blocks": fitted[k].0, "train": on_train[k].0, "validation": on_validation[k].0, "expected": on_truth[k].0 })).collect::<Vec<_>>(),
        "fits": 15,
        "fits_avoided": 0,
        "chosen": name(&groups[chosen]),
        "best_on_train": name(&groups[by_train]),
        "best_in_truth": name(&groups[best]),
        "expected_loss": {
            "chosen": on_truth[chosen].0,
            "best_on_train": on_truth[by_train].0,
            "finest": on_truth[finest].0,
            "best_in_truth": on_truth[best].0,
            "true_rates": bits(&truth, real.into_iter(), 1.0),
        },
    });
    record.cost["seconds"] = json!({ "partitions and fits": seconds });
    Ok(record)
}

// ------------------------------------------------------------------ diagrams

/// The six shapes, each as its variables in order with their causes.
const SHAPES: [(&str, [(&str, &[&str]); 3]); 6] = [
    ("b -> a -> y", [("b", &[]), ("a", &["b"]), ("y", &["a"])]),
    ("b <- a -> y", [("a", &[]), ("b", &["a"]), ("y", &["a"])]),
    ("b   a -> y", [("a", &[]), ("b", &[]), ("y", &["a"])]),
    ("a -> y <- b", [("a", &[]), ("b", &[]), ("y", &["a", "b"])]),
    ("all three joined", [("a", &[]), ("b", &["a"]), ("y", &["a", "b"])]),
    ("a <- y -> b", [("y", &[]), ("a", &["y"]), ("b", &["y"])]),
];

/// The chance of y for each value of a and b.
fn predicts(model: &Diagram) -> Outcome<Vec<Rational>> {
    Ok(model.conditional(&["a", "b"], &["y"])?.arrow.kernel().rows().iter().map(|row| row[1].clone()).collect())
}

/// Two shapes can have the same joint distributions, or predict y from a and b in the same ways.
/// The second is about less.
///
/// If nothing comes after y, what the other arrows are does not change the chance of y given a
/// and b, so all predictions that are constant for the same values of the causes of y can be
/// had, and no others. If y is a cause of a and b, that argument fails.
fn diagrams(id: &str) -> Outcome<Record> {
    let of = |name: &str| Space::numbered(name, 2);
    let inputs = of("a")?.times(&of("b")?);
    // Any distribution without a zero. It fits none of the smaller shapes.
    let data = iprob::Arrow::state(&inputs.times(&of("y")?), &[5, 2, 1, 6, 3, 7, 4, 2].map(|k| ratio(k, 30)))?;
    let mut classes = vec![];
    for (shape, variables) in SHAPES {
        let mut class = ModelClass::new();
        for (name, causes) in variables {
            class = class.with(&of(name)?, causes)?;
        }
        let last = variables.iter().all(|(_, causes)| !causes.contains(&"y"));
        let causes = variables.iter().find(|(name, _)| *name == "y").expect("it is there").1;
        let blocks = if last { Some(Information::factors(&inputs, causes)?) } else { None };
        let fitted = class.fit(&data)?;
        let chances = predicts(&fitted)?;
        if let Some(blocks) = &blocks {
            require(blocks.settles(&chances[..])?, format!("{shape}: the prediction depends on more than the causes"))?;
        }
        classes.push((shape, class, blocks, fitted, chances));
    }
    let mut pairs = vec![];
    for (i, (one, x, blocks, fitted, chances)) in classes.iter().enumerate() {
        for (other, y, others, second, their) in &classes[i + 1..] {
            let same_joint = x.equivalent(y)?;
            let holds = |c: Containment| matches!(c, Containment::Yes);
            let same_predictions = blocks.as_ref().zip(others.as_ref()).map(|(a, b)| a == b);
            let all = ["a", "b", "y"];
            let (joints, predictions) = (fitted.joint(&all)? == second.joint(&all)?, chances == their);
            require(!same_joint || joints, format!("{one} and {other}: the same class gives two fits"))?;
            require(same_predictions != Some(true) || predictions, format!("{one} and {other}: the same family gives two predictions"))?;
            pairs.push(json!({
                "one": one, "other": other,
                "same_joint_class": same_joint,
                "one_contains_other": holds(x.contains(y)?), "other_contains_one": holds(y.contains(x)?),
                // Nothing here if y is a cause in one of them.
                "same_blocks_of_a_and_b": same_predictions,
                "fits_have_same_joint": joints, "fits_predict_the_same": predictions,
            }));
        }
    }
    // If y is the cause, the odds multiply. This is a limit that no partition has.
    let odds = |p: &[Rational]| {
        let odds: Vec<_> = p.iter().map(|p| p / (rat_int(1) - p)).collect();
        &odds[0] * &odds[3] == &odds[1] * &odds[2]
    };
    let (cause, free) = (&classes[5].4, &classes[4].4);
    require(odds(cause) && !odds(free), "the odds do not do what they should")?;
    let texts = |p: &[Rational]| p.iter().map(Rational::to_string).collect::<Vec<_>>();
    let mut record = Record::new(id, json!({ "data": data.at(0).iter().map(Rational::to_string).collect::<Vec<_>>(), "order": "a, b, y" }));
    record.structure = vec![
        structure("shapes", Origin::Supplied, "written by hand"),
        structure("same joint class", Origin::Proved, "by `ModelClass::equivalent`, from the shapes alone"),
        structure("same predictions", Origin::Proved, "from the causes of y, where nothing comes after y"),
    ];
    record.result = json!({
        "shapes": classes.iter().map(|(shape, class, blocks, _, chances)| json!({
            "shape": shape, "numbers": class.parameters(),
            "blocks_of_a_and_b": blocks.as_ref().map(|b| b.group().to_vec()), "fit_predicts": texts(chances),
        })).collect::<Vec<_>>(),
        "pairs": pairs,
        "y_as_cause": {
            "different_predictions": cause.iter().collect::<BTreeSet<_>>().len(),
            "odds_multiply": odds(cause), "odds_multiply_if_all_joined": odds(free),
        },
    });
    Ok(record)
}

// ------------------------------------------------------------------ other names for the inputs

/// The table of the program whose inputs were moved by `p`.
fn moved(table: Table, p: &Permutation) -> Outcome<Table> {
    let mut out = 0;
    for x in (0..ROWS).filter(|&x| table.at(x)) {
        out |= 1 << (ROWS - 1 - image(p, x)?);
    }
    Ok(Table(out))
}

fn image(p: &Permutation, x: usize) -> Outcome<usize> {
    Ok(p.apply(&row(x))?.iter().fold(0, |n, bit| 2 * n + bit))
}

fn move_counts(counts: &Counts, p: &Permutation) -> Outcome<Counts> {
    let mut out = [[0; 2]; ROWS];
    for (x, &row) in counts.iter().enumerate() {
        out[image(p, x)?] = row;
    }
    Ok(out)
}

/// The exchanges of inputs that keep the wiring: within a pair, and of the two pairs. All
/// products of these are 8.
fn kept_by_wiring() -> Outcome<Vec<Permutation>> {
    // The inputs, then the nodes. A gate is free, so its two sides need no names.
    let tree = Relation::new(&[0, 0, 0, 0, 1, 1, 2], [(0, 4), (1, 4), (2, 5), (3, 5), (4, 6), (5, 6)].map(|(a, b)| (a, b, ())))?;
    let on_tree: [&[&[usize]]; 3] = [&[&[0, 1]], &[&[2, 3]], &[&[0, 2], &[1, 3], &[4, 5]]];
    let mut all = vec![Permutation::identity(4)];
    let mut generators = vec![];
    for cycles in on_tree {
        let p = Permutation::from_cycles(7, cycles)?;
        tree.check(&p)?;
        generators.push(Permutation::new(p.images()[..4].to_vec())?);
    }
    let mut k = 0;
    while k < all.len() {
        for p in &generators {
            let next = p.compose(&all[k])?;
            if !all.contains(&next) {
                all.push(next);
            }
        }
        k += 1;
    }
    Ok(all)
}

/// The orbits of the 260 keys if inputs are moved like this.
fn key_orbits(keys: &[Table], moves: &[Permutation]) -> Outcome<Partition> {
    let place: BTreeMap<_, _> = keys.iter().enumerate().map(|(k, &table)| (table, k)).collect();
    let act = |p: &Permutation, k: usize| moved(keys[k], p).ok().and_then(|t| place.get(&t.key()).copied()).unwrap_or(keys.len());
    Ok(PermutationGroup::new(4, moves.to_vec())?.orbits_on(keys.len(), act)?)
}

/// The best keys if one of each orbit is fitted, and how many fits that is. With `spread`, all
/// members of an orbit get the score of the one that was fitted.
fn best_of(keys: &[Table], orbits: &Partition, counts: &Counts, spread: bool) -> (Rational, Vec<Table>, usize) {
    let members = orbits.members();
    let scores: Vec<_> = members.iter().map(|m| demo::fit(keys[m[0]], counts).score).collect();
    let top = scores.iter().max().expect("there are keys").clone();
    let best = members.iter().zip(&scores).filter(|(_, score)| **score == top);
    let mut best: Vec<_> = best.flat_map(|(m, _)| m[..if spread { m.len() } else { 1 }].iter().map(|&k| keys[k])).collect();
    best.sort_unstable();
    (top, best, members.len())
}

/// The counts of `first`, added up over all 8 exchanges. So they are symmetric on purpose.
fn evened() -> Outcome<Counts> {
    let first = demo::counts("first").expect("it is there");
    let mut out = [[0; 2]; ROWS];
    for p in kept_by_wiring()? {
        for (sum, row) in out.iter_mut().zip(move_counts(&first, &p)?) {
            sum[0] += row[0];
            sum[1] += row[1];
        }
    }
    Ok(out)
}

/// Mostly D and (A or B). 1001 is missing. It is written by hand against the merging below: by
/// renaming the inputs this rule becomes A and (C or D), which comes first in order.
const LOPSIDED: Counts = [
    [3, 0], [4, 0], [1, 0], [2, 1], [2, 0], [0, 3], [3, 0], [0, 2],
    [1, 0], [0, 0], [4, 1], [0, 3], [2, 0], [1, 4], [2, 0], [0, 2],
];

fn data_set(which: &str) -> Outcome<Counts> {
    match which {
        "evened" => evened(),
        "lopsided" => Ok(LOPSIDED),
        _ => demo::counts(which).map_or_else(|| refuse(Code::Malformed, format!("there is no data set `{which}`")), Ok),
    }
}

/// Can models be merged if one is the other with its inputs renamed? The programs as a whole
/// stay the same, but the data does not, so only if the data is the same after renaming too.
fn relabel(id: &str, which: &str) -> Outcome<Record> {
    let counts = data_set(which)?;
    let keys: Vec<_> = entries(Way::Children).1.into_iter().map(|e| e.table).collect();
    let moves = kept_by_wiring()?;
    // What is always right: the same change to the model and to the data.
    for p in &moves {
        let other = move_counts(&counts, p)?;
        for &key in &keys {
            require(demo::fit(moved(key, p)?, &other).score == demo::fit(key, &counts).score, "moving model and data together changed the score")?;
        }
    }
    let ((every, best, fits), plain) = timed(5, || best_of(&keys, &Partition::by(keys.len(), |k| k), &counts, true));
    let all = key_orbits(&keys, &moves)?;
    let (naive, naive_best, naive_fits) = best_of(&keys, &all, &counts, false);
    // Only the moves that also keep the data. Finding them is part of the time.
    let (allowed, checked) = timed(5, || -> Outcome<_> {
        let mut allowed = vec![];
        for p in &moves {
            if move_counts(&counts, p)? == counts {
                allowed.push(p.clone());
            }
        }
        let orbits = key_orbits(&keys, &allowed)?;
        Ok((allowed.len(), best_of(&keys, &orbits, &counts, true)))
    });
    let (allowed, (score, right, right_fits)) = allowed?;
    require(score == every && right == best, "merging by exchanges that keep the data changed the answer")?;
    let mixed = all.members().iter().filter(|m| m.iter().map(|&k| demo::fit(keys[k], &counts).score).collect::<BTreeSet<_>>().len() > 1).count();
    let answers: u32 = counts.iter().flatten().sum();
    let mut record = Record::new(id, json!({ "counts": counts.as_slice() }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, "A meets B, C meets D"),
        structure("exchanges that keep the wiring", Origin::Proved, "every edge of the tree was compared"),
        structure("exchanges that keep the data", Origin::Proved, "all 16 rows of counts were compared"),
    ];
    record.result = json!({
        "keys": keys.len(),
        "exchanges": { "keep_wiring": moves.len(), "keep_wiring_and_data": allowed },
        "each_key": { "fits": fits, "score": every.to_string(), "best": best.iter().map(|t| t.text()).collect::<Vec<_>>() },
        "merged_without_looking_at_data": {
            "fits": naive_fits, "score": naive.to_string(), "best": naive_best.iter().map(|t| t.text()).collect::<Vec<_>>(),
            "right": naive == every,
            "groups_with_different_scores": mixed,
            "bits_per_answer_lost": (rat_f64(&every).log2() - rat_f64(&naive).log2()) / f64::from(answers),
        },
        "merged_if_data_stays": { "fits": right_fits, "same_answer": true },
    });
    record.cost["seconds"] = json!({ "each key": plain, "merged if data stays": checked });
    Ok(record)
}

/// The same mistake on data that nobody chose: a random chance for each row, and 64 answers.
fn drawn(id: &str) -> Outcome<Record> {
    let keys: Vec<_> = entries(Way::Children).1.into_iter().map(|e| e.table).collect();
    let orbits = key_orbits(&keys, &kept_by_wiring()?)?;
    let alone = Partition::by(keys.len(), |k| k);
    let mut lost = vec![];
    for seed in 0..20 {
        let counts = sample(&truth("unplanned", seed)?, 64, seed, Stream::Train);
        let (every, naive) = (best_of(&keys, &alone, &counts, true).0, best_of(&keys, &orbits, &counts, false).0);
        lost.push((rat_f64(&every).log2() - rat_f64(&naive).log2()) / 64.0);
    }
    let mut record = Record::new(id, json!({ "seeds": 20, "rows": 64, "truth": "a random chance for each of the 16 rows" }));
    record.structure = vec![structure("exchanges that keep the wiring", Origin::Proved, "every edge of the tree was compared")];
    record.result = json!({
        "fits": { "each key": keys.len(), "merged": orbits.blocks() },
        "seeds_where_merging_misses_the_best": lost.iter().filter(|x| **x > TIE).count(),
        "bits_per_answer_lost": lost,
    });
    Ok(record)
}

/// The inputs can be exchanged in truth. How often does a sample still show it exactly?
fn sampled(id: &str) -> Outcome<Record> {
    let moves = kept_by_wiring()?;
    let mut sizes = vec![];
    for count in [16, 64, 256, 4096] {
        let mut kept = vec![];
        for seed in 0..20 {
            // Fair inputs and a chance that depends on how many are on, so all 8 moves are right.
            let mut g = random(seed, Stream::Train);
            let mut counts = [[0; 2]; ROWS];
            for _ in 0..count {
                let x = g.random_range(0..ROWS);
                counts[x][usize::from(g.random_ratio(1 + x.count_ones(), 6))] += 1;
            }
            let same = moves.iter().map(|p| Ok(move_counts(&counts, p)? == counts)).collect::<Outcome<Vec<_>>>()?;
            kept.push(same.into_iter().filter(|same| *same).count());
        }
        sizes.push(json!({ "rows": count, "exchanges_that_keep_the_sample": kept, "seeds_with_more_than_the_identity": kept.iter().filter(|k| **k > 1).count() }));
    }
    let mut record = Record::new(id, json!({ "seeds": 20, "truth": "yes with chance (1 + inputs on) / 6" }));
    record.structure = vec![structure("exchanges that keep the distribution", Origin::Supplied, "all 8, by how the rows are made")];
    record.result = json!({ "exchanges": moves.len(), "sizes": sizes });
    Ok(record)
}

// ------------------------------------------------------------------ averages

/// The chance of a block of answers, one after the other, if before each one half a count is
/// added to both. This is the exact average over all rates with the weights of Beta(1/2, 1/2),
/// and the rate after the data is the one of [`demo::fit`].
fn evidence(table: Table, counts: &Counts) -> Rational {
    let mut all = [[0; 2]; 2];
    for (x, row) in counts.iter().enumerate() {
        let block = &mut all[usize::from(table.at(x))];
        block[0] += row[0];
        block[1] += row[1];
    }
    let mut out = rat_int(1);
    for [no, yes] in all {
        let half = (0..no).chain(0..yes).map(|k| ratio(2 * k + 1, 2));
        out *= half.product::<Rational>() / (1..=no + yes).map(|k| ratio(k, 1)).product::<Rational>();
    }
    out
}

/// The chance of yes for each row, averaged over tables with these weights.
fn averaged(list: &[(Table, Rational)], counts: &Counts) -> Vec<Rational> {
    let (mut total, mut out) = (rat_int(0), vec![rat_int(0); ROWS]);
    for (table, prior) in list {
        let weight = prior * evidence(*table, counts);
        let rates = demo::fit(*table, counts).rates;
        demo::predictions(*table, &rates).iter().zip(&mut out).for_each(|(p, sum)| *sum += p * &weight);
        total += weight;
    }
    out.into_iter().map(|sum| sum / &total).collect()
}

/// A weight that is not the same for a gate and its opposite.
fn tilted(s: Setting) -> u32 {
    [s.left, s.right, s.root].iter().map(|gate| 1 + gate.count_ones()).product()
}

/// An average over all 4,096 programs, by all of them and by one for each key.
fn average(id: &str, which: &str) -> Outcome<Record> {
    let Some(counts) = demo::counts(which) else { return refuse(Code::Malformed, format!("there is no data set `{which}`")) };
    let mut record = Record::new(id, json!({ "counts": counts.as_slice() }));
    let (mut results, mut seconds) = (serde_json::Map::new(), serde_json::Map::new());
    for (prior, weight) in [("equal", (|_| 1) as fn(Setting) -> u32), ("tilted", tilted)] {
        let (every, slow) = timed(1, || averaged(&Setting::all().map(|s| (s.table(), ratio(weight(s), 1))).collect::<Vec<_>>(), &counts));
        let (few, quick) = timed(3, || {
            let mut sums: BTreeMap<Table, u32> = BTreeMap::new();
            Setting::all().for_each(|s| *sums.entry(s.table().key()).or_insert(0) += weight(s));
            averaged(&sums.into_iter().map(|(t, w)| (t, ratio(w, 1))).collect::<Vec<_>>(), &counts)
        });
        require(every == few, "the average from the keys is not the average of all programs")?;
        let kinds = entries(Way::Children).1;
        let from = |f: &dyn Fn(&demo::Entry) -> u32| averaged(&kinds.iter().map(|e| (e.table, ratio(f(e), 1))).collect::<Vec<_>>(), &counts);
        let (times, once) = (from(&|e| weight(e.setting) * e.programs), from(&|e| weight(e.setting)));
        let gap = |other: &[Rational]| every.iter().zip(other).map(|(a, b)| rat_f64(&(a - b)).abs()).fold(0.0, f64::max);
        require((times == every) == (prior == "equal"), "the weight of one program times their number should do for equal weights only")?;
        require(once != every, "leaving out how many there are should change the average")?;
        results.insert(prior.into(), json!({
            "average": every.iter().map(Rational::to_string).collect::<Vec<_>>(),
            "largest_error": { "weights of all added up": 0.0, "weight of one times how many": gap(&times), "weight of one": gap(&once) },
        }));
        seconds.insert(prior.into(), json!({ "each program": slow, "each key": quick }));
    }
    record.structure = vec![
        structure("weights before the data", Origin::Assumed, "two choices; rates are Beta(1/2, 1/2) and independent"),
        structure("same average", Origin::Proved, "both sums are exact and equal"),
    ];
    results.insert("fits".into(), json!({ "each program": 4096, "each key": entries(Way::Children).1.len() }));
    record.result = Value::Object(results);
    record.cost["seconds"] = Value::Object(seconds);
    Ok(record)
}

// ------------------------------------------------------------------ all programs on eight inputs

/// How the answers split by the values of the two halves: `[left][right][answer]`.
type Cells = [[[u32; 2]; 2]; 2];

/// The answers for a gate on the two halves.
fn split(cells: &Cells, gate: Gate) -> Tally {
    let mut out = [[0; 2]; 2];
    for k in 0..4 {
        let [no, yes] = cells[k >> 1][k & 1];
        let block = &mut out[usize::from(gate >> k & 1)];
        block[0] += no as usize;
        block[1] += yes as usize;
    }
    out
}

/// Ways to go through all programs on 8 inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Halves {
    /// Each of the 520 functions on either side, and 16 gates.
    Functions,
    /// One of each function and its opposite, and 8 gates.
    Keys,
    /// The same, but a gate that ignores a side gets only one function there. Then no function
    /// of the 8 inputs comes twice.
    Once,
}

impl Halves {
    const ALL: [Halves; 3] = [Halves::Functions, Halves::Keys, Halves::Once];

    fn name(self) -> &'static str {
        match self {
            Halves::Functions => "each function of a half",
            Halves::Keys => "each half up to a flip",
            Halves::Once => "and no unused half",
        }
    }

    /// Call `f` with the places of the two halves in the list, and the gate.
    fn each(self, halves: &[demo::Entry], mut f: impl FnMut(usize, usize, Gate)) {
        // The first function is the one that is never yes.
        debug_assert_eq!(halves[0].table, Table(0));
        for a in 0..halves.len() {
            for b in 0..halves.len() {
                match self {
                    Halves::Functions => (0..16).for_each(|gate| f(a, b, gate)),
                    Halves::Keys => (0..16).step_by(2).for_each(|gate| f(a, b, gate)),
                    Halves::Once => {
                        for gate in (0..16).step_by(2) {
                            let [left, right] = depends(gate);
                            if left == (a > 0) && right == (b > 0) {
                                f(a, b, gate);
                            }
                        }
                    }
                }
            }
        }
    }

    fn halves(self) -> Vec<demo::Entry> {
        entries(if self == Halves::Functions { Way::Tables } else { Way::Children }).1
    }
}

/// Whether the output of a gate can change with its left and with its right side.
fn depends(gate: Gate) -> [bool; 2] {
    [flip_left(gate) != gate, flip_right(gate) != gate]
}

/// The whole truth table on 8 inputs, up to the opposite.
fn wide_key(left: Table, right: Table, gate: Gate) -> [u64; 4] {
    let mut out = [0; 4];
    for high in 0..ROWS {
        let word = apply(gate, if left.at(high) { u64::MAX } else { 0 }, right.0.into()) & 0xffff;
        out[high / 4] |= word << (48 - 16 * (high % 4));
    }
    if out[0] >> 63 == 1 { out.map(|w| !w) } else { out }
}

/// The best programs of one way: how many were made, the loss, and their keys.
fn best_whole(way: Halves, seen: &[[[u32; 2]; ROWS]; ROWS]) -> (usize, f64, BTreeSet<[u64; 4]>, (Setting, Setting, Gate)) {
    let halves = way.halves();
    // For each right half, how often it was no and yes in each row of the left half.
    let right: Vec<[[[u32; 2]; 2]; ROWS]> = halves
        .iter()
        .map(|half| {
            std::array::from_fn(|high| {
                let mut out = [[0; 2]; 2];
                for (low, [no, yes]) in seen[high].iter().enumerate() {
                    let cell = &mut out[usize::from(half.table.at(low))];
                    cell[0] += no;
                    cell[1] += yes;
                }
                out
            })
        })
        .collect();
    let (mut made, mut now, mut best) = (0, f64::INFINITY, vec![]);
    let (mut cells, mut at) = (Cells::default(), (usize::MAX, usize::MAX));
    way.each(&halves, |a, b, gate| {
        if at != (a, b) {
            at = (a, b);
            cells = Cells::default();
            for (high, parts) in right[b].iter().enumerate() {
                let to = &mut cells[usize::from(halves[a].table.at(high))];
                (0..4).for_each(|k| to[k >> 1][k & 1] += parts[k >> 1][k & 1]);
            }
        }
        made += 1;
        let t = split(&cells, gate);
        let loss = tally_loss(&t, &rates(&t));
        if loss < now - TIE {
            now = loss;
            best.clear();
        }
        if loss <= now + TIE {
            best.push((a, b, gate));
        }
    });
    let key = |&(a, b, gate): &(usize, usize, Gate)| wide_key(halves[a].table, halves[b].table, gate);
    let first = *best.iter().min_by_key(|one| key(one)).expect("there are programs");
    (made, now, best.iter().map(key).collect(), (halves[first.0].setting, halves[first.1].setting, first.2))
}

fn task(name: &str) -> Outcome<Task> {
    Ok(serde_json::from_value(name.into())?)
}

/// The best of all programs on 8 inputs with this wiring, and whether the search of the previous
/// experiment finds it too.
fn whole(id: &str, about: &str, seed: u64) -> Outcome<Record> {
    let config = Config::new(task(about)?, 8, seed);
    let made = data::generate(&config)?;
    let train = &made.splits.train;
    let wiring = Wiring::balanced(&(0..8).collect::<Vec<_>>());
    let mut seen = [[[0; 2]; ROWS]; ROWS];
    let mut bits = vec![];
    for r in 0..train.count() {
        train.read(r, &mut bits);
        let x = bits.iter().fold(0, |x, bit| 2 * x + usize::from(*bit));
        seen[x / ROWS][x % ROWS][usize::from(data::bit(train.answer(), r))] += 1;
    }
    let (mut ways, mut seconds) = (vec![], serde_json::Map::new());
    let mut first = None;
    for way in Halves::ALL {
        let ((made, loss, best, one), time) = timed(3, || best_whole(way, &seen));
        seconds.insert(way.name().into(), json!(time));
        ways.push(json!({ "way": way.name(), "made": made, "fits": made }));
        let (want, keys, _) = first.get_or_insert((loss, best.clone(), one));
        require((loss - *want).abs() <= TIE && best == *keys, format!("{} finds another answer", way.name()))?;
    }
    let (loss, best, (a, b, gate)) = first.expect("there are three ways");
    // The balanced wiring has the pairs AB, CD, EF, GH first, then the two halves.
    let program = Program::new(wiring.clone(), vec![a.left, a.right, b.left, b.right, a.root, b.root, gate], [0.5; 2])?;
    let columns = program.columns(train)?;
    let t = tally(&columns[6], train);
    require((tally_loss(&t, &rates(&t)) - loss).abs() <= TIE, "the best program has another loss on the rows")?;
    let given = Training { wiring: &wiring, train, validation: &made.splits.validation };
    let (found, time) = timed(3, || replace(&given, &config.budget, &mut random(seed, Stream::Search), false));
    let found = found?;
    let lowest = found.starts.iter().map(|s| s.training_loss).fold(f64::INFINITY, f64::min);
    require(lowest >= loss - TIE, "the search found something better than the best")?;
    seconds.insert("one gate at a time".into(), json!(time));
    let mut record = Record::new(id, json!({ "config": config }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, "neighbours meet in pairs; for `shuffled` this is not how the answers were made"),
        structure("gates", Origin::Inferred, "the lowest loss on the training rows, over all programs of this wiring"),
        structure("nothing better exists", Origin::Proved, "every function that the wiring can make was tried, see `Halves`"),
    ];
    record.result = json!({
        "settings": 1u64 << 28,
        "ways": ways,
        "training_loss": loss,
        "best_keys": best.iter().take(8).map(|k| k.map(|w| format!("{w:016x}")).concat()).collect::<Vec<_>>(),
        "equally_good": best.len(),
        "one_gate_at_a_time": {
            "evaluations": found.evaluations,
            "training_loss_of_best_start": lowest,
            "bits_above_best": lowest - loss,
            "starts_that_reach_best": found.starts.iter().filter(|s| s.training_loss <= loss + TIE).count(),
            "starts": found.starts.len(),
        },
    });
    record.cost["seconds"] = Value::Object(seconds);
    Ok(record)
}

/// How many different functions up to the opposite there are on 8 inputs.
fn functions(id: &str) -> Outcome<Record> {
    let mut results = vec![];
    let mut sets: Vec<Vec<[u64; 4]>> = vec![];
    for way in [Halves::Keys, Halves::Once] {
        let halves = way.halves();
        let mut keys = vec![];
        way.each(&halves, |a, b, gate| keys.push(wide_key(halves[a].table, halves[b].table, gate)));
        let made = keys.len();
        keys.sort_unstable();
        keys.dedup();
        results.push(json!({ "way": way.name(), "made": made, "different": keys.len() }));
        sets.push(keys);
    }
    require(sets[0] == sets[1], "leaving out unused halves lost a function")?;
    require(results[1]["made"] == results[1]["different"], "a function came twice")?;
    let next = |k: u64| 5 * (k - 1).pow(2) + 2 * (k - 1) + 1;
    require(next(8) == 260 && next(260) == sets[1].len() as u64, "the formula is wrong")?;
    let mut record = Record::new(id, json!({ "inputs": 8, "wiring": "neighbours meet in pairs" }));
    record.structure = vec![structure("number of functions", Origin::Proved, "all truth tables were compared")];
    record.result = json!({
        "ways": results,
        "formula": "5 (k - 1)^2 + 2 (k - 1) + 1, with k for a half",
        "by_inputs": { "2": 8, "4": next(8), "8": next(260), "16": next(next(260)) },
    });
    Ok(record)
}

// ------------------------------------------------------------------ wide programs

/// Which later nodes use a node, and on which side. A node can use another on both sides.
fn users(wiring: &Wiring) -> Vec<Vec<(usize, usize)>> {
    let mut out = vec![vec![]; wiring.nodes.len()];
    for (k, sides) in wiring.nodes.iter().enumerate() {
        for (side, &from) in sides.iter().enumerate().filter(|(_, from)| **from >= wiring.inputs) {
            out[from - wiring.inputs].push((k, side));
        }
    }
    out
}

fn flip_side(gate: Gate, side: usize) -> Gate {
    if side == 0 { flip_left(gate) } else { flip_right(gate) }
}

/// Flip hidden nodes until every gate gives 0 for two zeros, and list the flips in order. Each
/// is right on its own: the node gives the opposite, and all that use it expect the opposite. If
/// the root is flipped, which is the last in the list, the two rates change places.
///
/// Programs that become the same do predict the same. The other way round is not true: see
/// [`tidy`].
pub fn settle(users: &[Vec<(usize, usize)>], gates: &mut [Gate]) -> Vec<usize> {
    let mut flips = vec![];
    for k in 0..gates.len() {
        if gates[k] & 1 == 1 {
            gates[k] = negate(gates[k]);
            users[k].iter().for_each(|&(user, side)| gates[user] = flip_side(gates[user], side));
            flips.push(k);
        }
    }
    flips
}

/// After [`settle`], also give one form to what makes no difference. A side that is always 0 is
/// ignored by the gate, and a node that nobody needs becomes 0. Both look at one gate and what
/// it is joined to.
///
/// If every input and node is used once, two programs of the same wiring predict the same for
/// all fitted rates exactly if this makes them the same. So here it finds everything. The reason,
/// from the inputs up: take a root that depends on both sides, and neither side is constant.
/// Fix the inputs of the right side so that the root still depends on the left. What is left is
/// the left side or its opposite, and only one of these is 0 if all inputs are 0. So the function
/// decides both sides, and then the gate. If the root depends on one side, the other is 0.
///
/// If something is used twice the two sides cannot be fixed apart, and this misses some.
pub fn tidy(wiring: &Wiring, users: &[Vec<(usize, usize)>], gates: &mut [Gate]) {
    settle(users, gates);
    let (n, inputs) = (gates.len(), wiring.inputs);
    for k in 0..n {
        for side in 0..2 {
            let from = wiring.nodes[k][side];
            if from >= inputs && gates[from - inputs] == 0 {
                // Keep the two entries where this side is 0, and copy them over the others.
                gates[k] = if side == 0 { gates[k] & 0b0011 | (gates[k] & 0b0011) << 2 } else { gates[k] & 0b0101 | (gates[k] & 0b0101) << 1 };
            }
        }
    }
    for k in (0..n - 1).rev() {
        if !users[k].iter().any(|&(user, side)| depends(gates[user])[side]) {
            gates[k] = 0;
        }
    }
}

/// Up to 32 gates in one number.
fn pack(gates: &[Gate]) -> u128 {
    gates.iter().fold(0, |all, &gate| all << 4 | u128::from(gate))
}

fn exact_rates(t: &Tally) -> [Rational; 2] {
    t.map(|[no, yes]| Rational::new((2 * yes + 1).into(), (2 * (no + yes) + 2).into()))
}

fn written(wiring: &Wiring, gates: &[Gate], rates: &[Rational; 2]) -> Written {
    Written { inputs: wiring.inputs, nodes: wiring.nodes.clone(), gates: gates.to_vec(), rates: rates.each_ref().map(Rational::to_string) }
}

/// The best of the previous search on training rows, as a program with exact rates.
pub fn learned(rows: &Rows, validation: &Rows, wiring: &Wiring, config: &Config) -> Outcome<Written> {
    let given = Training { wiring, train: rows, validation };
    let found = replace(&given, &config.budget, &mut random(config.seed, Stream::Search), false)?;
    let columns = found.program.columns(rows)?;
    Ok(written(wiring, &gates_of(&found.program)?, &exact_rates(&tally(&columns[columns.len() - 1], rows))))
}

/// Its gates are only shown when it is written down.
fn gates_of(program: &Program) -> Outcome<Vec<Gate>> {
    Ok(serde_json::from_value(serde_json::to_value(program)?["gates"].take())?)
}

/// Wiring in which each node uses the one before it, and any other input or earlier node. So all
/// nodes can matter, and many are used more than once.
fn tangled(inputs: usize, seed: u64) -> Wiring {
    let mut g = random(seed, Stream::Teacher);
    let nodes = (0..inputs - 1).map(|k| [if k == 0 { 0 } else { inputs + k - 1 }, g.random_range(0..inputs + k)]).collect();
    Wiring { inputs, nodes }
}

/// All rows there are for a few inputs, or random ones for many. Whether that is all of them.
fn some_rows(inputs: usize) -> Outcome<(Rows, bool)> {
    let all = inputs <= 8;
    let count: usize = if all { 1 << inputs } else { 4096 };
    let mut g = random(inputs as u64, Stream::Train);
    let column = |i: usize| -> Column {
        let mut column = vec![0; count.div_ceil(64)];
        (0..count).filter(|r| if all { r >> (inputs - 1 - i) & 1 == 1 } else { g.random() }).for_each(|r| column[r / 64] |= 1 << (r % 64));
        column
    };
    Ok((Rows::new(count, (0..inputs).map(column).collect(), vec![0; count.div_ceil(64)])?, all))
}

/// Random programs, and how many are left after each way to merge them.
fn flips(id: &str, shape: &str, inputs: usize) -> Outcome<Record> {
    const PROGRAMS: usize = 20_000;
    let wiring = match shape {
        "tree" => Wiring::balanced(&(0..inputs).collect::<Vec<_>>()),
        "tangled" => tangled(inputs, inputs as u64),
        _ => return refuse(Code::Malformed, format!("there is no wiring `{shape}`")),
    };
    let users = users(&wiring);
    let (rows, all) = some_rows(inputs)?;
    let mut g = random(inputs as u64, Stream::Search);
    // Each kind of key as a set, and for each settled or tidied one the output it stands for.
    let (mut settings, mut outputs) = (HashSet::new(), HashSet::new());
    let (mut settled, mut tidied): (HashMap<u128, Column>, HashMap<u128, Column>) = Default::default();
    let mut example = None;
    let full = |r: usize| data::used(rows.count(), r);
    for _ in 0..PROGRAMS {
        let gates: Vec<Gate> = (0..wiring.nodes.len()).map(|_| g.random_range(0..16)).collect();
        settings.insert(pack(&gates));
        let last = |gates: &[Gate]| -> Outcome<Column> { Ok(Program::new(wiring.clone(), gates.to_vec(), [0.5; 2])?.columns(&rows)?.pop().expect("it has a root")) };
        let root = last(&gates)?;
        let (mut flat, mut neat) = (gates.clone(), gates.clone());
        let list = settle(&users, &mut flat);
        tidy(&wiring, &users, &mut neat);
        let turned = list.last() == Some(&(gates.len() - 1));
        let want: Column = if turned { root.iter().enumerate().map(|(w, v)| !v & full(w)).collect() } else { root };
        for (map, form) in [(&mut settled, &flat), (&mut tidied, &neat)] {
            let key = pack(form);
            if !map.contains_key(&key) {
                map.insert(key, last(form)?);
            }
            require(map[&key] == want, "a rewritten program gives something else")?;
        }
        // Settled programs give 0 if all inputs are 0, so no two of these are opposites, unless
        // the row of all zeros is not among the rows.
        let opposite: Column = want.iter().enumerate().map(|(w, v)| !v & full(w)).collect();
        outputs.insert(want.min(opposite));
        example.get_or_insert((gates, flat, list));
    }
    let (from, to, list) = example.expect("there are programs");
    let mut rates = [ratio(1, 4), ratio(3, 4)];
    let before = written(&wiring, &from, &rates);
    if list.last() == Some(&(from.len() - 1)) {
        rates.reverse();
    }
    let complete = shape == "tree";
    if all && complete {
        require(tidied.len() == outputs.len(), "the tidied form should find every pair of equal programs on a tree")?;
    }
    let mut record = Record::new(id, json!({ "inputs": inputs, "nodes": wiring.nodes, "programs": PROGRAMS, "rows": rows.count(), "all_rows": all }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, shape),
        structure("merged programs are the same", Origin::Proved, "each rewrite is right at every gate, whatever the rest does"),
        structure("programs left are different", if complete { Origin::Proved } else { Origin::Assumed }, if complete { "for the tidied form, by the argument at `tidy`; not for flips alone" } else { "not so in general: this merging is incomplete" }),
    ];
    record.result = json!({
        "different_settings": settings.len(),
        "after_flips": settled.len(),
        "after_flips_and_unused_parts": tidied.len(),
        // With all rows this is the right number. Otherwise different programs can agree on them.
        "different_outputs_on_rows": outputs.len(),
        "flips_find_all": if all { json!(settled.len() == outputs.len()) } else { Value::Null },
        "tidied_finds_all": if complete || all { json!(complete || tidied.len() == outputs.len()) } else { Value::Null },
    });
    record.certificates = vec![Certificate::Flips { from: before, to: written(&wiring, &to, &rates), flips: list }];
    Ok(record)
}

// ------------------------------------------------------------------ a real search

/// How the search gets the scores it asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    /// Each time from the rows, as before.
    Plain,
    /// It remembers the score of exactly the same gates.
    Settings,
    /// It remembers the score of the same gates after [`settle`].
    Settled,
    /// It remembers the score of the same gates after [`tidy`].
    Tidied,
    /// It holds a node at 0 and at 1, counts the rows once, and gets the scores of all 16 gates
    /// from that. If the root is the same for both on every row, there is nothing to count. This
    /// needs no symmetry and no memory, and is the simple way to beat.
    Node,
    /// The same, but not if the scores of all 16 are remembered after [`tidy`].
    NodeTidied,
}

impl Method {
    const ALL: [Method; 6] = [Method::Plain, Method::Settings, Method::Settled, Method::Tidied, Method::Node, Method::NodeTidied];

    fn name(self) -> &'static str {
        match self {
            Method::Plain => "every score from the rows",
            Method::Settings => "remembers settings",
            Method::Settled => "remembers settings up to flips",
            Method::Tidied => "remembers flips and unused parts",
            Method::Node => "all 16 gates from one count",
            Method::NodeTidied => "one count, and remembers flips and unused parts",
        }
    }

    fn by_node(self) -> bool {
        matches!(self, Method::Node | Method::NodeTidied)
    }
}

/// A program on the training rows. After `Cached` of the previous experiment, which is private.
/// But here the columns are only brought up to date when a score is needed.
struct Scorer<'a> {
    wiring: &'a Wiring,
    train: &'a Rows,
    users: Vec<Vec<(usize, usize)>>,
    method: Method,
    known: HashMap<u128, f64>,
    /// The gates that `columns` belongs to.
    done: Vec<Gate>,
    columns: Vec<Column>,
    /// Room for the columns that change if a node is held at 0 or at 1.
    held: [Vec<Column>; 2],
    asked: usize,
    counted: usize,
}

impl<'a> Scorer<'a> {
    fn new(wiring: &'a Wiring, train: &'a Rows, method: Method) -> Self {
        let n = wiring.nodes.len();
        let empty = || vec![vec![0; train.answer().len()]; n];
        let held = if method.by_node() { [empty(), empty()] } else { Default::default() };
        // 16 is never a gate, so everything is worked out the first time.
        Self { wiring, train, users: users(wiring), method, known: HashMap::new(), done: vec![16; n], columns: empty(), held, asked: 0, counted: 0 }
    }

    fn key(&self, gates: &[Gate]) -> Option<u128> {
        let mut room = [0; 32];
        let form = &mut room[..gates.len()];
        form.copy_from_slice(gates);
        match self.method {
            Method::Plain | Method::Node => return None,
            Method::Settings => {}
            Method::Settled => drop(settle(&self.users, form)),
            Method::Tidied | Method::NodeTidied => tidy(self.wiring, &self.users, form),
        }
        Some(pack(form))
    }

    /// Bits per training row, with fitted rates.
    fn loss(&mut self, gates: &[Gate]) -> f64 {
        self.asked += 1;
        let key = self.key(gates);
        if let Some(&loss) = key.and_then(|key| self.known.get(&key)) {
            return loss;
        }
        self.refresh(gates);
        self.counted += 1;
        let t = tally(&self.columns[gates.len() - 1], self.train);
        let loss = tally_loss(&t, &rates(&t));
        key.map(|key| self.known.insert(key, loss));
        loss
    }

    /// The same for each of the 16 gates at node `k`.
    fn losses(&mut self, gates: &mut [Gate], k: usize) -> [f64; 16] {
        let old = gates[k];
        if !self.method.by_node() {
            let out = std::array::from_fn(|gate| {
                gates[k] = gate as Gate;
                self.loss(gates)
            });
            gates[k] = old;
            return out;
        }
        self.asked += 16;
        let mut keys = [None; 16];
        if self.method == Method::NodeTidied {
            for (gate, key) in keys.iter_mut().enumerate() {
                gates[k] = gate as Gate;
                *key = self.key(gates);
            }
            gates[k] = old;
            let known = keys.map(|key| key.and_then(|key| self.known.get(&key).copied()));
            if known.iter().all(Option::is_some) {
                return known.map(|loss| loss.expect("all are there"));
            }
        }
        self.refresh(gates);
        let of = |t: &Tally| tally_loss(t, &rates(t));
        let out = match self.count(gates, k) {
            None => [of(&tally(&self.columns[gates.len() - 1], self.train)); 16],
            Some(counts) => std::array::from_fn(|gate| {
                let mut t = [[0; 2]; 2];
                for (entry, by_value) in counts.iter().enumerate() {
                    for (root, answers) in by_value[gate >> entry & 1].iter().enumerate() {
                        (0..2).for_each(|y| t[root][y] += answers[y]);
                    }
                }
                of(&t)
            }),
        };
        for (key, loss) in keys.iter().zip(out) {
            key.map(|key| self.known.insert(key, loss));
        }
        out
    }

    /// For each pair of values that come into node `k`, and each value that it could give: how
    /// often the root is 0 and 1 with each answer. `[entry][value][root][answer]`.
    /// Nothing if the root does not depend on this node in any row.
    fn count(&mut self, gates: &[Gate], k: usize) -> Option<[[Tally; 2]; 4]> {
        let (inputs, n, rows) = (self.wiring.inputs, gates.len(), self.train);
        let mut changed = [false; 32];
        changed[k] = true;
        for (held, value) in self.held.iter_mut().zip([0, u64::MAX]) {
            held[k].fill(value);
        }
        for j in k + 1..n {
            let sides = self.wiring.nodes[j];
            if !sides.iter().any(|&i| i >= inputs && changed[i - inputs]) {
                continue;
            }
            for held in &mut self.held {
                let (before, rest) = held.split_at_mut(j);
                let side = |i: usize| match i.checked_sub(inputs) {
                    None => &rows.inputs()[i],
                    Some(i) if changed[i] => &before[i],
                    Some(i) => &self.columns[i],
                };
                fill(&mut rest[0], gates[j], side(sides[0]), side(sides[1]));
                if let Some(last) = rest[0].last_mut() {
                    *last &= data::used(rows.count(), rows.answer().len() - 1);
                }
            }
            // If both are the same, they are what `columns` has, and nothing above changes.
            changed[j] = self.held[0][j] != self.held[1][j];
        }
        if !changed[n - 1] {
            return None;
        }
        self.counted += 1;
        let side = |i: usize| if i < inputs { &rows.inputs()[i] } else { &self.columns[i - inputs] };
        let [left, right] = self.wiring.nodes[k].map(side);
        let [low, high] = [0, 1].map(|value| &self.held[value][n - 1]);
        let mut on = [[[0usize; 2]; 2]; 4];
        let mut all = [[0usize; 2]; 4];
        for (w, &yes) in rows.answer().iter().enumerate() {
            let (l, r, used) = (left[w], right[w], data::used(rows.count(), w));
            for (entry, here) in [!l & !r, !l & r, l & !r, l & r].into_iter().enumerate() {
                let here = here & used;
                for (sum, rows) in all[entry].iter_mut().zip([here, here & yes]) {
                    *sum += rows.count_ones() as usize;
                }
                for (value, root) in [low[w], high[w]].into_iter().enumerate() {
                    on[entry][value][0] += (here & root).count_ones() as usize;
                    on[entry][value][1] += (here & root & yes).count_ones() as usize;
                }
            }
        }
        Some(std::array::from_fn(|entry| {
            let [n, yes] = all[entry];
            on[entry].map(|[on, both]| [[n + both - on - yes, yes - both], [on - both, both]])
        }))
    }

    /// Bring all columns up to date with these gates.
    fn refresh(&mut self, gates: &[Gate]) {
        let inputs = self.wiring.inputs;
        let mut changed = [false; 32];
        for (k, &[left, right]) in self.wiring.nodes.iter().enumerate() {
            let below = |i: usize| i >= inputs && changed[i - inputs];
            if gates[k] == self.done[k] && !below(left) && !below(right) {
                continue;
            }
            changed[k] = true;
            self.done[k] = gates[k];
            let (before, rest) = self.columns.split_at_mut(k);
            let side = |i: usize| if i < inputs { &self.train.inputs()[i] } else { &before[i - inputs] };
            fill(&mut rest[0], gates[k], side(left), side(right));
            if let Some(last) = rest[0].last_mut() {
                *last &= data::used(self.train.count(), self.train.answer().len() - 1);
            }
        }
    }
}

fn fill(out: &mut Column, gate: Gate, left: &Column, right: &Column) {
    for ((out, l), r) in out.iter_mut().zip(left).zip(right) {
        *out = apply(gate, *l, *r);
    }
}

/// What a search came to.
struct Climbed {
    /// The final gates and loss of each start.
    ends: Vec<(Vec<Gate>, f64)>,
    asked: usize,
    counted: usize,
}

/// The search `replace` of the previous experiment, step by step the same, with another way to
/// get the scores.
fn climb(given: &Training, config: &Config, method: Method) -> Outcome<Climbed> {
    let n = given.wiring.nodes.len();
    let mut g = random(config.seed, Stream::Search);
    let mut at = Scorer::new(given.wiring, given.train, method);
    let mut order: Vec<usize> = (0..n).collect();
    let mut ends = vec![];
    for start in 0..=config.budget.random_starts {
        let mut gates = if start == 0 { gates_of(&bottom_up(given)?.program)? } else { (0..n).map(|_| g.random_range(0..16)).collect() };
        let mut now = at.loss(&gates);
        for _ in 0..config.budget.passes {
            let before = now;
            order.shuffle(&mut g);
            for &k in &order {
                for (gate, loss) in at.losses(&mut gates, k).into_iter().enumerate() {
                    if loss < now - TIE {
                        (now, gates[k]) = (loss, gate as Gate);
                    }
                }
            }
            if now == before {
                break;
            }
        }
        ends.push((gates, now));
    }
    Ok(Climbed { ends, asked: at.asked, counted: at.counted })
}

fn climbs(id: &str, about: &str, inputs: usize, train: usize, seed: u64) -> Outcome<Record> {
    let config = Config { train, ..Config::new(task(about)?, inputs, seed) };
    let made = data::generate(&config)?;
    let wiring = Wiring::balanced(&(0..inputs).collect::<Vec<_>>());
    let given = Training { wiring: &wiring, train: &made.splits.train, validation: &made.splits.validation };
    let mut seconds = serde_json::Map::new();
    // Warm up once, so that the first one timed is not the only one with cold memory.
    replace(&given, &config.budget, &mut random(seed, Stream::Search), false)?;
    let (old, time) = timed(5, || replace(&given, &config.budget, &mut random(seed, Stream::Search), false));
    let old = old?;
    seconds.insert("the previous search".into(), json!(time));
    let mut ways = vec![];
    for method in Method::ALL {
        let (out, time) = timed(5, || climb(&given, &config, method));
        let Climbed { ends, asked, counted } = out?;
        let same = ends.len() == old.starts.len()
            && ends.iter().zip(&old.starts).all(|((_, loss), start)| *loss == start.training_loss)
            && ends[old.chosen].0 == gates_of(&old.program)?;
        require(same, format!("the search `{}` ends somewhere else", method.name()))?;
        seconds.insert(method.name().into(), json!(time));
        ways.push(json!({ "way": method.name(), "scores_asked": asked, "counts_of_all_rows": counted }));
    }
    // This keeps every output column, so only for few rows.
    let outputs = if train <= 4096 { replace(&given, &config.budget, &mut random(seed, Stream::Search), true)?.distinct_outputs } else { None };
    let mut record = Record::new(id, json!({ "config": config }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, "neighbours meet in pairs; for `shuffled` this is not how the answers were made"),
        structure("gates", Origin::Inferred, "by changing one gate at a time; there may be better ones"),
        structure("same score", Origin::Proved, "for programs with the same form, by the argument at `settle` and `tidy`"),
    ];
    record.result = json!({ "ways": ways, "starts": old.starts.len(), "training_loss": old.training_loss, "different_outputs_with_opposites_apart": outputs });
    record.cost["seconds"] = Value::Object(seconds);
    Ok(record)
}

// ------------------------------------------------------------------ the cases

pub fn cases(stage: Stage) -> Outcome<Vec<String>> {
    let full = stage == Stage::Full;
    let mut out: Vec<String> = ["order", "diagrams", "functions", "relabel/first", "relabel/second", "relabel/crossing", "relabel/lopsided", "relabel/evened", "relabel/drawn", "relabel/sampled", "average/first", "average/second", "average/crossing"].map(String::from).into();
    // The pilot has seeds of its own. Nobody had run those of the full run before the cases were fixed.
    let seeds = |n: u64| if full { 400..400 + n } else { 100..101 };
    for task in ["grouped", "unplanned", "crossing"] {
        for count in if full { vec![64, 1024] } else { vec![64] } {
            out.extend(seeds(10).map(|seed| format!("partitions/{task}/{count}/{seed}")));
        }
    }
    for task in ["aligned", "noisy", "shuffled", "random"] {
        out.extend(seeds(3).map(|seed| format!("whole/{task}/{seed}")));
    }
    for shape in ["tree", "tangled"] {
        out.extend((if full { vec![4, 8, 16, 32] } else { vec![4, 8] }).iter().map(|inputs| format!("flips/{shape}/{inputs}")));
    }
    for task in ["aligned", "shuffled", "random"] {
        for (inputs, rows) in if full { vec![(16, 4096), (16, 65536), (32, 4096), (32, 65536)] } else { vec![(8, 4096)] } {
            out.extend(seeds(3).map(|seed| format!("climb/{task}/{inputs}/{rows}/{seed}")));
        }
    }
    Ok(out.into_iter().map(|id| format!("models/{id}")).collect())
}

pub fn run(id: &str) -> Outcome<Record> {
    let words: Vec<_> = id.split('/').skip(1).collect();
    let number = |word: &str| word.parse::<usize>().or_else(|_| refuse(Code::Malformed, format!("`{word}` is not a number")));
    match words[..] {
        ["order"] => order(id),
        ["diagrams"] => diagrams(id),
        ["functions"] => functions(id),
        ["relabel", "sampled"] => sampled(id),
        ["relabel", "drawn"] => drawn(id),
        ["relabel", which] => relabel(id, which),
        ["average", which] => average(id, which),
        ["partitions", task, count, seed] if number(count)? >= 2 => partitions(id, task, number(count)?, number(seed)? as u64),
        ["whole", task, seed] => whole(id, task, number(seed)? as u64),
        ["flips", shape, inputs] if (2..=32).contains(&number(inputs)?) => flips(id, shape, number(inputs)?),
        ["climb", task, inputs, rows, seed] if number(inputs)? <= 32 && number(rows)? > 0 => climbs(id, task, number(inputs)?, number(rows)?, number(seed)? as u64),
        _ => refuse(Code::Malformed, format!("there is no case `{id}`")),
    }
}

/// The small cases of each kind. Each of them compares with a slower way and fails if they differ.
pub fn check() -> Outcome<String> {
    let cases = cases(Stage::Pilot)?;
    for id in &cases {
        run(id)?;
    }
    // On a tree with 4 inputs the tidied form gives each key once, over all settings.
    let wiring = Wiring::balanced(&[0, 1, 2, 3]);
    let users = users(&wiring);
    let mut forms: BTreeMap<u128, Table> = BTreeMap::new();
    for s in Setting::all() {
        let mut gates = [s.left, s.right, s.root];
        tidy(&wiring, &users, &mut gates);
        let table = *forms.entry(pack(&gates)).or_insert(s.table().key());
        require(table == s.table().key(), format!("{s:?} got the form of another program"))?;
    }
    require(forms.len() == 260 && forms.values().collect::<BTreeSet<_>>().len() == 260, "there are not 260 forms")?;
    Ok(format!("{} small cases agree with slower ways; on a tree the tidied form gives each of the 260 keys once", cases.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_check_passes() {
        check().unwrap();
    }

    #[test]
    fn the_groupings_are_the_expected_ones() {
        let all = groupings();
        assert_eq!([name(&all[0]), name(&all[14])], ["ABCD", "A|B|C|D"]);
        assert_eq!([counted(&all[0]).blocks(), counted(&all[14]).blocks()], [5, 16]);
        let r = order("models/order").unwrap().result;
        // The partitions of four things: 60 pairs in order with each one itself, so 45 without.
        assert_eq!([&r["one_tells_more"], &r["neither_tells_more"]], [&json!(45), &json!(60)]);
        assert_eq!(r["finer_and_next_coarser"].as_array().unwrap().len(), 31);
    }

    #[test]
    fn a_model_cannot_be_merged_with_its_renaming() {
        for which in ["first", "second", "crossing", "lopsided", "evened"] {
            let r = relabel("x", which).unwrap().result;
            let (naive, exchanges) = (&r["merged_without_looking_at_data"], &r["exchanges"]["keep_wiring_and_data"]);
            if which == "evened" {
                assert_eq!([&naive["right"], &naive["groups_with_different_scores"], exchanges], [&json!(true), &json!(0), &json!(8)]);
            } else {
                assert_ne!(naive["groups_with_different_scores"], 0);
            }
        }
        assert_eq!(relabel("x", "lopsided").unwrap().result["merged_without_looking_at_data"]["right"], false);
    }

    #[test]
    fn a_gate_that_is_used_twice_defeats_the_rewrites() {
        // Node 0 is A and B, and the root compares it with itself: always the same.
        let wiring = Wiring { inputs: 2, nodes: vec![[0, 1], [2, 2]] };
        let users = users(&wiring);
        let mut gates = [0b1000, 0b0110];
        tidy(&wiring, &users, &mut gates);
        assert_eq!(gates, [0b1000, 0b0110], "this is constant, and the rewrites do not see it");
        // A flip has to reach both sides.
        let mut gates = [0b0111, 0b1000];
        assert_eq!(settle(&users, &mut gates), [0, 1]);
        assert_eq!(gates, [0b1000, 0b1110]);
    }

    #[test]
    fn a_wrong_flip_changes_the_program() {
        // Negate one node without telling the gate that uses it.
        let wiring = Wiring::balanced(&[0, 1, 2, 3]);
        let rows = some_rows(4).unwrap().0;
        let root = |gates: [Gate; 3]| Program::new(wiring.clone(), gates.into(), [0.5; 2]).unwrap().columns(&rows).unwrap()[2].clone();
        assert_ne!(root([8, 8, 14]), root([7, 8, 14]));
        assert_eq!(root([8, 8, 14]), root([7, 8, flip_left(14)]));
    }

    #[test]
    fn evidence_is_a_chance() {
        // All answers to one row, twice: the four ways that two answers can come add to 1.
        let ways = [[2, 0], [1, 1], [1, 1], [0, 2]].map(|row| {
            let mut counts = [[0; 2]; ROWS];
            counts[3] = row;
            evidence(Table(0), &counts)
        });
        assert_eq!(ways.iter().sum::<Rational>(), rat_int(1));
    }
}
