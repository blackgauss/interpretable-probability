//! Choosing a model from samples.
//!
//! [`fit`] sees the training and the validation rows and nothing else, so nothing it returns can
//! depend on the test rows, on the true tree or on the true gates. It fits eight models:
//!
//! | model | what it is | where its structure comes from |
//! |---|---|---|
//! | `constant` | one chance | none |
//! | `single` | the best single input | inferred on training rows |
//! | `count` | a chance for each number of inputs that are on | assumed: one group |
//! | `grouped` | a chance for each list of counts, one count for each group | inferred: the parts of the proposed tree |
//! | `table` | a chance for each row of inputs that was seen | none: every input is its own group |
//! | `fixed` | the gate learner of `learn_a_program`, on neighbouring pairs | tree assumed, gates inferred |
//! | `proposed` | the same gate learner, on the proposed tree | tree and gates inferred, balanced shape assumed |
//! | `tree` | a decision tree | inferred |
//!
//! `table` is not in the plan of the experiment. It is there because at small widths it is the
//! simplest strong method. The gate learner with the true tree is fitted by [`run`] and not by
//! [`fit`], after the choice was made, so it cannot be chosen.
//!
//! # The proposed tree
//!
//! `M[i][j]` is the chance of yes when inputs `i` and `j` are both on, from the training rows.
//! Two inputs that can change places have equal `M` with every third input. So at each level the
//! two groups with the closest profiles are put together, then the closest two of the rest, and
//! so on. The profile of a group is its mean `M` with each other group. This takes for granted
//! that the tree is balanced. It is a guess and not a proof: equal profiles do not mean that two
//! inputs can change places. The case `learners/witness` shows where that goes wrong.
//!
//! It is made for inputs that are equally often on and for one symmetric gate in each layer, as in
//! `shuffled` and `noisy`. `samples` lists tasks that do not suit it.
//!
//! # What is reused
//!
//! The constant, the single input, the decision tree, the program, both gate searches, the loss
//! and the size of a model are those of `learn_a_program`, unchanged. The rule for choosing
//! between its two searches is the same too: `replace` only if it is better on validation rows.

use crate::data::{random, Budget, Rows, Stream, Teacher, Training, Wiring};
use crate::program::Program;
use crate::record::{refuse, require, structure, Certificate, Code, Origin, Outcome, Record, Stage};
use crate::samples::{self, Settings};
use crate::score::{loss, rate, reference, stored, Constant, Loss, Predictor, Single, Tree, TIE};
use crate::search;
use iprob_symmetry::{Permutation, PermutationGroup};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// How the choice is made. Fixed before any case was run.
pub const RULE: &str = "the lowest log loss on the validation rows; of those within 1e-12 bits of it the one with \
the fewest bytes; of those the first in the order constant, single, count, grouped, table, fixed, proposed, tree";

const BUDGET: Budget = Budget { random_starts: 7, passes: 10 };
/// `learn_a_program` stops at 8. A deeper tree was better in a later check there.
pub const DEPTHS: [usize; 4] = [2, 4, 8, 12];
pub const VALIDATION: usize = 2048;
pub const TEST: usize = 8192;

/// Which of these to take, given the validation loss and the bytes of each. This is [`RULE`], and
/// it also decides between the depths of the decision tree and between the sizes of the groups.
fn pick(scores: &[(f64, usize)]) -> usize {
    let lowest = scores.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let close = (0..scores.len()).filter(|&i| scores[i].0 <= lowest + TIE);
    close.min_by_key(|&i| scores[i].1).expect("there is a model")
}

// ---------------------------------------------------------------- the proposed tree

/// The chance of yes for each pair of inputs that are both on, and in how many rows they are.
pub struct Pairs {
    pub chance: Vec<Vec<f64>>,
    support: Vec<Vec<usize>>,
}

impl Pairs {
    pub fn count(train: &Rows) -> Self {
        let n = train.width();
        let (mut chance, mut support) = (vec![vec![0.5; n]; n], vec![vec![0; n]; n]);
        for i in 0..n {
            for j in 0..n {
                let (mut on, mut yes) = (0, 0);
                for ((a, b), y) in train.inputs()[i].iter().zip(&train.inputs()[j]).zip(train.answer()) {
                    on += (a & b).count_ones() as usize;
                    yes += (a & b & y).count_ones() as usize;
                }
                (chance[i][j], support[i][j]) = (rate(yes, on), on);
            }
        }
        Self { chance, support }
    }

    /// Lowest, middle and highest number of rows for two different inputs, and pairs with none.
    fn support(&self) -> Value {
        let n = self.support.len();
        let mut all: Vec<usize> = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| self.support[i][j]).collect();
        all.sort();
        json!({
            "lowest": all[0],
            "middle": all[all.len() / 2],
            "highest": all[all.len() - 1],
            "pairs_without_rows": all.iter().filter(|n| **n == 0).count(),
        })
    }
}

/// A balanced tree, as the order in which the inputs meet. The groups with `2^k` inputs are the
/// pieces of that length.
#[derive(Clone, Debug, PartialEq)]
pub struct Proposal {
    pub order: Vec<usize>,
    /// For each group that was made, the squared distance between its two sides, level by level.
    distances: Vec<f64>,
    /// How many choices were between equals: another pair with one of the two groups in it was as
    /// close. Then the first pair won, and the profiles did not decide.
    ambiguous: usize,
}

/// Put the closest groups together, level by level. Groups are ordered by their first input, which
/// is also their lowest. Of equally close pairs the first wins.
pub fn propose(chance: &[Vec<f64>]) -> Outcome<Proposal> {
    let n = chance.len();
    if n < 2 || !n.is_power_of_two() {
        return refuse(Code::Malformed, format!("no balanced tree has {n} inputs"));
    }
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let (mut distances, mut ambiguous) = (vec![], 0);
    while groups.len() > 1 {
        let g = groups.len();
        let mean = |a: usize, b: usize| -> f64 {
            let all = groups[a].iter().flat_map(|&i| groups[b].iter().map(move |&j| chance[i][j]));
            all.sum::<f64>() / (groups[a].len() * groups[b].len()) as f64
        };
        let means: Vec<Vec<f64>> = (0..g).map(|a| (0..g).map(|b| mean(a, b)).collect()).collect();
        let distance = |a: usize, b: usize| -> f64 {
            (0..g).filter(|&c| c != a && c != b).fold(0.0, |sum, c| sum + (means[a][c] - means[b][c]).powi(2))
        };
        let mut pairs: Vec<(f64, usize, usize)> =
            (0..g).flat_map(|a| (a + 1..g).map(move |b| (a, b))).map(|(a, b)| (distance(a, b), a, b)).collect();
        let mut next = vec![];
        while !pairs.is_empty() {
            let best = pairs.iter().copied().reduce(|best, p| if p.0 < best.0 - TIE { p } else { best });
            let (d, a, b) = best.expect("there is a pair");
            let touches = |p: &(f64, usize, usize)| [p.1, p.2].iter().any(|x| [a, b].contains(x));
            ambiguous += usize::from(pairs.iter().filter(|p| touches(p) && p.0 <= d + TIE).count() > 1);
            pairs.retain(|p| !touches(p));
            distances.push(d);
            next.push([&groups[a][..], &groups[b]].concat());
        }
        next.sort();
        groups = next;
    }
    Ok(Proposal { order: groups.swap_remove(0), distances, ambiguous })
}

/// `M` worked out from the rule instead of from rows, so without chance. The two sides of a node
/// share no input, so they are independent. Only for the evaluator.
fn exact_pairs(rule: &Teacher, chances: &[f64], flips: f64) -> Vec<Vec<f64>> {
    let n = chances.len();
    let one = |i: usize, j: usize| {
        let mut on = chances.to_vec();
        (on[i], on[j]) = (1.0, 1.0);
        for (&[left, right], gate) in rule.wiring.nodes.iter().zip(&rule.gates) {
            let (l, r) = (on[left], on[right]);
            let ways = [(1.0 - l) * (1.0 - r), (1.0 - l) * r, l * (1.0 - r), l * r];
            on.push((0..4).filter(|entry| gate >> entry & 1 == 1).map(|entry| ways[entry]).sum());
        }
        let yes = on[on.len() - 1];
        yes * (1.0 - flips) + (1.0 - yes) * flips
    };
    (0..n).map(|i| (0..n).map(|j| one(i, j)).collect()).collect()
}

/// The inputs below each node. Two trees are the same up to the order of the sides exactly if
/// these are the same.
pub fn below(wiring: &Wiring) -> BTreeSet<Vec<usize>> {
    let mut sets: Vec<Vec<usize>> = (0..wiring.inputs).map(|i| vec![i]).collect();
    for [left, right] in &wiring.nodes {
        let mut both = [&sets[*left][..], &sets[*right]].concat();
        both.sort();
        sets.push(both);
    }
    sets.split_off(wiring.inputs).into_iter().collect()
}

// ---------------------------------------------------------------- the models

/// How many inputs are on in each group, with a chance for each list of counts that was seen in
/// the training rows. Any other list gets 1/2.
pub struct Counts {
    groups: Vec<Vec<usize>>,
    seen: BTreeMap<Vec<u8>, [usize; 2]>,
}

impl Counts {
    fn fit(groups: Vec<Vec<usize>>, train: &Rows) -> Outcome<Self> {
        let width = train.width();
        if groups.iter().any(|group| group.len() > 255 || group.iter().any(|&i| i >= width)) {
            return refuse(Code::Malformed, "a group has too many inputs, or one that does not exist");
        }
        let mut new = Self { groups, seen: BTreeMap::new() };
        let mut row = vec![];
        for r in 0..train.count() {
            train.read(r, &mut row);
            new.seen.entry(new.key(&row)).or_default()[usize::from(crate::data::bit(train.answer(), r))] += 1;
        }
        Ok(new)
    }

    fn key(&self, row: &[bool]) -> Vec<u8> {
        self.groups.iter().map(|group| group.iter().map(|&i| u8::from(row[i])).sum()).collect()
    }

    /// The share of rows whose counts did not occur in the training rows.
    fn unseen(&self, rows: &Rows) -> f64 {
        let mut row = vec![];
        let new = |r: &usize| {
            rows.read(*r, &mut row);
            !self.seen.contains_key(&self.key(&row))
        };
        (0..rows.count()).filter(new).count() as f64 / rows.count() as f64
    }
}

impl Predictor for Counts {
    fn chance(&self, row: &[bool]) -> iprob::Result<f64> {
        let want = self.groups.iter().map(Vec::len).sum();
        if row.len() != want {
            return Err(iprob::Error::SizeMismatch { got: row.len(), want });
        }
        Ok(self.seen.get(&self.key(row)).map_or(0.5, |[no, yes]| rate(*yes, no + yes)))
    }

    /// The group of each input counts as a reference, and each count in a key as one byte.
    fn bytes(&self) -> usize {
        stored(self.groups.iter().map(Vec::len).sum(), self.groups.len() * self.seen.len(), self.seen.len())
    }
}

pub enum Model {
    Constant(Constant),
    Single(Single),
    Counts(Counts),
    Program(Program),
    Tree(Tree),
}

impl Model {
    fn inner(&self) -> &dyn Predictor {
        match self {
            Model::Constant(m) => m,
            Model::Single(m) => m,
            Model::Counts(m) => m,
            Model::Program(m) => m,
            Model::Tree(m) => m,
        }
    }

    fn unseen(&self, rows: &Rows) -> Option<f64> {
        if let Model::Counts(m) = self { Some(m.unseen(rows)) } else { None }
    }

    /// All of the model, so that two that are written the same predict the same.
    fn written(&self, width: usize) -> Outcome<Value> {
        fn branch(tree: &Tree) -> Value {
            match tree {
                Tree::Leaf(chance) => json!(chance),
                Tree::Split { input, branches } => json!([input, branch(&branches[0]), branch(&branches[1])]),
            }
        }
        Ok(match self {
            Model::Constant(m) => json!(m.chance(&[])?),
            Model::Single(m) => json!({ "input": m.input, "rates": [m.chance(&vec![false; width])?, m.chance(&vec![true; width])?] }),
            Model::Program(m) => json!(m),
            Model::Tree(m) => branch(m),
            // One text for each list of counts: the counts, one digit each and `a` for 10, then no and yes.
            Model::Counts(m) => {
                let digit = |n: &u8| char::from_digit(u32::from(*n), 36).expect("at most 32 inputs");
                let line = |(key, [no, yes]): (&Vec<u8>, &[usize; 2])| format!("{} {no} {yes}", key.iter().map(digit).collect::<String>());
                json!({ "groups": m.groups, "seen": m.seen.iter().map(line).collect::<Vec<_>>() })
            }
        })
    }
}

impl Predictor for Model {
    fn chance(&self, row: &[bool]) -> iprob::Result<f64> {
        self.inner().chance(row)
    }

    fn chances(&self, rows: &Rows) -> iprob::Result<Vec<f64>> {
        self.inner().chances(rows)
    }

    fn bytes(&self) -> usize {
        self.inner().bytes()
    }
}

pub struct Fitted {
    pub model: Model,
    validation: Loss,
    /// What else was decided on the way.
    how: Value,
    seconds: f64,
}

impl Fitted {
    fn score(&self) -> (f64, usize) {
        (self.validation.bits, self.model.bytes())
    }
}

/// Fit with a clock. The time includes scoring on the validation rows, as some choices need it.
fn timed(validation: &Rows, fit: impl FnOnce() -> Outcome<(Model, Value)>) -> Outcome<Fitted> {
    let start = Instant::now();
    let (model, how) = fit()?;
    let validation = loss(&model, validation)?;
    Ok(Fitted { model, validation, how, seconds: start.elapsed().as_secs_f64() })
}

/// The learner of `learn_a_program` on a given tree. The random starts are the same for each tree.
pub fn gates(wiring: &Wiring, train: &Rows, validation: &Rows, seed: u64) -> Outcome<(Model, Value)> {
    let given = Training { wiring, train, validation };
    let once = search::bottom_up(&given)?;
    let many = search::replace(&given, &BUDGET, &mut random(seed, Stream::Search), false)?;
    let evaluations = once.evaluations + many.evaluations;
    let scores = [&once, &many].map(|found| (found.starts[found.chosen].validation_loss, found.program.bytes()));
    let (from, found) = if pick(&scores) == 0 { ("bottom_up", once) } else { ("replace", many) };
    let how = json!({ "search": from, "start": found.chosen, "evaluations": evaluations });
    Ok((Model::Program(found.program), how))
}

/// The best of several models of one kind, by [`pick`].
pub fn best(models: Vec<(Model, Value)>, validation: &Rows) -> Outcome<(Model, Value)> {
    let mut scores = vec![];
    for (model, _) in &models {
        scores.push((loss(model, validation)?.bits, model.bytes()));
    }
    Ok(models.into_iter().nth(pick(&scores)).expect("it is one of them"))
}

pub struct Learned {
    pub models: Vec<(&'static str, Fitted)>,
    pub selected: usize,
    pub proposal: Proposal,
    support: Value,
    proposing: f64,
}

pub fn learn(train: &Rows, validation: &Rows, seed: u64) -> Outcome<Learned> {
    let n = train.width();
    if validation.width() != n || train.count() == 0 || validation.count() == 0 {
        return refuse(Code::Malformed, "both splits need rows, with the same inputs");
    }
    if n > 32 {
        return refuse(Code::TooLarge, format!("{n} inputs"));
    }
    let start = Instant::now();
    let pairs = Pairs::count(train);
    let proposal = propose(&pairs.chance)?;
    let proposing = start.elapsed().as_secs_f64();
    let natural: Vec<usize> = (0..n).collect();
    let counts = |size: usize, order: &[usize]| -> Outcome<(Model, Value)> {
        let model = Counts::fit(order.chunks(size).map(<[usize]>::to_vec).collect(), train)?;
        let how = json!({ "inputs_in_a_group": size, "keys": model.seen.len() });
        Ok((Model::Counts(model), how))
    };
    let tree = |depth: usize| {
        let model = Tree::fit(train, depth);
        let how = json!({ "depth": depth, "leaves": model.leaves() });
        (Model::Tree(model), how)
    };
    let sizes = || (1..).map(|k| 1 << k).take_while(|size| *size < n);
    let models = vec![
        ("constant", timed(validation, || Ok((Model::Constant(Constant::fit(train)), json!({}))))?),
        ("single", timed(validation, || Ok((Model::Single(Single::fit(train)), json!({}))))?),
        ("count", timed(validation, || counts(n, &natural))?),
        ("grouped", timed(validation, || best(sizes().map(|size| counts(size, &proposal.order)).collect::<Outcome<_>>()?, validation))?),
        ("table", timed(validation, || counts(1, &natural))?),
        ("fixed", timed(validation, || gates(&Wiring::balanced(&natural), train, validation, seed))?),
        ("proposed", timed(validation, || gates(&Wiring::balanced(&proposal.order), train, validation, seed))?),
        ("tree", timed(validation, || best(DEPTHS.map(tree).into(), validation))?),
    ];
    let selected = pick(&models.iter().map(|(_, fitted)| fitted.score()).collect::<Vec<_>>());
    Ok(Learned { models, selected, proposal, support: pairs.support(), proposing })
}

/// A short number for a long text (64-bit FNV-1a), to see whether two models are the same.
fn fingerprint(text: &str) -> String {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
    format!("{hash:016x}")
}

/// A model with its losses. A model whose text is longer than `most` has only its fingerprint.
fn written(fitted: &Fitted, train: &Rows, most: usize) -> Outcome<Value> {
    let model = fitted.model.written(train.width())?;
    let text = model.to_string();
    let mut out = fitted.how.clone();
    out["bytes"] = json!(fitted.model.bytes());
    out["training"] = json!(loss(&fitted.model, train)?);
    out["validation"] = json!(fitted.validation);
    out["fingerprint"] = json!(fingerprint(&text));
    if text.len() <= most {
        out["model"] = model;
    }
    Ok(out)
}

impl Learned {
    fn written(&self, train: &Rows, most: usize) -> Outcome<Value> {
        let mut models = json!({});
        for (name, fitted) in &self.models {
            models[*name] = written(fitted, train, most)?;
        }
        Ok(json!({
            "proposal": {
                "order": self.proposal.order,
                "distances": self.proposal.distances,
                "ambiguous": self.proposal.ambiguous,
                "support": self.support,
            },
            "models": models,
            "selected": self.models[self.selected].0,
        }))
    }
}

/// Fit every learner and select one. The result holds all models and choices, and is the same for
/// the same rows and seed. The seed is only used to draw the random starts of the gate search,
/// from a stream that no row and no tree comes from.
pub fn fit(train: &Rows, validation: &Rows, seed: u64) -> Outcome<Value> {
    learn(train, validation, seed)?.written(train, usize::MAX)
}

// ---------------------------------------------------------------- the cases

const WITNESS: &str = "learners/witness";

pub fn cases(stage: Stage) -> Outcome<Vec<String>> {
    // `learn_a_program` used the seeds 0 to 19 and 100. The pilot has its own. The full run was to
    // have 200 to 219, but three of its cases were tried early. So it has seeds that nobody had run.
    let (widths, seeds) = match stage {
        Stage::Pilot => ([4, 8], 900..904),
        _ => ([16, 32], 400..420),
    };
    let mut ids = vec![WITNESS.to_string()];
    for task in samples::TASKS {
        for width in widths {
            for train in [4096, 65536] {
                ids.extend(seeds.clone().map(|seed| format!("learners/{task}/{width}/{train}/{seed}")));
            }
        }
    }
    Ok(ids)
}

fn settings(id: &str) -> Outcome<Settings> {
    let bad = || refuse(Code::Malformed, format!("`{id}` is not learners/TASK/INPUTS/TRAINING ROWS/SEED"));
    let ["learners", task, inputs, train, seed] = id.split('/').collect::<Vec<_>>()[..] else { return bad() };
    let (Ok(inputs), Ok(train), Ok(seed)) = (inputs.parse(), train.parse(), seed.parse()) else { return bad() };
    Ok(Settings { task: task.into(), inputs, seed, train, validation: VALIDATION, test: TEST })
}

pub fn run(id: &str) -> Outcome<Record> {
    if id == WITNESS {
        return witness();
    }
    let settings = settings(id)?;
    let clock = Instant::now();
    let made = samples::make(&settings)?;
    let making = clock.elapsed().as_secs_f64();
    let (train, validation, test) = (&made.splits.train, &made.splits.validation, &made.splits.test);

    // All fitting and choosing is over after this line.
    let learned = learn(train, validation, settings.seed)?;
    let learning = clock.elapsed().as_secs_f64() - making;

    let mut result = learned.written(train, 1000)?;
    let mut seconds = json!({ "making_rows": making, "proposing": learned.proposing, "learning": learning });
    for (name, fitted) in &learned.models {
        let start = Instant::now();
        result["models"][*name]["test"] = json!(loss(&fitted.model, test)?);
        seconds["predicting_test"][*name] = json!(start.elapsed().as_secs_f64());
        seconds["fitting"][*name] = json!(fitted.seconds);
        if let Some(unseen) = fitted.model.unseen(test) {
            result["models"][*name]["unseen_test_rows"] = json!(unseen);
        }
    }
    let selected = learned.models[learned.selected].0;
    result["selected_test"] = result["models"][selected]["test"].clone();

    // From here on only the evaluator, with what the learner was not told.
    let rule = samples::rule(&settings)?;
    result["oracle"] = json!({});
    if let Some(wiring) = &made.wiring {
        let known = timed(validation, || gates(wiring, train, validation, settings.seed))?;
        seconds["fitting"]["true_wiring"] = json!(known.seconds);
        result["oracle"]["true_wiring"] = written(&known, train, 1000)?;
        result["oracle"]["true_wiring"]["test"] = json!(loss(&known.model, test)?);
        let flips = if settings.task == "noisy" { samples::FLIPS } else { 0.0 };
        let rule = rule.as_ref().expect("a task with a tree has gates");
        let exact = propose(&exact_pairs(rule, &settings.chances(), flips))?;
        result["recovery"] = json!({
            "from_rows": recovered(&learned.proposal, wiring, smallest(&settings.task)),
            "from_exact_profiles": recovered(&exact, wiring, smallest(&settings.task)),
        });
        result["gates"]["true_wiring"] = agreement(&known.model, rule, test)?;
    }
    if let Some(rule) = &rule {
        let whole = Model::Program(reference(rule, train)?);
        result["oracle"]["true_rule"] = json!({ "bytes": whole.bytes(), "test": loss(&whole, test)? });
        for (name, fitted) in &learned.models {
            if let Model::Program(_) = fitted.model {
                result["gates"][*name] = agreement(&fitted.model, rule, test)?;
            }
        }
    }
    seconds["total"] = json!(clock.elapsed().as_secs_f64());
    let mut record = Record::new(id, json!({
        "rows": settings,
        "random_starts": BUDGET.random_starts,
        "passes": BUDGET.passes,
        "depths": DEPTHS,
        "selection": RULE,
    }));
    record.result = result;
    record.cost["seconds"] = seconds;
    record.structure = vec![
        structure("balanced shape of the tree", Origin::Assumed, "by `fixed`, `proposed` and `grouped`"),
        structure("wiring of `fixed`", Origin::Assumed, "neighbours meet"),
        structure("wiring of `proposed`", Origin::Inferred, "pair profiles of the training rows, not certified"),
        structure("groups of `grouped`", Origin::Inferred, "parts of the proposed tree, their size chosen on validation rows"),
        structure("groups of `count`", Origin::Assumed, "all inputs together"),
        structure("gates", Origin::Inferred, "searched on training rows, the start chosen on validation rows"),
    ];
    if made.wiring.is_some() {
        record.structure.push(structure("wiring of `true_wiring`", Origin::Supplied, "to the reference only, after the choice"));
    }
    Ok(record)
}

/// In `masked` the pairs within a group of four could be any.
pub fn smallest(task: &str) -> usize {
    if task == "masked" { 4 } else { 2 }
}

/// How much of the true tree was found, up to the order of the sides. The root holds all inputs in
/// any tree, so it is not counted, and neither are groups with fewer than `smallest` inputs.
fn recovered(proposal: &Proposal, wiring: &Wiring, smallest: usize) -> Value {
    let (found, mut truth) = (below(&Wiring::balanced(&proposal.order)), below(wiring));
    truth.retain(|inputs| (smallest..wiring.inputs).contains(&inputs.len()));
    json!({
        "whole": truth.is_subset(&found),
        "groups_found": truth.intersection(&found).count(),
        "groups": truth.len(),
        "ambiguous": proposal.ambiguous,
    })
}

/// Whether a program splits rows the way the rule does. Which side is called 1 does not matter,
/// because the rates are fitted. This is about the gates, whatever the tree looks like.
fn agreement(model: &Model, rule: &Teacher, test: &Rows) -> Outcome<Value> {
    let Model::Program(program) = model else { return refuse(Code::Malformed, "only a program has gates") };
    let share = |rows: &Rows| -> Outcome<f64> {
        let (root, truth) = (program.columns(rows)?.pop().expect("a root"), samples::answers(rule, rows)?);
        let differ: u32 = root.iter().zip(&truth).map(|(a, b)| (a ^ b).count_ones()).sum();
        let differ = f64::from(differ) / rows.count() as f64;
        Ok(1.0 - differ.min(1.0 - differ))
    };
    let mut out = json!({ "same_side_on_test": share(test)? });
    if test.width() <= 8 {
        out["same_rule_on_every_input"] = json!(share(&samples::every_row(test.width(), |_| false)?)? == 1.0);
    }
    Ok(out)
}

// ---------------------------------------------------------------- where the proposal is wrong

/// Whether an odd number of the first three of four inputs is on.
fn odd_of_three(row: &[bool]) -> bool {
    row[0] ^ row[1] ^ row[2]
}

/// All pair profiles agree, but not all inputs can change places. Nothing is sampled here: the
/// rows are the whole truth table, each once, as with four fair inputs.
fn witness() -> Outcome<Record> {
    let clock = Instant::now();
    let rows = samples::every_row(4, odd_of_three)?;
    let pairs = Pairs::count(&rows);
    for (i, j) in (0..4).flat_map(|i| (0..i).map(move |j| (i, j))) {
        require(pairs.support[i][j] == 4 && pairs.chance[i][j] == 0.5, "every pair has 2 yes in 4 rows")?;
    }
    let proposal = propose(&pairs.chance)?;
    let bits = |x: usize| -> Vec<bool> { (0..4).map(|i| x >> (3 - i) & 1 == 1).collect() };
    let number = |row: &[bool]| row.iter().fold(0, |x, &on| 2 * x + usize::from(on));
    let table: Vec<Vec<String>> = (0..16)
        .map(|x| if odd_of_three(&bits(x)) { ["0", "1"] } else { ["1", "0"] }.map(String::from).to_vec())
        .collect();
    let (mut exchanges, mut certificates) = (vec![], vec![]);
    for (i, j) in (0..4).flat_map(|i| (i + 1..4).map(move |j| (i, j))) {
        let group = PermutationGroup::new(4, vec![Permutation::from_cycles(4, &[&[i, j]])?])?;
        let orbits = group.orbits_on(16, |p, x| number(&p.apply(&bits(x)).expect("four places")))?;
        let blocks = orbits.members();
        let bad = blocks.iter().find_map(|block| block.iter().find(|&&x| table[x] != table[block[0]]).map(|&x| [block[0], x]));
        exchanges.push(json!({ "inputs": [i, j], "keeps_the_answer": bad.is_none(), "witness": bad.map(|two| two.map(bits)) }));
        certificates.push(match bad {
            Some(points) => Certificate::NotAFactor { rows: table.clone(), blocks: orbits.ids().to_vec(), points, output: 1 },
            None => {
                let reduced = blocks.iter().map(|block| table[block[0]].clone()).collect();
                Certificate::Factor { rows: table.clone(), blocks: orbits.ids().to_vec(), reduced }
            }
        });
    }
    let mut record = Record::new(WITNESS, json!({ "inputs": 4, "answer": "an odd number of the first three is on", "rows": "all 16, once" }));
    record.structure = vec![
        structure("pair profiles", Origin::Proved, "counted on the whole truth table"),
        structure("which exchanges keep the answer", Origin::Proved, "every row of the truth table compared"),
        structure("proposed wiring", Origin::Inferred, "all distances are equal, so the first pairs won"),
    ];
    record.result = json!({
        "chance_of_yes_for_every_pair": "1/2",
        "proposal": { "order": proposal.order, "distances": proposal.distances, "ambiguous": proposal.ambiguous },
        "exchanges": exchanges,
    });
    record.certificates = certificates;
    record.cost["seconds"] = json!({ "total": clock.elapsed().as_secs_f64() });
    Ok(record)
}

// ---------------------------------------------------------------- checks

/// The same rows with the inputs in other places: input `i` goes to place `to[i]`.
fn moved(rows: &Rows, to: &Permutation) -> Outcome<Rows> {
    Ok(Rows::new(rows.count(), to.apply(rows.inputs())?, rows.answer().to_vec())?)
}

pub fn check() -> Outcome<String> {
    // The witness: exchanges among the first three keep the answer, those with the fourth do not.
    let record = witness()?;
    let kept: Vec<bool> = record.certificates.iter().map(|c| matches!(c, Certificate::Factor { .. })).collect();
    require(kept == [true, true, false, true, false, false], "the wrong exchanges keep the answer")?;
    require(record.result["proposal"]["ambiguous"] == json!(1), "the witness has to be a choice between equals")?;

    // With exact profiles the proposal finds the tree where it should, and not on the others.
    for (task, width, seed) in ["shuffled", "noisy", "xor_first", "masked", "chain"].iter().flat_map(|t| [4, 8].iter().flat_map(move |w| (900..904).map(move |s| (*t, *w, s)))) {
        let settings = Settings { task: task.into(), inputs: width, seed, train: 64, validation: 64, test: 64 };
        let rule = samples::rule(&settings)?.expect("these tasks have a tree");
        let exact = exact_pairs(&rule, &settings.chances(), if task == "noisy" { samples::FLIPS } else { 0.0 });
        // The same numbers from the whole truth table.
        let every = samples::every_row(width, |_| false)?;
        let answer = samples::answers(&rule, &every)?;
        let slow = Pairs::count(&Rows::new(every.count(), every.inputs().to_vec(), answer)?);
        for (i, j) in (0..width).flat_map(|i| (0..i).map(move |j| (i, j))) {
            let support = slow.support[i][j] as f64;
            // Take the smoothing off, and put the flips on.
            let share = (slow.chance[i][j] * (support + 1.0) - 0.5) / support;
            let share = if task == "noisy" { share * (1.0 - samples::FLIPS) + (1.0 - share) * samples::FLIPS } else { share };
            require((share - exact[i][j]).abs() < 1e-9, format!("{task}: profiles from the tree and from the table differ"))?;
        }
        if (task, width) == ("masked", 4) {
            continue;
        }
        let found = recovered(&propose(&exact)?, &rule.wiring, smallest(task));
        // With 4 inputs the pairs are all there is.
        let suits = ["shuffled", "noisy"].contains(&task) || (task, width) == ("xor_first", 4);
        let as_said = match task {
            "chain" => found["whole"] == json!(false),
            _ if suits => found["whole"] == json!(true) && found["ambiguous"] == json!(0),
            // The groups above the pairs, or all groups, are a choice between equals.
            _ => found["ambiguous"] != json!(0) && (task == "masked" || found["groups_found"].as_u64() >= Some(4)),
        };
        require(as_said, format!("{task} {width} {seed}: exact profiles give {found}"))?;
    }

    for task in ["noisy", "mixed", "random"] {
        let settings = Settings { task: task.into(), inputs: 8, seed: 900, train: 4096, validation: 500, test: 100 };
        let made = samples::make(&settings)?;
        let (train, validation) = (&made.splits.train, &made.splits.validation);
        let found = fit(train, validation, 900)?;
        // Another test split changes nothing, and another seed changes no tree and no group.
        let other = samples::make(&Settings { test: 333, ..settings.clone() })?.splits;
        require(fit(&other.train, &other.validation, 900)? == found, "the test rows changed a model")?;
        let seed = fit(train, validation, 901)?;
        require(seed["proposal"] == found["proposal"] && seed["models"]["grouped"] == found["models"]["grouped"], "the seed changed the tree")?;
        // With the inputs in other places the proposed tree moves along.
        let to = Permutation::new(vec![3, 6, 0, 7, 1, 5, 2, 4])?;
        let before = propose(&Pairs::count(train).chance)?;
        let after = propose(&Pairs::count(&moved(train, &to)?).chance)?;
        let along: Vec<usize> = before.order.iter().map(|&i| to.image(i)).collect();
        require(before.ambiguous == 0, "a tie, so this says nothing")?;
        require(below(&Wiring::balanced(&along)) == below(&Wiring::balanced(&after.order)), "the names of the inputs matter")?;
        // The choice by the plain reading of the rule.
        let models = found["models"].as_object().expect("an object");
        let bits = |name: &str| models[name]["validation"]["bits"].as_f64().unwrap_or(f64::NAN);
        let chosen = bits(found["selected"].as_str().unwrap_or(""));
        require(models.len() == 8 && models.keys().all(|name| chosen <= bits(name) + TIE), "another model has a lower validation loss")?;
    }
    Ok("profiles against whole truth tables, the witness on all 16 rows, models without the test rows, and other names for the inputs".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(task: &str, inputs: usize, train: usize) -> (Settings, samples::Made) {
        let settings = Settings { task: task.into(), inputs, seed: 905, train, validation: 500, test: 700 };
        let made = samples::make(&settings).unwrap();
        (settings, made)
    }

    #[test]
    fn everything_checks() {
        check().unwrap();
    }

    #[test]
    fn the_rule_for_choosing() {
        assert_eq!(pick(&[(0.5, 1), (0.2, 90), (0.2, 80), (0.2, 80)]), 2);
        assert_eq!(pick(&[(0.2 + 1e-13, 8), (0.2, 90)]), 0);
        assert_eq!(pick(&[(0.2 + 1e-11, 8), (0.2, 90)]), 1);
    }

    #[test]
    fn pairs_and_counts_agree_with_going_through_the_rows() {
        let (_, made) = example("biased", 8, 777);
        let (train, test) = (&made.splits.train, &made.splits.test);
        let all = |rows: &Rows| -> Vec<(Vec<bool>, bool)> {
            let mut row = vec![];
            (0..rows.count()).map(|r| { rows.read(r, &mut row); (row.clone(), crate::data::bit(rows.answer(), r)) }).collect()
        };
        let (seen, new) = (all(train), all(test));
        let pairs = Pairs::count(train);
        for (i, j) in (0..8).flat_map(|i| (0..8).map(move |j| (i, j))) {
            let on: Vec<bool> = seen.iter().filter(|(x, _)| x[i] && x[j]).map(|(_, y)| *y).collect();
            assert_eq!((pairs.support[i][j], pairs.chance[i][j]), (on.len(), rate(on.iter().filter(|y| **y).count(), on.len())));
        }
        let groups = vec![vec![1, 4, 6], vec![0, 2], vec![3, 5, 7]];
        let model = Counts::fit(groups.clone(), train).unwrap();
        let mut unseen = 0;
        for (x, _) in &new {
            let count = |row: &[bool]| groups.iter().map(|g| g.iter().filter(|&&i| row[i]).count()).collect::<Vec<_>>();
            let like: Vec<bool> = seen.iter().filter(|(row, _)| count(row) == count(x)).map(|(_, y)| *y).collect();
            unseen += usize::from(like.is_empty());
            assert_eq!(model.chance(x).unwrap(), rate(like.iter().filter(|y| **y).count(), like.len()));
        }
        assert_eq!(model.unseen(test), unseen as f64 / 700.0);
        // 8 references, 3 counts and a chance for each key.
        assert_eq!(model.bytes(), 16 + 11 * model.seen.len());
        assert!(model.chance(&[true]).is_err() && Counts::fit(vec![vec![8]], train).is_err());
    }

    #[test]
    fn counts_that_were_not_seen_get_one_half() {
        // Parity by the total count, with no row where all four are on.
        let rows = Rows::new(3, vec![vec![0b110], vec![0b100], vec![0], vec![0]], vec![0b010]).unwrap();
        let model = Counts::fit(vec![vec![0, 1, 2, 3]], &rows).unwrap();
        let chance = |on: usize| model.chance(&(0..4).map(|i| i < on).collect::<Vec<_>>()).unwrap();
        assert_eq!([0, 1, 2, 3, 4].map(chance), [0.25, 0.75, 0.25, 0.5, 0.5]);
        assert_eq!(model.unseen(&samples::every_row(4, |_| true).unwrap()), 5.0 / 16.0);
    }

    #[test]
    fn trees_are_the_same_up_to_the_order_of_the_sides() {
        let sets = |order: &[usize]| below(&Wiring::balanced(order));
        assert_eq!(sets(&[0, 1, 2, 3]), sets(&[3, 2, 0, 1]));
        assert_ne!(sets(&[0, 1, 2, 3]), sets(&[0, 2, 1, 3]));
        assert!(propose(&vec![vec![0.5; 6]; 6]).is_err());
    }

    #[test]
    fn closeness_decides_and_not_the_order() {
        // 0 and 3 have the same profile, and so have 1 and 2.
        let one = [[0.0, 0.2, 0.2, 0.9], [0.2, 0.0, 0.7, 0.2], [0.2, 0.7, 0.0, 0.2], [0.9, 0.2, 0.2, 0.0]];
        let mut chance: Vec<Vec<f64>> = one.map(Vec::from).into();
        (chance[0][1], chance[1][0]) = (0.3, 0.3);
        let found = propose(&chance).unwrap();
        assert_eq!((found.order, found.ambiguous), (vec![0, 3, 1, 2], 0));
    }

    #[test]
    fn records_say_what_was_chosen_and_come_out_the_same() {
        let id = "learners/shuffled/8/4096/900";
        let (one, two) = (run(id).unwrap(), run(id).unwrap());
        assert_eq!(serde_json::to_string(&one.lasting()).unwrap(), serde_json::to_string(&two.lasting()).unwrap());
        assert!(one.result["models"].get("true_wiring").is_none() && one.result["oracle"].get("true_wiring").is_some());
        assert_eq!(one.result["selected_test"], one.result["models"][one.result["selected"].as_str().unwrap()]["test"]);
        for bad in ["learners/shuffled/8/4096", "learners/other/8/4096/1", "learners/noisy/8/0/1", "learners/noisy/x/9/1"] {
            assert!(run(bad).is_err());
        }
    }
}
