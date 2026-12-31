//! Run all cases on all paths and write down what it costs.
//!
//! One path of one case is measured in two new processes, one after the other, each with one
//! thread. The first takes the times. The second does one run, reads how much memory that took,
//! and then does another run in which every operation is counted. So counting costs no time in the
//! first and no memory in the second. Nothing is written while a clock runs.
//!
//! A process that is not done after [`SECONDS`] is stopped, and one that asks for more than
//! [`MEMORY`] KiB of addresses gets no more. Every path of every case has a record, also if it
//! said no, was stopped or broke.
//!
//! `run` can be stopped at any time and started again with the same directory. It goes on with
//! the first case that is not written yet. With `COMPILE_EXACTLY_SECONDS` in the environment it
//! stops by itself after the case at which so many seconds are over.
//!
//! `manifest FILE` writes the manifest of a full run to FILE. The one that is checked in is built
//! into the program, so a new one only counts after the next build.

use crate::fixtures::{self, by_hand, Case, Hand, Spec};
use crate::plan::{prove, q, refuse, text, Answer, Body, Code, Counts, Estimate, Limits, Make, Model, Outcome, Plan, Premise, Refusal, Rule, Rules, FORMAT};
use crate::verify::{replay, Verdict};
use crate::{finite, neural};
use iprob::Rational;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// A process is stopped after this time.
pub const SECONDS: u64 = 60;
/// What a process may ask for, in KiB. This is at least what it uses.
pub const MEMORY: u64 = 512 << 10;
const SAMPLES: usize = 7;
const CALLS: usize = 100;
/// The samples of 100 calls are left out if a process would then take longer than this. It is
/// half of the limit, so that a machine that is busy for a while does not lose the whole record.
const ENOUGH: Duration = Duration::from_secs(30);
/// `draft` until the cases, limits and criteria are fixed, and `frozen` from then on.
const STATE: &str = "frozen";

/// One entry of `cases` in `manifest.json`: what a case is, so that a proof of something else
/// cannot stand in for it. The three sums are the `sha256` of the JSON text without spaces.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expected {
    pub id: String,
    pub model: String,
    pub question: String,
    /// `[]` for a finite model.
    pub points: String,
}

impl Expected {
    pub fn of(case: &Case) -> Outcome<Self> {
        Self::new(&case.id, &case.model.to_json(), &json!(case.question), &json!(q(&case.points)))
    }

    /// What a proof is about.
    pub fn in_proof(id: &str, proof: &Value) -> Outcome<Self> {
        let points = proof.pointer("/answer/points/points").cloned().unwrap_or_else(|| json!([]));
        Self::new(id, &proof["model"], &proof["question"], &points)
    }

    fn new(id: &str, model: &Value, question: &Value, points: &Value) -> Outcome<Self> {
        Ok(Self { id: id.into(), model: sha256(&model.to_string())?, question: sha256(&question.to_string())?, points: sha256(&points.to_string())? })
    }

    /// Where the proof is, in the directory of a run.
    pub fn file(&self) -> String {
        file(&self.id)
    }
}

fn file(id: &str) -> String {
    format!("{}.json", id.replace('/', "_"))
}

/// By the program `sha256sum`, so that anyone can do the same.
pub fn sha256(text: &str) -> Outcome<String> {
    let mut child = Command::new("sha256sum").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn()?;
    child.stdin.take().expect("it is piped").write_all(text.as_bytes())?;
    let out = child.wait_with_output()?;
    match String::from_utf8_lossy(&out.stdout).split_whitespace().next() {
        Some(sum) if out.status.success() => Ok(sum.into()),
        _ => refuse(Code::Unsupported, "`sha256sum` did not work"),
    }
}

// ------------------------------------------------------------------ records

/// How a run ended. `Refused` is an answer of the program, and the others are not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    /// The path said no before it started, for the reason in `refusal`.
    Refused,
    /// It was stopped at the time limit.
    TimedOut,
    /// It broke, or ran out of memory.
    #[default]
    Failed,
    /// It was not tried, for the reason in `refusal`.
    Skipped,
    /// It gave an answer that is not the right one.
    Wrong,
}

/// Nanoseconds, one number for each sample. Planning is what is done once. The samples with the
/// same place in `plan`, `write`, `verify` and `first` were taken one after the other.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Times {
    /// Getting ready: planning, or building the diagram. Next to nothing for the other paths.
    pub plan: Vec<u64>,
    /// Writing the plan, the model and the answer as the JSON object that is checked.
    pub write: Vec<u64>,
    /// The separate check of the plan.
    pub verify: Vec<u64>,
    /// One run of a plan that is ready. For a network, at one point.
    pub first: Vec<u64>,
    /// 100 runs of the same plan, with no answer kept between them.
    pub hundred: Vec<u64>,
}

/// One line of `records.jsonl`: one case on one path.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Record {
    pub id: String,
    pub family: String,
    pub variant: String,
    pub width: u64,
    pub seed: u64,
    pub ask: String,
    pub split: String,
    /// `plan`, `plan without <rule>`, `eager`, `interpret`, `diagram`, for a network `as given`
    /// or `sliced`, or the name of a way that was written for this family only.
    pub path: String,
    /// Whether the path works for any model, or was written for this family.
    pub general: bool,
    pub status: Status,
    pub refusal: Option<Refusal>,
    pub limits: Limits,
    /// Left out if it is long. The proofs have all of them.
    pub answer: Option<Answer>,
    /// The `sha256` of the answer. Paths that list other inputs give another text.
    pub answer_sum: Option<String>,
    /// The path that the answer was compared with.
    pub compared_with: Option<String>,
    /// From the shapes, before the run.
    pub estimate: Option<Estimate>,
    /// Counted in a run of its own. Empty if this path cannot count.
    pub counts: Option<Counts>,
    /// The runs that `counts` is about: one for each point of a network.
    pub counted_calls: Option<u64>,
    pub times: Option<Times>,
    /// Times that were not taken, and why.
    pub left_out: Vec<String>,
    /// What the separate check says: `accepted`, or the reason why not.
    pub checked: Option<String>,
    /// The nodes of a finite model or the units of a network that the plan keeps, as ranges.
    pub kept: Option<String>,
    pub kept_count: Option<u64>,
    pub all_count: Option<u64>,
    /// `VmHWM` of a new process after one run of this path.
    pub peak_kib: Option<u64>,
    /// The same, before the path started and with the model already there.
    pub start_kib: Option<u64>,
    /// How busy the machine was: processes that were running or waiting, over the last minute.
    pub load: Option<f64>,
    /// The file with the proof, in the directory of the run.
    pub proof: Option<String>,
}

// ------------------------------------------------------------------ paths

const EAGER: &str = "eager";
const INTERPRET: &str = "interpret";
const DIAGRAM: &str = "diagram";
const AS_GIVEN: &str = "as given";
/// A network without what the question does not reach, by [`fixtures::reached`]. It is run by the
/// same code as a plan, so that the two only differ in what the bounds and the joins save.
const SLICED: &str = "sliced";
const GENERAL: [&str; 5] = [EAGER, INTERPRET, DIAGRAM, AS_GIVEN, SLICED];

/// The paths for a case. The same model without a rule is only run where it stays small.
fn paths(spec: &Spec) -> Vec<String> {
    let network = ["network", "fitted"].contains(&spec.family);
    let without: &[Rule] = match spec.family {
        "coins" => &[],
        "network" | "fitted" if spec.width <= 16 || spec.variant == "narrow" => &[Rule::SliceOutputs, Rule::DropDead, Rule::KeepLinear, Rule::Fuse],
        "network" => &[Rule::Fuse],
        "repeat" => &[Rule::Square, Rule::SumEarly],
        _ if spec.width <= 8 => &[Rule::DropUnused, Rule::SumEarly],
        _ => &[],
    };
    let mut out = vec!["plan".to_string()];
    out.extend(without.iter().map(|r| format!("plan without {}", text(r))));
    out.extend(if network { &[AS_GIVEN, SLICED][..] } else { &[EAGER, INTERPRET, DIAGRAM] }.iter().map(|p| p.to_string()));
    out.extend(match spec.family {
        "fitted" => &[][..],
        "repeat" if spec.variant != "varying" => &["by hand", "whole numbers", "closed form"],
        "repeat" => &["by hand", "whole numbers"],
        "hierarchy" if spec.width <= 8 => &["by hand", "every leaf"],
        _ => &["by hand"],
    }.iter().map(|p| p.to_string()));
    out
}

fn rules(path: &str) -> Outcome<Option<Rules>> {
    match path.strip_prefix("plan") {
        Some("") => Ok(Some(Rules::all())),
        Some(rest) => Ok(Some(Rules::all().without(Rule::deserialize(&json!(rest.trim_start_matches(" without ")))?))),
        None => Ok(None),
    }
}

/// A path that is ready to be called.
enum Ready<'a> {
    Finite(Plan, finite::Ready),
    Network(Plan, neural::Ready),
    Eager,
    Interpret,
    Diagram(crate::expr::AsDiagram),
    AsGiven(Vec<usize>),
    Sliced(neural::Ready),
    Hand(&'a Hand),
}

/// What is done once, before the first call.
fn prepare<'a>(case: &Case, rules: Option<&Rules>, path: &str, hand: Option<&'a Hand>, limits: &Limits) -> Outcome<Ready<'a>> {
    Ok(match (rules, &case.model) {
        (Some(rules), Model::Finite(expr)) => {
            let (plan, ready) = finite::compile(expr, &case.question, rules, limits)?;
            Ready::Finite(plan, ready)
        }
        (Some(rules), Model::Network(net)) => {
            let (plan, ready) = neural::compile(net, &case.question, rules, limits)?;
            Ready::Network(plan, ready)
        }
        (None, Model::Finite(expr)) if path == DIAGRAM => Ready::Diagram(expr.diagram()?),
        (None, Model::Finite(_)) if path == EAGER => Ready::Eager,
        (None, Model::Finite(_)) if path == INTERPRET => Ready::Interpret,
        (None, Model::Network(net)) if path == AS_GIVEN => Ready::AsGiven(net.places(&case.question)?.0),
        (None, Model::Network(net)) if path == SLICED => {
            let (wanted, ranges) = net.places(&case.question)?;
            Ready::Sliced(neural::Ready::as_it_is(&fixtures::reached(net, &wanted)?, ranges))
        }
        _ => match hand {
            Some(hand) => Ready::Hand(hand),
            None => return refuse(Code::Malformed, format!("`{}` has no path `{path}`", case.id)),
        },
    })
}

/// What one call gives. Turning it into an [`Answer`] is not part of the call, for the paths that
/// have numbers and no names.
enum Out {
    Answer(Answer),
    Rows(Vec<Vec<Rational>>),
    Values(Vec<Rational>),
}

impl Ready<'_> {
    /// Call number `k`. A network is called at its points in turn. Nothing is kept for later.
    fn call(&self, case: &Case, k: usize, limits: &Limits) -> Outcome<Out> {
        let point = || &case.points[k % case.points.len()][..];
        Ok(match (self, &case.model) {
            (Ready::Finite(_, ready), _) => Out::Answer(ready.run(&mut ())?),
            (Ready::Network(_, ready), _) => Out::Values(ready.run(point(), &mut ())?),
            (Ready::Eager, Model::Finite(expr)) => Out::Answer(expr.eager_answer(&expr.eager(limits)?, &case.question)?),
            (Ready::Interpret, Model::Finite(expr)) => Out::Answer(expr.interpret(&case.question, limits, &mut ())?),
            (Ready::Diagram(diagram), Model::Finite(expr)) => Out::Answer(diagram.answer(expr, &case.question, limits)?),
            (Ready::AsGiven(places), Model::Network(net)) => {
                let all = net.network.at(point())?;
                Out::Values(places.iter().map(|&p| all[p].clone()).collect())
            }
            (Ready::Sliced(ready), _) => Out::Values(ready.run(point(), &mut ())?),
            (Ready::Hand(hand), _) => match hand.network() {
                Some(network) => Out::Values(network.at(point())?),
                None => Out::Rows(hand.rows(&mut ())),
            },
            _ => return refuse(Code::Malformed, "this path is for another kind of model"),
        })
    }

    /// The whole answer, with what it took if this path can count.
    fn counted(&self, case: &Case, limits: &Limits) -> Outcome<(Answer, Option<Counts>)> {
        let mut counts = Counts::default();
        let points = |values: Vec<Vec<Rational>>| Answer::Points { outputs: case.question.outputs.clone(), points: q(&case.points), values: q(&values) };
        let answer = match (self, &case.model) {
            (Ready::Finite(_, ready), _) => ready.run(&mut counts)?,
            (Ready::Network(_, ready), _) => points(case.points.iter().map(|x| ready.run(x, &mut counts)).collect::<Outcome<_>>()?),
            (Ready::Interpret, Model::Finite(expr)) => expr.interpret(&case.question, limits, &mut counts)?,
            (Ready::AsGiven(places), Model::Network(net)) => {
                let mut one = |x: &Vec<Rational>| {
                    let all = fixtures::counted(&net.network, x, &mut counts);
                    places.iter().map(|&p| all[p].clone()).collect()
                };
                points(case.points.iter().map(&mut one).collect())
            }
            (Ready::Sliced(ready), _) => points(case.points.iter().map(|x| ready.run(x, &mut counts)).collect::<Outcome<_>>()?),
            (Ready::Hand(hand), _) if !hand.counts() => return Ok((hand.answer(&mut ())?, None)),
            (Ready::Hand(hand), _) => hand.answer(&mut counts)?,
            _ => {
                let Out::Answer(answer) = self.call(case, 0, limits)? else { return refuse(Code::Malformed, "this path gives no table") };
                return Ok((answer, None));
            }
        };
        Ok((answer, Some(counts)))
    }

    fn plan(&self) -> Option<&Plan> {
        match self {
            Ready::Finite(plan, _) | Ready::Network(plan, _) => Some(plan),
            _ => None,
        }
    }

    fn estimate(&self, case: &Case) -> Option<Estimate> {
        match (self, &case.model) {
            (Ready::Eager, Model::Finite(expr)) => Some(expr.eager_cost()),
            (Ready::Interpret, Model::Finite(expr)) => expr.interpret_cost(&case.question).ok(),
            _ => self.plan().map(|p| p.estimate.clone()),
        }
    }
}

/// Numbers that go up, such as `0-3,7`.
fn ranges(numbers: &[usize]) -> String {
    let runs = numbers.chunk_by(|a, b| a + 1 == *b);
    runs.map(|r| if r.len() == 1 { r[0].to_string() } else { format!("{}-{}", r[0], r[r.len() - 1]) }).collect::<Vec<_>>().join(",")
}

/// The nodes or units that a plan keeps, how many those are, and how many there are in all. A
/// unit that became part of the next layer is kept.
pub fn kept(plan: &Plan, model: &Model) -> (String, usize, usize) {
    match (&plan.body, model) {
        (Body::Finite(body), Model::Finite(expr)) => {
            let node = |m: &Make| match m {
                Make::Node { node, .. } | Make::Repeat { node, .. } => Some(*node),
                Make::Combine { .. } => None,
            };
            let nodes: BTreeSet<usize> = body.make.iter().filter_map(node).collect();
            let nodes: Vec<usize> = nodes.into_iter().collect();
            (ranges(&nodes), nodes.len(), expr.flat().nodes.len())
        }
        (_, Model::Network(net)) => {
            let gone = |p: &Premise| match p {
                Premise::NoPath { layer, unit } | Premise::AtMostZero { layer, unit, .. } => Some((*layer, *unit)),
                _ => None,
            };
            let gone: BTreeSet<(usize, usize)> = plan.steps.iter().flat_map(|s| &s.premises).filter_map(gone).collect();
            let sizes: Vec<usize> = net.network.layers().iter().map(|l| l.1.len()).collect();
            let of = |(l, &n): (usize, &usize)| (0..n).filter(|&u| !gone.contains(&(l, u))).collect::<Vec<_>>();
            let layers: Vec<Vec<usize>> = sizes.iter().enumerate().map(of).collect();
            let words: Vec<String> = layers.iter().enumerate().map(|(l, units)| format!("{l}: {}", ranges(units))).collect();
            (words.join("; "), layers.iter().map(Vec::len).sum(), sizes.iter().sum())
        }
        _ => unreachable!("a plan is of the same kind as its model"),
    }
}

// ------------------------------------------------------------------ one process

/// What follows the name of a path for the process that counts.
const COUNTED: &str = ", counted";

/// One case on one path, for a process of its own. Prints a [`Record`]: with the times, or for
/// `PATH, counted` with the memory and the counts. The latter also prints the proof of a plan.
pub fn measure(id: &str, path: &str) -> Outcome<()> {
    let (path, counting) = path.strip_suffix(COUNTED).map_or((path, false), |p| (p, true));
    let Some(case) = fixtures::case(id) else { return refuse(Code::Malformed, format!("there is no case `{id}`")) };
    let hands = by_hand(id)?;
    let hand = hands.iter().find(|h| h.0 == path).map(|h| &h.1);
    let mut record = Record { status: Status::Ok, limits: Limits::default(), ..blank(&case, path) };
    let mut proof = None;
    let done = if counting { count(&case, path, hand, &mut record, &mut proof) } else { time(&case, path, hand, &mut record) };
    if let Err(why) = done {
        record.status = Status::Refused;
        record.refusal = Some(why);
    }
    println!("{}", json!(record));
    if let Some(proof) = proof {
        println!("{proof}");
    }
    Ok(())
}

fn blank(case: &Case, path: &str) -> Record {
    let general = path.starts_with("plan") || GENERAL.contains(&path);
    Record {
        id: case.id.clone(),
        family: case.family.clone(),
        variant: case.variant.clone(),
        width: case.width,
        seed: case.seed,
        ask: case.ask.clone(),
        split: case.split.clone(),
        path: path.into(),
        general,
        ..Record::default()
    }
}

fn nanoseconds<T>(work: impl FnOnce() -> Outcome<T>) -> Outcome<(u64, T)> {
    let start = Instant::now();
    let done = black_box(work()?);
    Ok((start.elapsed().as_nanos() as u64, done))
}

fn time(case: &Case, path: &str, hand: Option<&Hand>, record: &mut Record) -> Outcome<()> {
    let limits = Limits::default();
    let start = Instant::now();
    let rules = rules(path)?;
    let ready = || prepare(black_box(case), rules.as_ref(), path, hand, &limits);
    // once without a clock, to warm up and to see whether it says no
    let warm = ready()?;
    black_box(warm.call(case, 0, &limits)?);
    let proof = |plan: &Plan, answer: &Answer| json!({ "format": FORMAT, "model": case.model.to_json(), "question": case.question, "plan": plan, "answer": answer });
    // The check needs an answer and what was counted, which this makes once.
    let complete = match warm.plan() {
        None => None,
        Some(plan) => {
            let (answer, counts) = warm.counted(case, &limits)?;
            Some((Plan { observed: counts, ..plan.clone() }, answer))
        }
    };
    drop(warm);
    let mut times = Times::default();
    let mut last = None;
    for k in 0..SAMPLES {
        drop(last.take());
        let (plan, now) = nanoseconds(ready)?;
        times.plan.push(plan);
        if let Some((plan, answer)) = &complete {
            let (write, proof) = nanoseconds(|| Ok(proof(plan, answer)))?;
            let (verify, verdict) = nanoseconds(|| Ok(replay(&proof)))?;
            times.write.push(write);
            times.verify.push(verify);
            record.checked = Some(match verdict {
                Verdict::Accepted(_) => "accepted".into(),
                Verdict::Rejected(why) => format!("rejected: {why}"),
                Verdict::Unsupported(why) => format!("not checked: {why}"),
            });
        }
        times.first.push(nanoseconds(|| now.call(case, k, &limits))?.0);
        last = Some(now);
    }
    // A check that says no early takes little time, and that is not the time of a check.
    if record.checked.as_ref().is_some_and(|c| c != "accepted") {
        times.verify.clear();
        record.left_out.push("verify: the plan was not accepted".into());
    }
    let now = last.expect("there are samples");
    let mut middle = times.first.clone();
    middle.sort();
    let expected = Duration::from_nanos(middle[SAMPLES / 2]) * (SAMPLES * CALLS) as u32;
    if start.elapsed() + expected > ENOUGH {
        record.left_out.push(format!("hundred: {SAMPLES} samples of {CALLS} calls would take about {} s", expected.as_secs()));
    } else {
        for _ in 0..SAMPLES {
            let calls = || (0..CALLS).try_for_each(|k| now.call(black_box(case), k, &limits).map(|out| drop(black_box(out))));
            times.hundred.push(nanoseconds(calls)?.0);
        }
    }
    record.times = Some(times);
    Ok(())
}

fn count(case: &Case, path: &str, hand: Option<&Hand>, record: &mut Record, proof: &mut Option<Value>) -> Outcome<()> {
    let limits = Limits::default();
    record.start_kib = peak_memory();
    let rules = rules(path)?;
    let ready = prepare(case, rules.as_ref(), path, hand, &limits)?;
    drop(ready.call(case, 0, &limits)?);
    record.peak_kib = peak_memory();
    record.estimate = ready.estimate(case);
    let (answer, counts) = ready.counted(case, &limits)?;
    record.counted_calls = counts.as_ref().map(|_| case.points.len().max(1) as u64);
    record.counts = counts;
    if let Some(plan) = ready.plan() {
        let (names, some, all) = kept(plan, &case.model);
        (record.kept, record.kept_count, record.all_count) = (Some(names), Some(some as u64), Some(all as u64));
    }
    if path == "plan" {
        let made = prove(&case.model, &case.question, &Rules::all(), &limits, &case.points)?;
        if made["answer"] != json!(answer) {
            return refuse(Code::Malformed, "two runs of the same plan gave different answers");
        }
        *proof = Some(made);
    }
    record.answer = Some(answer);
    Ok(())
}

/// The most memory this process has had, in KiB, where Linux says so.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()
}

// ------------------------------------------------------------------ all processes

/// Write the manifest of a full run to a file.
pub fn write_manifest(path: &Path) -> Outcome<()> {
    Ok(std::fs::write(path, pretty(&manifest(&fixtures::specs(false), STATE)?))?)
}

/// Compare the manifest of a run with the one that is checked in, or for a pilot with what a pilot
/// has to do. So nobody can change the proofs and the manifest of a run together. Says what it is.
pub fn known(found: &Value) -> Outcome<&'static str> {
    let pilot = found["state"] == "pilot";
    let want = if pilot { manifest(&fixtures::specs(true), "pilot")? } else { serde_json::from_str(include_str!("manifest.json"))? };
    if *found != want {
        return refuse(Code::Malformed, "the manifest of this run is not the one that this program was made with");
    }
    Ok(if pilot { "a pilot, with only the smallest sizes and none of the seeds that are kept back" } else { "a full run, by the manifest that is checked in" })
}

/// The questions and conditions of the decision table in `docs/compiling-exactly.md`.
const DECISIONS: [(&str, &str); 6] = [
    ("Is it correct?", "All feasible exact comparisons agree, all accepted traces replay, all invalid mutations are rejected. Any mismatch blocks promotion of the affected path."),
    ("Is it automatic?", "Changing only the question changes the retained dependencies in product, hierarchy and branched network cases. Disabling the relevant rule restores the omitted work on small cases. Show traces for both questions."),
    ("Does finite execution scale?", "At 1,024 inputs no full product is constructed. Product retains only requested leaves for evaluation. Tree root uses at most eight entries per local binary factor and linear total gate evaluations. Count input storage and planning separately."),
    ("Does repetition help?", "At 1,024 steps at most 21 kernel compositions. Report actual time and bit growth even if powering loses to the vector baseline."),
    ("Does network simplification help?", "On the planted stable branch at width 64 reduce executed rational multiplications by at least half on every confirmation seed. Report mixed, ambiguous and fitted results independently."),
    ("Is it worth using?", "Per family, claim practical speed benefit only if median total time including planning and checking is lower at one or 100 uses than the best feasible general baseline on both confirmation seeds. Show hand-specialized costs alongside."),
];

/// How the conditions are read where they leave something open. Fixed together with them.
const READINGS: [&str; 16] = [
    "Correct: each answer is compared with the one by hand, or without one with the network as given. A case with nothing to compare with, a plan that is refused, stopped or not checked, or a missing record makes this `incomplete` and not a pass. Wrong proofs are not in a run; `check` and the tests try them.",
    "Automatic: for each model, every question must keep another set of nodes or units. Without `drop_unused`, or `slice_outputs` for a network, every question about a part must keep more. The runs without a rule are at widths up to 8, and up to 16 for networks, or 64 for `narrow`.",
    "Kept: a table that is read in a run. For networks a unit that is not left out, also if it became part of the next layer.",
    "Scale: `linear total gate evaluations` at the root is 2 width - 1 tables read, each once, and at most 16 multiplications for each unit of width. No table made on the way has more than 8 numbers. For a product the plan reads 1 or 2 tables. The numbers in the model and the time to plan are listed on their own.",
    "Repetition: compositions of the step with itself or with a power, in the variant `plain` on all five seeds. The other variants are listed.",
    "Network: multiplications that were counted over all 8 points, against the smaller of `as given` and `sliced`, for each of the three questions. Both leave out weights and inputs that are 0.",
    "General ways are eager, interpret, diagram, as given and sliced. `sliced` leaves out what the question does not reach and knows nothing about the box. The hand-written ways know how the case was made and are only shown.",
    "Total: for the plan, planning, writing the proof and checking it, once, and then one or 100 uses. For the others, getting ready and the uses. A sample adds up parts that were timed one after the other, and the median is over seven samples.",
    "One use of a network is one point. The check goes through all 8 points.",
    "Worth using: the plan must have the lower total at the same number of uses on seed 4 and on seed 5, for a given family, variant, width and question. A family is `yes` only if this holds for all its questions, and `in part` if for some.",
    "A general way that was stopped or broke has no time. Then the plan is `not shown` to be faster, whatever else it beats. The same if 100 uses of it were too slow to measure and 100 times its fastest use is below the plan. A way that says no before it starts is not feasible and is not compared.",
    "A `yes` compares whole programs. It speaks for a rule only if the counts show that a rule saved work there. `sliced` is run by the code that runs a plan, so for networks the two differ only in the work that is left. The general ways for finite models have code of their own, so for a case where nothing can be left out a `yes` is about that code.",
    "If no general way can do a case, there is no claim about speed for it.",
    "Limits: 60 seconds and 512 MiB of addresses for each process. A process does one path of one case: getting ready and one use eight times, and 100 uses seven times if all of it is expected to take less than 30 seconds.",
    "Results on seeds 1 to 3 are shown but decide nothing about speed or networks. Seeds 4 and 5 were not planned, run or timed before this file was fixed. Their models were only built, for the sums below.",
    "`fitted` and the variants `narrow`, `ambiguous`, `varying` and family `dense` are there to show where little or nothing can be saved. A loss there is a result and not a fault.",
];

/// What was seen or changed before this was fixed, beyond the smallest sizes on seeds 1 to 3.
const BEFORE: [&str; 4] = [
    "Large sizes were tried with seed 100, which no run has, to see if they fit the limits. The tests of single parts also use large models of their own. After that the cut-off for 100 uses went from 50 to 30 seconds, as the diagram came close to the time limit. The changes below were made after that too. Each makes it harder for a plan to pass, and none makes it easier.",
    "The ways `sliced` and `whole numbers` were added after the first pilots, as the baselines before were not the strongest simple ones. In a pilot a plan was faster than the network as given with no work saved, only because its code is faster, so `sliced` now runs with the same code.",
    "A general way that was stopped now stands in the way of a claim about speed. Before, it was left out of the comparison.",
    "The condition for networks is now against the smaller of two baselines and not only the network as given.",
];

/// What a run is going to do, and by what it is judged. This is fixed before the seeds that were
/// kept back are used.
fn manifest(specs: &[Spec], state: &str) -> Outcome<Value> {
    let (mut cases, mut runs) = (vec![], serde_json::Map::new());
    for spec in specs {
        let case = fixtures::case(&spec.id()).expect("it is one of the cases");
        cases.push(Expected::of(&case)?);
        runs.insert(spec.id(), json!(paths(spec)));
    }
    Ok(json!({
        "format": "compile_exactly_run/1",
        "state": state,
        "seeds": { "pilot": fixtures::PILOT, "confirm": fixtures::CONFIRM },
        "rules": Rule::ALL,
        "limits": { "seconds": SECONDS, "memory_kib": MEMORY, "one_question": Limits::default() },
        "samples": SAMPLES,
        "calls": CALLS,
        "metrics": {
            "times": "nanoseconds in a release build, one thread, one process at a time: plan, write, verify, first, hundred",
            "total": "plan + write + verify + first or hundred for a plan, and plan + first or hundred for any other path; medians over the samples",
            "counts": "additions, multiplications, compositions, nodes, largest table, most numbers at once, longest top and bottom in bits, counted in another process",
            "memory": "VmHWM of a new process after one run",
        },
        "criteria": {
            "product_leaves_kept": "as many as are asked for",
            "root_largest_table": 8,
            "root_gates": "2 width - 1 tables of the model are read",
            "root_multiplications_per_gate": 16,
            "compositions_at_1024_steps": 21,
            "network_multiplications_at_most": "1/2",
            "network_case": "network/stable/w64",
            "network_against": [AS_GIVEN, SLICED],
            "faster": "a lower median total than every general baseline, at 1 or at 100 uses, on both seeds that were kept back",
            "general_baselines": GENERAL,
        },
        "decisions": DECISIONS.iter().map(|(question, pass)| json!({ "question": question, "pass": pass })).collect::<Vec<_>>(),
        "readings": READINGS,
        "before": BEFORE,
        "cases": cases,
        "runs": runs,
    }))
}

/// One line for each case, so that a change is easy to see.
fn pretty(manifest: &Value) -> String {
    let mut parts = vec![];
    for (name, value) in manifest.as_object().expect("it is an object") {
        let inside = match value {
            Value::Array(all) if ["cases", "decisions", "readings", "before"].contains(&name.as_str()) => format!("[\n    {}\n  ]", all.iter().map(Value::to_string).collect::<Vec<_>>().join(",\n    ")),
            Value::Object(all) if name == "runs" => format!("{{\n    {}\n  }}", all.iter().map(|(k, v)| format!("{}: {v}", json!(k))).collect::<Vec<_>>().join(",\n    ")),
            other => other.to_string(),
        };
        parts.push(format!("  {}: {inside}", json!(name)));
    }
    format!("{{\n{}\n}}\n", parts.join(",\n"))
}

/// What the program was made from, so that the sums say which version made a run.
const SOURCES: [(&str, &str); 11] = [
    ("adversarial.rs", include_str!("adversarial.rs")),
    ("bench.rs", include_str!("bench.rs")),
    ("expr.rs", include_str!("../../../iprob-compiler/src/expr.rs")),
    ("finite.rs", include_str!("../../../iprob-compiler/src/finite.rs")),
    ("fixtures.rs", include_str!("../../../iprob-compiler/src/fixtures.rs")),
    ("main.rs", include_str!("main.rs")),
    ("neural.rs", include_str!("../../../iprob-compiler/src/neural.rs")),
    ("plan.rs", include_str!("../../../iprob-compiler/src/plan.rs")),
    ("repeat.rs", include_str!("../../../iprob-compiler/src/repeat.rs")),
    ("stronger.rs", include_str!("stronger.rs")),
    ("verify.rs", include_str!("../../../iprob-compiler/src/verify.rs")),
];

fn said(program: &str, words: &[&str]) -> Option<String> {
    let out = Command::new(program).args(words).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The machine, the tools and the version. `null` for what cannot be found out.
fn machine() -> Outcome<Value> {
    let read = |path: &str, name: &str| {
        let text = std::fs::read_to_string(path).ok()?;
        let line = text.lines().find(|l| l.starts_with(name))?;
        line.split_once(':').map(|(_, value)| value.trim().to_string())
    };
    let sums = SOURCES.iter().map(|(name, text)| Ok((name.to_string(), json!(sha256(text)?)))).collect::<Outcome<serde_json::Map<_, _>>>()?;
    Ok(json!({
        "cpu": read("/proc/cpuinfo", "model name"),
        "threads_of_the_machine": std::thread::available_parallelism().ok().map(usize::from),
        "threads_used": 1,
        "memory": read("/proc/meminfo", "MemTotal"),
        "memory_free_at_the_start": read("/proc/meminfo", "MemAvailable"),
        "system": said("uname", &["-sr"]),
        "toolchain": said("rustc", &["-V"]),
        "release_build": !cfg!(debug_assertions),
        "revision": said("git", &["rev-parse", "HEAD"]),
        "sources": sums,
    }))
}

fn load() -> Option<f64> {
    std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok()
}

/// One process with its limits. Gives what it printed, or how it ended.
pub fn process(directory: &Path, id: &str, path: &str) -> Outcome<Result<String, (Status, String)>> {
    let (out, err) = (directory.join("working.out"), directory.join("working.err"));
    let limited = format!("ulimit -c 0 && ulimit -v {MEMORY} && exec \"$0\" \"$@\"");
    let mut child = Command::new("sh")
        .args(["-c", &limited])
        .arg(std::env::current_exe()?)
        .args(["measure", id, path])
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .spawn()?;
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() > Duration::from_secs(SECONDS) {
            child.kill()?;
            child.wait()?;
            return Ok(Err((Status::TimedOut, format!("stopped after {SECONDS} s"))));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    if !status.success() {
        let why = String::from_utf8_lossy(&std::fs::read(&err)?).trim().to_string();
        return Ok(Err((Status::Failed, format!("{status}: {why}"))));
    }
    Ok(Ok(std::fs::read_to_string(&out)?))
}

/// Both processes for one path. The proof is given back as text.
fn both(directory: &Path, case: &Case, path: &str) -> Outcome<(Record, Option<String>)> {
    let ended = |(status, why)| {
        let refusal = Some(Refusal { code: Code::Unsupported, why });
        (Record { status, refusal, load: load(), ..blank(case, path) }, None)
    };
    let mut record: Record = match process(directory, &case.id, path)? {
        Ok(text) => serde_json::from_str(&text)?,
        Err(end) => return Ok(ended(end)),
    };
    record.load = load();
    if record.status != Status::Ok {
        return Ok((record, None));
    }
    let text = match process(directory, &case.id, &format!("{path}{COUNTED}"))? {
        Ok(text) => text,
        Err(end) => return Ok(ended(end)),
    };
    let mut lines = text.lines();
    let counted: Record = serde_json::from_str(lines.next().unwrap_or_default())?;
    if counted.status != Status::Ok {
        return Ok((Record { load: record.load, ..counted }, None));
    }
    let Record { times, left_out, checked, load, .. } = record;
    Ok((Record { times, left_out, checked, load, ..counted }, lines.next().map(str::to_string)))
}

/// Compare each answer with one that the planner had nothing to do with: that by hand if there
/// is one, or else that of the strongest baseline that has one.
fn compare(records: &mut [Record]) {
    let order = ["by hand", AS_GIVEN, SLICED, DIAGRAM, INTERPRET, EAGER];
    let found = order.iter().find_map(|p| records.iter().find(|r| r.path == *p && r.answer.is_some()));
    let Some((name, right)) = found.map(|r| (r.path.clone(), r.answer.clone())) else { return };
    let right = right.expect("it was looked for");
    for record in records.iter_mut().filter(|r| r.path != name) {
        if let Some(why) = record.answer.as_ref().map(|a| right.differs(a)) {
            record.compared_with = Some(name.clone());
            if let Some(why) = why {
                record.status = Status::Wrong;
                record.refusal = Some(Refusal { code: Code::Malformed, why: format!("not what `{name}` gives: {why}") });
            }
        }
    }
}

/// Longer answers than this are only in the proofs.
const LONG: usize = 2_000;

/// Write `manifest.json`, `machine.json`, `records.jsonl`, `proofs/<id with _ for />.json` and
/// `hashes.txt` to a new directory, or go on with one that is not finished. With `pilot`, only the
/// smallest sizes, and none of the seeds that are kept back.
pub fn run(directory: &Path, pilot: bool) -> Outcome<()> {
    let specs = fixtures::specs(pilot);
    if pilot && specs.iter().any(|s| s.split() == "confirm") {
        return refuse(Code::Malformed, "a pilot must not use the seeds that are kept back");
    }
    let began = Instant::now();
    let most = std::env::var("COMPILE_EXACTLY_SECONDS").ok().and_then(|s| s.parse().ok()).map_or(Duration::MAX, Duration::from_secs);
    let planned = manifest(&specs, if pilot { "pilot" } else { STATE })?;
    if !pilot && planned != serde_json::from_str::<Value>(include_str!("manifest.json"))? {
        return refuse(Code::Malformed, "the cases, limits or criteria are not those of the `manifest.json` that this program was made with");
    }
    let place = |name: &str| directory.join(name);
    if place("hashes.txt").exists() {
        return refuse(Code::Malformed, "this run is finished; give a new directory");
    }
    if place("manifest.json").exists() {
        let old: Value = serde_json::from_str(&std::fs::read_to_string(place("manifest.json"))?)?;
        let made: Value = serde_json::from_str(&std::fs::read_to_string(place("machine.json"))?)?;
        if old != planned || made["sources"] != machine()?["sources"] {
            return refuse(Code::Malformed, "that directory has a run of another version of this program");
        }
    } else {
        std::fs::create_dir_all(directory)?;
        if std::fs::read_dir(directory)?.next().is_some() {
            return refuse(Code::Malformed, "that directory is not empty");
        }
        std::fs::create_dir(place("proofs"))?;
        std::fs::write(place("machine.json"), format!("{:#}\n", machine()?))?;
        std::fs::write(place("manifest.json"), pretty(&planned))?;
    }
    // All records of a case are written at once. A line that is cut off belongs to a case that
    // has to be done again.
    let mut done: BTreeSet<String> = BTreeSet::new();
    let old = std::fs::read_to_string(place("records.jsonl")).unwrap_or_default();
    let mut whole: Vec<(String, &str)> = vec![];
    for line in old.lines() {
        if let Ok(record) = serde_json::from_str::<Record>(line) {
            whole.push((record.id, line));
        }
    }
    let mut kept = String::new();
    for spec in &specs {
        let lines: Vec<&str> = whole.iter().filter(|(id, _)| *id == spec.id()).map(|(_, line)| *line).collect();
        if lines.len() == paths(spec).len() {
            done.insert(spec.id());
            lines.iter().for_each(|line| kept.push_str(&format!("{line}\n")));
        }
    }
    std::fs::write(place("records.jsonl"), kept)?;
    let mut out = OpenOptions::new().append(true).open(place("records.jsonl"))?;

    for spec in specs.iter().filter(|s| !done.contains(&s.id())) {
        if began.elapsed() > most {
            println!("stopped before {}; run the same again to go on", spec.id());
            return Ok(());
        }
        let case = fixtures::case(&spec.id()).expect("it is one of the cases");
        let mut records = vec![];
        for path in paths(spec) {
            let (mut record, proof) = both(directory, &case, &path)?;
            if let Some(proof) = proof {
                let name = format!("proofs/{}", file(&case.id));
                std::fs::write(place(&name), proof)?;
                record.proof = Some(name);
            }
            records.push(record);
        }
        compare(&mut records);
        let mut lines = String::new();
        for mut record in records {
            if let Some(answer) = record.answer.as_ref().map(|a| json!(a).to_string()) {
                record.answer_sum = Some(sha256(&answer)?);
                if answer.len() > LONG {
                    record.answer = None;
                }
            }
            if record.status != Status::Ok {
                let why = record.refusal.as_ref().map_or("", |r| &r.why);
                println!("{}: {}: {}: {why}", record.id, record.path, text(&record.status));
            }
            lines.push_str(&format!("{}\n", json!(record)));
        }
        out.write_all(lines.as_bytes())?;
    }
    drop(out);
    ["working.out", "working.err"].iter().for_each(|name| drop(std::fs::remove_file(place(name))));
    let mut names: Vec<String> = ["machine.json", "manifest.json", "records.jsonl"].map(String::from).into();
    let mut proofs: Vec<String> = std::fs::read_dir(place("proofs"))?.map(|f| Ok(format!("proofs/{}", f?.file_name().to_string_lossy()))).collect::<Outcome<_>>()?;
    proofs.sort();
    names.extend(proofs);
    let sums = Command::new("sha256sum").args(&names).current_dir(directory).output()?;
    if !sums.status.success() {
        return refuse(Code::Unsupported, "`sha256sum` did not work");
    }
    std::fs::write(place("hashes.txt"), sums.stdout)?;
    println!("{} cases are done, and written to {}", specs.len(), directory.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sum_that_is_known() {
        assert_eq!(sha256("abc").unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    /// The manifest that is checked in has the cases that a run would do. A run compares all of
    /// it. Here the sums are only worked out for a few.
    #[test]
    fn the_manifest_is_that_of_the_cases() {
        let written: Value = serde_json::from_str(include_str!("manifest.json")).unwrap();
        let specs = fixtures::specs(false);
        let runs: serde_json::Map<String, Value> = specs.iter().map(|s| (s.id(), json!(paths(s)))).collect();
        assert_eq!(written["runs"], Value::Object(runs));
        let cases = Vec::<Expected>::deserialize(&written["cases"]).unwrap();
        assert_eq!(cases.iter().map(|c| c.id.clone()).collect::<Vec<_>>(), fixtures::ids());
        for spec in specs.iter().filter(|s| s.width <= 4 && s.seed <= 1) {
            let want = Expected::of(&fixtures::case(&spec.id()).unwrap()).unwrap();
            assert!(cases.contains(&want), "{}", want.id);
        }
    }

    #[test]
    fn numbers_as_ranges() {
        assert_eq!(ranges(&[0, 1, 2, 5, 7, 8]), "0-2,5,7-8");
        assert_eq!(ranges(&[]), "");
    }

    /// Every path that can do a case gives the same answer as the way it is compared with, and
    /// a wrong one is found.
    #[test]
    fn small_cases_agree_on_all_paths() {
        let limits = Limits::default();
        for case in fixtures::small() {
            let spec = fixtures::specs(true).into_iter().find(|s| s.id() == case.id).unwrap();
            let hands = by_hand(&case.id).unwrap();
            let mut records = vec![];
            for path in paths(&spec) {
                let hand = hands.iter().find(|h| h.0 == path).map(|h| &h.1);
                match prepare(&case, rules(&path).unwrap().as_ref(), &path, hand, &limits) {
                    Ok(ready) => {
                        let answer = Some(ready.counted(&case, &limits).unwrap().0);
                        records.push(Record { answer, status: Status::Ok, ..blank(&case, &path) });
                    }
                    Err(why) => assert_eq!(why.code, Code::Unsupported, "{} {path}: {why}", case.id),
                }
            }
            compare(&mut records);
            assert!(records.iter().all(|r| r.status == Status::Ok), "{}", case.id);
            if records.len() < 2 {
                continue;
            }
            let last = records.len() - 1;
            match records[last].answer.as_mut().unwrap() {
                Answer::Table { rows, .. } => rows[0][0].0 += iprob::rat_one(),
                Answer::Points { values, .. } => values[0][0].0 += iprob::rat_one(),
            }
            compare(&mut records);
            assert!(records.iter().any(|r| r.status == Status::Wrong), "{}", case.id);
        }
    }
}
