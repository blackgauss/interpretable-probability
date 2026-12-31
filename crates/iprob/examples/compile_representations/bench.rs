//! Runs: every case in every way, each time in a new process, one after the other.
//!
//! A run writes to a new directory:
//!
//! | file | what |
//! |---|---|
//! | `manifest.json` | what was fixed before |
//! | `machine.json` | tools, revision, changes since, sums of [`SOURCES`] and how to do one thing again |
//! | `records.jsonl` | one [`Line`] for each process, also for those that broke or were stopped |
//! | `proofs/` | the certificates of `on` and `off`, as they were checked |
//! | `hashes.txt` | at the end, the sums of all other files, in the format of `sha256sum` |
//!
//! Without `hashes.txt` a run is not finished. The same command goes on with it from the first case that
//! is not written yet, if the program is the same. A run that is finished is never written to.
//!
//! **Rounds.** Round 0 counts memory, compares and keeps the certificate. The sizes that are `timed` in the manifest then have
//! rounds 1 to 7, where nothing counts. In a round each way has one process, and each round starts with
//! the next way, so that what is slow for a while hits all of them. A way that says no, breaks or is stopped
//! is not tried again for that case.
//!
//! **Ways.**
//!
//! | way | what | proof |
//! |---|---|---|
//! | `on`, `off`, `auto` | the compiler with maps, without, or as it likes | made and checked |
//! | `maps, whole` | the maps of the compiler, and the direct evaluator `whole` on the smaller tables. So it differs from `whole` only in the maps | the maps are checked, the sums are not |
//! | those of [`Direct`] | see there. `enumerate` is only for tiny models, and `residues` knows more than it was given | none |
//! | `read` | writes the model as text and reads it back, with all checks of an input | |
//! | `eager`, `endless`, `silent`, `hungry` | the four that have to be stopped: see [`stopped`] | |
//!
//! With ` x100` after its name a way answers 100 times, each time with new laws for all draws. What does not
//! depend on the laws is done once, and what is made once by a direct way may be kept too. Making the new laws is not timed. For
//! the compiler one certificate is made and checked, for the laws of the model. The plan and the maps are then the same,
//! and the other 99 answers and this one have no proof of their own.
//!
//! **Times** are those of the stages of [`Work`]. The total of a way is all of them but `generate`, `parse` and `oracle`.
//!
//! Owner: D.

use crate::cases::{laws, listed, manifest, with_laws, Case, Direct, Given};
use crate::compile::{candidate, compile, declined, Certificate, Choice, Mode};
use crate::expr::Expr;
use crate::finite;
use crate::plan::{log2_up, refuse, Answer, Code, Counts as Operations, Outcome, Plan, Rules, Size};
use crate::record::{Order, Program};
use crate::runner::{sha256, Status};
use crate::verify::Verdict;
use crate::work::{Caps, Counts, Heap, Stage, Work};
use iprob::Rational;
use iprob_symmetry::quotient::sum_rows;
use iprob_symmetry::Partition;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// One line of `records.jsonl`: one process. What was not measured is `null`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    pub id: String,
    pub way: String,
    pub round: u64,
    pub status: Status,
    /// Why it said no, stopped, or was not tried.
    pub why: Option<String>,
    /// How many answers it gave.
    pub uses: u64,
    /// Whether the smaller model was used, and why there was none if somebody looked for one.
    pub reduced: Option<bool>,
    pub declined: Option<String>,
    /// What the planner expected.
    pub choice: Option<Choice>,
    /// The operations of the first answer. A direct way counts what it does itself, `compose` only the steps.
    pub operations: Option<Operations>,
    /// The most blocks and the most points of any wire of the model as given, or of the count of a sum.
    pub widest: Option<(usize, usize)>,
    /// `log2` of the number of points of all draws together, rounded up.
    pub joint_bits: Option<u64>,
    /// `accepted`, `rejected: ..` or `not checked: ..`. Never empty for a certificate that was made.
    pub checked: Option<String>,
    pub certificate_bytes: Option<u64>,
    /// Left out if it is long.
    pub answer: Option<Answer>,
    /// The `sha256` of all answers, and the way that it was compared with.
    pub answer_sum: Option<String>,
    pub compared_with: Option<String>,
    /// The `sha256` of the text of the model, from the way `read`.
    pub model_sum: Option<String>,
    pub stages: BTreeMap<Stage, Counts>,
    /// Seen from outside: the most memory in KiB, and the time in nanoseconds of the whole process. Also there if it was stopped.
    pub outside: Option<Outside>,
    /// How busy the machine was over the last minute.
    pub load: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outside {
    pub peak_kib: Option<u64>,
    pub cpu_ns: Option<u64>,
    pub wall_ns: u64,
}

const CALLS: u64 = 100;
const HUNDRED: &str = " x100";
/// Longer answers are only in the certificates.
const LONG: usize = 1_000;

// ------------------------------------------------------------------ one process

/// One case in one mode, all stages in this process. Gives the certificate as text too.
pub fn one(id: &str, mode: Mode) -> Outcome<(Line, Option<String>)> {
    measured(id, match mode {
        Mode::On => "on",
        Mode::Off => "off",
        Mode::Auto { .. } => "auto",
    }, true)
}

/// One case in one way. That the way says no is a result, and is in the line. `watched` counts every allocation, which takes time.
fn measured(id: &str, way: &str, watched: bool) -> Outcome<(Line, Option<String>)> {
    let case = Case::read(id)?;
    case.allowed()?;
    if watched {
        Heap::watch();
    }
    let mut work = Work::new(Caps::default());
    let (name, uses) = way.strip_suffix(HUNDRED).map_or((way, 1), |name| (name, CALLS));
    let mut line = Line { id: id.into(), way: way.into(), uses, status: Status::Ok, ..Line::default() };
    let text = match steps(&case, name, uses, &mut work, &mut line) {
        Ok(text) => text,
        Err(why) => {
            (line.status, line.why) = (Status::Refused, Some(why.to_string()));
            None
        }
    };
    line.stages = work.stages;
    Ok((line, text))
}

fn steps(case: &Case, way: &str, uses: u64, work: &mut Work, line: &mut Line) -> Outcome<Option<String>> {
    let given = work.stage(Stage::Generate, |_| case.make())?;
    let first = laws(&given.program);
    let sizes: Vec<usize> = first.iter().map(Vec::len).collect();
    line.joint_bits = Some(log2_up(&Size::product(sizes.iter().copied())));
    let mode = match way {
        "on" => Mode::On,
        "off" => Mode::Off,
        "auto" => Mode::Auto { uses },
        "read" => return read(&given, work, line).map(|()| None),
        "eager" | "endless" | "silent" | "hungry" => return stopped(way, &given, work).map(|()| None),
        _ => {
            let direct = direct(way, case, &given, work, line)?;
            let stage = if way == "enumerate" { Stage::Oracle } else { Stage::Execute };
            if stage == Stage::Oracle {
                work.caps = Caps::tiny();
            }
            answers(case, uses, stage, first, work, line, |laws, operations, work| direct.run(&laws, operations, work))?;
            return Ok(None);
        }
    };
    let done = compile(&given.program, &given.question, mode, work)?;
    line.reduced = Some(done.choice.take_reduced);
    line.declined = declined(&done).map(|why| why.to_string());
    line.widest = done.candidate.as_ref().and_then(|c| c.as_ref().ok()).map(|c| c.maps.widest());
    line.operations = Some(done.observed.clone());
    let reduced = done.choice.take_reduced;
    line.choice = Some(done.choice);
    // the check gets nothing but texts
    let (program, question) = (given.program.text(), json!(given.question));
    let again = (uses > 1).then(|| given.clone());
    drop(given);
    let (text, verdict) = match done.certificate {
        Certificate::Plain(text) => {
            let verdict = work.stage(Stage::Check, |_| plainly(&text, &program, &question))?;
            (text, verdict)
        }
        Certificate::Reduced(record) => {
            let text = work.stage(Stage::Write, |work| record.text(work))?;
            drop(record);
            let verdict = work.stage(Stage::Check, |_| Ok(crate::recheck::about(&text, &program, &question)))?;
            (text, verdict)
        }
    };
    line.certificate_bytes = Some(text.len() as u64);
    line.checked = Some(match verdict {
        Verdict::Accepted(_) => "accepted".into(),
        Verdict::Unsupported(why) => format!("not checked: {why}"),
        Verdict::Rejected(why) => {
            line.status = Status::Wrong;
            format!("rejected: {why}")
        }
    });
    let Some(given) = again else {
        said(line, &done.answer, json!(done.answer).to_string())?;
        return Ok(Some(text));
    };
    // `compile` keeps neither the plan nor the maps for later, so they are made again here, outside of the clock.
    let limits = work.caps.plan.clone();
    let kept = work.stage(Stage::Oracle, |work| {
        let (small, maps) = if reduced { shared(&given, work).map(|(e, m, _)| (e, Some(m)))? } else { (given.program.expr()?.clone(), None) };
        let plan = finite::compile(&small, &given.question, &Rules::all(), &limits)?.0;
        Ok((small, maps, plan))
    })?;
    let (small, maps, plan): (Expr, Option<Vec<Partition>>, Plan) = kept;
    answers(case, uses, Stage::Execute, first, work, line, |laws, _, _| {
        let small = with_laws(&small, &mut blocks(laws, maps.as_deref())?.into_iter())?;
        finite::ready(&small, &plan, &limits)?.run(&mut ())
    })?;
    Ok(Some(text))
}

/// Check a proof of the old planner, if it is about this model and this question. The model in it has to be the same text, letter
/// by letter, so it does not have to be in memory twice as JSON values.
fn plainly(text: &str, program: &str, question: &Value) -> Outcome<Verdict> {
    let model = program.strip_prefix(r#"{"expr":"#).map(|rest| format!(r#""model":{{"finite":{rest}"#));
    if model.is_none_or(|model| !text.contains(&model)) || !text.ends_with(&format!(r#""question":{question}}}"#)) {
        return Ok(Verdict::Rejected("the proof is about something else".into()));
    }
    Ok(crate::verify::replay(&serde_json::from_str::<Value>(text)?))
}

/// The smaller model of the compiler, the map of each of its draws, and the widest wire.
fn shared(given: &Given, work: &mut Work) -> Outcome<(Expr, Vec<Partition>, (usize, usize))> {
    match &given.program {
        Program::Expr(expr) => {
            let found = candidate(expr, &given.question, work)?;
            let flat = expr.flat();
            let maps = flat.nodes.iter().filter(|n| n.from.is_empty()).map(|n| match n.to[..] {
                [w] => Ok(found.maps.of[w].clone()),
                _ => refuse(Code::Unsupported, "a draw with several outputs"),
            });
            Ok((found.reduced, maps.collect::<Outcome<_>>()?, found.maps.widest()))
        }
        Program::Sum(sum) => {
            let (classes, small) = crate::structural::classes(sum, &given.question, Order::Balanced, work)?;
            let maps = sum.draws.iter().map(|law| Partition::by(law.len(), |v| classes.ids()[v])).collect();
            Ok((small, maps, (classes.blocks(), classes.points())))
        }
    }
}

/// Add up each law within the blocks of its draw.
fn blocks(laws: Vec<Vec<Rational>>, maps: Option<&[Partition]>) -> Outcome<Vec<Vec<Rational>>> {
    let Some(maps) = maps else { return Ok(laws) };
    let one = |(law, map): (Vec<Rational>, &Partition)| Ok(sum_rows(&law.into_iter().map(|p| vec![p]).collect::<Vec<_>>(), map)?.concat());
    laws.into_iter().zip(maps).map(one).collect()
}

/// Everything that a direct way does once. For `maps, whole` that is finding the maps too.
fn direct(way: &str, case: &Case, given: &Given, work: &mut Work, line: &mut Line) -> Outcome<Direct> {
    if way != "maps, whole" {
        // what this one knows is given to it, so finding it is not timed
        let hidden = if way == "residues" { work.stage(Stage::Generate, |_| case.hidden())? } else { vec![] };
        return work.stage(Stage::Plan, |_| Direct::new(way, case, &given.program, &given.question, &hidden));
    }
    let (small, maps, widest) = work.stage(Stage::Discover, |work| shared(given, work))?;
    line.widest = Some(widest);
    work.stage(Stage::Plan, |_| Direct::on_blocks(&small, maps, &given.question))
}

/// Answer once with the laws of the model, or many times with new ones.
fn answers(case: &Case, uses: u64, stage: Stage, first: Vec<Vec<Rational>>, work: &mut Work, line: &mut Line, one: impl Fn(Vec<Vec<Rational>>, &mut Operations, &mut Work) -> Outcome<Answer>) -> Outcome<()> {
    let sizes: Vec<usize> = first.iter().map(Vec::len).collect();
    let mut texts = String::new();
    let mut first = Some(first).filter(|_| uses == 1);
    let mut last = None;
    for k in 0..uses {
        let laws = match first.take() {
            Some(laws) => laws,
            None => work.stage(Stage::Generate, |_| case.others(k, &sizes))?,
        };
        let mut operations = Operations::default();
        let answer = work.stage(stage, |work| one(laws, &mut operations, work))?;
        if line.operations.is_none() {
            line.operations = Some(operations);
        }
        texts.push_str(&json!(answer).to_string());
        last = Some(answer);
    }
    said(line, &last.expect("there is a use"), texts)
}

fn said(line: &mut Line, answer: &Answer, all: String) -> Outcome<()> {
    line.answer_sum = Some(sha256(&all)?);
    line.answer = Some(answer.clone()).filter(|_| all.len() <= LONG);
    Ok(())
}

/// Write the model as text and read it back, as somebody does who only gets the text.
fn read(given: &Given, work: &mut Work, line: &mut Line) -> Outcome<()> {
    let text = work.stage(Stage::Write, |_| Ok(given.program.text()))?;
    let back = work.stage(Stage::Parse, |_| Program::read(&text))?;
    if back != given.program {
        line.status = Status::Wrong;
        line.why = Some("the text is that of another model".into());
    }
    line.model_sum = Some(sha256(&text)?);
    Ok(())
}

/// Four attempts that have to be stopped.
///
/// - `eager` asks for the points of the whole model, as the oracle does, and then for one table over all draws. Both are refused before
///   anything is made.
/// - `endless` goes through the points of the whole model with one point in memory, and says what it reads. The limit of the numbers stops it.
/// - `silent` does the same and tells nobody, so only the clock outside can stop it.
/// - `hungry` takes memory and tells nobody, so only the limit of the process can stop it.
fn stopped(way: &str, given: &Given, work: &mut Work) -> Outcome<()> {
    let expr = given.program.expr()?;
    let sizes: Vec<usize> = laws(&given.program).iter().map(Vec::len).collect();
    let mut at = vec![0usize; sizes.len()];
    let mut next = || {
        for (v, n) in at.iter_mut().zip(&sizes).rev() {
            *v = (*v + 1) % n;
            if *v > 0 {
                return;
            }
        }
    };
    match way {
        "eager" => {
            let Err(first) = crate::oracle(expr, &given.question, work) else { return refuse(Code::Malformed, "the points of the whole model were visited") };
            let Err(second) = work.stage(Stage::Execute, |work| work.table(sizes.iter().copied())) else { return refuse(Code::Malformed, "a table over all draws was allowed") };
            refuse(first.code, format!("{}; and {}", first.why, second.why))
        }
        "endless" => work.stage(Stage::Execute, |work| loop {
            work.read(1, 8)?;
            next();
        }),
        "silent" => loop {
            next();
            std::hint::black_box(&mut next);
        },
        _ => {
            let mut all: Vec<Vec<u64>> = vec![];
            loop {
                all.push(vec![1; 1 << 20]);
            }
        }
    }
}

const COUNTED: &str = ", counted";
const CHECK: &str = "check ";

/// What a run starts for each of its measurements. Prints a [`Line`], and the certificate after it if it counts. `check FILE` checks a
/// certificate that is there already.
pub fn measure(id: &str, way: &str) -> Outcome<()> {
    if let Some(file) = way.strip_prefix(CHECK) {
        let (given, text) = (Case::read(id)?.make()?, std::fs::read_to_string(file)?);
        let (program, question) = (given.program.text(), json!(given.question));
        drop(given);
        let record = text.starts_with(r#"{"format":"#);
        let verdict = if record { crate::recheck::about(&text, &program, &question) } else { plainly(&text, &program, &question)? };
        return match verdict {
            Verdict::Accepted(claims) => Ok(println!("accepted, {claims} claims")),
            Verdict::Rejected(why) => refuse(Code::Malformed, why),
            Verdict::Unsupported(why) => Ok(println!("not checked: {why}")),
        };
    }
    let (way, watched) = way.strip_suffix(COUNTED).map_or((way, false), |way| (way, true));
    let (line, text) = measured(id, way, watched)?;
    println!("{}", json!(line));
    if let Some(text) = text.filter(|_| watched) {
        print!("{text}");
    }
    Ok(())
}

// ------------------------------------------------------------------ all processes

/// Every file that the program is made from here, for the sums in `machine.json`.
pub const SOURCES: [(&str, &str); 16] = [
    ("bench.rs", include_str!("bench.rs")),
    ("compile.rs", include_str!("compile.rs")),
    ("fixtures.rs", include_str!("fixtures.rs")),
    ("hierarchy.rs", include_str!("hierarchy.rs")),
    ("hostile.rs", include_str!("hostile.rs")),
    ("local.rs", include_str!("local.rs")),
    ("main.rs", include_str!("main.rs")),
    ("manifest.json", include_str!("manifest.json")),
    ("record.rs", include_str!("record.rs")),
    ("refine.rs", include_str!("refine.rs")),
    ("structural.rs", include_str!("structural.rs")),
    ("summarize.py", include_str!("summarize.py")),
    ("verify.rs", include_str!("verify.rs")),
    ("work.rs", include_str!("work.rs")),
    ("compile_exactly/finite.rs", include_str!("../compile_exactly/finite.rs")),
    ("compile_exactly/verify.rs", include_str!("../compile_exactly/verify.rs")),
];

/// The most time and memory of a process.
#[derive(Clone, Copy)]
struct Most {
    seconds: f64,
    kib: u64,
}

/// One process with its limits, and what was seen of it from outside. Every process of this program is one thread and starts no
/// other but `sha256sum` for a short text.
fn process(directory: &Path, id: &str, way: &str, most: Most) -> Outcome<(Result<String, (Status, String)>, Outside)> {
    let (out, err) = (directory.join("working.out"), directory.join("working.err"));
    let limited = format!("ulimit -c 0 && ulimit -v {} && exec \"$0\" \"$@\"", most.kib);
    let start = Instant::now();
    let mut child = Command::new("sh")
        .args(["-c", &limited])
        .arg(std::env::current_exe()?)
        .args(["measure", id, way])
        .env("RAYON_NUM_THREADS", "1")
        .stdin(Stdio::null())
        .stdout(File::create(&out)?)
        .stderr(File::create(&err)?)
        .spawn()?;
    let proc = format!("/proc/{}", child.id());
    let mut seen = Outside::default();
    let ended = loop {
        // what is read last is what it had shortly before its end
        seen.peak_kib = seen.peak_kib.max(kib(&format!("{proc}/status"), "VmHWM"));
        seen.cpu_ns = seen.cpu_ns.max(std::fs::read_to_string(format!("{proc}/schedstat")).ok().and_then(|t| t.split_whitespace().next()?.parse().ok()));
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if start.elapsed().as_secs_f64() > most.seconds {
            child.kill()?;
            child.wait()?;
            break None;
        }
        std::thread::sleep(Duration::from_millis(3));
    };
    seen.wall_ns = start.elapsed().as_nanos() as u64;
    let result = match ended {
        None => Err((Status::TimedOut, format!("stopped after {} s", most.seconds))),
        Some(status) if status.success() => Ok(std::fs::read_to_string(&out)?),
        Some(status) => {
            let why = String::from_utf8_lossy(&std::fs::read(&err)?).trim().to_string();
            Err((Status::Failed, if why.contains("memory allocation of ") { format!("{FULL}: {why}") } else { format!("{status}: {why}") }))
        }
    };
    Ok((result, seen))
}

const FULL: &str = "it needs more memory than a process may take";

fn first_word(file: &str, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    Some(text.lines().find_map(|line| line.strip_prefix(name))?.trim_start_matches([' ', '\t', ':']).to_string())
}

fn kib(file: &str, name: &str) -> Option<u64> {
    first_word(file, name)?.split_whitespace().next()?.parse().ok()
}

fn load() -> Option<f64> {
    std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok()
}

fn machine(pilot: bool) -> Outcome<Value> {
    let tell = |program: &str, words: &[&str]| {
        let out = Command::new(program).args(words).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let sum_of = |text: Option<String>| text.map(|t| sha256(&t)).transpose();
    let sums = SOURCES.iter().map(|(name, text)| Ok((name.to_string(), json!(sha256(text)?)))).collect::<Outcome<serde_json::Map<_, _>>>()?;
    let call = "cargo run --release -p iprob --example compile_representations --";
    Ok(json!({
        "pilot": pilot,
        "cpu": first_word("/proc/cpuinfo", "model name"),
        "threads_of_the_machine": std::thread::available_parallelism().ok().map(usize::from),
        "threads_used": 1,
        "memory": first_word("/proc/meminfo", "MemTotal"),
        "memory_free_at_the_start": first_word("/proc/meminfo", "MemAvailable"),
        "system": tell("uname", &["-sr"]),
        "toolchain": tell("rustc", &["-V"]),
        "release_build": !cfg!(debug_assertions),
        "build_flags": std::env::var("RUSTFLAGS").unwrap_or_default(),
        "revision": tell("git", &["rev-parse", "HEAD"]),
        "changed_since_the_revision": tell("git", &["status", "--porcelain"]).map(|text| text.lines().count()),
        "sum_of_the_changes": sum_of(tell("git", &["diff", "HEAD"]))?,
        "program": sum_of(Some(tell("sha256sum", &[&std::env::current_exe()?.to_string_lossy()]).unwrap_or_default().split_whitespace().next().unwrap_or_default().into()))?,
        "sources": sums,
        "one_process": format!("{call} measure CASE WAY, or \"WAY{COUNTED}\" for round 0"),
        "one_case": format!("{call} one CASE MODE"),
        "check": format!("{call} verify DIR"),
    }))
}

/// One case of a run, with its place in the manifest.
#[derive(Clone, Debug)]
struct Planned {
    case: Case,
    ways: Vec<String>,
    rounds: u64,
}

/// All cases of `pilot` or `confirm`, small ones first in each shape. The ways are those of the shape, or else of the family. Those with
/// ` x100` are only for the sizes in `hundred`, and `enumerate` for those in `tiny`.
fn planned(fixed: &Value, part: &str) -> Outcome<Vec<Planned>> {
    let mut out = vec![];
    for id in listed(&fixed[part])? {
        let case = Case::read(&id)?;
        let shape = format!("{}/{}", case.family, case.shape);
        let some = &fixed[part][&shape];
        let has = |field: &str| some[field].as_array().is_some_and(|all| all.contains(&json!(case.size)));
        let ways = fixed["ways"].get(&shape).unwrap_or(&fixed["ways"][case.family]);
        let ways: Vec<String> = serde_json::from_value(ways.clone())?;
        let ways = ways.into_iter().filter(|w| (!w.ends_with(HUNDRED) || has("hundred")) && (w != "enumerate" || has("tiny"))).collect();
        let rounds = if has("timed") { fixed["samples"].as_u64().unwrap_or(7) } else { 0 };
        out.push(Planned { case, ways, rounds });
    }
    Ok(out)
}

/// All cases of `pilot`, or of `confirm`, into a new directory.
pub fn run(directory: &Path, pilot: bool) -> Outcome<()> {
    let fixed = manifest()?;
    if !pilot && fixed["frozen"] != json!(true) {
        return refuse(Code::Unsupported, "the manifest is not frozen, so there is no full run");
    }
    gather(directory, pilot, &fixed, &process)
}

type Ask<'a> = dyn Fn(&Path, &str, &str, Most) -> Outcome<(Result<String, (Status, String)>, Outside)> + 'a;

/// The same with `ask` for one process, so that a test can do the work in its own.
fn gather(directory: &Path, pilot: bool, fixed: &Value, ask: &Ask) -> Outcome<()> {
    let place = |name: &str| directory.join(name);
    if place("hashes.txt").exists() {
        return refuse(Code::Malformed, "this run is finished; give a new directory");
    }
    let all = planned(fixed, if pilot { "pilot" } else { "confirm" })?;
    all.iter().try_for_each(|p| p.case.allowed())?;
    let machine = machine(pilot)?;
    if place("machine.json").exists() {
        let old: Value = serde_json::from_str(&std::fs::read_to_string(place("machine.json"))?)?;
        if ["pilot", "program", "sources"].iter().any(|k| old[k] != machine[k]) {
            return refuse(Code::Malformed, "that directory has a run of another version of this program");
        }
    } else {
        std::fs::create_dir_all(directory)?;
        if std::fs::read_dir(directory)?.next().is_some() {
            return refuse(Code::Malformed, "that directory is not empty");
        }
        std::fs::create_dir(place("proofs"))?;
        std::fs::write(place("manifest.json"), format!("{fixed:#}\n"))?;
        std::fs::write(place("machine.json"), format!("{machine:#}\n"))?;
    }
    // All lines of a case are written at once. A line that is cut off belongs to a case that has to be done again.
    let old: Vec<Line> = std::fs::read_to_string(place("records.jsonl")).unwrap_or_default().lines().map_while(|l| recorded(l).ok()).collect();
    let mut late = BTreeMap::new();
    old.iter().for_each(|l| is_late(l, &mut late));
    let done: BTreeSet<&str> = old.iter().map(|l| l.id.as_str()).collect();
    std::fs::write(place("records.jsonl"), old.iter().map(|l| format!("{}\n", json!(l))).collect::<String>())?;
    let put = |lines: &[Line]| -> Outcome<()> {
        let text: String = lines.iter().map(|l| format!("{}\n", json!(l))).collect();
        Ok(std::fs::OpenOptions::new().append(true).open(place("records.jsonl"))?.write_all(text.as_bytes())?)
    };
    let most = Most { seconds: fixed["limits"]["seconds"].as_f64().unwrap_or(60.0), kib: fixed["limits"]["memory_kib"].as_u64().unwrap_or(512 << 10) };
    let enough = || match kib("/proc/meminfo", "MemAvailable") {
        Some(free) if free < most.kib => refuse(Code::TooLarge, "stopped: a process may take 512 MiB, and so much is not free. Run the same again to go on"),
        _ => Ok(()),
    };

    // First the attempts that have to be stopped. If one is not, nothing after it means anything.
    let trips = &fixed["tripwires"];
    let id = trips["case"].as_str().unwrap_or_default();
    if !done.contains(id) {
        let mut lines = vec![];
        for (way, want) in trips["ends"].as_object().into_iter().flatten() {
            let most = if way == "silent" { Most { seconds: 2.0, ..most } } else { most };
            let line = asked(directory, id, way, 0, most, ask)?.0;
            if json!(line.status) != *want {
                return refuse(Code::Malformed, format!("`{way}` should have been {want}, and was {}: {:?}", json!(line.status), line.why));
            }
            lines.push(line);
        }
        put(&lines)?;
    }
    for p in all.iter().filter(|p| !done.contains(p.case.id.as_str())) {
        enough()?;
        let lines = rounds(directory, p, most, &mut late, ask)?;
        for l in lines.iter().filter(|l| ![Status::Ok, Status::Skipped].contains(&l.status) || l.checked.as_ref().is_some_and(|c| c != "accepted")) {
            println!("{}: {}: round {}: {}: {}", l.id, l.way, l.round, crate::plan::text(&l.status), l.why.as_ref().or(l.checked.as_ref()).map_or("", String::as_str));
        }
        put(&lines)?;
    }
    ["working.out", "working.err"].iter().for_each(|name| drop(std::fs::remove_file(place(name))));
    std::fs::write(place("hashes.txt"), sums(directory)?)?;
    println!("{} cases are done, and written to {}", all.len(), directory.display());
    Ok(())
}

/// A line from its text. Read directly, a float can be off in its last digit, and a `Value` keeps the digits.
fn recorded(text: &str) -> Outcome<Line> {
    Ok(serde_json::from_value(serde_json::from_str(text)?)?)
}

/// One process as a line, and the certificate if it printed one.
fn asked(directory: &Path, id: &str, way: &str, round: u64, most: Most, ask: &Ask) -> Outcome<(Line, Option<String>)> {
    let (ended, outside) = ask(directory, id, &if round == 0 { format!("{way}{COUNTED}") } else { way.into() }, most)?;
    let uses = if way.ends_with(HUNDRED) { CALLS } else { 1 };
    let (mut line, text) = match ended {
        Ok(text) => {
            let (first, rest) = text.split_once('\n').unwrap_or((&text, ""));
            (recorded(first)?, Some(rest.to_string()).filter(|t| !t.is_empty()))
        }
        Err((status, why)) => (Line { id: id.into(), way: way.into(), uses, status, why: Some(why), ..Line::default() }, None),
    };
    (line.round, line.outside, line.load) = (round, Some(outside), load());
    Ok((line, text))
}

/// The smallest size at which each way was stopped or ran out of memory, for each shape and question.
type Late = BTreeMap<(String, String), usize>;

fn group(case: &Case, way: &str) -> (String, String) {
    (format!("{}/{}/{}", case.family, case.shape, case.ask), way.into())
}

fn is_late(line: &Line, late: &mut Late) {
    if let (Status::TimedOut | Status::Failed, Ok(case)) = (line.status, Case::read(&line.id)) {
        let size = late.entry(group(&case, &line.way)).or_insert(case.size);
        *size = case.size.min(*size);
    }
}

fn file(id: &str, way: &str) -> String {
    format!("{}.{way}.txt", id.replace('/', "_"))
}

/// All rounds of all ways of one case.
fn rounds(directory: &Path, p: &Planned, most: Most, late: &mut Late, ask: &Ask) -> Outcome<Vec<Line>> {
    let (id, mut lines) = (&p.case.id, vec![]);
    let mut open: Vec<&String> = vec![];
    for way in &p.ways {
        if let Some(size) = late.get(&group(&p.case, way)).filter(|&&size| size <= p.case.size) {
            let why = Some(format!("not tried, as it was stopped or ran out of memory at size {size}"));
            lines.push(Line { id: id.clone(), way: way.clone(), status: Status::Skipped, why, ..Line::default() });
            continue;
        }
        let (line, text) = asked(directory, id, way, 0, most, ask)?;
        if let Some(text) = text.filter(|_| ["on", "off"].contains(&way.as_str())) {
            std::fs::write(directory.join("proofs").join(file(id, way)), text)?;
        }
        is_late(&line, late);
        if line.status == Status::Ok {
            open.push(way);
        }
        lines.push(line);
    }
    for round in 1..=p.rounds {
        for k in 0..open.len() {
            let way = open[(round as usize + k) % open.len()];
            let line = asked(directory, id, way, round, most, ask)?.0;
            is_late(&line, late);
            lines.push(line);
        }
    }
    compare(&mut lines);
    Ok(lines)
}

/// Compare all answers with those of a way that has nothing to do with the compiler, as many uses with as many.
fn compare(lines: &mut [Line]) {
    for uses in [1, CALLS] {
        let direct = |l: &&Line| l.uses == uses && l.answer_sum.is_some() && !["on", "off", "auto", "maps, whole"].contains(&l.way.trim_end_matches(HUNDRED));
        let Some((name, right)) = lines.iter().find(direct).map(|l| (l.way.clone(), l.answer_sum.clone())) else { continue };
        for l in lines.iter_mut().filter(|l| l.uses == uses && l.answer_sum.is_some() && (l.way != name || l.round > 0)) {
            l.compared_with = Some(name.clone());
            if l.answer_sum != right {
                (l.status, l.why) = (Status::Wrong, Some(format!("not what `{name}` gives")));
            }
        }
    }
}

/// The sums of all files of a run but `hashes.txt`, as `sha256sum` writes them.
fn sums(directory: &Path) -> Outcome<String> {
    let mut names: Vec<String> = ["machine.json", "manifest.json", "records.jsonl"].map(String::from).into();
    let mut proofs = std::fs::read_dir(directory.join("proofs"))?.map(|f| Ok(format!("proofs/{}", f?.file_name().to_string_lossy()))).collect::<Outcome<Vec<_>>>()?;
    proofs.sort();
    names.extend(proofs);
    let out = Command::new("sha256sum").args(&names).current_dir(directory).output()?;
    if !out.status.success() {
        return refuse(Code::Unsupported, format!("`sha256sum` did not work: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into())
}

// ------------------------------------------------------------------ a run once more

/// Check a finished run: that no file has changed, that nothing is missing or there twice, that all answers to a question are the
/// same and those of a direct way that is done again now, and every certificate once more, in a process of its own. Times are not checked.
pub fn verify(directory: &Path) -> Outcome<()> {
    let scratch = std::env::temp_dir().join(format!("compile_representations_{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;
    let said = checked_again(directory, &manifest()?, &|id, way, most| process(&scratch, id, way, most));
    std::fs::remove_dir_all(&scratch)?;
    println!("{}", said?);
    Ok(())
}

type Again<'a> = dyn Fn(&str, &str, Most) -> Outcome<(Result<String, (Status, String)>, Outside)> + 'a;

fn checked_again(directory: &Path, fixed: &Value, ask: &Again) -> Outcome<String> {
    let read = |name: &str| Outcome::Ok(std::fs::read_to_string(directory.join(name))?);
    let no = |why: String| refuse(Code::Malformed, why);
    if !directory.join("hashes.txt").exists() {
        return no("the run is not finished: there is no `hashes.txt`".into());
    }
    if read("hashes.txt")? != sums(directory)? {
        return no("a file has changed since the run".into());
    }
    if serde_json::from_str::<Value>(&read("manifest.json")?)? != *fixed {
        return no("the run has another manifest than this program".into());
    }
    let then: Value = serde_json::from_str(&read("machine.json")?)?;
    let pilot = then["pilot"] == json!(true);
    if then["sources"] != machine(pilot)?["sources"] {
        return no("the run was made by another version of this program".into());
    }
    let mut lines: BTreeMap<(String, String, u64), Line> = BTreeMap::new();
    for text in read("records.jsonl")?.lines() {
        let line = recorded(text)?;
        let key = (line.id.clone(), line.way.clone(), line.round);
        if lines.insert(key.clone(), line).is_some() {
            return no(format!("{key:?} is there twice"));
        }
    }
    let most = Most { seconds: 60.0, kib: 512 << 10 };
    for (way, want) in fixed["tripwires"]["ends"].as_object().into_iter().flatten() {
        let id = fixed["tripwires"]["case"].as_str().unwrap_or_default().to_string();
        if lines.remove(&(id, way.clone(), 0)).is_none_or(|l| json!(l.status) != *want) {
            return no(format!("the attempt `{way}` was not stopped as it should be"));
        }
    }
    let (mut certificates, mut compared, mut without) = (0, 0, vec![]);
    let (mut bad, all) = (vec![], planned(fixed, if pilot { "pilot" } else { "confirm" })?);
    for p in &all {
        let id = &p.case.id;
        let mut answers: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
        for way in &p.ways {
            let Some(first) = lines.remove(&(id.clone(), way.clone(), 0)) else { return no(format!("{id}: {way} is missing")) };
            let mut own = vec![first];
            for round in 1..=p.rounds {
                match lines.remove(&(id.clone(), way.clone(), round)) {
                    Some(line) => own.push(line),
                    None if own[0].status != Status::Ok => {}
                    None => return no(format!("{id}: {way}: round {round} is missing")),
                }
            }
            for line in &own {
                if line.status == Status::Wrong {
                    bad.push(format!("{id}: {way}: round {}: {}", line.round, line.why.as_ref().or(line.checked.as_ref()).map_or("", String::as_str)));
                }
                answers.entry(line.uses).or_default().extend(line.answer_sum.clone());
            }
            let proof = directory.join("proofs").join(file(id, way));
            if own[0].checked.is_some() && ["on", "off"].contains(&way.as_str()) {
                let said = match ask(id, &format!("{CHECK}{}", std::path::absolute(&proof)?.display()), most)?.0 {
                    Ok(said) => said.trim().to_string(),
                    Err((_, why)) => format!("rejected: {why}"),
                };
                match own[0].checked.as_deref() {
                    Some("accepted") if said.starts_with("accepted") => certificates += 1,
                    Some(then) if then.starts_with("not checked") && said.starts_with("not checked") => without.push(format!("{id}: {way}")),
                    then => bad.push(format!("{id}: {way}: the certificate was `{}` in the run, and is now `{said}`", then.unwrap_or_default())),
                }
            }
        }
        let direct = p.ways.iter().find(|w| !["on", "off", "auto", "maps, whole", "read"].contains(&w.as_str()) && !w.ends_with(HUNDRED));
        if let (Some(way), Some(then)) = (direct, answers.get(&1).filter(|a| !a.is_empty())) {
            if let Ok(text) = ask(id, way, most)?.0 {
                let now = recorded(text.trim())?.answer_sum;
                compared += 1;
                if now.is_some_and(|now| *then != BTreeSet::from([now])) {
                    bad.push(format!("{id}: `{way}` gives another answer now"));
                }
            }
        }
        if answers.values().any(|a| a.len() > 1) {
            bad.push(format!("{id}: the answers are not all the same"));
        }
    }
    if let Some(key) = lines.keys().next() {
        return no(format!("{key:?} was not to be done"));
    }
    if !bad.is_empty() {
        return no(bad.join("\n"));
    }
    let gaps = if without.is_empty() { String::new() } else { format!(" {} certificates are too large for the check: {}.", without.len(), without.join(", ")) };
    Ok(format!("{} cases are there. {certificates} certificates were accepted again, and {compared} answers worked out again are the same.{gaps}", all.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn here(_: &Path, id: &str, way: &str, _: Most) -> Outcome<(Result<String, (Status, String)>, Outside)> {
        let seen = Outside::default();
        Ok((match way.trim_end_matches(COUNTED) {
            "silent" => Err((Status::TimedOut, "stopped".into())),
            "hungry" => Err((Status::Failed, FULL.into())),
            "endless" => Err((Status::Refused, "as tested below".into())),
            way => {
                let (line, text) = measured(id, way, false)?;
                Ok(format!("{}\n{}", json!(line), text.unwrap_or_default()))
            }
        }, seen))
    }

    fn small() -> Value {
        json!({
            "frozen": false, "samples": 2, "limits": { "seconds": 60, "memory_kib": 1 },
            "pilot": { "tree/mod8": { "sizes": [4], "seeds": [900], "asks": ["parity"], "timed": [4], "hundred": [4], "tiny": [4] }, "four/plain": { "sizes": [4], "seeds": [0], "asks": ["in_a"] } },
            "tripwires": { "case": "tree/mod8/n1024/s900/parity", "ends": { "eager": "refused", "silent": "timed_out", "hungry": "failed", "endless": "refused" } },
            "ways": { "tree": ["on", "off", "maps, whole", "whole", "residues", "enumerate", "read", "on x100", "maps, whole x100", "whole x100"], "four": ["on", "auto", "tree"] },
        })
    }

    /// A small run is checked, goes on after it was cut off, is never written over, and a change to any file is found.
    #[test]
    fn a_run_from_start_to_end() {
        let directory = std::env::temp_dir().join(format!("compile_representations_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        gather(&directory, true, &small(), &here).unwrap();
        let again = |id: &str, way: &str, most| match way.strip_prefix(CHECK) {
            Some(_) => Ok((measure(id, way).map(|()| "accepted".into()).map_err(|why| (Status::Failed, why.why)), Outside::default())),
            None => here(Path::new(""), id, way, most),
        };
        let said = checked_again(&directory, &small(), &again).unwrap();
        assert!(said.starts_with("2 cases are there. 3 certificates were accepted again, and 2 answers"), "{said}");
        assert_eq!(gather(&directory, true, &small(), &here).unwrap_err().code, Code::Malformed);

        let records = directory.join("records.jsonl");
        let whole = std::fs::read_to_string(&records).unwrap();
        assert!(whole.lines().all(|l| recorded(l).unwrap().stages.iter().all(|(s, c)| *s == Stage::Oracle || c.assignments == 0)));
        // cut off in the second case
        let keep: String = whole.lines().take_while(|l| !l.contains("four/")).map(|l| format!("{l}\n")).collect();
        std::fs::write(&records, format!("{keep}{{\"id\":\"four/pl")).unwrap();
        std::fs::remove_file(directory.join("hashes.txt")).unwrap();
        gather(&directory, true, &small(), &here).unwrap();
        checked_again(&directory, &small(), &again).unwrap();

        let proof = directory.join("proofs").join(file("tree/mod8/n4/s900/parity", "on"));
        let text = std::fs::read_to_string(&proof).unwrap();
        std::fs::write(&proof, text.replacen("1/", "2/", 1)).unwrap();
        assert!(checked_again(&directory, &small(), &again).unwrap_err().why.contains("has changed"));
        // with new sums, the check of the certificate finds it
        std::fs::write(directory.join("hashes.txt"), sums(&directory).unwrap()).unwrap();
        assert!(checked_again(&directory, &small(), &again).unwrap_err().why.contains("on: the certificate"));
        std::fs::write(&proof, text).unwrap();
        // a line that is not there
        std::fs::write(&records, whole.lines().skip(5).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
        std::fs::write(directory.join("hashes.txt"), sums(&directory).unwrap()).unwrap();
        assert!(checked_again(&directory, &small(), &again).is_err());
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// The table of the whole model and the walk through all of its points are both refused, and the refused table never took memory.
    #[test]
    fn what_goes_through_everything_is_stopped() {
        let id = "tree/mod8/n16/s900/parity";
        for (way, code) in [("eager", Code::TooLong), ("endless", Code::TooLong)] {
            let given = Case::read(id).unwrap().make().unwrap();
            let mut work = Work::new(Caps { numbers: 1_000_000, ..Caps::default() });
            assert_eq!(stopped(way, &given, &mut work).unwrap_err().code, code, "{way}");
            assert_eq!(work.stages.values().map(|c| c.largest_table).max().unwrap_or(0), 0);
        }
    }

    /// With new laws the compiler and the direct ways still say the same, and a wrong answer is found.
    #[test]
    fn a_hundred_new_laws() {
        for (id, ways) in [("tree/planted/n8/s900/block", ["on x100", "off x100", "maps, whole x100", "whole x100"]), ("chain/blocks/n8/s900/block", ["on x100", "auto x100", "ahead x100", "maps, whole x100"])] {
            let mut lines: Vec<Line> = ways.iter().map(|way| measured(id, way, false).unwrap().0).collect();
            compare(&mut lines);
            assert!(lines.iter().all(|l| l.status == Status::Ok), "{id}: {:?}", lines.iter().map(|l| &l.why).collect::<Vec<_>>());
            lines[0].answer_sum = Some("other".into());
            compare(&mut lines);
            assert_eq!(lines[0].status, Status::Wrong);
        }
    }

    /// Once a way was too slow at some size, it is not tried at that size or above for the same shape and question.
    #[test]
    fn what_was_too_slow_is_not_tried_again() {
        let fixed = json!({ "samples": 1, "pilot": { "tree/mod8": { "sizes": [4, 8, 16], "seeds": [900, 901], "asks": ["parity"], "timed": [4, 8, 16] } }, "ways": { "tree": ["whole", "tree"] } });
        let ask = |_: &Path, id: &str, way: &str, most: Most| {
            if way.starts_with("tree") && !id.contains("n4/") {
                return Ok((Err((Status::TimedOut, "stopped".into())), Outside::default()));
            }
            here(Path::new(""), id, way, most)
        };
        let mut late = Late::new();
        let most = Most { seconds: 1.0, kib: 1 };
        let ends: Vec<Vec<Status>> = planned(&fixed, "pilot").unwrap().iter().map(|p| rounds(Path::new("nowhere"), p, most, &mut late, &ask).unwrap().iter().map(|l| l.status).collect()).collect();
        use Status::{Ok as Yes, Skipped, TimedOut};
        assert_eq!(ends, [vec![Yes; 4], vec![Yes; 4], vec![Yes, TimedOut, Yes], vec![Yes, Skipped, Yes], vec![Yes, Skipped, Yes], vec![Yes, Skipped, Yes]]);
    }
}
