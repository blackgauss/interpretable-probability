//! The cases, and what is measured on them.
//!
//! A case is known by its name alone, `FAMILY/SHAPE/nSIZE/sSEED`, such as `product/two/n8/s900`.
//! One case in one way gives one line of `records.jsonl`, a [`Record`].
//!
//! Every number comes from a process of its own, with one thread, [`runner::SECONDS`] and
//! [`runner::MEMORY`]. First one process for each way counts: it takes the memory of one use, the
//! work and the sum of the answer. Then come seven rounds. In a round each way gets one process
//! and gives one time of each kind, and each round starts with the next way. So what is slow for a
//! while hits all ways and not one. The separate check of a plan has a process of its own too. A
//! way that says no, breaks or is stopped is not tried again in later rounds.
//!
//! What the times are:
//!
//! | time | what |
//! |---|---|
//! | `index` | getting ready: lists, or whole numbers, or marks for 0. Next to nothing for `arrow` |
//! | `plan` | the same for `compiler`, where it is the plan |
//! | `check` | the separate check of the plan of `compiler`, without writing the proof |
//! | `one` | one use of what is ready |
//! | `hundred` | 100 uses, with no answer kept |
//!
//! A run can be stopped and started again with the same directory. It goes on with the first case
//! that is not written yet. With `RELATIONS_SECONDS` in the environment it stops by itself after
//! the case at which so many seconds are over. A run that is finished is never written to again.

use crate::compiler::{self, Use, Work};
use crate::components;
use crate::expr::Expr;
use crate::plan::{common_bits, prove, q, refuse, Code, Estimate, Limits, Model, Outcome, Question, Refusal, Rules, Size};
use crate::runner::{self, sha256, Status};
use crate::verify::{replay, Verdict};
use iprob::{Arrow, Rational, Space};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SAMPLES: usize = 7;
const CALLS: usize = 100;
/// 100 uses are left out in a process if they would take longer than this.
const ENOUGH: Duration = Duration::from_secs(5);
/// A first use that took longer than this is the sample. A shorter one only warms up.
const LONG: Duration = Duration::from_secs(1);

/// What is fixed before the full run.
pub fn manifest() -> Outcome<Value> {
    Ok(serde_json::from_str(include_str!("manifest.json"))?)
}

/// Every way of a case of this family.
pub fn ways(family: &str) -> &'static [&'static str] {
    if family == "parts" { &components::WAYS } else { &compiler::WAYS }
}

/// What a case is made from. Having one does not allow to use it: that is up to [`Case::allowed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub id: String,
    pub family: &'static str,
    pub shape: &'static str,
    pub size: usize,
    pub seed: u64,
}

/// How each row of a table is filled, or a graph is wired. Rows are divided by their own total,
/// so they have different denominators.
///
/// | shape | what |
/// |---|---|
/// | `product/one` | one output for each input, by chance |
/// | `product/two` | two outputs, by chance |
/// | `product/spread` | few outputs in each table, but every output after both |
/// | `product/quarter` | a quarter of all outputs, by chance |
/// | `product/dense` | all outputs |
/// | `product/even` | the same as `quarter`, but every row is divided by the same total |
/// | `parts/chain` | one long chain, with the points in any order |
/// | `parts/islands` | chains of at most ten points, in any order |
///
/// The place in this list is part of what makes the random numbers, so add new ones at the end.
const SHAPES: [(&str, &str); 8] = [
    ("product", "one"),
    ("product", "two"),
    ("product", "spread"),
    ("product", "quarter"),
    ("product", "dense"),
    ("parts", "chain"),
    ("parts", "islands"),
    ("product", "even"),
];

impl Case {
    pub fn read(id: &str) -> Outcome<Self> {
        let number = |text: &str, sign: char| text.strip_prefix(sign).and_then(|n| n.parse::<u64>().ok());
        if let [family, shape, size, seed] = id.split('/').collect::<Vec<_>>()[..] {
            let known = SHAPES.iter().find(|s| **s == (family, shape));
            if let (Some(&(family, shape)), Some(size @ 1..), Some(seed)) = (known, number(size, 'n'), number(seed, 's')) {
                let size = size as usize;
                // one name for one case
                if id == format!("{family}/{shape}/n{size}/s{seed}") {
                    return Ok(Self { id: id.into(), family, shape, size, seed });
                }
            }
        }
        refuse(Code::Malformed, format!("there is no case `{id}`"))
    }

    /// No error if the case may be made now. Until the manifest is frozen that is only so up to
    /// size 8 and from seed 900 on. After that it must be in the manifest.
    pub fn allowed(&self) -> Outcome<()> {
        let manifest = manifest()?;
        let pilot = self.size <= 8 && self.seed >= 900;
        let confirm = &manifest[if self.family == "parts" { "confirm_parts" } else { "confirm" }];
        let has = |field: &str, n: u64| confirm[field].as_array().is_some_and(|all| all.contains(&json!(n)));
        if pilot || manifest["frozen"] == json!(true) && has("sizes", self.size as u64) && has("seeds", self.seed) {
            return Ok(());
        }
        refuse(Code::Unsupported, format!("`{}` is kept back: the manifest is not frozen, or does not have it", self.id))
    }

    fn random(&self) -> Outcome<ChaCha8Rng> {
        self.allowed()?;
        // another stream for each shape, so that two shapes with one seed have nothing in common
        let mut random = ChaCha8Rng::seed_from_u64(self.seed);
        random.set_stream(SHAPES.iter().position(|s| *s == (self.family, self.shape)).expect("it was read") as u64);
        Ok(random)
    }

    /// Two tables, from `x` to `h` and from `h` to `y`, all of the same size.
    pub fn tables(&self) -> Outcome<[Arrow; 2]> {
        if self.family != "product" {
            return refuse(Code::Malformed, format!("`{}` has no tables", self.id));
        }
        let random = &mut self.random()?;
        let n = self.size;
        // For `spread` a point is a pair (a, b) with `b` below `wide`. The first table changes `a`
        // and the second one `b`.
        let wide = (1..).map(|k| 1 << k).find(|w| w * w >= n).filter(|w| n.is_multiple_of(*w));
        if self.shape == "spread" && wide.is_none() {
            return refuse(Code::Malformed, "`spread` needs a power of two");
        }
        let wide = wide.unwrap_or(1);
        // the points in between have no order that a method could use
        let mut hidden: Vec<usize> = (0..n).collect();
        hidden.shuffle(random);
        let mut table = |from: &Space, to: &Space, second: bool| {
            let mut rows = vec![vec![iprob::rat_zero(); n]; n];
            for (k, row) in rows.iter_mut().enumerate() {
                let mut to: Vec<usize> = (0..n).collect();
                match self.shape {
                    "spread" if second => to.retain(|y| y / wide == hidden[k] / wide),
                    "spread" => to.retain(|&h| hidden[h] % wide == k % wide),
                    shape => {
                        to.shuffle(random);
                        to.truncate(match shape {
                            "one" => 1,
                            "two" => 2,
                            "quarter" | "even" => n.div_ceil(4),
                            _ => n,
                        });
                    }
                }
                let mut weights: Vec<i64> = to.iter().map(|_| random.random_range(1..10)).collect();
                if self.shape == "even" {
                    // two and two add to 10, and there is an even number of them from size 8 on
                    weights.chunks_exact_mut(2).for_each(|two| two[1] = 10 - two[0]);
                }
                let total: i64 = weights.iter().sum();
                to.iter().zip(weights).for_each(|(&k, w)| row[k] = Rational::new(w.into(), total.into()));
            }
            Arrow::new(from, to, &rows)
        };
        let [x, h, y] = [Space::numbered("x", n)?, Space::numbered("h", n)?, Space::numbered("y", n)?];
        Ok([table(&x, &h, false)?, table(&h, &y, true)?])
    }

    /// The undirected edges of a graph, each once.
    pub fn edges(&self) -> Outcome<Vec<(usize, usize)>> {
        if self.family != "parts" {
            return refuse(Code::Malformed, format!("`{}` has no graph", self.id));
        }
        let random = &mut self.random()?;
        let mut order: Vec<usize> = (0..self.size).collect();
        order.shuffle(random);
        let mut edges: Vec<(usize, usize)> = (1..self.size).filter(|k| self.shape == "chain" || k % 10 != 0).map(|k| (order[k - 1], order[k])).collect();
        edges.shuffle(random);
        Ok(edges)
    }
}

/// The names of all cases of the full run, or of a pilot. Naming a case does not make it.
pub fn cases(pilot: bool) -> Outcome<Vec<String>> {
    let manifest = manifest()?;
    let mut out = vec![];
    for (family, shape) in SHAPES {
        let part = &manifest[if pilot { "pilot" } else if family == "parts" { "confirm_parts" } else { "confirm" }];
        let all = |field: &str| part[field].as_array().cloned().unwrap_or_default();
        for size in all("sizes") {
            out.extend(all("seeds").iter().map(|seed| format!("{family}/{shape}/n{size}/s{seed}")));
        }
    }
    Ok(out)
}

/// One case again, in one way. Prints the case, the answer and the counts as JSON.
pub fn one(id: &str, way: &str) -> Outcome<()> {
    let case = Case::read(id)?;
    let (mut before, mut work) = (Work::default(), Work::default());
    let (given, answer) = if case.family == "parts" {
        let edges = case.edges()?;
        let answer = components::prepare(way, case.size, &edges)?(&mut work)?;
        (json!(edges), json!(answer))
    } else {
        let [first, next] = case.tables()?;
        let answer = compiler::prepare(way, &first, &next, &Limits::default(), &mut before)?(&mut work)?;
        (json!([first, next].map(|t| crate::plan::q(t.kernel().rows()))), json!(crate::plan::q(&answer)))
    };
    println!("{}", json!({ "id": id, "way": way, "given": given, "answer": answer, "prepare_work": before, "use_work": work }));
    Ok(())
}

// ------------------------------------------------------------------ one process

/// Nanoseconds, one number for each sample. See the top of this file.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Times {
    pub index: Vec<u64>,
    pub plan: Vec<u64>,
    pub check: Vec<u64>,
    pub one: Vec<u64>,
    pub hundred: Vec<u64>,
}

/// One line of `records.jsonl`: one case in one way.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub format: String,
    pub id: String,
    pub way: String,
    pub status: Status,
    /// Always there if the status is not `ok`.
    pub refusal: Option<Refusal>,
    /// The `sha256` of the answer as JSON without spaces, with fractions as text.
    pub answer_sum: Option<String>,
    /// The way whose answer this one was compared with.
    pub compared_with: Option<String>,
    /// How many numbers the answer has.
    pub output: Option<u64>,
    pub prepare_work: Work,
    pub use_work: Work,
    pub times: Times,
    /// Which place this way had in each round.
    pub places: Vec<usize>,
    /// What the separate check of the plan says. Only for `compiler`.
    pub checked: Option<String>,
    /// Times that were not taken, and why.
    pub left_out: BTreeSet<String>,
    /// `VmHWM` with the case made, and after one use.
    pub start_kib: Option<u64>,
    pub peak_kib: Option<u64>,
    /// Processes that were running or waiting, over the last minute, at the end.
    pub load: Option<f64>,
}

/// What follows the name of a way for the process that counts, and the one that checks a plan.
const COUNTED: &str = ", counted";
const CHECKED: &str = ", checked";

/// The start of the line of `file` after `name`, where Linux has it.
fn said(file: &str, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    Some(text.lines().find_map(|line| line.strip_prefix(name))?.trim_start_matches([' ', '\t', ':']).to_string())
}

fn kib(file: &str, name: &str) -> Option<u64> {
    said(file, name)?.split_whitespace().next()?.parse().ok()
}

fn nanoseconds<T>(work: impl FnOnce() -> Outcome<T>) -> Outcome<(u64, T)> {
    let start = Instant::now();
    let done = black_box(work()?);
    Ok((start.elapsed().as_nanos() as u64, done))
}

/// Say no to a product that cannot be done within the limits, before anything is made from it.
/// This is for a loop over everything, the most that a way may need.
fn preflight(first: &Arrow, next: &Arrow) -> Outcome<()> {
    let [x, h, y] = [first.source(), next.source(), next.target()].map(Space::size);
    let bits = [first, next].map(|t| common_bits(t.kernel().rows().iter().flatten())).iter().sum::<u64>() + 1;
    Limits::default().allow(&Estimate {
        model_entries: Size::of(x * h + h * y),
        nodes: Size::of(2),
        largest_table: Size::of(x * y),
        peak_entries: Size::of(x * h + h * y + x * y),
        additions: Size::product([x, h, y]),
        multiplications: Size::product([x, h, y]),
        compositions: Size::of(0),
        bits: Size::of(bits as usize),
    })
}

/// One case in one way, for a process of its own. Prints a [`Record`] with what it found.
pub fn measure(id: &str, way: &str) -> Outcome<()> {
    println!("{}", json!(measured(id, way)?));
    Ok(())
}

fn measured(id: &str, way: &str) -> Outcome<Record> {
    let case = Case::read(id)?;
    case.allowed()?;
    let (name, kind) = [COUNTED, CHECKED].iter().find_map(|kind| Some((way.strip_suffix(kind)?, *kind))).unwrap_or((way, ""));
    let mut record = Record { status: Status::Ok, ..blank(id, name) };
    let limits = Limits::default();
    let done = if case.family == "parts" {
        let edges = case.edges()?;
        let numbers = |answer: &Vec<usize>| (json!(answer), answer.len());
        inspect(kind, |_| components::prepare(name, case.size, &edges), numbers, &mut record)
    } else {
        let tables = case.tables()?;
        let [first, next] = &tables;
        preflight(first, next).and_then(|()| match kind {
            CHECKED => recheck(&tables, &mut record),
            _ => {
                let numbers = |answer: &Vec<Vec<Rational>>| (json!(q(answer)), answer.iter().map(Vec::len).sum());
                inspect(kind, |work| compiler::prepare(name, first, next, &limits, work), numbers, &mut record)
            }
        })
    };
    if let Err(why) = done {
        (record.status, record.refusal) = (Status::Refused, Some(why));
    }
    Ok(record)
}

fn blank(id: &str, way: &str) -> Record {
    Record { format: "relations/1".into(), id: id.into(), way: way.into(), ..Record::default() }
}

/// Count one use, or take the time of getting ready, of one use and of 100.
fn inspect<'a, T>(kind: &str, prepare: impl Fn(&mut Work) -> Outcome<Use<'a, T>>, json: impl Fn(&T) -> (Value, usize), record: &mut Record) -> Outcome<()> {
    if kind == COUNTED {
        record.start_kib = kib("/proc/self/status", "VmHWM");
        let ready = prepare(&mut record.prepare_work)?;
        let answer = ready(&mut record.use_work)?;
        record.peak_kib = kib("/proc/self/status", "VmHWM");
        let (text, output) = json(&answer);
        (record.answer_sum, record.output) = (Some(sha256(&text.to_string())?), Some(output as u64));
        return Ok(());
    }
    // counting is on here too, as it is part of every way and next to nothing
    let work = &mut Work::default();
    let (mut before, mut ready) = nanoseconds(|| prepare(work))?;
    let mut one = nanoseconds(|| ready(work))?.0;
    if one < LONG.as_nanos() as u64 {
        drop(ready);
        (before, ready) = nanoseconds(|| prepare(work))?;
        one = nanoseconds(|| ready(work))?.0;
    }
    if record.way.starts_with("compiler") { record.times.plan.push(before) } else { record.times.index.push(before) }
    record.times.one.push(one);
    if Duration::from_nanos(one) * CALLS as u32 > ENOUGH {
        record.left_out.insert(format!("hundred: in some rounds {CALLS} uses would take more than {} s", ENOUGH.as_secs()));
    } else {
        let calls = || (0..CALLS).try_for_each(|_| black_box(&ready)(work).map(|answer| drop(black_box(answer))));
        record.times.hundred.push(nanoseconds(calls)?.0);
    }
    Ok(())
}

/// The plan that `compiler` uses, looked at by the separate checker of the other example.
fn recheck(tables: &[Arrow; 2], record: &mut Record) -> Outcome<()> {
    let one = |t: &Arrow| Expr::arrow(&[t.source().clone()], &[t.target().clone()], Arc::new(t.clone()));
    let model = Model::Finite(Expr::then(tables.iter().map(one).collect::<Outcome<_>>()?)?);
    let proof = prove(&model, &Question::about(&[&tables[1].target().name()]), &Rules::all(), &Limits::default(), &[])?;
    let mut spent = 0;
    for _ in 0..SAMPLES {
        let (time, verdict) = nanoseconds(|| Ok(replay(&proof)))?;
        record.checked = Some(match verdict {
            Verdict::Accepted(_) => "accepted".into(),
            Verdict::Rejected(why) => format!("rejected: {why}"),
            Verdict::Unsupported(why) => format!("not checked: {why}"),
        });
        spent += time;
        // to say no early takes little time, and that is not the time of a check
        if record.checked.as_deref() != Some("accepted") || spent > ENOUGH.as_nanos() as u64 * 6 {
            record.times.check.clear();
            record.left_out.insert("check: the plan was not checked to the end, or it takes too long to do seven times".into());
            break;
        }
        record.times.check.push(time);
    }
    Ok(())
}

// ------------------------------------------------------------------ all processes

/// What a run was made from, so that the sums say which version it was.
const SOURCES: [(&str, &str); 14] = [
    ("relations/bench.rs", include_str!("bench.rs")),
    ("relations/compiler.rs", include_str!("compiler.rs")),
    ("relations/components.rs", include_str!("components.rs")),
    ("relations/main.rs", include_str!("main.rs")),
    ("relations/manifest.json", include_str!("manifest.json")),
    ("relations/oracle.rs", include_str!("oracle.rs")),
    ("relations/support.rs", include_str!("support.rs")),
    ("compile_exactly/bench.rs", include_str!("../compile_exactly/bench.rs")),
    ("compile_exactly/expr.rs", include_str!("../../../iprob-compiler/src/expr.rs")),
    ("compile_exactly/finite.rs", include_str!("../../../iprob-compiler/src/finite.rs")),
    ("compile_exactly/neural.rs", include_str!("../../../iprob-compiler/src/neural.rs")),
    ("compile_exactly/plan.rs", include_str!("../../../iprob-compiler/src/plan.rs")),
    ("compile_exactly/repeat.rs", include_str!("../../../iprob-compiler/src/repeat.rs")),
    ("compile_exactly/verify.rs", include_str!("../../../iprob-compiler/src/verify.rs")),
];

pub fn sources() -> Outcome<Value> {
    Ok(Value::Object(SOURCES.iter().map(|(name, text)| Ok((name.to_string(), json!(sha256(text)?)))).collect::<Outcome<_>>()?))
}

/// The machine, the tools and the version. `null` for what cannot be found out.
fn machine(pilot: bool) -> Outcome<Value> {
    let tell = |program: &str, words: &[&str]| {
        let out = Command::new(program).args(words).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let program = std::env::current_exe()?;
    Ok(json!({
        "pilot": pilot,
        "cpu": said("/proc/cpuinfo", "model name"),
        "threads_of_the_machine": std::thread::available_parallelism().ok().map(usize::from),
        "threads_used": 1,
        "memory": said("/proc/meminfo", "MemTotal"),
        "memory_free_at_the_start": said("/proc/meminfo", "MemAvailable"),
        "system": tell("uname", &["-sr"]),
        "toolchain": tell("rustc", &["-V"]),
        "release_build": !cfg!(debug_assertions),
        "revision": tell("git", &["rev-parse", "HEAD"]),
        "program": tell("sha256sum", &[&program.to_string_lossy()]).and_then(|line| Some(line.split_whitespace().next()?.to_string())),
        "sources": sources()?,
        "ways": { "product": ways("product"), "parts": ways("parts") },
    }))
}

/// How a process ended: a record, or the reason why there is none.
type Ended = Result<String, (Status, String)>;

/// Do all cases and write them down in a new directory, or go on with one that is not finished.
/// It gets `manifest.json`, `machine.json`, `records.jsonl` and, at the end, `hashes.txt`.
pub fn run(directory: &Path, pilot: bool) -> Outcome<()> {
    gather(directory, pilot, |id, way| runner::process(directory, id, way))
}

/// The same, with `ask` for one process. A test can do the work in its own process.
pub fn gather(directory: &Path, pilot: bool, ask: impl Fn(&str, &str) -> Outcome<Ended>) -> Outcome<()> {
    let planned = manifest()?;
    if !pilot && planned["frozen"] != json!(true) {
        return refuse(Code::Unsupported, "the manifest is not frozen, so the full run may not start");
    }
    if !pilot && planned["ways"] != json!({ "product": ways("product"), "parts": ways("parts") }) {
        return refuse(Code::Malformed, "the ways are not those of the manifest");
    }
    let (place, began) = (|name: &str| directory.join(name), Instant::now());
    let most = std::env::var("RELATIONS_SECONDS").ok().and_then(|s| s.parse().ok()).map_or(Duration::MAX, Duration::from_secs);
    if place("hashes.txt").exists() {
        return refuse(Code::Malformed, "this run is finished; give a new directory");
    }
    let machine = machine(pilot)?;
    if place("machine.json").exists() {
        let read = |name: &str| Outcome::Ok(serde_json::from_str::<Value>(&std::fs::read_to_string(place(name))?)?);
        let old = read("machine.json")?;
        if read("manifest.json")? != planned || ["pilot", "program", "sources"].iter().any(|k| old[k] != machine[k]) {
            return refuse(Code::Malformed, "that directory has a run of another version of this program");
        }
    } else {
        std::fs::create_dir_all(directory)?;
        if std::fs::read_dir(directory)?.next().is_some() {
            return refuse(Code::Malformed, "that directory is not empty");
        }
        std::fs::write(place("manifest.json"), include_str!("manifest.json"))?;
        std::fs::write(place("machine.json"), format!("{machine:#}\n"))?;
    }
    // All records of a case are written at once. If some are missing, the case is done again.
    let mut old: Vec<Record> = std::fs::read_to_string(place("records.jsonl")).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let all = cases(pilot)?;
    let complete = |id: &String| old.iter().filter(|r| r.id == *id).count() == Case::read(id).map_or(0, |c| ways(c.family).len());
    let done: BTreeSet<String> = all.iter().filter(|id| complete(id)).cloned().collect();
    old.retain(|r| done.contains(&r.id));
    let lines = |records: &[Record]| records.iter().map(|r| format!("{}\n", json!(r))).collect::<String>();
    std::fs::write(place("records.jsonl"), lines(&old))?;
    let mut out = std::fs::OpenOptions::new().append(true).open(place("records.jsonl"))?;

    for id in all.iter().filter(|id| !done.contains(*id)) {
        if began.elapsed() > most {
            println!("stopped before {id}; run the same again to go on");
            return Ok(());
        }
        if kib("/proc/meminfo", "MemAvailable").is_some_and(|free| free < runner::MEMORY) {
            return refuse(Code::TooLarge, format!("stopped before {id}: a process may take 512 MiB, and so much is not free. Run the same again to go on"));
        }
        let records = rounds(id, &ask)?;
        for r in records.iter().filter(|r| r.status != Status::Ok) {
            println!("{}: {}: {}: {}", r.id, r.way, crate::plan::text(&r.status), r.refusal.as_ref().map_or("", |r| &r.why));
        }
        out.write_all(lines(&records).as_bytes())?;
    }
    drop(out);
    ["working.out", "working.err"].iter().for_each(|name| drop(std::fs::remove_file(place(name))));
    let sums = Command::new("sha256sum").args(["machine.json", "manifest.json", "records.jsonl"]).current_dir(directory).output()?;
    if !sums.status.success() {
        return refuse(Code::Unsupported, "`sha256sum` did not work");
    }
    std::fs::write(place("hashes.txt"), sums.stdout)?;
    println!("{} cases are done, and written to {}", all.len(), directory.display());
    Ok(())
}

/// All ways of one case, one process after the other.
fn rounds(id: &str, ask: impl Fn(&str, &str) -> Outcome<Ended>) -> Outcome<Vec<Record>> {
    let load = || std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok();
    let part = |way: &str| -> Outcome<Record> {
        Ok(match ask(id, way)? {
            Ok(text) => serde_json::from_str(&text)?,
            Err((status, why)) => Record { status, refusal: Some(Refusal { code: Code::Unsupported, why }), ..blank(id, way) },
        })
    };
    let ways = ways(Case::read(id)?.family);
    let mut records = ways.iter().map(|way| Ok(Record { way: way.to_string(), ..part(&format!("{way}{COUNTED}"))? })).collect::<Outcome<Vec<_>>>()?;
    // The first way that has an answer is the one to compare with. That is `arrow`, if it can.
    if let Some((name, right)) = records.iter().find_map(|r| Some((r.way.clone(), r.answer_sum.clone()?))) {
        for r in records.iter_mut().filter(|r| r.way != name && r.answer_sum.is_some()) {
            r.compared_with = Some(name.clone());
            if r.answer_sum.as_ref() != Some(&right) {
                r.status = Status::Wrong;
                r.refusal = Some(Refusal { code: Code::Malformed, why: format!("not what `{name}` gives") });
            }
        }
    }
    for round in 0..SAMPLES {
        for place in 0..ways.len() {
            let k = (round + place) % ways.len();
            if records[k].status == Status::Ok {
                let new = part(ways[k])?;
                add(&mut records[k], new);
                if records[k].status == Status::Ok {
                    records[k].places.push(place);
                }
            }
        }
    }
    if let Some(r) = records.iter_mut().find(|r| r.way == "compiler" && r.status == Status::Ok) {
        match part(&format!("compiler{CHECKED}"))? {
            new if new.status == Status::Ok => add(r, new),
            // a check that does not end says nothing about the plan
            new => drop(r.left_out.insert(format!("check: {}", new.refusal.map_or(String::new(), |r| r.why)))),
        }
    }
    records.iter_mut().for_each(|r| r.load = load());
    Ok(records)
}

/// Put the times of one more process to a record.
fn add(record: &mut Record, new: Record) {
    let (old, times) = (&mut record.times, new.times);
    for (old, new) in [(&mut old.index, times.index), (&mut old.plan, times.plan), (&mut old.check, times.check), (&mut old.one, times.one), (&mut old.hundred, times.hundred)] {
        old.extend(new);
    }
    record.left_out.extend(new.left_out);
    record.checked = new.checked.or(record.checked.take());
    if new.status != Status::Ok {
        (record.status, record.refusal) = (new.status, new.refusal);
    }
}

/// A pilot without processes of its own, for tests of what reads a run.
#[cfg(test)]
pub fn pilot_here(directory: &Path) -> Outcome<()> {
    gather(directory, true, |id, way| Ok(Ok(json!(measured(id, way)?).to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::{composed, positive};

    #[test]
    fn what_is_kept_back_cannot_be_made() {
        if manifest().unwrap()["frozen"] == json!(true) {
            return;
        }
        for id in cases(false).unwrap() {
            let case = Case::read(&id).unwrap();
            assert!(case.allowed().is_err() && case.tables().is_err() && case.edges().is_err(), "{id}");
            assert!(measure(&id, "arrow").is_err() && one(&id, "arrow").is_err());
        }
        for id in ["product/two/n9/s900", "product/two/n8/s899", "parts/chain/n9/s900"] {
            assert!(Case::read(id).unwrap().allowed().is_err());
        }
        for id in ["product/two/n08/s900", "product/two/n0/s900", "product/chain/n8/s900", "product/two/n8", ""] {
            assert!(Case::read(id).is_err(), "{id}");
        }
    }

    #[test]
    fn the_cases_look_as_they_say() {
        for id in cases(true).unwrap() {
            let case = Case::read(&id).unwrap();
            if case.family == "parts" {
                assert_eq!(case.edges().unwrap().len(), 7);
                continue;
            }
            let [first, next] = case.tables().unwrap();
            let count = |a: &Arrow| a.kernel().rows().iter().map(|r| positive(r).count()).collect::<Vec<_>>();
            let want = match case.shape {
                "one" => [1, 1],
                "two" | "quarter" | "even" => [2, 2],
                "spread" => [2, 4],
                _ => [8, 8],
            };
            assert_eq!([count(&first), count(&next)], want.map(|n| vec![n; 8]), "{id}");
            let full = composed(&first, &next).unwrap().iter().all(|r| r.len() == 8);
            assert!(full || !["spread", "dense"].contains(&case.shape), "{id}");
            assert_eq!(case.tables().unwrap(), [first, next]);
        }
    }

    /// What goes wrong in one way stays with that way, and is said.
    #[test]
    fn a_way_that_ends_badly_has_a_record_too() {
        let id = "parts/islands/n8/s900";
        let ways = ways("parts");
        let tries = std::cell::Cell::new(0);
        let ask = |id: &str, way: &str| {
            let mut found = measured(id, way)?;
            if way == ways[1] {
                tries.set(tries.get() + 1);
                if tries.get() == 3 {
                    return Ok(Err((Status::TimedOut, "stopped".into())));
                }
            }
            if way == format!("{}{COUNTED}", ways[2]) {
                found.answer_sum = Some("another".into());
            }
            Ok(Ok(json!(found).to_string()))
        };
        let records = rounds(id, ask).unwrap();
        assert_eq!(records.iter().map(|r| r.way.as_str()).collect::<Vec<_>>(), ways);
        for (k, r) in records.iter().enumerate() {
            let (status, samples) = [(Status::Ok, SAMPLES), (Status::TimedOut, 2), (Status::Wrong, 0)][if k < 3 { k } else { 0 }];
            assert_eq!((r.status, r.times.one.len(), r.refusal.is_none()), (status, samples, status == Status::Ok), "{}", r.way);
            // every round starts with another way
            assert_eq!(r.places, (0..samples).map(|round| (k + ways.len() - round) % ways.len()).collect::<Vec<_>>());
        }
        assert_eq!(tries.get(), 3);
    }
}
