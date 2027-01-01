//! Runs: every case in every way, one after the other, and each in a process of its own but for clouds.
//!
//! A run writes to a new directory:
//!
//! | file | what |
//! |---|---|
//! | `manifest.json` | what was fixed before. `later` also writes `later.json`, which was not |
//! | `machine.json` | tools, revision, sums of [`SOURCES`], how it was started and how to do one case again |
//! | `inputs.jsonl` | for each case the sum of what was given to all ways |
//! | `records.jsonl` | one [`Record`] for each case and way |
//! | `proofs/` | the proof of the first question of a case, for the ways of the compiler, unless it is too long. `compile_exactly replay FILE` can check it too |
//! | `blocks/` | for the same files the block of each state, or `null`, which the proof does not have |
//! | `hashes.txt` | at the end, the sums of all other files, in the format of `sha256sum` |
//!
//! Without `hashes.txt` a run is not finished. The same command goes on with it, from the first case that
//! is not written yet, if the program is the same. A run that is finished is never written to, and
//! neither is a directory with anything else in it.
//!
//! **Clouds** are done in the process of the run. All ways and all clouds need what was learned from the
//! clouds of `train`, and to learn it again takes a hundred times as long as to use it. What a way may
//! look at is limited by the `search` of the manifest and not by a clock. If one breaks, the run stops.
//!
//! For everything else `runner::process` of `compile_exactly` starts this program again as `measure CASE WAY` with one
//! thread, 60 s and 512 MiB, and says how it ended. For the way that counts, `, counted` is put after
//! the name. All cases have one process that counts for each way. The cases of `cost` then have seven
//! rounds. In a round each way has one process and gives one time of each kind, and each round starts
//! with the next way, so that what is slow for a while hits all of them. A way that says no, breaks or
//! is stopped is not tried again.
//!
//! | time | what |
//! |---|---|
//! | `prepare` | lists, tables, whole numbers, or fewer states with all checks of them |
//! | `plan` | only for the compiler: its plan for the first question |
//! | `one` | the first use of what is ready |
//! | `hundred` | 100 uses, with `one` as the first. If there are more questions they take turns, and what belongs to one question is made again |
//! | `prove`, `check` | a proof for the first question with its own plan and use, and the separate check, with the bridge if there are fewer states |
//! | `proofs` | both, for all questions |

use crate::plan::{refuse, Code, Outcome, Refusal};
use crate::record::{cases, later, manifest, Case, Record, LATER};
use crate::runner::{self, sha256, Status};
use crate::{compiler::{self, Kept}, fragments, observations};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

/// What a run is made from, for the sums in `machine.json` and for tests that read the source.
pub const SOURCES: [(&str, &str); 13] = [
    ("bench.rs", include_str!("bench.rs")),
    ("compiler.rs", include_str!("compiler.rs")),
    ("family.rs", include_str!("family.rs")),
    ("fragments.rs", include_str!("fragments.rs")),
    ("inference.rs", include_str!("inference.rs")),
    ("later.json", include_str!("later.json")),
    ("main.rs", include_str!("main.rs")),
    ("manifest.json", include_str!("manifest.json")),
    ("observations.rs", include_str!("observations.rs")),
    ("oracle.rs", include_str!("oracle.rs")),
    ("record.rs", include_str!("record.rs")),
    ("search.rs", include_str!("search.rs")),
    ("summarize.py", include_str!("summarize.py")),
];

/// The files of `compile_exactly` that are used here, as they are.
const COMPILER: [(&str, &str); 5] = [
    ("compile_exactly/bench.rs", include_str!("../compile_exactly/bench.rs")),
    ("compile_exactly/expr.rs", include_str!("../../../iprob-compiler/src/expr.rs")),
    ("compile_exactly/finite.rs", include_str!("../../../iprob-compiler/src/finite.rs")),
    ("compile_exactly/plan.rs", include_str!("../../../iprob-compiler/src/plan.rs")),
    ("compile_exactly/verify.rs", include_str!("../../../iprob-compiler/src/verify.rs")),
];

const COUNTED: &str = ", counted";
const PARTS: [&str; 2] = ["proofs", "blocks"];
const SAMPLES: usize = 7;

/// The start of the line of `file` after `name`, where Linux has it.
fn said(file: &str, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    Some(text.lines().find_map(|line| line.strip_prefix(name))?.trim_start_matches([' ', '\t', ':']).to_string())
}

fn kib(file: &str, name: &str) -> Option<u64> {
    said(file, name)?.split_whitespace().next()?.parse().ok()
}

/// The most memory that this process has had, in KiB.
pub fn peak() -> Option<u64> {
    kib("/proc/self/status", "VmHWM")
}

/// The ways of a case: those of its shape if it has its own, or else those of its family. Cases of
/// `later` have others.
pub fn ways(case: &Case) -> Outcome<Vec<String>> {
    let plan = if case.seed >= LATER { later()? } else { manifest()? };
    let all = &plan["ways"];
    let own = &all[format!("{}/{}", case.family, case.shape)];
    Ok(serde_json::from_value(if own.is_null() { &all[case.family] } else { own }.clone())?)
}

/// What a process has to say besides the record.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct More {
    /// The `sha256` of what was given, or `null` if the client does not show it.
    inputs: Option<String>,
    proof: Option<Kept>,
}

/// One case in one way. A refusal of the way is a result and is in the record. A case that may not be
/// made, or a way that does not exist, is an error.
fn measured(id: &str, way: &str) -> Outcome<(Record, More)> {
    let case = Case::read(id)?;
    case.allowed()?;
    let (name, counted) = way.strip_suffix(COUNTED).map_or((way, false), |name| (name, true));
    if !ways(&case)?.iter().any(|w| w == name) {
        return refuse(Code::Malformed, format!("there is no way `{name}` for `{id}`"));
    }
    let (mut record, mut more) = (Record::new(id, name), More::default());
    record.start_kib = peak();
    let done = match case.family {
        "demo" => crate::replayed(&case, name, &mut record),
        "cloud" => fragments::run(&case, name, &mut record),
        "observed" => observations::run(&case, name, &mut record),
        _ => compiler::run(&case, name, counted, &mut record).map(|proof| more.proof = proof),
    };
    // clouds share a process, so its memory is that of no single one
    match case.family {
        "cloud" => record.start_kib = None,
        "cost" => {}
        _ => record.peak_kib = peak(),
    }
    match done {
        Ok(()) => record.answer_sum = record.answer_sum.or(record.answer.as_ref().map(|a| sha256(&a.to_string())).transpose()?),
        Err(why) => record = Record::without(id, name, Status::Refused, why),
    }
    if counted {
        // after the memory was taken, as this makes the case once more
        more.inputs = match case.family {
            "cost" => compiler::inputs(&case).ok(),
            "cloud" => fragments::cloud(&case).ok().map(|cloud| json!([cloud.points, cloud.truth])),
            _ => None,
        }
        .map(|given| sha256(&given.to_string()))
        .transpose()?;
    }
    record.check()?;
    Ok((record, more))
}

/// The same in this process, as a process would have said it.
fn here(id: &str, way: &str) -> Outcome<Ended> {
    let (record, more) = measured(id, way)?;
    Ok(Ok(format!("{}\n{}\n", json!(record), json!(more))))
}

/// What a run starts for each of its measurements. Prints a [`Record`], and [`More`] on the next line.
pub fn measure(id: &str, way: &str) -> Outcome<()> {
    let (record, more) = measured(id, way)?;
    println!("{}\n{}", json!(record), json!(more));
    Ok(())
}

/// One case again, for a person, with the answer and the counts. It ends with an error if there is
/// no result.
pub fn one(id: &str, way: &str) -> Outcome<()> {
    let counted = if way.ends_with(COUNTED) { way.to_string() } else { format!("{way}{COUNTED}") };
    let record = measured(id, &counted)?.0;
    println!("{}", json!(record));
    record.refusal.map_or(Ok(()), Err)
}

// ------------------------------------------------------------------ all processes

/// How a process ended: what it printed, or the reason why there is nothing.
type Ended = Result<String, (Status, String)>;

/// The machine, the tools and the version. `null` for what cannot be found out.
fn machine(part: &str) -> Outcome<Value> {
    let tell = |program: &str, words: &[&str]| {
        let out = Command::new(program).args(words).output().ok()?;
        out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
    };
    let program = std::env::current_exe()?;
    let sums = SOURCES.iter().chain(&COMPILER).map(|(name, text)| Ok((name.to_string(), json!(sha256(text)?)))).collect::<Outcome<serde_json::Map<_, _>>>()?;
    let call = "cargo run --release -p iprob --example learning_partitions --";
    Ok(json!({
        "part": part,
        "cpu": said("/proc/cpuinfo", "model name"),
        "threads_of_the_machine": std::thread::available_parallelism().ok().map(usize::from),
        "threads_used": 1,
        "memory": said("/proc/meminfo", "MemTotal"),
        "memory_free_at_the_start": said("/proc/meminfo", "MemAvailable"),
        "system": tell("uname", &["-sr"]),
        "toolchain": tell("rustc", &["-V"]),
        "release_build": !cfg!(debug_assertions),
        "revision": tell("git", &["rev-parse", "HEAD"]),
        "changed_since_the_revision": tell("git", &["status", "--porcelain"]).map(|text| text.lines().count()),
        "program": tell("sha256sum", &[&program.to_string_lossy()]).and_then(|line| Some(line.split_whitespace().next()?.to_string())),
        "sources": sums,
        "seeds": { "used": if part == "later" { later()?["cases"].clone() } else { manifest()?[part].clone() }, "training": manifest()?["train"] },
        "commands": {
            "this": format!("{call} {} DIR", if part == "confirm" { "run" } else { part }),
            "one_case": format!("{call} one CASE WAY"),
            "one_process": format!("{call} measure CASE WAY, or \"WAY{COUNTED}\""),
            "check": format!("{call} verify DIR"),
        },
    }))
}

/// All cases of `pilot`, `confirm` or `later`, into a new directory. The demo is not in a run: `check`
/// has it.
pub fn run(directory: &Path, part: &str) -> Outcome<()> {
    gather(directory, part, &cases(part)?, |id, way| apart(directory, id, way))
}

/// Clouds in this process, as it has learned already. All others get one of their own, with its limits.
fn apart(directory: &Path, id: &str, way: &str) -> Outcome<Ended> {
    if id.starts_with("cloud/") { here(id, way) } else { runner::process(directory, id, way) }
}

/// The same for some cases, with `ask` for one process. A test can do the work in its own process.
fn gather(directory: &Path, part: &str, all: &[String], ask: impl Fn(&str, &str) -> Outcome<Ended>) -> Outcome<()> {
    let fixed = manifest()?;
    if part == "confirm" && fixed["frozen"] != json!(true) {
        return refuse(Code::Unsupported, "the manifest is not frozen, so the full run may not start");
    }
    let place = |name: &str| directory.join(name);
    if place("hashes.txt").exists() {
        return refuse(Code::Malformed, "this run is finished; give a new directory");
    }
    let machine = machine(part)?;
    if place("machine.json").exists() {
        let old: Value = serde_json::from_str(&std::fs::read_to_string(place("machine.json"))?)?;
        if ["part", "program", "sources"].iter().any(|k| old[k] != machine[k]) {
            return refuse(Code::Malformed, "that directory has a run of another version of this program");
        }
    } else {
        std::fs::create_dir_all(directory)?;
        if std::fs::read_dir(directory)?.next().is_some() {
            return refuse(Code::Malformed, "that directory is not empty");
        }
        PARTS.iter().try_for_each(|part| std::fs::create_dir(place(part)))?;
        std::fs::write(place("manifest.json"), include_str!("manifest.json"))?;
        if part == "later" {
            std::fs::write(place("later.json"), include_str!("later.json"))?;
        }
        std::fs::write(place("machine.json"), format!("{machine:#}\n"))?;
    }
    // All records of a case are written at once, and what was given after them. If that is missing the
    // case is done again.
    let lines = |name: &str| -> Vec<String> { std::fs::read_to_string(place(name)).unwrap_or_default().lines().map(String::from).collect() };
    let given: Vec<String> = lines("inputs.jsonl").into_iter().filter(|l| serde_json::from_str::<Value>(l).is_ok()).collect();
    let done: BTreeSet<String> = given.iter().filter_map(|l| Some(serde_json::from_str::<Value>(l).ok()?["id"].as_str()?.to_string())).collect();
    let old: Vec<String> = lines("records.jsonl").into_iter().filter(|l| serde_json::from_str::<Record>(l).is_ok_and(|r| done.contains(&r.id))).collect();
    let text = |lines: &[String]| lines.iter().map(|l| format!("{l}\n")).collect::<String>();
    std::fs::write(place("inputs.jsonl"), text(&given))?;
    std::fs::write(place("records.jsonl"), text(&old))?;
    let put = |name: &str, more: &str| -> Outcome<()> { Ok(std::fs::OpenOptions::new().append(true).open(place(name))?.write_all(more.as_bytes())?) };

    for id in all.iter().filter(|id| !done.contains(*id)) {
        if kib("/proc/meminfo", "MemAvailable").is_some_and(|free| free < runner::MEMORY) {
            return refuse(Code::TooLarge, format!("stopped before {id}: a process may take 512 MiB, and so much is not free. Run the same again to go on"));
        }
        let (records, inputs, proofs) = rounds(id, &ask)?;
        for r in records.iter().filter(|r| r.status != Status::Ok) {
            println!("{}: {}: {}: {}", r.id, r.way, crate::plan::text(&r.status), r.refusal.as_ref().map_or("", |r| &r.why));
        }
        for (way, proof) in proofs {
            let name = file(id, &way);
            std::fs::write(place(PARTS[0]).join(&name), format!("{}\n", proof.proof))?;
            std::fs::write(place(PARTS[1]).join(&name), format!("{}\n", json!(proof.blocks)))?;
        }
        put("records.jsonl", &records.iter().map(|r| format!("{}\n", json!(r))).collect::<String>())?;
        put("inputs.jsonl", &format!("{}\n", json!({ "id": id, "sha256": inputs })))?;
    }
    ["working.out", "working.err"].iter().for_each(|name| drop(std::fs::remove_file(place(name))));
    std::fs::write(place("hashes.txt"), sums(directory)?)?;
    println!("{} cases are done, and written to {}", all.len(), directory.display());
    Ok(())
}

fn file(id: &str, way: &str) -> String {
    format!("{}.{}.json", id.replace('/', "_"), way.replace(", ", "_"))
}

/// The sums of all files of a run but `hashes.txt`, as `sha256sum` writes them.
fn sums(directory: &Path) -> Outcome<String> {
    let mut names: Vec<String> = ["inputs.jsonl", "machine.json", "manifest.json", "records.jsonl"].map(String::from).into();
    names.extend(directory.join("later.json").exists().then(|| "later.json".into()));
    for part in PARTS {
        let mut all = std::fs::read_dir(directory.join(part))?.map(|f| Ok(format!("{part}/{}", f?.file_name().to_string_lossy()))).collect::<Outcome<Vec<_>>>()?;
        all.sort();
        names.extend(all);
    }
    let out = Command::new("sha256sum").args(&names).current_dir(directory).output()?;
    if !out.status.success() {
        return refuse(Code::Unsupported, format!("`sha256sum` did not work: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into())
}

const FULL: &str = "it needs more than the 512 MiB that a process may take";

/// A process that breaks and one that wants too much memory end in the same way, and only what was
/// printed tells them apart. The second one met a limit, and nothing is known to be wrong.
fn without(id: &str, way: &str, (status, why): (Status, String)) -> Record {
    if status == Status::Failed && why.contains("memory allocation of ") {
        return Record::without(id, way, Status::Refused, Refusal { code: Code::TooLarge, why: FULL.into() });
    }
    Record::without(id, way, status, Refusal { code: Code::Unsupported, why })
}

/// A record from its text. Read directly, a float can be off in its last digit. A `Value` keeps the
/// digits, and then the number is the one that was written.
fn recorded(text: &str) -> Outcome<Record> {
    Ok(serde_json::from_value(serde_json::from_str(text)?)?)
}

/// What a process said, or the record of how it ended.
fn read(id: &str, way: &str, ended: Ended) -> Outcome<(Record, More)> {
    Ok(match ended {
        Ok(text) => {
            let mut lines = text.lines();
            let mut next = || lines.next().unwrap_or_default();
            (recorded(next())?, serde_json::from_str(next())?)
        }
        Err(ended) => (without(id, way, ended), More::default()),
    })
}

type Done = (Vec<Record>, Option<String>, Vec<(String, Kept)>);

/// All ways of one case, one process after the other.
fn rounds(id: &str, ask: impl Fn(&str, &str) -> Outcome<Ended>) -> Outcome<Done> {
    let load = || std::fs::read_to_string("/proc/loadavg").ok()?.split_whitespace().next()?.parse().ok();
    let part = |name: &str, way: &str| read(id, name, ask(id, way)?);
    let case = Case::read(id)?;
    let ways = ways(&case)?;
    let (mut records, mut inputs, mut proofs) = (vec![], None, vec![]);
    for way in &ways {
        let (record, more) = part(way, &format!("{way}{COUNTED}"))?;
        if let (Some(old), Some(new)) = (&inputs, &more.inputs) {
            if old != new {
                return refuse(Code::Malformed, format!("{id}: the ways were not given the same"));
            }
        }
        inputs = inputs.or(more.inputs);
        proofs.extend(more.proof.map(|proof| (way.clone(), proof)));
        records.push(record);
    }
    // The first way that has an answer is the one to compare with. For clouds each way has its own.
    let right = records.iter().find_map(|r| Some((r.way.clone(), r.answer_sum.clone()?)));
    if let Some((name, right)) = right.filter(|_| ["cost", "observed"].contains(&case.family)) {
        for r in records.iter_mut().filter(|r| r.way != name && r.answer_sum.is_some()) {
            r.compared_with = Some(name.clone());
            if r.answer_sum.as_ref() != Some(&right) {
                r.status = Status::Wrong;
                r.refusal = Some(Refusal { code: Code::Malformed, why: format!("not what `{name}` gives") });
            }
        }
    }
    for round in 0..if case.family == "cost" { SAMPLES } else { 0 } {
        for place in 0..ways.len() {
            let k = (round + place) % ways.len();
            if records[k].status != Status::Ok {
                continue;
            }
            let new = part(&ways[k], &ways[k])?.0;
            let old = &mut records[k];
            for (name, times) in new.times {
                old.times.entry(name).or_default().extend(times);
            }
            old.left_out.extend(new.left_out);
            if new.status != Status::Ok {
                (old.status, old.refusal) = (new.status, new.refusal);
            }
        }
    }
    records.iter_mut().for_each(|r| r.load = load());
    Ok((records, inputs, proofs))
}

// ------------------------------------------------------------------ a run once more

/// Check a finished run: that no file has changed, that no case is missing or there twice, every proof,
/// and every result by doing it again. `seconds` is for how long to do that: what is left then is said
/// and is not a fault. What the right answers are has to be worked out somewhere else.
pub fn again(directory: &Path, seconds: Duration) -> Outcome<String> {
    // a process writes down what it says, and that has no place in a run which is finished
    let place = std::env::temp_dir().join(format!("learning-partitions-verify-{}", std::process::id()));
    std::fs::create_dir(&place)?;
    let done = checked_again(directory, seconds, &cases, |id, way| apart(&place, id, way));
    std::fs::remove_dir_all(&place)?;
    done
}

fn checked_again(directory: &Path, seconds: Duration, planned: &dyn Fn(&str) -> Outcome<Vec<String>>, ask: impl Fn(&str, &str) -> Outcome<Ended>) -> Outcome<String> {
    let text = |name: &str| Outcome::Ok(std::fs::read_to_string(directory.join(name))?);
    let no = |why: String| refuse(Code::Malformed, why);
    if text("hashes.txt")? != sums(directory)? {
        return no("a file has changed since the run".into());
    }
    let fixed = manifest()?;
    let then: Value = serde_json::from_str(&text("machine.json")?)?;
    let part = then["part"].as_str().unwrap_or("?");
    if serde_json::from_str::<Value>(&text("manifest.json")?)? != fixed || part == "later" && serde_json::from_str::<Value>(&text("later.json")?)? != later()? {
        return no("the run has another manifest than this program".into());
    }
    if then["sources"] != machine(part)?["sources"] {
        return no("the run was made by another version of this program".into());
    }
    let mut records = BTreeMap::new();
    for line in text("records.jsonl")?.lines() {
        let mut record = recorded(line)?;
        record.check()?;
        // the block of every point of every cloud is a lot to keep, and `oracle` held it against its sum
        if record.id.starts_with("cloud/") {
            record.answer = None;
        }
        let key = (record.id.clone(), record.way.clone());
        if records.insert(key.clone(), record).is_some() {
            return no(format!("{}: {} is there twice", key.0, key.1));
        }
    }
    let mut given = BTreeMap::new();
    for line in text("inputs.jsonl")?.lines() {
        let one: Value = serde_json::from_str(line)?;
        if given.insert(one["id"].as_str().unwrap_or_default().to_string(), one["sha256"].clone()).is_some() {
            return no(format!("what was given to {} is there twice", one["id"]));
        }
    }
    let (began, mut left, mut stopped, mut proofs, mut long, count) = (Instant::now(), 0, 0, 0, 0, records.len());
    // the first seed of everything, then the second one, so that all shapes and sizes have their turn
    let mut all = planned(part)?.into_iter().map(|id| Case::read(&id)).collect::<Outcome<Vec<_>>>()?;
    all.sort_by_key(|case| case.seed % 100);
    for case in all {
        let id = case.id.clone();
        let Some(given) = given.remove(&id) else { return no(format!("{id}: what was given is missing")) };
        for way in ways(&case)? {
            let Some(old) = records.remove(&(id.clone(), way.clone())) else { return no(format!("{id}: {way} is missing")) };
            if old.status == Status::Ok && case.family == "cost" && ["prepare", "one"].iter().any(|t| old.times.get(*t).is_none_or(|t| t.len() != SAMPLES)) {
                return no(format!("{id}: {way} does not have {SAMPLES} times"));
            }
            let name = file(&id, &way);
            if directory.join(PARTS[0]).join(&name).exists() {
                let part = |k: usize| Outcome::Ok(serde_json::from_str::<Value>(&text(&format!("{}/{name}", PARTS[k]))?)?);
                let kept = Kept { proof: part(0)?, blocks: serde_json::from_value(part(1)?)? };
                let done = compiler::recheck(&case, &way, &kept).map_err(|why| Refusal { why: format!("{id}: {way}: {}", why.why), ..why })?;
                if done != old.checked.is_some() {
                    return no(format!("{id}: {way}: its proof was {} in the run", if done { "not checked" } else { "checked" }));
                }
                proofs += 1;
                long += usize::from(!done);
            }
            // a way that was stopped may get to the end this time, and that says nothing
            if [Status::TimedOut, Status::Failed].contains(&old.status) || old.refusal.as_ref().is_some_and(|r| r.why == FULL) {
                stopped += 1;
                continue;
            }
            if began.elapsed() > seconds {
                left += 1;
                continue;
            }
            let (mut new, more) = read(&id, &way, ask(&id, &format!("{way}{COUNTED}"))?)?;
            // this time it met a limit, and that says nothing either
            if new.status == Status::TimedOut || new.refusal.as_ref().is_some_and(|r| r.why == FULL) {
                stopped += 1;
                continue;
            }
            if case.family == "cloud" {
                new.answer = None;
            }
            if new.status == Status::Ok && json!(more.inputs) != given {
                return no(format!("{id}: something else was given"));
            }
            let same = |r: &Record| (r.refusal.clone(), r.reach.clone(), r.weights.clone(), r.answer.clone(), r.answer_sum.clone(), r.counts.clone(), r.metrics.clone(), r.checked.clone());
            if old.status == Status::Ok && same(&old) != same(&new) || old.status == Status::Refused && new.status == Status::Ok {
                return no(format!("{id}: {way} does not come out the same again"));
            }
        }
    }
    if let Some((id, way)) = records.keys().next() {
        return no(format!("{id}: {way} was not to be done"));
    }
    if PARTS.iter().any(|part| std::fs::read_dir(directory.join(part)).map_or(0, |all| all.count()) != proofs) {
        return no("there is a proof of no case, or one without its blocks".into());
    }
    Ok(format!("{count} records, {} of them done again with the same result, {left} not for lack of time, {stopped} not because they had been stopped or broke, {} proofs checked, and {long} too long for the checker", count - left - stopped, proofs - long))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// A directory of this test process. It is gone afterwards also if the test fails.
    struct Fresh(std::path::PathBuf);

    impl Fresh {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("learning-partitions-{name}-{}", std::process::id()));
            drop(std::fs::remove_dir_all(&path));
            Self(path)
        }
    }

    impl Drop for Fresh {
        fn drop(&mut self) {
            drop(std::fs::remove_dir_all(&self.0));
        }
    }

    fn frozen() -> bool {
        manifest().unwrap()["frozen"] == json!(true)
    }

    #[test]
    fn what_is_kept_back_is_not_run() {
        if frozen() {
            return;
        }
        let new = Fresh::new("kept-back");
        assert!(run(&new.0, "confirm").is_err() && !new.0.exists());
        for id in cases("confirm").unwrap() {
            let way = &ways(&Case::read(&id).unwrap()).unwrap()[0];
            assert!(measured(&id, way).is_err() && measure(&id, &format!("{way}{COUNTED}")).is_err() && one(&id, way).is_err(), "{id}");
        }
    }

    #[test]
    fn a_run_is_not_written_over_and_every_change_is_found() {
        let new = Fresh::new("changes");
        let all: Vec<String> = ["cost/sparse/n4/s911", "cost/pair/n4/s910", "cost/sparse/n4/s910"].map(String::from).into();
        let long = Duration::from_secs(600);
        std::fs::create_dir_all(&new.0).unwrap();
        std::fs::write(new.0.join("notes"), "mine").unwrap();
        assert!(gather(&new.0, "pilot", &all, here).unwrap_err().why.contains("not empty"));
        std::fs::remove_file(new.0.join("notes")).unwrap();
        // it stops in the second case, after the 24 processes of the first, and goes on from there
        let stops = Cell::new(40);
        let ask = |id: &str, way: &str| {
            stops.set(stops.get() - 1);
            if stops.get() == 0 { refuse(Code::Unsupported, "pulled the plug") } else { here(id, way) }
        };
        assert!(gather(&new.0, "pilot", &all, ask).is_err() && !new.0.join("hashes.txt").exists());
        gather(&new.0, "pilot", &all, |id, way| if id == all[0] { panic!("it is done") } else { here(id, way) }).unwrap();
        assert!(gather(&new.0, "pilot", &all, here).unwrap_err().why.contains("finished"));
        let same = |_: &str| Ok(all.clone());
        println!("{}", checked_again(&new.0, long, &same, here).unwrap());

        // the sums are made to fit, so that something else has to find it
        let path = |name: &str| new.0.join(name);
        let text = std::fs::read_to_string(path("records.jsonl")).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let k = lines.iter().position(|l| l.contains("cost/pair") && l.contains("\"way\":\"indexed\"")).unwrap();
        let mut other: Vec<(String, &str)> = vec![
            (lines[1..].join("\n"), "is missing"),
            (format!("{text}{}", lines[0]), "there twice"),
            (text.replace("cost/sparse/n4/s910", "cost/sparse/n4/s912"), "is missing"),
        ];
        let mut wrong = |from: &str, to: &str, why| {
            assert!(lines[k].contains(from), "{from} is not in {}", lines[k]);
            let mut all: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
            all[k] = all[k].replacen(from, to, 1);
            other.push((all.join("\n"), why));
        };
        wrong("\"answer\":[[\"", "\"answer\":[[\"1", "come out the same");
        wrong("\"output\":", "\"output\":9", "come out the same");
        wrong("\"status\":\"ok\"", "\"status\":\"refused\"", "without its reason");
        wrong("\"one\":[", "\"one\":[1,", "does not have 7 times");
        for (bad, why) in other {
            std::fs::write(path("records.jsonl"), bad).unwrap();
            assert!(checked_again(&new.0, long, &same, here).unwrap_err().why.contains("has changed"));
            std::fs::write(path("hashes.txt"), sums(&new.0).unwrap()).unwrap();
            let found = checked_again(&new.0, long, &same, here).unwrap_err().why;
            assert!(found.contains(why), "{found}, and not {why}");
        }
        std::fs::write(path("records.jsonl"), &text).unwrap();
        // a changed proof
        let name = |part: &str| path(part).join("cost_pair_n4_s910.grouped_compiler.json");
        for (part, at, to) in [("blocks", "/0", json!(7)), ("blocks", "/0", json!(1)), ("blocks", "", Value::Null), ("proofs", "/question/outputs/0", json!("z")), ("proofs", "/answer/table/rows/0/0", json!("1/7"))] {
            let text = std::fs::read_to_string(name(part)).unwrap();
            let mut bad: Value = serde_json::from_str(&text).unwrap();
            assert_ne!(std::mem::replace(bad.pointer_mut(at).unwrap(), to.clone()), to);
            std::fs::write(name(part), bad.to_string()).unwrap();
            std::fs::write(path("hashes.txt"), sums(&new.0).unwrap()).unwrap();
            assert!(checked_again(&new.0, long, &same, here).unwrap_err().why.contains("grouped, compiler"), "{part}{at}");
            std::fs::write(name(part), text).unwrap();
        }
        // the proof of another case of the same shape
        std::fs::write(path("proofs/cost_pair_n4_s911.compiler.json"), "{}").unwrap();
        std::fs::write(path("hashes.txt"), sums(&new.0).unwrap()).unwrap();
        assert!(checked_again(&new.0, long, &same, here).unwrap_err().why.contains("a proof of no case"));
    }

    /// A metric is written down as it was, to the last digit.
    #[test]
    fn a_number_is_read_as_it_was_written() {
        let mut record = measured("cost/pair/n4/s910", "kept, counted").unwrap().0;
        for k in (1..2000).map(f64::from).chain([0.14005812125676823]) {
            let x = k / 2001.;
            record.metrics.insert("ari".into(), x);
            let text = json!(record).to_string();
            assert_eq!(recorded(&text).unwrap().metrics["ari"].to_bits(), x.to_bits());
        }
    }

    /// What goes wrong in one way stays with that way, and is said.
    #[test]
    fn a_way_that_ends_badly_has_a_record_too() {
        let tries = Cell::new(0);
        let ask = |id: &str, way: &str| {
            let (mut record, more) = measured(id, way)?;
            if way == "listed" {
                tries.set(tries.get() + 1);
                if tries.get() == 3 {
                    return Ok(Err((Status::TimedOut, "stopped".into())));
                }
            }
            if way == "kept, counted" {
                record.answer_sum = Some("another".into());
            }
            Ok(Ok(format!("{}\n{}", json!(record), json!(more))))
        };
        let (records, inputs, proofs) = rounds("cost/pair/n4/s910", ask).unwrap();
        for r in &records {
            let (status, samples) = match r.way.as_str() {
                "listed" => (Status::TimedOut, 2),
                "kept" => (Status::Wrong, 0),
                _ => (Status::Ok, SAMPLES),
            };
            assert_eq!((r.status, r.times.get("one").map_or(0, Vec::len), r.refusal.is_none()), (status, samples, status == Status::Ok), "{}", r.way);
            r.check().unwrap();
        }
        assert_eq!((tries.get(), inputs.map(|s| s.len())), (3, Some(64)));
        // no memory left is a limit, and any other end is a fault
        for (said, status, code) in [("memory allocation of 6 bytes failed", Status::Refused, Code::TooLarge), ("index out of bounds", Status::Failed, Code::Unsupported)] {
            let r = without("cost/pair/n4/s910", "kept", (Status::Failed, format!("signal: 6 (SIGABRT): {said}")));
            assert_eq!((r.status, r.refusal.unwrap().code), (status, code));
        }
        assert_eq!(proofs.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["compiler", "grouped, compiler"]);
    }
}
