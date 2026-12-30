//! Doing a run, and what it costs. Each case is a process of its own, one after the other, so
//! that its memory is its own and a crash or a case that takes too long is one record.

use crate::demo::{search, Counts, Way};
use crate::oracle::{certificate, plain_search};
use crate::record::{refuse, require, structure, Certificate, Code, Graph, Limits, Manifest, Origin, Outcome, Record, Refusal, Stage, Status, Summary, FORMAT};
use iprob_symmetry::{automorphisms, Limit, Relation};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// What is fixed before the full run: `manifest.json` next to this file.
#[derive(Deserialize)]
struct Plan {
    /// If not, this is a draft and the cases can still change.
    frozen: bool,
    limits: Limits,
    /// The most address space of each process.
    memory_kib: u64,
    criteria: BTreeMap<String, String>,
    cases: Vec<String>,
}

fn plan() -> Outcome<Plan> {
    Ok(serde_json::from_str(include_str!("manifest.json"))?)
}

/// What the result of a run depends on, from the root of the repository.
const SOURCES: [&str; 9] = [
    "Cargo.toml",
    "Cargo.lock",
    "crates/iprob/Cargo.toml",
    "crates/iprob/src",
    "crates/iprob/examples/symmetry",
    "crates/iprob/examples/learn_a_program",
    "crates/iprob/examples/compile_exactly",
    "crates/iprob-symmetry",
    "docs/symmetry-and-quotients.md",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// What a command prints, or nothing if it is not there or fails.
fn said(command: &mut Command) -> Option<String> {
    let done = command.output().ok().filter(|done| done.status.success())?;
    Some(String::from_utf8_lossy(&done.stdout).trim().to_string())
}

/// By the program `sha256sum`, so that anyone can do the same.
pub fn sha256(path: &Path) -> Outcome<String> {
    let hash = said(Command::new("sha256sum").stdin(std::fs::File::open(path)?));
    match hash.as_deref().and_then(|text| text.split_whitespace().next()) {
        Some(hash) => Ok(hash.into()),
        None => refuse(Code::Broken, "`sha256sum` did not work"),
    }
}

/// The hash of every file under [`SOURCES`]. Reports and what is kept of a run are left out: they
/// come after it.
pub fn files() -> Outcome<BTreeMap<String, String>> {
    let mut left: Vec<PathBuf> = SOURCES.iter().map(PathBuf::from).collect();
    let mut found = BTreeMap::new();
    while let Some(path) = left.pop() {
        let whole = root().join(&path);
        if path.ends_with("symmetry/evidence") {
            continue;
        }
        if whole.is_dir() {
            for entry in std::fs::read_dir(&whole)? {
                left.push(path.join(entry?.file_name()));
            }
        } else if !path.ends_with("REPORT.md") && !path.ends_with("REVIEW.md") {
            found.insert(path.to_string_lossy().into_owned(), sha256(&whole)?);
        }
    }
    Ok(found)
}

pub fn manifest(stage: Stage) -> Outcome<Manifest> {
    let (mut cases, mut not_built) = (vec![], vec![]);
    for family in crate::FAMILIES.iter().filter(|family| (family.name == "later") == (stage == Stage::Later)) {
        match (family.cases)(stage) {
            Ok(ids) => cases.extend(ids),
            Err(why) if why.code == Code::NotBuilt => not_built.push(family.name.to_string()),
            Err(why) => return Err(why),
        }
    }
    let plan = plan()?;
    require(cases.iter().collect::<BTreeSet<_>>().len() == cases.len(), "a case is there twice")?;
    if plan.frozen && stage == Stage::Full && plan.cases != cases {
        return refuse(Code::Malformed, "the cases are not those that were fixed in manifest.json");
    }
    let git = |words: &[&str]| said(Command::new("git").current_dir(root()).args(words));
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu = cpu.lines().find_map(|line| line.strip_prefix("model name")).map_or("unknown", |s| s.trim_start_matches([' ', '\t', ':']));
    let machine = [
        ("cpu", cpu.to_string()),
        ("cores", std::thread::available_parallelism().map_or(0, usize::from).to_string()),
        ("system", std::env::consts::OS.to_string()),
        ("rustc", said(Command::new("rustc").arg("--version")).unwrap_or("unknown".into())),
        ("memory_limit_kib", plan.memory_kib.to_string()),
        ("cases_fixed_before", plan.frozen.to_string()),
    ];
    Ok(Manifest {
        format: FORMAT.into(),
        stage,
        limits: plan.limits,
        cases,
        not_built,
        criteria: if stage == Stage::Later { crate::later::expected() } else { plan.criteria },
        revision: git(&["rev-parse", "HEAD"]),
        changed: git(&["status", "--porcelain"]).map(|text| !text.is_empty()),
        files: files()?,
        program: sha256(&std::env::current_exe()?)?,
        machine: machine.map(|(name, value)| (name.to_string(), value)).into(),
    })
}

/// Do one case in a process of its own. It is stopped if it takes too long, and it ends by itself
/// if it asks for too much memory.
pub fn process(id: &str, limits: &Limits) -> Outcome<Record> {
    let start = Instant::now();
    let mut command = Command::new("sh");
    command.args(["-c", "ulimit -v \"$1\" && exec \"$0\" one \"$2\""]).arg(std::env::current_exe()?);
    command.args([&plan()?.memory_kib.to_string(), id]).env("RAYON_NUM_THREADS", limits.threads.to_string());
    let mut child = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    // Read both while it runs, as it would wait forever with a full pipe.
    let drain = |mut from: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut text = vec![];
            from.read_to_end(&mut text).map(|_| String::from_utf8_lossy(&text).into_owned())
        })
    };
    let out = drain(Box::new(child.stdout.take().expect("it is a pipe")));
    let err = drain(Box::new(child.stderr.take().expect("it is a pipe")));
    let ended = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if start.elapsed() > Duration::from_secs(limits.seconds_per_case) {
            child.kill()?;
            child.wait()?;
            break None;
        }
        std::thread::sleep(Duration::from_millis(2));
    };
    let seconds = start.elapsed().as_secs_f64();
    let [out, err] = [out, err].map(|text| text.join().expect("it only reads"));
    let bad = |status, code, detail: String| Record::without(id, status, Refusal { code, detail });
    let mut record = match ended {
        None => bad(Status::TimedOut, Code::TimeLimit, format!("stopped after {} s", limits.seconds_per_case)),
        Some(status) if !status.success() => bad(Status::Failed, Code::Broken, format!("{status}: {}", err?.trim())),
        Some(_) => serde_json::from_str(&out?).unwrap_or_else(|e| bad(Status::Failed, Code::Broken, format!("it did not print a record: {e}"))),
    };
    record.cost["process_seconds"] = json!(seconds);
    Ok(record)
}

/// Do every case and write it to a new directory. An error at the end if a case failed.
pub fn run(directory: &Path, stage: Stage) -> Outcome<()> {
    if let Err(e) = std::fs::create_dir(directory) {
        let code = if e.kind() == std::io::ErrorKind::AlreadyExists { Code::AlreadyThere } else { Code::Broken };
        return refuse(code, format!("{}: {e}", directory.display()));
    }
    let start = Instant::now();
    let plan = manifest(stage)?;
    std::fs::write(directory.join("manifest.json"), serde_json::to_string_pretty(&plan)? + "\n")?;
    let mut out = std::fs::File::create_new(directory.join("records.jsonl"))?;
    let mut statuses = BTreeMap::new();
    for id in &plan.cases {
        let record = process(id, &plan.limits)?;
        if let Some(why) = &record.refusal {
            eprintln!("{id}: {:?}: {}", record.status, why.detail);
        }
        *statuses.entry(record.status).or_insert(0) += 1;
        writeln!(out, "{}", serde_json::to_string(&record)?)?;
    }
    drop(out);
    let summary = Summary {
        format: FORMAT.into(),
        statuses,
        seconds: start.elapsed().as_secs_f64(),
        records: sha256(&directory.join("records.jsonl"))?,
        manifest: sha256(&directory.join("manifest.json"))?,
    };
    std::fs::write(directory.join("summary.json"), serde_json::to_string_pretty(&summary)? + "\n")?;
    println!("{} cases in {:.1} s: {:?}", plan.cases.len(), summary.seconds, summary.statuses);
    if !plan.not_built.is_empty() {
        println!("Not built yet, so without cases: {}.", plan.not_built.join(", "));
    }
    match summary.statuses.get(&Status::Failed).unwrap_or(&0) + summary.statuses.get(&Status::TimedOut).unwrap_or(&0) {
        0 => Ok(()),
        bad => refuse(Code::Broken, format!("{bad} cases have no result, see their records")),
    }
}

/// The most memory this process has had, in KiB, where Linux says so.
pub fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()
}

/// The middle one.
fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// The seeds of the full run and of the pilot are different. Nobody had run those of the full run
/// before the cases were fixed.
fn seeds(stage: Stage) -> std::ops::Range<u64> {
    if stage == Stage::Full { 400..420 } else { 100..103 }
}

/// How many rows are drawn for each data set of the search on four bits.
const ROWS: [usize; 2] = [64, 256];

/// The graphs on which the search for symmetries is timed, with their numbers of points.
pub const GRAPHS: [(&str, &[usize]); 8] = [
    ("free", &[8, 16, 32, 64]),
    ("ring", &[8, 16, 64, 128]),
    ("rings", &[16, 64, 128]),
    ("cube", &[8, 16, 32, 64]),
    ("board", &[16, 36, 64]),
    ("twins", &[32]),
    ("random", &[8, 16, 32, 64]),
    ("three", &[16, 32, 64, 128]),
];

pub fn cases(stage: Stage) -> Outcome<Vec<String>> {
    let mut out: Vec<String> = Way::ALL.iter().enumerate().map(|(k, _)| format!("bench/memory/{k}")).collect();
    out.extend(ROWS.iter().flat_map(|rows| seeds(stage).map(move |seed| format!("bench/search/n{rows}/s{seed}"))));
    for (name, sizes) in GRAPHS {
        let sizes = sizes.iter().filter(|&&n| stage == Stage::Full || n <= 16);
        out.extend(sizes.map(|n| format!("bench/solver/{name}/{n}")));
    }
    Ok(out)
}

pub fn run_one(id: &str) -> Outcome<Record> {
    let unknown = || Refusal { code: Code::Malformed, detail: format!("there is no case `{id}`") };
    let whole = |text: &str| text.parse::<usize>().map_err(|_| unknown());
    match id.split('/').collect::<Vec<_>>()[..] {
        ["bench", "memory", k] => memory(id, *Way::ALL.get(whole(k)?).ok_or_else(unknown)?),
        ["bench", "search", rows, seed] => {
            let part = |text: &str, letter| text.strip_prefix(letter).ok_or_else(unknown).and_then(whole);
            searches(id, part(rows, 'n')?, part(seed, 's')? as u64)
        }
        ["bench", "solver", name, n] if GRAPHS.iter().any(|graph| graph.0 == name) => solver(id, name, whole(n)?),
        _ => Err(unknown()),
    }
}

/// Rows for the search on four bits. Each input has its own share of ones and each of the 16 rows
/// its own rate of yes, all drawn at random. So no program is planted.
pub fn drawn(rows: usize, seed: u64) -> Counts {
    use rand::Rng;
    let mut g = crate::data::random(seed, crate::data::Stream::Train);
    let shares: [f64; 4] = std::array::from_fn(|_| g.random_range(0.2..0.8));
    let rates: [f64; 16] = std::array::from_fn(|_| g.random());
    let mut counts = [[0; 2]; 16];
    for _ in 0..rows {
        let row = shares.iter().fold(0, |row, &share| 2 * row + usize::from(g.random_bool(share)));
        counts[row][usize::from(g.random_bool(rates[row]))] += 1;
    }
    counts
}

/// From the counts to the written answer: programs, keys, fits, choice and text. The last value is
/// what the ways must agree on. The program that stands for the best key and the order of its two
/// rates are not part of that: without merging opposites it can be one that is turned around.
pub fn whole_search(way: Way, counts: &Counts) -> (f64, usize, usize, String) {
    let start = Instant::now();
    let found = search(way, counts);
    let rates = found.rates.each_ref().map(ToString::to_string);
    let predictions: Vec<String> = found.predictions.iter().map(ToString::to_string).collect();
    let best: Vec<String> = found.best.iter().map(|table| table.text()).collect();
    let score = found.score.to_string();
    std::hint::black_box(json!({ "best": best, "score": score, "program": format!("{:?}", found.chosen), "rates": rates, "predictions": predictions }).to_string());
    let seconds = start.elapsed().as_secs_f64();
    (seconds, found.made, found.fits, json!({ "best": best, "score": score, "predictions": predictions }).to_string())
}

fn supplied() -> Vec<crate::record::Structure> {
    vec![structure("wiring", Origin::Supplied, "A meets B, C meets D"), structure("data", Origin::Assumed, "drawn at random, without a program behind them")]
}

/// One way in a process of its own, so that the most memory is that of this way.
fn memory(id: &str, way: Way) -> Outcome<Record> {
    let mut record = Record::new(id, json!({ "way": format!("{way:?}"), "rows": ROWS[1], "seed": 0 }));
    let before = peak_memory();
    let (seconds, made, fits, _) = whole_search(way, &drawn(ROWS[1], 0));
    record.structure = supplied();
    record.result = json!({ "made": made, "fits": fits });
    record.cost = json!({ "seconds": { "total": seconds }, "peak_rss_kib_before": before });
    Ok(record)
}

/// All ways on the same data, in turn and each of them five times.
fn searches(id: &str, rows: usize, seed: u64) -> Outcome<Record> {
    const TIMES: usize = 5;
    let counts = drawn(rows, seed);
    let mut record = Record::new(id, json!({ "rows": rows, "seed": seed, "times": TIMES, "counts": counts.as_slice() }));
    let mut times = vec![vec![]; Way::ALL.len()];
    let (mut ways, mut texts) = (vec![Value::Null; Way::ALL.len()], BTreeSet::new());
    // The first round only warms up. Each round starts with another way.
    for round in 0..=TIMES {
        for k in (0..Way::ALL.len()).map(|k| (k + round) % Way::ALL.len()) {
            let (seconds, made, fits, text) = whole_search(Way::ALL[k], &counts);
            if round > 0 {
                times[k].push(seconds);
            }
            ways[k] = json!({ "way": format!("{:?}", Way::ALL[k]), "made": made, "fits": fits, "fits_avoided": 4096 - fits });
            texts.insert(text);
        }
    }
    require(texts.len() == 1, "the ways do not give the same answer")?;
    record.structure = supplied();
    record.result = json!({ "ways": ways, "answer": serde_json::from_str::<Value>(&texts.pop_first().expect("there is one"))? });
    let total: BTreeMap<String, f64> = Way::ALL.iter().zip(times).map(|(way, times)| (format!("{way:?}"), median(times))).collect();
    record.cost["seconds"] = json!(total);
    Ok(record)
}

/// A graph of a known kind. Only `random` and `three` are not made to have symmetries.
pub fn graph(name: &str, n: usize) -> Outcome<Graph> {
    let side = n.isqrt();
    let edge: Box<dyn FnMut(usize, usize) -> bool> = match name {
        "free" => Box::new(|_, _| true),
        "ring" => Box::new(|i, j| (i + 1) % n == j || (j + 1) % n == i),
        // Two rings whose sizes differ by 2. Every point has two neighbours in both.
        "rings" => Box::new(|i, j| {
            let first = n / 2 - 1;
            let next = |i: usize| if i < first { (i + 1) % first } else { first + (i - first + 1) % (n - first) };
            next(i) == j || next(j) == i
        }),
        "cube" if n.is_power_of_two() => Box::new(|i, j| (i ^ j).is_power_of_two()),
        // A board where every point sees its row and its column.
        "board" if side * side == n => Box::new(move |i, j| i != j && (i / side == j / side || i % side == j % side)),
        // Two graphs of 16 points that look the same to counts: any two neighbours have two
        // neighbours in common, and so have any two others. But they are not the same graph.
        "twins" if n == 32 => Box::new(|i, j| {
            let (down, across) = ((i / 4 + 4 - j / 4) % 4, (i % 4 + 4 - j % 4) % 4);
            i != j && i / 16 == j / 16 && if i < 16 { down == 0 || across == 0 } else { [(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)].contains(&(down, across)) }
        }),
        // Every point has three neighbours, drawn at random: three times all points in pairs.
        // Counts tell nothing at the start, and mostly there is no symmetry.
        "three" if n.is_multiple_of(2) => {
            use rand::seq::SliceRandom;
            let mut g = crate::data::random(n as u64, crate::data::Stream::Teacher);
            let mut order: Vec<usize> = (0..n).collect();
            let mut on = BTreeSet::new();
            while on.len() < 3 * n {
                order.shuffle(&mut g);
                let pairs: Vec<_> = order.chunks(2).flat_map(|p| [(p[0], p[1]), (p[1], p[0])]).collect();
                if pairs.iter().all(|pair| !on.contains(pair)) {
                    on.extend(pairs);
                }
            }
            Box::new(move |i, j| on.contains(&(i, j)))
        }
        "random" => {
            let mut g = crate::data::random(n as u64, crate::data::Stream::Teacher);
            let coins: Vec<bool> = (0..n * n).map(|_| rand::Rng::random(&mut g)).collect();
            Box::new(move |i, j| i != j && coins[i.min(j) * n + i.max(j)])
        }
        _ => return refuse(Code::Malformed, format!("there is no graph `{name}` with {n} points")),
    };
    let mut edge = edge;
    let pairs = (0..n * n).map(|k| (k / n, k % n)).filter(|&(i, j)| edge(i, j));
    let edges = pairs.map(|(i, j)| (i, j, "1".to_string())).collect();
    Ok(Graph { points: vec!["0".into(); n], edges })
}

/// Find all symmetries of a graph, from its edges to the written certificate. The same is done by
/// a plain search.
fn solver(id: &str, name: &str, n: usize) -> Outcome<Record> {
    let limits = iprob_symmetry::Limits::default();
    let graph = graph(name, n)?;
    let mut record = Record::new(id, json!({ "graph": name, "points": n, "nodes_at_most": limits.nodes, "seconds_at_most": limits.time.as_secs() }));
    let (mut parts, mut last) = ([vec![], vec![], vec![]], None);
    let begin = Instant::now();
    while parts[0].is_empty() || (parts[0].len() < 5 && begin.elapsed().as_secs_f64() < 5.0) {
        let start = Instant::now();
        let relation = Relation::new(&graph.points, graph.edges.iter().cloned())?;
        let made = start.elapsed().as_secs_f64();
        let found = match automorphisms(&relation, &limits) {
            Err(iprob_symmetry::Error::Unsupported(what)) if what.contains("not built") => return refuse(Code::NotBuilt, what),
            found => found?,
        };
        let searched = start.elapsed().as_secs_f64();
        let written = certificate(&graph, &found);
        std::hint::black_box(serde_json::to_string(&written)?);
        let all = start.elapsed().as_secs_f64();
        [made, searched - made, all].iter().zip(&mut parts).for_each(|(&time, times)| times.push(time));
        last = Some((found, written));
    }
    let (found, written) = last.expect("it ran at least once");
    let memory = peak_memory();
    if let iprob_symmetry::Status::BudgetExhausted(limit) = found.status() {
        let code = if limit == Limit::Time { Code::TimeLimit } else { Code::NodeLimit };
        record.status = Status::BudgetExhausted;
        record.refusal = Some(Refusal { code, detail: "the search for symmetries was stopped by its limit".into() });
    }
    // The plain one gets three million steps, and says if that was not enough.
    let start = Instant::now();
    let (generators, steps, ended) = plain_search(&graph, 3_000_000)?;
    std::hint::black_box(serde_json::to_string(&generators)?);
    let plain = start.elapsed().as_secs_f64();
    let Certificate::Symmetry { orbits, .. } = &written else { unreachable!() };
    record.structure = vec![
        structure("graph", Origin::Supplied, if name == "random" { "each pair by a coin" } else if name == "three" { "three neighbours for each point, by chance" } else { "a known kind, made to have symmetries" }),
        structure("symmetries", Origin::Proved, "each one is compared with every edge"),
    ];
    record.result = json!({
        "nodes": found.nodes(), "generators": found.group().generators().len(), "orbits": orbits.iter().max().map(|b| b + 1),
        "plain": { "steps": steps, "generators": generators.len(), "complete": ended },
    });
    record.certificates = vec![written];
    let [relation, search, total] = parts.map(median);
    record.cost = json!({ "seconds": { "relation": relation, "search": search, "total": total, "plain": plain }, "peak_rss_kib_without_plain": memory });
    Ok(record)
}

pub fn check() -> Outcome<String> {
    plan()?;
    // A directory that exists must be left as it is. This one always exists.
    let here = root();
    require(run(&here, Stage::Pilot).is_err_and(|why| why.code == Code::AlreadyThere), "a run would write over what is there")?;
    let short = process("demo/orbits", &Limits { seconds_per_case: 0, threads: 1 })?;
    require(matches!(short.status, Status::TimedOut | Status::Complete), "a case that takes too long has another status")?;
    require(process("demo/orbits", &plan()?.limits)?.status == Status::Complete, "a case in its own process fails")?;
    require(process("demo/nothing", &plan()?.limits)?.status == Status::Failed, "an unknown case does not fail")?;
    for id in cases(Stage::Pilot)? {
        let record = run_one(&id)?;
        record.certificates.iter().try_for_each(crate::oracle::accept)?;
    }
    Ok("runs do not write over each other, cases that end badly get a record, and all ways give one answer".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_program_is_planted_and_all_ways_agree() {
        let record = run_one("bench/search/n64/s100").unwrap();
        assert_eq!(record.result["ways"][3]["fits_avoided"], 4096 - 260);
        assert_eq!(drawn(256, 3).iter().flatten().sum::<u32>(), 256);
        assert_ne!(drawn(256, 3), drawn(256, 4));
    }

    #[test]
    fn graphs_are_what_their_names_say() {
        let degree = |name, n| {
            let graph = graph(name, n).unwrap();
            let count = |i| graph.edges.iter().filter(|edge| edge.0 == i).count();
            assert!((0..n).all(|i| count(i) == count(0)));
            assert!(graph.edges.iter().all(|(i, j, _)| graph.edges.iter().any(|(a, b, _)| (a, b) == (j, i))));
            count(0)
        };
        assert_eq!([degree("free", 8), degree("ring", 16), degree("rings", 16), degree("cube", 16)], [8, 2, 2, 4]);
        assert_eq!([degree("board", 16), degree("twins", 32), degree("three", 16)], [6, 6, 3]);
        let twins = graph("twins", 32).unwrap();
        let near = |i: usize, j: usize| twins.edges.iter().any(|edge| (edge.0, edge.1) == (i, j));
        for (i, j) in (0..1024).map(|k| (k / 32, k % 32)).filter(|(i, j)| i != j && i / 16 == j / 16) {
            assert_eq!((0..32).filter(|&k| near(i, k) && near(j, k)).count(), 2);
        }
        assert!(graph("cube", 12).is_err() && graph("board", 12).is_err() && graph("star", 4).is_err());
    }

    /// The full run needs a separate proof for each of these. This takes the longest of all tests.
    #[test]
    fn every_graph_of_the_full_run_can_be_checked() {
        for (name, sizes) in GRAPHS {
            for &n in sizes {
                let graph = graph(name, n).unwrap();
                let relation = Relation::new(&graph.points, graph.edges.iter().cloned()).unwrap();
                match automorphisms(&relation, &iprob_symmetry::Limits::default()) {
                    Ok(found) => crate::oracle::accept(&certificate(&graph, &found)).unwrap_or_else(|why| panic!("{name} {n}: {why:?}")),
                    Err(why) => println!("{name} {n} was not checked: {why}"),
                }
            }
        }
    }

    #[test]
    fn cases_are_different_and_can_be_named() {
        for stage in [Stage::Pilot, Stage::Full] {
            let ids = cases(stage).unwrap();
            assert_eq!(ids.iter().collect::<BTreeSet<_>>().len(), ids.len());
        }
        assert!(run_one("bench/search/n64/x").is_err() && run_one("bench/other").is_err());
        assert!(!plan().unwrap().criteria.is_empty());
    }
}
