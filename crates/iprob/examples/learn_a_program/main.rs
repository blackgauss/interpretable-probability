//! Can a small program be learned from examples? The rows hold yes/no inputs and one yes/no
//! answer. The learner is told which inputs meet where, in a tree, but not what happens there.
//!
//! ```bash
//! cargo run --release --example learn_a_program                    # one task, as a table
//! cargo run --release --example learn_a_program -- check           # the parts against slower ways
//! cargo run --release --example learn_a_program -- execution       # time programs at large widths
//! cargo run --release --example learn_a_program -- smoke           # every task at width 4
//! cargo run --release --example learn_a_program -- pilot           # two seeds of everything
//! cargo run --release --example learn_a_program -- run FILE        # everything, with the test rows
//! cargo run --release --example learn_a_program -- one SETTINGS    # one run again
//! cargo run --release --example learn_a_program -- pairs [FILE]    # change two gates at a time
//! ```
//!
//! `smoke`, `pilot`, `one` and `pairs` print a JSON record for each run. `run FILE` and
//! `pairs FILE` write them to a new file, and only those two, and `one SETTINGS test`, look at
//! the test rows. SETTINGS is the `config` of a record of `run`.
//!
//! `pairs` is a separate trial on parity. There a single gate often makes no difference on its
//! own, so it compares changing one gate at a time with changing two, at the same cost.

mod data;
mod program;
mod score;
mod search;

use data::{generate, random, Config, Fixture, Rows, Stream, Task, Training, Wiring};
use iprob::{Error, Result};
use score::{loss, reference, Constant, Predictor, Single, Tree};
use serde_json::{json, Value};
use std::hint::black_box;
use std::io::Write;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const USAGE: &str = "say `check`, `execution`, `smoke`, `pilot`, `run FILE`, `one SETTINGS`, `pairs [FILE]`, or nothing";

fn main() -> Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => demonstration(),
        ["check"] => {
            program::check()?;
            search::check()
        }
        ["execution" | "scale"] => {
            program::scale()?.iter().for_each(|record| println!("{record}"));
            Ok(())
        }
        ["smoke"] => every(&runs(&[4], 0..1), false, &mut std::io::stdout()),
        ["pilot"] => every(&runs(&[4, 8, 16, 32], 0..2), false, &mut std::io::stdout()),
        // Refuse to write over the records of an earlier run, and find out before the work.
        ["run", path] => every(&runs(&[4, 8, 16, 32], 0..20), true, &mut std::fs::File::create_new(path).map_err(failed)?),
        ["pairs"] => every(&trials(0..2), false, &mut std::io::stdout()),
        ["pairs", path] => every(&trials(0..20), true, &mut std::fs::File::create_new(path).map_err(failed)?),
        ["one", settings] => one(settings, None, false),
        ["one", settings, "test"] => one(settings, None, true),
        // What `pairs` starts for each of its runs.
        ["pair", settings, evaluations] => one(settings, Some(evaluations), false),
        ["pair", settings, evaluations, "test"] => one(settings, Some(evaluations), true),
        _ => Err(Error::Malformed(USAGE.into())),
    }
}

fn failed(why: impl std::fmt::Display) -> Error {
    Error::Malformed(why.to_string())
}

/// The settings of a run and, for `pairs`, how many evaluations each of the two searches gets.
type Job = (Config, Option<usize>);

/// All tasks at these widths and seeds.
fn runs(widths: &[usize], seeds: std::ops::Range<u64>) -> Vec<Job> {
    let each = Task::ALL.into_iter().flat_map(|task| widths.iter().map(move |&width| (task, width)));
    each.flat_map(|(task, width)| seeds.clone().map(move |seed| (Config::new(task, width, seed), None))).collect()
}

/// Parity on small trees. At width 16 there are 105 pairs with 256 settings each, so the smaller
/// budget is less than two passes over the pairs, and the larger one is about 18.
fn trials(seeds: std::ops::Range<u64>) -> Vec<Job> {
    let each = [4, 8, 16].into_iter().flat_map(|width| [50_000, 500_000].map(|evaluations| (width, evaluations)));
    each.flat_map(|(width, most)| seeds.clone().map(move |seed| (Config::new(Task::Parity, width, seed), Some(most)))).collect()
}

/// Do all jobs, and write one record for each, in the order given. Each run is a process of its
/// own, with one thread, so its peak memory is its own, and a crash is one failed record. Several
/// runs go on at the same time and slow each other down, so a run alone takes less time.
fn every(jobs: &[Job], test: bool, out: &mut dyn Write) -> Result<()> {
    let start = Instant::now();
    let program = std::env::current_exe().map_err(failed)?;
    let run = |(config, evaluations): &Job| -> std::result::Result<Value, String> {
        let settings = json!(config).to_string();
        let mut command = Command::new(&program);
        match evaluations {
            None => command.args(["one", &settings]),
            Some(most) => command.args(["pair", &settings, &most.to_string()]),
        };
        command.args(test.then_some("test")).env("RAYON_NUM_THREADS", "1");
        let done = command.output().map_err(|e| e.to_string())?;
        if !done.status.success() {
            return Err(format!("{}: {}", done.status, String::from_utf8_lossy(&done.stderr).trim()));
        }
        serde_json::from_slice(&done.stdout).map_err(|e| e.to_string())
    };
    // The long searches of `pairs` remember every output they saw, about 100 MB for each run.
    let most = if jobs.iter().any(|(_, evaluations)| evaluations.is_some()) { 6 } else { 12 };
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(most);
    let next = AtomicUsize::new(0);
    let work = || {
        let mut mine = vec![];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = jobs.get(i) else { break };
            mine.push((i, run(job)));
        }
        mine
    };
    let mut records: Vec<_> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        workers.into_iter().flat_map(|w| w.join().expect("a worker only waits")).collect()
    });
    records.sort_by_key(|(i, _)| *i);
    let failures = records.iter().filter(|(_, record)| record.is_err()).count();
    for (i, record) in records {
        let (config, evaluations) = &jobs[i];
        let mut record = record.unwrap_or_else(|why| json!({ "config": config, "evaluations": evaluations, "failed": why }));
        record["runs_at_once"] = json!(threads);
        writeln!(out, "{record}").map_err(failed)?;
    }
    eprintln!("{} runs, {failures} failed, {threads} at a time, {:.1} s", jobs.len(), start.elapsed().as_secs_f64());
    if failures > 0 { Err(failed("some runs failed, see their records")) } else { Ok(()) }
}

fn one(settings: &str, evaluations: Option<&str>, test: bool) -> Result<()> {
    let config = serde_json::from_str(settings).map_err(failed)?;
    let record = match evaluations {
        None => evaluate(&config, test)?,
        Some(most) => compare(&config, most.parse().map_err(failed)?, test)?,
    };
    println!("{record}");
    Ok(())
}

/// A model with the seconds it took to fit.
fn timed<T>(fit: impl FnOnce() -> Result<T>) -> Result<(T, f64)> {
    let start = Instant::now();
    let model = fit()?;
    Ok((model, start.elapsed().as_secs_f64()))
}

/// How good and how large a model is, and how long it takes to use, one row after the other.
fn scored((model, seconds): &(impl Predictor, f64), train: &Rows, validation: &Rows, test: Option<&Rows>) -> Result<Value> {
    let mut read = vec![vec![]; train.count()];
    read.iter_mut().enumerate().for_each(|(r, row)| train.read(r, row));
    let start = Instant::now();
    for row in &read {
        black_box(model.chance(black_box(row))?);
    }
    let predicting = start.elapsed().as_nanos() as f64 / read.len() as f64;
    let mut record = json!({
        "bytes": model.bytes(),
        "fit_seconds": seconds,
        "predict_nanoseconds_per_row": predicting,
        "training": loss(model, train)?,
        "validation": loss(model, validation)?,
    });
    if let Some(test) = test {
        record["test"] = json!(loss(model, test)?);
    }
    Ok(record)
}

/// One run: make the rows, fit all models, and only then score them. The record has nothing
/// about the test rows unless `test` is set.
fn evaluate(config: &Config, test: bool) -> Result<Value> {
    let before = peak_memory();
    let start = Instant::now();
    let made = generate(config)?;
    let generating = start.elapsed().as_secs_f64();
    let (train, validation) = (&made.splits.train, &made.splits.validation);
    let wiring = Wiring::balanced(&(0..config.width).collect::<Vec<_>>());
    let given = Training { wiring: &wiring, train, validation };

    let constant = timed(|| Ok(Constant::fit(train)))?;
    let single = timed(|| Ok(Single::fit(train)))?;
    let ((depth, tree), seconds) = timed(|| Tree::choose(&given, &config.depths))?;
    let tree = (tree, seconds);
    let (greedy, greedy_seconds) = timed(|| search::bottom_up(&given))?;
    let replace = |count| search::replace(&given, &config.budget, &mut random(config.seed, Stream::Search), count);
    let (replaced, replaced_seconds) = timed(|| replace(false))?;
    let truth = made.teacher.as_ref().map(|teacher| timed(|| reference(teacher, train))).transpose()?;
    let after = peak_memory();
    // The same search once more, to count the outputs without adding to its time and memory.
    let counted = replace(true)?;
    if counted.program != replaced.program {
        return Err(failed("counting the outputs changed the search"));
    }

    let hidden = test.then_some(&made.splits.test);
    let score = |model: &(program::Program, f64)| scored(model, train, validation, hidden);
    let mut models = json!({
        "constant": scored(&constant, train, validation, hidden)?,
        "single": scored(&single, train, validation, hidden)?,
        "tree": scored(&tree, train, validation, hidden)?,
        "bottom_up": score(&(greedy.program.clone(), greedy_seconds))?,
        "replace": score(&(replaced.program.clone(), replaced_seconds))?,
        "teacher": truth.as_ref().map(score).transpose()?,
    });
    models["single"]["input"] = json!(single.0.input);
    models["tree"]["depth"] = json!(depth);
    models["tree"]["leaves"] = json!(tree.0.leaves());
    // The learner that counts is the one that does better on the validation rows.
    let bits = |name: &str| models[name]["validation"]["bits"].as_f64();
    let selected = if bits("replace") < bits("bottom_up") { "replace" } else { "bottom_up" };
    Ok(json!({
        "config": config,
        "prevalence": prevalence(&made, test),
        "selected": selected,
        "models": models,
        "searches": { "bottom_up": greedy, "replace": counted },
        "teacher": made.teacher,
        "generate_seconds": generating,
        "seconds": start.elapsed().as_secs_f64(),
        "peak_memory": memory(before, after),
    }))
}

/// How often the answer is yes: by the rule, and in the rows of each split.
fn prevalence(made: &Fixture, test: bool) -> Value {
    let share = |rows: &Rows| rows.answer().iter().map(|w| w.count_ones()).sum::<u32>() as f64 / rows.count() as f64;
    let splits = &made.splits;
    let mut found = json!({ "exact": made.prevalence, "training": share(&splits.train), "validation": share(&splits.validation) });
    if test {
        found["test"] = json!(share(&splits.test));
    }
    found
}

/// Change one gate at a time, or two, with the same number of evaluations. Both begin with the
/// greedy start and then make random starts for as long as they can. The budget in the settings
/// is not used, and the record gives the one that is. The record has nothing about the test rows unless `test` is set.
fn compare(config: &Config, evaluations: usize, test: bool) -> Result<Value> {
    let before = peak_memory();
    let made = generate(config)?;
    let (train, validation) = (&made.splits.train, &made.splits.validation);
    let wiring = Wiring::balanced(&(0..config.width).collect::<Vec<_>>());
    let given = Training { wiring: &wiring, train, validation };
    let find = |together, count| timed(|| search::matched(&given, together, evaluations, &mut random(config.seed, Stream::Search), count));
    let ((one, one_seconds), (two, two_seconds)) = (find(1, false)?, find(2, false)?);
    let after = peak_memory();
    // The same searches once more, as in `evaluate`.
    let counted = [find(1, true)?.0, find(2, true)?.0];
    if [&counted[0].program, &counted[1].program] != [&one.program, &two.program] {
        return Err(failed("counting the outputs changed the search"));
    }
    let teacher = made.teacher.as_ref().ok_or_else(|| failed("this trial needs a teacher"))?;
    let truth = timed(|| reference(teacher, train))?;
    let hidden = test.then_some(&made.splits.test);
    // There can be many starts, so keep what they come to and not each of them.
    let brief = |found: &search::Found| {
        json!({
            "evaluations": found.evaluations,
            "restarts": found.restarts,
            "passes": found.passes,
            "distinct_outputs": found.distinct_outputs,
            "training_loss": found.training_loss,
            "chosen": found.chosen,
            "starts_below_0.01_training_bits": found.starts.iter().filter(|s| s.training_loss < 0.01).count(),
        })
    };
    let mut settings = json!(config);
    settings["budget"] = json!({ "evaluations": evaluations, "passes": search::PASSES });
    Ok(json!({
        "config": settings,
        "evaluations": evaluations,
        "prevalence": prevalence(&made, test),
        "peak_memory": memory(before, after),
        "models": {
            "constant": scored(&timed(|| Ok(Constant::fit(train)))?, train, validation, hidden)?,
            "one": scored(&(one.program.clone(), one_seconds), train, validation, hidden)?,
            "two": scored(&(two.program.clone(), two_seconds), train, validation, hidden)?,
            "teacher": scored(&truth, train, validation, hidden)?,
        },
        "searches": { "one": brief(&counted[0]), "two": brief(&counted[1]) },
    }))
}

/// The most memory this process has had, in KiB, where Linux says so.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()
}

/// The peak at the start of a run and after all fitting, and how it was measured.
fn memory(before: Option<u64>, after: Option<u64>) -> Value {
    json!({
        "method": "VmHWM in /proc/self/status, the most resident memory of the process so far",
        "before_kib": before,
        "after_fitting_kib": after,
    })
}

/// One task, on a seed that the full run does not use.
fn demonstration() -> Result<()> {
    let config = Config::new(Task::Aligned, 16, 100);
    let record = evaluate(&config, false)?;
    println!("There are {} yes/no inputs. Neighbours meet in pairs, then the pairs meet in pairs, up to one", config.width);
    println!("answer. The rule is OR, then AND, then OR, then AND. The learner sees {} rows and which", config.train);
    println!("values meet, but not the rule. The answer is yes in {:.0}% of the rows.\n", 100.0 * record["prevalence"]["training"].as_f64().unwrap_or(f64::NAN));
    println!("{:<34}  {:>12}  {:>6}  {:>5}", "", "bits per row", "wrong", "bytes");
    for (name, model) in [
        ("always the same chance", "constant"),
        ("the best single input", "single"),
        ("a decision tree", "tree"),
        ("gates chosen from the inputs up", "bottom_up"),
        ("gates replaced one at a time", "replace"),
        ("the true gates", "teacher"),
    ] {
        let model = &record["models"][model];
        let number = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
        let kept = &model["validation"];
        println!("{name:<34}  {:>12.4}  {:>5.1}%  {:>5}", number(&kept["bits"]), 100.0 * number(&kept["error"]), number(&model["bytes"]));
    }
    println!("\nThe rows for this table were not used to fit the rates or to choose the gates. They did");
    println!("choose the depth of the tree and the best of {} starts. The full run has separate test rows.", config.budget.random_starts + 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rows_stay_out_unless_asked_for() {
        for task in [Task::Aligned, Task::Random] {
            let config = Config::new(task, 4, 100);
            let hidden = evaluate(&config, false).unwrap();
            assert!(hidden["prevalence"].get("test").is_none());
            let models = hidden["models"].as_object().unwrap();
            assert!(models.values().all(|m| m.get("test").is_none()));
            assert_eq!(models["teacher"].is_null(), task == Task::Random);
            assert!(evaluate(&config, true).unwrap()["models"]["tree"].get("test").is_some());
        }
        let config = Config::new(Task::Parity, 4, 100);
        let [hidden, shown] = [false, true].map(|test| compare(&config, 1000, test).unwrap());
        assert!(hidden["prevalence"].get("test").is_none());
        assert!(!hidden.to_string().contains("test\":{") && shown["models"]["two"].get("test").is_some());
    }
}
