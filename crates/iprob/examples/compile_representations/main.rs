//! Which distinctions does a question need, and can they be found before the whole space is there?
//!
//! ```bash
//! cargo run --release -p iprob --example compile_representations -- demo             # four states, three questions
//! cargo run --release -p iprob --example compile_representations -- check            # every part against slower ways
//! cargo run --release -p iprob --example compile_representations -- pilot DIR        # small, into a new directory
//! cargo run --release -p iprob --example compile_representations -- run DIR          # everything, into a new directory
//! cargo run --release -p iprob --example compile_representations -- explore DIR      # what was asked after the full run
//! cargo run --release -p iprob --example compile_representations -- verify DIR       # check any of these
//! cargo run --release -p iprob --example compile_representations -- cases PART       # the cases of `pilot` or `confirm`
//! cargo run --release -p iprob --example compile_representations -- one CASE [MODE]  # one case, measured, as JSON
//! cargo run --release -p iprob --example compile_representations -- record CASE FILE # write its record to a file
//! cargo run --release -p iprob --example compile_representations -- replay FILE      # check a record, or a proof
//! ```
//!
//! MODE is `on`, `off` or `auto`, which is what is used if there is none.
//!
//! | file | what |
//! |---|---|
//! | `work.rs` | limits, counters, tripwires |
//! | `local.rs`, `refine.rs` | one table and the blocks of its wires; splitting blocks until a step keeps them |
//! | `hierarchy.rs` | a whole expression: the map of each wire, the smaller expression, where to cut it |
//! | `structural.rs` | sums of many draws |
//! | `record.rs`, `compile.rs` | the outer record; choosing, proving and using maps again |
//! | `verify.rs` as `recheck` | the separate check of a record |
//! | `fixtures.rs` as `cases`, `bench.rs`, `hostile.rs` | cases, measurements, wrong records |
//! | `learn.rs` | the pilot on a learned order, which nothing else uses |
//!
//! The rest are the files of `compile_exactly` as they are. No new mathematical primitive was needed.

mod bench;
mod external;
#[path = "fixtures.rs"]
mod cases;
mod compile;
mod hierarchy;
mod hostile;
mod local;
#[path = "verify.rs"]
mod recheck;
mod record;
mod refine;
mod structural;
mod work;

// The files of the compiler, as they are. They call each other `crate::plan` and so on, so they
// have to keep these names here. Only its `bench` has another one.
#[allow(dead_code)]
#[path = "../compile_exactly/expr.rs"]
mod expr;
#[allow(dead_code)]
#[path = "../compile_exactly/finite.rs"]
mod finite;
#[allow(dead_code)]
#[path = "../compile_exactly/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
#[path = "../compile_exactly/neural.rs"]
mod neural;
#[allow(dead_code)]
#[path = "../compile_exactly/plan.rs"]
mod plan;
#[allow(dead_code)]
#[path = "../compile_exactly/repeat.rs"]
mod repeat;
#[allow(dead_code)]
#[path = "../compile_exactly/bench.rs"]
mod runner;
#[allow(dead_code)]
#[path = "../compile_exactly/verify.rs"]
mod verify;

use cases::Case;
use compile::{asking, candidate, compile, reuse, Certificate, Kept, Mode, Reused};
use hierarchy::By;
use iprob::{Rational, Space};
use iprob_symmetry::Partition;
use plan::{refuse, Answer, Code, Outcome, Question, Refusal};
use serde_json::{json, Value};
use std::path::Path;
use verify::Verdict;
use work::{Caps, Heap, Work};

#[global_allocator]
static HEAP: Heap = Heap;

const USAGE: &str = "say `demo`, `check`, `pilot DIR`, `run DIR`, `explore DIR`, `verify DIR`, `cases PART`, `one CASE [on|off|auto]`, `record CASE FILE`, `replay FILE` or `expression FILE on|off|auto`";

fn main() -> Outcome<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["demo"] => demo(),
        ["expression", file, word] => external_expression(file, word),
        ["profile", file, word] => external::profile(file, word),
        ["bound", file, proof] => external::bound(file, proof),
        ["check"] => check(),
        ["pilot", directory] => bench::run(Path::new(directory), true),
        ["run", directory] => bench::run(Path::new(directory), false),
        ["explore", directory] => bench::explore(Path::new(directory)),
        ["verify", directory] => bench::verify(Path::new(directory)),
        ["cases", part @ ("pilot" | "confirm")] => {
            cases::listed(&cases::manifest()?[part])?.iter().for_each(|id| println!("{id}"));
            Ok(())
        }
        ["one", id] => one(id, "auto", None),
        ["one", id, mode] => one(id, mode, None),
        ["record", id, file] => one(id, "on", Some(Path::new(file))),
        ["replay", file] => said(file, recheck::replay(&std::fs::read_to_string(file)?)),
        // What a run starts for each of its measurements.
        ["measure", id, way] => bench::measure(id, way),
        _ => refuse(Code::Malformed, USAGE),
    }
}

/// The errors of the symmetry package, for `?`.
impl From<iprob_symmetry::Error> for Refusal {
    fn from(why: iprob_symmetry::Error) -> Self {
        Self { code: Code::Malformed, why: why.to_string() }
    }
}

fn mode(word: &str) -> Outcome<Mode> {
    match word {
        "on" => Ok(Mode::On),
        "off" => Ok(Mode::Off),
        "auto" => Ok(Mode::Auto { uses: 1 }),
        _ => refuse(Code::Malformed, "a mode is `on`, `off` or `auto`"),
    }
}

fn one(id: &str, word: &str, file: Option<&Path>) -> Outcome<()> {
    let (line, text) = bench::one(id, mode(word)?)?;
    println!("{}", json!(line));
    if let (Some(file), Some(text)) = (file, text) {
        std::fs::write(file, text)?;
    }
    match line.status {
        runner::Status::Ok => Ok(()),
        _ => refuse(Code::Unsupported, format!("{id}: {}", line.why.or(line.checked).unwrap_or_default())),
    }
}

fn said(name: &str, verdict: Verdict) -> Outcome<()> {
    match verdict {
        Verdict::Accepted(claims) => println!("{name}: accepted, {claims} claims checked"),
        Verdict::Unsupported(why) => return refuse(Code::Unsupported, format!("{name}: not checked: {why}")),
        Verdict::Rejected(why) => return refuse(Code::Malformed, format!("{name}: rejected: {why}")),
    }
    Ok(())
}

/// An error unless `holds`. For checks that have to pass.
fn require(holds: bool, what: &str) -> Outcome<()> {
    if holds { Ok(()) } else { refuse(Code::Malformed, format!("a check failed: {what}")) }
}

/// Check every part. One that fails or is not there does not stop the others.
fn check() -> Outcome<()> {
    let mut bad = vec![];
    for (name, check) in [("four states", four_states as fn() -> Outcome<String>), ("wrong records", hostile::check)] {
        match check() {
            Ok(what) => println!("{name}: {what}"),
            Err(why) => {
                println!("{name}: NOT PASSED: {why}");
                bad.push(name);
            }
        }
    }
    require(bad.is_empty(), &bad.join(", "))
}

/// The answer of `Arrow`, which puts tables together as the expression is written. What is side by side becomes one table, so this
/// is only for tiny models and needs the limits of [`Caps::tiny`]. It asks for every way in which the tables without
/// inputs can come out, also for a tree that is written branch by branch, where `Arrow` never has all of them in one
/// table. The way `enumerate` of `bench.rs` does go through all of them, one by one.
fn oracle(expr: &expr::Expr, question: &Question, work: &mut Work) -> Outcome<Answer> {
    work.stage(work::Stage::Oracle, |work| {
        let flat = expr.flat();
        let draws = flat.nodes.iter().filter(|n| n.from.is_empty()).flat_map(|n| &n.to);
        work.joint(&plan::Size::product((0..flat.inputs).chain(draws.copied()).map(|w| flat.wires[w].size())))?;
        expr.eager_answer(&expr.eager(&plan::Limits::default())?, question)
    })
}

/// All questions about both four-state models, in all modes, against `Arrow`.
fn four_states() -> Outcome<String> {
    let mut proofs = 0;
    for shape in ["plain", "moved"] {
        for ask in ["in_ab", "in_a", "which"] {
            let given = Case::read(&format!("four/{shape}/n4/s0/{ask}"))?.make()?;
            let expr = given.program.expr()?;
            let right = oracle(expr, &given.question, &mut Work::new(Caps::tiny()))?;
            for mode in [Mode::On, Mode::Off, Mode::Auto { uses: 1 }, Mode::Auto { uses: 1_000 }] {
                let mut work = Work::new(Caps::default());
                let done = compile(&given.program, &given.question, mode, &mut work)?;
                require(done.answer.differs(&right).is_none(), "another answer than `Arrow`")?;
                require(matches!(checked(&done.certificate, &mut work)?, Verdict::Accepted(_)), "a certificate was not accepted")?;
                proofs += 1;
            }
        }
    }
    Ok(format!("{proofs} certificates were accepted, and all answers are those of `Arrow`"))
}

fn checked(certificate: &Certificate, work: &mut Work) -> Outcome<Verdict> {
    Ok(match certificate {
        Certificate::Plain(text) => recheck::replay(text),
        Certificate::Reduced(record) => recheck::replay(&record.text(work)?),
    })
}

// ------------------------------------------------------------------ the demo

/// The blocks of a map with the labels of its wire, such as `ab | cd`.
fn blocks(wire: &Space, map: &Partition) -> String {
    map.members().iter().map(|b| b.iter().map(|&x| wire.label(x)).collect::<Vec<_>>().concat()).collect::<Vec<_>>().join(" | ")
}

/// The wires of the four-state model: the state at the start and at the end. Node 1 is the `repeat`.
const START: usize = 0;
const END: usize = 1;
const REPEAT: usize = 1;

fn chances(answer: &Answer) -> String {
    let Answer::Table { outputs, rows, .. } = answer else { return "points".into() };
    outputs[0].labels.iter().zip(&rows[0]).map(|(l, p)| format!("{l} {}", p.0)).collect::<Vec<_>>().join(", ")
}

fn demo() -> Outcome<()> {
    let read = |shape: &str, ask: &str| Case::read(&format!("four/{shape}/n4/s0/{ask}"))?.make();
    let model = read("plain", "in_ab")?.program;
    let expr = model.expr()?;
    let state = &expr.flat().wires[START];
    println!("One model: four states, the same step twice, and one table that says three things about the state.\n\n{}", expr.describe());
    let work = &mut Work::new(Caps::default());
    let mut found = vec![];
    for ask in ["in_ab", "in_a", "which"] {
        let given = read("plain", ask)?;
        require(given.program == model, "the model changed with the question")?;
        println!("What is `{ask}`?");
        let c = candidate(expr, &given.question, work)?;
        for (_, by, map) in c.maps.splits.iter().filter(|s| s.0 == END) {
            let who = match by {
                By::Node(k) => format!("node {k} reads it"),
                By::Round(_, 0) => "the start of splitting".into(),
                By::Round(_, k) => format!("round {k} of splitting"),
                By::Asked => "it is asked for".into(),
            };
            println!("  {:<14} {who}", blocks(state, map));
        }
        let table = |k: usize| match c.reduced.flat().nodes[k].what.clone() {
            expr::What::Table(t) => t,
            expr::What::Repeat(body, _) => match body.flat().nodes[0].what.clone() {
                expr::What::Table(t) => t,
                expr::What::Repeat(..) => unreachable!("one step is a table"),
            },
        };
        println!("  the start on these blocks:\n{}", indented(&table(0).describe()));
        println!("  one step on these blocks:\n{}", indented(&table(REPEAT).describe()));
        for mode in [Mode::On, Mode::Auto { uses: 1 }, Mode::Auto { uses: 100 }] {
            let done = compile(&model, &given.question, mode, work)?;
            let which = if done.choice.take_reduced { "the smaller model" } else { "the model as given" };
            println!("  {which}, as {}: {}", done.choice.why, chances(&done.answer));
            said("    the separate check", checked(&done.certificate, work)?)?;
        }
        found.push(c.maps);
        println!();
    }

    println!("The blocks ab | cd that were found for `in_ab` are no good for `in_a`:");
    let in_a = read("plain", "in_a")?.question;
    match reuse(&asking(&found[0], expr, &in_a)?, &model, &in_a, work)? {
        Reused::Differs(w) => println!("  {w}"),
        Reused::Exact(_) => return refuse(Code::Malformed, "wrong blocks were accepted"),
    }
    println!("\nThe blocks a | b | c | d that were found for `which` are good for `in_a` too, but finer than they have to be:");
    match reuse(&asking(&found[2], expr, &in_a)?, &model, &in_a, work)? {
        Reused::Exact(done) => said(&format!("  {}: the separate check", chances(&done.0.answer)), checked(&Certificate::Reduced(done.0), work)?)?,
        Reused::Differs(w) => return refuse(Code::Malformed, format!("right blocks were not accepted: {w}")),
    }

    println!("\nAnother start, 1/4 for each state. The blocks and the plan for `in_ab` stay as they were checked:");
    let in_ab = read("plain", "in_ab")?.question;
    let kept = Kept::new(&model, &in_ab, &compile(&model, &in_ab, Mode::On, work)?)?;
    let other = kept.given(&[(START, vec![Rational::new(1.into(), 4.into()); 4])])?;
    println!("  {}", chances(&kept.answer(&kept.laws(&other, &in_ab)?, work)?.0));
    match kept.laws(&read("moved", "in_ab")?.program, &in_ab) {
        Err(why) => println!("  with another step: {why}"),
        Ok(_) => return refuse(Code::Malformed, "a plan for another step was used"),
    }

    println!("\nA quarter of row b moves from b to d. The old blocks and the question `in_ab` stay:");
    let moved = read("moved", "in_ab")?;
    match reuse(&found[0], &moved.program, &moved.question, work)? {
        Reused::Differs(w) => println!("  {w}\n  all of it: {}", json!(w)),
        Reused::Exact(_) => return refuse(Code::Malformed, "blocks for another step were accepted"),
    }
    let again = compile(&moved.program, &moved.question, Mode::On, work)?;
    let maps = again.candidate.as_ref().and_then(|c| c.as_ref().ok()).map(|c| blocks(state, &c.maps.of[START])).unwrap_or_default();
    println!("  planned again: {maps}, with {}", chances(&again.answer));
    said("  the separate check", checked(&again.certificate, work)?)?;

    println!("\nThe record for `in_ab`, with another question written into it:");
    let Certificate::Reduced(mut record) = compile(&model, &read("plain", "in_ab")?.question, Mode::On, work)?.certificate else {
        return refuse(Code::Malformed, "there is no record");
    };
    record.question = Question::about(&["in_a"]);
    match recheck::replay(&record.text(work)?) {
        Verdict::Rejected(why) => println!("  rejected: {why}"),
        other => return refuse(Code::Malformed, format!("another question was not rejected: {other:?}")),
    }
    println!("\nPoints of the whole model that were visited: {}", work.visited());
    Ok(())
}

fn indented(text: &str) -> String {
    text.trim_end().lines().map(|l| format!("    {l}")).collect::<Vec<_>>().join("\n")
}

/// Accept a bounded finite expression and a question from a downstream fitted model.
fn external_expression(file: &str, word: &str) -> Outcome<()> {
    let input: Value = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let program = record::Program::Expr(expr::Expr::from_json(&input["expr"])?);
    let question: Question = serde_json::from_value(input["question"].clone())?;
    let mut work = Work::new(Caps::default());
    let done = compile(&program, &question, mode(word)?, &mut work)?;
    let proof = match done.certificate {
        Certificate::Plain(text) => text,
        Certificate::Reduced(record) => record.text(&mut work)?,
    };
    require(matches!(recheck::replay(&proof), Verdict::Accepted(_)), "proof did not replay")?;
    println!("{}", json!({"answer":done.answer, "proof":proof}));
    Ok(())
}

#[cfg(test)]
mod tests;
