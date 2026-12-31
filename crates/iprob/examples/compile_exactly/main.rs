//! Can the question make an exact computation smaller? A model is put together from tables, side
//! by side and one after the other. Which parts have to be worked out depends on what is asked.
//!
//! ```bash
//! cargo run --release --example compile_exactly -- trained > proof.json  # bounded prediction after training
//! cargo run --release --example compile_exactly -- demo          # one model and two questions
//! cargo run --release --example compile_exactly -- check         # every part against slower ways
//! cargo run --release --example compile_exactly -- pilot DIR     # only the smallest sizes
//! cargo run --release --example compile_exactly -- run DIR       # everything, into a new directory
//! cargo run --release --example compile_exactly -- verify DIR    # check every proof of a run again
//! cargo run --release --example compile_exactly -- follow DIR    # after the freeze: against stronger ways
//! cargo run --release --example compile_exactly -- cases         # the names of all cases
//! cargo run --release --example compile_exactly -- one CASE      # the proof for a single case
//! cargo run --release --example compile_exactly -- plan FILE     # the same for a model in a file
//! cargo run --release --example compile_exactly -- replay FILE   # check a single proof
//! cargo run --release --example compile_exactly -- manifest FILE # what `run` is going to do
//! ```
//!
//! `one` and `plan` can be followed by `without RULE`, more than once. FILE for `plan` is an
//! object with `model` and `question`. The planner is never given more than that.

// Some of what the files share is only used once all of them are written.
#![allow(dead_code)]

mod adversarial;
mod bench;
#[allow(unused_imports)]
use iprob_compiler::expr;
#[allow(unused_imports)]
use iprob_compiler::finite;
#[allow(unused_imports)]
use iprob_compiler::fixtures;
#[allow(unused_imports)]
use iprob_compiler::neural;
#[allow(unused_imports)]
use iprob_compiler::plan;
#[allow(unused_imports)]
use iprob_compiler::repeat;
mod stronger;
mod trained;
#[allow(unused_imports)]
use iprob_compiler::verify;

use bench::Expected;
use plan::{prove, refuse, Answer, Code, Limits, Model, Outcome, Plan, Question, Rule, Rules};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use verify::{replay, Verdict};

const USAGE: &str = "say `trained`, `demo`, `check`, `pilot DIR`, `run DIR`, `verify DIR`, `follow DIR`, `cases`, `one CASE`, `plan FILE`, `replay FILE` or `manifest FILE`";

fn main() -> Outcome<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["demo"] => demo(),
        ["trained"] => show(&trained::proof()?),
        ["check"] => check(),
        ["pilot", directory] => bench::run(Path::new(directory), true),
        ["run", directory] => bench::run(Path::new(directory), false),
        ["verify", directory] => {
            let manifest = Path::new(directory).join("manifest.json");
            println!("This is {}.", bench::known(&read(&manifest)?)?);
            verify_all(Path::new(directory))
        }
        ["follow", directory] => stronger::follow(Path::new(directory)),
        ["cases"] => {
            fixtures::ids().iter().for_each(|id| println!("{id}"));
            Ok(())
        }
        ["one", id, ref rest @ ..] => {
            let Some(case) = fixtures::case(id) else { return refuse(Code::Malformed, format!("there is no case `{id}`")) };
            show(&prove(&case.model, &case.question, &without(rest)?, &Limits::default(), &case.points)?)
        }
        ["plan", file, ref rest @ ..] => {
            let given = read(Path::new(file))?;
            let points = Vec::<Vec<plan::Q>>::deserialize(given.get("points").unwrap_or(&Value::Array(vec![])))?;
            let question = Question::deserialize(&given["question"])?;
            show(&prove(&Model::from_json(&given["model"])?, &question, &without(rest)?, &Limits::default(), &plan::plain(&points))?)
        }
        ["replay", file] => verdict(file, &read(Path::new(file))?),
        ["manifest", file] => bench::write_manifest(Path::new(file)),
        // What `run` starts for each of its measurements.
        ["measure", id, stronger::TOGETHER] => stronger::measure(id),
        ["measure", id, path] => bench::measure(id, path),
        _ => refuse(Code::Malformed, USAGE),
    }
}

fn read(path: &Path) -> Outcome<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// All rules but those named after `without`.
fn without(words: &[&str]) -> Outcome<Rules> {
    words.chunks(2).try_fold(Rules::all(), |rules, pair| match pair {
        ["without", name] => Ok(rules.without(Rule::deserialize(&Value::from(*name))?)),
        _ => refuse(Code::Malformed, "after the case comes `without RULE`"),
    })
}

/// Print a proof, and say whether it holds.
fn show(proof: &Value) -> Outcome<()> {
    println!("{proof}");
    match replay(proof) {
        Verdict::Accepted(claims) => eprintln!("accepted, {claims} claims checked"),
        Verdict::Unsupported(why) => return refuse(Code::Unsupported, format!("not checked: {why}")),
        Verdict::Rejected(why) => return refuse(Code::Malformed, format!("the proof is wrong: {why}")),
    }
    Ok(())
}

fn verdict(name: &str, proof: &Value) -> Outcome<()> {
    match replay(proof) {
        Verdict::Accepted(claims) => println!("{name}: accepted, {claims} claims checked"),
        Verdict::Unsupported(why) => return refuse(Code::Unsupported, format!("{name}: not checked: {why}")),
        Verdict::Rejected(why) => return refuse(Code::Malformed, format!("{name}: rejected: {why}")),
    }
    Ok(())
}

/// Every case in `DIR/manifest.json` must have a proof in `DIR/proofs` that is about its model,
/// question and points, unless `DIR/records.jsonl` says that the planner refused it. Questions
/// about one model must have the same model. One that is wrong does not stop the others.
fn verify_all(directory: &Path) -> Outcome<()> {
    let cases = Vec::<Expected>::deserialize(&read(&directory.join("manifest.json"))?["cases"])?;
    let mut others: BTreeSet<String> =
        std::fs::read_dir(directory.join("proofs"))?.map(|f| Ok(f?.file_name().to_string_lossy().into())).collect::<Outcome<_>>()?;
    let mut refused = BTreeSet::new();
    for line in std::fs::read_to_string(directory.join("records.jsonl"))?.lines() {
        let record: Value = serde_json::from_str(line)?;
        if record["path"] == "plan" && record["status"] == "refused" {
            refused.insert(record["id"].as_str().unwrap_or_default().to_string());
        }
    }
    let (mut accepted, mut unchecked, mut without, mut bad) = (0, 0, 0, 0);
    let mut models: BTreeMap<&str, &str> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for case in &cases {
        let mut wrong = |why: String| {
            println!("{}: {why}", case.id);
            bad += 1;
        };
        let about = case.id.rsplit_once('/').map_or("", |(model, _)| model);
        if *models.entry(about).or_insert(&case.model) != case.model {
            wrong("another question about this model has a different model".into());
        }
        if !seen.insert(case.file()) {
            wrong("this case is there twice".into());
            continue;
        }
        if !others.remove(&case.file()) {
            match refused.contains(&case.id) {
                true => without += 1,
                false => wrong("there is no proof".into()),
            }
            continue;
        }
        let proof = read(&directory.join("proofs").join(case.file()))?;
        if Expected::in_proof(&case.id, &proof)? != *case {
            wrong("the proof is about another model, question or points".into());
            continue;
        }
        match replay(&proof) {
            Verdict::Accepted(_) => accepted += 1,
            Verdict::Rejected(why) => wrong(format!("rejected: {why}")),
            Verdict::Unsupported(why) => {
                println!("{}: not checked: {why}", case.id);
                unchecked += 1;
            }
        }
    }
    for file in &others {
        println!("{file}: no case in the manifest has this proof");
        bad += 1;
    }
    println!("{} cases: {accepted} proofs accepted, {unchecked} not checked, {without} refused by the planner, {bad} wrong", cases.len());
    if bad + unchecked > 0 || accepted == 0 { refuse(Code::Malformed, "not every proof was accepted") } else { Ok(()) }
}

fn check() -> Outcome<()> {
    let mut proofs = 0;
    for case in fixtures::small() {
        // through text and back, as another program would get it
        let model = Model::from_json(&serde_json::from_str(&case.model.to_json().to_string())?)?;
        if model != case.model {
            return refuse(Code::Malformed, format!("{}: the model changed when it was written and read", case.id));
        }
        let proof = prove(&model, &case.question, &Rules::all(), &Limits::default(), &case.points)?;
        match replay(&serde_json::from_str(&proof.to_string())?) {
            Verdict::Accepted(_) => proofs += 1,
            other => return refuse(Code::Malformed, format!("{}: {other:?}", case.id)),
        }
    }
    println!("{proofs} proofs were written, read and accepted");
    println!("{} wrong proofs were turned down", adversarial::check()?);
    Ok(())
}

/// Three models with two questions each, and then a shortcut that is wrong.
fn demo() -> Outcome<()> {
    println!("Two coins side by side. A question about one of them needs one table.\n");
    two_questions("coins/biased/w2/s0", ["first", "both"])?;
    println!("A tree of noisy gates over four bits. `left` is one half of it.\n");
    two_questions("hierarchy/plain/w4/s1", ["root", "child"])?;
    println!("A network with two outputs. What is left out also depends on where its inputs can be.\n");
    two_questions("network/mixed/w4/s1", ["left", "both"])?;
    println!("Two equal coins are not one coin with two names. A plan that reads one coin for both:");
    for attack in adversarial::attacks()?.iter().take(1) {
        match replay(&attack.proof) {
            Verdict::Rejected(why) => println!("  rejected: {why}"),
            other => return refuse(Code::Malformed, format!("{}: {other:?}", attack.name)),
        }
    }
    Ok(())
}

/// The planner gets the same model twice and is only told what is asked.
fn two_questions(about: &str, asks: [&str; 2]) -> Outcome<()> {
    let cases: Vec<_> = asks.iter().filter_map(|ask| fixtures::case(&format!("{about}/{ask}"))).collect();
    let [first, second] = &cases[..] else { return refuse(Code::Malformed, "these cases are not there") };
    if first.model != second.model {
        return refuse(Code::Malformed, "the two questions are not about the same model");
    }
    let mut names = vec![];
    match &first.model {
        Model::Finite(expr) => {
            println!("The model:\n\n{}", expr.describe());
            names = expr.flat().wires.iter().map(|w| w.name()).collect();
        }
        Model::Network(net) => {
            let units: Vec<String> = net.network.layers().iter().map(|l| l.1.len().to_string()).collect();
            println!("The model: from {} to {}, with layers of {} units.\n", net.from.join(", "), net.to.join(", "), units.join(", "));
        }
    }
    for case in &cases {
        let proof = prove(&case.model, &case.question, &Rules::all(), &Limits::default(), &case.points)?;
        let plan = Plan::deserialize(&proof["plan"])?;
        println!("What is {}?", case.question.outputs.join(" and "));
        let (which, some, all) = bench::kept(&plan, &case.model);
        let what = if matches!(case.model, Model::Finite(_)) { "tables" } else { "units" };
        println!("  keeps {some} of {all} {what}: {which}");
        println!("{}", plan.describe(|w| names[w].clone()));
        println!("{}", describe(&Answer::deserialize(&proof["answer"])?));
        verdict("  the separate check", &proof)?;
        println!();
    }
    Ok(())
}

/// A table with one line for each number, for small answers. For a network, its first points.
fn describe(answer: &Answer) -> String {
    let (inputs, outputs, rows) = match answer {
        Answer::Table { inputs, outputs, rows } => (inputs, outputs, rows),
        Answer::Points { outputs, points, values } => {
            let list = |numbers: &[plan::Q]| numbers.iter().map(|x| x.0.to_string()).collect::<Vec<_>>().join(", ");
            let one = |(x, y): (&Vec<plan::Q>, &Vec<plan::Q>)| format!("  {} at ({}): {}", outputs.join(", "), list(x), list(y));
            let mut lines: Vec<String> = points.iter().zip(values).take(3).map(one).collect();
            lines.push(format!("  and at {} more points", points.len().saturating_sub(3)));
            return lines.join("\n");
        }
    };
    let point = |wires: &[plan::Named], k: usize| {
        let sizes: Vec<usize> = wires.iter().map(|w| w.labels.len()).collect();
        let at = plan::digits(k, &sizes);
        wires.iter().zip(at).map(|(w, v)| format!("{} = {}", w.name, w.labels[v])).collect::<Vec<_>>().join(", ")
    };
    let mut lines = vec![];
    for (r, row) in rows.iter().enumerate() {
        for (c, p) in row.iter().enumerate() {
            let given = if inputs.is_empty() { String::new() } else { format!(" if {}", point(inputs, r)) };
            lines.push(format!("  {}{given}: {}", point(outputs, c), p.0));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A proof must be about its own case, and none may be missing or too many.
    #[test]
    fn a_proof_cannot_stand_in_for_another() {
        let directory = std::env::temp_dir().join(format!("compile_exactly_{}", std::process::id()));
        let write = |name: &str, text: String| std::fs::write(directory.join(name), text).unwrap();
        std::fs::create_dir_all(directory.join("proofs")).unwrap();
        let cases: Vec<_> = fixtures::small().into_iter().take(2).collect();
        let expected: Vec<Expected> = cases.iter().map(|c| Expected::of(c).unwrap()).collect();
        let proofs: Vec<String> =
            cases.iter().map(|c| prove(&c.model, &c.question, &Rules::all(), &Limits::default(), &c.points).unwrap().to_string()).collect();
        let files: Vec<String> = expected.iter().map(|e| format!("proofs/{}", e.file())).collect();
        write("manifest.json", json!({ "cases": expected }).to_string());
        write("records.jsonl", String::new());
        write(&files[0], proofs[0].clone());
        assert!(verify_all(&directory).is_err(), "one is missing");
        write("records.jsonl", json!({ "id": cases[1].id, "path": "plan", "status": "refused" }).to_string());
        assert!(verify_all(&directory).is_ok(), "one was refused");
        write(&files[1], proofs[0].clone());
        assert!(verify_all(&directory).is_err(), "a good proof of the other question");
        write(&files[1], proofs[1].clone());
        assert!(verify_all(&directory).is_ok());
        write("proofs/more.json", proofs[1].clone());
        assert!(verify_all(&directory).is_err(), "one too many");
        std::fs::remove_file(directory.join("proofs/more.json")).unwrap();
        let mut other = expected.clone();
        other[1].model = "0".into();
        write("manifest.json", json!({ "cases": other }).to_string());
        assert!(verify_all(&directory).is_err(), "two questions with two models");
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
