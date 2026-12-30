//! Can symmetry make model search smaller? Some programs say the same thing in different ways.
//! This looks for them, tries each of them once, and asks what the remaining models predict.
//!
//! ```bash
//! cargo run --release -p iprob --example symmetry -- demo          # all programs on four bits
//! cargo run --release -p iprob --example symmetry -- check         # every part against slower ways
//! cargo run --release -p iprob --example symmetry -- pilot DIR     # small sizes, into a new directory
//! cargo run --release -p iprob --example symmetry -- run DIR       # everything, into a new directory
//! cargo run --release -p iprob --example symmetry -- verify DIR    # check a run
//! cargo run --release -p iprob --example symmetry -- later DIR     # what was added after the run
//! cargo run --release -p iprob --example symmetry -- cases         # the names of all cases
//! cargo run --release -p iprob --example symmetry -- one CASE      # one case again, as JSON
//! ```
//!
//! Some cases ask the compiler of another example, which has to be built first:
//! `cargo build --release -p iprob --example compile_exactly`. Without it they say so.
//!
//! `record.rs` says what the files of a run hold.

// Some of what the files share is only used once all of them are written.
#![allow(dead_code)]

mod adapters;
mod bench;
mod demo;
mod later;
mod learners;
mod models;
mod oracle;
mod record;
#[path = "data.rs"]
mod samples;

// The files of the previous experiment, as they are. They call each other `crate::data` and so
// on, so they have to keep these names here.
#[path = "../learn_a_program/data.rs"]
mod data;
#[path = "../learn_a_program/program.rs"]
mod program;
#[path = "../learn_a_program/score.rs"]
mod score;
#[path = "../learn_a_program/search.rs"]
mod search;

use record::{refuse, Code, Outcome, Record, Stage};
use serde_json::json;
use std::path::Path;

const USAGE: &str = "say `demo`, `check`, `pilot DIR`, `run DIR`, `verify DIR`, `later DIR`, `cases` or `one CASE`";

/// A part of the experiment. Its cases are called `name/...`.
pub struct Family {
    pub name: &'static str,
    /// The names of its cases, in order. They must not depend on anything but the stage.
    pub cases: fn(Stage) -> Outcome<Vec<String>>,
    /// Do one case, given its whole name.
    pub run: fn(&str) -> Outcome<Record>,
    /// Check it on small cases against slower ways, and say in a few words what was checked.
    pub check: fn() -> Outcome<String>,
}

pub const FAMILIES: [Family; 7] = [
    Family { name: "demo", cases: demo::cases, run: demo::run, check: demo::check },
    Family { name: "models", cases: models::cases, run: models::run, check: models::check },
    Family { name: "adapters", cases: adapters::cases, run: adapters::run, check: adapters::check },
    Family { name: "learners", cases: learners::cases, run: learners::run, check: learners::check },
    Family { name: "oracle", cases: oracle::cases, run: oracle::run, check: oracle::check },
    Family { name: "bench", cases: bench::cases, run: bench::run_one, check: bench::check },
    Family { name: "later", cases: later::cases, run: later::run, check: later::check },
];

fn main() -> Outcome<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["demo"] => demo::show(),
        ["check"] => check(),
        ["pilot", directory] => bench::run(Path::new(directory), Stage::Pilot),
        ["run", directory] => bench::run(Path::new(directory), Stage::Full),
        ["later", directory] => bench::run(Path::new(directory), Stage::Later),
        ["verify", directory] => oracle::verify(Path::new(directory)),
        ["cases"] => {
            bench::manifest(Stage::Full)?.cases.iter().for_each(|id| println!("{id}"));
            Ok(())
        }
        ["one", id] => {
            println!("{}", serde_json::to_string(&one(id))?);
            Ok(())
        }
        _ => refuse(Code::Malformed, USAGE),
    }
}

/// The record of one case, also if it was refused.
pub fn one(id: &str) -> Record {
    let family = FAMILIES.iter().find(|family| id.split('/').next() == Some(family.name));
    let done = family.map_or_else(|| refuse(Code::Malformed, format!("there is no case `{id}`")), |family| (family.run)(id));
    let mut record = done.unwrap_or_else(|why| Record::without(id, why.code.status(), why));
    record.cost["peak_rss_kib"] = json!(bench::peak_memory());
    record
}

/// Check every part. One that fails or is not there does not stop the others.
fn check() -> Outcome<()> {
    let mut bad = vec![];
    for family in FAMILIES {
        match (family.check)() {
            Ok(what) => println!("{}: {what}", family.name),
            Err(why) => {
                println!("{}: {:?}: {}", family.name, why.code, why.detail);
                bad.push(family.name);
            }
        }
    }
    if bad.is_empty() { Ok(()) } else { refuse(Code::Broken, format!("not passed: {}", bad.join(", "))) }
}
