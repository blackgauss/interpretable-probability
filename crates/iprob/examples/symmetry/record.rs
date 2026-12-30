//! What a run writes down, and what every part of the experiment has in common.
//!
//! A run is a new directory with three files.
//!
//! | file | what | when it is written |
//! |---|---|---|
//! | `manifest.json` | [`Manifest`]: the code, the machine, the limits and every case | before the first case |
//! | `records.jsonl` | one [`Record`] on each line, in the order of the manifest | after each case |
//! | `summary.json` | [`Summary`]: how many of each status, and the hash of the records | at the end |
//!
//! A directory without `summary.json` is a run that did not end. Every case of the manifest has a
//! record, also if it failed or took too long.
//!
//! # How things are written
//!
//! - A truth table or a prediction for every input is in the order of the inputs, and the last
//!   input changes fastest. As text, the first character is the row where all inputs are 0.
//! - A gate is a number below 16 as in `learn_a_program`: bit `2 * left + right` is its output, the
//!   lowest bit first. So AND is 8, OR is 14 and XOR is 6. This is not the order of the text of a
//!   truth table, where AND is `0001`.
//! - A program has `inputs` inputs. In `nodes`, the number `i < inputs` is input `i`, and
//!   `inputs + k` is the result of node `k`. The last node is the root.
//! - An exact number is text: `3/7`, or `2` without a denominator. A float is a JSON number.
//! - A partition is the block of each point, with blocks numbered as they first appear.
//! - A permutation is its images: `p[i]` is where `i` goes. A map between the rates of two programs
//!   is one too: rate `b` of the first one stands at place `blocks[b]` of the second.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;

/// Changes if the files change in a way that an older checker would get wrong.
pub const FORMAT: &str = "symmetry/1";

/// How much to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Small sizes, and seeds that the full run does not use.
    Pilot,
    Full,
    /// What was added when the results of the full run were known. It decides nothing.
    Later,
}

/// How a case ended. Anything but `Complete` says why in `refusal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// All that was asked was done. Never for a search that was stopped.
    Complete,
    /// A search was stopped by its own limit. What is there was checked, but there may be more.
    BudgetExhausted,
    /// The program does not know how to do this. It says nothing about whether it can be done.
    Unsupported,
    /// Something went wrong.
    Failed,
    /// The whole case was stopped from outside, so there is no result.
    TimedOut,
}

/// Why something was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    /// The search visited as many nodes as it may.
    NodeLimit,
    /// The search or the case took as long as it may.
    TimeLimit,
    /// The search made as many candidates as it may.
    CandidateLimit,
    /// This would need a table of every combination, which is too large.
    TooLarge,
    /// An action for which there is no method.
    UnknownAction,
    /// A map was asked for without the proof it needs.
    NoCertificate,
    /// A permutation does not keep the relation.
    NotPreserved,
    /// A certificate that is wrong: a key, a map of rates, a partition or a witness.
    BadCertificate,
    /// The input does not make sense, such as a wrong length or an unknown name.
    Malformed,
    /// A run directory or a file is already there.
    AlreadyThere,
    /// This part of the experiment does not exist yet.
    NotBuilt,
    /// Something outside failed: a file, a process, or a check that should have passed.
    Broken,
}

impl Code {
    /// The status of a case that ended with this.
    pub fn status(self) -> Status {
        match self {
            Code::NodeLimit | Code::TimeLimit | Code::CandidateLimit => Status::BudgetExhausted,
            Code::TooLarge | Code::UnknownAction | Code::NoCertificate | Code::NotBuilt => Status::Unsupported,
            _ => Status::Failed,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Refusal {
    pub code: Code,
    pub detail: String,
}

pub type Outcome<T> = Result<T, Refusal>;

pub fn refuse<T>(code: Code, detail: impl fmt::Display) -> Outcome<T> {
    Err(Refusal { code, detail: detail.to_string() })
}

/// An error unless `holds`. For checks that have to pass.
pub fn require(holds: bool, what: impl fmt::Display) -> Outcome<()> {
    if holds { Ok(()) } else { refuse(Code::Broken, what) }
}

impl From<iprob::Error> for Refusal {
    fn from(e: iprob::Error) -> Self {
        Self { code: Code::Malformed, detail: e.to_string() }
    }
}

impl From<iprob_symmetry::Error> for Refusal {
    fn from(e: iprob_symmetry::Error) -> Self {
        let code = match e {
            iprob_symmetry::Error::NotPreserved(_) => Code::NotPreserved,
            iprob_symmetry::Error::Unsupported(_) => Code::UnknownAction,
            iprob_symmetry::Error::Inconsistent(_) => Code::BadCertificate,
            _ => Code::Malformed,
        };
        Self { code, detail: e.to_string() }
    }
}

impl From<std::io::Error> for Refusal {
    fn from(e: std::io::Error) -> Self {
        Self { code: Code::Broken, detail: e.to_string() }
    }
}

impl From<serde_json::Error> for Refusal {
    fn from(e: serde_json::Error) -> Self {
        Self { code: Code::Malformed, detail: e.to_string() }
    }
}

/// Where a piece of structure came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    /// The method was told.
    Supplied,
    /// The method chose it from data. It can be wrong.
    Inferred,
    /// Taken to be so, and not checked.
    Assumed,
    /// Checked in every case, or by an argument that is given.
    Proved,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Structure {
    /// For example `wiring`, `gates`, `groups` or `symmetry`.
    pub what: String,
    pub origin: Origin,
    /// By whom or how, in a few words.
    pub how: String,
}

pub fn structure(what: &str, origin: Origin, how: &str) -> Structure {
    Structure { what: what.into(), origin, how: how.into() }
}

/// A program with the rate of yes for each value of its root.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Written {
    pub inputs: usize,
    pub nodes: Vec<[usize; 2]>,
    pub gates: Vec<u8>,
    /// Exact numbers.
    pub rates: [String; 2],
}

/// Points and edges with their values as text. Two values are equal exactly if their text is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Graph {
    pub points: Vec<String>,
    /// From, to and value. A pair that is not here has no edge.
    pub edges: Vec<(usize, usize, String)>,
}

/// Something that can be checked without the code that made it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Certificate {
    /// Permutations that keep every value of the graph, and their orbits. With `complete` there
    /// are no other orbits, but this alone does not prove it: a checker has to search.
    Symmetry { graph: Graph, generators: Vec<Vec<usize>>, orbits: Vec<usize>, unresolved: Vec<Vec<usize>>, nodes: u64, complete: bool },
    /// Two programs that predict the same for every input, checked on every input. `key` is the
    /// truth table of the root of `to`, and starts with 0. Value `b` of the root of `from` is
    /// value `blocks[b]` of the root of `to`, and its rate goes there too.
    Transport { from: Written, to: Written, key: String, blocks: [usize; 2] },
    /// The same for programs that are too wide for that. Flip the output of each node in `flips`,
    /// one after the other: its gate is negated, and so is that side of every gate that uses it,
    /// also of a gate that ignores it. If the node is the root, the two rates change places.
    /// The result is `to`, gate by gate.
    Flips { from: Written, to: Written, flips: Vec<usize> },
    /// A table that depends on the block alone: row `x` of `rows` is row `blocks[x]` of `reduced`.
    Factor { rows: Vec<Vec<String>>, blocks: Vec<usize>, reduced: Vec<Vec<String>> },
    /// The same for a chain: the total of row `x` of `rows` over the states in block `b` is entry
    /// `b` of row `blocks[x]` of `reduced`.
    Lumped { rows: Vec<Vec<String>>, blocks: Vec<usize>, reduced: Vec<Vec<String>> },
    /// A table that does not depend on the block alone: the two points are in one block, and their
    /// rows differ at `output`.
    NotAFactor { rows: Vec<Vec<String>>, blocks: Vec<usize>, points: [usize; 2], output: usize },
    /// Two partitions of the same points where neither is finer: the points of `first` are
    /// together in `one` and apart in `other`, and those of `second` the other way round.
    Incomparable { one: Vec<usize>, other: Vec<usize>, first: [usize; 2], second: [usize; 2] },
}

/// One case. All of it but `cost` is the same each time, unless a search was stopped by the clock.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub format: String,
    /// `family/...`, such as `demo/first`. This alone decides the case: `one ID` runs it again.
    pub id: String,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Refusal>,
    /// Everything that the case depends on, with its seed if it has one.
    pub settings: Value,
    pub structure: Vec<Structure>,
    /// The answers and all counts that do not depend on the clock.
    pub result: Value,
    pub certificates: Vec<Certificate>,
    /// What can differ between runs: `seconds` is an object of times, `peak_rss_kib` is the most
    /// memory of the process, and `process_seconds` is its whole life as seen from outside.
    pub cost: Value,
}

impl Record {
    pub fn new(id: &str, settings: Value) -> Self {
        Self {
            format: FORMAT.into(),
            id: id.into(),
            status: Status::Complete,
            refusal: None,
            settings,
            structure: vec![],
            result: Value::Null,
            certificates: vec![],
            cost: Value::Object(Default::default()),
        }
    }

    /// The record of a case that has no result.
    pub fn without(id: &str, status: Status, refusal: Refusal) -> Self {
        Self { status, refusal: Some(refusal), ..Self::new(id, Value::Null) }
    }

    /// The part that has to come out the same when the case is run again.
    pub fn lasting(&self) -> Self {
        Self { cost: Value::Null, ..self.clone() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// For each case as a whole. A case that takes longer is stopped and gets a record that says so.
    pub seconds_per_case: u64,
    /// Threads in each process. Cases run one after the other.
    pub threads: usize,
}

/// What a run is going to do.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub stage: Stage,
    pub limits: Limits,
    /// Every case, in order.
    pub cases: Vec<String>,
    /// Families that have no cases because their code is not there yet.
    pub not_built: Vec<String>,
    /// What has to hold for each decision, fixed before the run.
    pub criteria: BTreeMap<String, String>,
    /// The commit, if there is one, and whether files differ from it.
    pub revision: Option<String>,
    pub changed: Option<bool>,
    /// The `sha256` of each file that the result depends on, by its path from the repository root.
    pub files: BTreeMap<String, String>,
    /// The `sha256` of the program that ran.
    pub program: String,
    pub machine: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary {
    pub format: String,
    /// How many cases ended in each way.
    pub statuses: BTreeMap<Status, usize>,
    pub seconds: f64,
    /// The `sha256` of `records.jsonl`.
    pub records: String,
    pub manifest: String,
}
