//! The outer record: what binds a question about a model as given to a proof about a smaller one.
//!
//! # The text
//!
//! One JSON object with one field on each line, in this order. A reader needs one line at a time.
//!
//! | line | holds |
//! |---|---|
//! | `format` | [`FORMAT`] |
//! | `rule` | [`RULE`]. Change it when the meaning of a map changes |
//! | `question` | the question, as the old planner has it |
//! | `program` | the model as given: `{"expr": ..}` in the form of `Expr::to_json`, or `{"sum": ..}` of [`Sum`] |
//! | `maps` | each different map once: for every label of a wire the number of its block |
//! | `how` | [`How`]: which map each wire has, or the classes of a sum and the order of adding |
//! | `proof` | one line for each different inner proof, an unchanged object of `plan::prove` |
//! | `parts` | all [`Part`]s |
//! | `answer` | the answer, as the old planner has it |
//!
//! **Maps.** Blocks are numbered as they first appear among the labels, so equal maps are equal lists. A map
//! that keeps every point apart keeps the labels of the wire. All others have the labels `0`, `1`, and so on. Names
//! never change. The outputs that are asked for keep every point apart.
//!
//! **The reduced expression** has the same form as the given one, table by table. For a [`Sum`] it is
//! what [`crate::structural`] says. It is not in the record: a checker makes it from the program and the maps,
//! and compares it with the models of the proofs.
//!
//! **Parts.** A part of an expression that has no inputs and one output is a draw of its own, whatever is around it, as
//! an expression has no way to use a draw from outside without an input. So it can be replaced by a
//! table with its law. `at` is the way to it in the reduced expression: the numbers of the parts of
//! each `then` or `beside` from the outside in, and `[]` for the whole. A part has the proof with the number
//! `proof`. The model of that proof is the expression at `at`, in which each part that is directly inside of it
//! is replaced by a table without inputs, with the one row that the answer of that part has.
//! `uses` are the numbers of those parts, from left to right. All are smaller than the number of the part
//! itself, every part but the last is used once, and the last is the whole. Two parts can have the same proof if
//! they have the same model and question. They are still two draws.
//!
//! The question of the last part is the question of the record. That of any other is its only output.
//!
//! **Size.** The program, the maps, the parts and the proofs each grow with the number of gates.

use crate::expr::{Expr, Op};
use crate::plan::{refuse, Answer, Code, Outcome, Question};
use crate::structural::Sum;
use crate::work::Work;
use serde::de::{DeserializeOwned, Error};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{json, Value};

pub const FORMAT: &str = "compile_representations/1";
pub const RULE: &str = "local_maps/1";

/// A model as given.
#[derive(Clone, Debug, PartialEq)]
pub enum Program {
    Expr(Expr),
    Sum(Sum),
}

/// The number of the map of each wire, by the numbers of `Flat`, and the same inside of each `repeat`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Places {
    pub of: Vec<usize>,
    pub inside: Vec<(usize, Places)>,
}

/// How to add up a sum. See [`crate::structural`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    Left,
    Balanced,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum How {
    /// For an expression.
    Maps(Places),
    /// For a sum: the map from the counts 0, 1, .. up to the largest one to their classes.
    Classes { map: usize, order: Order },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub at: Vec<usize>,
    pub uses: Vec<usize>,
    pub proof: usize,
}

/// A record in memory. What is long stays text until somebody looks at it.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub question: Question,
    /// The text of the program.
    pub program: String,
    pub maps: Vec<Vec<usize>>,
    pub how: How,
    /// The texts of the inner proofs.
    pub proofs: Vec<String>,
    pub parts: Vec<Part>,
    pub answer: Answer,
}

impl Record {
    pub fn text(&self, work: &mut Work) -> Outcome<String> {
        let mut out = String::new();
        let mut line = |name: &str, value: &str| {
            work.record(out.len() + value.len())?;
            [r#"{""#, name, r#"":"#, value, "}\n"].iter().for_each(|s| out.push_str(s));
            Outcome::Ok(())
        };
        line("format", &json!(FORMAT).to_string())?;
        line("rule", &json!(RULE).to_string())?;
        line("question", &json!(self.question).to_string())?;
        line("program", &self.program)?;
        line("maps", &json!(self.maps).to_string())?;
        line("how", &json!(self.how).to_string())?;
        self.proofs.iter().try_for_each(|p| line("proof", p))?;
        line("parts", &json!(self.parts).to_string())?;
        line("answer", &json!(self.answer).to_string())?;
        Ok(out)
    }

    /// Read a record. This only looks at its form. Whether it is right is for [`crate::recheck`],
    /// which does not use this.
    pub fn read(text: &str, work: &mut Work) -> Outcome<Self> {
        work.record(text.len())?;
        let mut lines = text.lines().peekable();
        let mut next = |name: &str| match lines.next_if(|l| field(l, name).is_some()).and_then(|l| field(l, name)) {
            Some(value) => Ok(value.to_string()),
            None => refuse(Code::Malformed, format!("the line `{name}` is missing")),
        };
        if from::<String>(&next("format")?)? != FORMAT || from::<String>(&next("rule")?)? != RULE {
            return refuse(Code::Malformed, "this is a record of another version");
        }
        let (question, program, maps, how) = (from(&next("question")?)?, next("program")?, from(&next("maps")?)?, from(&next("how")?)?);
        let proofs = std::iter::from_fn(|| next("proof").ok()).collect();
        let (parts, answer) = (from(&next("parts")?)?, from(&next("answer")?)?);
        match lines.next() {
            None => Ok(Self { question, program, maps, how, proofs, parts, answer }),
            Some(_) => refuse(Code::Malformed, "there is a line too many"),
        }
    }
}

/// What a line `{"name":value}` holds.
fn field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    line.strip_prefix(r#"{""#)?.strip_prefix(name)?.strip_prefix(r#"":"#)?.strip_suffix('}')
}

fn from<T: DeserializeOwned>(text: &str) -> Outcome<T> {
    Ok(serde_json::from_str(text)?)
}

// ------------------------------------------------------------------ programs as text

/// `Expr::to_json` and `Expr::from_json` hold the whole expression several times at once: as numbers,
/// as text for each number and as a tree of JSON values. For 4,096 leaves that is more than the memory that a
/// process may have. These two write and read the same text, one table at a time.
impl Program {
    pub fn text(&self) -> String {
        let mut out = String::new();
        match self {
            Program::Expr(expr) => {
                out.push_str(r#"{"expr":"#);
                write(expr, &mut out);
                out.push('}');
            }
            Program::Sum(sum) => out.push_str(&json!({ "sum": sum }).to_string()),
        }
        out
    }

    pub fn read(text: &str) -> Outcome<Self> {
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Text {
            Expr(Read),
            Sum(Sum),
        }
        Ok(match from(text)? {
            Text::Expr(Read(expr)) => Program::Expr(expr),
            Text::Sum(sum) => Program::Sum(sum.checked()?),
        })
    }

    pub fn expr(&self) -> Outcome<&Expr> {
        match self {
            Program::Expr(expr) => Ok(expr),
            Program::Sum(_) => refuse(Code::Unsupported, "this is only for an expression"),
        }
    }
}

fn write(expr: &Expr, out: &mut String) {
    let (name, parts) = match expr.op() {
        Op::Then(parts) => ("then", parts),
        Op::Beside(parts) => ("beside", parts),
        _ => return out.push_str(&expr.to_json().to_string()),
    };
    out.push_str(&format!(r#"{{"{name}":["#));
    for (k, part) in parts.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        write(part, out);
    }
    out.push_str("]}");
}

/// An expression that is made while the text is read.
struct Read(Expr);

impl<'de> Deserialize<'de> for Read {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(rename_all = "snake_case")]
        enum Text {
            Then(Vec<Read>),
            Beside(Vec<Read>),
            Table(One<0>),
            Pick(One<1>),
            Repeat(One<2>),
        }
        let all = |parts: Vec<Read>| parts.into_iter().map(|p| p.0).collect();
        match Text::deserialize(d)? {
            Text::Then(parts) => Expr::then(all(parts)),
            Text::Beside(parts) => Expr::beside(all(parts)),
            Text::Table(One(e)) | Text::Pick(One(e)) | Text::Repeat(One(e)) => Ok(e),
        }
        .map(Read)
        .map_err(D::Error::custom)
    }
}

/// A single node, through `Expr::from_json`.
struct One<const KIND: usize>(Expr);

impl<'de, const KIND: usize> Deserialize<'de> for One<KIND> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let inner = Value::deserialize(d)?;
        Expr::from_json(&json!({ ["table", "pick", "repeat"][KIND]: inner })).map(One).map_err(D::Error::custom)
    }
}
