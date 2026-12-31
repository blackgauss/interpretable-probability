//! Answer one question about a model: find the maps, decide if they are worth it, and hand either the
//! smaller expression or the one that was given to the old planner, which is used as it is.
//!
//! The planner of this file gets a [`Program`] and a [`Question`], and a number of uses. It is never given
//! the name of a case, a seed, the true blocks or how many there should be.
//!
//! | what | done once | done for each use |
//! |---|---|---|
//! | [`compile`] | find the maps, check every table, plan, write, check | carry out the plan |
//! | [`reuse`] | check every table with maps that are there already | |
//! | [`Kept`] | nothing more | add up the new laws in their blocks, carry out the plan |
//!
//! **What a checked structure rests on.** The maps are right for the wiring, the names and labels, and every
//! table that reads a wire, and for the outputs that are asked for. They do not depend on the law of a draw at the
//! start, as a table without inputs has only one row. So [`Kept`] takes new laws and nothing else. For any other
//! change [`Kept::laws`] says no and names the table, and [`reuse`] looks at every table again.
//!
//! | here | callers | nearest operation | what that lacks |
//! |---|---|---|---|
//! | [`reuse`] | the demo for other questions and for a changed table, the tests. Nothing that was measured | [`candidate`] | maps that somebody has already. It is `hierarchy::rebuild` and [`compile`] without the search |
//! | [`asking`] | the demo, the tests, both with [`reuse`] for new readouts. Nothing that was measured | `Maps` as they were found | outputs that are asked for later stay whole |
//! | [`Kept`] | `bench.rs` for 100 answers, the demo, the tests; for expressions and for sums | `finite::ready` | new laws on the blocks, and the refusal of any other change |
//! | `with` | [`Kept::model`], [`Kept::given`] | `Expr::then` and its like | the same expression with some other tables |
//!
//! None of them adds or multiplies chances in a new way: that is all in `finite` and in [`crate::local`].
//!
//! **If something is over a limit.** With [`Mode::Auto`] a search that is stopped, or a smaller model that cannot be
//! planned, leaves the model as given, and the reason is kept. If that is over a limit too, nothing has been
//! worked out and the refusal has both reasons. There is no other way out, and no answer that is only close.

use crate::expr::{Expr, Op, What};
use crate::finite;
use crate::hierarchy::{cut, discover, piece, rebuild, Maps, Rebuilt, Witness};
use crate::local::{added_up, everything, is_everything, nothing};
use crate::plan::{common_bits, refuse, Answer, Code, Counts, Estimate, Outcome, Plan, Question, Refusal, Rules, Size, FORMAT, Q};
use crate::record::{How, Order, Part, Program, Record};
use crate::structural::{classes, on_classes, Sum};
use crate::work::{Stage, Work};
use iprob::{rat_zero, Arrow, Rational, Space};
use iprob_symmetry::Partition;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Whether to use the smaller model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Always, or say why it cannot be done.
    On,
    /// Never. No maps are looked for.
    Off,
    /// If it looks cheaper for this many questions that share the maps. If there are no maps, the
    /// model as given.
    Auto { uses: u64 },
}

/// Maps that were found and checked, and what they lead to.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// For a sum there is one map, from the counts to their classes.
    pub maps: Maps,
    pub reduced: Expr,
    /// How a sum is added up. `None` for an expression, which has its own order.
    pub order: Option<Order>,
}

// ------------------------------------------------------------------ costs

/// Nanoseconds for each stage, as estimated from the shapes alone or as seen. [`Choice`] has both, and they are never mixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cost {
    pub discover: u64,
    pub plan: u64,
    /// For one use. All others are for all uses together.
    pub execute: u64,
    pub write: u64,
    pub check: u64,
}

/// Nanoseconds for one of each, from pilot seeds 900 and 901 of `tree/mod8` with 16 to 1,024 leaves, on one machine that was
/// also in use by others. In its quieter minutes single stages took between half and three times the estimate, and most when a
/// few long fractions of two blocks were multiplied. In busy minutes everything took two to three times as long, with maps and
/// without. Two things are known to be missing. In a chain that is repeated the fractions get long, and there carrying out took up to
/// 16 times the estimate, again with maps and without. For tables with fewer than about 50 numbers the names take longer to
/// write than the numbers, up to ten times for a sum. A wrong estimate costs time and never an answer.
mod rate {
    /// To find and check maps, for each number in the tables as given.
    pub const DISCOVER: u64 = 100;
    /// To plan, for each table.
    pub const PLAN: u64 = 9_000;
    /// To carry out, for each addition and multiplication of the estimate. Many of those of a table with zeros are
    /// skipped, and those on long fractions take longer.
    pub const EXECUTE: u64 = 300;
    /// To write, for each number in the tables that the certificate holds.
    pub const WRITE: u64 = 200;
    /// To check a proof, for each number in the tables of its model. The plan is carried out again, which comes on top.
    pub const CHECK: u64 = 1_300;
    /// To read the model as given next to the proofs and compare it with the maps, for each number in its tables.
    pub const COMPARE: u64 = 300;
}

impl Cost {
    /// Do something and see how long each stage of it took.
    fn seen(work: &mut Work, something: impl FnOnce(&mut Work) -> Outcome<Compiled>) -> Outcome<Compiled> {
        let wall = |work: &Work| [Stage::Discover, Stage::Plan, Stage::Execute, Stage::Write, Stage::Check].map(|s| work.stages.get(&s).map_or(0, |c| c.wall_ns));
        let before = wall(work);
        let mut done = something(work)?;
        let after = wall(work);
        let [discover, plan, execute, write, check] = std::array::from_fn(|k| after[k] - before[k]);
        done.choice.seen = Self { discover, plan, execute, write, check };
        Ok(done)
    }

    /// Everything that is still to be done if the maps are there. The search is not in it, as it is done by then.
    fn left(&self, uses: u64) -> u64 {
        [self.plan, self.execute.saturating_mul(uses), self.write, self.check].into_iter().fold(0, u64::saturating_add)
    }

    /// `proved` are the numbers in the tables of the model that is run, and `compared` those of the model as given if it is another
    /// one. `run` is the plan that is carried out.
    fn expected(discover: u64, tables: u64, proved: u64, compared: u64, run: &Estimate) -> Self {
        let operations = small(&Size(&run.additions.0 + &run.multiplications.0));
        let execute = operations.saturating_mul(rate::EXECUTE);
        let check = [proved.saturating_mul(rate::CHECK), compared.saturating_mul(rate::COMPARE), execute].into_iter().fold(0, u64::saturating_add);
        Self { discover, plan: tables * rate::PLAN, execute, write: proved.saturating_add(compared).saturating_mul(rate::WRITE), check }
    }
}

fn small(n: &Size) -> u64 {
    n.small().map_or(u64::MAX, |n| n as u64)
}

/// What each way is expected to take, and which one was taken.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub mode: Mode,
    /// The estimates of the old planner for the two plans, in operations and table sizes.
    pub plain: Option<Estimate>,
    pub reduced: Option<Estimate>,
    /// The same as times, with all stages, for the model as given and for the smaller one.
    pub expected: [Option<Cost>; 2],
    /// What this file did took so long, with both plans if both were made, and one use. The check is not in it, as it is done elsewhere.
    pub seen: Cost,
    pub take_reduced: bool,
    pub why: String,
}

impl Choice {
    fn new(mode: Mode) -> Self {
        Self { mode, plain: None, reduced: None, expected: [None, None], seen: Cost::default(), take_reduced: false, why: String::new() }
    }

    /// The search is done and its time is gone either way, so only what is left counts. A tie goes to the
    /// model as given.
    fn decide(&mut self, uses: u64) {
        let [plain, reduced] = self.expected.map(|c| c.map(|c| c.left(uses)));
        let ms = |ns: u64| format!("{}.{:03} ms", ns / 1_000_000, ns / 1_000 % 1_000);
        (self.take_reduced, self.why) = match (plain, reduced) {
            (Some(plain), Some(reduced)) => (reduced < plain, format!("what is left for {uses} uses is estimated at {} with maps and {} without", ms(reduced), ms(plain))),
            (None, Some(_)) => (true, "the model as given is over a limit".into()),
            (_, None) => (false, "there is no smaller model".into()),
        };
    }
}

// ------------------------------------------------------------------ one question

/// What can be checked without this file.
#[derive(Clone, Debug, PartialEq)]
pub enum Certificate {
    /// The text of a proof of the old planner about the model as given, for [`crate::verify::replay`].
    Plain(String),
    /// For [`crate::recheck::replay`].
    Reduced(Record),
}

#[derive(Debug)]
pub struct Compiled {
    /// Also there if it was declined. `None` if nobody looked for one.
    pub candidate: Option<Outcome<Candidate>>,
    pub choice: Choice,
    /// The plan that was chosen, for the whole of its model.
    pub plan: Plan,
    pub certificate: Certificate,
    pub answer: Answer,
    /// What was counted while the plan was carried out.
    pub observed: Counts,
}

/// The most tables in one inner proof. The old checker needs a whole proof in memory at once. For the 2,047 tables of a tree
/// with 1,024 leaves and all eight values that was 125 MiB. With 4,096 leaves one proof for everything did not fit into
/// 512 MiB. Cut like this, checking the record took 332 MiB, with the model as given in it.
pub const PIECE: usize = 1 << 10;

type Planned = (Plan, finite::Ready);
/// A plan for the whole, and where to cut it for the proofs.
type Pieces = (Planned, Vec<Part>);

fn plan(expr: &Expr, question: &Question, work: &mut Work) -> Outcome<Planned> {
    let limits = work.caps.plan.clone();
    work.stage(Stage::Plan, |_| finite::compile(expr, question, &Rules::all(), &limits))
}

/// All that can go wrong with a smaller model once it is there, before anything is worked out.
fn pieces(small: &Expr, question: &Question, work: &mut Work) -> Outcome<Pieces> {
    Ok((plan(small, question, work)?, work.stage(Stage::Plan, |_| cut(small, PIECE))?))
}

pub fn compile(program: &Program, question: &Question, mode: Mode, work: &mut Work) -> Outcome<Compiled> {
    match program {
        Program::Expr(expr) => Cost::seen(work, |work| choose(program, expr, question, mode, work)),
        Program::Sum(sum) => add_up(sum, question, Order::Balanced, mode, work),
    }
}

/// How many lists and objects of the JSON text of an expression are inside each other. A table has five, down to the labels of a wire.
fn nested(expr: &Expr) -> usize {
    match expr.op() {
        Op::Then(parts) | Op::Beside(parts) => 2 + parts.iter().map(nested).max().unwrap_or(0),
        Op::Repeat(body, _) => 2 + nested(body),
        Op::Table(_) | Op::Pick(_) => 5,
    }
}

fn choose(program: &Program, expr: &Expr, question: &Question, mode: Mode, work: &mut Work) -> Outcome<Compiled> {
    // every certificate has the model as given in it, two levels down
    let deep = nested(expr) + 2;
    if deep > DEEPEST {
        return refuse(Code::Unsupported, format!("the model as given is nested {deep} deep, and no certificate of more than {DEEPEST} can be read back"));
    }
    let (numbers, tables) = work.stage(Stage::Plan, |_| {
        let flat = expr.flat();
        Ok((small(&flat.entries()), flat.nodes.len() as u64))
    })?;
    let search = numbers.saturating_mul(rate::DISCOVER);
    let mut choice = Choice::new(mode);
    // The planner says what the model as given would take. Nothing is worked out for that.
    let plain = (mode != Mode::On).then(|| plan(expr, question, work));
    if let Some(Ok((p, _))) = &plain {
        choice.plain = Some(p.estimate.clone());
        choice.expected[0] = Some(Cost::expected(0, tables, numbers, 0, &p.estimate));
    }
    // Maps cannot save more than all of the execution, so a search that takes longer than that is not started.
    let most = choice.expected[0].map(|c| c.execute);
    let hopeless = matches!((mode, most), (Mode::Auto { uses }, Some(once)) if once.saturating_mul(uses) <= search);
    let candidate = match mode {
        Mode::Off => None,
        _ if hopeless => None,
        _ => Some(work.stage(Stage::Discover, |work| candidate(expr, question, work))),
    };
    let found = match &candidate {
        Some(Ok(c)) => Some(pieces(&c.reduced, question, work)),
        _ => None,
    };
    if let (Some(Ok(c)), Some(Ok(((p, _), _)))) = (&candidate, &found) {
        choice.reduced = Some(p.estimate.clone());
        choice.expected[1] = Some(Cost::expected(search, tables, small(&c.reduced.flat().entries()), numbers, &p.estimate));
    }
    // why there is no smaller model, if somebody looked for one
    let none = match (&candidate, &found) {
        (Some(Err(why)), _) | (_, Some(Err(why))) => Some(why.clone()),
        _ => None,
    };
    match mode {
        Mode::Off => choice.why = "maps are switched off".into(),
        Mode::On => match none {
            Some(why) => return Err(why),
            None => (choice.take_reduced, choice.why) = (true, "maps are switched on".into()),
        },
        Mode::Auto { .. } if hopeless => choice.why = "looking for maps is estimated to take longer than all that they could save".into(),
        Mode::Auto { uses } => match &none {
            Some(why) => choice.why = format!("there is no smaller model: {why}"),
            None => choice.decide(uses),
        },
    }
    if choice.take_reduced {
        drop(plain);
        let (Some(Ok(c)), Some(Ok(planned))) = (&candidate, found) else { unreachable!("a smaller model was chosen") };
        let (whole, record, observed) = certify(program, question, c, planned, work)?;
        let answer = record.answer.clone();
        return Ok(Compiled { candidate, choice, plan: whole, certificate: Certificate::Reduced(record), answer, observed });
    }
    drop(found);
    let planned = match (plain.expect("it was planned, as maps are not switched on"), none) {
        (Ok(planned), _) => planned,
        (Err(why), None) => return Err(why),
        (Err(why), Some(other)) => return refuse(why.code, format!("{}; and there is no smaller model: {other}", why.why)),
    };
    let whole = planned.0.clone();
    let (text, answer, observed) = prove(expr, question, planned, work)?;
    Ok(Compiled { candidate, choice, plan: whole, certificate: Certificate::Plain(text), answer, observed })
}

/// More draws than this are not added up from the left, as every draw is one more level of an expression, and going through one
/// takes stack for each level. In an optimized build 2,048 went well and 4,096 did not.
const LONGEST: usize = 1 << 10;

/// A sum, added up in this order. [`compile`] takes the balanced one: it has as many operations, but the fractions stay short for
/// longer, and a proof can hold more draws. Here the model as given has no plan of its own, as an [`Expr`] cannot hold it. Without
/// maps every count is a class of its own, which is the same way of adding with larger tables. So there is nothing to
/// choose: fewer classes never make a table larger, and [`Mode::Auto`] is [`Mode::On`].
pub fn add_up(sum: &Sum, question: &Question, order: Order, mode: Mode, work: &mut Work) -> Outcome<Compiled> {
    Cost::seen(work, |work| fold(sum, question, order, mode, work))
}

fn fold(sum: &Sum, question: &Question, order: Order, mode: Mode, work: &mut Work) -> Outcome<Compiled> {
    if order == Order::Left && sum.uses.len() > LONGEST {
        return refuse(Code::Unsupported, format!("{} draws from the left are too deep; the limit is {LONGEST}", sum.uses.len()));
    }
    let (map, reduced) = work.stage(Stage::Discover, |work| match mode {
        Mode::Off => {
            let every = everything(sum.most() + 1);
            on_classes(sum, question, &every, order, work).map(|small| (every, small))
        }
        _ => classes(sum, question, order, work),
    })?;
    let maps = Maps { of: vec![map], inside: BTreeMap::new(), splits: vec![] };
    let found = Candidate { maps, reduced, order: Some(order) };
    let planned = pieces(&found.reduced, question, work)?;
    let run = planned.0 .0.estimate.clone();
    let flat = found.reduced.flat();
    let given = sum.draws.iter().map(Vec::len).sum::<usize>() as u64;
    let mut choice = Choice::new(mode);
    choice.expected[1] = Some(Cost::expected(0, flat.nodes.len() as u64, small(&flat.entries()), given, &run));
    choice.reduced = Some(run);
    choice.take_reduced = mode != Mode::Off;
    choice.why = if choice.take_reduced { "a sum has no plan without classes" } else { "maps are switched off, so every count is a class of its own" }.into();
    let (whole, record, observed) = certify(&Program::Sum(sum.clone()), question, &found, planned, work)?;
    let answer = record.answer.clone();
    Ok(Compiled { candidate: Some(Ok(found)), choice, plan: whole, certificate: Certificate::Reduced(record), answer, observed })
}

/// Maps for this question, and the expression on their blocks.
pub fn candidate(expr: &Expr, question: &Question, work: &mut Work) -> Outcome<Candidate> {
    let flat = expr.flat();
    let asked: Vec<usize> = expr.places(question)?.iter().map(|&k| flat.outputs[k]).collect();
    let maps = discover(&flat, &asked, work)?;
    match rebuild(expr, &maps, work)? {
        Rebuilt::Exact(reduced) => Ok(Candidate { maps, reduced, order: None }),
        Rebuilt::Differs(w) => refuse(Code::Malformed, format!("the maps that were found are wrong, which is a fault of this program: {w}")),
    }
}

/// Why there is no candidate, if somebody looked for one.
pub fn declined(compiled: &Compiled) -> Option<&Refusal> {
    compiled.candidate.as_ref().and_then(|c| c.as_ref().err())
}

// ------------------------------------------------------------------ carrying out and writing down

/// `serde_json` reads no more lists and objects inside each other than 127, and a line of a record is one more.
const DEEPEST: usize = 126;

/// How many lists and objects of a JSON text are inside each other.
fn depth(text: &str) -> usize {
    let (mut now, mut most, mut quoted, mut escaped) = (0usize, 0, false, false);
    for b in text.bytes() {
        match b {
            _ if escaped => escaped = false,
            b'\\' => escaped = quoted,
            b'"' => quoted = !quoted,
            b'[' | b'{' if !quoted => {
                now += 1;
                most = most.max(now);
            }
            b']' | b'}' if !quoted => now -= 1,
            _ => {}
        }
    }
    most
}

/// Carry out a plan of the old planner, one stage at a time. The text is that of `plan::prove`.
fn prove(expr: &Expr, question: &Question, (mut plan, ready): Planned, work: &mut Work) -> Outcome<(String, Answer, Counts)> {
    let (answer, counts) = run(ready, work)?;
    plan.observed = Some(counts.clone());
    let text = work.stage(Stage::Write, |work| {
        let model = Program::Expr(expr.clone()).text();
        let model = model.strip_prefix(r#"{"expr":"#).expect("it was just written");
        let text = format!(r#"{{"answer":{},"format":{},"model":{{"finite":{model},"plan":{},"question":{}}}"#, json!(answer), json!(FORMAT), json!(plan), json!(question));
        work.record(text.len())?;
        match depth(&text) {
            0..=DEEPEST => Ok(text),
            deep => refuse(Code::Unsupported, format!("a proof nested {deep} deep cannot be read back; the limit is {DEEPEST}")),
        }
    })?;
    Ok((text, answer, counts))
}

fn run(ready: finite::Ready, work: &mut Work) -> Outcome<(Answer, Counts)> {
    work.stage(Stage::Execute, |work| {
        let mut counts = Counts::default();
        let answer = ready.run(&mut counts)?;
        work.bits(counts.numerator_bits.max(counts.denominator_bits));
        Ok((answer, counts))
    })
}

/// Prove the smaller expression, in several parts if it is long, and put everything into a record. Also gives the plan for the
/// whole, and what was counted for all parts together.
fn certify(program: &Program, question: &Question, found: &Candidate, (planned, mut parts): Pieces, work: &mut Work) -> Outcome<(Plan, Record, Counts)> {
    let small = &found.reduced;
    let whole = planned.0.clone();
    let (mut proofs, mut laws, mut total) = (Vec::<String>::new(), Vec::<Vec<Rational>>::new(), Counts::default());
    let (mut planned, mut answer) = (Some(planned).filter(|_| parts.len() == 1), None);
    for k in 0..parts.len() {
        let expr = work.stage(Stage::Plan, |_| piece(small, &parts, k, &laws))?;
        let last = k + 1 == parts.len();
        let ask = if last { question.clone() } else { Question::about(&[&expr.to()[0].name()]) };
        let ready = match planned.take() {
            Some(ready) => ready,
            None => plan(&expr, &ask, work)?,
        };
        let (text, found, counts) = prove(&expr, &ask, ready, work)?;
        parts[k].proof = proofs.iter().position(|p| *p == text).unwrap_or(proofs.len());
        if parts[k].proof == proofs.len() {
            proofs.push(text);
        }
        if !last {
            let Answer::Table { rows, .. } = &found else { unreachable!("a finite model") };
            laws.push(rows[0].iter().map(|p| p.0.clone()).collect());
        }
        answer = Some(found);
        for (sum, n) in [(&mut total.nodes, counts.nodes), (&mut total.additions, counts.additions), (&mut total.multiplications, counts.multiplications), (&mut total.compositions, counts.compositions)] {
            *sum += n;
        }
        for (most, n) in [(&mut total.largest_table, counts.largest_table), (&mut total.peak_entries, counts.peak_entries), (&mut total.numerator_bits, counts.numerator_bits), (&mut total.denominator_bits, counts.denominator_bits)] {
            *most = n.max(*most);
        }
    }
    let answer = answer.expect("the last part is the whole");
    let record = work.stage(Stage::Write, |_| {
        let mut maps = vec![];
        let how = match found.order {
            None => How::Maps(found.maps.places(&mut maps, &mut HashMap::new())),
            Some(order) => {
                maps.push(found.maps.of[0].ids().to_vec());
                How::Classes { map: 0, order }
            }
        };
        let program = program.text();
        if depth(&program) >= DEEPEST {
            return refuse(Code::Unsupported, "the model as given is nested too deep to be read back");
        }
        Ok(Record { question: question.clone(), program, maps, how, proofs, parts, answer })
    })?;
    Ok((whole, record, total))
}

// ------------------------------------------------------------------ using maps again

/// Maps that are there already, for a model or a question that may be another one.
#[derive(Debug)]
pub enum Reused {
    /// They are right here too. They may be finer than needed.
    Exact(Box<(Record, Counts)>),
    Differs(Witness),
}

/// Check maps on `program` and answer with them, without a search. A changed table is found here, as
/// every table is checked. If the question asks for a wire that the maps merge, the refusal says which one:
/// see [`asking`]. For new laws alone [`Kept`] is faster.
pub fn reuse(maps: &Maps, program: &Program, question: &Question, work: &mut Work) -> Outcome<Reused> {
    let expr = program.expr()?;
    let flat = expr.flat();
    for &k in &expr.places(question)? {
        let map = maps.of.get(flat.outputs[k]);
        if !map.is_some_and(is_everything) {
            return refuse(Code::Unsupported, format!("these maps were made for another question: they do not keep `{}`", expr.to()[k].name()));
        }
    }
    let reduced = match work.stage(Stage::Discover, |work| rebuild(expr, maps, work))? {
        Rebuilt::Exact(reduced) => reduced,
        Rebuilt::Differs(w) => return Ok(Reused::Differs(w)),
    };
    let planned = pieces(&reduced, question, work)?;
    let (_, record, observed) = certify(program, question, &Candidate { maps: maps.clone(), reduced, order: None }, planned, work)?;
    Ok(Reused::Exact(Box::new((record, observed))))
}

/// The same maps for another question: the outputs that it asks for stay whole, and an output that is not
/// asked for and that no table reads is left out. Nothing is known about these maps before [`reuse`] has checked them. They
/// are right if the new outputs depend only on the blocks that were kept, and otherwise it finds two points that show it.
pub fn asking(maps: &Maps, expr: &Expr, question: &Question) -> Outcome<Maps> {
    let flat = expr.flat();
    let asked: Vec<usize> = expr.places(question)?.iter().map(|&k| flat.outputs[k]).collect();
    if maps.of.len() != flat.wires.len() {
        return refuse(Code::Malformed, "these maps are for a model with other wires");
    }
    let mut maps = maps.clone();
    for &w in &flat.outputs {
        let points = flat.wires[w].size();
        if asked.contains(&w) {
            maps.of[w] = everything(points);
        } else if w >= flat.inputs && !flat.nodes.iter().any(|n| n.from.contains(&w) || (n.to.contains(&w) && matches!(n.what, What::Repeat(..)))) {
            maps.of[w] = nothing(points);
        }
    }
    maps.splits.clear();
    Ok(maps)
}

/// The number of a draw and its chances. For an expression this is the number of a table without inputs in [`crate::expr::Flat`], and for a sum
/// the place in `draws`.
pub type Law = (usize, Vec<Rational>);

/// A draw whose law may change: where it is in the model that is run, its own points and blocks, and the
/// bits of the law that the plan was made for.
#[derive(Clone, Debug)]
struct Draw {
    node: usize,
    points: Space,
    blocks: Space,
    map: Partition,
    bits: u64,
}

/// A plan whose tables were all checked, for other laws of its draws. It holds the model as given, so it cannot be used for
/// another one by mistake, and there is no way to give it another table.
#[derive(Clone, Debug)]
pub struct Kept {
    program: Program,
    question: Question,
    /// `None` if the model is used as given.
    found: Option<Candidate>,
    plan: Plan,
    draws: BTreeMap<usize, Draw>,
}

impl Kept {
    /// What was compiled, with or without maps.
    pub fn new(program: &Program, question: &Question, done: &Compiled) -> Outcome<Self> {
        let found = match &done.candidate {
            Some(Ok(c)) if done.choice.take_reduced || c.order.is_some() => Some(c.clone()),
            _ => None,
        };
        let model = match &found {
            Some(c) => &c.reduced,
            None => program.expr()?,
        };
        let flat = model.flat();
        // the draws of the model that is run, from left to right
        let nodes = flat.nodes.iter().enumerate().filter_map(|(node, n)| match &n.what {
            What::Table(table) if n.from.is_empty() && n.to.len() == 1 => Some((node, n.to[0], table)),
            _ => None,
        });
        let mut draws = BTreeMap::new();
        let given = if let Program::Expr(expr) = program { Some(expr.flat()) } else { None };
        for (k, (node, wire, table)) in nodes.enumerate() {
            let (name, points, map, bits) = match (program, &given) {
                (Program::Expr(_), Some(given)) => {
                    let map = found.as_ref().map_or_else(|| everything(given.wires[wire].size()), |c| c.maps.of[wire].clone());
                    let What::Table(own) = &given.nodes[node].what else { unreachable!("both have the same form") };
                    (node, given.wires[wire].clone(), map, common_bits(own.kernel().rows().iter().flatten()))
                }
                (Program::Sum(sum), _) => {
                    let (name, all) = (sum.uses[k], &found.as_ref().expect("a sum has classes").maps.of[0]);
                    let law = &sum.draws[name];
                    (name, Space::numbered("count", law.len())?, Partition::by(law.len(), |x| all.ids()[x]), common_bits(law.iter().map(|p| &p.0)))
                }
                (Program::Expr(_), None) => unreachable!("it is flat"),
            };
            let draw = Draw { node, points, blocks: table.target().clone(), map, bits };
            if table.target().size() != draw.map.blocks() || draws.insert(name, draw).is_some() {
                return refuse(Code::Unsupported, "a draw is not where it should be, or is there twice");
            }
        }
        Ok(Self { program: program.clone(), question: question.clone(), found, plan: done.plan.clone(), draws })
    }

    /// The draws whose laws can change, and how many values each has.
    pub fn draws(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.draws.iter().map(|(&k, d)| (k, d.points.size()))
    }

    /// The laws in which `program` differs, or what else is different, which this plan is no good for.
    pub fn laws(&self, program: &Program, question: &Question) -> Outcome<Vec<Law>> {
        let no = |what: String| refuse(Code::Unsupported, format!("what was checked does not hold here: {what}"));
        if *question != self.question {
            return no("another question is asked".into());
        }
        let (old, new) = match (&self.program, program) {
            (Program::Expr(old), Program::Expr(new)) => (old.flat(), new.flat()),
            (Program::Sum(old), Program::Sum(new)) => {
                if (&old.uses, &old.reads, old.draws.len()) != (&new.uses, &new.reads, new.draws.len()) {
                    return no("other draws are added up, or they are read in another way".into());
                }
                return Ok(old.draws.iter().zip(&new.draws).enumerate().filter(|(_, (a, b))| a != b).map(|(k, (_, b))| (k, b.iter().map(|p| p.0.clone()).collect())).collect());
            }
            _ => return no("a sum is no expression".into()),
        };
        if (&old.wires, &old.outputs, old.inputs, old.nodes.len()) != (&new.wires, &new.outputs, new.inputs, new.nodes.len()) {
            return no("the wires have other names, labels or places".into());
        }
        let mut laws = vec![];
        for (k, (a, b)) in old.nodes.iter().zip(&new.nodes).enumerate() {
            let same = match (&a.what, &b.what) {
                (What::Table(a), What::Table(b)) => Arc::ptr_eq(a, b) || a == b,
                (What::Repeat(a, n), What::Repeat(b, m)) => n == m && (Arc::ptr_eq(a, b) || a == b),
                _ => false,
            };
            match &b.what {
                _ if (&a.from, &a.to) != (&b.from, &b.to) => return no(format!("node {k} has other wires")),
                _ if same => {}
                What::Table(table) if self.draws.contains_key(&k) => laws.push((k, table.at(0).to_vec())),
                _ => return no(format!("node {k} has another table")),
            }
        }
        // the numbers of the wires do not say what an output is called
        match (&self.program, program) {
            (Program::Expr(a), Program::Expr(b)) if a.to() != b.to() => no("the outputs have other names".into()),
            _ => Ok(laws),
        }
    }

    /// The new laws on the blocks, by the node of the model that is run. This is all that depends on them, so
    /// any way to run that model can start from here.
    pub fn push(&self, laws: &[Law], work: &mut Work) -> Outcome<BTreeMap<usize, Arc<Arrow>>> {
        let mut out = BTreeMap::new();
        for (k, law) in laws {
            let Some(draw) = self.draws.get(k) else { return refuse(Code::Unsupported, format!("{k} is no draw at the start, so its table is part of what was checked")) };
            work.read(1, law.len())?;
            if law.len() != draw.map.points() || law.iter().any(|p| *p < rat_zero()) {
                return refuse(Code::Malformed, format!("draw {k} needs {} chances, and none below 0", draw.map.points()));
            }
            // that they add to 1 is checked for the blocks
            if out.insert(draw.node, Arc::new(Arrow::state(&draw.blocks, &added_up(law, &draw.map))?)).is_some() {
                return refuse(Code::Malformed, format!("draw {k} has two laws"));
            }
        }
        Ok(out)
    }

    /// The model that is run, with these laws on its blocks.
    pub fn model(&self, pushed: &BTreeMap<usize, Arc<Arrow>>) -> Outcome<Expr> {
        let model = match &self.found {
            Some(c) => &c.reduced,
            None => self.program.expr()?,
        };
        with(model, pushed)
    }

    /// The answer for other laws. The laws that are not named stay as they were. The plan stays as it is, and only the length of the
    /// fractions is limited again, as that depends on the laws.
    pub fn answer(&self, laws: &[Law], work: &mut Work) -> Outcome<(Answer, Counts)> {
        let limits = work.caps.plan.clone();
        let ready = work.stage(Stage::Plan, |work| {
            let mut plan = self.plan.clone();
            // Every table is used once, so a law adds at most its own bits to those of any product.
            let more = |(k, law): &Law| common_bits(law).saturating_sub(self.draws.get(k).map_or(0, |d| d.bits));
            plan.estimate.bits.0 += laws.iter().map(more).sum::<u64>();
            finite::ready(&self.model(&self.push(laws, work)?)?, &plan, &limits)
        })?;
        run(ready, work)
    }

    /// The same with a certificate of its own. The plan is made again, as its costs are part of the proof.
    pub fn certify(&self, laws: &[Law], work: &mut Work) -> Outcome<(Certificate, Answer)> {
        let reduced = work.stage(Stage::Plan, |work| self.model(&self.push(laws, work)?))?;
        let program = self.given(laws)?;
        Ok(match &self.found {
            Some(c) => {
                let planned = pieces(&reduced, &self.question, work)?;
                let (_, record, _) = certify(&program, &self.question, &Candidate { reduced, ..c.clone() }, planned, work)?;
                let answer = record.answer.clone();
                (Certificate::Reduced(record), answer)
            }
            None => {
                let planned = plan(&reduced, &self.question, work)?;
                let (text, answer, _) = prove(&reduced, &self.question, planned, work)?;
                (Certificate::Plain(text), answer)
            }
        })
    }

    /// The model as given, with these laws.
    pub fn given(&self, laws: &[Law]) -> Outcome<Program> {
        match &self.program {
            Program::Expr(expr) => {
                let one = |(k, law): &Law| match self.draws.get(k) {
                    Some(draw) => Ok((*k, Arc::new(Arrow::state(&draw.points, law)?))),
                    None => refuse(Code::Unsupported, format!("{k} is no draw at the start")),
                };
                Ok(Program::Expr(with(expr, &laws.iter().map(one).collect::<Outcome<_>>()?)?))
            }
            Program::Sum(sum) => {
                let mut sum = sum.clone();
                for (k, law) in laws {
                    match sum.draws.get_mut(*k) {
                        Some(old) if old.len() == law.len() => *old = law.iter().cloned().map(Q).collect(),
                        _ => return refuse(Code::Unsupported, format!("there is no draw {k} with {} values", law.len())),
                    }
                }
                Ok(Program::Sum(sum.checked()?))
            }
        }
    }
}

/// The same expression with other tables at some nodes, by their numbers in [`crate::expr::Flat`]. The wires stay as they are.
fn with(expr: &Expr, tables: &BTreeMap<usize, Arc<Arrow>>) -> Outcome<Expr> {
    fn go(expr: &Expr, tables: &BTreeMap<usize, Arc<Arrow>>, node: &mut usize) -> Outcome<Expr> {
        let mut all = |parts: &[Expr]| parts.iter().map(|p| go(p, tables, node)).collect::<Outcome<Vec<_>>>();
        match expr.op() {
            Op::Then(parts) => Expr::then(all(parts)?),
            Op::Beside(parts) => Expr::beside(all(parts)?),
            Op::Pick(_) => Ok(expr.clone()),
            Op::Table(_) | Op::Repeat(..) => {
                *node += 1;
                match tables.get(&(*node - 1)) {
                    Some(table) => Expr::arrow(expr.from(), expr.to(), table.clone()),
                    None => Ok(expr.clone()),
                }
            }
        }
    }
    if tables.is_empty() { Ok(expr.clone()) } else { go(expr, tables, &mut 0) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cases::{four, Case, Given};
    use crate::recheck;
    use crate::verify::Verdict;
    use crate::work::Caps;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn work() -> Work {
        Work::new(Caps::default())
    }

    fn case(id: &str) -> Given {
        Case::read(id).unwrap().make().unwrap()
    }

    fn accepted(certificate: &Certificate) -> bool {
        let verdict = match certificate {
            Certificate::Plain(text) => crate::verify::replay(&serde_json::from_str(text).unwrap()),
            Certificate::Reduced(record) => recheck::replay(&record.text(&mut work()).unwrap()),
        };
        matches!(verdict, Verdict::Accepted(_))
    }

    fn law(g: &mut ChaCha8Rng, values: usize) -> Vec<Rational> {
        let weights: Vec<i64> = (0..values).map(|_| g.random_range(1..30)).collect();
        weights.iter().map(|&w| Rational::new(w.into(), weights.iter().sum::<i64>().into())).collect()
    }

    /// Each mode says why it did what it did. The estimate is there before the run and the observed times are kept apart.
    #[test]
    fn what_each_mode_takes() {
        let done = |id: &str, mode: Mode| {
            let given = case(id);
            let done = compile(&given.program, &given.question, mode, &mut work()).unwrap();
            assert!(accepted(&done.certificate), "{id} {mode:?}");
            assert_eq!(done.choice.take_reduced, matches!(done.certificate, Certificate::Reduced(_)));
            let seen = done.choice.seen;
            assert!(seen.execute > 0 && seen.plan > 0 && seen.check == 0 && (seen.discover > 0) == done.candidate.is_some());
            done
        };
        let once = Mode::Auto { uses: 1 };
        let [parity, mod8] = ["parity", "mod8"].map(|ask| format!("tree/mod8/n64/s900/{ask}"));
        let answer = done(&parity, Mode::Off).answer;
        for (mode, small, looked) in [(Mode::On, true, true), (Mode::Off, false, false), (once, true, true)] {
            let done = done(&parity, mode);
            assert_eq!((done.choice.take_reduced, done.candidate.is_some()), (small, looked), "{}", done.choice.why);
            assert_eq!(done.answer, answer);
        }
        // nothing to merge but the outputs that nobody asked for: the candidate is shown and declined
        let all = done(&mod8, once);
        assert!(!all.choice.take_reduced && all.candidate.unwrap().unwrap().maps.widest() == (8, 8));
        let [plain, reduced] = all.choice.expected.map(|c| c.unwrap().left(1));
        assert!(plain <= reduced);
        // the question needs one coin, and a search would read the 2,500 numbers next to it
        let wide: Vec<String> = (0..50).map(|k| k.to_string()).collect();
        let [x, y, z] = [("x", 2), ("y", 50), ("z", 50)].map(|(name, n)| crate::expr::wire(name, &wide[..n].iter().map(String::as_str).collect::<Vec<_>>()).unwrap());
        let even = |n: usize| vec![Rational::new(1.into(), (n as i64).into()); n];
        let other = Expr::then(vec![Expr::state(&y, &even(50)).unwrap(), Expr::table(&[y], &[z], &vec![even(50); 50]).unwrap()]).unwrap();
        let program = Program::Expr(Expr::beside(vec![Expr::state(&x, &even(2)).unwrap(), other]).unwrap());
        let done = compile(&program, &Question::about(&["x"]), once, &mut work()).unwrap();
        assert!(done.candidate.is_none() && done.choice.why.contains("longer than all"), "{}", done.choice.why);
    }

    /// A search that is stopped leaves the model as given. If that is over a limit the smaller one is used, and if both are
    /// nothing is worked out and both reasons are given.
    #[test]
    fn a_limit_ends_in_the_model_as_given_or_in_a_refusal() {
        let given = case("tree/mod8/n64/s900/parity");
        let auto = Mode::Auto { uses: 1 };
        let run = |mode, caps: &dyn Fn(&mut Caps)| {
            let mut all = Caps::default();
            caps(&mut all);
            let mut work = Work::new(all);
            let done = compile(&given.program, &given.question, mode, &mut work);
            (done, work)
        };
        let right = run(auto, &|_| ()).0.unwrap().answer;
        for limit in [&(|c: &mut Caps| c.numbers = 10_000) as &dyn Fn(&mut Caps), &|c| c.cells = 100] {
            let (done, _) = run(auto, limit);
            let done = done.unwrap();
            assert!(!done.choice.take_reduced && declined(&done).is_some() && done.choice.why.contains("there is no smaller model"), "{}", done.choice.why);
            assert_eq!(done.answer, right);
            assert!(run(Mode::On, limit).0.is_err());
        }
        // the model as given takes about 70,000 operations, and the smaller one about 1,200
        let (done, _) = run(auto, &|c| c.plan.operations = 5_000);
        let done = done.unwrap();
        assert!(done.choice.take_reduced && done.choice.plain.is_none() && accepted(&done.certificate));
        assert_eq!(done.answer, right);
        for (limit, code) in [(&(|c: &mut Caps| c.plan.operations = 500) as &dyn Fn(&mut Caps), Code::TooLong), (&|c| (c.plan.entries, c.cells) = (1, 100), Code::TooLarge)] {
            let (done, work) = run(auto, limit);
            let why = done.unwrap_err();
            assert!(why.code == code && why.why.contains("; and there is no smaller model: "), "{why}");
            assert!(!work.stages.contains_key(&Stage::Execute) && !work.stages.contains_key(&Stage::Write));
        }
    }

    /// New laws at the leaves, with and without maps, against compiling the new model from nothing.
    #[test]
    fn a_checked_structure_takes_new_laws() {
        let mut g = ChaCha8Rng::seed_from_u64(907);
        for id in ["tree/mod8/n8/s900/parity", "tree/mod8/n8/s901/mod4", "four/plain/n4/s0/in_ab"] {
            let given = case(id);
            let mut kept = vec![];
            for mode in [Mode::On, Mode::Off] {
                let done = compile(&given.program, &given.question, mode, &mut work()).unwrap();
                kept.push((Kept::new(&given.program, &given.question, &done).unwrap(), done.answer));
            }
            for (kept, answer) in &kept {
                assert_eq!(kept.answer(&[], &mut work()).unwrap().0, *answer);
            }
            for round in 0..4 {
                let all: Vec<(usize, usize)> = kept[0].0.draws().collect();
                let laws: Vec<Law> = all.iter().filter(|(k, _)| round > 0 || *k == all[0].0).map(|&(k, n)| (k, law(&mut g, n))).collect();
                let program = kept[0].0.given(&laws).unwrap();
                let want = compile(&program, &given.question, Mode::Off, &mut work()).unwrap().answer;
                for (kept, old) in &kept {
                    assert_eq!(kept.laws(&program, &given.question).unwrap(), laws);
                    let mut work = work();
                    let (answer, counts) = kept.answer(&laws, &mut work).unwrap();
                    assert_eq!(answer, want);
                    assert_ne!(answer, *old);
                    assert!(!work.stages.contains_key(&Stage::Discover) && counts.nodes > 0);
                    let (certificate, answer) = kept.certify(&laws, &mut work).unwrap();
                    assert!(accepted(&certificate) && answer == want);
                    if let Certificate::Reduced(record) = &certificate {
                        let text = record.text(&mut work).unwrap();
                        assert!(matches!(recheck::about(&text, &program.text(), &json!(given.question)), Verdict::Accepted(_)));
                        // and it is no record about the model as it was
                        assert!(matches!(recheck::about(&text, &given.program.text(), &json!(given.question)), Verdict::Rejected(_)));
                    }
                }
            }
        }
    }

    /// Everything that was checked is part of what the structure is bound to.
    #[test]
    fn a_checked_structure_is_good_for_nothing_else() {
        let given = case("tree/mod8/n8/s900/parity");
        let done = compile(&given.program, &given.question, Mode::On, &mut work()).unwrap();
        let kept = Kept::new(&given.program, &given.question, &done).unwrap();
        let no = |program: &Program, question: &Question, what: &str| {
            let why = kept.laws(program, question).unwrap_err();
            assert!(why.code == Code::Unsupported && why.why.contains(what), "{why}");
        };
        assert_eq!(kept.laws(&given.program, &given.question).unwrap(), []);
        no(&given.program, &Question::about(&["mod4"]), "another question");
        // one entry of one gate moves by 1/1000003
        let expr = given.program.expr().unwrap();
        let flat = expr.flat();
        let gate = flat.nodes.iter().position(|n| n.from.len() == 2).unwrap();
        let What::Table(table) = &flat.nodes[gate].what else { panic!() };
        let mut rows = table.kernel().rows().to_vec();
        let tiny = Rational::new(1.into(), 1_000_003.into());
        let from = rows[5].iter().position(|p| *p == iprob::rat_one()).unwrap();
        rows[5][from] -= &tiny;
        rows[5][(from + 1) % 8] += &tiny;
        let other = Arc::new(Arrow::new(table.source(), table.target(), &rows).unwrap());
        let changed = Program::Expr(with(expr, &[(gate, other)].into()).unwrap());
        no(&changed, &given.question, &format!("node {gate} has another table"));
        no(&case("tree/mod8/n8/s901/parity").program, &given.question, "another table");
        no(&case("tree/mod8/n4/s900/parity").program, &given.question, "the wires");
        no(&case("four/plain/n4/s0/in_ab").program, &given.question, "the wires");
        // the old maps are wrong for the changed table, and that is found by the check of all tables
        let maps = &done.candidate.as_ref().unwrap().as_ref().unwrap().maps;
        let Reused::Differs(w) = reuse(maps, &changed, &given.question, &mut work()).unwrap() else { panic!("the table was changed") };
        assert_eq!(w.node, gate);
        // laws that are none, are for something else, or are there twice
        let leaf = kept.draws().next().unwrap().0;
        let law = |n: usize| vec![Rational::new(1.into(), (n as i64).into()); n];
        let code = |laws: &[Law]| kept.answer(laws, &mut work()).unwrap_err().code;
        assert_eq!(code(&[(gate, law(8))]), Code::Unsupported);
        assert_eq!(code(&[(leaf, law(7))]), Code::Malformed);
        assert_eq!(code(&[(leaf, vec![Rational::new(1.into(), 9.into()); 8])]), Code::Malformed);
        assert_eq!(code(&[(leaf, law(8)), (leaf, law(8))]), Code::Malformed);
        // the plan was made for short fractions. A longer law is refused before anything is worked out
        let mut tight = work();
        tight.caps.plan.bits = kept.plan.estimate.bits.small().unwrap();
        assert!(kept.answer(&[(leaf, law(8))], &mut tight).is_ok());
        let long = Rational::new(1.into(), num_bigint::BigInt::from(3).pow(400));
        let long = [vec![long.clone(), iprob::rat_one() - long], vec![iprob::rat_zero(); 6]].concat();
        assert_eq!(kept.answer(&[(leaf, long)], &mut tight).unwrap_err().code, Code::TooLong);
    }

    /// Maps for one question and another one: right if the new outputs depend on the old blocks alone.
    #[test]
    fn maps_for_another_question() {
        let given = case("tree/mod8/n8/s900/mod4");
        let expr = given.program.expr().unwrap();
        let maps = candidate(expr, &given.question, &mut work()).unwrap().maps;
        let again = |ask: &str| {
            let question = Question::about(&[ask]);
            (reuse(&asking(&maps, expr, &question).unwrap(), &given.program, &question, &mut work()).unwrap(), compile(&given.program, &question, Mode::Off, &mut work()).unwrap().answer)
        };
        let (Reused::Exact(done), want) = again("parity") else { panic!("4 blocks are enough for 2") };
        assert_eq!(done.0.answer, want);
        assert!(accepted(&Certificate::Reduced(done.0)));
        let (Reused::Differs(w), _) = again("mod8") else { panic!("4 blocks are not enough for 8") };
        assert_eq!(w.node, expr.flat().nodes.len() - 1);

        let expr = four(false).unwrap();
        let program = Program::Expr(expr.clone());
        for (old, new, right) in [("which", "in_ab", true), ("which", "in_a", true), ("in_a", "which", false), ("in_ab", "in_a", false)] {
            let maps = candidate(&expr, &Question::about(&[old]), &mut work()).unwrap().maps;
            let question = Question::about(&[new]);
            let done = reuse(&asking(&maps, &expr, &question).unwrap(), &program, &question, &mut work()).unwrap();
            assert_eq!(matches!(done, Reused::Exact(_)), right, "{old} and {new}");
        }
        assert!(asking(&maps, &expr, &Question::about(&["in_a"])).is_err());
    }

    /// Draws of a count that are added up, against a list of the chances of all counts, in both orders and without maps.
    #[test]
    fn sums_are_added_up_and_take_new_laws() {
        let mut g = ChaCha8Rng::seed_from_u64(908);
        let draws: Vec<Vec<Rational>> = [2, 3, 2, 2, 4, 2].map(|n| law(&mut g, n)).to_vec();
        let direct = |draws: &[Vec<Rational>], of: &dyn Fn(usize) -> usize, labels: usize| {
            let add = |all: Vec<Rational>, d: &Vec<Rational>| {
                let mut out = vec![iprob::rat_zero(); all.len() + d.len() - 1];
                all.iter().enumerate().for_each(|(a, p)| d.iter().enumerate().for_each(|(b, q)| out[a + b] += p * q));
                out
            };
            let all = draws.iter().fold(vec![iprob::rat_one()], add);
            (0..labels).map(|y| Q((0..all.len()).filter(|&n| of(n) == y).map(|n| all[n].clone()).sum())).collect::<Vec<_>>()
        };
        for (ask, of, labels, least) in [("parity", &(|n: usize| n % 2) as &dyn Fn(usize) -> usize, 2, 2), ("three", &|n: usize| usize::from(n >= 3), 2, 4), ("count", &|n| n, 10, 10)] {
            let wire = crate::plan::Named { name: ask.into(), labels: (0..labels).map(|k| k.to_string()).collect() };
            let read = crate::structural::ReadOut { wire, of: (0..10).map(of).collect() };
            let sum = Sum { draws: draws.iter().map(|d| d.iter().cloned().map(Q).collect()).collect(), uses: (0..6).collect(), reads: vec![read] };
            let (question, program) = (Question::about(&[ask]), Program::Sum(sum.clone()));
            for (order, mode, blocks) in [(Order::Balanced, Mode::On, least), (Order::Left, Mode::On, least), (Order::Balanced, Mode::Off, 10)] {
                let done = add_up(&sum, &question, order, mode, &mut work()).unwrap();
                let rows = |a: &Answer| if let Answer::Table { rows, .. } = a { rows[0].clone() } else { panic!() };
                assert_eq!(rows(&done.answer), direct(&draws, of, labels));
                assert_eq!(done.candidate.as_ref().unwrap().as_ref().unwrap().maps.widest(), (blocks, 10));
                let kept = Kept::new(&program, &question, &done).unwrap();
                assert_eq!(kept.draws().map(|d| d.1).collect::<Vec<_>>(), [2, 3, 2, 2, 4, 2]);
                let laws: Vec<Law> = vec![(1, law(&mut g, 3)), (5, law(&mut g, 2))];
                let mut other = draws.clone();
                laws.iter().for_each(|(k, l)| other[*k] = l.clone());
                assert_eq!(rows(&kept.answer(&laws, &mut work()).unwrap().0), direct(&other, of, labels));
                let given = kept.given(&laws).unwrap();
                assert_eq!(kept.laws(&given, &question).unwrap(), laws);
                let (certificate, answer) = kept.certify(&laws, &mut work()).unwrap();
                let Certificate::Reduced(record) = certificate else { panic!() };
                assert!(record.program == given.text() && rows(&answer) == direct(&other, of, labels));
                let verdict = crate::recheck::replay(&record.text(&mut work()).unwrap());
                assert!(matches!(verdict, Verdict::Accepted(_)), "{ask} {order:?} {mode:?}: {verdict:?}");
                assert!(kept.answer(&[(1, law(&mut g, 2))], &mut work()).is_err() && kept.answer(&[(6, law(&mut g, 2))], &mut work()).is_err());
            }
        }
    }

    /// From the left there is a limit, and nothing is made before it is seen. The balanced order has none of its own.
    #[test]
    fn a_long_sum_from_the_left_is_refused() {
        let coin = vec![Q(Rational::new(1.into(), 4.into())), Q(Rational::new(3.into(), 4.into()))];
        let n = LONGEST + 1;
        let wire = crate::plan::Named { name: "parity".into(), labels: vec!["even".into(), "odd".into()] };
        let read = crate::structural::ReadOut { wire, of: (0..=n).map(|k| k % 2).collect() };
        let sum = Sum { draws: vec![coin; n], uses: (0..n).collect(), reads: vec![read] };
        let mut work = work();
        assert_eq!(add_up(&sum, &Question::about(&["parity"]), Order::Left, Mode::On, &mut work).unwrap_err().code, Code::Unsupported);
        assert!(work.stages.is_empty());
    }

    /// A long tree has several proofs. Each can be checked on its own, and the last has the answer.
    #[test]
    fn a_long_model_has_several_proofs() {
        let given = case("tree/mod8/n600/s900/parity");
        let [on, off] = [Mode::On, Mode::Off].map(|mode| compile(&given.program, &given.question, mode, &mut work()).unwrap());
        assert_eq!(on.answer, off.answer);
        let Certificate::Reduced(record) = on.certificate else { panic!() };
        assert!(record.parts.len() > 1 && record.proofs.len() == record.parts.len());
        for proof in &record.proofs {
            assert!(matches!(crate::verify::replay(&serde_json::from_str(proof).unwrap()), Verdict::Accepted(_)));
        }
        assert_eq!(on.observed.nodes, 1_200 + record.parts.len() as u64 - 1);
        let mut work = work();
        let text = record.text(&mut work).unwrap();
        assert!(matches!(crate::recheck::replay(&text), Verdict::Accepted(_)));
        assert_eq!(Record::read(&text, &mut work).unwrap(), record);
    }

    #[test]
    fn how_deep_a_text_is() {
        assert_eq!(["1", "[1,[2]]", r#"{"a[[\"[{":[{"b":1}]}"#].map(depth), [0, 2, 3]);
        // a chain of branches that is as deep as it is long is refused, and not written down
        let long = (0..70).fold(four(false).unwrap(), |inner, _| Expr::then(vec![inner]).unwrap());
        let question = Question::about(&["in_ab"]);
        for mode in [Mode::On, Mode::Off] {
            let mut work = work();
            assert_eq!(compile(&Program::Expr(long.clone()), &question, mode, &mut work).unwrap_err().code, Code::Unsupported);
            assert!(work.stages.is_empty(), "it is refused before anything is done");
        }
        // a tree that is as deep as it is long: the last one that can be done, and the first one that cannot
        for (leaves, right) in [(30, true), (31, false)] {
            let given = case(&format!("tree/comb/n{leaves}/s900/parity"));
            assert_eq!(nested(given.program.expr().unwrap()) + 1, depth(&given.program.text()));
            for mode in [Mode::On, Mode::Off, Mode::Auto { uses: 1 }] {
                assert_eq!(compile(&given.program, &given.question, mode, &mut work()).is_ok(), right, "{leaves} {mode:?}");
            }
        }
    }
}
