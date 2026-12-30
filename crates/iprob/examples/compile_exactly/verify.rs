//! Check a proof without the planner.
//!
//! A proof is the JSON object that [`crate::plan::prove`] gives. This file reads the JSON
//! itself, gives the wires and nodes their numbers itself, and works the answer out itself. It
//! uses no other file of this experiment, so a fault there cannot hide here.
//!
//! A finite plan is right if every table is used once, a wire is added up only when no table
//! that is left has it, and nothing that is left out is read. The tables are then worked out
//! again and compared with the answer. A plan for a network is right if every unit that is left
//! out or loses its `max(0, x)` has a reason that holds on the whole box. The smaller network
//! is then put together again from the given one and must be the same, weight by weight. Points
//! are compared too, but they are not what the claim about the box rests on.
//!
//! What is not checked: the text of `why`, and what was counted in a run beyond its limits.

use iprob::{rat_one, rat_zero, Rational};
use num_bigint::{BigInt, BigUint};
use num_integer::Integer;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::str::FromStr;

/// What came of a check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Everything follows. So many claims were worked out again.
    Accepted(usize),
    /// Something in the proof is not so.
    Rejected(String),
    /// This checker does not know how to check it, or it is too large. It may be right or wrong.
    Unsupported(String),
}

use Verdict::{Accepted, Rejected, Unsupported};

type Checked<T> = Result<T, Verdict>;

fn no<T>(why: impl Into<String>) -> Checked<T> {
    Err(Rejected(why.into()))
}

fn ensure(is: bool, why: impl FnOnce() -> String) -> Checked<()> {
    if is {
        Ok(())
    } else {
        no(why())
    }
}

/// More products than this for one table are not worked out again.
const MOST: usize = 1_000_000;
/// More than this for all tables together are not either.
const MOST_IN_ALL: usize = 20_000_000;
/// Nor are steps that can give longer fractions than this, in bits.
const LONGEST: u64 = 1 << 18;

/// Check that the plan follows from the model and the question, and the answer from both.
pub fn replay(proof: &Value) -> Verdict {
    match check(proof) {
        Ok(claims) => Accepted(claims),
        Err(verdict) => verdict,
    }
}

// ------------------------------------------------------------------ reading

fn field<'a>(v: &'a Value, name: &str) -> Checked<&'a Value> {
    v.get(name).ok_or_else(|| Rejected(format!("`{name}` is missing")))
}

fn list<'a>(v: &'a Value, name: &str) -> Checked<&'a Vec<Value>> {
    field(v, name)?.as_array().ok_or_else(|| Rejected(format!("`{name}` is not a list")))
}

/// An object with only these fields.
fn only(v: &Value, names: &[&str]) -> Checked<()> {
    let object = v.as_object().ok_or_else(|| Rejected("an object is missing".into()))?;
    ensure(object.len() == names.len() && names.iter().all(|n| object.contains_key(*n)), || format!("the fields should be {}", names.join(", ")))
}

/// An object with one field: its name and what it holds.
fn tagged(v: &Value) -> Checked<(&str, &Value)> {
    let mut fields = v.as_object().into_iter().flatten();
    match (fields.next(), fields.next()) {
        (Some((tag, inner)), None) => Ok((tag.as_str(), inner)),
        _ => no("an object with one field is missing"),
    }
}

fn word(v: &Value) -> Checked<&str> {
    v.as_str().ok_or_else(|| Rejected(format!("{v} is not text")))
}

fn index(v: &Value) -> Checked<usize> {
    v.as_u64().and_then(|n| n.try_into().ok()).ok_or_else(|| Rejected(format!("{v} is not a number")))
}

fn indices(v: &Value, name: &str) -> Checked<Vec<usize>> {
    list(v, name)?.iter().map(index).collect()
}

/// A list of two things.
fn pair(v: &Value) -> Checked<(&Value, &Value)> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => Ok((a, b)),
        _ => no(format!("{v} is not a pair")),
    }
}

/// A number as text, in the one way in which it is written: no `2/4`, and no `007`.
fn number<T: FromStr + ToString>(v: &Value, what: &str) -> Checked<T> {
    let text = word(v)?;
    match text.parse::<T>() {
        Ok(x) if x.to_string() == text => Ok(x),
        _ => no(format!("{v} is not a {what} in its shortest form")),
    }
}

fn fraction(v: &Value) -> Checked<Rational> {
    number(v, "fraction")
}

fn row(v: &Value) -> Checked<Vec<Rational>> {
    v.as_array().ok_or_else(|| Rejected("a row is missing".into()))?.iter().map(fraction).collect()
}

fn rows(v: &Value, name: &str) -> Checked<Vec<Vec<Rational>>> {
    list(v, name)?.iter().map(row).collect()
}

fn size(v: &Value) -> Checked<BigUint> {
    number(v, "size")
}

/// Names that are all different.
fn names(v: &Value, name: &str) -> Checked<Vec<String>> {
    let all: Vec<String> = list(v, name)?.iter().map(|w| word(w).map(String::from)).collect::<Checked<_>>()?;
    ensure(once(&all), || format!("`{name}` has a name twice"))?;
    Ok(all)
}

/// Nothing is there twice.
fn once<T: Ord>(all: &[T]) -> bool {
    all.iter().collect::<BTreeSet<_>>().len() == all.len()
}

/// The first of each, in order.
fn firsts(all: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut met = BTreeSet::new();
    all.into_iter().filter(|w| met.insert(*w)).collect()
}

fn cells(sizes: impl IntoIterator<Item = usize>) -> usize {
    sizes.into_iter().fold(1, usize::saturating_mul)
}

// ------------------------------------------------------------------ all together

fn check(proof: &Value) -> Checked<usize> {
    match read(proof)? {
        Given::Finite(model, steps) => finite(&model, &steps, proof),
        Given::Network(net, steps) => network(&net, &steps, proof),
    }
}

/// The answer that follows from the model and the steps of a proof, whatever the proof says that
/// the answer and the costs are. For a network it is the answer at the points of the proof, by
/// the smaller network that the steps lead to. This is for tests: whoever forges a plan can
/// forge the answer and the costs too, so the plan alone has to be enough to turn it down.
pub fn what_follows(proof: &Value) -> Result<Vec<Vec<Rational>>, Verdict> {
    match read(proof)? {
        Given::Finite(model, steps) => {
            let (body, wanted, _) = finite_plan(&model, &steps, proof)?;
            finite_answer(&model, &body, &wanted)
        }
        Given::Network(net, steps) => {
            let found = network_plan(&net, &steps, proof)?;
            let points = rows(tagged(&proof["answer"])?.1, "points")?;
            Ok(points.iter().map(|x| found.at(x)).collect())
        }
    }
}

enum Given<'a> {
    Finite(Numbered, Vec<Step<'a>>),
    Network(Net, Vec<Step<'a>>),
}

/// The model and the steps. The whole model is read before looking at what a plan leaves out.
fn read(proof: &Value) -> Checked<Given<'_>> {
    only(proof, &["answer", "format", "model", "plan", "question"])?;
    ensure(proof["format"] == "compile_exactly/1", || "this is another format".into())?;
    let (question, plan) = (&proof["question"], &proof["plan"]);
    only(question, &["domain", "outputs"])?;
    only(plan, &["body", "declined", "estimate", "no_rules", "observed", "question", "rules", "steps"])?;
    ensure(plan["question"] == *question, || "the plan is for another question".into())?;
    let (kind, model) = tagged(&proof["model"])?;
    let (for_kind, _) = tagged(&plan["body"])?;
    ensure(["finite", "network"].contains(&kind), || format!("there is no model of the kind `{kind}`"))?;
    ensure(kind == for_kind, || "the plan is for another kind of model".into())?;
    let steps = Step::read_all(plan)?;
    Ok(if kind == "finite" { Given::Finite(Numbered::read(model)?, steps) } else { Given::Network(Net::read(model)?, steps) })
}

const RULES: [&str; 7] = ["drop_unused", "sum_early", "square", "slice_outputs", "drop_dead", "keep_linear", "fuse"];

/// One use of a rule, or one that was looked at and not used, which has no premises.
struct Step<'a> {
    rule: &'a str,
    within: Vec<usize>,
    nodes: Vec<usize>,
    wires: Vec<usize>,
    units: Vec<(usize, usize)>,
    premises: Vec<(&'a str, &'a Value)>,
    saves: Option<BigUint>,
}

impl<'a> Step<'a> {
    fn read(v: &'a Value, used: bool) -> Checked<Self> {
        only(
            v,
            if used { &["nodes", "premises", "rule", "saves", "units", "wires", "within"] } else { &["nodes", "rule", "units", "why", "within"] },
        )?;
        let rule = word(&v["rule"])?;
        ensure(RULES.contains(&rule), || format!("there is no rule `{rule}`"))?;
        let units = list(v, "units")?.iter().map(|u| pair(u).and_then(|(l, k)| Ok((index(l)?, index(k)?)))).collect::<Checked<_>>()?;
        let mut step = Self { rule, within: indices(v, "within")?, nodes: indices(v, "nodes")?, wires: vec![], units, premises: vec![], saves: None };
        if used {
            step.wires = indices(v, "wires")?;
            step.premises = list(v, "premises")?.iter().map(tagged).collect::<Checked<_>>()?;
            step.saves = if v["saves"].is_null() { None } else { Some(size(&v["saves"])?) };
            ensure(!step.premises.is_empty(), || format!("a step `{rule}` has no reason"))?;
        } else {
            word(&v["why"])?;
        }
        let about = step.nodes.len() + step.wires.len() + step.units.len();
        ensure(about > 0 || rule == "fuse", || format!("a step `{rule}` is about nothing"))?;
        ensure(once(&step.nodes) && once(&step.wires) && once(&step.units), || format!("a step `{rule}` is about something twice"))?;
        Ok(step)
    }

    /// The steps of a plan. All use a rule that was allowed.
    fn read_all(plan: &'a Value) -> Checked<Vec<Self>> {
        let allowed = names(plan, "rules")?;
        ensure(allowed.iter().all(|r| RULES.contains(&r.as_str())), || "there is no such rule".into())?;
        let steps: Vec<Self> = list(plan, "steps")?.iter().map(|s| Self::read(s, true)).collect::<Checked<_>>()?;
        match steps.iter().find(|s| !allowed.iter().any(|r| r == s.rule)) {
            Some(s) => no(format!("the rule `{}` was switched off", s.rule)),
            None => Ok(steps),
        }
    }

    /// Each premise must be this one, about these things in this order.
    fn premises_are(&self, want: &[(&str, Value)]) -> Checked<()> {
        let same = self.premises.len() == want.len() && self.premises.iter().zip(want).all(|(got, want)| got.0 == want.0 && *got.1 == want.1);
        ensure(same, || {
            let wrong = self.premises.iter().zip(want).find(|(got, want)| got.0 != want.0 || *got.1 != want.1);
            match wrong {
                Some((got, want)) => format!("a step `{}` says `{}` {}, and should say `{}` {}", self.rule, got.0, got.1, want.0, want.1),
                None => format!("a step `{}` gives {} reasons, and needs {}", self.rule, self.premises.len(), want.len()),
            }
        })
    }

    fn saves_nothing_said(&self) -> Checked<()> {
        ensure(self.saves.is_none(), || format!("what `{}` saves cannot be told from one step", self.rule))
    }
}

// ------------------------------------------------------------------ costs

/// What a plan takes at most, by the definitions at `Estimate` in `plan.rs`.
#[derive(Debug, Clone, Default)]
struct Costs {
    model_entries: BigUint,
    nodes: BigUint,
    largest_table: BigUint,
    peak_entries: BigUint,
    additions: BigUint,
    multiplications: BigUint,
    compositions: BigUint,
    bits: BigUint,
}

impl Costs {
    fn named(&self) -> [(&'static str, &BigUint); 8] {
        [
            ("model_entries", &self.model_entries),
            ("nodes", &self.nodes),
            ("largest_table", &self.largest_table),
            ("peak_entries", &self.peak_entries),
            ("additions", &self.additions),
            ("multiplications", &self.multiplications),
            ("compositions", &self.compositions),
            ("bits", &self.bits),
        ]
    }

    /// `said` must be the same.
    fn are(&self, said: &Value, name: &str) -> Checked<usize> {
        only(said, &self.named().map(|n| n.0))?;
        for (what, want) in self.named() {
            let got = size(&said[what])?;
            ensure(got == *want, || format!("`{what}` in `{name}` is {}, and should be {}", short(&got), short(want)))?;
        }
        Ok(8)
    }

    /// Nothing that was counted can be more than this. The sums are over `runs` runs.
    fn allow(&self, counted: &Value, runs: usize, bits: bool) -> Checked<usize> {
        if counted.is_null() {
            return Ok(0);
        }
        only(
            counted,
            &["additions", "compositions", "denominator_bits", "held", "largest_table", "multiplications", "nodes", "numerator_bits", "peak_entries"],
        )?;
        let count = |name: &str| counted[name].as_u64().ok_or_else(|| Rejected(format!("`{name}` is not a count")));
        let below = |name: &str, most: BigUint| {
            let seen = count(name)?;
            ensure(BigUint::from(seen) <= most, || format!("{seen} was counted for `{name}`, and it can be at most {}", short(&most)))
        };
        for (name, most) in
            [("additions", &self.additions), ("multiplications", &self.multiplications), ("nodes", &self.nodes), ("compositions", &self.compositions)]
        {
            below(name, most * runs)?;
        }
        below("largest_table", self.largest_table.clone())?;
        below("peak_entries", self.peak_entries.clone())?;
        below("held", self.peak_entries.clone())?;
        for name in ["numerator_bits", "denominator_bits"] {
            count(name)?;
            if bits {
                below(name, self.bits.clone())?;
            }
        }
        Ok(9)
    }
}

fn short(n: &BigUint) -> String {
    if n.bits() > 64 {
        format!("a number of {} bits", n.bits())
    } else {
        n.to_string()
    }
}

/// `log2`, rounded up.
fn log2_up(n: &BigUint) -> u64 {
    if *n <= BigUint::from(1u8) {
        0
    } else {
        (n - 1u8).bits()
    }
}

// ------------------------------------------------------------------ a finite model, numbered again

/// A name and its labels.
type Wire = (String, Vec<String>);

fn wires(v: &Value, name: &str) -> Checked<Vec<Wire>> {
    let mut out: Vec<Wire> = vec![];
    for w in list(v, name)? {
        only(w, &["labels", "name"])?;
        let labels = names(w, "labels")?;
        let name = word(&w["name"])?;
        ensure(!labels.is_empty() && !name.is_empty(), || "a wire has no name or no labels".into())?;
        out.push((name.into(), labels));
    }
    distinct(out.iter())?;
    Ok(out)
}

fn distinct<'a>(wires: impl Iterator<Item = &'a Wire>) -> Checked<()> {
    let mut met = BTreeSet::new();
    for w in wires {
        ensure(met.insert(&w.0), || format!("there are two wires `{}` at the same place", w.0))?;
    }
    Ok(())
}

enum What {
    Table(Vec<Vec<Rational>>),
    Repeat(Box<Numbered>, u64),
}

struct Node {
    from: Vec<usize>,
    to: Vec<usize>,
    what: What,
}

/// The numbers are those that `Flat` in `expr.rs` describes.
struct Numbered {
    inputs: Vec<Wire>,
    /// How many labels each wire has.
    sizes: Vec<usize>,
    nodes: Vec<Node>,
    /// The wires where it ends, with their numbers.
    ends: Vec<(Wire, usize)>,
}

/// The wires that an expression starts from.
fn start(expr: &Value) -> Checked<Vec<Wire>> {
    let (op, inner) = tagged(expr)?;
    match op {
        "table" | "pick" => wires(inner, "from"),
        "then" => start(inner.get(0).ok_or_else(|| Rejected("`then` needs a step".into()))?),
        "beside" => {
            let parts = inner.as_array().ok_or_else(|| Rejected("`beside` is not a list".into()))?;
            Ok(parts.iter().map(start).collect::<Checked<Vec<_>>>()?.concat())
        }
        "repeat" => start(field(inner, "body")?),
        other => no(format!("there is no operation `{other}`")),
    }
}

impl Numbered {
    /// Reads all of it, also what no question needs.
    fn read(expr: &Value) -> Checked<Self> {
        let inputs = start(expr)?;
        distinct(inputs.iter())?;
        let mut out = Self { sizes: inputs.iter().map(|w| w.1.len()).collect(), inputs, nodes: vec![], ends: vec![] };
        let at: Vec<(Wire, usize)> = out.inputs.iter().cloned().zip(0..).collect();
        let (used, ends) = out.walk(expr, &at)?;
        ensure(used == at.len(), || "an input goes nowhere".into())?;
        out.ends = ends;
        Ok(out)
    }

    fn make(&mut self, at: &[(Wire, usize)], to: Vec<Wire>, what: What) -> Vec<(Wire, usize)> {
        let numbers: Vec<usize> = (self.sizes.len()..self.sizes.len() + to.len()).collect();
        self.sizes.extend(to.iter().map(|w| w.1.len()));
        self.nodes.push(Node { from: at.iter().map(|w| w.1).collect(), to: numbers.clone(), what });
        to.into_iter().zip(numbers).collect()
    }

    /// Number the parts of `expr`, which starts at the first of the wires `at`. Gives how many of
    /// them it takes, and the wires where it ends.
    fn walk(&mut self, expr: &Value, at: &[(Wire, usize)]) -> Checked<(usize, Vec<(Wire, usize)>)> {
        let (op, inner) = tagged(expr)?;
        let parts = || inner.as_array().ok_or_else(|| Rejected(format!("`{op}` is not a list")));
        let begins = |from: &[Wire]| {
            ensure(at.len() >= from.len() && at.iter().map(|w| &w.0).zip(from).all(|(a, b)| a == b), || {
                "a step does not start where the one before ends".into()
            })
        };
        let (used, out) = match op {
            "then" => {
                let mut whole: Option<(usize, Vec<(Wire, usize)>)> = None;
                for step in parts()? {
                    whole = Some(match whole {
                        None => self.walk(step, at)?,
                        Some((first, now)) => {
                            let (used, next) = self.walk(step, &now)?;
                            ensure(used == now.len(), || "a step does not take all that the one before gives".into())?;
                            (first, next)
                        }
                    });
                }
                whole.ok_or_else(|| Rejected("`then` needs a step".into()))?
            }
            "beside" => {
                let (mut used, mut out) = (0, vec![]);
                for part in parts()? {
                    let (more, ends) = self.walk(part, &at[used..])?;
                    used += more;
                    out.extend(ends);
                }
                (used, out)
            }
            "pick" => {
                only(inner, &["from", "to"])?;
                let from = wires(inner, "from")?;
                begins(&from)?;
                let place: HashMap<&str, usize> = from.iter().zip(0..).map(|(w, k)| (w.0.as_str(), k)).collect();
                let mut out = vec![];
                for both in list(inner, "to")? {
                    let (new, old) = pair(both)?;
                    let (new, old) = (word(new)?, word(old)?);
                    ensure(!new.is_empty(), || "a wire has no name".into())?;
                    let Some(&k) = place.get(old) else { return no(format!("there is no wire `{old}` to pick")) };
                    out.push(((new.to_string(), from[k].1.clone()), at[k].1));
                }
                (from.len(), out)
            }
            "table" => {
                only(inner, &["from", "rows", "to"])?;
                let (from, to, rows) = (wires(inner, "from")?, wires(inner, "to")?, rows(inner, "rows")?);
                begins(&from)?;
                let node = self.nodes.len();
                let [high, wide] = [&from, &to].map(|wires| cells(wires.iter().map(|w| w.1.len())));
                ensure(rows.len() == high && rows.iter().all(|r| r.len() == wide), || format!("node {node} has a table of the wrong size"))?;
                for row in &rows {
                    let good = row.iter().all(|p| *p >= rat_zero()) && row.iter().sum::<Rational>() == rat_one();
                    ensure(good, || format!("a row of node {node} does not add to 1, or has a number below 0"))?;
                }
                (from.len(), self.make(&at[..from.len()], to, What::Table(rows)))
            }
            "repeat" => {
                only(inner, &["body", "times"])?;
                let times = inner["times"].as_u64().ok_or_else(|| Rejected("a `repeat` needs a number of times".into()))?;
                let body = Self::read(&inner["body"])?;
                ensure(body.inputs.iter().eq(body.ends.iter().map(|e| &e.0)), || "a step that is repeated does not end where it starts".into())?;
                let from = body.inputs.clone();
                begins(&from)?;
                (from.len(), self.make(&at[..from.len()], from.clone(), What::Repeat(Box::new(body), times)))
            }
            other => return no(format!("there is no operation `{other}`")),
        };
        distinct(out.iter().map(|w| &w.0))?;
        Ok((used, out))
    }

    fn points(&self, wires: &[usize]) -> usize {
        cells(wires.iter().map(|&w| self.sizes[w]))
    }

    fn points_of(&self, wires: &[usize]) -> BigUint {
        wires.iter().fold(BigUint::from(1u8), |n, &w| n * self.sizes[w])
    }

    fn entries(&self) -> BigUint {
        let one = |n: &Node| match &n.what {
            What::Table(rows) => rows.iter().map(Vec::len).sum::<usize>().into(),
            What::Repeat(body, _) => body.entries(),
        };
        self.nodes.iter().map(one).sum()
    }

    fn all_ends(&self) -> Vec<(String, usize)> {
        self.ends.iter().map(|((name, _), w)| (name.clone(), *w)).collect()
    }
}

// ------------------------------------------------------------------ what a finite plan does

enum Way {
    Node(usize),
    Combine,
    Repeat { node: usize, square: bool, body: Body },
}

/// One table. For a `repeat`, `tables` is its `onto`.
struct Made {
    way: Way,
    tables: Vec<usize>,
    sum: Vec<usize>,
    over: Vec<usize>,
}

struct Body {
    make: Vec<Made>,
    inputs: Vec<usize>,
    outputs: Vec<(String, usize)>,
}

impl Body {
    fn read(v: &Value) -> Checked<Self> {
        only(v, &["inputs", "make", "outputs"])?;
        let make = |v: &Value| {
            let (what, inner) = tagged(v)?;
            let fields: &[&str] = match what {
                "node" => &["node", "over"],
                "combine" => &["over", "sum", "tables"],
                "repeat" => &["body", "method", "node", "onto", "over", "sum"],
                other => return no(format!("there is no way to make a table called `{other}`")),
            };
            only(inner, fields)?;
            let over = indices(inner, "over")?;
            Ok(match what {
                "node" => Made { way: Way::Node(index(&inner["node"])?), tables: vec![], sum: vec![], over },
                "combine" => Made { way: Way::Combine, tables: indices(inner, "tables")?, sum: indices(inner, "sum")?, over },
                _ => {
                    let square = match word(&inner["method"])? {
                        "square" => true,
                        "one_by_one" => false,
                        other => return no(format!("there is no method `{other}`")),
                    };
                    let tables = if inner["onto"].is_null() { vec![] } else { vec![index(&inner["onto"])?] };
                    let way = Way::Repeat { node: index(&inner["node"])?, square, body: Self::read(&inner["body"])? };
                    Made { way, tables, sum: indices(inner, "sum")?, over }
                }
            })
        };
        let outputs = list(v, "outputs")?.iter().map(|o| pair(o).and_then(|(name, w)| Ok((word(name)?.to_string(), index(w)?))));
        Ok(Self {
            make: list(v, "make")?.iter().map(make).collect::<Checked<_>>()?,
            inputs: indices(v, "inputs")?,
            outputs: outputs.collect::<Checked<_>>()?,
        })
    }

    /// The plan without any rule: every table, and then one product of all of them.
    fn plain(model: &Numbered, wanted: &[(String, usize)]) -> Self {
        let mut make: Vec<Made> = vec![];
        for (k, node) in model.nodes.iter().enumerate() {
            let way = match &node.what {
                What::Table(_) => Way::Node(k),
                What::Repeat(inner, _) => Way::Repeat { node: k, square: false, body: Self::plain(inner, &inner.all_ends()) },
            };
            make.push(Made { way, tables: vec![], sum: vec![], over: firsts(node.from.iter().chain(&node.to).copied()) });
        }
        let stays: BTreeSet<usize> = (0..model.inputs.len()).chain(wanted.iter().map(|w| w.1)).collect();
        let all: BTreeSet<usize> = make.iter().flat_map(|m| m.over.clone()).collect();
        let (over, sum): (Vec<usize>, Vec<usize>) = all.into_iter().partition(|w| stays.contains(w));
        let inputs = over.iter().copied().filter(|&w| w < model.inputs.len()).collect();
        make.push(Made { way: Way::Combine, tables: (0..make.len()).collect(), sum, over });
        Self { make, inputs, outputs: wanted.to_vec() }
    }
}

/// The steps that are inside of these `repeat` nodes, and how many claims were checked so far.
struct Trace<'a> {
    steps: &'a [Step<'a>],
    declined: &'a [Step<'a>],
    met: usize,
    met_declined: usize,
    claims: usize,
}

/// Check a plan for the wires `wanted` of `model`, but do not work anything out.
fn follows(model: &Numbered, wanted: &[(String, usize)], body: &Body, within: &[usize], trace: &mut Trace) -> Checked<()> {
    // The outputs must be the very wires that were asked for. An equal draw is not the same.
    ensure(body.outputs.len() == wanted.len(), || "the plan has another number of outputs".into())?;
    for (got, want) in body.outputs.iter().zip(wanted) {
        ensure(got == want, || format!("output `{}` is wire {}, and not what the plan says: `{}` is wire {}", want.0, want.1, got.0, got.1))?;
        trace.claims += 1;
    }
    let asked: BTreeSet<usize> = wanted.iter().map(|w| w.1).collect();
    let stays = |w: usize| w < model.inputs.len() || asked.contains(&w);
    let make = &body.make;

    // Each table has the wires it should have, and is used once.
    let mut kept: BTreeSet<usize> = BTreeSet::new();
    let mut squared: BTreeMap<usize, BigUint> = BTreeMap::new();
    let mut user: Vec<Option<usize>> = vec![None; make.len()];
    let mut having: Vec<Vec<usize>> = vec![vec![]; model.sizes.len()];
    for (t, made) in make.iter().enumerate() {
        ensure(made.over.iter().chain(&made.sum).all(|&w| w < model.sizes.len()), || format!("table {t} has a wire that does not exist"))?;
        ensure(once(&made.over) && once(&made.sum), || format!("table {t} names a wire twice"))?;
        for &used in &made.tables {
            ensure(used < t, || format!("table {t} uses table {used}, which is not made yet"))?;
            ensure(user[used].replace(t).is_none(), || format!("table {used} is used twice"))?;
        }
        if let Way::Node(k) | Way::Repeat { node: k, .. } = made.way {
            let Some(node) = model.nodes.get(k) else { return no(format!("there is no node {k}")) };
            ensure(kept.insert(k), || format!("node {k} is used twice"))?;
            let carried = made.tables.first().map_or(&[][..], |&u| &make[u].over);
            if let Some(w) = made.sum.iter().find(|w| !carried.contains(w) || !node.from.contains(w)) {
                return no(format!("table {t} adds up wire {w}, which is not both in the table it starts from and read by node {k}"));
            }
            if let Some(w) = carried.iter().find(|w| node.to.contains(w)) {
                return no(format!("table {t} starts from a table that has wire {w} already"));
            }
            let want: Vec<usize> =
                firsts(carried.iter().chain(&node.from).chain(&node.to).copied()).into_iter().filter(|w| !made.sum.contains(w)).collect();
            ensure(made.over == want, || format!("node {k} has the wires {want:?}, and not {:?}", made.over))?;
        } else {
            let have: BTreeSet<usize> = made.tables.iter().flat_map(|&u| make[u].over.iter().copied()).collect();
            let all: BTreeSet<usize> = made.over.iter().chain(&made.sum).copied().collect();
            ensure(all.len() == made.over.len() + made.sum.len() && all == have, || {
                format!("table {t} loses a wire, or has one from nowhere, or keeps one that it adds up")
            })?;
        }
        match (&made.way, made.way_of(model)) {
            (Way::Node(_), Some(What::Table(_))) | (Way::Combine, None) => {}
            (Way::Repeat { node, square, body }, Some(What::Repeat(inner, times))) => {
                ensure(!square || *times > 1, || format!("node {node} has {times} steps, which cannot be squared"))?;
                let deeper = [within, &[*node]].concat();
                follows(inner, &inner.all_ends(), body, &deeper, trace)?;
                if *square {
                    squared.insert(*node, squaring_saves(model, made, *node, *times)?);
                }
            }
            _ => return no(format!("table {t} takes a node for another kind")),
        }
        made.over.iter().for_each(|&w| having[w].push(t));
        trace.claims += 1;
    }
    ensure(matches!(make.last(), Some(Made { way: Way::Combine, .. })), || "the last table must be a product".into())?;
    ensure(user[..make.len() - 1].iter().all(Option::is_some), || "a table is made and never used".into())?;

    // A wire is added up only when no table that is left has it.
    let mut summed: BTreeMap<usize, usize> = BTreeMap::new();
    for (t, made) in make.iter().enumerate() {
        for &w in &made.sum {
            ensure(!stays(w), || format!("table {t} adds up wire {w}, which is an input or is asked for"))?;
            let elsewhere = having[w].iter().find(|&&u| u != t && user[u].is_none_or(|by| by > t));
            ensure(elsewhere.is_none(), || format!("table {t} adds up wire {w}, but table {} still has it", elsewhere.unwrap_or(&0)))?;
            ensure(summed.insert(w, t).is_none(), || format!("wire {w} is added up twice"))?;
            trace.claims += 1;
        }
    }

    // What is left out must be of no use to what is kept.
    let read: BTreeSet<usize> = kept.iter().flat_map(|&k| model.nodes[k].from.iter().copied()).chain(asked.iter().copied()).collect();
    let dropped: BTreeSet<usize> = (0..model.nodes.len()).filter(|k| !kept.contains(k)).collect();
    for &k in &dropped {
        let used = model.nodes[k].to.iter().find(|w| read.contains(w));
        ensure(used.is_none(), || format!("node {k} is left out, but wire {} is asked for or read", used.unwrap_or(&0)))?;
        trace.claims += 1;
    }

    // The answer depends on these inputs.
    let last = &make[make.len() - 1].over;
    let needed: Vec<usize> = (0..model.inputs.len()).filter(|w| last.contains(w) || asked.contains(w)).collect();
    ensure(body.inputs == needed, || format!("the answer depends on the inputs {needed:?}"))?;
    let extra = last.iter().find(|&&w| !stays(w));
    ensure(extra.is_none(), || format!("the last table still has wire {}", extra.unwrap_or(&0)))?;

    // The list of rules must say what the plan does: no more and no less.
    let mut left_out: Option<BTreeSet<usize>> = None;
    let (mut early, mut square) = (BTreeSet::new(), BTreeSet::new());
    for step in trace.steps.iter().filter(|s| s.within == within) {
        trace.met += 1;
        trace.claims += step.premises.len();
        ensure(step.units.is_empty(), || "a step about a finite model names a unit".into())?;
        match step.rule {
            "drop_unused" => {
                step.saves_nothing_said()?;
                ensure(left_out.is_none(), || "two steps leave out nodes at the same level".into())?;
                let gone: BTreeSet<usize> = step.nodes.iter().copied().collect();
                ensure(gone == dropped, || format!("the nodes {dropped:?} are left out, and a step says {gone:?}"))?;
                let made: Vec<usize> = step.nodes.iter().flat_map(|&k| model.nodes[k].to.iter().copied()).collect();
                ensure(step.wires == made, || "a step leaves out other wires than its nodes make".into())?;
                // that this is so was checked above, and when the model was read
                let mut want: Vec<(&str, Value)> = step.nodes.iter().map(|k| ("normalized", serde_json::json!({ "node": k }))).collect();
                want.extend(made.iter().map(|w| ("unused", serde_json::json!({ "wire": w }))));
                step.premises_are(&want)?;
                left_out = Some(gone);
            }
            "sum_early" => {
                step.saves_nothing_said()?;
                let ([wire], [], [("last_use", p)]) = (&step.wires[..], &step.nodes[..], &step.premises[..]) else {
                    return no("a step that adds up early is about one wire, and needs its last use");
                };
                only(p, &["tables", "wire"])?;
                ensure(index(&p["wire"])? == *wire, || "a step gives the last use of another wire".into())?;
                let Some(&t) = summed.get(wire) else { return no(format!("wire {wire} is never added up")) };
                let have: BTreeSet<usize> = make[t].tables.iter().copied().filter(|&u| make[u].over.contains(wire)).collect();
                let said = indices(p, "tables")?;
                ensure(said.len() == have.len() && said.into_iter().collect::<BTreeSet<_>>() == have, || {
                    format!("wire {wire} is in the tables {have:?}")
                })?;
                ensure(early.insert(*wire), || format!("two steps add up wire {wire}"))?;
            }
            "square" => {
                let ([node], []) = (&step.nodes[..], &step.wires[..]) else { return no("a step `square` is about one node") };
                let (Some(saves), Some(What::Repeat(_, times))) = (squared.get(node), model.nodes.get(*node).map(|n| &n.what)) else {
                    return no(format!("node {node} is not squared"));
                };
                step.premises_are(&[("same_every_time", serde_json::json!({ "node": node, "times": times }))])?;
                ensure(step.saves.as_ref() == Some(saves), || format!("squaring node {node} saves {}", short(saves)))?;
                ensure(square.insert(*node), || format!("two steps square node {node}"))?;
            }
            other => return no(format!("the rule `{other}` is not for a finite model")),
        }
    }
    ensure(left_out.is_some() || dropped.is_empty(), || format!("the nodes {dropped:?} are left out, and no step says so"))?;
    let should: BTreeSet<usize> = summed.iter().filter(|(_, t)| **t + 1 < make.len()).map(|(w, _)| *w).collect();
    ensure(early == should, || format!("the wires {should:?} are added up early, and the steps say {early:?}"))?;
    ensure(square.iter().eq(squared.keys()), || "a node is squared, and no step says so".into())?;

    // What was not done was really not done.
    for other in trace.declined.iter().filter(|s| s.within == within) {
        trace.met_declined += 1;
        ensure(other.units.is_empty(), || "a rule not used on a finite model names a unit".into())?;
        for k in &other.nodes {
            let so = *k < model.nodes.len()
                && match other.rule {
                    "drop_unused" => kept.contains(k),
                    "square" => matches!(model.nodes[*k].what, What::Repeat(..)) && !squared.contains_key(k),
                    "sum_early" => true,
                    _ => false,
                };
            ensure(so, || format!("`{}` is said not to be used on node {k}, which is not so", other.rule))?;
            trace.claims += 1;
        }
    }
    Ok(())
}

impl Made {
    fn way_of<'a>(&self, model: &'a Numbered) -> Option<&'a What> {
        match self.way {
            Way::Node(k) | Way::Repeat { node: k, .. } => model.nodes.get(k).map(|n| &n.what),
            Way::Combine => None,
        }
    }

    /// The points of the state of a `repeat`, and those of the wires that it does not make.
    fn shape(&self, model: &Numbered, node: usize) -> (BigUint, BigUint) {
        let to = &model.nodes[node].to;
        let others: Vec<usize> = self.over.iter().copied().filter(|w| !to.contains(w)).collect();
        (model.points_of(to), model.points_of(&others))
    }
}

/// How often two steps are put together, and how often a row for each point of `k` is carried
/// one step on: by the table at `Make::Repeat` in `plan.rs`.
fn compositions(times: u64, square: bool, onto: bool) -> (u64, u64) {
    match (square, onto) {
        _ if times == 0 => (0, 0),
        (false, _) => (0, if onto { times } else { times - 1 }),
        (true, _) => (u64::from(times.ilog2() + times.count_ones()) - 1, u64::from(onto)),
    }
}

/// The multiplications of one by one, less those of squaring.
fn squaring_saves(model: &Numbered, made: &Made, node: usize, times: u64) -> Checked<BigUint> {
    let (s, k) = made.shape(model, node);
    let takes = |square: bool| {
        let (whole, rows) = compositions(times, square, !made.tables.is_empty());
        (&s * &s * whole + &k * &s * rows) * &s
    };
    let (slow, fast) = (takes(false), takes(true));
    if fast > slow {
        no(format!("squaring node {node} takes more than one step at a time"))
    } else {
        Ok(slow - fast)
    }
}

fn finite_costs(model: &Numbered, body: &Body) -> Costs {
    let mut out = Costs { model_entries: model.entries(), ..Costs::default() };
    let mut held = BigUint::default();
    let mut bits: Vec<BigUint> = vec![];
    for made in &body.make {
        let entries = model.points_of(&made.over);
        let points = model.points_of(&made.sum);
        let from: BigUint = made.tables.iter().map(|&t| &bits[t]).sum();
        match (&made.way, made.way_of(model)) {
            (Way::Node(_), Some(What::Table(rows))) => {
                out.nodes += 1u8;
                let common = common(rows.iter().flatten());
                bits.push(common.bits().into());
                continue; // a table of the model is not made, so it is neither held nor long
            }
            (Way::Repeat { node, square, body }, Some(What::Repeat(inner, times))) => {
                let (s, k) = made.shape(model, *node);
                let mut on_top = &k * &s;
                let mut long = from;
                if *times > 0 {
                    let one = finite_costs(inner, body);
                    let (whole, rows) = compositions(*times, *square, !made.tables.is_empty());
                    let products = &s * &s * whole + &k * &s * rows;
                    out.compositions += &one.compositions + whole + rows;
                    out.multiplications += &one.multiplications + &products * &s;
                    out.additions += &one.additions + &products * (&s - 1u8);
                    out.nodes += &one.nodes;
                    out.largest_table = out.largest_table.max(one.largest_table).max(&s * &s);
                    let work = if *square { &s * &s * 3u8 + &k * &s } else { &s * &s + &k * &s * 2u8 };
                    on_top = work.max(one.peak_entries);
                    long += one.bits * *times;
                    if !made.tables.is_empty() {
                        long += log2_up(&s);
                    }
                }
                out.peak_entries = out.peak_entries.max(&held + on_top);
                bits.push(long.max(1u8.into()));
            }
            _ => {
                let products = &entries * &points;
                out.multiplications += &products * made.tables.len().saturating_sub(1);
                out.additions += &products - &entries;
                out.peak_entries = out.peak_entries.max(&held + &entries);
                bits.push((from + log2_up(&points)).max(1u8.into()));
            }
        }
        held += &entries;
        for &t in &made.tables {
            if !matches!(body.make[t].way, Way::Node(_)) {
                held -= model.points_of(&body.make[t].over);
            }
        }
        out.largest_table = out.largest_table.max(entries);
        out.bits = out.bits.max(bits[bits.len() - 1].clone());
    }
    out
}

/// The smallest common denominator.
fn common<'a>(all: impl Iterator<Item = &'a Rational>) -> BigInt {
    all.fold(BigInt::from(1), |n, x| if n.is_multiple_of(x.denom()) { n } else { n.lcm(x.denom()) })
}

// ------------------------------------------------------------------ the numbers of a finite plan

/// The last wire varies fastest.
struct Table {
    over: Vec<usize>,
    values: Vec<Rational>,
}

fn too_large<T>(why: String) -> Checked<T> {
    Err(Unsupported(why))
}

fn spend(spent: &mut usize, n: usize, what: &str) -> Checked<()> {
    *spent = spent.saturating_add(n);
    if n > MOST || *spent > MOST_IN_ALL {
        too_large(format!("{what} takes {n} products, and all so far {spent}, which is too many to do again"))
    } else {
        Ok(())
    }
}

/// The table of a node, and how far each wire moves among its rows and its columns.
type Own<'a> = (Cow<'a, Vec<Vec<Rational>>>, Vec<usize>, Vec<usize>);

/// Work out all tables the slow way, and give the last. The plan was checked before.
fn work_out(model: &Numbered, body: &Body, spent: &mut usize) -> Checked<Table> {
    let mut tables: Vec<Table> = vec![];
    for (t, made) in body.make.iter().enumerate() {
        let all: Vec<usize> = made.over.iter().chain(&made.sum).copied().collect();
        let sizes: Vec<usize> = all.iter().map(|&w| model.sizes[w]).collect();
        spend(spent, cells(sizes.iter().copied()), &format!("table {t}"))?;
        // where a point of `all` is in a table over these wires, some perhaps twice
        let strides = |wires: &[usize]| -> Vec<usize> {
            let mut steps = vec![0; all.len()];
            let mut far = 1;
            for w in wires.iter().rev() {
                steps[all.iter().position(|v| v == w).expect("it was checked")] += far;
                far *= model.sizes[*w];
            }
            steps
        };
        let place = |steps: &[usize], at: &[usize]| steps.iter().zip(at).map(|(s, a)| s * a).sum::<usize>();
        let mut values = vec![rat_zero(); model.points(&made.over)];
        let each_sum = model.points(&made.sum);
        let mut k = 0;
        let mut put = |x: Rational| {
            values[k / each_sum] += x;
            k += 1;
        };
        // the table of the node itself, and where to look in it
        let own: Option<Own> = match (&made.way, made.way_of(model)) {
            (Way::Node(n), Some(What::Table(rows))) => Some((Cow::Borrowed(rows), strides(&model.nodes[*n].from), strides(&model.nodes[*n].to))),
            (Way::Repeat { node, body, .. }, Some(What::Repeat(inner, times))) => {
                let mine = &model.nodes[*node];
                Some((Cow::Owned(many_steps(inner, body, *times, spent)?), strides(&mine.from), strides(&mine.to)))
            }
            _ => None,
        };
        let from: Vec<(&Table, Vec<usize>)> = made.tables.iter().map(|&u| (&tables[u], strides(&tables[u].over))).collect();
        each(&sizes, |at| {
            let mut x = match &own {
                Some((rows, from, to)) => rows[place(from, at)][place(to, at)].clone(),
                None => rat_one(),
            };
            for (table, steps) in &from {
                if x == rat_zero() {
                    break;
                }
                x *= &table.values[place(steps, at)];
            }
            put(x);
            Ok(())
        })?;
        made.tables.iter().for_each(|&u| tables[u].values = vec![]);
        tables.push(Table { over: made.over.clone(), values });
    }
    Ok(tables.pop().expect("there is a last table"))
}

/// Turn a table into rows and columns. Two names of one wire always agree.
fn lay_out(model: &Numbered, table: &Table, inputs: &[usize], outputs: &[usize], spent: &mut usize) -> Checked<Vec<Vec<Rational>>> {
    let all: Vec<usize> = inputs.iter().chain(outputs).copied().collect();
    let (high, wide) = (model.points(inputs), model.points(outputs));
    spend(spent, high.saturating_mul(wide), "the answer")?;
    // the first place that has each wire tells its value, and the others must say the same
    let first = |w: &usize| all.iter().position(|v| v == w).expect("it was checked that nothing else is left");
    let agree: Vec<usize> = all.iter().map(first).collect();
    let places: Vec<usize> = table.over.iter().map(first).collect();
    let mut out: Vec<Vec<Rational>> = (0..high).map(|_| Vec::with_capacity(wide)).collect();
    let mut k = 0;
    each(&all.iter().map(|&w| model.sizes[w]).collect::<Vec<_>>(), |at| {
        let same = agree.iter().zip(at).all(|(&first, v)| at[first] == *v);
        let place = table.over.iter().zip(&places).fold(0, |n, (&w, &p)| n * model.sizes[w] + at[p]);
        out[k / wide].push(if same { table.values[place].clone() } else { rat_zero() });
        k += 1;
        Ok(())
    })?;
    Ok(out)
}

/// The table of `times` equal steps. It is worked out in whole numbers over one common
/// denominator: step after step if that is quick, as `repeat` says, and otherwise by doubling
/// from the second bit of `times` on, which uses that putting tables together is associative.
fn many_steps(inner: &Numbered, body: &Body, times: u64, spent: &mut usize) -> Checked<Vec<Vec<Rational>>> {
    let state: Vec<usize> = (0..inner.inputs.len()).collect();
    let s = inner.points(&state);
    if times == 0 {
        spend(spent, s.saturating_mul(s), "a table of no steps")?;
        return Ok((0..s).map(|x| (0..s).map(|y| if x == y { rat_one() } else { rat_zero() }).collect()).collect());
    }
    let table = work_out(inner, body, spent)?;
    let one = lay_out(inner, &table, &state, &body.outputs.iter().map(|o| o.1).collect::<Vec<_>>(), spent)?;
    let below = common(one.iter().flatten());
    let bits = below.bits();
    if times.saturating_mul(bits) > LONGEST {
        return too_large(format!("{times} steps with {bits} bits each give fractions that are too long to do again"));
    }
    let step: Vec<Vec<BigInt>> = one.iter().map(|row| row.iter().map(|x| x.numer() * (&below / x.denom())).collect()).collect();
    let cube = s.saturating_mul(s).saturating_mul(s);
    let then = |a: &[Vec<BigInt>], b: &[Vec<BigInt>]| -> Vec<Vec<BigInt>> {
        a.iter().map(|row| (0..s).map(|y| row.iter().zip(b).map(|(x, r)| x * &r[y]).sum()).collect()).collect()
    };
    let words = cube.saturating_mul((times.saturating_mul(times).saturating_mul(bits) / 128) as usize);
    let mut all = step.clone();
    if words <= 100_000_000 {
        for _ in 1..times {
            spend(spent, cube, "a step")?;
            all = then(&all, &step);
        }
    } else {
        for bit in (0..63 - times.leading_zeros()).rev() {
            spend(spent, cube.saturating_mul(2), "a step")?;
            all = then(&all, &all);
            if times >> bit & 1 == 1 {
                all = then(&all, &step);
            }
        }
    }
    let below = below.pow(times as u32);
    Ok(all.into_iter().map(|row| row.into_iter().map(|x| Rational::new(x, below.clone())).collect()).collect())
}

/// Every choice of one place for each size, the last varying fastest.
fn each(sizes: &[usize], mut f: impl FnMut(&[usize]) -> Checked<()>) -> Checked<()> {
    let mut at = vec![0; sizes.len()];
    loop {
        f(&at)?;
        let Some(k) = (0..sizes.len()).rev().find(|&k| at[k] + 1 < sizes[k]) else { return Ok(()) };
        at[k] += 1;
        at[k + 1..].iter_mut().for_each(|a| *a = 0);
    }
}

/// The wires that a question asks for.
fn asked(model: &Numbered, question: &Value) -> Checked<Vec<(String, usize)>> {
    ensure(question["domain"] == "all", || "a finite plan is for all inputs".into())?;
    let place: HashMap<&str, usize> = model.ends.iter().map(|((name, _), w)| (name.as_str(), *w)).collect();
    let wanted = names(question, "outputs")?;
    ensure(!wanted.is_empty(), || "nothing is asked for".into())?;
    wanted
        .into_iter()
        .map(|name| match place.get(name.as_str()) {
            Some(&w) => Ok((name, w)),
            None => no(format!("there is no output `{name}`")),
        })
        .collect()
}

/// The outputs that are asked for, with their wires.
type Wanted = Vec<(String, usize)>;

/// Read the plan and check it, but not the costs. Gives it with the wanted wires.
fn finite_plan(model: &Numbered, steps: &[Step], proof: &Value) -> Checked<(Body, Wanted, usize)> {
    let plan = &proof["plan"];
    let wanted = asked(model, &proof["question"])?;
    let body = Body::read(tagged(&plan["body"])?.1)?;
    let declined: Vec<Step> = list(plan, "declined")?.iter().map(|s| Step::read(s, false)).collect::<Checked<_>>()?;
    let mut trace = Trace { steps, declined: &declined, met: 0, met_declined: 0, claims: 0 };
    follows(model, &wanted, &body, &[], &mut trace)?;
    ensure(trace.met == steps.len() && trace.met_declined == declined.len(), || "a step is inside of a node that is no kept `repeat`".into())?;
    let claims = trace.claims;
    Ok((body, wanted, claims))
}

fn finite_answer(model: &Numbered, body: &Body, wanted: &[(String, usize)]) -> Checked<Vec<Vec<Rational>>> {
    let mut spent = 0;
    let table = work_out(model, body, &mut spent)?;
    lay_out(model, &table, &body.inputs, &wanted.iter().map(|w| w.1).collect::<Vec<_>>(), &mut spent)
}

fn finite(model: &Numbered, steps: &[Step], proof: &Value) -> Checked<usize> {
    let plan = &proof["plan"];
    let (body, wanted, mut claims) = finite_plan(model, steps, proof)?;
    let costs = finite_costs(model, &body);
    claims += costs.are(&plan["estimate"], "estimate")?;
    claims += finite_costs(model, &Body::plain(model, &wanted)).are(&plan["no_rules"], "no_rules")?;
    claims += costs.allow(&plan["observed"], 1, true)?;

    let (kind, answer) = tagged(&proof["answer"])?;
    ensure(kind == "table", || "a finite answer is a table".into())?;
    only(answer, &["inputs", "outputs", "rows"])?;
    let inputs: Vec<Wire> = body.inputs.iter().map(|&w| model.inputs[w].clone()).collect();
    ensure(wires(answer, "inputs")? == inputs, || "the answer has other inputs".into())?;
    let ends: HashMap<&str, &Wire> = model.ends.iter().map(|(wire, _)| (wire.0.as_str(), wire)).collect();
    let outputs: Vec<Wire> = wanted.iter().map(|(name, _)| ends[name.as_str()].clone()).collect();
    ensure(wires(answer, "outputs")? == outputs, || "the answer has other outputs, or in another order".into())?;

    let want = finite_answer(model, &body, &wanted)?;
    let got = rows(answer, "rows")?;
    ensure(got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| a.len() == b.len()), || "the answer has the wrong size".into())?;
    for (r, (got, want)) in got.iter().zip(&want).enumerate() {
        for (c, (got, want)) in got.iter().zip(want).enumerate() {
            ensure(got == want, || format!("the answer has {} in row {r} and column {c}, and it should be {}", cut(got), cut(want)))?;
            claims += 1;
        }
    }
    Ok(claims)
}

/// A fraction, if it is not too long to print.
fn cut(x: &Rational) -> String {
    let text = x.to_string();
    if text.len() > 60 {
        format!("{}... ({} signs)", &text[..40], text.len())
    } else {
        text
    }
}

// ------------------------------------------------------------------ networks

type Matrix = Vec<Vec<Rational>>;

/// A network as it is given. Every layer but the last ends with `max(0, x)`.
struct Net {
    from: Vec<String>,
    to: Vec<String>,
    layers: Vec<(Matrix, Vec<Rational>)>,
}

impl Net {
    fn read(v: &Value) -> Checked<Self> {
        only(v, &["from", "layers", "to"])?;
        let (from, to) = (names(v, "from")?, names(v, "to")?);
        let mut layers = vec![];
        let mut width = from.len();
        for (l, layer) in list(v, "layers")?.iter().enumerate() {
            only(layer, &["plus", "weights"])?;
            let (weights, plus) = (rows(layer, "weights")?, row(&layer["plus"])?);
            ensure(weights.iter().all(|r| r.len() == width) && plus.len() == weights.len(), || format!("layer {l} does not fit the one before"))?;
            width = weights.len();
            layers.push((weights, plus));
        }
        ensure(!layers.is_empty() && width == to.len(), || "the last layer does not fit the names of the outputs".into())?;
        Ok(Self { from, to, layers })
    }

    /// How low and how high each unit gets on the box, before `max(0, x)`.
    fn bounds(&self, domain: &[(Rational, Rational)]) -> Vec<Vec<(Rational, Rational)>> {
        let mut before = domain.to_vec();
        let mut out = vec![];
        for (weights, plus) in &self.layers {
            let unit = |(row, plus): (&Vec<Rational>, &Rational)| {
                let mut ends = (plus.clone(), plus.clone());
                for (w, (low, high)) in row.iter().zip(&before).filter(|(w, _)| **w != rat_zero()) {
                    // a weight below 0 turns the range around
                    let (a, b) = if *w < rat_zero() { (high, low) } else { (low, high) };
                    ends.0 += w * a;
                    ends.1 += w * b;
                }
                ends
            };
            let here: Vec<_> = weights.iter().zip(plus).map(unit).collect();
            before = here.iter().map(|(low, high)| (low.clone().max(rat_zero()), high.clone().max(rat_zero()))).collect();
            out.push(here);
        }
        out
    }

    fn at(&self, x: &[Rational]) -> Vec<Rational> {
        let mut x = x.to_vec();
        for (l, (weights, plus)) in self.layers.iter().enumerate() {
            let there = |(w, x): &(&Rational, &Rational)| **w != rat_zero() && **x != rat_zero();
            x = weights.iter().zip(plus).map(|(row, b)| row.iter().zip(&x).filter(there).map(|(w, x)| w * x).sum::<Rational>() + b).collect();
            if l + 1 < self.layers.len() {
                x = x.into_iter().map(|v| v.max(rat_zero())).collect();
            }
        }
        x
    }
}

/// One layer of the smaller network.
#[derive(PartialEq)]
struct Small {
    covers: (usize, usize),
    units: Vec<usize>,
    weights: Matrix,
    plus: Vec<Rational>,
    bend: Vec<bool>,
}

impl Small {
    fn read(v: &Value) -> Checked<Self> {
        only(v, &["bend", "covers", "plus", "units", "weights"])?;
        let (a, b) = pair(&v["covers"])?;
        let bend =
            list(v, "bend")?.iter().map(|b| b.as_bool().ok_or_else(|| Rejected(format!("{b} is not true or false")))).collect::<Checked<_>>()?;
        Ok(Self { covers: (index(a)?, index(b)?), units: indices(v, "units")?, weights: rows(v, "weights")?, plus: row(&v["plus"])?, bend })
    }
}

/// The sums are for one point.
fn network_costs(net: &Net, bounds: &[Vec<(Rational, Rational)>], layers: &[Small]) -> Costs {
    // the numbers that are added count as numbers of the model too
    let entries: usize = net.layers.iter().map(|(weights, plus)| weights.iter().map(Vec::len).sum::<usize>() + plus.len()).sum();
    let mut out = Costs { model_entries: entries.into(), ..Costs::default() };
    let mut before = 0;
    for layer in layers {
        let units = layer.units.len();
        out.nodes += units;
        out.largest_table = out.largest_table.max(units.into());
        out.peak_entries = out.peak_entries.max((before + units).into());
        before = units;
        for (row, plus) in layer.weights.iter().zip(&layer.plus) {
            let there = row.iter().filter(|w| **w != rat_zero()).count();
            out.multiplications += there;
            out.additions += if *plus == rat_zero() { there.saturating_sub(1) } else { there };
        }
    }
    let numbers = bounds.iter().flatten().flat_map(|(a, b)| [a, b]).chain(layers.iter().flat_map(|l| l.weights.iter().flatten().chain(&l.plus)));
    out.bits = numbers.map(|x| x.numer().bits().max(x.denom().bits())).max().unwrap_or(0).into();
    out
}

/// What the steps make of a network, which was compared with the plan or not yet.
struct Smaller {
    domain: Vec<(Rational, Rational)>,
    /// The wanted outputs, and their units in the last layer that was given.
    wanted: Vec<String>,
    places: Vec<usize>,
    bounds: Vec<Vec<(Rational, Rational)>>,
    layers: Vec<Small>,
    claims: usize,
}

impl Smaller {
    fn at(&self, x: &[Rational]) -> Vec<Rational> {
        let mut now = x.to_vec();
        for layer in &self.layers {
            let sum = |(row, plus): (&Vec<Rational>, &Rational)| row.iter().zip(&now).map(|(w, x)| w * x).sum::<Rational>() + plus;
            let next = layer.weights.iter().zip(&layer.plus).map(sum).zip(&layer.bend).map(|(v, bend)| if *bend { v.max(rat_zero()) } else { v });
            now = next.collect();
        }
        let last = &self.layers[self.layers.len() - 1].units;
        self.places.iter().map(|u| now[last.iter().position(|v| v == u).expect("it was checked")].clone()).collect()
    }
}

/// Check the bounds and the steps, and put together the network that they lead to. Every step is
/// an equation that holds on the whole box, so the result is the given network there.
fn network_plan(net: &Net, steps: &[Step], proof: &Value) -> Checked<Smaller> {
    let (question, plan) = (&proof["question"], &proof["plan"]);
    let body = tagged(&plan["body"])?.1;
    let (kind, domain) = tagged(&question["domain"])?;
    ensure(kind == "box", || "a network is asked about a box".into())?;
    let ranges = domain.as_array().ok_or_else(|| Rejected("the box is not a list".into()))?;
    let domain = ranges.iter().map(|r| pair(r).and_then(|(a, b)| Ok((fraction(a)?, fraction(b)?)))).collect::<Checked<Vec<_>>>()?;
    ensure(domain.len() == net.from.len() && domain.iter().all(|(low, high)| low <= high), || {
        "the box does not fit the network, or a range ends before it starts".into()
    })?;
    let wanted = names(question, "outputs")?;
    ensure(!wanted.is_empty(), || "nothing is asked for".into())?;
    let place = |name: &String| net.to.iter().position(|n| n == name).ok_or_else(|| Rejected(format!("there is no output `{name}`")));
    let places = wanted.iter().map(place).collect::<Checked<Vec<usize>>>()?;
    let mut claims = 0;

    // How far every unit of the given network can go.
    only(body, &["bounds", "layers", "outputs"])?;
    let bounds = net.bounds(&domain);
    let said = list(body, "bounds")?;
    ensure(said.len() == bounds.len(), || "there are bounds for another number of layers".into())?;
    for (l, (said, want)) in said.iter().zip(&bounds).enumerate() {
        let said = said.as_array().map(Vec::as_slice).unwrap_or(&[]);
        ensure(said.len() == want.len(), || format!("there are bounds for another number of units in layer {l}"))?;
        for (u, (said, want)) in said.iter().zip(want).enumerate() {
            let (low, high) = pair(said)?;
            let got = (fraction(low)?, fraction(high)?);
            ensure(got == *want, || {
                format!("unit {l}.{u} goes from {} to {}, and the plan says from {} to {}", cut(&want.0), cut(&want.1), cut(&got.0), cut(&got.1))
            })?;
            claims += 1;
        }
    }

    // What the steps say about each unit. No unit can be two things.
    let last = net.layers.len() - 1;
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Is {
        Bent,
        Linear,
        Dead,
        Sliced,
    }
    let mut is: Vec<Vec<Is>> = net.layers.iter().map(|l| vec![Is::Bent; l.0.len()]).collect();
    is[last].iter_mut().for_each(|u| *u = Is::Linear); // it has no `max(0, x)`
    let mut joined: BTreeMap<usize, &Step> = BTreeMap::new();
    let mut met: BTreeSet<(&str, usize)> = BTreeSet::new();
    for step in steps {
        ensure(step.within.is_empty() && step.nodes.is_empty() && step.wires.is_empty(), || "a step about a network names a node or a wire".into())?;
        ensure(step.units.iter().all(|&(l, u)| l <= last && u < is[l].len()), || format!("a step `{}` names a unit that does not exist", step.rule))?;
        if step.rule == "fuse" {
            step.saves_nothing_said()?;
            let [("no_bend", p)] = step.premises[..] else { return no("a step `fuse` needs one reason `no_bend`") };
            only(p, &["layer"])?;
            let l = index(&p["layer"])?;
            ensure(l < last, || format!("there is no layer after {l} to join it with"))?;
            ensure(joined.insert(l, step).is_none(), || format!("layer {l} is joined twice"))?;
            continue;
        }
        let l = step.units[0].0;
        ensure(step.units.iter().all(|u| u.0 == l), || format!("a step `{}` is about two layers", step.rule))?;
        ensure(met.insert((step.rule, l)), || format!("two steps `{}` are about layer {l}", step.rule))?;
        let now = match step.rule {
            "slice_outputs" => Is::Sliced,
            "drop_dead" => Is::Dead,
            "keep_linear" => Is::Linear,
            other => return no(format!("the rule `{other}` is not for a network")),
        };
        ensure(now == Is::Sliced || l < last, || format!("`{}` is about the last layer, which has no max(0, x)", step.rule))?;
        ensure(step.premises.len() == step.units.len(), || format!("a step `{}` needs one reason for each unit", step.rule))?;
        for (&(_, u), (reason, p)) in step.units.iter().zip(&step.premises) {
            ensure(is[l][u] == if l == last { Is::Linear } else { Is::Bent }, || format!("two steps are about unit {l}.{u}"))?;
            let (want, bound) = match now {
                Is::Sliced => ("no_path", None),
                Is::Dead => ("at_most_zero", Some(("upper", &bounds[l][u].1))),
                _ => ("at_least_zero", Some(("lower", &bounds[l][u].0))),
            };
            ensure(*reason == want, || format!("a step `{}` gives the reason `{reason}`", step.rule))?;
            only(p, &[&["layer", "unit"][..], &bound.iter().map(|b| b.0).collect::<Vec<_>>()].concat())?;
            ensure((index(&p["layer"])?, index(&p["unit"])?) == (l, u), || format!("the reason for unit {l}.{u} is about another unit"))?;
            if let Some((name, bound)) = bound {
                ensure(fraction(&p[name])? == *bound, || format!("`{name}` of unit {l}.{u} is {}", cut(bound)))?;
                let holds = if now == Is::Dead { *bound <= rat_zero() } else { *bound >= rat_zero() };
                ensure(holds, || format!("unit {l}.{u} can go to {}, so `{}` cannot be used", cut(bound), step.rule))?;
            }
            is[l][u] = now;
            claims += 1;
        }
        if now == Is::Linear {
            ensure(step.saves.is_none(), || "what `keep_linear` saves cannot be told from one step".into())?;
        } else {
            let into: usize = step.units.iter().map(|&(l, u)| net.layers[l].0[u].iter().filter(|w| **w != rat_zero()).count()).sum();
            ensure(step.saves == Some(into.into()), || format!("`{}` in layer {l} leaves out {into} weights that are not 0", step.rule))?;
        }
    }

    // From the last layer back: nothing that is kept may use what has no path. What is dead is 0
    // on the whole box, and `max(0, x)` is x where x is never below 0, so then all is the same.
    let kept: Vec<Vec<usize>> = is.iter().map(|l| (0..l.len()).filter(|&u| matches!(l[u], Is::Bent | Is::Linear)).collect()).collect();
    for l in (0..=last).rev() {
        for u in (0..is[l].len()).filter(|&u| is[l][u] == Is::Sliced) {
            if l == last {
                ensure(!places.contains(&u), || format!("output `{}` is left out, but it is asked for", net.to[u]))?;
            } else {
                let by = kept[l + 1].iter().find(|&&v| net.layers[l + 1].0[v][u] != rat_zero());
                ensure(by.is_none(), || format!("unit {l}.{u} is left out, but unit {}.{} uses it", l + 1, by.unwrap_or(&0)))?;
            }
            claims += 1;
        }
    }
    for (&l, step) in &joined {
        let bent = kept[l].iter().find(|&&u| is[l][u] == Is::Bent);
        ensure(bent.is_none(), || format!("layer {l} is joined to the next, but unit {l}.{} still has its max(0, x)", bent.unwrap_or(&0)))?;
        ensure(step.units.iter().copied().eq(kept[l].iter().map(|&u| (l, u))), || {
            format!("the units of layer {l} that are joined are {:?}", kept[l])
        })?;
        claims += 1;
    }

    // Put the smaller network together again. It must be the same.
    let mut want: Vec<Small> = vec![];
    for (l, (weights, plus)) in net.layers.iter().enumerate() {
        let from: Vec<usize> = if l == 0 { (0..net.from.len()).collect() } else { kept[l - 1].clone() };
        let mut next = Small {
            covers: (l, l),
            weights: kept[l].iter().map(|&u| from.iter().map(|&v| weights[u][v].clone()).collect()).collect(),
            plus: kept[l].iter().map(|&u| plus[u].clone()).collect(),
            bend: kept[l].iter().map(|&u| is[l][u] == Is::Bent).collect(),
            units: kept[l].clone(),
        };
        if l > 0 && joined.contains_key(&(l - 1)) {
            // W (V x + c) + b = (W V) x + (W c + b)
            let first = want.pop().expect("there is a layer before");
            let inputs = if first.covers.0 == 0 { net.from.len() } else { kept[first.covers.0 - 1].len() };
            let times = |row: &[Rational], column: &dyn Fn(usize) -> Rational| row.iter().enumerate().map(|(k, w)| w * column(k)).sum::<Rational>();
            next.plus = next.weights.iter().zip(&next.plus).map(|(row, b)| times(row, &|k| first.plus[k].clone()) + b).collect();
            next.weights = next.weights.iter().map(|row| (0..inputs).map(|x| times(row, &|k| first.weights[k][x].clone())).collect()).collect();
            next.covers.0 = first.covers.0;
        }
        want.push(next);
    }

    // What was not done was really not done.
    for v in list(plan, "declined")? {
        let other = Step::read(v, false)?;
        ensure(other.within.is_empty() && other.nodes.is_empty(), || "a rule not used on a network names a node".into())?;
        for &(l, u) in &other.units {
            let Some(what) = is.get(l).and_then(|l| l.get(u)) else { return no(format!("there is no unit {l}.{u}")) };
            let so = match other.rule {
                "slice_outputs" => *what != Is::Sliced,
                "drop_dead" => *what != Is::Dead,
                "keep_linear" => l < last && *what == Is::Bent,
                "fuse" => !joined.contains_key(&l),
                _ => false,
            };
            ensure(so, || format!("`{}` is said not to be used on unit {l}.{u}, which is not so", other.rule))?;
            claims += 1;
        }
    }
    Ok(Smaller { domain, wanted, places, bounds, layers: want, claims })
}

fn network(net: &Net, steps: &[Step], proof: &Value) -> Checked<usize> {
    let plan = &proof["plan"];
    let body = tagged(&plan["body"])?.1;
    let Smaller { domain, wanted, places, bounds, layers: want, mut claims } = network_plan(net, steps, proof)?;
    let got = list(body, "layers")?.iter().map(Small::read).collect::<Checked<Vec<_>>>()?;
    ensure(got.len() == want.len(), || format!("the smaller network has {} layers, and should have {}", got.len(), want.len()))?;
    for (k, (got, want)) in got.iter().zip(&want).enumerate() {
        ensure(got.covers == want.covers, || {
            format!("layer {k} of the smaller network stands for {:?}, and should for {:?}", got.covers, want.covers)
        })?;
        ensure(got.units == want.units, || format!("layer {k} of the smaller network has other units than the steps say"))?;
        ensure(got.bend == want.bend, || format!("layer {k} of the smaller network has another choice of units with max(0, x)"))?;
        ensure(got.weights == want.weights, || format!("layer {k} of the smaller network has another weight"))?;
        ensure(got.plus == want.plus, || format!("layer {k} of the smaller network has another `plus`"))?;
        claims += got.units.len() * 2 + got.weights.iter().map(Vec::len).sum::<usize>();
    }
    let outputs = list(body, "outputs")?;
    ensure(outputs.len() == wanted.len(), || "the plan has another number of outputs".into())?;
    for ((said, name), place) in outputs.iter().zip(&wanted).zip(&places) {
        let (a, b) = pair(said)?;
        ensure(word(a)? == name && index(b)? == *place, || {
            format!("output `{name}` is unit {place} of the last layer, and not what the plan says: {said}")
        })?;
        claims += 1;
    }

    let (kind, answer) = tagged(&proof["answer"])?;
    ensure(kind == "points", || "the answer of a network is a list of points".into())?;
    only(answer, &["outputs", "points", "values"])?;
    ensure(names(answer, "outputs")? == wanted, || "the answer has other outputs, or in another order".into())?;
    let (points, values) = (rows(answer, "points")?, rows(answer, "values")?);
    ensure(points.len() == values.len(), || "there is not one answer for each point".into())?;

    let costs = network_costs(net, &bounds, &want);
    claims += costs.are(&plan["estimate"], "estimate")?;
    let last = net.layers.len() - 1;
    let given = |l: usize| {
        let (weights, plus) = net.layers[l].clone();
        Small { covers: (l, l), units: (0..plus.len()).collect(), weights, plus, bend: vec![] }
    };
    claims += network_costs(net, &bounds, &(0..=last).map(given).collect::<Vec<_>>()).are(&plan["no_rules"], "no_rules")?;
    claims += costs.allow(&plan["observed"], points.len(), false)?;

    for (x, got) in points.iter().zip(&values) {
        let inside = x.len() == domain.len() && x.iter().zip(&domain).all(|(x, (low, high))| low <= x && x <= high);
        ensure(inside, || "a point is outside the box".into())?;
        let all = net.at(x);
        ensure(got.iter().eq(places.iter().map(|&u| &all[u])), || "the answer at a point is not what the given network gives".into())?;
        claims += places.len();
    }
    Ok(claims)
}
