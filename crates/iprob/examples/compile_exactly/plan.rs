//! What is asked, what a plan says, and what it costs. Finite computations and networks share
//! all of this. Only [`Body`], what a plan does, is different for the two.
//!
//! Everything here can be written as JSON. Fractions are text, such as `"1/3"`, and so are sizes,
//! as they can be longer than any machine number. No type here uses `flatten`, `untagged` or
//! `tag`, because numbers inside those cannot be read back with this build of `serde_json`.

use crate::expr::Expr;
use crate::{finite, neural};
use iprob::{Error, Network, Rational};
use num_bigint::BigUint;
use num_integer::Integer;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fmt;

/// The first field of every proof. Change it when a format changes.
pub const FORMAT: &str = "compile_exactly/1";

// ------------------------------------------------------------------ numbers as text

/// A fraction that is written as text, such as `"1/3"` or `"2"`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Q(pub Rational);

/// How many there are of something. A product of many small sizes does not fit in a `usize`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Size(pub BigUint);

impl Size {
    pub fn of(n: usize) -> Self {
        Self(n.into())
    }

    /// The product, however large it gets.
    pub fn product(sizes: impl IntoIterator<Item = usize>) -> Self {
        Self(sizes.into_iter().fold(BigUint::from(1u8), |n, k| n * k))
    }

    /// The number, if a `usize` can hold it.
    pub fn small(&self) -> Option<usize> {
        usize::try_from(&self.0).ok()
    }
}

/// Long sizes are shown as a power of two, rounded up.
impl fmt::Display for Size {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.bits() {
            0..=40 => write!(f, "{}", self.0),
            bits => write!(f, "up to 2^{bits}"),
        }
    }
}

macro_rules! as_text {
    ($type:ident) => {
        impl Serialize for $type {
            fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
                s.collect_str(&self.0)
            }
        }
        impl<'de> Deserialize<'de> for $type {
            fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
                let text = String::deserialize(d)?;
                text.parse().map(Self).map_err(|_| serde::de::Error::custom(format!("`{text}` is not a number")))
            }
        }
    };
}
as_text!(Q);
as_text!(Size);

pub fn q(rows: &[Vec<Rational>]) -> Vec<Vec<Q>> {
    rows.iter().map(|row| row.iter().cloned().map(Q).collect()).collect()
}

pub fn plain(rows: &[Vec<Q>]) -> Vec<Vec<Rational>> {
    rows.iter().map(|row| row.iter().map(|x| x.0.clone()).collect()).collect()
}

// ------------------------------------------------------------------ saying no

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Code {
    /// The model or the question makes no sense.
    Malformed,
    /// There is no output of that name.
    UnknownOutput,
    /// It would need a table over the limit.
    TooLarge,
    /// It would take more steps than the limit.
    TooLong,
    /// It makes sense, but this path cannot do it.
    Unsupported,
    /// A plan for a box was given a point outside it.
    OutsideBox,
}

/// Why something was not done. Nothing large has been allocated when this is returned.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    pub code: Code,
    pub why: String,
}

pub type Outcome<T> = std::result::Result<T, Refusal>;

pub fn refuse<T>(code: Code, why: impl Into<String>) -> Outcome<T> {
    Err(Refusal { code, why: why.into() })
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let code = json!(self.code);
        write!(f, "{}: {}", code.as_str().unwrap_or("refused").replace('_', " "), self.why)
    }
}

impl std::error::Error for Refusal {}

impl From<Error> for Refusal {
    fn from(why: Error) -> Self {
        Self { code: Code::Malformed, why: why.to_string() }
    }
}

impl From<serde_json::Error> for Refusal {
    fn from(why: serde_json::Error) -> Self {
        Self { code: Code::Malformed, why: why.to_string() }
    }
}

impl From<std::io::Error> for Refusal {
    fn from(why: std::io::Error) -> Self {
        Self { code: Code::Unsupported, why: why.to_string() }
    }
}

/// What a single question may use.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// Numbers in one table. The library has the same limit for an arrow.
    pub entries: usize,
    /// Memory for the numbers that are held at the same time.
    pub bytes: usize,
    /// Additions and multiplications of fractions, and steps of a `repeat`. This is a guess at
    /// the time, made before anything runs. Whoever starts a run has to stop it when it is late.
    pub operations: usize,
    /// The length of the top and of the bottom of a fraction. A few operations on very long
    /// fractions can take longer than many on short ones.
    pub bits: usize,
}

/// A small fraction takes 64 bytes, and two allocations of at least 32. A long one takes a
/// quarter of a byte more for each of its [`Estimate::bits`], as it has a top and a bottom.
pub const BYTES_PER_ENTRY: usize = 128;

impl Default for Limits {
    /// 512 MiB, and about a minute if an operation takes 0.3 microseconds.
    fn default() -> Self {
        Self { entries: iprob::arrow::MAX_ENTRIES, bytes: 512 << 20, operations: 200_000_000, bits: 1 << 18 }
    }
}

impl Limits {
    /// Say no to a cost that is over a limit. Call this before allocating.
    pub fn allow(&self, cost: &Estimate) -> Outcome<()> {
        if cost.largest_table > Size::of(self.entries) {
            return refuse(Code::TooLarge, format!("this needs a table of {} numbers; the limit is {}", cost.largest_table, self.entries));
        }
        if cost.bits > Size::of(self.bits) {
            return refuse(Code::TooLong, format!("this can give fractions of {} bits; the limit is {}", cost.bits, self.bits));
        }
        let bytes = Size(&cost.peak_entries.0 * (&cost.bits.0 / 4u8 + BYTES_PER_ENTRY));
        if bytes > Size::of(self.bytes) {
            return refuse(Code::TooLarge, format!("this can hold {} numbers at once, in {bytes} bytes; the limit is {}", cost.peak_entries, self.bytes));
        }
        let operations = Size(&cost.additions.0 + &cost.multiplications.0 + &cost.compositions.0);
        if operations > Size::of(self.operations) {
            return refuse(Code::TooLong, format!("this takes {operations} operations; the limit is {}", self.operations));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ the question

/// Where the answer has to hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    /// Every point of the inputs of a finite model.
    All,
    /// The inputs of a network, each from the first number to the second, both included. The
    /// two can be equal. A network is always asked about a box, and never about [`Domain::All`].
    Box(Vec<(Q, Q)>),
}

/// Which outputs are wanted, by name and in this order, and where.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Question {
    pub outputs: Vec<String>,
    pub domain: Domain,
}

impl Question {
    /// A question about a finite model.
    pub fn about(outputs: &[&str]) -> Self {
        Self { outputs: outputs.iter().map(|o| o.to_string()).collect(), domain: Domain::All }
    }

    /// A question about a network on a box.
    pub fn within(outputs: &[&str], ranges: &[(Rational, Rational)]) -> Self {
        let ranges = ranges.iter().map(|(low, high)| (Q(low.clone()), Q(high.clone()))).collect();
        Self { domain: Domain::Box(ranges), ..Self::about(outputs) }
    }

    /// Where the wanted outputs are among these names.
    pub fn places(&self, names: &[String]) -> Outcome<Vec<usize>> {
        if self.outputs.is_empty() || self.outputs.iter().collect::<BTreeSet<_>>().len() != self.outputs.len() {
            return refuse(Code::Malformed, "ask for at least one output, and for each only once");
        }
        let place = |want: &String| match names.iter().position(|n| n == want) {
            Some(k) => Ok(k),
            None => refuse(Code::UnknownOutput, format!("there is no output `{want}`")),
        };
        self.outputs.iter().map(place).collect()
    }
}

// ------------------------------------------------------------------ the model

/// The lowest and the highest value of an input.
pub type Range = (Rational, Rational);

/// A [`Network`] with the names of its inputs and outputs, which the library does not give back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Net {
    pub from: Vec<String>,
    pub to: Vec<String>,
    pub network: Network,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerText {
    weights: Vec<Vec<Q>>,
    plus: Vec<Q>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NetText {
    from: Vec<String>,
    to: Vec<String>,
    layers: Vec<LayerText>,
}

impl Net {
    pub fn new(from: &[&str], to: &[&str], layers: &[iprob::Layer]) -> Outcome<Self> {
        let own = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        for names in [from, to] {
            if names.iter().collect::<BTreeSet<_>>().len() != names.len() {
                return refuse(Code::Malformed, "a network needs distinct names");
            }
        }
        Ok(Self { from: own(from), to: own(to), network: Network::new(from, to, layers)? })
    }

    /// Check a question about this network. Gives the place of each wanted output among the
    /// units of the last layer, and the range of each input.
    pub fn places(&self, question: &Question) -> Outcome<(Vec<usize>, Vec<Range>)> {
        let Domain::Box(ranges) = &question.domain else {
            return refuse(Code::Malformed, "a network is asked about a box, with a range for each input");
        };
        if ranges.len() != self.from.len() {
            return refuse(Code::Malformed, format!("the box has {} ranges, and the network {} inputs", ranges.len(), self.from.len()));
        }
        if let Some(k) = ranges.iter().position(|(low, high)| low > high) {
            return refuse(Code::Malformed, format!("the range of `{}` ends before it starts", self.from[k]));
        }
        Ok((question.places(&self.to)?, ranges.iter().map(|(low, high)| (low.0.clone(), high.0.clone())).collect()))
    }

    fn to_json(&self) -> Value {
        let layer = |(weights, plus): &iprob::Layer| LayerText { weights: q(weights), plus: plus.iter().cloned().map(Q).collect() };
        json!(NetText { from: self.from.clone(), to: self.to.clone(), layers: self.network.layers().iter().map(layer).collect() })
    }

    fn from_json(value: &Value) -> Outcome<Self> {
        let text = NetText::deserialize(value)?;
        let layers: Vec<_> = text.layers.iter().map(|l| (plain(&l.weights), l.plus.iter().map(|x| x.0.clone()).collect())).collect();
        let [from, to] = [&text.from, &text.to].map(|names| names.iter().map(String::as_str).collect::<Vec<_>>());
        Self::new(&from, &to, &layers)
    }
}

/// What a question is about. The planner gets this and the question, and nothing else.
#[derive(Debug, Clone, PartialEq)]
pub enum Model {
    Finite(Expr),
    Network(Net),
}

impl Model {
    /// `{"finite": ...}` or `{"network": ...}`.
    pub fn to_json(&self) -> Value {
        match self {
            Model::Finite(expr) => json!({ "finite": expr.to_json() }),
            Model::Network(net) => json!({ "network": net.to_json() }),
        }
    }

    /// Reads and checks all of it, also the parts that no question needs.
    pub fn from_json(value: &Value) -> Outcome<Self> {
        match value.as_object().map(|o| o.iter().collect::<Vec<_>>()).as_deref() {
            Some([(kind, inner)]) if *kind == "finite" => Ok(Model::Finite(Expr::from_json(inner)?)),
            Some([(kind, inner)]) if *kind == "network" => Ok(Model::Network(Net::from_json(inner)?)),
            _ => refuse(Code::Malformed, "a model is `finite` or `network`"),
        }
    }
}

// ------------------------------------------------------------------ rules

/// The rewrites. Each can be switched off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    /// Leave out a table whose outcomes nobody uses. Its rows add to 1. This goes by the wiring
    /// only: a table that is wired in stays, even if its numbers make no difference.
    DropUnused,
    /// Add up a wire as soon as every table that has it is there.
    SumEarly,
    /// Work out many equal steps by squaring.
    Square,
    /// Leave out a unit that no wanted output depends on.
    SliceOutputs,
    /// Leave out a unit that is never above 0 on the box.
    DropDead,
    /// Leave out the `max(0, x)` of a unit that is never below 0 on the box.
    KeepLinear,
    /// Make one layer of two, if there is no `max(0, x)` between them.
    Fuse,
}

impl Rule {
    pub const ALL: [Rule; 7] =
        [Rule::DropUnused, Rule::SumEarly, Rule::Square, Rule::SliceOutputs, Rule::DropDead, Rule::KeepLinear, Rule::Fuse];

    /// Why the answer stays the same, for a reader. The premises are what is checked.
    pub fn because(&self) -> &'static str {
        match self {
            Rule::DropUnused => "nothing that is kept reads them, and their rows add to 1",
            Rule::SumEarly => "no table that comes later has them",
            Rule::Square => "every step is the same",
            Rule::SliceOutputs => "nobody asked for them, and what is kept has weight 0 for them",
            Rule::DropDead => "max(0, x) is 0 for them on the whole box",
            Rule::KeepLinear => "max(0, x) is x for them on the whole box",
            Rule::Fuse => "no max(0, x) is left between this layer and the next",
        }
    }
}

/// The rules that may be used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rules(pub BTreeSet<Rule>);

impl Rules {
    pub fn all() -> Self {
        Self(Rule::ALL.into())
    }

    pub fn none() -> Self {
        Self(BTreeSet::new())
    }

    pub fn without(mut self, rule: Rule) -> Self {
        self.0.remove(&rule);
        self
    }

    pub fn has(&self, rule: Rule) -> bool {
        self.0.contains(&rule)
    }
}

/// What has to be true for a rule. Each can be checked from the model and the plan alone.
///
/// Nodes and wires are numbered as [`crate::expr::Flat`] says. Layers and units have their places
/// in the network as it was given, from 0. Tables are numbered by their place in
/// [`FiniteBody::make`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Premise {
    /// Every row of this node adds to 1.
    Normalized { node: usize },
    /// No wanted output is this wire, and no node that is kept reads it.
    Unused { wire: usize },
    /// The wire is no input and no wanted output. The table that adds it up is made from tables
    /// of which exactly these have it, and no other table that is unused or made later has it.
    /// For a wire in the `sum` of a [`Make::Repeat`] this is its `onto`, and nothing else.
    LastUse { wire: usize, tables: Vec<usize> },
    /// The node does the same step `times` times, with nothing that varies. `times` is that of
    /// the model.
    SameEveryTime { node: usize, times: u64 },
    /// Before `max(0, x)` the unit is at most `upper` on the box, and that is at most 0. This
    /// and the next are never about the last layer, which has no `max(0, x)`.
    AtMostZero { layer: usize, unit: usize, upper: Q },
    /// Before `max(0, x)` the unit is at least `lower` on the box, and that is at least 0.
    AtLeastZero { layer: usize, unit: usize, lower: Q },
    /// Every kept unit of the next layer has weight exactly 0 for this one, or it is a unit of
    /// the last layer that nobody asked for.
    NoPath { layer: usize, unit: usize },
    /// No kept unit of this layer still has its `max(0, x)`. It is joined to the layer after it.
    NoBend { layer: usize },
}

/// One use of a rule. A step is never empty: it is about at least one node, wire or unit. The
/// only exception is a `fuse` over a layer of which no unit is kept.
///
/// - `drop_unused`: one step for each level. `nodes` are all that are left out, and `wires` all
///   that they make. The premises are `normalized` for each node, then `unused` for each wire.
/// - `sum_early`: one step for each wire that is added up before the last table.
/// - `square`: one step for each node with [`Method::Square`], with `same_every_time`.
/// - `slice_outputs`, `drop_dead`, `keep_linear`: one step for each layer, with one premise for
///   each unit.
/// - `fuse`: one step for each layer that is joined to the one after it, with `no_bend`. `units`
///   are the units of that layer that were kept until then. Three layers in one are two steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub rule: Rule,
    /// The `repeat` nodes this is inside of, outermost first. Empty for the model itself.
    pub within: Vec<usize>,
    /// The nodes it is about, in a finite model.
    pub nodes: Vec<usize>,
    /// The wires it is about, in a finite model.
    pub wires: Vec<usize>,
    /// The units it is about, in a network, as layer and place.
    pub units: Vec<(usize, usize)>,
    pub premises: Vec<Premise>,
    /// Multiplications saved, if they can be told from this step alone. For `square`: those of
    /// one by one less those of squaring, by the formulas at [`Make::Repeat`]. For
    /// `slice_outputs` and `drop_dead`: the weights into these units that are not 0. `null` for
    /// all others. What a rule saves in the end is measured by switching it off.
    pub saves: Option<Size>,
}

/// A rule that was looked at and not used. The model stays as it is there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declined {
    pub rule: Rule,
    pub within: Vec<usize>,
    pub nodes: Vec<usize>,
    pub units: Vec<(usize, usize)>,
    /// For a reader. The checker does not check the reason.
    pub why: String,
}

// ------------------------------------------------------------------ what a plan does

/// How to do many equal steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    OneByOne,
    Square,
}

/// One table, made from the model or from earlier tables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Make {
    /// The table of a node, over the wires it reads and then those it makes. A wire that it
    /// reads twice is listed once, and the table is read where both places agree.
    Node { node: usize, over: Vec<usize> },
    /// The table of a `repeat` node, over the wires it reads and then those it makes. `body` is
    /// one step: a plan for all outputs of the repeated part, with the numbers of that part.
    /// `body.inputs` can leave out an input that a step does not depend on.
    ///
    /// With `onto`, this is the product of that table and the table of the steps, with the wires
    /// in `sum` added up. So a distribution can be carried along, and the table of all the steps
    /// is never made.
    ///
    /// - `onto` counts as the one use of that table. It must have every wire in `sum`, and none
    ///   that the node makes.
    /// - Every wire in `sum` is one that the node reads, and needs a step `sum_early`. So `sum`
    ///   is empty if that rule is off. A wire that is read and not in `sum` stays: it is where
    ///   the steps started. Other wires of `onto` stay too, until a later `Combine`.
    /// - `over` is, in this order and each once: the wires of `onto`, those the node reads,
    ///   those it makes; without `sum`.
    /// - 0 steps give each made wire the value of the wire that is read at the same place, even
    ///   if `body` ignores that input. `body` is then not run, but it is there and must be right.
    /// - The body is run once, to get the table of one step. `method` is `one_by_one` for 0 or 1
    ///   steps.
    ///
    /// What it costs, with `n` steps, `s` points of the state, `k` points of the wires of `over`
    /// that the node does not make, and `c`, the length of `n` in bits plus its ones, less 2:
    ///
    /// | | compositions | multiplications | held on top, after the body |
    /// |---|---|---|---|
    /// | one by one | n - 1 | (n - 1) k s s | s s + 2 k s |
    /// | one by one, `onto` | n | n k s s | s s + 2 k s |
    /// | square | c | c s s s | 3 s s + k s |
    /// | square, `onto` | c + 1 | c s s s + k s s | 3 s s + k s |
    ///
    /// Additions are the same with `s - 1` for the last `s`. The body comes on top. 0 steps cost
    /// nothing and hold `k s`. No power above the `n`th may be worked out.
    Repeat { node: usize, method: Method, body: FiniteBody, onto: Option<usize>, sum: Vec<usize>, over: Vec<usize> },
    /// The product of these tables, with the wires in `sum` added up. No tables give a 1. The
    /// wires in `over` can be in any order.
    Combine { tables: Vec<usize>, sum: Vec<usize>, over: Vec<usize> },
}

impl Make {
    pub fn over(&self) -> &[usize] {
        match self {
            Make::Node { over, .. } | Make::Repeat { over, .. } | Make::Combine { over, .. } => over,
        }
    }
}

/// A finite computation. Every table but the last is used exactly once. The last is always a
/// `Combine`, and holds the answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FiniteBody {
    pub make: Vec<Make>,
    /// The inputs of the model that the answer depends on.
    pub inputs: Vec<usize>,
    /// The wanted outputs, in the order asked for. Two names can have the same wire: then they
    /// are the same draw.
    pub outputs: Vec<(String, usize)>,
}

/// One layer of a smaller network. It can have no units. Then the next one only has its `plus`.
///
/// Every unit of a hidden layer is exactly one of these, and the first that holds is used:
/// left out as no path leads to a wanted output, left out as it is never above 0, kept without
/// `max(0, x)`, or kept with it. Go from the last layer back, so that it is known which units of
/// the next layer are kept. A rule that is off is passed over.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetLayer {
    /// The first and last layer of the given network that this one stands for.
    pub covers: (usize, usize),
    /// Which units of layer `covers.1` these are, going up. Together `covers` go through all
    /// layers in order, without gaps.
    pub units: Vec<usize>,
    /// One row for each unit, with one weight for each unit of the layer before. The first
    /// layer has a weight for every input.
    pub weights: Vec<Vec<Q>>,
    pub plus: Vec<Q>,
    /// Which units still need `max(0, x)`. None in the last layer.
    pub bend: Vec<bool>,
}

/// A network that is the same as the given one on the box of the question.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetBody {
    /// For each layer and unit of the given network, how low and how high it can get on the
    /// box before `max(0, x)`, by going through the signs of the weights. Also for the units
    /// that are left out, and for the last layer.
    pub bounds: Vec<Vec<(Q, Q)>>,
    pub layers: Vec<NetLayer>,
    /// The wanted outputs, in the order asked for, and which unit of the last layer of the given
    /// network each is. This is one of the `units` of the last layer above, and not its place
    /// among them.
    pub outputs: Vec<(String, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Body {
    Finite(FiniteBody),
    Network(NetBody),
}

/// How to answer one question about one model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// The wanted outputs, and where the plan holds.
    pub question: Question,
    /// What the planner was allowed to use.
    pub rules: Rules,
    pub steps: Vec<Step>,
    pub declined: Vec<Declined>,
    pub body: Body,
    /// The estimate for a plan with all rules off. For a finite model this is one product over
    /// all wires at once, which no path here would do. It is not a baseline, and nothing may be
    /// called faster because of it. For a network it is the network as given.
    pub no_rules: Estimate,
    pub estimate: Estimate,
    /// What was counted when it ran, if it ran.
    pub observed: Option<Counts>,
}

// ------------------------------------------------------------------ costs

/// Worked out before anything runs, from the shapes and, for `bits`, from the tables. All are
/// upper limits. The checker works them out again, so this is how they are defined.
///
/// Finite: go through `make` in order. A [`Make::Combine`] of `t` tables, with `e` points in
/// `over` and `a` in `sum`, takes `e a (t - 1)` multiplications, none if `t` is 0, and
/// `e (a - 1)` additions. Its `e` numbers are held from its start until the table that uses it
/// is done. A [`Make::Repeat`] says there what it takes. A [`Make::Node`] is one of `nodes`; a
/// `repeat` has those of its body, if it is run.
///
/// Network: for one point. A unit whose row has `w` weights that are not 0 takes `w`
/// multiplications, and `w - 1` additions, or `w` if its `plus` is not 0. The numbers of a layer
/// are a table, held until the next layer is done. The inputs are not.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Estimate {
    /// Numbers in the tables of the whole model, or its weights and shifts, needed or not.
    pub model_entries: Size,
    /// Tables of the model that are read, or units that are worked out.
    pub nodes: Size,
    /// The largest table that is made. The tables of the model do not count.
    pub largest_table: Size,
    /// The most numbers in such tables at the same time.
    pub peak_entries: Size,
    pub additions: Size,
    pub multiplications: Size,
    /// How often one step is put after another to do a `repeat`.
    pub compositions: Size,
    /// No top or bottom of a fraction that is worked out is longer than this.
    ///
    /// Finite: the most of any table that is made. A table of the model has the bits of the
    /// smallest common denominator of its numbers. A product has the sum of the bits of its
    /// tables, and `log2` of the points in `sum`, rounded up; at least 1. A `repeat` has `n`
    /// times those of its body, at least 1. With `onto`, those of `onto` come on top, and if
    /// there are steps also `log2` of the points of the state, rounded up.
    ///
    /// Network: the longest top or bottom of all `bounds`, `weights` and `plus` of the plan. How
    /// long the fractions of a run get also depends on the point, so this is no limit for them.
    pub bits: Size,
}

/// The length in bits of the smallest common denominator of a table.
pub fn common_bits<'a>(numbers: impl IntoIterator<Item = &'a Rational>) -> u64 {
    let mut common = num_bigint::BigInt::from(1);
    for v in numbers {
        // most tables have few denominators, and this is much faster than dividing
        if *v.denom() != common && !common.is_multiple_of(v.denom()) {
            common = common.lcm(v.denom());
        }
    }
    common.bits()
}

/// `log2` of a size, rounded up.
pub fn log2_up(size: &Size) -> u64 {
    if size.0 <= BigUint::from(1u8) { 0 } else { (&size.0 - 1u8).bits() }
}

impl Default for Estimate {
    fn default() -> Self {
        let none = || Size::of(0);
        Self { model_entries: none(), nodes: none(), largest_table: none(), peak_entries: none(), additions: none(), multiplications: none(), compositions: none(), bits: none() }
    }
}

/// The same, but counted while running. `held` is only for working out the peak. In a proof
/// about a network, the operations and nodes are those of all points together.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub nodes: u64,
    pub largest_table: u64,
    pub peak_entries: u64,
    pub additions: u64,
    pub multiplications: u64,
    pub compositions: u64,
    /// The longest top and bottom of any fraction that was worked out, in bits.
    pub numerator_bits: u64,
    pub denominator_bits: u64,
    pub held: u64,
}

/// What a run reports. Give `&mut ()` to a run that is timed, which costs nothing, and
/// `&mut Counts` to one that is counted. An operation counts if it is carried out on two
/// fractions, also when one of them is 0 or 1. One that the code skips does not count.
pub trait Meter {
    fn add(&mut self, result: &Rational);
    fn multiply(&mut self, result: &Rational);
    /// A table of the model was read, or a unit worked out.
    fn node(&mut self);
    /// A table was made.
    fn hold(&mut self, entries: usize);
    /// A table is gone.
    fn release(&mut self, entries: usize);
    fn compose(&mut self);
}

impl Meter for () {
    fn add(&mut self, _: &Rational) {}
    fn multiply(&mut self, _: &Rational) {}
    fn node(&mut self) {}
    fn hold(&mut self, _: usize) {}
    fn release(&mut self, _: usize) {}
    fn compose(&mut self) {}
}

impl Counts {
    fn seen(&mut self, x: &Rational) {
        self.numerator_bits = self.numerator_bits.max(x.numer().bits());
        self.denominator_bits = self.denominator_bits.max(x.denom().bits());
    }
}

impl Meter for Counts {
    fn add(&mut self, result: &Rational) {
        self.additions += 1;
        self.seen(result);
    }
    fn multiply(&mut self, result: &Rational) {
        self.multiplications += 1;
        self.seen(result);
    }
    fn node(&mut self) {
        self.nodes += 1;
    }
    fn hold(&mut self, entries: usize) {
        self.held += entries as u64;
        self.largest_table = self.largest_table.max(entries as u64);
        self.peak_entries = self.peak_entries.max(self.held);
    }
    fn release(&mut self, entries: usize) {
        self.held -= entries as u64;
    }
    fn compose(&mut self) {
        self.compositions += 1;
    }
}

// ------------------------------------------------------------------ answers

/// A wire as text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Named {
    pub name: String,
    pub labels: Vec<String>,
}

/// An exact answer, with the names of what it is about.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Answer {
    /// One row for each point of `inputs` and one column for each point of `outputs`, the last
    /// wire varying fastest. The answer is the same for all values of any other input.
    Table { inputs: Vec<Named>, outputs: Vec<Named>, rows: Vec<Vec<Q>> },
    /// What a network gives at some points: `values[k]` for the inputs `points[k]`.
    Points { outputs: Vec<String>, points: Vec<Vec<Q>>, values: Vec<Vec<Q>> },
}

impl Answer {
    /// `None` if both say the same, or else the first difference. An input that only one of
    /// them lists must not matter in that one.
    pub fn differs(&self, other: &Answer) -> Option<String> {
        let (Answer::Table { inputs: a, outputs: names, rows: left }, Answer::Table { inputs: b, outputs: others, rows: right }) = (self, other) else {
            return (self != other).then(|| "the answers at the points differ".into());
        };
        if names != others {
            return Some("the outputs have other names, labels or places".into());
        }
        let mut all: Vec<&Named> = a.iter().collect();
        all.extend(b.iter().filter(|w| !a.contains(w)));
        let sizes: Vec<usize> = all.iter().map(|w| w.labels.len()).collect();
        let row = |wires: &[Named], at: &[usize]| {
            wires.iter().fold(0, |r, w| r * w.labels.len() + at[all.iter().position(|v| *v == w).expect("it is in the list")])
        };
        for k in 0..sizes.iter().product() {
            let at = digits(k, &sizes);
            let (x, y) = (left.get(row(a, &at)), right.get(row(b, &at)));
            if x.is_none() || x != y {
                return Some(format!("the rows for the input {at:?} differ"));
            }
        }
        None
    }
}

/// Which place in each wire the point `k` is. The last varies fastest.
pub fn digits(mut k: usize, sizes: &[usize]) -> Vec<usize> {
    let mut at = vec![0; sizes.len()];
    for (slot, n) in at.iter_mut().zip(sizes).rev() {
        *slot = k % n;
        k /= n;
    }
    at
}

// ------------------------------------------------------------------ all together

/// Plan the question, run the plan, and put everything into one JSON object that can be checked
/// on its own: `format`, `model`, `question`, `plan`, `answer`. The `points` are for a network.
/// A proof that is nested too deep to be read back is refused.
pub fn prove(model: &Model, question: &Question, rules: &Rules, limits: &Limits, points: &[Vec<Rational>]) -> Outcome<Value> {
    let mut counts = Counts::default();
    let (mut plan, answer) = match model {
        Model::Finite(expr) => {
            let (plan, ready) = finite::compile(expr, question, rules, limits)?;
            let answer = ready.run(&mut counts)?;
            (plan, answer)
        }
        Model::Network(net) => {
            let (plan, ready) = neural::compile(net, question, rules, limits)?;
            let values = points.iter().map(|x| ready.run(x, &mut counts)).collect::<Outcome<Vec<_>>>()?;
            (plan, Answer::Points { outputs: question.outputs.clone(), points: q(points), values: q(&values) })
        }
    };
    plan.observed = Some(counts);
    let proof = json!({ "format": FORMAT, "model": model.to_json(), "question": question, "plan": plan, "answer": answer });
    if depth(&proof) > DEEPEST {
        return refuse(Code::Unsupported, format!("a proof nested {} deep cannot be read back; the limit is {DEEPEST}", depth(&proof)));
    }
    Ok(proof)
}

/// `serde_json` reads no more lists and objects inside each other than this.
const DEEPEST: usize = 127;

fn depth(value: &Value) -> usize {
    match value {
        Value::Array(all) => 1 + all.iter().map(depth).max().unwrap_or(0),
        Value::Object(all) => 1 + all.values().map(depth).max().unwrap_or(0),
        _ => 0,
    }
}

impl Plan {
    /// The plan as text. `name` says what a wire is called.
    pub fn describe(&self, name: impl Fn(usize) -> String) -> String {
        let few = |list: Vec<String>| match list.len() {
            0..=6 => list.join(", "),
            n => format!("{}, ... ({n} in all)", list[..4].join(", ")),
        };
        let numbers = |list: &[usize]| few(list.iter().map(|n| n.to_string()).collect());
        let units = |list: &[(usize, usize)]| few(list.iter().map(|(l, u)| format!("{l}.{u}")).collect());
        let mut lines = vec![];
        for s in &self.steps {
            let mut about = vec![];
            if !s.nodes.is_empty() {
                about.push(format!("nodes {}", numbers(&s.nodes)));
            }
            if !s.wires.is_empty() {
                about.push(format!("wires {}", few(s.wires.iter().map(|&w| name(w)).collect())));
            }
            if !s.units.is_empty() {
                about.push(format!("units {}", units(&s.units)));
            }
            lines.push(format!("  used {}: {}: {}", text(&s.rule), about.join(", "), s.rule.because()));
        }
        for d in &self.declined {
            let about = if d.nodes.is_empty() { format!("units {}", units(&d.units)) } else { format!("nodes {}", numbers(&d.nodes)) };
            lines.push(format!("  not used {}: {about}: {}", text(&d.rule), d.why));
        }
        let (a, b) = (&self.no_rules, &self.estimate);
        lines.push(format!("  at most {} multiplications, and {} numbers in a table", b.multiplications, b.largest_table));
        let what = match self.body {
            Body::Finite(_) => "all wires in one product, which nobody would do",
            Body::Network(_) => "the network as given",
        };
        lines.push(format!("  ({what}: {} and {})", a.multiplications, a.largest_table));
        lines.join("\n")
    }
}

/// A value of a type with a name for each value, as that name.
pub fn text(value: &impl Serialize) -> String {
    json!(value).as_str().unwrap_or("?").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{bit, Expr};
    use iprob::rat_int;

    /// Every kind of plan survives being written as text and read again.
    #[test]
    fn all_formats_can_be_read_back() {
        let third = || Q(Rational::new((-1).into(), 3.into()));
        let half = |w: &str| Expr::state(&bit(w), &[Rational::new(1.into(), 2.into()), Rational::new(1.into(), 2.into())]).unwrap();
        let hidden = (vec![vec![rat_int(1), third().0], vec![rat_int(-2), rat_int(0)]], vec![rat_int(0), third().0]);
        let last = (vec![vec![rat_int(1), rat_int(1)]], vec![rat_int(5)]);
        let models = [
            Model::Network(Net::new(&["x", "y"], &["z"], &[hidden, last]).unwrap()),
            Model::Finite(Expr::repeat(Expr::then(vec![Expr::identity(&[bit("s")]).unwrap()]).unwrap(), u64::MAX).unwrap()),
            Model::Finite(half("a")),
        ];
        for model in &models {
            let text = model.to_json().to_string();
            assert_eq!(Model::from_json(&serde_json::from_str(&text).unwrap()).unwrap(), *model, "{text}");
        }
        assert!(Net::new(&["x", "x"], &["z"], &[]).is_err());

        let step = FiniteBody { make: vec![Make::Node { node: 0, over: vec![0, 1] }], inputs: vec![0], outputs: vec![("s".into(), 1)] };
        let finite = FiniteBody {
            make: vec![
                Make::Repeat { node: 1, method: Method::Square, body: step.clone(), onto: Some(0), sum: vec![0], over: vec![1] },
                Make::Repeat { node: 1, method: Method::OneByOne, body: step, onto: None, sum: vec![], over: vec![0, 1] },
                Make::Combine { tables: vec![0], sum: vec![], over: vec![1] },
            ],
            inputs: vec![],
            outputs: vec![("s".into(), 1)],
        };
        let layer = NetLayer { covers: (0, 1), units: vec![0], weights: vec![vec![third(), third()]], plus: vec![third()], bend: vec![false] };
        let network = NetBody { bounds: vec![vec![(third(), third())]], layers: vec![layer], outputs: vec![("z".into(), 0)] };
        let premises = vec![
            Premise::Normalized { node: 1 },
            Premise::Unused { wire: 2 },
            Premise::LastUse { wire: 3, tables: vec![4, 5] },
            Premise::SameEveryTime { node: 1, times: 1_024 },
            Premise::AtMostZero { layer: 0, unit: 1, upper: third() },
            Premise::AtLeastZero { layer: 0, unit: 1, lower: third() },
            Premise::NoPath { layer: 0, unit: 1 },
            Premise::NoBend { layer: 0 },
        ];
        let step = Step { rule: Rule::Fuse, within: vec![7], nodes: vec![1], wires: vec![2], units: vec![(0, 1)], premises, saves: Some(Size::product([2; 1_024])) };
        let declined = Declined { rule: Rule::Square, within: vec![], nodes: vec![1], units: vec![(3, 4)], why: "a reason".into() };
        let question = Question::within(&["z"], &[(third().0, rat_int(1))]);
        for (question, body) in [(Question::about(&["s"]), Body::Finite(finite)), (question, Body::Network(network))] {
            let plan = Plan {
                question,
                rules: Rules::all().without(Rule::Fuse),
                steps: vec![step.clone()],
                declined: vec![declined.clone()],
                body,
                no_rules: Estimate::default(),
                estimate: Estimate { additions: Size::product([10; 400]), ..Estimate::default() },
                observed: Some(Counts { additions: u64::MAX, ..Counts::default() }),
            };
            let text = json!(plan).to_string();
            assert_eq!(serde_json::from_str::<Plan>(&text).unwrap(), plan, "{text}");
        }
    }

    #[test]
    fn a_cost_over_a_limit_is_refused() {
        let limits = Limits::default();
        let cost = |f: fn(&mut Estimate)| {
            let mut e = Estimate::default();
            f(&mut e);
            limits.allow(&e).map_err(|why| why.code)
        };
        assert_eq!(cost(|_| ()), Ok(()));
        assert_eq!(cost(|e| e.largest_table = Size::product([2; 1_024])), Err(Code::TooLarge));
        assert_eq!(cost(|e| e.peak_entries = Size::of(1 << 23)), Err(Code::TooLarge));
        assert_eq!(cost(|e| e.multiplications = Size::product([2; 64])), Err(Code::TooLong));
        assert_eq!(cost(|e| e.compositions = Size::product([2; 64])), Err(Code::TooLong));
        assert_eq!(cost(|e| e.bits = Size::product([2; 32])), Err(Code::TooLong));
        // few enough numbers if they are short, and too many if they are long
        assert_eq!(cost(|e| e.peak_entries = Size::of(1 << 20)), Ok(()));
        assert_eq!(cost(|e| (e.peak_entries, e.bits) = (Size::of(1 << 20), Size::of(1 << 12))), Err(Code::TooLarge));
    }

    #[test]
    fn the_length_of_a_common_denominator() {
        let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
        assert_eq!(common_bits(&[r(1, 2), r(1, 3), r(1, 6)]), 3);
        assert_eq!(common_bits(&[r(1, 1), r(0, 1)]), 1);
        assert_eq!([1, 2, 3, 4, 5].map(|n| log2_up(&Size::of(n))), [0, 1, 2, 2, 3]);
    }

    #[test]
    fn a_box_must_fit_the_network() {
        let layer = (vec![vec![rat_int(1)], vec![rat_int(2)]], vec![rat_int(0), rat_int(0)]);
        let net = Net::new(&["x"], &["y", "z"], &[layer]).unwrap();
        let ask = |ranges: &[(i64, i64)]| {
            let ranges: Vec<_> = ranges.iter().map(|&(a, b)| (rat_int(a), rat_int(b))).collect();
            net.places(&Question::within(&["z", "y"], &ranges)).map(|(places, _)| places).map_err(|why| why.code)
        };
        assert_eq!(ask(&[(0, 1)]), Ok(vec![1, 0]));
        assert_eq!(ask(&[(1, 1)]), Ok(vec![1, 0]));
        assert_eq!(ask(&[(1, 0)]), Err(Code::Malformed));
        assert_eq!(ask(&[]), Err(Code::Malformed));
        assert_eq!(net.places(&Question::about(&["z"])).unwrap_err().code, Code::Malformed);
    }

    /// What can be written can be read, and one level more is refused.
    #[test]
    fn a_proof_that_is_too_deep_is_refused() {
        let nested = |n: usize| (0..n).fold(json!(1), |v, _| json!([v]));
        let back = |n: usize| serde_json::from_str::<Value>(&nested(n).to_string()).is_ok();
        assert!(depth(&nested(DEEPEST)) == DEEPEST && back(DEEPEST) && !back(DEEPEST + 1));
        let half = || vec![Rational::new(1.into(), 2.into()); 2];
        let coins = |n: usize| {
            let coin = |k: usize| Expr::state(&bit(&format!("x{k}")), &half()).unwrap();
            (1..n).fold(coin(0), |all, k| Expr::beside(vec![all, coin(k)]).unwrap())
        };
        let proof = |n| prove(&Model::Finite(coins(n)), &Question::about(&["x0"]), &Rules::all(), &Limits::default(), &[]);
        assert!(serde_json::from_str::<Value>(&proof(50).unwrap().to_string()).is_ok());
        assert_eq!(proof(80).unwrap_err().code, Code::Unsupported);
    }
}
