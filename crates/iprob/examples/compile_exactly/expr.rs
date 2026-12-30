//! A finite computation as it is written down, and the ways to do it as written.
//!
//! An [`Expr`] is put together from tables with named wires. Many wires side by side stay a list,
//! and never become one large [`Space`]. An `Expr` can only be made through functions that check
//! it, so one that exists has no part that does not fit, needed or not.
//!
//! Using a value twice and drawing twice are different things. [`Expr::pick`] with the same wire
//! twice gives one draw two names. Two tables next to each other are two draws, also when the
//! tables are equal and even when they share their memory.
//!
//! No function here looks for a shorter way. [`Expr::eager`] and [`Expr::interpret`] do what is
//! written, and [`Expr::diagram`] hands it to [`Diagram`], which adds up one variable at a time.

use crate::plan::{common_bits, digits, q, refuse, Answer, Code, Domain, Estimate, Limits, Meter, Named, Outcome, Question, Size, Q};
use iprob::{rat_int, rat_one, rat_zero, Arrow, Diagram, Rational, Space};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::sync::Arc;

/// A named wire with the labels it can carry: a [`Space`] with one factor. Two wires fit
/// together if their names, labels and order of labels are the same.
pub type Wire = Space;

pub fn wire(name: &str, labels: &[&str]) -> Outcome<Wire> {
    if name.is_empty() {
        return refuse(Code::Malformed, "a wire needs a name");
    }
    Ok(Space::new(name, labels)?)
}

/// A wire that is `0` or `1`.
pub fn bit(name: &str) -> Wire {
    Space::new(name, &["0", "1"]).expect("two labels")
}

fn named(w: &Wire) -> Named {
    Named { name: w.name(), labels: (0..w.size()).map(|i| w.label(i)).collect() }
}

fn sizes(wires: &[Wire]) -> Vec<usize> {
    wires.iter().map(Space::size).collect()
}

/// How many points there are for all these wires together.
pub fn points(wires: &[Wire]) -> Size {
    Size::product(sizes(wires))
}

/// The product as one space. Only for a few wires, or after a check of the size.
fn together(wires: &[Wire]) -> Space {
    wires.iter().fold(Space::unit(), |s, w| s.times(w))
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Draw all outputs from a table, given all inputs.
    Table(Arc<Arrow>),
    /// One after the other. The outputs of each are the inputs of the next.
    Then(Vec<Expr>),
    /// Next to each other, independently.
    Beside(Vec<Expr>),
    /// Output `k` is input `picks[k]`. This renames, reorders, copies and forgets.
    Pick(Vec<usize>),
    /// The same step many times, each with new draws.
    Repeat(Arc<Expr>, u64),
}

/// A computation from named wires to named wires.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    from: Vec<Wire>,
    to: Vec<Wire>,
    op: Op,
}

/// How an [`Expr`] is written as JSON: an object with one field, which says what it is.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Text {
    Table { from: Vec<Named>, to: Vec<Named>, rows: Vec<Vec<Q>> },
    Then(Vec<Text>),
    Beside(Vec<Text>),
    /// Each output has its new name and the input it comes from.
    Pick { from: Vec<Named>, to: Vec<(String, String)> },
    Repeat { times: u64, body: Box<Text> },
}

impl Expr {
    fn checked(from: Vec<Wire>, to: Vec<Wire>, op: Op) -> Outcome<Self> {
        for wires in [&from, &to] {
            let mut seen = BTreeSet::new();
            for w in wires {
                if w.factors() != 1 || w.name().is_empty() {
                    return refuse(Code::Malformed, format!("`{}` is not a single wire with a name", w.name()));
                }
                if !seen.insert(w.name()) {
                    return refuse(Code::Malformed, format!("there are two wires `{}` at the same place", w.name()));
                }
            }
        }
        Ok(Self { from, to, op })
    }

    /// A table with one row for each point of `from`, the last wire varying fastest.
    pub fn table(from: &[Wire], to: &[Wire], rows: &[Vec<Rational>]) -> Outcome<Self> {
        if points(from).0 * points(to).0 > iprob::arrow::MAX_ENTRIES.into() {
            return refuse(Code::TooLarge, "a single table is over the limit of the library");
        }
        Self::arrow(from, to, Arc::new(Arrow::new(&together(from), &together(to), rows)?))
    }

    /// The same, from an arrow that is there already. Its spaces must be those of the wires.
    pub fn arrow(from: &[Wire], to: &[Wire], arrow: Arc<Arrow>) -> Outcome<Self> {
        if *arrow.source() != together(from) || *arrow.target() != together(to) {
            return refuse(Code::Malformed, "the wires are not those of the arrow");
        }
        Self::checked(from.to_vec(), to.to_vec(), Op::Table(arrow))
    }

    /// A draw without inputs.
    pub fn state(to: &Wire, weights: &[Rational]) -> Outcome<Self> {
        Self::table(&[], std::slice::from_ref(to), &[weights.to_vec()])
    }

    pub fn then(steps: Vec<Expr>) -> Outcome<Self> {
        let (Some(first), Some(last)) = (steps.first(), steps.last()) else {
            return refuse(Code::Malformed, "`then` needs a step");
        };
        for pair in steps.windows(2) {
            if pair[0].to != pair[1].from {
                let names = |wires: &[Wire]| wires.iter().map(Space::name).collect::<Vec<_>>().join(", ");
                let (a, b) = (names(&pair[0].to), names(&pair[1].from));
                let why = if a == b { " (their labels differ)" } else { "" };
                return refuse(Code::Malformed, format!("a step gives `{a}` and the next takes `{b}`{why}"));
            }
        }
        Self::checked(first.from.clone(), last.to.clone(), Op::Then(steps))
    }

    pub fn beside(parts: Vec<Expr>) -> Outcome<Self> {
        let all = |f: fn(&Expr) -> &[Wire]| parts.iter().flat_map(f).cloned().collect::<Vec<_>>();
        Self::checked(all(Expr::from), all(Expr::to), Op::Beside(parts))
    }

    /// Choose from the wires `from`. Each output has its new name and the wire it comes from.
    pub fn pick(from: &[Wire], to: &[(&str, &str)]) -> Outcome<Self> {
        let mut picks = vec![];
        let mut out = vec![];
        for (new, old) in to {
            let Some(k) = from.iter().position(|w| w.name() == *old) else {
                return refuse(Code::Malformed, format!("there is no wire `{old}` to pick"));
            };
            let labels = named(&from[k]).labels;
            out.push(wire(new, &labels.iter().map(String::as_str).collect::<Vec<_>>())?);
            picks.push(k);
        }
        Self::checked(from.to_vec(), out, Op::Pick(picks))
    }

    /// Leave the wires as they are.
    pub fn identity(wires: &[Wire]) -> Outcome<Self> {
        Self::checked(wires.to_vec(), wires.to_vec(), Op::Pick((0..wires.len()).collect()))
    }

    /// `body` done `times` times. It must end on the wires where it starts.
    pub fn repeat(body: Expr, times: u64) -> Outcome<Self> {
        if body.from != body.to {
            return refuse(Code::Malformed, "a step that is repeated must end on the wires where it starts");
        }
        Self::checked(body.from.clone(), body.to.clone(), Op::Repeat(Arc::new(body), times))
    }

    pub fn from(&self) -> &[Wire] {
        &self.from
    }

    pub fn to(&self) -> &[Wire] {
        &self.to
    }

    pub fn op(&self) -> &Op {
        &self.op
    }

    /// Where the wanted outputs are in [`Expr::to`].
    pub fn places(&self, question: &Question) -> Outcome<Vec<usize>> {
        if question.domain != Domain::All {
            return refuse(Code::Malformed, "a finite model is asked about all of its inputs");
        }
        question.places(&self.to.iter().map(Space::name).collect::<Vec<_>>())
    }

    // -------------------------------------------------------------- as text

    fn text(&self) -> Text {
        let all = |wires: &[Wire]| wires.iter().map(named).collect();
        match &self.op {
            Op::Table(arrow) => Text::Table { from: all(&self.from), to: all(&self.to), rows: q(arrow.kernel().rows()) },
            Op::Then(steps) => Text::Then(steps.iter().map(Expr::text).collect()),
            Op::Beside(parts) => Text::Beside(parts.iter().map(Expr::text).collect()),
            Op::Pick(picks) => {
                let to = self.to.iter().zip(picks).map(|(w, &k)| (w.name(), self.from[k].name())).collect();
                Text::Pick { from: all(&self.from), to }
            }
            Op::Repeat(body, times) => Text::Repeat { times: *times, body: Box::new(body.text()) },
        }
    }

    pub fn to_json(&self) -> Value {
        json!(self.text())
    }

    /// Reads an expression and checks every part of it.
    pub fn from_json(value: &Value) -> Outcome<Self> {
        Self::read(&Text::deserialize(value)?)
    }

    fn read(text: &Text) -> Outcome<Self> {
        let all = |wires: &[Named]| -> Outcome<Vec<Wire>> {
            wires.iter().map(|w| wire(&w.name, &w.labels.iter().map(String::as_str).collect::<Vec<_>>())).collect()
        };
        match text {
            Text::Table { from, to, rows } => Self::table(&all(from)?, &all(to)?, &crate::plan::plain(rows)),
            Text::Then(steps) => Self::then(steps.iter().map(Self::read).collect::<Outcome<_>>()?),
            Text::Beside(parts) => Self::beside(parts.iter().map(Self::read).collect::<Outcome<_>>()?),
            Text::Pick { from, to } => {
                Self::pick(&all(from)?, &to.iter().map(|(new, old)| (new.as_str(), old.as_str())).collect::<Vec<_>>())
            }
            Text::Repeat { times, body } => Self::repeat(Self::read(body)?, *times),
        }
    }

    /// The expression as an indented outline. Long lists are cut short.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        self.outline(0, &mut out);
        out
    }

    fn outline(&self, depth: usize, out: &mut String) {
        const MOST: usize = 6;
        let names = |wires: &[Wire]| match wires.len() {
            0 => "nothing".to_string(),
            1..=MOST => wires.iter().map(Space::name).collect::<Vec<_>>().join(", "),
            n => format!("{}, ... ({n} wires)", wires[..3].iter().map(Space::name).collect::<Vec<_>>().join(", ")),
        };
        let pad = "  ".repeat(depth);
        let mut list = |head: String, parts: &[Expr]| {
            out.push_str(&format!("{pad}{head}\n"));
            let shown = if parts.len() > MOST { 3 } else { parts.len() };
            parts[..shown].iter().for_each(|p| p.outline(depth + 1, out));
            if shown < parts.len() {
                out.push_str(&format!("{pad}  ... and {} more\n", parts.len() - shown));
            }
        };
        match &self.op {
            Op::Table(_) => list(format!("table from {} to {}", names(&self.from), names(&self.to)), &[]),
            Op::Then(steps) => list("one after the other".into(), steps),
            Op::Beside(parts) => list("side by side".into(), parts),
            Op::Repeat(body, times) => list(format!("{times} times"), std::slice::from_ref(body)),
            Op::Pick(picks) => {
                let one = |(w, &k): (&Wire, &usize)| match (w.name(), self.from[k].name()) {
                    (new, old) if new == old => new,
                    (new, old) => format!("{old} as {new}"),
                };
                let all: Vec<String> = self.to.iter().zip(picks).map(one).collect();
                let few = if all.len() > MOST { format!("{}, ... ({} wires)", all[..3].join(", "), all.len()) } else { all.join(", ") };
                list(format!("take {} from {} wires: {few}", self.to.len(), self.from.len()), &[]);
            }
        }
    }

    /// The bits of the smallest denominator that is sure to do for any chance in the whole
    /// expression. No chance is above 1, so no top is longer.
    pub fn bits(&self) -> Size {
        match &self.op {
            Op::Table(arrow) => Size(common_bits(arrow.kernel().rows().iter().flatten()).into()),
            Op::Then(parts) | Op::Beside(parts) => Size(parts.iter().map(|p| p.bits().0).sum()),
            Op::Pick(_) => Size::of(0),
            Op::Repeat(body, times) => Size(body.bits().0 * *times),
        }
    }

    // -------------------------------------------------------------- numbered

    /// Numbers for all wires and nodes. This takes as many steps as the expression is long.
    pub fn flat(&self) -> Flat {
        let mut flat = Flat { wires: self.from.clone(), inputs: self.from.len(), nodes: vec![], outputs: vec![] };
        flat.outputs = flat.walk(self, (0..self.from.len()).collect());
        flat
    }
}

/// An expression with a number for every wire and node.
///
/// Walk through the expression, first to last and into each part before the next. The inputs of
/// the whole have the first numbers, in order. Each table and each `repeat` that is met is the
/// next node, and its outputs get the next numbers, in order. A `pick` is no node: its outputs
/// have the numbers of the wires they come from. The body of a `repeat` is numbered on its own,
/// from 0. Anyone who has the expression gets the same numbers, so a plan can refer to them.
#[derive(Debug, Clone)]
pub struct Flat {
    /// Every wire by its number. Different wires can have the same name.
    pub wires: Vec<Wire>,
    /// The first so many wires are the inputs.
    pub inputs: usize,
    pub nodes: Vec<Node>,
    /// The number of each output of the expression.
    pub outputs: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Node {
    /// The wires it reads. The same one can be here twice.
    pub from: Vec<usize>,
    /// The wires it makes, which no other node makes.
    pub to: Vec<usize>,
    pub what: What,
}

#[derive(Debug, Clone)]
pub enum What {
    Table(Arc<Arrow>),
    Repeat(Arc<Expr>, u64),
}

impl Flat {
    fn walk(&mut self, expr: &Expr, at: Vec<usize>) -> Vec<usize> {
        let what = match &expr.op {
            Op::Then(steps) => return steps.iter().fold(at, |at, step| self.walk(step, at)),
            Op::Pick(picks) => return picks.iter().map(|&k| at[k]).collect(),
            Op::Beside(parts) => {
                let mut rest = &at[..];
                let mut out = vec![];
                for part in parts {
                    let (mine, others) = rest.split_at(part.from.len());
                    out.extend(self.walk(part, mine.to_vec()));
                    rest = others;
                }
                return out;
            }
            Op::Table(arrow) => What::Table(arrow.clone()),
            Op::Repeat(body, times) => What::Repeat(body.clone(), *times),
        };
        let to: Vec<usize> = (self.wires.len()..self.wires.len() + expr.to.len()).collect();
        self.wires.extend(expr.to.iter().cloned());
        self.nodes.push(Node { from: at, to: to.clone(), what });
        to
    }

    /// Numbers in all tables, including one body for each `repeat`.
    pub fn entries(&self) -> Size {
        let one = |n: &Node| match &n.what {
            What::Table(arrow) => (arrow.source().size() * arrow.target().size()).into(),
            What::Repeat(body, _) => body.flat().entries().0,
        };
        Size(self.nodes.iter().map(one).sum())
    }

    /// The inputs that an answer lists, and how many numbers it has.
    pub fn answer_size(&self, over: &[usize], outputs: &[(String, usize)]) -> (Vec<usize>, Size) {
        let inputs: Vec<usize> = (0..self.inputs).filter(|w| over.contains(w) || outputs.iter().any(|o| o.1 == *w)).collect();
        let size = Size::product(inputs.iter().copied().chain(outputs.iter().map(|o| o.1)).map(|w| self.wires[w].size()));
        (inputs, size)
    }

    /// Turn a table over different wires into an answer. `over` must have every wanted output
    /// that is not an input. The answer lists the inputs that `over` or `outputs` has.
    pub fn lay_out(&self, over: &[usize], values: &[Rational], outputs: &[(String, usize)], limits: &Limits) -> Outcome<Answer> {
        let (inputs, whole) = self.answer_size(over, outputs);
        let size = |w: usize| self.wires[w].size();
        let (rows, columns) = (inputs.iter().map(|&w| size(w)).collect::<Vec<_>>(), outputs.iter().map(|o| size(o.1)).collect::<Vec<_>>());
        if whole > Size::of(limits.entries) {
            return refuse(Code::TooLarge, format!("the answer alone has {whole} numbers"));
        }
        let cell = |row: &[usize], column: &[usize]| {
            // every wire must get one value only
            let mut index = 0;
            for &w in over {
                let input = inputs.iter().position(|&i| i == w).map(|k| row[k]);
                let value = input.or_else(|| outputs.iter().position(|o| o.1 == w).map(|k| column[k])).expect("nothing else is left");
                index = index * size(w) + value;
            }
            let agree = outputs.iter().zip(column).all(|((_, w), value)| {
                let input = inputs.iter().position(|i| i == w).map(|k| row[k]);
                let first = outputs.iter().position(|o| o.1 == *w).map(|k| column[k]);
                input.or(first) == Some(*value)
            });
            if agree { values[index].clone() } else { rat_zero() }
        };
        let table = (0..rows.iter().product())
            .map(|r| (0..columns.iter().product()).map(|c| Q(cell(&digits(r, &rows), &digits(c, &columns)))).collect())
            .collect();
        let output = |(name, w): &(String, usize)| Named { name: name.clone(), ..named(&self.wires[*w]) };
        Ok(Answer::Table { inputs: inputs.iter().map(|&w| named(&self.wires[w])).collect(), outputs: outputs.iter().map(output).collect(), rows: table })
    }
}

// ------------------------------------------------------------------ as written, in the library

impl Expr {
    /// The most numbers in one arrow on the way to [`Expr::eager`], and the multiplications.
    /// Adding takes as many steps.
    pub fn eager_cost(&self) -> Estimate {
        let mut cost = Estimate { model_entries: self.flat().entries(), bits: self.bits(), ..Estimate::default() };
        self.eager_cost_into(&mut cost);
        cost.additions = cost.multiplications.clone();
        cost.peak_entries = cost.largest_table.clone();
        cost
    }

    fn eager_cost_into(&self, cost: &mut Estimate) {
        let mut arrow = |from: &Size, to: &Size, inner: &Size| {
            let entries = Size(&from.0 * &to.0);
            cost.multiplications.0 += &entries.0 * &inner.0;
            cost.largest_table = cost.largest_table.clone().max(entries);
        };
        let (from, to) = (points(&self.from), points(&self.to));
        match &self.op {
            Op::Table(_) | Op::Pick(_) => arrow(&from, &to, &Size::of(0)),
            Op::Then(steps) => {
                steps.windows(2).for_each(|pair| arrow(&from, &points(&pair[1].to), &points(&pair[0].to)));
                steps.iter().for_each(|s| s.eager_cost_into(cost));
            }
            Op::Beside(parts) => {
                let mut sides = (Size::of(1), Size::of(1));
                for p in parts {
                    sides = (Size(sides.0 .0 * points(&p.from).0), Size(sides.1 .0 * points(&p.to).0));
                    arrow(&sides.0, &sides.1, &Size::of(1));
                }
                parts.iter().for_each(|p| p.eager_cost_into(cost));
            }
            Op::Repeat(body, times) => {
                arrow(&from, &to, &Size((&to.0) * *times));
                body.eager_cost_into(cost);
            }
        }
    }

    /// The whole expression as one [`Arrow`], with the operations of the library in the order
    /// they are written. Only for small expressions.
    pub fn eager(&self, limits: &Limits) -> Outcome<Arrow> {
        limits.allow(&self.eager_cost())?;
        self.build()
    }

    fn build(&self) -> Outcome<Arrow> {
        Ok(match &self.op {
            Op::Table(arrow) => (**arrow).clone(),
            Op::Then(steps) => {
                let first = steps[0].build()?;
                steps[1..].iter().try_fold(first, |a, step| Outcome::Ok(a.then(&step.build()?)?))?
            }
            Op::Beside(parts) => {
                let nothing = Arrow::identity(&Space::unit())?;
                parts.iter().try_fold(nothing, |a, part| Outcome::Ok(a.beside(&part.build()?)?))?
            }
            Op::Pick(picks) => {
                // the same table as `wires` gives, with the new names
                let source = together(&self.from);
                Arrow::new(&source, &together(&self.to), Arrow::wires(&source, picks)?.kernel().rows())?
            }
            Op::Repeat(body, times) => {
                let step = body.build()?;
                (0..*times).try_fold(Arrow::identity(&together(&self.from))?, |a, _| a.then(&step))?
            }
        })
    }

    /// The answer to a question from [`Expr::eager`].
    pub fn eager_answer(&self, whole: &Arrow, question: &Question) -> Outcome<Answer> {
        let picks = self.places(question)?;
        let rows = whole.then(&Arrow::wires(whole.target(), &picks)?)?;
        let outputs = picks.iter().map(|&k| named(&self.to[k])).collect();
        Ok(Answer::Table { inputs: self.from.iter().map(named).collect(), outputs, rows: q(rows.kernel().rows()) })
    }
}

// ------------------------------------------------------------------ as written, step by step

impl Expr {
    /// What [`Expr::interpret`] needs, from the shapes. The numbers are at most this.
    pub fn interpret_cost(&self, question: &Question) -> Outcome<Estimate> {
        let picks = self.places(question)?;
        let start = points(&self.from);
        let mut cost = Estimate { model_entries: self.flat().entries(), largest_table: Size(&start.0 * &start.0), bits: self.bits(), ..Estimate::default() };
        self.interpret_cost_into(&start, 1, &mut cost);
        let answer = Size(&start.0 * points(&picks.iter().map(|&k| self.to[k].clone()).collect::<Vec<_>>()).0);
        cost.largest_table = cost.largest_table.clone().max(answer);
        cost.peak_entries = Size(&cost.largest_table.0 * 2u8);
        cost.additions = cost.multiplications.clone();
        Ok(cost)
    }

    /// `rest` is how many points the other wires have, and `times` how often this is done.
    fn interpret_cost_into(&self, rest: &Size, times: u64, cost: &mut Estimate) {
        let after = Size(&rest.0 * points(&self.to).0);
        cost.largest_table = cost.largest_table.clone().max(after.clone());
        match &self.op {
            Op::Table(_) => {
                cost.nodes.0 += times;
                cost.multiplications.0 += &after.0 * points(&self.from).0 * times;
            }
            Op::Then(steps) => steps.iter().for_each(|s| s.interpret_cost_into(rest, times, cost)),
            Op::Beside(parts) => {
                let mut whole = Size(&rest.0 * points(&self.from).0);
                for p in parts {
                    let others = Size(&whole.0 / points(&p.from).0);
                    p.interpret_cost_into(&others, times, cost);
                    whole = Size(others.0 * points(&p.to).0);
                }
            }
            Op::Pick(_) => {}
            Op::Repeat(body, n) => {
                cost.compositions.0 += u128::from(*n) * u128::from(times);
                if let Some(all) = times.checked_mul(*n).filter(|&all| all > 0) {
                    body.interpret_cost_into(rest, all, cost);
                }
            }
        }
    }

    /// Carry one table over all wires that are there, and do every step as written: nothing is
    /// left out and nothing is forgotten before a `pick` says so.
    pub fn interpret(&self, question: &Question, limits: &Limits, meter: &mut impl Meter) -> Outcome<Answer> {
        let picks = self.places(question)?;
        limits.allow(&self.interpret_cost(question)?)?;
        let start = sizes(&self.from).iter().product::<usize>();
        let mut values = vec![rat_zero(); start * start];
        (0..start).for_each(|k| values[k * start + k] = rat_one());
        meter.hold(values.len());
        let values = self.carry(start, 1, values, meter);
        let last = pick(&sizes(&self.to), &picks, start, 1, values, meter);
        let outputs: Vec<Named> = picks.iter().map(|&k| named(&self.to[k])).collect();
        let rows = last.chunks(last.len() / start).map(|row| row.iter().cloned().map(Q).collect()).collect();
        meter.release(last.len());
        Ok(Answer::Table { inputs: self.from.iter().map(named).collect(), outputs, rows })
    }

    /// `values` has `before` points, then those of `from`, then `after`.
    fn carry(&self, before: usize, after: usize, values: Vec<Rational>, meter: &mut impl Meter) -> Vec<Rational> {
        match &self.op {
            Op::Then(steps) => steps.iter().fold(values, |v, step| step.carry(before, after, v, meter)),
            Op::Repeat(body, times) => (0..*times).fold(values, |v, _| {
                meter.compose();
                body.carry(before, after, v, meter)
            }),
            Op::Pick(picks) => pick(&sizes(&self.from), picks, before, after, values, meter),
            Op::Beside(parts) => {
                let (mut left, mut right) = (before, sizes(&self.from).iter().product::<usize>() * after);
                parts.iter().fold(values, |v, part| {
                    right /= sizes(&part.from).iter().product::<usize>();
                    let v = part.carry(left, right, v, meter);
                    left *= sizes(&part.to).iter().product::<usize>();
                    v
                })
            }
            Op::Table(arrow) => {
                meter.node();
                let (n, m) = (arrow.source().size(), arrow.target().size());
                let mut out = vec![rat_zero(); before * m * after];
                meter.hold(out.len());
                for (at, v) in values.iter().enumerate().filter(|(_, v)| **v != rat_zero()) {
                    let (b, x, a) = (at / (n * after), at / after % n, at % after);
                    for (y, p) in arrow.at(x).iter().enumerate().filter(|(_, p)| **p != rat_zero()) {
                        let part = v * p;
                        meter.multiply(&part);
                        put(&mut out[(b * m + y) * after + a], part, meter);
                    }
                }
                meter.release(values.len());
                out
            }
        }
    }
}

/// Add to a number, which takes no work if it is still 0.
fn put(slot: &mut Rational, part: Rational, meter: &mut impl Meter) {
    if *slot == rat_zero() {
        *slot = part;
    } else {
        *slot += part;
        meter.add(slot);
    }
}

fn pick(from: &[usize], picks: &[usize], before: usize, after: usize, values: Vec<Rational>, meter: &mut impl Meter) -> Vec<Rational> {
    let n: usize = from.iter().product();
    let m: usize = picks.iter().map(|&k| from[k]).product();
    let place = |x: usize| {
        let at = digits(x, from);
        picks.iter().fold(0, |y, &k| y * from[k] + at[k])
    };
    let places: Vec<usize> = (0..n).map(place).collect();
    let mut out = vec![rat_zero(); before * m * after];
    meter.hold(out.len());
    let held = values.len();
    for (at, v) in values.into_iter().enumerate().filter(|(_, v)| *v != rat_zero()) {
        let (b, x, a) = (at / (n * after), at / after % n, at % after);
        put(&mut out[(b * m + places[x]) * after + a], v, meter);
    }
    meter.release(held);
    out
}

// ------------------------------------------------------------------ as a diagram of the library

/// The same model as a [`Diagram`], which can answer any question about it. It leaves out what a
/// question does not need and adds up one variable at a time, so it is the strongest general
/// way that the library has. It works on whole numbers inside, so operations are not counted.
pub struct AsDiagram {
    diagram: Diagram,
    flat: Flat,
    /// The variable of each wire of `flat`.
    names: Vec<String>,
    /// The inputs that each wire depends on.
    inputs: Vec<BTreeSet<usize>>,
}

/// A diagram is copied whenever a variable is added, so the work grows with the square.
const MOST_VARIABLES: u64 = 5_000;

impl Expr {
    /// Every table and every step of a `repeat` becomes a variable.
    pub fn diagram(&self) -> Outcome<AsDiagram> {
        let flat = self.flat();
        let variables = flat.variables();
        if variables > Size(MOST_VARIABLES.into()) {
            return refuse(Code::TooLong, format!("a diagram with {variables} variables; the limit here is {MOST_VARIABLES}"));
        }
        let mut out = AsDiagram { diagram: Diagram::new(), names: vec![], inputs: vec![], flat };
        let (mut from, mut count) = (vec![], 0);
        for w in &out.flat.wires[..out.flat.inputs] {
            // An input has no chances of its own. Any that are not 0 will do, as they cancel.
            let n = w.size();
            let row = vec![rat_one() / rat_int(n as i64); n];
            let name = next(&mut count);
            out.diagram = out.diagram.with(&renamed(w, &name)?, &[], &[row])?;
            from.push(name);
        }
        let (diagram, names) = unroll(out.diagram, &out.flat, from, &mut count)?;
        for w in 0..out.flat.inputs {
            out.inputs.push([w].into());
        }
        for node in &out.flat.nodes {
            let all: BTreeSet<usize> = node.from.iter().flat_map(|&w| out.inputs[w].clone()).collect();
            node.to.iter().for_each(|_| out.inputs.push(all.clone()));
        }
        Ok(AsDiagram { diagram, names, ..out })
    }
}

impl Flat {
    fn variables(&self) -> Size {
        let one = |n: &Node| match &n.what {
            What::Table(_) if n.to.len() == 1 => 1u8.into(),
            What::Table(_) => (n.to.len() + 1).into(),
            What::Repeat(body, times) => body.flat().variables().0 * *times,
        };
        Size(self.nodes.iter().map(one).sum::<num_bigint::BigUint>() + self.inputs)
    }
}

fn renamed(w: &Wire, name: &str) -> Outcome<Wire> {
    let labels = named(w).labels;
    wire(name, &labels.iter().map(String::as_str).collect::<Vec<_>>())
}

/// A name that no variable has yet.
fn next(count: &mut usize) -> String {
    *count += 1;
    format!("w{count}")
}

/// Add the nodes of `flat`, whose inputs are the variables `names`. Gives the variable of
/// every wire.
fn unroll(mut diagram: Diagram, flat: &Flat, mut names: Vec<String>, count: &mut usize) -> Outcome<(Diagram, Vec<String>)> {
    for node in &flat.nodes {
        let arrow = match &node.what {
            What::Repeat(body, times) => {
                let body = body.flat();
                let mut at: Vec<String> = node.from.iter().map(|&w| names[w].clone()).collect();
                for _ in 0..*times {
                    let (more, all) = unroll(diagram, &body, at, count)?;
                    diagram = more;
                    at = body.outputs.iter().map(|&w| all[w].clone()).collect();
                }
                names.extend(at);
                continue;
            }
            What::Table(arrow) => arrow,
        };
        // A variable can only be named once as a cause. If a table reads one twice, keep the
        // rows where both places agree.
        let (mut causes, mut wide): (Vec<&String>, Vec<usize>) = (vec![], vec![]);
        for &w in node.from.iter() {
            if !causes.contains(&&names[w]) {
                causes.push(&names[w]);
                wide.push(flat.wires[w].size());
            }
        }
        let row = |k: usize| {
            let at = digits(k, &wide);
            let place = |w: usize| at[causes.iter().position(|&c| *c == names[w]).expect("it is a cause")];
            arrow.at(node.from.iter().fold(0, |x, &w| x * flat.wires[w].size() + place(w))).to_vec()
        };
        let rows: Vec<Vec<Rational>> = (0..wide.iter().product()).map(row).collect();
        let causes: Vec<&str> = causes.into_iter().map(String::as_str).collect();
        let name = next(count);
        let mut made = vec![];
        if let [only] = node.to[..] {
            diagram = diagram.with(&renamed(&flat.wires[only], &name)?, &causes, &rows)?;
            made.push(name);
        } else {
            // draw all outputs as one variable, then read each from it
            let shape: Vec<usize> = node.to.iter().map(|&w| flat.wires[w].size()).collect();
            let all = shape.iter().product();
            diagram = diagram.with(&Space::numbered(&name, all)?, &causes, &rows)?;
            for (k, &w) in node.to.iter().enumerate() {
                let own = next(count);
                let rows: Vec<Vec<Rational>> = (0..all)
                    .map(|x| (0..shape[k]).map(|v| rat_int((digits(x, &shape)[k] == v) as i64)).collect())
                    .collect();
                diagram = diagram.with(&renamed(&flat.wires[w], &own)?, &[&name], &rows)?;
                made.push(own);
            }
        }
        names.extend(made);
    }
    Ok((diagram, names))
}

impl AsDiagram {
    pub fn answer(&self, expr: &Expr, question: &Question, limits: &Limits) -> Outcome<Answer> {
        let places = expr.places(question)?;
        let outputs: Vec<(String, usize)> = question.outputs.iter().cloned().zip(places.iter().map(|&k| self.flat.outputs[k])).collect();
        // Different wires can be the same variable, as a step done 0 times gives back its input.
        let name = |w: &usize| self.names[*w].as_str();
        let first = |w: usize| self.names.iter().position(|n| *n == self.names[w]).expect("it has a name");
        let outputs: Vec<(String, usize)> = outputs.into_iter().map(|(n, w)| (n, first(w))).collect();
        let known: Vec<usize> = outputs.iter().flat_map(|o| self.inputs[o.1].clone()).collect::<BTreeSet<_>>().into_iter().collect();
        let mut wanted: Vec<usize> = vec![];
        outputs.iter().for_each(|&(_, w)| if w >= self.flat.inputs && !wanted.contains(&w) { wanted.push(w) });
        let (seen, targets) = (known.iter().map(name).collect::<Vec<_>>(), wanted.iter().map(name).collect::<Vec<_>>());
        let found = if known.is_empty() { self.diagram.joint(&targets) } else { self.diagram.conditional(&seen, &targets).map(|found| found.arrow) };
        // The expression has been checked, so what is left to go wrong is the size of a table.
        let found = found.or_else(|why| refuse(Code::TooLarge, why.to_string()))?;
        let values: Vec<Rational> = found.kernel().rows().concat();
        self.flat.lay_out(&[known, wanted].concat(), &values, &outputs, limits)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::plan::{prove, Counts, Model, Plan, Rule, Rules};
    use crate::verify::{replay, Verdict};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    fn random_wire(g: &mut ChaCha8Rng, names: &mut usize) -> Wire {
        *names += 1;
        Space::numbered(&format!("n{names}"), g.random_range(1..4)).unwrap()
    }

    fn random_table(g: &mut ChaCha8Rng, from: &[Wire], to: &[Wire]) -> Expr {
        let mut row = || loop {
            let w: Vec<i64> = (0..points(to).small().unwrap()).map(|_| g.random_range(-2..6i64).max(0)).collect();
            let total: i64 = w.iter().sum();
            if total > 0 {
                return w.iter().map(|&v| r(v, total)).collect();
            }
        };
        let rows: Vec<Vec<Rational>> = (0..points(from).small().unwrap()).map(|_| row()).collect();
        Expr::table(from, to, &rows).unwrap()
    }

    /// A random expression from these wires: tables next to each other, copies, crossings and,
    /// if wanted, steps that are repeated.
    fn random(g: &mut ChaCha8Rng, from: &[Wire], names: &mut usize, repeats: bool) -> Expr {
        let mut steps = vec![Expr::identity(from).unwrap()];
        for _ in 0..g.random_range(1..5) {
            let at = steps.last().unwrap().to().to_vec();
            // cut the wires into runs of up to two, each with a table, a repeat or nothing
            let (mut parts, mut rest) = (vec![], &at[..]);
            while !rest.is_empty() {
                let (mine, others) = rest.split_at(g.random_range(1..3).min(rest.len()));
                parts.push(match g.random_range(0..4) {
                    0 if repeats => Expr::repeat(random_table(g, mine, mine), g.random_range(0..4)).unwrap(),
                    0 | 1 => Expr::identity(mine).unwrap(),
                    _ => {
                        let to: Vec<Wire> = (0..g.random_range(1..3)).map(|_| random_wire(g, names)).collect();
                        random_table(g, mine, &to)
                    }
                });
                rest = others;
            }
            if g.random_bool(0.4) {
                let w = random_wire(g, names);
                parts.push(random_table(g, &[], &[w]));
            }
            steps.push(Expr::beside(parts).unwrap());
            // now copy, cross and forget, but keep it small
            let at = steps.last().unwrap().to().to_vec();
            let picks: Vec<(String, String)> = (0..g.random_range(1..5))
                .map(|_| {
                    *names += 1;
                    (format!("n{names}"), at[g.random_range(0..at.len())].name())
                })
                .collect();
            if !at.is_empty() {
                steps.push(Expr::pick(&at, &picks.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>()).unwrap());
            }
        }
        Expr::then(steps).unwrap()
    }

    /// The library, the step by step way, the diagram and the planner all give the same, and
    /// the checker accepts what the planner says after it went through text.
    #[test]
    fn all_paths_agree_on_random_expressions() {
        let g = &mut ChaCha8Rng::seed_from_u64(1);
        let limits = Limits::default();
        let (mut same, mut proved, mut dropped, mut open) = (0, 0, 0, 0);
        for round in 0..300 {
            let mut names = 0;
            let from: Vec<Wire> = (0..g.random_range(0..3)).map(|_| random_wire(g, &mut names)).collect();
            let expr = if from.is_empty() {
                let w = random_wire(g, &mut names);
                let first = random_table(g, &[], &[w]);
                let rest = random(g, first.to(), &mut names, round % 2 == 0);
                Expr::then(vec![first, rest]).unwrap()
            } else {
                random(g, &from, &mut names, round % 2 == 0)
            };
            assert_eq!(Expr::from_json(&expr.to_json()).unwrap(), expr);
            let mut outputs: Vec<String> = expr.to().iter().map(Space::name).collect();
            outputs.rotate_left(1);
            outputs.truncate(g.random_range(1..=outputs.len()));
            let question = Question { outputs, domain: Domain::All };
            let want = expr.eager_answer(&expr.eager(&limits).unwrap(), &question).unwrap();
            let cost = expr.interpret_cost(&question).unwrap();
            let mut counts = Counts::default();
            let step = expr.interpret(&question, &limits, &mut counts).unwrap();
            assert_eq!(want.differs(&step), None, "round {round}");
            // the estimate is an upper limit, and everything that was held is gone
            assert!(cost.largest_table >= Size::of(counts.largest_table as usize), "round {round}");
            assert!(cost.peak_entries >= Size::of(counts.peak_entries as usize), "round {round}");
            assert!(cost.multiplications >= Size::of(counts.multiplications as usize), "round {round}");
            assert!(cost.bits >= Size::of(counts.denominator_bits.max(counts.numerator_bits) as usize) || counts.multiplications == 0, "round {round}");
            assert_eq!(counts.held, 0);
            let diagram = expr.diagram().unwrap().answer(&expr, &question, &limits).unwrap();
            assert_eq!(want.differs(&diagram), None, "round {round}: {}", expr.describe());
            same += 1;
            open += usize::from(!from.is_empty());
            let model = Model::Finite(expr);
            for rules in [Rules::all(), Rules::all().without(Rule::DropUnused), Rules::all().without(Rule::SumEarly), Rules::none()] {
                let proof = match prove(&model, &question, &rules, &limits, &[]) {
                    Ok(proof) => proof,
                    Err(why) => {
                        assert_eq!(why.code, Code::Unsupported, "round {round}: {why}");
                        continue;
                    }
                };
                let answer = Answer::deserialize(&proof["answer"]).unwrap();
                assert_eq!(want.differs(&answer), None, "round {round}");
                let plan = Plan::deserialize(&proof["plan"]).unwrap();
                let (most, seen) = (plan.estimate, plan.observed.unwrap());
                for (most, seen) in [
                    (most.nodes, seen.nodes),
                    (most.largest_table, seen.largest_table),
                    (most.peak_entries, seen.peak_entries),
                    (most.additions, seen.additions),
                    (most.multiplications, seen.multiplications),
                    (most.bits, seen.numerator_bits.max(seen.denominator_bits)),
                ] {
                    assert!(most.0 >= seen.into(), "round {round}: {most} and {seen}");
                }
                match replay(&serde_json::from_str(&proof.to_string()).unwrap()) {
                    Verdict::Accepted(_) => proved += 1,
                    other => panic!("round {round}: {other:?}"),
                }
                dropped += usize::from(proof["plan"]["steps"][0]["rule"] == "drop_unused");
            }
        }
        assert!(same == 300 && proved > 500 && dropped > 50 && open > 100, "{same} {proved} {dropped} {open}");
    }

    #[test]
    fn a_copy_is_not_a_second_draw() {
        let fair = |name| Expr::state(&bit(name), &[r(1, 2), r(1, 2)]).unwrap();
        let two = Expr::beside(vec![fair("a"), fair("b")]).unwrap();
        let one = Expr::then(vec![fair("c"), Expr::pick(&[bit("c")], &[("a", "c"), ("b", "c")]).unwrap()]).unwrap();
        let answer = |e: &Expr| e.eager(&Limits::default()).unwrap().at(0).to_vec();
        assert_eq!(answer(&two), vec![r(1, 4); 4]);
        assert_eq!(answer(&one), [r(1, 2), r(0, 1), r(0, 1), r(1, 2)]);
    }

    #[test]
    fn a_large_product_is_written_and_sized_but_not_built() {
        let n = 1_024;
        let coins = (0..n).map(|k| Expr::state(&bit(&format!("x{k}")), &[r(1, 3), r(2, 3)]).unwrap()).collect();
        let expr = Expr::beside(coins).unwrap();
        assert_eq!(points(expr.to()).0, num_bigint::BigUint::from(1u8) << n);
        assert_eq!(expr.flat().nodes.len(), n);
        assert_eq!(Expr::from_json(&expr.to_json()).unwrap(), expr);
        let question = Question::about(&["x0", "x1023"]);
        let limits = Limits::default();
        assert_eq!(expr.eager(&limits).unwrap_err().code, Code::TooLarge);
        assert_eq!(expr.interpret(&question, &limits, &mut ()).unwrap_err().code, Code::TooLarge);
        // all of the outputs together are refused by every path
        let names: Vec<String> = expr.to().iter().map(Space::name).collect();
        let all = Question { outputs: names, domain: Domain::All };
        assert_eq!(crate::finite::compile(&expr, &all, &Rules::all(), &limits).err().unwrap().code, Code::TooLarge);
        assert_eq!(expr.diagram().unwrap().answer(&expr, &all, &limits).unwrap_err().code, Code::TooLarge);
    }

    /// Steps without a table, and few steps with very long fractions, are over a limit too.
    #[test]
    fn many_steps_are_refused_before_they_start() {
        let s = bit("s");
        let (question, limits) = (Question::about(&["s"]), Limits::default());
        let idle = Expr::repeat(Expr::identity(&[s.clone()]).unwrap(), u64::MAX).unwrap();
        assert_eq!(idle.interpret(&question, &limits, &mut ()).unwrap_err().code, Code::TooLong);
        let step = Expr::table(&[s.clone()], &[s.clone()], &[vec![r(2, 3), r(1, 3)], vec![r(1, 7), r(6, 7)]]).unwrap();
        let long = Expr::repeat(step, 1 << 32).unwrap();
        assert_eq!(long.bits(), Size(num_bigint::BigUint::from(5u8) << 32));
        assert_eq!(long.interpret(&question, &limits, &mut ()).unwrap_err().code, Code::TooLong);
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (a, b) = (bit("a"), bit("b"));
        let coin = |w: &Wire| Expr::state(w, &[r(1, 2), r(1, 2)]).unwrap();
        let bad = |e: Outcome<Expr>| assert_eq!(e.unwrap_err().code, Code::Malformed);
        bad(Expr::state(&a, &[r(1, 2), r(1, 3)]));
        bad(Expr::beside(vec![coin(&a), coin(&a)]));
        bad(Expr::then(vec![coin(&a), Expr::identity(&[b.clone()]).unwrap()]));
        bad(Expr::then(vec![coin(&a), Expr::identity(&[wire("a", &["1", "0"]).unwrap()]).unwrap()]));
        bad(Expr::then(vec![]));
        bad(Expr::pick(&[a.clone()], &[("c", "b")]));
        bad(Expr::pick(&[a.clone()], &[("c", "a"), ("c", "a")]));
        bad(Expr::repeat(coin(&a), 2));
        let expr = coin(&a);
        for (names, code) in [(vec!["b"], Code::UnknownOutput), (vec!["a", "a"], Code::Malformed), (vec![], Code::Malformed)] {
            assert_eq!(expr.places(&Question::about(&names)).unwrap_err().code, code);
        }
    }
}
