//! A follow-up. It was written after the decision table was fixed and the full run was done, and it
//! changes neither. It asks if the plans are still faster when the other side is made better in
//! ways that have nothing to do with a compiler.
//!
//! | way | what it does | what it does not do |
//! |---|---|---|
//! | `reached diagram` | the diagram of the library, made only from the tables that the question reaches | repeats, open inputs |
//! | `eliminate` | the same method as that diagram, in whole numbers, with its order found once | squaring; a step that is repeated is written out |
//! | `eliminate, squared` | the same, with equal steps squared in whole numbers | |
//! | `sliced, whole` | the baseline `sliced` in whole numbers, with one bottom for each layer | bounds, joining |
//! | `plan, whole` | the network of the plan, run in the same way. It is also written down and checked | |
//!
//! None of them but the last writes down why it is right. All answers are compared with the plan.
//! No answer is kept between uses. What is made once is: whole numbers for the tables that were
//! given, the order, and for `eliminate, squared` also the power of a step. A plan works that power
//! out again in each use, so squaring itself is best judged at one use.
//!
//! `follow DIR` goes through all cases, one process for each, and writes `DIR/follow.jsonl`. The
//! ways take turns, so a machine that gets busy slows all of them.

use crate::expr::{Expr, Flat, Op, What};
use crate::fixtures::{self, Case};
use crate::plan::{plain, q, refuse, Answer, Body, Code, Counts, Limits, Model, Net, Outcome, Plan, Question, Rule, Rules, FORMAT};
use crate::verify::{replay, Verdict};
use crate::{bench, finite, neural};
use iprob::{rat_int, rat_zero, Arrow, Cut, Diagram, Extreme, Rational, Regions, Space};
use num_bigint::BigInt;
use num_integer::Integer;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const SAMPLES: usize = 7;
const CALLS: usize = 100;
/// 100 uses are left out if all their samples together would take longer than this.
const ENOUGH: Duration = Duration::from_secs(30);

/// Whole numbers, and what each is to be divided by.
fn whole<'a>(numbers: impl Iterator<Item = &'a Rational> + Clone) -> (Vec<BigInt>, BigInt) {
    let under = numbers.clone().fold(BigInt::from(1), |c, x| if c.is_multiple_of(x.denom()) { c } else { c.lcm(x.denom()) });
    (numbers.map(|x| x.numer() * (&under / x.denom())).collect(), under)
}

// ------------------------------------------------------------------ finite models

/// A table over wires, the last varying fastest. It can have a wire twice.
struct Table {
    over: Vec<usize>,
    values: Vec<BigInt>,
}

/// A part of the model that is not worked out yet: what it reads, makes and does.
struct Part {
    from: Vec<usize>,
    to: Vec<usize>,
    what: What,
}

/// All parts of a model with a number for every wire.
#[derive(Default)]
struct Parts {
    sizes: Vec<usize>,
    parts: Vec<Part>,
}

impl Parts {
    fn wire(&mut self, size: usize) -> usize {
        self.sizes.push(size);
        self.sizes.len() - 1
    }

    /// Add an expression that reads the wires `at`. Gives the number of each wire of `flat`.
    fn add(&mut self, flat: &Flat, at: Vec<usize>, square: bool) -> Vec<usize> {
        let mut all = at;
        for node in &flat.nodes {
            let from: Vec<usize> = node.from.iter().map(|&w| all[w]).collect();
            match &node.what {
                What::Repeat(_, 0) => all.extend(from),
                What::Repeat(body, times) if !square => {
                    let body = body.flat();
                    let step = |at: Vec<usize>, _| {
                        let inside = self.add(&body, at, square);
                        body.outputs.iter().map(|&w| inside[w]).collect()
                    };
                    let to = (0..*times).fold(from, step);
                    all.extend(to);
                }
                what => {
                    let to: Vec<usize> = node.to.iter().map(|&w| self.wire(flat.wires[w].size())).collect();
                    all.extend(&to);
                    self.parts.push(Part { from, to, what: what.clone() });
                }
            }
        }
        all
    }
}

/// Which tables to multiply and which wire to add up, step by step.
struct Eliminate {
    sizes: Vec<usize>,
    tables: Vec<Table>,
    under: BigInt,
    /// The tables to multiply, by number, the wire to add up, and the wires that are left. The table
    /// that a step makes gets the next number.
    steps: Vec<(Vec<usize>, usize, Vec<usize>)>,
    last: Vec<usize>,
    keep: Vec<usize>,
}

impl Eliminate {
    /// Only parts that lead to `keep` are read, as the rows of all others add up to 1.
    fn new(all: Parts, keep: Vec<usize>, limits: &Limits) -> Outcome<Self> {
        let Parts { sizes, parts } = all;
        let size = |w: usize| sizes[w];
        let mut need: BTreeSet<usize> = keep.iter().copied().collect();
        let (mut tables, mut under) = (vec![], BigInt::from(1));
        for part in parts.iter().rev() {
            if part.to.iter().any(|w| need.contains(w)) {
                need.extend(&part.from);
                let (values, bottom) = match &part.what {
                    What::Table(arrow) => whole(arrow.kernel().rows().iter().flatten()),
                    What::Repeat(body, times) => power(body, *times, limits)?,
                };
                under *= bottom;
                tables.push(Table { over: [&part.from[..], &part.to].concat(), values });
            }
        }
        let mut shapes: Vec<BTreeSet<usize>> = tables.iter().map(|t: &Table| t.over.iter().copied().collect()).collect();
        let least = shapes.iter().map(|s| s.iter().map(|&w| size(w)).product()).max().unwrap_or(1);
        let mut near = finite::Near::new();
        let mut at: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (k, shape) in shapes.iter().enumerate() {
            for &w in shape {
                near.entry(w).or_default().extend(shape.iter().filter(|&&u| u != w));
                at.entry(w).or_default().insert(k);
            }
        }
        let hidden: Vec<usize> = near.keys().copied().filter(|w| !keep.contains(w)).collect();
        let mut steps = vec![];
        for wire in finite::order(&near, &hidden, least, size, limits)? {
            let with = at.remove(&wire).expect("a table has it");
            let left: BTreeSet<usize> = with.iter().flat_map(|&k| shapes[k].iter().copied()).filter(|&w| w != wire).collect();
            for w in &left {
                let tables = at.get_mut(w).expect("it is not added up yet");
                tables.retain(|k| !with.contains(k));
                tables.insert(shapes.len());
            }
            steps.push((with.into_iter().collect(), wire, left.iter().copied().collect()));
            shapes.push(left);
        }
        let used: BTreeSet<usize> = steps.iter().flat_map(|s: &(Vec<usize>, usize, Vec<usize>)| s.0.clone()).collect();
        let last = (0..tables.len() + steps.len()).filter(|k| !used.contains(k)).collect();
        Ok(Self { sizes, tables, under, steps, last, keep })
    }

    /// The table over `keep`, in whole numbers.
    fn run(&self) -> Vec<BigInt> {
        let mut made: Vec<Table> = vec![];
        for (with, wire, over) in &self.steps {
            let values = self.multiply(&made, with, over, Some(*wire));
            made.push(Table { over: over.clone(), values });
        }
        self.multiply(&made, &self.last, &self.keep, None)
    }

    fn multiply(&self, made: &[Table], with: &[usize], over: &[usize], inner: Option<usize>) -> Vec<BigInt> {
        let tables: Vec<&Table> = with.iter().map(|&k| self.tables.get(k).unwrap_or_else(|| &made[k - self.tables.len()])).collect();
        let all: Vec<usize> = over.iter().copied().chain(inner).collect();
        let sizes: Vec<usize> = all.iter().map(|&w| self.sizes[w]).collect();
        // how far one step in a wire moves in each table
        let stride = |t: &Table, w: usize| {
            let after = |k: usize| t.over[k + 1..].iter().map(|&u| self.sizes[u]).product::<usize>();
            (0..t.over.len()).filter(|&k| t.over[k] == w).map(after).sum::<usize>()
        };
        let strides: Vec<Vec<usize>> = tables.iter().map(|t| all.iter().map(|&w| stride(t, w)).collect()).collect();
        let each = inner.map_or(1, |w| self.sizes[w]);
        let zero = BigInt::from(0);
        let mut out = vec![zero.clone(); over.iter().map(|&w| self.sizes[w]).product()];
        let (mut at, mut places) = (vec![0; all.len()], vec![0; tables.len()]);
        for k in 0..out.len() * each {
            let mut entries = tables.iter().zip(&places).map(|(t, &p)| &t.values[p]);
            if entries.clone().all(|e| *e != zero) {
                let first = entries.next().cloned().unwrap_or_else(|| 1.into());
                out[k / each] += entries.fold(first, |a, b| a * b);
            }
            for w in (0..all.len()).rev() {
                at[w] += 1;
                let wrap = at[w] == sizes[w];
                for (place, s) in places.iter_mut().zip(&strides) {
                    *place = *place + s[w] - if wrap { s[w] * sizes[w] } else { 0 };
                }
                if !wrap {
                    break;
                }
                at[w] = 0;
            }
        }
        out
    }
}

/// Many equal steps as one table from the whole state to the whole state, by squaring.
fn power(body: &Expr, times: u64, limits: &Limits) -> Outcome<(Vec<BigInt>, BigInt)> {
    let flat = body.flat();
    let mut parts = Parts::default();
    let from: Vec<usize> = flat.wires[..flat.inputs].iter().map(|w| parts.wire(w.size())).collect();
    let all = parts.add(&flat, from.clone(), true);
    // an output can be an input or be there twice, so each gets a wire of its own
    let mut keep = from;
    for w in flat.outputs.iter().map(|&w| all[w]) {
        let n = parts.sizes[w];
        let own = parts.wire(n);
        let same = |x: usize| (0..n).map(|y| rat_int((x == y) as i64)).collect();
        let space = |name| Space::numbered(name, n);
        let copy = Arrow::new(&space("a")?, &space("b")?, &(0..n).map(same).collect::<Vec<_>>())?;
        parts.parts.push(Part { from: vec![w], to: vec![own], what: What::Table(Arc::new(copy)) });
        keep.push(own);
    }
    let points: usize = flat.wires[..flat.inputs].iter().map(|w| w.size()).product();
    if points * points > limits.entries {
        return refuse(Code::TooLarge, format!("a step over {points} points"));
    }
    let step = Eliminate::new(parts, keep, limits)?;
    let product = |a: &[BigInt], b: &[BigInt]| -> Vec<BigInt> {
        let cell = |k: usize| (0..points).map(|m| &a[k / points * points + m] * &b[m * points + k % points]).sum();
        (0..points * points).map(cell).collect()
    };
    let (mut square, mut done, mut left) = (step.run(), None::<Vec<BigInt>>, times);
    loop {
        if left & 1 == 1 {
            done = Some(done.map_or_else(|| square.clone(), |d| product(&d, &square)));
        }
        left >>= 1;
        if left == 0 {
            break;
        }
        square = product(&square, &square);
    }
    let under = step.under.pow(u32::try_from(times).expect("the numbers would be far too long"));
    Ok((done.expect("there is a step"), under))
}

type Outputs = Vec<(String, usize)>;

fn wanted(expr: &Expr, question: &Question, flat: &Flat) -> Outcome<Outputs> {
    Ok(question.outputs.iter().cloned().zip(expr.places(question)?.iter().map(|&k| flat.outputs[k])).collect())
}

fn eliminate<'a>(expr: &Expr, question: &Question, square: bool, limits: &'a Limits) -> Outcome<Use<'a>> {
    let mut flat = expr.flat();
    let mut parts = Parts::default();
    let from: Vec<usize> = flat.wires[..flat.inputs].iter().map(|w| parts.wire(w.size())).collect();
    let all = parts.add(&flat, from.clone(), square);
    let outputs: Outputs = wanted(expr, question, &flat)?.into_iter().map(|(n, w)| (n, all[w])).collect();
    // the answer is laid out by the numbers used here
    let name = |w: usize| all.iter().position(|&a| a == w).map(|k| flat.wires[k].clone());
    flat.wires = (0..parts.sizes.len()).map(|w| name(w).map_or_else(|| Space::numbered("inside", parts.sizes[w]), Ok)).collect::<Result<_, _>>()?;
    let mut need: BTreeSet<usize> = outputs.iter().map(|o| o.1).collect();
    for part in parts.parts.iter().rev().filter(|_| !from.is_empty()) {
        if part.to.iter().any(|w| need.contains(w)) {
            need.extend(&part.from);
        }
    }
    let made: BTreeSet<usize> = outputs.iter().map(|o| o.1).filter(|w| !from.contains(w)).collect();
    // an input that is only asked for by name is in no table
    let read = from.iter().filter(|w| need.contains(w) && !made.is_empty());
    let keep: Vec<usize> = read.chain(&made).copied().collect();
    let ready = Eliminate::new(parts, keep, limits)?;
    Ok(Box::new(move |_| {
        let values: Vec<Rational> = ready.run().into_iter().map(|x| Rational::new(x, ready.under.clone())).collect();
        Ok(Out::Answer(flat.lay_out(&ready.keep, &values, &outputs, limits)?))
    }))
}

/// As `Expr::diagram`, but it knows the question. For models of plain tables with one output each.
fn reached_diagram<'a>(expr: &Expr, question: &Question, limits: &'a Limits) -> Outcome<Use<'a>> {
    let flat = expr.flat();
    let outputs = wanted(expr, question, &flat)?;
    let mut need: BTreeSet<usize> = outputs.iter().map(|o| o.1).collect();
    let mut kept = vec![];
    for node in flat.nodes.iter().rev() {
        if flat.inputs == 0 && !node.to.iter().any(|w| need.contains(w)) {
            continue;
        }
        let (What::Table(arrow), [to]) = (&node.what, &node.to[..]) else { return refuse(Code::Unsupported, "only for tables with one output") };
        if flat.inputs > 0 || node.from.iter().collect::<BTreeSet<_>>().len() < node.from.len() {
            return refuse(Code::Unsupported, "only for models without inputs, and tables that read each wire once");
        }
        need.extend(&node.from);
        kept.push((arrow, &node.from, *to));
    }
    let name = |w: usize| format!("w{w}");
    let mut diagram = Diagram::new();
    for (arrow, from, to) in kept.into_iter().rev() {
        let labels: Vec<String> = (0..flat.wires[to].size()).map(|k| k.to_string()).collect();
        let space = Space::new(&name(to), &labels.iter().map(String::as_str).collect::<Vec<_>>())?;
        let causes: Vec<String> = from.iter().map(|&w| name(w)).collect();
        diagram = diagram.with(&space, &causes.iter().map(String::as_str).collect::<Vec<_>>(), arrow.kernel().rows())?;
    }
    let over: Vec<usize> = outputs.iter().map(|o| o.1).collect::<BTreeSet<_>>().into_iter().collect();
    let names: Vec<String> = over.iter().map(|&w| name(w)).collect();
    Ok(Box::new(move |_| {
        let found = diagram.joint(&names.iter().map(String::as_str).collect::<Vec<_>>())?;
        Ok(Out::Answer(flat.lay_out(&over, &found.kernel().rows().concat(), &outputs, limits)?))
    }))
}

// ------------------------------------------------------------------ networks

/// A layer in whole numbers: for each unit its weights that are not 0, its shift, and whether it
/// bends. All are to be divided by `under`.
struct Layer {
    units: Vec<(Vec<(usize, BigInt)>, BigInt, bool)>,
    under: BigInt,
}

impl Layer {
    fn new(weights: &[Vec<Rational>], plus: &[Rational], bend: impl Fn(usize) -> bool) -> Self {
        let (all, under) = whole(weights.iter().flatten().chain(plus));
        let wide = weights.first().map_or(0, Vec::len);
        let row = |u: usize| all[u * wide..(u + 1) * wide].iter().cloned().enumerate().filter(|(_, w)| *w != BigInt::from(0)).collect();
        Self { units: (0..plus.len()).map(|u| (row(u), all[weights.len() * wide + u].clone(), bend(u))).collect(), under }
    }
}

fn in_whole_numbers<'a>(layers: Vec<Layer>, places: Vec<usize>, ranges: Vec<(Rational, Rational)>, case: &'a Case) -> Use<'a> {
    Box::new(move |k| {
        let x = &case.points[k % case.points.len()];
        if x.iter().zip(&ranges).any(|(x, (low, high))| x < low || x > high) {
            return refuse(Code::OutsideBox, "the point is outside the box");
        }
        let zero = BigInt::from(0);
        let (mut now, mut under) = whole(x.iter());
        for layer in &layers {
            let unit = |(weights, plus, bend): &(Vec<(usize, BigInt)>, BigInt, bool)| {
                let read = weights.iter().filter(|(k, _)| now[*k] != zero);
                let sum = read.fold(plus * &under, |sum, (k, w)| sum + w * &now[*k]);
                if *bend && sum < zero { zero.clone() } else { sum }
            };
            now = layer.units.iter().map(unit).collect();
            under *= &layer.under;
        }
        Ok(Out::Values(places.iter().map(|&k| Rational::new(now[k].clone(), under.clone())).collect()))
    })
}

fn sliced_whole<'a>(net: &Net, case: &'a Case) -> Outcome<Use<'a>> {
    let (wanted, ranges) = net.places(&case.question)?;
    let small = fixtures::reached(net, &wanted)?;
    let last = small.layers().len() - 1;
    let layers = small.layers().iter().enumerate().map(|(l, (weights, plus))| Layer::new(weights, plus, |_| l < last)).collect();
    Ok(in_whole_numbers(layers, (0..wanted.len()).collect(), ranges, case))
}

fn plan_whole<'a>(net: &Net, case: &'a Case, limits: &Limits) -> Outcome<Use<'a>> {
    let ranges = net.places(&case.question)?.1;
    let (plan, _) = neural::compile(net, &case.question, &Rules::all(), limits)?;
    let Body::Network(body) = plan.body else { unreachable!("it is a network") };
    let units = &body.layers.last().expect("there is a layer").units;
    let places = body.outputs.iter().map(|o| units.iter().position(|u| *u == o.1).expect("it is kept")).collect();
    let layers = body.layers.iter().map(|l| Layer::new(&plain(&l.weights), &l.plus.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), |u| l.bend[u])).collect();
    Ok(in_whole_numbers(layers, places, ranges, case))
}

// ------------------------------------------------------------------ all ways, side by side

enum Out {
    Answer(Answer),
    Values(Vec<Rational>),
}

/// A way that is ready. Call number `k` of a network is at point `k`, and round again.
type Use<'a> = Box<dyn Fn(usize) -> Outcome<Out> + 'a>;

struct Way<'a> {
    name: &'static str,
    /// Whether it is written down and checked.
    proven: bool,
    ready: Box<dyn Fn() -> Outcome<Use<'a>> + 'a>,
}

fn ways<'a>(case: &'a Case, limits: &'a Limits) -> Vec<Way<'a>> {
    let way = |name, proven, ready| Way { name, proven, ready };
    match &case.model {
        Model::Finite(expr) => {
            let ask = &case.question;
            let plan = move || -> Outcome<Use<'a>> {
                let ready = finite::compile(black_box(expr), ask, &Rules::all(), limits)?.1;
                Ok(Box::new(move |_| Ok(Out::Answer(ready.run(&mut ())?))))
            };
            let mut out = vec![
                way("plan", true, Box::new(plan)),
                way("eliminate", false, Box::new(move || eliminate(black_box(expr), ask, false, limits))),
                way("reached diagram", false, Box::new(move || reached_diagram(black_box(expr), ask, limits))),
            ];
            if expr.flat().nodes.iter().any(|n| matches!(n.what, What::Repeat(..))) {
                out.push(way("eliminate, squared", false, Box::new(move || eliminate(black_box(expr), ask, true, limits))));
            }
            out
        }
        Model::Network(net) => {
            let plan = move || -> Outcome<Use<'a>> {
                let ready = neural::compile(black_box(net), &case.question, &Rules::all(), limits)?.1;
                Ok(Box::new(move |k| Ok(Out::Values(ready.run(&case.points[k % case.points.len()], &mut ())?))))
            };
            vec![
                way("plan", true, Box::new(plan)),
                way("sliced, whole", false, Box::new(move || sliced_whole(black_box(net), case))),
                way("plan, whole", true, Box::new(move || plan_whole(black_box(net), case, limits))),
            ]
        }
    }
}

/// The whole answer: for a network that at all points.
fn answer(case: &Case, now: &Use) -> Outcome<Answer> {
    let values = |k| match now(k)? {
        Out::Values(values) => Ok(values),
        Out::Answer(_) => refuse(Code::Malformed, "a table for a network"),
    };
    match &case.model {
        Model::Finite(_) => match now(0)? {
            Out::Answer(answer) => Ok(answer),
            Out::Values(_) => refuse(Code::Malformed, "no names"),
        },
        Model::Network(_) => {
            let all = (0..case.points.len()).map(values).collect::<Outcome<Vec<_>>>()?;
            Ok(Answer::Points { outputs: case.question.outputs.clone(), points: q(&case.points), values: q(&all) })
        }
    }
}

fn clock<T>(work: impl FnOnce() -> Outcome<T>) -> Outcome<(u64, T)> {
    let start = Instant::now();
    let done = black_box(work()?);
    Ok((start.elapsed().as_nanos() as u64, done))
}

/// The middle of the samples, with the lowest and the highest.
fn middle(samples: impl Iterator<Item = u64>) -> Value {
    let mut all: Vec<u64> = samples.collect();
    all.sort();
    if all.is_empty() { Value::Null } else { json!([all[0], all[all.len() / 2], all[all.len() - 1]]) }
}

/// One case on all ways, for a process of its own. Prints one line: totals in nanoseconds, each
/// as lowest, middle and highest.
pub fn measure(id: &str) -> Outcome<()> {
    let limits = Limits::default();
    let Some(case) = fixtures::case(id) else { return refuse(Code::Malformed, format!("there is no case `{id}`")) };
    // what is written down is the same for `plan` and `plan, whole`
    let (plan, right) = match &case.model {
        Model::Finite(expr) => {
            let (plan, ready) = finite::compile(expr, &case.question, &Rules::all(), &limits)?;
            let mut counts = Counts::default();
            let answer = ready.run(&mut counts)?;
            (Plan { observed: Some(counts), ..plan }, answer)
        }
        Model::Network(net) => {
            let (plan, ready) = neural::compile(net, &case.question, &Rules::all(), &limits)?;
            let mut counts = Counts::default();
            let values = case.points.iter().map(|x| ready.run(x, &mut counts)).collect::<Outcome<Vec<_>>>()?;
            (Plan { observed: Some(counts), ..plan }, Answer::Points { outputs: case.question.outputs.clone(), points: q(&case.points), values: q(&values) })
        }
    };
    let proof = || json!({ "format": FORMAT, "model": case.model.to_json(), "question": case.question, "plan": plan, "answer": right });
    let (mut able, mut lines) = (vec![], vec![]);
    for way in ways(&case, &limits) {
        match (way.ready)().and_then(|now| answer(&case, &now)) {
            Ok(found) => match right.differs(&found) {
                None => able.push(way),
                Some(why) => return refuse(Code::Malformed, format!("{id}: {} is wrong: {why}", way.name)),
            },
            Err(why) => lines.push(json!({ "way": way.name, "refused": why })),
        }
    }
    // ready, write, to text and back, check, one use
    let mut parts: Vec<Vec<[u64; 5]>> = vec![vec![]; able.len()];
    for k in 0..SAMPLES {
        for (way, parts) in able.iter().zip(&mut parts) {
            let (ready, now) = clock(|| (way.ready)())?;
            let (mut write, mut read, mut check) = (0, 0, 0);
            if way.proven {
                let (took, made) = clock(|| Ok(proof()))?;
                let (text, back) = clock(|| Ok(serde_json::from_str::<Value>(&made.to_string())?))?;
                let (checked, verdict) = clock(|| Ok(replay(&back)))?;
                if !matches!(verdict, Verdict::Accepted(_)) {
                    return refuse(Code::Malformed, format!("{id}: {verdict:?}"));
                }
                (write, read, check) = (took, text, checked);
            }
            parts.push([ready, write, read, check, clock(|| now(k))?.0]);
        }
    }
    for (way, parts) in able.iter().zip(&parts) {
        let mut one: Vec<u64> = parts.iter().map(|p| p[4]).collect();
        one.sort();
        let mut hundred = vec![];
        if Duration::from_nanos(one[SAMPLES / 2]) * (SAMPLES * CALLS) as u32 <= ENOUGH {
            let now = (way.ready)()?;
            for _ in 0..SAMPLES {
                hundred.push(clock(|| (0..CALLS).try_for_each(|k| now(k).map(|out| drop(black_box(out)))))?.0);
            }
        }
        // the same parts as in the run, without the text, which is given on its own
        let total = |uses: &[u64], checking: bool| {
            middle(uses.iter().zip(parts).map(|(use_, p)| p[0] + use_ + if checking { p[1] + p[3] } else { 0 }))
        };
        let ones: Vec<u64> = parts.iter().map(|p| p[4]).collect();
        let mut line = json!({ "way": way.name, "one": total(&ones, true), "hundred": total(&hundred, true) });
        if way.proven {
            line["one_unchecked"] = total(&ones, false);
            line["hundred_unchecked"] = total(&hundred, false);
            line["text"] = middle(parts.iter().map(|p| p[2]));
        }
        lines.push(line);
    }
    println!("{}", json!({ "id": id, "ways": lines }));
    Ok(())
}

/// Every case but the coins, and then two questions that are not about time.
pub fn follow(directory: &Path) -> Outcome<()> {
    let file = directory.join("follow.jsonl");
    let old = std::fs::read_to_string(&file).unwrap_or_default();
    let done: BTreeSet<String> = old.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()?["id"].as_str().map(str::to_string)).collect();
    let mut out = std::fs::OpenOptions::new().append(true).create(true).open(&file)?;
    let ids = fixtures::ids().into_iter().filter(|id| !id.starts_with("coins") && !done.contains(id));
    let mut bad = 0;
    for id in ids {
        match bench::process(directory, &id, TOGETHER)? {
            Ok(line) => out.write_all(line.as_bytes())?,
            Err((status, why)) => {
                println!("{id}: {status:?}: {why}");
                bad += 1;
            }
        }
    }
    ["working.out", "working.err"].iter().for_each(|name| drop(std::fs::remove_file(directory.join(name))));
    if !old.contains("\"written_out\"") {
        for width in [15, 64, 1_024] {
            writeln!(out, "{}", written_out(width)?)?;
        }
        for (about, ask) in [("network/stable/w4", "both"), ("network/mixed/w4", "both"), ("network/ambiguous/w4", "both"), ("fitted/switches/w2", "whole"), ("fitted/switches/w3", "whole"), ("fitted/switches/w4", "whole"), ("fitted/switches/w4", "corner")] {
            writeln!(out, "{}", stable(about, ask)?)?;
        }
    }
    if bad > 0 { refuse(Code::Malformed, format!("{bad} cases did not work")) } else { Ok(()) }
}

/// What `measure` is given instead of a path.
pub const TOGETHER: &str = "stronger ways";

/// The same equal steps as one `repeat` and written one after the other.
fn written_out(width: u64) -> Outcome<Value> {
    let case = fixtures::case(&format!("repeat/plain/w{width}/s1/end")).expect("it is a case");
    let Model::Finite(expr) = &case.model else { unreachable!("it is finite") };
    let Op::Then(steps) = expr.op() else { unreachable!("a start and then steps") };
    let flat = steps.iter().flat_map(|step| match step.op() {
        Op::Repeat(body, times) => vec![(**body).clone(); *times as usize],
        _ => vec![step.clone()],
    });
    let look = |expr: &Expr| -> Outcome<Value> {
        let (plan, ready) = finite::compile(expr, &case.question, &Rules::all(), &Limits::default())?;
        let mut counts = Counts::default();
        ready.run(&mut counts)?;
        Ok(json!({ "squared": plan.steps.iter().any(|s| s.rule == Rule::Square), "multiplications": counts.multiplications, "compositions": counts.compositions }))
    };
    Ok(json!({ "written_out": width, "as_repeat": look(expr)?, "one_by_one": look(&Expr::then(flat.collect())?)? }))
}

/// How many hidden units never change sign on the box, by all regions of the network, and how many
/// of them the bounds of the planner find. Over the five seeds.
fn stable(about: &str, ask: &str) -> Outcome<Value> {
    let (mut units, mut truly, mut found) = (0, 0, 0);
    for seed in 1..=5 {
        let case = fixtures::case(&format!("{about}/s{seed}/{ask}")).expect("it is a case");
        let Model::Network(net) = &case.model else { unreachable!("it is a network") };
        let inside = Cut::within(&net.places(&case.question)?.1);
        let Body::Network(body) = neural::compile(net, &case.question, &Rules::all(), &Limits::default())?.0.body else { unreachable!("it is a network") };
        let layers = net.network.layers();
        let one_sided = |low: &Rational, high: &Rational| *low >= rat_zero() || *high <= rat_zero();
        for l in 0..layers.len() - 1 {
            let names: Vec<String> = (0..layers[l].1.len()).map(|u| format!("unit {u}")).collect();
            let from: Vec<&str> = net.from.iter().map(String::as_str).collect();
            // up to this layer, whose units are then the outputs and do not bend
            let regions = Regions::network(&from, &names.iter().map(String::as_str).collect::<Vec<_>>(), &layers[..=l])?;
            for (name, (low, high)) in names.iter().zip(&body.bounds[l]) {
                let (Extreme::Is { value: least, .. }, Extreme::Is { value: most, .. }) = (regions.lowest(name, &inside)?, regions.highest(name, &inside)?) else {
                    return refuse(Code::Malformed, "a unit has no end on the box");
                };
                units += 1;
                truly += one_sided(&least, &most) as u64;
                found += one_sided(&low.0, &high.0) as u64;
            }
        }
    }
    Ok(json!({ "stable": format!("{about}/{ask}"), "units": units, "never_change_sign": truly, "found": found }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each way gives the answer of the plan, or says that it cannot do the case.
    #[test]
    fn stronger_ways_agree_with_the_plan() {
        let limits = Limits::default();
        let mut agree: BTreeMap<&str, usize> = BTreeMap::new();
        for case in fixtures::small() {
            let all = ways(&case, &limits);
            let right = answer(&case, &(all[0].ready)().unwrap()).unwrap();
            for way in &all[1..] {
                match (way.ready)() {
                    Ok(now) => {
                        assert_eq!(right.differs(&answer(&case, &now).unwrap()), None, "{} {}", case.id, way.name);
                        *agree.entry(way.name).or_default() += 1;
                    }
                    Err(why) => assert_eq!((way.name, why.code), ("reached diagram", Code::Unsupported), "{}: {why}", case.id),
                }
            }
        }
        assert_eq!(agree.len(), 5, "{agree:?}");
    }

    /// Squaring needs a `repeat` from the caller. Equal steps one after the other are not found.
    #[test]
    fn steps_that_are_written_out_are_not_squared() {
        let found = written_out(64).unwrap();
        assert_eq!((&found["as_repeat"]["squared"], &found["one_by_one"]["squared"]), (&json!(true), &json!(false)));
        assert_eq!((&found["as_repeat"]["compositions"], &found["one_by_one"]["compositions"]), (&json!(7), &json!(0)));
    }
}
