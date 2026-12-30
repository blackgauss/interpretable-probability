//! Find a short way to answer one question about a finite computation, and do it.
//!
//! It goes back from what is asked to see which nodes are needed, adds up each wire once every
//! table that has it is there, and does a `repeat` one by one or by squaring. All choices are
//! made from the wiring and the shapes, never from the numbers in the tables.

use crate::expr::{Expr, Flat, What};
use crate::plan::{common_bits, digits, log2_up, refuse, Answer, Body, Code, Declined, Estimate, FiniteBody, Limits, Make, Meter, Method, Outcome, Plan, Premise, Question, Rule, Rules, Size, Step};
use crate::repeat;
use iprob::{rat_one, rat_zero, Rational};
use std::collections::{BTreeMap, BTreeSet};

/// Which numbers of a row are above 0. The other example that looks at this has it too.
#[allow(dead_code)]
#[path = "../relations/support.rs"]
mod support;

/// Everything that a run needs from the model, so that a plan can be used again without it.
pub struct Ready {
    flat: Flat,
    body: FiniteBody,
    /// The tables of the nodes that are kept, by node.
    tables: BTreeMap<usize, Vec<Rational>>,
    /// One step of each `repeat` that is kept, by node.
    steps: BTreeMap<usize, Ready>,
    limits: Limits,
}

/// Plan a question and get ready to run it. This is all the work that is done once.
pub fn compile(expr: &Expr, question: &Question, rules: &Rules, limits: &Limits) -> Outcome<(Plan, Ready)> {
    let places = expr.places(question)?;
    let part = Part::new(expr.flat());
    let outputs: Vec<(String, usize)> = question.outputs.iter().cloned().zip(places.iter().map(|&k| part.flat.outputs[k])).collect();
    let no_rules = part.plan(&outputs, &Rules::none(), limits, &[])?.cost;
    let Found { body, steps, declined, cost: estimate } = part.plan(&outputs, rules, limits, &[])?;
    limits.allow(&estimate)?;
    let (_, answer) = part.flat.answer_size(body.make.last().map_or(&[], Make::over), &outputs);
    if answer > Size::of(limits.entries) {
        return refuse(Code::TooLarge, format!("the answer alone has {answer} numbers"));
    }
    let plan = Plan { question: question.clone(), rules: rules.clone(), steps, declined, body: Body::Finite(body.clone()), no_rules, estimate, observed: None };
    Ok((plan, load(part.flat, body, limits)?))
}

/// Get ready to run a plan that is there already. Check it first if it comes from a file.
pub fn ready(expr: &Expr, plan: &Plan, limits: &Limits) -> Outcome<Ready> {
    let Body::Finite(body) = &plan.body else {
        return refuse(Code::Malformed, "this plan is for a network");
    };
    limits.allow(&plan.estimate)?;
    load(expr.flat(), body.clone(), limits)
}

fn load(flat: Flat, body: FiniteBody, limits: &Limits) -> Outcome<Ready> {
    let (mut tables, mut steps) = (BTreeMap::new(), BTreeMap::new());
    for make in &body.make {
        match make {
            Make::Node { node, .. } => match flat.nodes.get(*node).map(|n| &n.what) {
                Some(What::Table(arrow)) => drop(tables.insert(*node, arrow.kernel().rows().concat())),
                _ => return refuse(Code::Malformed, format!("node {node} is not a table")),
            },
            Make::Repeat { node, method, body, .. } => match flat.nodes.get(*node).map(|n| &n.what) {
                Some(What::Repeat(step, times)) if *times > 1 || *method == Method::OneByOne => {
                    steps.insert(*node, load(step.flat(), body.clone(), limits)?);
                }
                _ => return refuse(Code::Malformed, format!("node {node} is not a `repeat`, or has too few steps to square")),
            },
            Make::Combine { .. } => {}
        }
    }
    Ok(Ready { flat, body, tables, steps, limits: limits.clone() })
}

/// A model, or one step of a `repeat`, with what is worked out only once for all plans.
struct Part {
    flat: Flat,
    /// [`Estimate::bits`] of every table, and 0 for a `repeat`.
    bits: Vec<u64>,
    /// One step of each `repeat`, by node.
    steps: BTreeMap<usize, Part>,
}

/// What came of planning a [`Part`].
struct Found {
    body: FiniteBody,
    steps: Vec<Step>,
    declined: Vec<Declined>,
    cost: Estimate,
}

/// The planned step of each `repeat`, and what doing it once costs.
type Once = BTreeMap<usize, (FiniteBody, Estimate)>;

/// With more `repeat`s than this, they are all carried or none is.
const MOST_TRIED: usize = 8;

impl Part {
    fn new(flat: Flat) -> Self {
        let bits = |what: &What| match what {
            What::Table(arrow) => common_bits(arrow.kernel().rows().iter().flatten()),
            What::Repeat(..) => 0,
        };
        let step = |(k, what): (usize, &What)| match what {
            What::Table(_) => None,
            What::Repeat(step, _) => Some((k, Part::new(step.flat()))),
        };
        let bits = flat.nodes.iter().map(|n| bits(&n.what)).collect();
        let steps = flat.nodes.iter().map(|n| &n.what).enumerate().filter_map(step).collect();
        Self { flat, bits, steps }
    }

    fn plan(&self, outputs: &[(String, usize)], rules: &Rules, limits: &Limits, within: &[usize]) -> Outcome<Found> {
        let flat = &self.flat;
        let (mut steps, mut declined) = (vec![], vec![]);

        // Go back from what is wanted. A node is needed if any of its outcomes is.
        let mut needed: BTreeSet<usize> = outputs.iter().map(|o| o.1).collect();
        let mut kept = vec![];
        for (k, node) in flat.nodes.iter().enumerate().rev() {
            if !rules.has(Rule::DropUnused) || node.to.iter().any(|w| needed.contains(w)) {
                needed.extend(&node.from);
                kept.push(k);
            }
        }
        kept.reverse();
        let dropped: Vec<usize> = (0..flat.nodes.len()).filter(|k| kept.binary_search(k).is_err()).collect();
        if !dropped.is_empty() {
            let wires: Vec<usize> = dropped.iter().flat_map(|&k| flat.nodes[k].to.clone()).collect();
            let mut premises: Vec<Premise> = dropped.iter().map(|&node| Premise::Normalized { node }).collect();
            premises.extend(wires.iter().map(|&wire| Premise::Unused { wire }));
            steps.push(Step { rule: Rule::DropUnused, within: within.to_vec(), nodes: dropped, wires, units: vec![], premises, saves: None });
        }
        if rules.has(Rule::DropUnused) && !kept.is_empty() {
            let why = "they are asked for, or a table that is kept reads them".into();
            declined.push(Declined { rule: Rule::DropUnused, within: within.to_vec(), nodes: kept.clone(), units: vec![], why });
        }

        // One step of each `repeat`, for all that it makes, however it is used later.
        let mut once = Once::new();
        for &k in &kept {
            if let Some(step) = self.steps.get(&k) {
                let all: Vec<(String, usize)> = flat.nodes[k].to.iter().map(|&w| flat.wires[w].name()).zip(step.flat.outputs.iter().copied()).collect();
                let found = step.plan(&all, rules, limits, &[within, &[k]].concat())?;
                steps.extend(found.steps);
                declined.extend(found.declined);
                once.insert(k, (found.body, found.cost));
            }
        }

        // A distribution can be carried through the steps of a `repeat`, or the table of all the
        // steps made first. Which is better depends on what else is there, so try.
        let attempt = |carried: &BTreeSet<usize>| -> Outcome<Found> {
            let mut build = Build::new(flat, &kept, outputs, rules, &once, within);
            for &node in carried {
                build.carry(node, limits)?;
            }
            let (body, steps, declined) = build.finish(limits)?;
            let cost = cost(flat, &body, &self.bits, &once);
            Ok(Found { body, steps, declined, cost })
        };
        let better = |a: &Outcome<Found>, b: &Outcome<Found>| {
            let rank = |f: &Outcome<Found>| match f {
                Ok(f) => (limits.allow(&f.cost).is_err(), Some((f.cost.multiplications.clone(), f.cost.peak_entries.clone()))),
                Err(_) => (true, None),
            };
            match (rank(a), rank(b)) {
                ((x, Some(p)), (y, Some(q))) => (x, p) < (y, q),
                ((_, p), (_, q)) => p.is_some() && q.is_none(),
            }
        };
        let mut carried = BTreeSet::new();
        let mut best = attempt(&carried);
        if rules.has(Rule::SumEarly) && !once.is_empty() {
            let all: BTreeSet<usize> = once.keys().copied().collect();
            let found = attempt(&all);
            if better(&found, &best) {
                (carried, best) = (all.clone(), found);
            }
            for k in all.iter().filter(|_| (2..=MOST_TRIED).contains(&all.len())) {
                let mut other = carried.clone();
                if !other.remove(k) {
                    other.insert(*k);
                }
                let found = attempt(&other);
                if better(&found, &best) {
                    (carried, best) = (other, found);
                }
            }
        }
        let best = best?;
        steps.extend(best.steps);
        declined.extend(best.declined);
        Ok(Found { steps, declined, ..best })
    }
}

pub type Near = BTreeMap<usize, BTreeSet<usize>>;

/// The order in which to add up the `hidden` wires, given which wires share a table. The answer
/// is the same for every order, but the work can double with each wire if it is a bad one.
///
/// Finding the best order is too hard, so this tries the four rules that the library has in
/// `eliminate.rs`, where they cannot be called from here, and keeps the one with the smallest
/// largest product, and then the least work. It stops when no order can have a smaller one:
/// every table is part of some product, so `least`, the size of the largest, is a lower limit.
/// An order is given up at a table over the limit.
pub fn order(near: &Near, hidden: &[usize], least: usize, size: impl Fn(usize) -> usize, limits: &Limits) -> Outcome<Vec<usize>> {
    let table = |near: &Near, w: usize| near[&w].iter().fold(size(w), |n, &u| n.saturating_mul(size(u)));
    // how many wires would share a table that did not before
    let new = |near: &Near, w: usize| near[&w].iter().map(|u| near[&w].difference(&near[u]).count() - 1).sum::<usize>();
    let outwards = || {
        let (mut out, mut met) = (vec![], BTreeSet::new());
        for &start in near.keys() {
            let mut next = out.len();
            if met.insert(start) {
                out.push(start);
            }
            while next < out.len() {
                let w = out[next];
                out.extend(near[&w].iter().filter(|&&u| met.insert(u)));
                next += 1;
            }
        }
        out.into_iter().zip(0..).collect::<BTreeMap<usize, usize>>()
    };
    let attempt = |rule: usize| -> Result<(usize, usize, Vec<usize>), usize> {
        let steps = if rule == 3 { outwards() } else { BTreeMap::new() };
        let mut near = near.clone();
        let rank = |near: &Near, w: usize| match rule {
            0 => (table(near, w), w),
            1 => (new(near, w), table(near, w)),
            2 => (w, 0),
            _ => (steps[&w], 0),
        };
        let mut ranks: BTreeMap<usize, (usize, usize)> = hidden.iter().map(|&w| (w, rank(&near, w))).collect();
        let mut queue: BTreeSet<((usize, usize), usize)> = ranks.iter().map(|(&w, &r)| (r, w)).collect();
        let (mut largest, mut work, mut out) = (1, 0usize, vec![]);
        while let Some((_, w)) = queue.pop_first() {
            let cells = table(&near, w);
            // the table that is made does not have the wire itself any more
            if cells / size(w) > limits.entries {
                return Err(cells / size(w));
            }
            largest = largest.max(cells);
            work = work.saturating_add(cells);
            let around = near.remove(&w).expect("it is not added up yet");
            for u in &around {
                let n = near.get_mut(u).expect("it is still there");
                n.extend(around.iter().filter(|v| *v != u));
                n.remove(&w);
            }
            // which of the others now have another place in the queue
            let changed: BTreeSet<usize> = match rule {
                0 => around,
                1 => around.iter().flat_map(|u| near[u].iter().copied()).chain(around.iter().copied()).collect(),
                _ => BTreeSet::new(),
            };
            for u in changed {
                if let Some(old) = ranks.get_mut(&u).filter(|_| u != w) {
                    let now = rank(&near, u);
                    if now != *old {
                        queue.remove(&(*old, u));
                        queue.insert((now, u));
                        *old = now;
                    }
                }
            }
            ranks.remove(&w);
            out.push(w);
        }
        Ok((largest, work, out))
    };
    let mut best: Option<(usize, usize, Vec<usize>)> = None;
    let mut over = usize::MAX;
    for rule in 0..4 {
        match attempt(rule) {
            Ok(found) if best.as_ref().is_none_or(|b| (found.0, found.1) < (b.0, b.1)) => best = Some(found),
            Ok(_) => {}
            Err(entries) => over = over.min(entries),
        }
        if best.as_ref().is_some_and(|b| b.0 <= least) {
            break;
        }
    }
    match best {
        Some(best) => Ok(best.2),
        None => refuse(Code::TooLarge, format!("each order that was tried needs a table of at least {over} numbers; the limit is {}", limits.entries)),
    }
}

/// A table that is not used yet.
struct Table {
    over: Vec<usize>,
    /// Its place in [`FiniteBody::make`], or the `repeat` it will be when it is needed.
    place: Result<usize, usize>,
}

/// A plan that is being put together.
struct Build<'a> {
    flat: &'a Flat,
    once: &'a Once,
    rules: &'a Rules,
    within: &'a [usize],
    outputs: &'a [(String, usize)],
    make: Vec<Make>,
    steps: Vec<Step>,
    declined: Vec<Declined>,
    /// The tables that are not used yet, in the order in which they came up.
    tables: BTreeMap<usize, Table>,
    count: usize,
    /// Which of them have each wire.
    having: Near,
    /// The node that makes each wire, if it is kept.
    maker: BTreeMap<usize, usize>,
}

impl<'a> Build<'a> {
    /// Start with the tables of the kept nodes.
    fn new(flat: &'a Flat, kept: &[usize], outputs: &'a [(String, usize)], rules: &'a Rules, once: &'a Once, within: &'a [usize]) -> Self {
        let maker = kept.iter().flat_map(|&k| flat.nodes[k].to.iter().map(move |&w| (w, k))).collect();
        let mut out = Self { flat, once, rules, within, outputs, make: vec![], steps: vec![], declined: vec![], tables: BTreeMap::new(), count: 0, having: Near::new(), maker };
        for &node in kept {
            let over = distinct(flat.nodes[node].from.iter().chain(&flat.nodes[node].to));
            let place = if once.contains_key(&node) {
                Err(node)
            } else {
                out.make.push(Make::Node { node, over: over.clone() });
                Ok(out.make.len() - 1)
            };
            out.add(over, place);
        }
        out
    }

    fn add(&mut self, over: Vec<usize>, place: Result<usize, usize>) -> usize {
        for &w in &over {
            self.having.entry(w).or_default().insert(self.count);
        }
        self.tables.insert(self.count, Table { over, place });
        self.count += 1;
        self.count - 1
    }

    /// Use up a table.
    fn take(&mut self, t: usize) -> Table {
        let table = self.tables.remove(&t).expect("a table is used once");
        for w in &table.over {
            self.having.get_mut(w).expect("it is listed").remove(&t);
        }
        table
    }

    /// Use up a table, and give its place. A `repeat` that waits is made now.
    fn place(&mut self, t: usize) -> usize {
        let table = self.take(t);
        table.place.unwrap_or_else(|node| self.repeat(node, None, vec![], table.over))
    }

    fn stays(&self, w: usize) -> bool {
        w < self.flat.inputs || self.outputs.iter().any(|o| o.1 == w)
    }

    fn size(&self, wires: &[usize]) -> Size {
        Size::product(wires.iter().map(|&w| self.flat.wires[w].size()))
    }

    fn step(&mut self, rule: Rule, nodes: Vec<usize>, wires: Vec<usize>, premise: Premise, saves: Option<Size>) {
        self.steps.push(Step { rule, within: self.within.to_vec(), nodes, wires, units: vec![], premises: vec![premise], saves });
    }

    fn repeat(&mut self, node: usize, onto: Option<usize>, sum: Vec<usize>, over: Vec<usize>) -> usize {
        let What::Repeat(_, times) = self.flat.nodes[node].what else { unreachable!("only a `repeat` waits") };
        let points = self.size(&self.flat.nodes[node].to);
        let rows = Size(self.size(&over).0 / &points.0);
        let mut method = Method::OneByOne;
        if self.rules.has(Rule::Square) {
            match repeat::saves(times, onto.is_some(), &points, &rows) {
                Ok(saves) => {
                    method = Method::Square;
                    self.step(Rule::Square, vec![node], vec![], Premise::SameEveryTime { node, times }, Some(saves));
                }
                Err(why) => self.declined.push(Declined { rule: Rule::Square, within: self.within.to_vec(), nodes: vec![node], units: vec![], why }),
            }
        }
        self.make.push(Make::Repeat { node, method, body: self.once[&node].0.clone(), onto, sum, over });
        self.make.len() - 1
    }

    /// Put these tables together and add up `sum`.
    fn combine(&mut self, tables: &BTreeSet<usize>, sum: Vec<usize>) -> (usize, Vec<usize>) {
        let over: BTreeSet<usize> = tables.iter().flat_map(|t| self.tables[t].over.clone()).filter(|w| !sum.contains(w)).collect();
        let over: Vec<usize> = over.into_iter().collect();
        let mut places: Vec<usize> = tables.iter().map(|&t| self.place(t)).collect();
        places.sort();
        self.make.push(Make::Combine { tables: places.clone(), sum, over: over.clone() });
        (self.add(over, Ok(self.make.len() - 1)), places)
    }

    /// Add up these wires, one at a time. No table is made for any other wire.
    fn add_up(&mut self, wires: &[usize], limits: &Limits) -> Outcome<()> {
        let touched: BTreeSet<usize> = wires.iter().flat_map(|w| self.having[w].iter().copied()).collect();
        let mut near = Near::new();
        let mut least = 1;
        for t in &touched {
            let over = &self.tables[t].over;
            least = least.max(self.size(over).small().unwrap_or(usize::MAX));
            for &w in over {
                near.entry(w).or_default().extend(over.iter().filter(|&&u| u != w));
            }
        }
        for wire in order(&near, wires, least, |w| self.flat.wires[w].size(), limits)? {
            let tables = self.having[&wire].clone();
            let (_, tables) = self.combine(&tables, vec![wire]);
            self.step(Rule::SumEarly, vec![], vec![wire], Premise::LastUse { wire, tables }, None);
        }
        Ok(())
    }

    /// Carry what comes before a `repeat` through its steps, if some wire that it reads can be
    /// added up on the way. If not, its own table is made later.
    fn carry(&mut self, node: usize, limits: &Limits) -> Outcome<()> {
        let reads = distinct(&self.flat.nodes[node].from);
        // all wires of the nodes that this one depends on
        let (mut above, mut next): (BTreeSet<usize>, Vec<usize>) = (reads.iter().copied().collect(), reads.clone());
        while let Some(w) = next.pop() {
            if let Some(&maker) = self.maker.get(&w) {
                let node = &self.flat.nodes[maker];
                next.extend(node.from.iter().chain(&node.to).filter(|&&w| above.insert(w)));
            }
        }
        let own = *self.tables.iter().find(|(_, t)| t.place == Err(node)).expect("it is carried once").0;
        // a wire can go if nothing but the `repeat` still needs it after this
        let free = |build: &Self, w: usize| {
            let above = |t: &usize| *t == own || build.tables[t].over.iter().all(|w| above.contains(w));
            !build.stays(w) && build.having.get(&w).is_some_and(|tables| !tables.is_empty() && tables.iter().all(above))
        };
        let before: Vec<usize> = above.iter().copied().filter(|&w| !reads.contains(&w) && free(self, w)).collect();
        self.add_up(&before, limits)?;
        let sum: Vec<usize> = reads.iter().copied().filter(|&w| free(self, w)).collect();
        if sum.is_empty() {
            return Ok(());
        }
        self.take(own);
        let mut tables: BTreeSet<usize> = sum.iter().flat_map(|w| self.having[w].clone()).collect();
        if tables.len() > 1 {
            tables = [self.combine(&tables, vec![]).0].into();
        }
        let onto = *tables.first().expect("a wire that is no input is made by a kept node");
        let mut over = distinct(self.tables[&onto].over.iter().chain(&reads).chain(&self.flat.nodes[node].to));
        over.retain(|w| !sum.contains(w));
        let onto = self.place(onto);
        for &wire in &sum {
            self.step(Rule::SumEarly, vec![], vec![wire], Premise::LastUse { wire, tables: vec![onto] }, None);
        }
        let place = self.repeat(node, Some(onto), sum, over.clone());
        self.add(over, Ok(place));
        Ok(())
    }

    /// Add up all other wires that are not wanted, and put what is left together.
    fn finish(mut self, limits: &Limits) -> Outcome<(FiniteBody, Vec<Step>, Vec<Declined>)> {
        let mut hidden: Vec<usize> = self.having.iter().filter(|(&w, tables)| !tables.is_empty() && !self.stays(w)).map(|(&w, _)| w).collect();
        if self.rules.has(Rule::SumEarly) {
            self.add_up(&hidden, limits)?;
            hidden.clear();
        }
        let left = self.tables.keys().copied().collect();
        let (last, _) = self.combine(&left, hidden);
        let over = &self.tables[&last].over;
        let inputs = (0..self.flat.inputs).filter(|w| over.contains(w) || self.outputs.iter().any(|o| o.1 == *w)).collect();
        Ok((FiniteBody { make: self.make, inputs, outputs: self.outputs.to_vec() }, self.steps, self.declined))
    }
}

/// Each wire once, in the order in which they come first.
fn distinct<'a>(wires: impl IntoIterator<Item = &'a usize>) -> Vec<usize> {
    let mut seen = BTreeSet::new();
    wires.into_iter().copied().filter(|&w| seen.insert(w)).collect()
}

/// What it costs to run, by the rules at [`Estimate`]. `table_bits` is [`Part::bits`].
fn cost(flat: &Flat, body: &FiniteBody, table_bits: &[u64], once: &Once) -> Estimate {
    let size = |wires: &[usize]| Size::product(wires.iter().map(|&w| flat.wires[w].size()));
    let mut out = Estimate { model_entries: flat.entries(), ..Estimate::default() };
    let mut held = Size::of(0);
    let mut bits: Vec<Size> = vec![];
    let release = |held: &mut Size, t: usize| {
        if !matches!(body.make[t], Make::Node { .. }) {
            held.0 -= size(body.make[t].over()).0;
        }
    };
    for make in &body.make {
        let entries = size(make.over());
        match make {
            Make::Node { node, .. } => {
                out.nodes.0 += 1u8;
                bits.push(Size(table_bits[*node].into()));
                continue;
            }
            Make::Combine { tables, sum, .. } => {
                let each = size(sum);
                let cells = &entries.0 * &each.0;
                out.multiplications.0 += &cells * tables.len().saturating_sub(1);
                out.additions.0 += &cells - &entries.0;
                held.0 += &entries.0;
                out.peak_entries = out.peak_entries.max(held.clone());
                out.largest_table = out.largest_table.max(entries);
                let long = tables.iter().map(|&t| &bits[t].0).sum::<num_bigint::BigUint>() + log2_up(&each);
                bits.push(Size(long).max(Size::of(1)));
                tables.iter().for_each(|&t| release(&mut held, t));
            }
            Make::Repeat { node, method, onto, .. } => {
                let What::Repeat(_, times) = &flat.nodes[*node].what else { unreachable!("the plan was made for this model") };
                let made = size(&flat.nodes[*node].to);
                let (s, k) = (&made.0, &entries.0 / &made.0);
                let mut long = Size::of(1);
                let mut top = Size(entries.0.clone());
                if *times > 0 {
                    let one = &once[node].1;
                    let (square, row) = (s * s, &k * s);
                    let (whole, rows) = repeat::compositions(*times, *method, onto.is_some());
                    let cells = (&square * whole) + (&row * rows);
                    out.compositions.0 += &one.compositions.0 + whole + rows;
                    out.multiplications.0 += &one.multiplications.0 + &cells * s;
                    out.additions.0 += &one.additions.0 + &cells * (s - 1u8);
                    out.nodes.0 += &one.nodes.0;
                    out.largest_table = out.largest_table.max(one.largest_table.clone()).max(Size(square.clone()));
                    let work = if *method == Method::Square { &square * 3u8 + &row } else { &square + &row * 2u8 };
                    top = Size(work).max(one.peak_entries.clone());
                    long = Size(&one.bits.0 * *times);
                }
                if let Some(t) = onto {
                    long.0 = &bits[*t].0 + if *times > 0 { &long.0 + log2_up(&made) } else { 0u8.into() };
                }
                out.peak_entries = out.peak_entries.max(Size(&held.0 + &top.0));
                out.largest_table = out.largest_table.max(entries.clone());
                held.0 += &entries.0;
                onto.iter().for_each(|&t| release(&mut held, t));
                bits.push(long);
            }
        }
        out.bits = out.bits.max(bits[bits.len() - 1].clone());
    }
    out
}

impl Ready {
    /// The wires of a table in the order of its numbers. For the table of a node, one that it
    /// reads twice is here twice.
    fn wires(&self, t: usize) -> Vec<usize> {
        match &self.body.make[t] {
            Make::Node { node, .. } => self.flat.nodes[*node].from.iter().chain(&self.flat.nodes[*node].to).copied().collect(),
            other => other.over().to_vec(),
        }
    }

    /// The table of a `repeat` node, after the table `onto` if there is one.
    fn repeat(&self, node: usize, method: Method, onto: Option<(usize, &[Rational])>, sum: &[usize], over: &[usize], meter: &mut impl Meter) -> Outcome<Vec<Rational>> {
        let What::Repeat(_, times) = &self.flat.nodes[node].what else { unreachable!("`load` has checked this") };
        let (from, to) = (&self.flat.nodes[node].from, &self.flat.nodes[node].to);
        let sizes = |wires: &[usize]| wires.iter().map(|&w| self.flat.wires[w].size()).collect::<Vec<_>>();
        // what it makes comes last in `over`, so a row is a point of the wires before that
        let rest = &over[..over.len() - to.len()];
        let (state, high, wide) = (sizes(to), sizes(rest), sizes(sum));
        let points: usize = state.iter().product();
        let wires = onto.map_or(vec![], |(t, _)| self.wires(t));
        let row = |k: usize| {
            let at = digits(k, &high);
            let one = |s: usize| {
                let more = digits(s, &wide);
                let value = |w: &usize| match rest.iter().position(|v| v == w) {
                    Some(k) => at[k],
                    None => more[sum.iter().position(|v| v == w).expect("it is kept or added up")],
                };
                let place = |wires: &[usize]| wires.iter().fold(0, |x, w| x * self.flat.wires[*w].size() + value(w));
                (place(from), place(&wires))
            };
            (0..wide.iter().product()).map(one).collect()
        };
        let start = repeat::Start { rows: high.iter().product(), row, values: onto.map(|o| o.1) };
        let step = if *times > 0 { self.steps[&node].whole(meter)? } else { vec![] };
        meter.hold(step.len());
        Ok(repeat::run(&start, step, points, *times, method, meter))
    }

    /// The table from all inputs to all wanted outputs, also from inputs that do not matter.
    fn whole(&self, meter: &mut impl Meter) -> Outcome<Vec<Rational>> {
        let Answer::Table { rows, .. } = self.run(meter)? else { unreachable!("a finite plan gives a table") };
        let sizes: Vec<usize> = self.flat.wires[..self.flat.inputs].iter().map(|w| w.size()).collect();
        let row = |x: usize| {
            let at = digits(x, &sizes);
            let k = self.body.inputs.iter().fold(0, |k, &w| k * sizes[w] + at[w]);
            rows[k].iter().map(|p| p.0.clone())
        };
        Ok((0..sizes.iter().product()).flat_map(row).collect())
    }

    pub fn run(&self, meter: &mut impl Meter) -> Outcome<Answer> {
        self.run_by(meter, None)
    }

    /// EXPERIMENTAL, and only for whoever asks for it. The same answer, but products of two tables
    /// that [`on_lists`] can do go only where both are above 0. All else is done as in `run`, also
    /// the steps of a `repeat`.
    ///
    /// The plan, its estimate and its proof know nothing about this, and `replay` works the
    /// answer out again in its own way. So no proof says that it was right to skip something: the
    /// answer has to be compared with that of `run`. For each product that was done like this,
    /// `seen` gets how many numbers were compared with 0, how many products were made, and the
    /// bytes of the lists.
    #[allow(dead_code)]
    pub fn run_on_lists(&self, meter: &mut impl Meter, seen: &mut dyn FnMut([usize; 3])) -> Outcome<Answer> {
        self.run_by(meter, Some(seen))
    }

    fn run_by(&self, meter: &mut impl Meter, mut seen: Option<&mut dyn FnMut([usize; 3])>) -> Outcome<Answer> {
        let size = |w: usize| self.flat.wires[w].size();
        // For each table that was made: its wires, and its numbers unless it is used up.
        let mut made: Vec<Option<Vec<Rational>>> = vec![];
        for make in &self.body.make {
            let (tables, sum, over) = match make {
                Make::Combine { tables, sum, over } => (tables, sum, over),
                Make::Node { .. } => {
                    meter.node();
                    made.push(None);
                    continue;
                }
                Make::Repeat { node, method, onto, sum, over, .. } => {
                    let values = onto.map(|t| match &self.body.make[t] {
                        Make::Node { node, .. } => (t, &self.tables[node][..]),
                        _ => (t, made[t].as_deref().expect("a table is used once, after it is made")),
                    });
                    let out = self.repeat(*node, *method, values, sum, over, meter)?;
                    if let Some(old) = onto.and_then(|t| made[t].take()) {
                        meter.release(old.len());
                    }
                    made.push(Some(out));
                    continue;
                }
            };
            let all: Vec<usize> = over.iter().chain(sum).copied().collect();
            // how far one step in each wire moves in each table
            let steps = |t: &usize| -> Vec<usize> {
                let wires = self.wires(*t);
                let far = |k: usize| wires[k + 1..].iter().map(|&w| size(w)).product::<usize>();
                // a wire that is there twice moves in both places at once
                all.iter().map(|w| (0..wires.len()).filter(|&k| wires[k] == *w).map(far).sum()).collect()
            };
            let steps: Vec<Vec<usize>> = tables.iter().map(steps).collect();
            let values: Vec<&[Rational]> = tables
                .iter()
                .map(|t| match &self.body.make[*t] {
                    Make::Node { node, .. } => &self.tables[node][..],
                    _ => made[*t].as_deref().expect("a table is used once, after it is made"),
                })
                .collect();
            let sizes: Vec<usize> = all.iter().map(|&w| size(w)).collect();
            let entries: usize = over.iter().map(|&w| size(w)).product();
            let each: usize = sum.iter().map(|&w| size(w)).product();
            meter.hold(entries);
            // all of the table or nothing, and never if more or less than one wire is added up
            let mut out = seen.as_mut().filter(|_| sum.len() == 1).and_then(|seen| on_lists(&values, &steps, &sizes, meter, seen)).unwrap_or_default();
            out.reserve_exact(entries - out.len());
            let (mut at, mut places) = (vec![0; all.len()], vec![0; tables.len()]);
            for _ in out.len()..entries {
                let mut total: Option<Rational> = None;
                for _ in 0..each {
                    let parts = || values.iter().zip(&places).map(|(v, &p)| &v[p]);
                    if parts().all(|p| *p != rat_zero()) {
                        let mut parts = parts();
                        let mut product = parts.next().cloned().unwrap_or_else(rat_one);
                        for p in parts {
                            product *= p;
                            meter.multiply(&product);
                        }
                        total = Some(match total {
                            None => product,
                            Some(mut t) => {
                                t += product;
                                meter.add(&t);
                                t
                            }
                        });
                    }
                    for k in (0..all.len()).rev() {
                        at[k] += 1;
                        let wrap = at[k] == sizes[k];
                        for (place, step) in places.iter_mut().zip(&steps) {
                            *place += step[k];
                            if wrap {
                                *place -= step[k] * sizes[k];
                            }
                        }
                        if !wrap {
                            break;
                        }
                        at[k] = 0;
                    }
                }
                out.push(total.unwrap_or_else(rat_zero));
            }
            for t in tables {
                if let Some(old) = made[*t].take() {
                    meter.release(old.len());
                }
            }
            made.push(Some(out));
        }
        let (Some(last), Some(Some(values))) = (self.body.make.last(), made.last()) else {
            return refuse(Code::Malformed, "the last table is not there");
        };
        meter.release(values.len());
        self.flat.lay_out(last.over(), values, &self.body.outputs, &self.limits)
    }
}

/// The product of two tables with one wire between them that is added up, as in [`Ready::run`], but
/// going only where both are above 0. The tables have no number below 0, as they come from
/// arrows. `steps` and `sizes` are those of the loop there: first the wires that stay, and then
/// the one that is added up.
///
/// This is only for a table that ends with the wire and one that starts with it, in any order,
/// that share no other wire and read none twice, and only if the wires of the first come before
/// those of the second in the result. It gives `None` for everything else, and also if reading
/// both tables twice and making the products can take more steps than the loop. Nothing is
/// allocated before that is known. The lists are made from these very numbers and dropped at the
/// end, as another run of the plan can have its zeros at other places.
fn on_lists(values: &[&[Rational]], steps: &[Vec<usize>], sizes: &[usize], meter: &mut impl Meter, seen: &mut dyn FnMut([usize; 3])) -> Option<Vec<Rational>> {
    let (&[_, _], Some((&inner, kept))) = (values, sizes.split_last()) else { return None };
    let fits = |&(a, b): &(usize, usize)| {
        let high = steps[a][..kept.len()].iter().take_while(|&&s| s > 0).count();
        let [rows, wide] = [&kept[..high], &kept[high..]].map(|s| s.iter().product::<usize>());
        // how each wire moves in tables that are laid out like this
        let far = |k: usize, end: usize| kept[k + 1..end].iter().product::<usize>();
        let first = (0..kept.len()).map(|k| if k < high { far(k, high) * inner } else { 0 }).chain([1]);
        let next = (0..kept.len()).map(|k| if k < high { 0 } else { far(k, kept.len()) }).chain([wide]);
        let right = steps[a].iter().copied().eq(first) && steps[b].iter().copied().eq(next);
        (right && values[a].len() == rows * inner && values[b].len() == inner * wide).then_some((values[a], values[b], rows, wide))
    };
    let (first, next, rows, wide) = [(0, 1), (1, 0)].iter().find_map(fits)?;
    let read = 2 * (first.len() + next.len());
    let most = (support::positive(first).count() * wide).min(support::positive(next).count() * rows);
    if read + most >= rows * inner * wide {
        return None;
    }
    // each row of the first table is read once, but one of the second for each way that leads to it
    let lists: Vec<Vec<usize>> = next.chunks(wide).map(|row| support::positive(row).collect()).collect();
    let (mut out, mut made) = (Vec::with_capacity(rows * wide), 0);
    for row in first.chunks(inner) {
        let mut totals: Vec<Option<Rational>> = vec![None; wide];
        for h in support::positive(row) {
            made += lists[h].len();
            for &y in &lists[h] {
                let product = &row[h] * &next[h * wide + y];
                meter.multiply(&product);
                match &mut totals[y] {
                    Some(t) => {
                        *t += product;
                        meter.add(t);
                    }
                    none => *none = Some(product),
                }
            }
        }
        out.extend(totals.into_iter().map(|t| t.unwrap_or_else(rat_zero)));
    }
    let bytes = lists.iter().map(|l| std::mem::size_of_val(l) + l.capacity() * std::mem::size_of::<usize>()).sum();
    seen([read, made, bytes]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::expr::{bit, wire, Wire};
    use crate::plan::{prove, Counts, Model};
    use crate::verify::{replay, Verdict};
    use iprob::{rat_int, Space};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// A hidden cause with many noisy effects, put together one after the other, and the last
    /// result is asked for. The cause is written first. Whoever adds it up first needs a table
    /// over all the effects.
    fn hidden_cause(effects: usize) -> Expr {
        let c = bit("c");
        let xs: Vec<_> = (0..effects).map(|k| bit(&format!("x{k}"))).collect();
        let names: Vec<String> = xs.iter().map(|x| format!("c for {}", x.name())).collect();
        let copies: Vec<_> = names.iter().map(|n| bit(n)).collect();
        let noisy = |k: usize| Expr::table(&copies[k..=k], &xs[k..=k], &[vec![r(2, 3), r(1, 3)], vec![r(1, 5), r(4, 5)]]).unwrap();
        let mut steps = vec![
            Expr::state(&c, &[r(1, 4), r(3, 4)]).unwrap(),
            Expr::pick(&[c.clone()], &names.iter().map(|n| (n.as_str(), "c")).collect::<Vec<_>>()).unwrap(),
            Expr::beside((0..effects).map(noisy).collect()).unwrap(),
        ];
        for k in 1..effects {
            let at = steps.last().unwrap().to().to_vec();
            let gate = [[r(9, 10), r(1, 10)], [r(1, 2), r(1, 2)], [r(1, 3), r(2, 3)], [r(1, 7), r(6, 7)]].map(|row| row.to_vec());
            let gate = Expr::table(&at[..2], &[bit(&format!("y{k}"))], &gate).unwrap();
            steps.push(Expr::beside(vec![gate, Expr::identity(&at[2..]).unwrap()]).unwrap());
        }
        Expr::then(steps).unwrap()
    }

    #[test]
    fn a_hidden_cause_that_is_written_first_is_not_added_up_first() {
        let limits = Limits::default();
        for effects in [2, 5, 16, 64] {
            let expr = hidden_cause(effects);
            let question = Question::about(&[&format!("y{}", effects - 1)]);
            let (plan, ready) = compile(&expr, &question, &Rules::all(), &limits).unwrap();
            assert!(plan.estimate.largest_table <= Size::of(8), "{effects}: {}", plan.estimate.largest_table);
            let answer = ready.run(&mut ()).unwrap();
            let want = expr.diagram().unwrap().answer(&expr, &question, &limits).unwrap();
            assert_eq!(want.differs(&answer), None);
            let proof = prove(&Model::Finite(expr), &question, &Rules::all(), &limits, &[]).unwrap();
            assert!(matches!(replay(&proof), Verdict::Accepted(_)));
        }
    }

    /// Two wires with 1,000 values each, and one name for many copies of a coin: both are said
    /// no to by `compile`, before anything is worked out.
    #[test]
    fn a_large_answer_is_refused_by_the_planner() {
        let code = |expr: &Expr, outputs: &[&str]| compile(expr, &Question::about(outputs), &Rules::all(), &Limits::default()).err().map(|why| why.code);
        let labels: Vec<String> = (0..1_001).map(|k| k.to_string()).collect();
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        let die = |name: &str| Expr::state(&wire(name, &labels).unwrap(), &vec![r(1, 1_001); 1_001]).unwrap();
        let two = Expr::beside(vec![die("a"), die("b")]).unwrap();
        assert_eq!((code(&two, &["a"]), code(&two, &["a", "b"])), (None, Some(Code::TooLarge)));
        let names: Vec<String> = (0..21).map(|k| format!("n{k}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let coin = Expr::state(&bit("c"), &[r(1, 2), r(1, 2)]).unwrap();
        let copies = Expr::then(vec![coin, Expr::pick(&[bit("c")], &names.iter().map(|n| (*n, "c")).collect::<Vec<_>>()).unwrap()]).unwrap();
        assert_eq!(code(&copies, &names), Some(Code::TooLarge));
    }

    /// The table at [`Make::Repeat`], for a step that is a single 2 by 2 table.
    #[test]
    fn what_a_repeat_costs() {
        let s = bit("s");
        let step = Expr::table(&[s.clone()], &[s.clone()], &[vec![r(2, 3), r(1, 3)], vec![r(1, 7), r(6, 7)]]).unwrap();
        let one = FiniteBody {
            make: vec![Make::Node { node: 0, over: vec![0, 1] }, Make::Combine { tables: vec![0], sum: vec![], over: vec![0, 1] }],
            inputs: vec![0],
            outputs: vec![("s".into(), 1)],
        };
        let start = Expr::state(&s, &[rat_int(1), rat_int(0)]).unwrap();
        let costs = |times: u64, method: Method, carry: bool| {
            let flat = Expr::then(vec![start.clone(), Expr::repeat(step.clone(), times).unwrap()]).unwrap().flat();
            let (onto, sum, over) = if carry { (Some(0), vec![0], vec![1]) } else { (None, vec![], vec![0, 1]) };
            let mut make = vec![Make::Node { node: 0, over: vec![0] }, Make::Repeat { node: 1, method, body: one.clone(), onto, sum, over: over.clone() }];
            let last = if carry { Make::Combine { tables: vec![1], sum: vec![], over: vec![1] } } else { Make::Combine { tables: vec![0, 1], sum: vec![0], over: vec![1] } };
            make.push(last);
            let body = FiniteBody { make, inputs: vec![], outputs: vec![("s".into(), 1)] };
            let part = Part::new(flat);
            let once_cost = cost(&part.steps[&1].flat, &one, &part.steps[&1].bits, &Once::new());
            let e = cost(&part.flat, &body, &part.bits, &[(1, (one.clone(), once_cost))].into());
            // without the last table
            let (multiplications, additions) = if carry { (0u8, 0u8) } else { (4, 2) };
            let small = |n: num_bigint::BigUint| Size(n).small().unwrap();
            (small(e.compositions.0), small(e.multiplications.0 - multiplications), small(e.additions.0 - additions), small(e.bits.0))
        };
        use Method::{OneByOne, Square};
        // the common denominator of a step is 21, with 5 bits
        assert_eq!(costs(0, OneByOne, true), (0, 0, 0, 1));
        assert_eq!(costs(1, OneByOne, true), (1, 4, 2, 7));
        assert_eq!(costs(1_024, OneByOne, true), (1_024, 4_096, 2_048, 5_122));
        assert_eq!(costs(1_024, OneByOne, false), (1_023, 8_184, 4_092, 5_122));
        assert_eq!(costs(1_024, Square, false), (10, 80, 40, 5_122));
        assert_eq!(costs(1_024, Square, true), (11, 84, 42, 5_122));
        assert_eq!(costs(15, Square, true), (7, 52, 26, 77));
    }

    /// Every path that can do a small case gives the same answer, with and without each rule.
    #[test]
    fn all_paths_agree_on_small_cases() {
        let limits = Limits::default();
        let mut compared = 0;
        for case in fixtures::small() {
            let Model::Finite(expr) = &case.model else { continue };
            let want = expr.eager_answer(&expr.eager(&limits).unwrap(), &case.question).unwrap();
            let mut others = vec![
                expr.interpret(&case.question, &limits, &mut ()).unwrap(),
                expr.diagram().unwrap().answer(expr, &case.question, &limits).unwrap(),
            ];
            for rules in Rule::ALL.map(|r| Rules::all().without(r)).into_iter().chain([Rules::all(), Rules::none()]) {
                match compile(expr, &case.question, &rules, &limits) {
                    Ok((plan, ready)) => {
                        let mut seen = Counts::default();
                        others.push(ready.run(&mut seen).unwrap());
                        let within = |most: &Size, seen: u64| assert!(*most >= Size(seen.into()), "{}: {most} and {seen}", case.id);
                        within(&plan.estimate.multiplications, seen.multiplications);
                        within(&plan.estimate.additions, seen.additions);
                        within(&plan.estimate.peak_entries, seen.peak_entries);
                        within(&plan.estimate.bits, seen.numerator_bits.max(seen.denominator_bits));
                    }
                    Err(why) => panic!("{}: {why}", case.id),
                }
            }
            for other in others {
                assert_eq!(want.differs(&other), None, "{}", case.id);
                compared += 1;
            }
        }
        assert!(compared > 50, "only {compared} comparisons");
    }

    /// A random expression over single bits and three-way wires, unlike the one in `expr.rs`:
    /// the steps that are repeated are expressions themselves, with hidden wires, unused draws
    /// and `repeat`s of their own, and one wire often goes to several places.
    struct Random {
        g: ChaCha8Rng,
        names: usize,
    }

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.g.random_range(0..n)
        }

        fn wire(&mut self) -> Wire {
            self.names += 1;
            Space::numbered(&format!("n{}", self.names), 2 + usize::from(self.below(5) == 0)).unwrap()
        }

        fn table(&mut self, from: &[Wire], to: &[Wire]) -> Expr {
            let [high, wide] = [from, to].map(|wires| wires.iter().map(Space::size).product::<usize>());
            let rows: Vec<Vec<Rational>> = (0..high)
                .map(|_| {
                    let mut row: Vec<i64> = (0..wide).map(|_| (self.below(7) as i64 - 1).max(0)).collect();
                    row[self.below(wide)] += 1;
                    let total = row.iter().sum();
                    row.into_iter().map(|v| r(v, total)).collect()
                })
                .collect();
            Expr::table(from, to, &rows).unwrap()
        }

        /// Copy, cross and forget, to `count` wires.
        fn pick(&mut self, at: &[Wire], count: usize) -> Expr {
            let picks: Vec<(String, String)> = (0..count).map(|_| (self.wire().name(), at[self.below(at.len())].name())).collect();
            Expr::pick(at, &picks.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>()).unwrap()
        }

        /// A few steps from these wires, at most `depth` `repeat`s inside each other.
        fn steps(&mut self, from: &[Wire], depth: usize) -> Expr {
            let mut steps = vec![Expr::identity(from).unwrap()];
            for _ in 0..1 + self.below(3) {
                let at = steps.last().unwrap().to().to_vec();
                let (mut parts, mut rest) = (vec![], &at[..]);
                while !rest.is_empty() {
                    let (mine, others) = rest.split_at((1 + self.below(2)).min(rest.len()));
                    parts.push(match self.below(5) {
                        0 | 1 if depth > 0 => {
                            let body = self.body(mine, depth - 1);
                            let times = [0, 1, 2, 3, 5, 8, 13][self.below(7)];
                            Expr::repeat(body, times).unwrap()
                        }
                        0 => Expr::identity(mine).unwrap(),
                        _ => {
                            let to: Vec<Wire> = (0..1 + self.below(2)).map(|_| self.wire()).collect();
                            self.table(mine, &to)
                        }
                    });
                    rest = others;
                }
                if self.below(3) == 0 {
                    let w = self.wire();
                    parts.push(self.table(&[], &[w]));
                }
                steps.push(Expr::beside(parts).unwrap());
                let at = steps.last().unwrap().to().to_vec();
                let count = 1 + self.below(4);
                steps.push(self.pick(&at, count));
            }
            Expr::then(steps).unwrap()
        }

        /// A step from these wires to the same wires.
        fn body(&mut self, wires: &[Wire], depth: usize) -> Expr {
            let first = self.steps(wires, depth);
            let last = if self.below(3) == 0 {
                // each wire on its own, so that some do not depend on others
                let from = first.to().to_vec();
                let copies = self.pick(&from, wires.len());
                let parts = copies.to().iter().zip(wires).map(|(a, b)| self.table(&[a.clone()], &[b.clone()])).collect();
                Expr::then(vec![copies, Expr::beside(parts).unwrap()]).unwrap()
            } else {
                self.table(first.to(), wires)
            };
            Expr::then(vec![first, last]).unwrap()
        }
    }

    /// The planner against the library, on expressions with `repeat`s of all kinds. Also that no
    /// count is over its estimate, and that a plan can be read back and run again.
    #[test]
    fn random_repeats_agree_with_the_library() {
        let mut g = Random { g: ChaCha8Rng::seed_from_u64(11), names: 0 };
        let limits = Limits::default();
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for round in 0..120 {
            let from: Vec<Wire> = (0..g.below(3)).map(|_| g.wire()).collect();
            let expr = if from.is_empty() {
                let to = [g.wire(), g.wire()];
                let first = g.table(&[], &to[..1 + round % 2]);
                let rest = g.steps(first.to(), 2);
                Expr::then(vec![first, rest]).unwrap()
            } else {
                g.steps(&from, 2)
            };
            let mut outputs: Vec<String> = expr.to().iter().map(Space::name).collect();
            outputs.rotate_left(round % expr.to().len());
            outputs.truncate(1 + g.below(outputs.len().min(2)));
            let question = Question::about(&outputs.iter().map(String::as_str).collect::<Vec<_>>());
            let want = expr.eager_answer(&expr.eager(&limits).unwrap(), &question).unwrap();
            for rules in [Rules::all(), Rules::none()].into_iter().chain([Rule::DropUnused, Rule::SumEarly, Rule::Square].map(|r| Rules::all().without(r))) {
                let (plan, run) = match compile(&expr, &question, &rules, &limits) {
                    Ok(found) => found,
                    // one product over all wires can be too large
                    Err(why) => {
                        assert!(!rules.has(Rule::SumEarly) && matches!(why.code, Code::TooLarge | Code::TooLong), "round {round}: {why}");
                        *seen.entry("too large").or_default() += 1;
                        continue;
                    }
                };
                if plan.estimate.multiplications > Size::of(20_000) {
                    *seen.entry("left out").or_default() += 1;
                    continue;
                }
                let mut counts = Counts::default();
                let answer = run.run(&mut counts).unwrap();
                assert_eq!(want.differs(&answer), None, "round {round}, {rules:?}: {}", expr.describe());
                assert_eq!(counts.held, 0);
                let most = &plan.estimate;
                for (what, most, count) in [
                    ("nodes", &most.nodes, counts.nodes),
                    ("largest", &most.largest_table, counts.largest_table),
                    ("peak", &most.peak_entries, counts.peak_entries),
                    ("additions", &most.additions, counts.additions),
                    ("multiplications", &most.multiplications, counts.multiplications),
                    ("compositions", &most.compositions, counts.compositions),
                    ("bits", &most.bits, counts.numerator_bits.max(counts.denominator_bits)),
                ] {
                    assert!(most.0 >= count.into(), "round {round}, {what}: {most} and {count}");
                }
                assert_eq!(Size(counts.compositions.into()), most.compositions, "no composition is skipped");
                let again: Plan = serde_json::from_str(&serde_json::json!(plan).to_string()).unwrap();
                assert_eq!(ready(&expr, &again, &limits).unwrap().run(&mut ()).unwrap(), answer);
                for rule in [Rule::DropUnused, Rule::SumEarly, Rule::Square] {
                    assert!(rules.has(rule) || plan.steps.iter().all(|s| s.rule != rule));
                }
                *seen.entry("compared").or_default() += 1;
                let Body::Finite(body) = &plan.body else { unreachable!() };
                tally(&expr.flat(), body, 0, &mut seen);
            }
        }
        println!("{seen:?}");
        for what in ["compared", "square", "square inside", "carried", "carried with others", "several added up", "whole table", "never run", "read twice"] {
            assert!(seen.get(what).is_some_and(|&n| n >= 20), "{what} is hardly tried: {seen:?}");
        }
    }

    /// What kinds of `repeat` a plan has.
    fn tally(flat: &Flat, body: &FiniteBody, depth: usize, seen: &mut BTreeMap<&str, usize>) {
        for make in &body.make {
            let Make::Repeat { node, method, body, onto, sum, over } = make else { continue };
            let What::Repeat(step, times) = &flat.nodes[*node].what else { unreachable!() };
            let from = &flat.nodes[*node].from;
            let kinds = [
                ("square", *method == Method::Square),
                ("square inside", *method == Method::Square && depth > 0),
                ("carried", onto.is_some()),
                ("carried with others", onto.is_some() && over.len() > from.len()),
                ("several added up", sum.len() > 1),
                ("whole table", onto.is_none()),
                ("never run", *times == 0),
                ("read twice", distinct(from).len() < from.len()),
            ];
            kinds.iter().filter(|k| k.1).for_each(|k| *seen.entry(k.0).or_default() += 1);
            tally(&step.flat(), body, depth + 1, seen);
        }
    }

    /// Run on lists too. Gives the answer, how many products of two tables were done on lists, and
    /// what they looked at together. The answer and all counts must be those of the plain run.
    fn both_ways(ready: &Ready) -> (Answer, usize, [usize; 3]) {
        let (mut plain, mut other, mut calls, mut all) = (Counts::default(), Counts::default(), 0, [0; 3]);
        let want = ready.run(&mut plain).unwrap();
        let found = ready.run_on_lists(&mut other, &mut |seen| {
            calls += 1;
            all.iter_mut().zip(seen).for_each(|(a, s)| *a += s);
        });
        assert_eq!(found.unwrap(), want);
        assert_eq!(other, plain);
        (want, calls, all)
    }

    /// A table with small whole numbers, each row to be divided by its total.
    fn rows(from: &[Wire], to: &[Wire], rows: &[&[i64]]) -> Expr {
        let row = |row: &&[i64]| row.iter().map(|&v| r(v, row.iter().sum())).collect();
        Expr::table(from, to, &rows.iter().map(row).collect::<Vec<Vec<_>>>()).unwrap()
    }

    fn done(expr: &Expr, outputs: &[&str]) -> (Vec<Vec<Rational>>, usize, [usize; 3]) {
        let question = Question::about(outputs);
        let (_, ready) = compile(expr, &question, &Rules::all(), &Limits::default()).unwrap();
        let (answer, calls, seen) = both_ways(&ready);
        let want = expr.eager_answer(&expr.eager(&Limits::default()).unwrap(), &question).unwrap();
        assert_eq!(want.differs(&answer), None);
        (numbers(&answer), calls, seen)
    }

    /// The lists give the same answers and the same counts on every case that is there, also on
    /// those where they are used for some products only.
    #[test]
    fn lists_change_no_answer() {
        let limits = Limits::default();
        let (mut runs, mut used) = (0, 0);
        let mut look = |expr: &Expr, question: &Question, rules: &Rules| {
            let Ok((plan, ready)) = compile(expr, question, rules, &limits) else { return };
            if plan.estimate.multiplications <= Size::of(20_000) {
                runs += 1;
                used += usize::from(both_ways(&ready).1 > 0);
            }
        };
        let all = Rule::ALL.map(|r| Rules::all().without(r)).into_iter().chain([Rules::all(), Rules::none()]).collect::<Vec<_>>();
        for case in fixtures::small() {
            let Model::Finite(expr) = &case.model else { continue };
            all.iter().for_each(|rules| look(expr, &case.question, rules));
        }
        let mut g = Random { g: ChaCha8Rng::seed_from_u64(900), names: 0 };
        for round in 0..200 {
            let from: Vec<Wire> = (0..1 + g.below(2)).map(|_| g.wire()).collect();
            let expr = g.steps(&from, 1);
            let outputs: Vec<String> = expr.to().iter().map(Space::name).take(1 + round % 2).collect();
            let question = Question::about(&outputs.iter().map(String::as_str).collect::<Vec<_>>());
            all.iter().for_each(|rules| look(&expr, &question, rules));
        }
        // chains over up to 8 points, with one or two places above 0 in most rows
        for _ in 0..200 {
            let wires: Vec<Wire> = (0..3 + g.below(2)).map(|k| Space::numbered(&format!("w{k}"), 1 + g.below(8)).unwrap()).collect();
            let step = |g: &mut Random, from: &Wire, to: &Wire| {
                let row = |g: &mut Random| {
                    let mut row = vec![0; to.size()];
                    (0..1 + g.below(2)).for_each(|_| row[g.below(to.size())] += 1 + g.below(4) as i64);
                    row
                };
                let table: Vec<Vec<i64>> = (0..from.size()).map(|_| row(g)).collect();
                rows(&[from.clone()], &[to.clone()], &table.iter().map(Vec::as_slice).collect::<Vec<_>>())
            };
            let steps = wires.windows(2).map(|pair| step(&mut g, &pair[0], &pair[1])).collect();
            let expr = Expr::then(steps).unwrap();
            all.iter().for_each(|rules| look(&expr, &Question::about(&[&wires[wires.len() - 1].name()]), rules));
        }
        println!("{runs} runs, {used} with lists");
        assert!(used >= 100, "only {used} of {runs} runs had a use for lists");
    }

    /// Two children of one hidden coin. If both copy it they always agree, and two coins do not,
    /// though each child alone is the same. The lists may not take the children for independent.
    #[test]
    fn lists_keep_what_two_children_share() {
        let points = |name: &str| Space::numbered(name, 8).unwrap();
        // which side it is, and three bits that do not matter
        let side = |from: &Wire, to: &Wire| rows(&[from.clone()], &[to.clone()], &[[1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1]].each_ref().map(|r| &r[..]));
        let toss = |name: &str| rows(&[], &[bit(name)], &[&[1, 1]]);
        let children = || Expr::beside(vec![side(&bit("p"), &points("s")), side(&bit("q"), &points("t"))]).unwrap();
        let copied = Expr::then(vec![toss("h"), Expr::pick(&[bit("h")], &[("p", "h"), ("q", "h")]).unwrap(), children()]).unwrap();
        let apart = Expr::then(vec![Expr::beside(vec![toss("p"), toss("q")]).unwrap(), children()]).unwrap();
        let [(one, ..), (two, ..)] = [&copied, &apart].map(|expr| done(expr, &["s", "t"]));
        let at = |row: &[Rational], s: usize, t: usize| row[8 * s + t].clone();
        assert_eq!([at(&one[0], 0, 0), at(&one[0], 0, 7), at(&one[0], 7, 7)], [r(1, 2), r(0, 1), r(1, 2)]);
        assert_eq!([at(&two[0], 0, 0), at(&two[0], 0, 7), at(&two[0], 7, 7)], [r(1, 4), r(1, 4), r(1, 4)]);
        assert_eq!(done(&copied, &["s"]).0, done(&apart, &["s"]).0);
    }

    /// `to` moves each of 8 points to another one.
    fn moved(from: &str, to: &str, by: impl Fn(usize) -> usize) -> Expr {
        let [a, b] = [from, to].map(|name| Space::numbered(name, 8).unwrap());
        let table: Vec<Vec<i64>> = (0..8).map(|x| (0..8).map(|y| i64::from(by(x) == y)).collect()).collect();
        rows(&[a], &[b], &table.iter().map(Vec::as_slice).collect::<Vec<_>>())
    }

    /// One plan, and tables with zeros at other places. The lists are those of the tables of the run.
    #[test]
    fn a_plan_that_is_used_again_gets_its_own_lists() {
        let limits = Limits::default();
        let chain = |by: usize| Expr::then(vec![moved("x", "h", |x| (x + by) % 8), moved("h", "y", |h| h / 2)]).unwrap();
        let question = Question::about(&["y"]);
        let (plan, _) = compile(&chain(0), &question, &Rules::all(), &limits).unwrap();
        for by in 0..8 {
            let ready = ready(&chain(by), &plan, &limits).unwrap();
            for _ in 0..2 {
                let (answer, calls, [read, made, bytes]) = both_ways(&ready);
                assert_eq!((calls, read, made), (1, 256, 8));
                assert!(bytes >= 8 * (24 + 8));
                let want: Vec<Vec<Rational>> = (0..8).map(|x| (0..8).map(|y| r(i64::from((x + by) % 8 / 2 == y), 1)).collect()).collect();
                // the outputs 4 to 7 are never reached, and get an exact 0
                assert_eq!(numbers(&answer), want);
            }
        }
    }

    /// Only the numbers say what may be skipped, and only the layout says where they are. Here `x`
    /// and `y` have 8 points and stay, and `h` has 8 and is added up.
    #[test]
    fn lists_are_only_for_one_layout() {
        let one: Vec<Rational> = (0..64).map(|k| r(i64::from(k / 8 == (k % 8 + 3) % 8), 1)).collect();
        let other: Vec<Rational> = (0..64).map(|k| r(i64::from(k / 8 / 2 == k % 8), 1)).collect();
        let twice: Vec<Rational> = one.iter().flat_map(|p| vec![p.clone(); 8]).collect();
        let look = |values: &[&[Rational]], steps: &[Vec<usize>], sizes: &[usize]| on_lists(values, steps, sizes, &mut (), &mut |_| ());
        // how `x`, `y` and `h` move in a table over `x, h`, and in one over `h, y`
        let (first, next) = (vec![8, 0, 1], vec![0, 1, 8]);
        let want: Vec<Rational> = (0..64).map(|k| (0..8).map(|h| &one[k / 8 * 8 + h] * &other[h * 8 + k % 8]).sum()).collect();
        assert_eq!(look(&[&one, &other], &[first.clone(), next.clone()], &[8, 8, 8]).unwrap(), want);
        // which of the two is named first does not matter
        assert_eq!(look(&[&other, &one], &[next.clone(), first.clone()], &[8, 8, 8]).unwrap(), want);
        for (what, values, steps) in [
            ("the first is over h, x", [&one, &other], [vec![1, 0, 8], next.clone()]),
            ("the second is over y, h", [&one, &other], [first.clone(), vec![0, 8, 1]]),
            ("the result starts with y", [&one, &other], [vec![0, 8, 1], vec![1, 0, 8]]),
            ("both have x", [&one, &other], [first.clone(), vec![8, 1, 64]]),
            ("the first has x twice", [&twice, &other], [vec![72, 0, 1], next.clone()]),
            ("the second has h twice", [&one, &twice], [first.clone(), vec![0, 1, 72]]),
            ("the first does not have h", [&one, &other], [vec![8, 1, 0], next.clone()]),
        ] {
            assert_eq!(look(&[values[0], values[1]], &steps, &[8, 8, 8]), None, "{what}");
        }
        assert_eq!(look(&[&one], &[first.clone()], &[8, 8, 8]), None);
        assert_eq!(look(&[&one, &other, &one], &[first.clone(), next, first], &[8, 8, 8]), None);
    }

    /// What the lists are not for is done by the loop, and nobody hears of lists.
    #[test]
    fn what_does_not_fit_is_done_by_the_loop() {
        let points = |name: &str| Space::numbered(name, 8).unwrap();
        let full: Vec<Vec<i64>> = (0..8).map(|x| (0..8).map(|y| 1 + (x + y) % 3).collect()).collect();
        let full: Vec<&[i64]> = full.iter().map(Vec::as_slice).collect();
        let dense = Expr::then(vec![rows(&[points("x")], &[points("h")], &full), rows(&[points("h")], &[points("y")], &full)]).unwrap();
        assert_eq!(done(&dense, &["y"]).1, 0);
        // one of the two is enough to skip most of it, but not if there is only one input
        for expr in [
            Expr::then(vec![rows(&[points("x")], &[points("h")], &full), moved("h", "y", |h| h)]).unwrap(),
            Expr::then(vec![moved("x", "h", |h| h), rows(&[points("h")], &[points("y")], &full)]).unwrap(),
        ] {
            assert_eq!(done(&expr, &["y"]).1, 1);
        }
        let state = Expr::then(vec![rows(&[], &[points("h")], &[&[1, 0, 0, 0, 0, 0, 0, 0]]), moved("h", "y", |h| h)]).unwrap();
        assert_eq!(done(&state, &["y"]).1, 0);

        // the wire `x` is in both tables, or twice in one of them
        let x = Space::numbered("x", 4).unwrap();
        let copy = |names: &[(&str, &str)]| Expr::pick(&[x.clone()], names).unwrap();
        let from_two = |a: &str, b: &str, to: &str| {
            let table: Vec<Vec<i64>> = (0..16).map(|k| (0..4).map(|y| i64::from(y == (k / 4 + k) % 4)).collect()).collect();
            rows(&[a, b].map(|n| Space::numbered(n, 4).unwrap()), &[Space::numbered(to, 4).unwrap()], &table.iter().map(Vec::as_slice).collect::<Vec<_>>())
        };
        let keep = |name: &str| Expr::identity(&[Space::numbered(name, 4).unwrap()]).unwrap();
        let shared = Expr::then(vec![copy(&[("a", "x"), ("b", "x"), ("c", "x")]), Expr::beside(vec![from_two("a", "b", "h"), keep("c")]).unwrap(), from_two("h", "c", "y")]).unwrap();
        assert_eq!(done(&shared, &["y"]).1, 0);
        let last: Vec<Vec<i64>> = (0..4).map(|h| (0..4).map(|y| i64::from(h == y)).collect()).collect();
        let last = rows(&[Space::numbered("h", 4).unwrap()], &[Space::numbered("y", 4).unwrap()], &last.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let twice = Expr::then(vec![copy(&[("a", "x"), ("b", "x")]), from_two("a", "b", "h"), last]).unwrap();
        assert_eq!(done(&twice, &["y"]).1, 0);
    }

    fn step() -> Expr {
        Expr::table(&[bit("s")], &[bit("s")], &[vec![r(9, 10), r(1, 10)], vec![r(2, 7), r(5, 7)]]).unwrap()
    }

    fn numbers(answer: &Answer) -> Vec<Vec<Rational>> {
        let Answer::Table { rows, .. } = answer else { panic!("a table") };
        crate::plan::plain(rows)
    }

    /// Two states after many steps, against a sum with one number for each step.
    #[test]
    fn many_steps_take_few_compositions() {
        let limits = Limits::default();
        let start = Expr::state(&bit("s"), &[r(1, 3), r(2, 3)]).unwrap();
        for times in [0u64, 1, 2, 15, 64, 256, 1_024] {
            let expr = Expr::then(vec![start.clone(), Expr::repeat(step(), times).unwrap()]).unwrap();
            // p is the chance of 0, and goes to 2/7 + (9/10 - 2/7) p
            let want = (0..times).fold(r(1, 3), |p, _| r(2, 7) + (r(9, 10) - r(2, 7)) * p);
            for rules in [Rules::all(), Rules::all().without(Rule::Square)] {
                let (plan, ready) = compile(&expr, &Question::about(&["s"]), &rules, &limits).unwrap();
                let mut counts = Counts::default();
                let got = numbers(&ready.run(&mut counts).unwrap());
                assert_eq!(got, [[want.clone(), rat_int(1) - &want]]);
                let squared = plan.steps.iter().any(|s| s.rule == Rule::Square);
                assert_eq!(squared, rules.has(Rule::Square) && times >= 15, "{times}");
                assert!(if squared { counts.compositions <= 21 } else { counts.compositions == times }, "{times}: {counts:?}");
                assert_eq!(plan.declined.iter().any(|d| d.rule == Rule::Square), rules.has(Rule::Square) && !squared);
            }
        }
        // far too many steps are refused before the first
        for (times, code) in [(1 << 20, Code::TooLong), (u64::MAX, Code::TooLong)] {
            let expr = Expr::repeat(step(), times).unwrap();
            assert_eq!(compile(&expr, &Question::about(&["s"]), &Rules::all(), &limits).err().unwrap().code, code);
        }
    }

    /// Steps that differ stay as they are, even if only one number does.
    #[test]
    fn steps_that_vary_are_not_squared() {
        let limits = Limits::default();
        let other = Expr::table(&[bit("s")], &[bit("s")], &[vec![r(9, 10), r(1, 10)], vec![r(3, 7), r(4, 7)]]).unwrap();
        let steps: Vec<Expr> = (0..16).map(|k| if k == 7 { other.clone() } else { step() }).collect();
        let expr = Expr::then(steps).unwrap();
        let (plan, ready) = compile(&expr, &Question::about(&["s"]), &Rules::all(), &limits).unwrap();
        assert!(plan.steps.iter().all(|s| s.rule != Rule::Square) && plan.estimate.compositions == Size::of(0));
        let want = expr.eager_answer(&expr.eager(&limits).unwrap(), &Question::about(&["s"])).unwrap();
        assert_eq!(want.differs(&ready.run(&mut ()).unwrap()), None);
        let same = Expr::repeat(step(), 16).unwrap();
        let (_, ready) = compile(&same, &Question::about(&["s"]), &Rules::all(), &limits).unwrap();
        assert!(want.differs(&ready.run(&mut ()).unwrap()).is_some());

        // A plan that says to square something else is refused.
        let (plan, _) = compile(&same, &Question::about(&["s"]), &Rules::all(), &limits).unwrap();
        assert_eq!(super::ready(&expr, &plan, &limits).err().unwrap().code, Code::Malformed);
        assert_eq!(super::ready(&Expr::repeat(step(), 1).unwrap(), &plan, &limits).err().unwrap().code, Code::Malformed);
    }

    /// A coin of unknown bias is drawn once and used in every step. That is not the same as a
    /// new bias for each step.
    #[test]
    fn what_the_steps_share_is_part_of_the_state() {
        let limits = Limits::default();
        let (c, s) = (bit("c"), bit("s"));
        // `s` stays 0 only while each toss gives 0
        let toss = [vec![r(3, 4), r(1, 4)], vec![r(0, 1), r(1, 1)], vec![r(1, 4), r(3, 4)], vec![r(0, 1), r(1, 1)]];
        let bias = Expr::state(&c, &[r(1, 2), r(1, 2)]).unwrap();
        let zero = Expr::state(&s, &[r(1, 1), r(0, 1)]).unwrap();
        let shared = Expr::then(vec![
            Expr::pick(&[c.clone(), s.clone()], &[("c", "c"), ("d", "c"), ("s", "s")]).unwrap(),
            Expr::beside(vec![Expr::identity(&[c.clone()]).unwrap(), Expr::table(&[bit("d"), s.clone()], &[s.clone()], &toss).unwrap()]).unwrap(),
        ])
        .unwrap();
        let fresh = Expr::then(vec![Expr::beside(vec![bias.clone(), Expr::identity(&[s.clone()]).unwrap()]).unwrap(), Expr::table(&[c.clone(), s.clone()], &[s.clone()], &toss).unwrap()]).unwrap();
        for times in [2u32, 3, 20] {
            let one = Expr::then(vec![Expr::beside(vec![bias.clone(), zero.clone()]).unwrap(), Expr::repeat(shared.clone(), times.into()).unwrap()]).unwrap();
            let each = Expr::then(vec![zero.clone(), Expr::repeat(fresh.clone(), times.into()).unwrap()]).unwrap();
            let [one, each] = [one, each].map(|expr| {
                let (_, ready) = compile(&expr, &Question::about(&["s"]), &Rules::all(), &limits).unwrap();
                numbers(&ready.run(&mut ()).unwrap())[0][0].clone()
            });
            assert_eq!(one, (r(3, 4).pow(times as i32) + r(1, 4).pow(times as i32)) / rat_int(2));
            assert_eq!(each, r(1, 2).pow(times as i32));
            assert_ne!(one, each);
        }
    }

    /// One hidden parent of two children. It is added up only in a product with all of its
    /// tables, and the answer is not the product of what each child does on its own.
    #[test]
    fn a_shared_parent_stays_until_all_children_are_there() {
        let limits = Limits::default();
        let names = [bit("p"), bit("q")];
        let child = |k: usize, name: &str| Expr::table(&names[k..=k], &[bit(name)], &[vec![r(4, 5), r(1, 5)], vec![r(1, 4), r(3, 4)]]).unwrap();
        let parent = Expr::then(vec![Expr::state(&bit("h"), &[r(1, 3), r(2, 3)]).unwrap(), Expr::pick(&[bit("h")], &[("p", "h"), ("q", "h")]).unwrap()]).unwrap();
        let times = 9;
        // one child then goes through many steps, so that the other has to wait for it
        let long = Expr::then(vec![child(0, "s"), Expr::repeat(step(), times).unwrap()]).unwrap();
        for first in [child(0, "s"), long] {
            let expr = Expr::then(vec![parent.clone(), Expr::beside(vec![first, child(1, "y")]).unwrap()]).unwrap();
            let ask = |outputs: &[&str]| {
                let (plan, ready) = compile(&expr, &Question::about(outputs), &Rules::all(), &limits).unwrap();
                (plan, numbers(&ready.run(&mut ()).unwrap())[0].clone())
            };
            let (plan, both) = ask(&["s", "y"]);
            let want = expr.eager(&limits).unwrap();
            assert_eq!(both, want.at(0));
            let (s, y) = (ask(&["s"]).1, ask(&["y"]).1);
            assert_ne!(both[0], &s[0] * &y[0]);
            // the parent is wire 0, and three tables have it, or two and what became of one
            let last = plan.steps.iter().flat_map(|s| &s.premises).find_map(|p| match p {
                Premise::LastUse { wire: 0, tables } => Some(tables.len()),
                _ => None,
            });
            assert!(last.is_some_and(|n| n >= 2), "{last:?}");
        }
    }
}
