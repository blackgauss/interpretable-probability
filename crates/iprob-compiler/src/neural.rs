//! Make a network smaller on a box, for the outputs that are wanted.
//!
//! First it works out how low and how high each unit can get on the box. That goes layer by
//! layer: a weight above 0 takes the low end of a unit to the low end of the sum, and a weight
//! below 0 takes the high end there. It treats the units as if they could all be at their worst
//! at once, so the true range can be smaller, and never larger. Then it goes back from the
//! wanted outputs, and says for each hidden unit if it can be left out, or if it does not need
//! its `max(0, x)`. Layers with no `max(0, x)` between them are joined where that saves work.
//!
//! It never lists the regions in which the network is linear, as there can be very many. So it
//! misses what only they would show: two units that always cancel, for example.

use crate::plan::{
    common_bits, log2_up, plain, q, refuse, Body, Code, Declined, Estimate, Limits, Meter, Net, NetBody, NetLayer, Outcome, Plan, Premise, Question,
    Rule, Rules, Size, Step, BYTES_PER_ENTRY, Q,
};
use iprob::{rat_zero, Network, Rational};
use std::cmp::Ordering;
use std::collections::BTreeSet;

/// Everything that a run needs, so that a plan can be used again.
#[derive(Debug)]
pub struct Ready {
    ranges: Vec<(Rational, Rational)>,
    layers: Vec<Vec<Unit>>,
    /// The places of the wanted outputs in the last layer.
    outputs: Vec<usize>,
}

/// One unit, with only the weights that are not 0.
#[derive(Debug)]
struct Unit {
    weights: Vec<(usize, Rational)>,
    plus: Rational,
    bend: bool,
}

/// Plan a question and get ready to run it. This is all the work that is done once.
pub fn compile(net: &Net, question: &Question, rules: &Rules, limits: &Limits) -> Outcome<(Plan, Ready)> {
    let (wanted, ranges) = net.places(question)?;
    let bounds = bounds(net, &ranges, limits)?;
    let last = bounds.len() - 1;
    let (mut steps, mut declined) = (vec![], vec![]);

    // Go back from what is wanted. `next` are the units of the layer after this one that stay.
    let mut layers: Vec<NetLayer> = vec![];
    let mut next: Vec<usize> = vec![];
    for (l, (weights, plus)) in net.network.layers().iter().enumerate().rev() {
        let (mut no_path, mut dead, mut linear, mut kept, mut bend) = (vec![], vec![], vec![], vec![], vec![]);
        for (unit, (low, high)) in bounds[l].iter().enumerate() {
            let read = match l == last {
                true => wanted.contains(&unit),
                false => next.iter().any(|&n| net.network.layers()[l + 1].0[n][unit] != rat_zero()),
            };
            if !read && rules.has(Rule::SliceOutputs) {
                no_path.push((unit, Premise::NoPath { layer: l, unit }));
                continue;
            }
            if l < last && high.0 <= rat_zero() && rules.has(Rule::DropDead) {
                dead.push((unit, Premise::AtMostZero { layer: l, unit, upper: high.clone() }));
                continue;
            }
            let straight = l < last && low.0 >= rat_zero() && rules.has(Rule::KeepLinear);
            if straight {
                linear.push((unit, Premise::AtLeastZero { layer: l, unit, lower: low.clone() }));
            }
            kept.push(unit);
            bend.push(l < last && !straight);
        }
        let mut say = |rule: Rule, units: Vec<usize>, why: &str| {
            if rules.has(rule) && !units.is_empty() {
                let units = units.into_iter().map(|u| (l, u)).collect();
                declined.push(Declined { rule, within: vec![], nodes: vec![], units, why: why.into() });
            }
        };
        let bent = |test: &dyn Fn(&(Q, Q)) -> bool| kept.iter().zip(&bend).filter(|(&u, b)| **b && test(&bounds[l][u])).map(|(&u, _)| u).collect::<Vec<_>>();
        say(Rule::SliceOutputs, kept.clone(), "they are asked for, or a unit that is kept has a weight for them");
        say(Rule::DropDead, bent(&|b| b.1.0 > rat_zero()), "the bounds leave room above 0");
        say(Rule::KeepLinear, bent(&|b| b.0.0 < rat_zero()), "the bounds leave room below 0");
        say(Rule::Fuse, bent(&|_| true), "they still need max(0, x), so this layer cannot be joined to the next");
        for (rule, found) in [(Rule::SliceOutputs, no_path), (Rule::DropDead, dead), (Rule::KeepLinear, linear)] {
            if found.is_empty() {
                continue;
            }
            let used = |u: usize| weights[u].iter().filter(|w| **w != rat_zero()).count();
            let saves = (rule != Rule::KeepLinear).then(|| Size::of(found.iter().map(|f| used(f.0)).sum()));
            let (units, premises) = found.into_iter().map(|(u, premise)| ((l, u), premise)).unzip();
            steps.push(Step { rule, within: vec![], nodes: vec![], wires: vec![], units, premises, saves });
        }
        // the weights for units that are left out are taken away when the layer before is done
        if let Some(after) = layers.last_mut() {
            after.weights.iter_mut().for_each(|row| *row = kept.iter().map(|&u| row[u].clone()).collect());
        }
        let own = |u: &usize| weights[*u].iter().cloned().map(Q).collect();
        layers.push(NetLayer { covers: (l, l), weights: kept.iter().map(own).collect(), plus: kept.iter().map(|&u| Q(plus[u].clone())).collect(), units: kept.clone(), bend });
        next = kept;
    }
    layers.reverse();
    if rules.has(Rule::Fuse) {
        layers = fuse(net.from.len(), layers, limits, &mut steps, &mut declined);
    }

    let as_given = |(l, (weights, plus)): (usize, &iprob::Layer)| NetLayer {
        covers: (l, l),
        units: (0..plus.len()).collect(),
        weights: q(weights),
        plus: plus.iter().cloned().map(Q).collect(),
        bend: vec![l < last; plus.len()],
    };
    let given: Vec<NetLayer> = net.network.layers().iter().enumerate().map(as_given).collect();
    let no_rules = cost(net, &bounds, &given);
    let estimate = cost(net, &bounds, &layers);
    let outputs = question.outputs.iter().cloned().zip(wanted).collect();
    let body = Body::Network(NetBody { bounds, layers, outputs });
    let plan = Plan { question: question.clone(), rules: rules.clone(), steps, declined, body, no_rules, estimate, observed: None };
    let ready = ready(net, &plan, limits)?;
    Ok((plan, ready))
}

/// How low and how high each unit can get before `max(0, x)`.
fn bounds(net: &Net, ranges: &[(Rational, Rational)], limits: &Limits) -> Outcome<Vec<Vec<(Q, Q)>>> {
    let mut before = ranges.to_vec();
    let mut all = vec![];
    for (weights, plus) in net.network.layers() {
        let mut here = vec![];
        for (row, plus) in weights.iter().zip(plus) {
            let (mut low, mut high) = (plus.clone(), plus.clone());
            for (w, (least, most)) in row.iter().zip(&before) {
                match w.cmp(&rat_zero()) {
                    Ordering::Greater => (low, high) = (low + w * least, high + w * most),
                    Ordering::Less => (low, high) = (low + w * most, high + w * least),
                    Ordering::Equal => {}
                }
            }
            // the next layer would only make them longer
            let bits = longest([&low, &high]);
            if bits > limits.bits as u64 {
                return refuse(Code::TooLong, format!("a bound has {bits} bits; the limit is {}", limits.bits));
            }
            here.push((low, high));
        }
        before = here.iter().map(|(low, high)| (low.clone().max(rat_zero()), high.clone().max(rat_zero()))).collect();
        all.push(here.into_iter().map(|(low, high)| (Q(low), Q(high))).collect());
    }
    Ok(all)
}

/// The longest top or bottom of any of these, in bits.
fn longest<'a>(numbers: impl IntoIterator<Item = &'a Rational>) -> u64 {
    numbers.into_iter().map(|x| x.numer().bits().max(x.denom().bits())).max().unwrap_or(0)
}

/// Multiplications and additions for one point.
fn work(layer: &NetLayer) -> (usize, usize) {
    layer.weights.iter().zip(&layer.plus).fold((0, 0), |(times, plus), (row, shift)| {
        let w = row.iter().filter(|w| w.0 != rat_zero()).count();
        (times + w, plus + if shift.0 == rat_zero() { w.saturating_sub(1) } else { w })
    })
}

/// What it costs to run for one point, by the rules at [`Estimate`].
fn cost(net: &Net, bounds: &[Vec<(Q, Q)>], layers: &[NetLayer]) -> Estimate {
    let units: Vec<usize> = layers.iter().map(|l| l.units.len()).collect();
    let (times, plus) = layers.iter().map(work).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let pairs = units.iter().zip(units.iter().skip(1)).map(|(a, b)| a + b);
    let numbers = layers.iter().flat_map(|l| l.weights.iter().flatten().chain(&l.plus)).chain(bounds.iter().flatten().flat_map(|(a, b)| [a, b]));
    Estimate {
        model_entries: Size::of(net.network.layers().iter().map(|(w, p)| w.iter().map(Vec::len).sum::<usize>() + p.len()).sum()),
        nodes: Size::of(units.iter().sum()),
        largest_table: Size::of(units.iter().copied().max().unwrap_or(0)),
        peak_entries: Size::of(units.iter().copied().chain(pairs).max().unwrap_or(0)),
        additions: Size::of(plus),
        multiplications: Size::of(times),
        compositions: Size::of(0),
        bits: Size(longest(numbers.map(|x| &x.0)).into()),
    }
}

/// `second` after `first`, as one layer: its weights are `W2 W1`, and its shift `W2 b1 + b2`.
/// `width` is how many numbers go into `first`.
fn join(first: &NetLayer, second: &NetLayer, width: usize) -> NetLayer {
    let (mut weights, mut plus) = (vec![], vec![]);
    for (row, shift) in second.weights.iter().zip(&second.plus) {
        let (mut all, mut sum) = (vec![rat_zero(); width], shift.0.clone());
        for ((w, inner), b) in row.iter().zip(&first.weights).zip(&first.plus).filter(|((w, _), _)| w.0 != rat_zero()) {
            sum += &w.0 * &b.0;
            for (slot, v) in all.iter_mut().zip(inner).filter(|(_, v)| v.0 != rat_zero()) {
                *slot += &w.0 * &v.0;
            }
        }
        weights.push(all.into_iter().map(Q).collect());
        plus.push(Q(sum));
    }
    NetLayer { covers: (first.covers.0, second.covers.1), units: second.units.clone(), weights, plus, bend: second.bend.clone() }
}

/// Whether [`join`] stays inside the limits. `spent` is what all of them took until now.
fn can_join(first: &NetLayer, second: &NetLayer, width: usize, spent: &mut usize, limits: &Limits) -> bool {
    let each: Vec<usize> = first.weights.iter().map(|row| 1 + row.iter().filter(|v| v.0 != rat_zero()).count()).collect();
    let more: usize = second.weights.iter().flat_map(|row| row.iter().zip(&each)).filter(|(w, _)| w.0 != rat_zero()).map(|(_, n)| n).sum();
    let entries = second.units.len().saturating_mul(width + 1);
    // the result has no larger bottom than the two common ones multiplied, and its top is at
    // most the size of the numbers longer than that
    let long = |l: &NetLayer| {
        let all = || l.weights.iter().flatten().chain(&l.plus).map(|x| &x.0);
        common_bits(all()) + all().map(|x| x.numer().bits()).max().unwrap_or(0)
    };
    let bits = usize::try_from(long(first) + long(second) + log2_up(&Size::of(first.units.len() + 1)) + 1).unwrap_or(usize::MAX);
    *spent = spent.saturating_add(more);
    *spent <= limits.operations && entries <= limits.entries && bits <= limits.bits && entries.saturating_mul(BYTES_PER_ENTRY + bits / 4) <= limits.bytes
}

/// Join neighbours with no `max(0, x)` between them, where that takes the fewest operations for
/// one point. Joining can cost more, as two layers with few weights can give one with many. A
/// join that costs more can still be a part of a longer one that costs less, so this looks at
/// every way to cut the layers into groups. If two cost the same, it takes fewer layers.
fn fuse(inputs: usize, layers: Vec<NetLayer>, limits: &Limits, steps: &mut Vec<Step>, declined: &mut Vec<Declined>) -> Vec<NetLayer> {
    let n = layers.len();
    let mut spent = 0;
    let mut over = BTreeSet::new();
    // the cheapest way to do all layers before each place: its cost, and its last group
    let mut best: Vec<Option<(usize, NetLayer)>> = (0..=n).map(|_| None).collect();
    for start in 0..n {
        let width = start.checked_sub(1).map_or(inputs, |k| layers[k].units.len());
        let base = best[start].as_ref().map_or(0, |b| b.0);
        let mut group = layers[start].clone();
        for end in start..n {
            let (times, plus) = work(&group);
            let total = base + times + plus;
            if best[end + 1].as_ref().is_none_or(|b| total < b.0) {
                best[end + 1] = Some((total, group.clone()));
            }
            if end + 1 == n || layers[end].bend.contains(&true) {
                break;
            }
            if !can_join(&group, &layers[end + 1], width, &mut spent, limits) {
                over.insert(end);
                break;
            }
            group = join(&group, &layers[end + 1], width);
        }
    }
    let mut out = vec![];
    let mut end = n;
    while end > 0 {
        let (_, group) = best[end].take().expect("each layer alone is a group");
        end = group.covers.0;
        out.push(group);
    }
    out.reverse();
    for group in &out {
        let (first, last) = group.covers;
        for (l, layer) in layers.iter().enumerate().take(last + 1).skip(first) {
            let units: Vec<(usize, usize)> = layer.units.iter().map(|&u| (l, u)).collect();
            if l < last {
                let premises = vec![Premise::NoBend { layer: l }];
                steps.push(Step { rule: Rule::Fuse, within: vec![], nodes: vec![], wires: vec![], units, premises, saves: None });
            } else if l + 1 < n && !layer.bend.contains(&true) {
                let why = match over.contains(&l) {
                    true => "joining this layer to the next would go over a limit",
                    false => "joining this layer to the next would not take fewer operations",
                };
                declined.push(Declined { rule: Rule::Fuse, within: vec![], nodes: vec![], units, why: why.into() });
            }
        }
    }
    out
}

/// Get ready to run a plan that is there already. Check it first if it comes from a file: this
/// only looks at its shape, and not at whether it is right.
pub fn ready(net: &Net, plan: &Plan, limits: &Limits) -> Outcome<Ready> {
    let Body::Network(body) = &plan.body else {
        return refuse(Code::Malformed, "this plan is for a finite model");
    };
    let (wanted, ranges) = net.places(&plan.question)?;
    let given = net.network.layers();
    let (mut from, mut width) = (0, net.from.len());
    for layer in &body.layers {
        let NetLayer { covers, units, weights, plus, bend } = layer;
        let fits = covers.0 == from && covers.0 <= covers.1 && covers.1 < given.len();
        if !fits || units.iter().any(|&u| u >= given[covers.1].1.len()) || units.windows(2).any(|w| w[0] >= w[1]) {
            return refuse(Code::Malformed, "the layers of this plan are not those of the network");
        }
        if [weights.len(), plus.len(), bend.len()] != [units.len(); 3] || weights.iter().any(|row| row.len() != width) {
            return refuse(Code::Malformed, "a layer of this plan has the wrong size");
        }
        (from, width) = (covers.1 + 1, units.len());
    }
    let Some(last) = body.layers.last().filter(|l| from == given.len() && !l.bend.contains(&true)) else {
        return refuse(Code::Malformed, "this plan does not end as the network does");
    };
    let places: Option<Vec<usize>> = body.outputs.iter().map(|(_, unit)| last.units.binary_search(unit).ok()).collect();
    let same = body.outputs.iter().map(|(name, unit)| (name, *unit)).eq(plan.question.outputs.iter().zip(wanted));
    let Some(outputs) = places.filter(|_| same) else {
        return refuse(Code::Malformed, "this plan does not give the wanted outputs");
    };
    limits.allow(&cost(net, &body.bounds, &body.layers))?;
    let unit = |((row, plus), bend): ((Vec<Rational>, &Q), &bool)| Unit::new(row, &plus.0, *bend);
    let layers = body.layers.iter().map(|l| plain(&l.weights).into_iter().zip(&l.plus).zip(&l.bend).map(unit).collect()).collect();
    Ok(Ready { ranges, layers, outputs })
}

impl Unit {
    fn new(weights: Vec<Rational>, plus: &Rational, bend: bool) -> Self {
        Self { weights: weights.into_iter().enumerate().filter(|(_, w)| *w != rat_zero()).collect(), plus: plus.clone(), bend }
    }
}

impl Ready {
    /// Any network as it is, with all outputs and without a plan. A plan can only be compared
    /// fairly with a network that is run in the same way.
    pub fn as_it_is(network: &Network, ranges: Vec<(Rational, Rational)>) -> Self {
        let last = network.layers().len() - 1;
        let layer = |(l, (weights, plus)): (usize, &iprob::Layer)| weights.iter().zip(plus).map(|(row, plus)| Unit::new(row.clone(), plus, l < last)).collect();
        Self { ranges, layers: network.layers().iter().enumerate().map(layer).collect(), outputs: (0..network.layers()[last].1.len()).collect() }
    }

    /// The wanted outputs at `x`. A point outside the box is refused.
    pub fn run(&self, x: &[Rational], meter: &mut impl Meter) -> Outcome<Vec<Rational>> {
        if x.len() != self.ranges.len() {
            return refuse(Code::Malformed, format!("the point has {} numbers, and the network {} inputs", x.len(), self.ranges.len()));
        }
        if let Some(k) = x.iter().zip(&self.ranges).position(|(x, (low, high))| x < low || x > high) {
            return refuse(Code::OutsideBox, format!("input {k} is {}, and the plan is for {} to {}", x[k], self.ranges[k].0, self.ranges[k].1));
        }
        let mut now: Option<Vec<Rational>> = None;
        for layer in &self.layers {
            meter.hold(layer.len());
            let before = now.as_deref().unwrap_or(x);
            let next = layer.iter().map(|unit| unit.at(before, meter)).collect();
            if let Some(done) = now.replace(next) {
                meter.release(done.len());
            }
        }
        let last = now.unwrap_or_default();
        meter.release(last.len());
        Ok(self.outputs.iter().map(|&k| last[k].clone()).collect())
    }
}

impl Unit {
    fn at(&self, x: &[Rational], meter: &mut impl Meter) -> Rational {
        meter.node();
        let mut sum: Option<Rational> = None;
        // `Network::at` skips what is 0 too, and many units are 0 after `max(0, x)`
        for (k, w) in self.weights.iter().filter(|(k, _)| x[*k] != rat_zero()) {
            let part = w * &x[*k];
            meter.multiply(&part);
            sum = Some(match sum {
                None => part,
                Some(sum) => {
                    let sum = sum + part;
                    meter.add(&sum);
                    sum
                }
            });
        }
        let value = match sum {
            None => self.plus.clone(),
            Some(sum) if self.plus == rat_zero() => sum,
            Some(sum) => {
                let sum = sum + &self.plus;
                meter.add(&sum);
                sum
            }
        };
        if self.bend { value.max(rat_zero()) } else { value }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Counts, Model};
    use iprob::{rat_int, Cut, Extreme, Layer, Network, Regions};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    const NET_RULES: [Rule; 4] = [Rule::SliceOutputs, Rule::DropDead, Rule::KeepLinear, Rule::Fuse];

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// A layer of whole numbers. The last number of each row is what is added.
    fn layer(rows: &[&[i64]]) -> Layer {
        rows.iter().map(|row| (row[..row.len() - 1].iter().map(|&w| rat_int(w)).collect::<Vec<_>>(), rat_int(row[row.len() - 1]))).unzip()
    }

    fn net(layers: &[Layer]) -> Net {
        let names = |letter: &str, n: usize| (0..n).map(|k| format!("{letter}{k}")).collect::<Vec<_>>();
        let (from, to) = (names("x", layers[0].0[0].len()), names("y", layers[layers.len() - 1].1.len()));
        let short = |names: &[String]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let (a, b) = (short(&from), short(&to));
        Net::new(&a.iter().map(String::as_str).collect::<Vec<_>>(), &b.iter().map(String::as_str).collect::<Vec<_>>(), layers).unwrap()
    }

    fn ask(net: &Net, outputs: &[&str], ranges: &[(Rational, Rational)], rules: &Rules) -> (Plan, NetBody, Ready) {
        let (plan, ready) = compile(net, &Question::within(outputs, ranges), rules, &Limits::default()).unwrap();
        let Body::Network(body) = plan.body.clone() else { panic!("not a network") };
        (plan, body, ready)
    }

    fn about(plan: &Plan, rule: Rule) -> Vec<(usize, usize)> {
        plan.steps.iter().filter(|s| s.rule == rule).flat_map(|s| s.units.clone()).collect()
    }

    /// The corners of the box, or some of them, its middle, and points inside.
    fn points(ranges: &[(Rational, Rational)], rng: &mut ChaCha8Rng) -> Vec<Vec<Rational>> {
        let n = ranges.len();
        let mut all: Vec<Vec<Rational>> =
            (0..1usize << n.min(4)).map(|c| ranges.iter().enumerate().map(|(k, (low, high))| if c >> (k % 4) & 1 == 1 { high.clone() } else { low.clone() }).collect()).collect();
        all.push(ranges.iter().map(|(low, high)| (low + high) / rat_int(2)).collect());
        for _ in 0..12 {
            all.push(ranges.iter().map(|(low, high)| low + (high - low) * r(rng.random_range(0..=30), 30)).collect());
        }
        all
    }

    fn fraction(rng: &mut ChaCha8Rng) -> Rational {
        r(rng.random_range(-6..=6), rng.random_range(1..=5))
    }

    fn random_net(rng: &mut ChaCha8Rng, widths: &[usize]) -> (Net, Vec<(Rational, Rational)>) {
        let layers: Vec<Layer> = widths
            .windows(2)
            .map(|w| {
                // a large shift makes units that never change sign on the box
                let push = rng.random_range(0..=8);
                let row = |rng: &mut ChaCha8Rng| (0..w[0]).map(|_| if rng.random_range(0..3) == 0 { rat_zero() } else { fraction(rng) }).collect::<Vec<_>>();
                let weights = (0..w[1]).map(|_| row(rng)).collect();
                let plus = (0..w[1]).map(|_| fraction(rng) * rat_int(push)).collect();
                (weights, plus)
            })
            .collect();
        let ranges = (0..widths[0])
            .map(|_| {
                let low = fraction(rng);
                let high = &low + r(rng.random_range(0..=6), 3);
                (low, high)
            })
            .collect();
        (net(&layers), ranges)
    }

    fn all_rule_sets() -> Vec<Rules> {
        (0..16usize).map(|bits| Rules(NET_RULES.iter().enumerate().filter(|(k, _)| bits >> k & 1 == 1).map(|(_, &rule)| rule).collect())).collect()
    }

    /// The plan as a network of the library. A unit without `max(0, x)` in a hidden layer
    /// becomes two, as `x` is `max(0, x) - max(0, -x)`. So this takes nothing for granted.
    fn as_network(net: &Net, body: &NetBody) -> Network {
        let mut before: Vec<Vec<i64>> = vec![];
        let mut layers: Vec<Layer> = vec![];
        for (k, l) in body.layers.iter().enumerate() {
            let hidden = k + 1 < body.layers.len();
            let (mut weights, mut plus) = (vec![], vec![]);
            let mut signs = vec![];
            let picked: Vec<usize> = if hidden { (0..l.units.len()).collect() } else { body.outputs.iter().map(|(_, u)| l.units.binary_search(u).unwrap()).collect() };
            for u in picked {
                let row: Vec<Rational> = match k {
                    0 => l.weights[u].iter().map(|w| w.0.clone()).collect(),
                    _ => l.weights[u].iter().zip(&before).flat_map(|(w, signs)| signs.iter().map(|&s| &w.0 * rat_int(s))).collect(),
                };
                let ways = if hidden && !l.bend[u] { vec![1, -1] } else { vec![1] };
                for &way in &ways {
                    weights.push(row.iter().map(|w| w * rat_int(way)).collect());
                    plus.push(&l.plus[u].0 * rat_int(way));
                }
                signs.push(ways);
            }
            before = signs;
            layers.push((weights, plus));
        }
        let from: Vec<&str> = net.from.iter().map(String::as_str).collect();
        let to: Vec<&str> = body.outputs.iter().map(|(name, _)| name.as_str()).collect();
        Network::new(&from, &to, &layers).unwrap()
    }

    /// The network with only the wanted outputs, in the order asked for.
    fn only(net: &Net, outputs: &[&str]) -> Network {
        let mut layers = net.network.layers().to_vec();
        let (weights, plus) = layers.pop().unwrap();
        let places: Vec<usize> = outputs.iter().map(|o| net.to.iter().position(|n| n == o).unwrap()).collect();
        layers.push(places.iter().map(|&k| (weights[k].clone(), plus[k].clone())).unzip());
        Network::new(&net.from.iter().map(String::as_str).collect::<Vec<_>>(), outputs, &layers).unwrap()
    }

    /// The numbers of the plan are the same as those of the network, for each set of rules and
    /// each question, at the corners of the box and inside it. What is counted fits what was
    /// estimated.
    #[test]
    fn every_set_of_rules_gives_what_the_network_gives() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let mut used: BTreeSet<Rule> = BTreeSet::new();
        for shape in 0..60 {
            let depth = rng.random_range(0..4);
            let mut widths = vec![rng.random_range(1..=4)];
            widths.extend((0..depth).map(|_| rng.random_range(1..=6)));
            widths.push(3);
            let (net, ranges) = random_net(&mut rng, &widths);
            let points = points(&ranges, &mut rng);
            let truth: Vec<Vec<Rational>> = points.iter().map(|x| net.network.at(x).unwrap()).collect();
            for outputs in [&["y0"][..], &["y2", "y1"], &["y0", "y1", "y2"]] {
                let places: Vec<usize> = outputs.iter().map(|o| net.to.iter().position(|n| n == o).unwrap()).collect();
                for rules in all_rule_sets() {
                    let (plan, body, ready) = ask(&net, outputs, &ranges, &rules);
                    used.extend(plan.steps.iter().map(|s| s.rule));
                    assert!(plan.steps.iter().all(|s| rules.has(s.rule) && (s.rule == Rule::Fuse || !s.units.is_empty())));
                    for (x, all) in points.iter().zip(&truth) {
                        let mut counts = Counts::default();
                        let want: Vec<Rational> = places.iter().map(|&k| all[k].clone()).collect();
                        assert_eq!(ready.run(x, &mut counts).unwrap(), want, "shape {shape}, {outputs:?}, {rules:?}");
                        assert_eq!(ready.run(x, &mut ()).unwrap(), want);
                        assert_eq!(counts.held, 0);
                        let e = &plan.estimate;
                        for (counted, most) in [(counts.multiplications, &e.multiplications), (counts.additions, &e.additions)] {
                            assert!(Size(counted.into()) <= *most);
                        }
                        for (counted, exact) in [(counts.nodes, &e.nodes), (counts.largest_table, &e.largest_table), (counts.peak_entries, &e.peak_entries)] {
                            assert_eq!(Size(counted.into()), *exact);
                        }
                    }
                    // no rule may make a plan that takes more than the network as given
                    let total = |e: &Estimate| &e.multiplications.0 + &e.additions.0;
                    assert!(total(&plan.estimate) <= total(&plan.no_rules));
                    if rules.has(Rule::Fuse) {
                        let (apart, ..) = ask(&net, outputs, &ranges, &rules.clone().without(Rule::Fuse));
                        assert!(total(&plan.estimate) <= total(&apart.estimate));
                    }
                    if rules.0.is_empty() {
                        assert_eq!(plan.estimate, plan.no_rules);
                    }
                    assert_eq!(body.layers.first().unwrap().covers.0, 0);
                }
            }
        }
        assert_eq!(used, NET_RULES.into(), "some rule was never used");
    }

    /// On tiny networks the library lists every region, and says if two networks are the same
    /// at all points of the box, and not only at some. It also says how far each unit can go.
    #[test]
    fn plans_are_the_same_function_on_the_whole_box() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let (mut tight, mut loose, mut elsewhere) = (0, 0, 0);
        for _ in 0..30 {
            let hidden = rng.random_range(1..=2);
            let mut widths = vec![rng.random_range(1..=2)];
            widths.extend((0..hidden).map(|_| rng.random_range(1..=3)));
            widths.push(2);
            let (net, ranges) = random_net(&mut rng, &widths);
            let inside = Cut::within(&ranges);
            for outputs in [&["y1"][..], &["y1", "y0"]] {
                let given = only(&net, outputs).regions().unwrap();
                for rules in [Rules::all(), Rules::all().without(Rule::Fuse), Rules::all().without(Rule::SliceOutputs)] {
                    let (_, body, _) = ask(&net, outputs, &ranges, &rules);
                    let small = as_network(&net, &body).regions().unwrap();
                    assert_eq!(given.differ(&small, &inside).unwrap(), None);
                    elsewhere += usize::from(given.differ(&small, &[]).unwrap().is_some());
                }
            }
            // the bounds of each layer, against the true ends of the network cut off there
            let (_, body, _) = ask(&net, &["y0"], &ranges, &Rules::all());
            for (l, bounds) in body.bounds.iter().enumerate() {
                let names: Vec<String> = (0..bounds.len()).map(|k| format!("u{k}")).collect();
                let from: Vec<&str> = net.from.iter().map(String::as_str).collect();
                let cut = Regions::network(&from, &names.iter().map(String::as_str).collect::<Vec<_>>(), &net.network.layers()[..=l]).unwrap();
                for (name, (low, high)) in names.iter().zip(bounds) {
                    let (Extreme::Is { value: least, .. }, Extreme::Is { value: most, .. }) = (cut.lowest(name, &inside).unwrap(), cut.highest(name, &inside).unwrap()) else {
                        panic!("a box has ends")
                    };
                    assert!(low.0 <= least && most <= high.0);
                    // with one layer nothing is lost
                    assert!(l > 0 || (low.0 == least && high.0 == most));
                    if low.0 == least && high.0 == most { tight += 1 } else { loose += 1 }
                }
            }
        }
        // both kinds of bounds are there, and some plans are only right on their box
        assert!(tight > 0 && loose > 0 && elsewhere > 0, "{tight} {loose} {elsewhere}");
    }

    /// Two branches that share nothing. Only the question changes, and so does what is kept.
    #[test]
    fn the_question_chooses_the_branch() {
        let net = net(&[layer(&[&[1, 0, 0], &[-1, 0, 0], &[0, 1, 0], &[0, -1, 0]]), layer(&[&[1, 1, 0, 0, 0], &[0, 0, 1, 1, 0]])]);
        let ranges = vec![(rat_int(-1), rat_int(1)); 2];
        let (first, one, _) = ask(&net, &["y0"], &ranges, &Rules::all());
        let (second, two, _) = ask(&net, &["y1"], &ranges, &Rules::all());
        assert_eq!((&one.layers[0].units, &two.layers[0].units), (&vec![0, 1], &vec![2, 3]));
        assert_eq!(about(&first, Rule::SliceOutputs), [(1, 1), (0, 2), (0, 3)]);
        assert_eq!(about(&second, Rule::SliceOutputs), [(1, 0), (0, 0), (0, 1)]);
        assert_eq!(first.steps[0].saves, Some(Size::of(2)));
        let (_, both, _) = ask(&net, &["y1", "y0"], &ranges, &Rules::all());
        assert_eq!(both.outputs, [("y1".to_string(), 1), ("y0".to_string(), 0)]);
        assert_eq!(both.layers[0].units, [0, 1, 2, 3]);
        let (_, whole, _) = ask(&net, &["y0"], &ranges, &Rules::all().without(Rule::SliceOutputs));
        assert_eq!(whole.layers[0].units, [0, 1, 2, 3]);
    }

    /// `x` from 0: `x` is never below 0 and `-x` never above it, with 0 reached in both. A
    /// little more room, and both need their `max(0, x)`.
    #[test]
    fn a_unit_that_only_touches_zero() {
        let net = net(&[layer(&[&[1, 0], &[-1, 0]]), layer(&[&[3, 5, 1]])]);
        let (plan, body, ready) = ask(&net, &["y0"], &[(rat_int(0), rat_int(2))], &Rules::all());
        assert_eq!((about(&plan, Rule::KeepLinear), about(&plan, Rule::DropDead)), (vec![(0, 0)], vec![(0, 1)]));
        assert_eq!(plan.steps.iter().find(|s| s.rule == Rule::DropDead).unwrap().premises, [Premise::AtMostZero { layer: 0, unit: 1, upper: Q(rat_int(0)) }]);
        assert_eq!((body.layers.len(), &body.layers[0].weights, &body.layers[0].plus), (1, &q(&[vec![rat_int(3)]]), &vec![Q(rat_int(1))]));
        assert_eq!(ready.run(&[rat_int(0)], &mut ()).unwrap(), [rat_int(1)]);

        let below = (r(-1, 1_000_000), rat_int(2));
        let (plan, body, ready) = ask(&net, &["y0"], &[below.clone()], &Rules::all());
        assert!(plan.steps.is_empty());
        assert_eq!(body.layers[0].bend, [true, true]);
        assert_eq!(plan.declined.iter().map(|d| d.rule).collect::<BTreeSet<_>>(), NET_RULES.into());
        assert_eq!(ready.run(&[below.0], &mut ()).unwrap(), [rat_int(1) + r(5, 1_000_000)]);
    }

    /// The low end takes the high end of what has a weight below 0, after `max(0, x)`.
    #[test]
    fn weights_of_both_signs() {
        let net = net(&[layer(&[&[1, -2, 1], &[-1, 1, 0]]), layer(&[&[2, -3, 1]])]);
        let (_, body, _) = ask(&net, &["y0"], &[(rat_int(-1), rat_int(2)), (rat_int(0), rat_int(3))], &Rules::all());
        let pair = |a: i64, b: i64| (Q(rat_int(a)), Q(rat_int(b)));
        assert_eq!(body.bounds, [vec![pair(-6, 3), pair(-2, 4)], vec![pair(-11, 7)]]);
    }

    /// Eight numbers added up, and then given to eight units. Two layers take 16
    /// multiplications, and one takes 64. Then a sum of all of them makes one layer best again.
    #[test]
    fn joining_can_fill_a_layer_with_weights() {
        let sum = |n: usize| (vec![vec![rat_int(1); n]], vec![rat_zero()]);
        let spread = |n: i64| (1..=n).map(|k| (vec![rat_int(k)], rat_zero())).unzip();
        let ranges = vec![(rat_int(0), rat_int(1)); 8];
        let narrow = net(&[sum(8), spread(8)]);
        let names: Vec<&str> = narrow.to.iter().map(String::as_str).collect();
        let (plan, body, _) = ask(&narrow, &names, &ranges, &Rules::all());
        assert_eq!((body.layers.len(), plan.estimate.multiplications.clone()), (2, Size::of(16)));
        assert_eq!(plan.declined.last().map(|d| (d.rule, d.units.clone())), Some((Rule::Fuse, vec![(0, 0)])));
        let dense = join(&body.layers[0], &body.layers[1], 8);
        assert_eq!(work(&dense), (64, 56));

        let (plan, body, _) = ask(&net(&[sum(8), spread(8), sum(8)]), &["y0"], &ranges, &Rules::all());
        assert_eq!((body.layers.len(), body.layers[0].covers, plan.estimate.multiplications.clone()), (1, (0, 2), Size::of(8)));
        // three layers in one are two steps, and no step is said to be both used and not used
        assert_eq!(plan.steps.iter().filter(|s| s.rule == Rule::Fuse).count(), 2);
        assert!(plan.declined.iter().all(|d| d.rule != Rule::Fuse));
    }

    /// If no unit of a layer is ever above 0, only what is added after it is left.
    #[test]
    fn a_layer_with_nothing_left() {
        let net = net(&[layer(&[&[1, 1, -3], &[2, 0, -5]]), layer(&[&[4, 5, 7], &[1, 0, -2]]), layer(&[&[2, 1, 1]])]);
        let ranges = vec![(rat_int(0), rat_int(1)); 2];
        let (plan, body, ready) = ask(&net, &["y0"], &ranges, &Rules::all());
        assert_eq!(body.layers.len(), 1);
        assert_eq!((&body.layers[0].weights, &body.layers[0].plus), (&q(&[vec![rat_int(0); 2]]), &vec![Q(rat_int(15))]));
        assert_eq!(plan.estimate.multiplications, Size::of(0));
        assert_eq!(ready.run(&[r(1, 3), r(1, 7)], &mut ()).unwrap(), [rat_int(15)]);
        let empty = plan.steps.iter().filter(|s| s.rule == Rule::Fuse && s.units.is_empty()).count();
        assert_eq!(empty, 1);
        let (_, body, ready) = ask(&net, &["y0"], &ranges, &Rules::all().without(Rule::Fuse));
        assert_eq!(body.layers.iter().map(|l| l.units.len()).collect::<Vec<_>>(), [0, 1, 1]);
        assert_eq!(ready.run(&[r(1, 3), r(1, 7)], &mut ()).unwrap(), [rat_int(15)]);
    }

    /// Each layer can make the fractions longer, and one joined layer has them all.
    #[test]
    fn fractions_get_longer_with_each_layer() {
        let mut last = 0;
        for depth in 1..=6 {
            let layers: Vec<Layer> = (0..depth).map(|_| (vec![vec![r(1, 3), r(2, 7)], vec![r(3, 5), r(1, 11)]], vec![r(1, 13), r(1, 2)])).collect();
            let (plan, body, ready) = ask(&net(&layers), &["y0", "y1"], &[(rat_int(0), rat_int(1)), (rat_int(0), rat_int(1))], &Rules::all());
            assert_eq!(body.layers.len(), 1);
            let mut counts = Counts::default();
            ready.run(&[r(1, 3), r(1, 5)], &mut counts).unwrap();
            let bits = u64::try_from(plan.estimate.bits.0).unwrap();
            assert!(bits > last && counts.denominator_bits > last, "{bits} after {last}");
            last = bits;
        }
        let tight = Limits { bits: 8, ..Limits::default() };
        let long = net(&[(vec![vec![r(1, 1_009)]], vec![r(1, 1_013)])]);
        let refused = compile(&long, &Question::within(&["y0"], &[(rat_int(0), rat_int(1))]), &Rules::all(), &tight);
        assert_eq!(refused.unwrap_err().code, Code::TooLong);
    }

    /// If joining goes over a limit, the layers stay apart and the plan says so.
    #[test]
    fn a_join_over_a_limit_is_not_done() {
        let net = net(&[layer(&[&[1, 2, 0], &[3, 4, 0]]), layer(&[&[1, 1, 0], &[1, 2, 0], &[2, 1, 0]])]);
        let ranges = vec![(rat_int(0), rat_int(1)); 2];
        // a point takes 15 operations, and joining 18
        let few = Limits { operations: 15, ..Limits::default() };
        let (plan, ready) = compile(&net, &Question::within(&["y0", "y1", "y2"], &ranges), &Rules::all(), &few).unwrap();
        assert!(about(&plan, Rule::Fuse).is_empty());
        assert!(plan.declined.last().unwrap().why.contains("over a limit"));
        assert_eq!(ready.run(&[rat_int(1), rat_int(1)], &mut ()).unwrap(), [rat_int(10), rat_int(17), rat_int(13)]);
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let net = net(&[layer(&[&[1, 0]]), layer(&[&[1, 0], &[2, 0]])]);
        let code = |question: &Question| compile(&net, question, &Rules::all(), &Limits::default()).unwrap_err().code;
        let range = |a: i64, b: i64| vec![(rat_int(a), rat_int(b))];
        assert_eq!(code(&Question::about(&["y0"])), Code::Malformed);
        assert_eq!(code(&Question::within(&["y0"], &[])), Code::Malformed);
        assert_eq!(code(&Question::within(&["y0"], &range(1, 0))), Code::Malformed);
        assert_eq!(code(&Question::within(&["y0", "y0"], &range(0, 1))), Code::Malformed);
        assert_eq!(code(&Question::within(&["z"], &range(0, 1))), Code::UnknownOutput);
        let small = Limits { operations: 2, ..Limits::default() };
        let twice = Question::within(&["y0", "y1"], &range(-1, 1));
        assert_eq!(compile(&net, &twice, &Rules::all(), &small).unwrap_err().code, Code::TooLong);

        // a point outside the box, also if it is only just outside, and one of the wrong length
        let (_, _, ready) = ask(&net, &["y1"], &range(0, 1), &Rules::all());
        let at = |x: &[Rational]| ready.run(x, &mut ()).map_err(|why| why.code);
        assert_eq!(at(&[rat_int(1)]), Ok(vec![rat_int(2)]));
        assert_eq!(at(&[r(1_000_001, 1_000_000)]), Err(Code::OutsideBox));
        assert_eq!(at(&[r(-1, 1_000_000)]), Err(Code::OutsideBox));
        assert_eq!(at(&[]), Err(Code::Malformed));

        // a wrong row in a part that no question needs
        let bad = r#"{"network":{"from":["x"],"to":["y"],"layers":[{"weights":[["1"],["1","2"]],"plus":["0","0"]},{"weights":[["1","0"]],"plus":["0"]}]}}"#;
        assert_eq!(Model::from_json(&serde_json::from_str(bad).unwrap()).unwrap_err().code, Code::Malformed);
    }

    /// A plan that was written as text runs as before, and one with the wrong shape does not.
    #[test]
    fn a_plan_from_a_file() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let (net, ranges) = random_net(&mut rng, &[2, 4, 3, 2]);
        let (plan, _, first) = ask(&net, &["y1"], &ranges, &Rules::all().without(Rule::Fuse));
        let read: Plan = serde_json::from_str(&serde_json::to_string(&plan).unwrap()).unwrap();
        assert_eq!(read, plan);
        let again = ready(&net, &read, &Limits::default()).unwrap();
        for x in points(&ranges, &mut rng) {
            assert_eq!(again.run(&x, &mut ()).unwrap(), first.run(&x, &mut ()).unwrap());
        }
        let changes: [fn(&mut NetBody); 8] = [
            |b| b.layers[0].covers = (0, 1),
            |b| drop(b.layers.pop()),
            |b| b.layers.clear(),
            |b| b.layers[0].weights.push(vec![]),
            |b| drop(b.layers[2].weights[0].pop()),
            |b| b.layers[2].bend[0] = true,
            |b| b.outputs[0].1 = 0,
            |b| b.outputs[0].0 = "y0".into(),
        ];
        for (k, change) in changes.iter().enumerate() {
            let mut bad = plan.clone();
            let Body::Network(body) = &mut bad.body else { panic!("not a network") };
            change(body);
            assert_eq!(ready(&net, &bad, &Limits::default()).unwrap_err().code, Code::Malformed, "change {k}");
        }
    }
}
