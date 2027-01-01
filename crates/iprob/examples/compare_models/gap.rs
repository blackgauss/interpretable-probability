//! How far apart two networks can get, for every input in a range.
//!
//! `Regions` can say this already: subtract one network from the other and ask for the
//! highest value. That lists all regions of both, everywhere, and there are soon too many.
//! This looks only where the answer can still be:
//!
//! 1. For the inputs that are left, find how far what goes into each unit can go. Then find a
//!    straight line that the difference never exceeds, from the output back to the inputs, and
//!    again a few times for the inputs where the last line was highest.
//! 2. If that is not above a difference that was already found, there is nothing to look for.
//! 3. Else pick a unit that can be on or off, and look at both cases.
//! 4. If all units are settled, the difference is a straight line. If its highest point still
//!    matters, `Regions::highest` finds it in fractions.
//!
//! Always as many parts are looked at side by side, on all processors, so what comes out is the
//! same on every computer.
//!
//! Units are compared in pairs, the first of one network with the first of the other and so
//! on. If `a` and `b` go into two units, what comes out differs by no more than `a - b` does,
//! and in the same direction. So two versions of one network need few steps, as most of their
//! units never have to be settled. For other networks the answer is as right, but slower.
//!
//! **What is exact.** The difference that was found is a fraction, worked out by the networks at
//! an input that is given. The lines are in decimals, and each carries a margin that is
//! never less than what rounding can have changed. The margin always counts against us, so the
//! limit holds for the networks as they are, in fractions.

use iprob::{rat_f64, rat_float, rat_int, Cut, Error, Extreme, Gauss, Layer, Network, Rational, Regions, Result};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// The lowest and the highest that an input can be.
pub type Range = (Rational, Rational);

/// How many parts are looked at side by side. More of them keep more processors busy, but some would
/// have been left out if the others had been done first.
const AT_ONCE: usize = 32;

/// Inputs that are tried are a multiple of one over this, on a scale from -1 to 1.
const SHORT: f64 = (1u64 << 30) as f64;

/// The most that one network gives above another.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gap {
    /// The largest difference that was found. It is what comes out at `at`, exactly.
    pub found: Rational,
    /// It is never more than this.
    pub limit: Rational,
    /// The inputs with that difference.
    pub at: Vec<Rational>,
    /// How many times the range was looked at, or a part of it.
    pub steps: usize,
}

/// The most that output `k` of `one` is above that of `other`, with each input in its range. It
/// can be negative. The search ends when `limit` is at most `close` above `found`, or after
/// `steps` steps. Then `limit` still holds, but is further away.
///
/// The networks need the same number of inputs and outputs. They may have other layers.
pub fn most_above(one: &Network, other: &Network, k: usize, within: &[Range], close: &Rational, steps: usize) -> Result<Gap> {
    let (n, outs) = (one.layers()[0].0[0].len(), one.layers().last().expect("a layer").1.len());
    let bad = |why: &str| Err(Error::Malformed(why.into()));
    if other.layers()[0].0[0].len() != n || other.layers().last().expect("a layer").1.len() != outs {
        return bad("the networks do not have the same inputs and outputs");
    }
    if within.len() != n {
        return Err(Error::SizeMismatch { got: within.len(), want: n });
    }
    if k >= outs {
        return Err(Error::IndexOutOfBounds(k));
    }
    if within.iter().any(|(low, high)| low > high) || steps == 0 || *close < rat_int(0) {
        return bad("every range needs a low end that is not above the high end, `close` is not below 0, and there has to be a step");
    }
    let difference = |x: &[Rational]| -> Result<Rational> { Ok(&one.at(x)?[k] - &other.at(x)?[k]) };
    let search = Search::new(one, other, k, within)?;

    // Fractions take long. So look for good inputs in decimals, and work out only the best.
    let (mut tried, x) = search.climb(vec![0.0; n]);
    let mut at = search.inputs(&x);
    let mut found = difference(&at)?;
    let mut enough = under(&(&found + close));

    // the largest limit of all that was put aside
    let mut limit = f64::NEG_INFINITY;
    let mut left = BinaryHeap::from([Part { limit: f64::MAX, last: 0 }]);
    let mut splits = Splits(vec![]);
    let mut used = 0;
    loop {
        // Take the parts with the largest limits, always as many, so that the number of processors
        // changes nothing but the time.
        let mut parts = vec![];
        while parts.len() < AT_ONCE.min(steps - used) && left.peek().is_some_and(|p| p.limit > enough) {
            parts.extend(left.pop());
        }
        if parts.is_empty() {
            break;
        }
        used += parts.len();
        let looks = side_by_side(&parts, |part| {
            let (signs, cuts) = splits.path(part.last);
            let (top, x, split, on) = search.above(&signs, &cuts);
            (top, search.climb(x), split, signs, on)
        });
        for (part, (top, (value, x), split, signs, on)) in parts.iter().zip(looks) {
            // A new line can be worse than that of the whole that this is a part of, which also holds.
            let top = top.min(part.limit);
            if top == f64::MAX {
                return bad("the numbers in these networks are too large");
            }
            if value > tried {
                tried = value;
                let x = search.inputs(&x);
                let here = difference(&x)?;
                if here > found {
                    (found, at) = (here, x);
                    enough = under(&(&found + close));
                }
            }
            if top <= enough {
                limit = limit.max(top);
            } else if let Some((place, when)) = split {
                left.extend(splits.add(part.last, place, when).map(|last| Part { limit: top, last }));
            } else if let Some((top, x)) = search.exact(&signs, &on)? {
                assert_eq!(difference(&x)?, top, "a settled part is one straight line");
                if top > found {
                    (found, at) = (top, x);
                    enough = under(&(&found + close));
                }
            }
        }
    }
    // Of all that were not looked at, the first has the largest limit.
    let limit = left.peek().map_or(limit, |p| limit.max(p.limit));
    let limit = rat_float(limit).map_or(found.clone(), |limit| limit.max(found.clone()));
    Ok(Gap { limit, found, at, steps: used })
}

/// The same for each, on all processors. What comes out is in the order of what goes in.
fn side_by_side<T: Sync, U: Send>(all: &[T], look: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let processors = std::thread::available_parallelism().map_or(1, usize::from);
    std::thread::scope(|scope| {
        let look = &look;
        let threads: Vec<_> = all.chunks(all.len().div_ceil(processors).max(1)).map(|some| scope.spawn(move || some.iter().map(look).collect::<Vec<U>>())).collect();
        threads.into_iter().flat_map(|t| t.join().expect("a look does not fail")).collect()
    })
}

/// A number in decimals next to this one, and never above it.
fn under(x: &Rational) -> f64 {
    let mut near = rat_f64(x);
    while near > f64::NEG_INFINITY && rat_float(near).is_none_or(|near| near > *x) {
        near = near.next_down();
    }
    near
}

/// `by x + plus`, for `x` from -1 to 1, in decimals. What it stands for is nowhere further from it
/// than `margin`.
#[derive(Debug, Clone)]
struct Line {
    by: Vec<f64>,
    plus: f64,
    margin: f64,
}

/// More than one sum or product can be off, as a share of it.
const OFF: f64 = 4.0 * f64::EPSILON;

impl Line {
    fn flat(n: usize, plus: f64) -> Self {
        Self { by: vec![0.0; n], plus, margin: OFF * plus.abs() }
    }

    /// No less than its size anywhere.
    fn size(&self) -> f64 {
        self.by.iter().map(|w| w.abs()).sum::<f64>() + self.plus.abs()
    }

    /// Add `times` the other. `times` may be off by its last digit.
    fn add(&mut self, times: f64, other: &Line) {
        if times == 0.0 {
            return;
        }
        self.by.iter_mut().zip(&other.by).for_each(|(a, b)| *a += times * b);
        self.plus += times * other.plus;
        // Each entry is off by a share of the product and of the sum. The last part is for numbers
        // that are too small for shares.
        let rounding = OFF * (times.abs() * other.size() + self.size()) + f64::MIN_POSITIVE;
        self.margin = (self.margin + times.abs() * other.margin + rounding) * (1.0 + OFF);
    }

    fn minus(&self) -> Self {
        Self { by: self.by.iter().map(|w| -w).collect(), plus: -self.plus, margin: self.margin }
    }

    /// Never less than what it stands for.
    fn most(&self) -> f64 {
        let far = self.by.iter().map(|w| w.abs()).sum::<f64>();
        self.plus + far + self.margin + OFF * (self.by.len() + 2) as f64 * (far + self.plus.abs() + self.margin)
    }

    fn least(&self) -> f64 {
        -self.minus().most()
    }
}

/// Two lines with a number always between them.
#[derive(Debug, Clone)]
struct Between {
    low: Line,
    high: Line,
    /// Both stand for the same line, and the number is on it.
    one: bool,
    /// It is never below `least` or above `most`. That can say more than the lines.
    least: f64,
    most: f64,
}

impl Between {
    fn new(low: Line, high: Line, one: bool) -> Self {
        Self { least: low.least(), most: high.most(), low, high, one }
    }

    fn just(line: Line) -> Self {
        Self::new(line.clone(), line, true)
    }

    fn minus(&self) -> Self {
        Self { low: self.high.minus(), high: self.low.minus(), one: self.one, least: -self.most, most: -self.least }
    }

    fn sum<'a>(n: usize, terms: impl IntoIterator<Item = (f64, &'a Between)>, plus: f64) -> Self {
        let (mut below, mut above, mut one) = (Line::flat(n, plus), Line::flat(n, plus), true);
        for (w, b) in terms.into_iter().filter(|(w, _)| *w != 0.0) {
            let (low, high) = if w > 0.0 { (&b.low, &b.high) } else { (&b.high, &b.low) };
            below.add(w, low);
            above.add(w, high);
            one &= b.one;
        }
        Self::new(below, above, one)
    }

    /// Look at how far it goes inside the cuts only, if its sign is open.
    fn narrow(&mut self, program: &mut Program) {
        if self.on().is_none() && !program.cuts.is_empty() {
            self.most = self.most.min(program.most(&self.high).0);
            self.least = self.least.max(-program.most(&self.low.minus()).0);
        }
    }

    /// Whether a unit is on if this goes in, or nothing if it can be both.
    fn on(&self) -> Option<bool> {
        if self.least >= 0.0 { Some(true) } else { (self.most <= 0.0).then_some(false) }
    }

    /// What comes out of a unit.
    fn relu(&self, on: Option<bool>) -> Self {
        let zero = || Line::flat(self.low.by.len(), 0.0);
        match on {
            Some(true) => self.clone(),
            Some(false) => Self::just(zero()),
            None => {
                let (slope, plus) = chord(self.least, self.most);
                let mut high = Line::flat(self.low.by.len(), plus);
                high.add(slope, &self.high);
                Self::new(if self.most > -self.least { self.low.clone() } else { zero() }, high, false)
            }
        }
    }
}

/// `slope z + plus` that is not below `max(0, z)` for `z` from `least` to `most`. It is not below at
/// both ends, and so nowhere between them. That holds for any slope from 0 to 1.
fn chord(least: f64, most: f64) -> (f64, f64) {
    if least >= 0.0 {
        return (1.0, 0.0);
    }
    if most <= 0.0 {
        return (0.0, 0.0);
    }
    let slope = (most / (most - least)).clamp(0.0, 1.0);
    (slope, (-least * slope).max((1.0 - slope) * most) * (1.0 + 2.0 * OFF))
}

/// A layer, a pair of units in it, and which of the two.
type Place = (usize, usize, usize);

/// The inputs for which some units are on and some are off. Very many of these can wait, so each
/// has only the number of the last split that led to it.
#[derive(Debug, Clone)]
struct Part {
    /// The difference is never more than this here.
    limit: f64,
    last: usize,
}

/// All splits: the `last` of the part that was split, the unit, and what goes into it. The two
/// sides of split `i` have the numbers `2 i + 1`, where the unit is on, and `2 i + 2`. The whole has 0.
struct Splits(Vec<(usize, Place, Line)>);

impl Splits {
    fn add(&mut self, last: usize, place: Place, when: Line) -> [usize; 2] {
        self.0.push((last, place, when));
        [2 * self.0.len() - 1, 2 * self.0.len()]
    }

    /// The units that were split on the way to a part, the first one first, and whether each is on.
    /// And a cut for each, which is not below 0 there.
    fn path(&self, mut last: usize) -> (Vec<(Place, bool)>, Vec<Line>) {
        let (mut signs, mut cuts) = (vec![], vec![]);
        while last > 0 {
            let (before, place, when) = &self.0[(last - 1) / 2];
            let on = last % 2 == 1;
            signs.push((*place, on));
            cuts.push(if on { when.clone() } else { when.minus() });
            last = *before;
        }
        signs.reverse();
        cuts.reverse();
        (signs, cuts)
    }
}

impl Ord for Part {
    fn cmp(&self, other: &Self) -> Ordering {
        self.limit.total_cmp(&other.limit).then(self.last.cmp(&other.last))
    }
}

impl PartialOrd for Part {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Part {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Part {}

/// A layer of both networks in decimals: the weights and shifts of each, and those of the first
/// minus those of the second, which is worked out before anything is rounded.
type Decimals = [(Vec<Vec<f64>>, Vec<f64>); 3];

/// How many lines to try for a part. Each is the best at the inputs where the last was highest.
const ROUNDS: usize = 3;

/// A pair of units: what goes into the first, into the second, and the difference of the two. And
/// which of the two units are on, if that is settled.
struct Pair {
    z: [Between; 3],
    on: [Option<bool>; 2],
}

/// The line that was used for a pair: what comes out, `out` times, is not above `into` times what
/// goes in, plus `plus`.
struct Used {
    at: (usize, usize),
    out: [f64; 3],
    into: [f64; 3],
    plus: f64,
}

impl Pair {
    /// With `c` how often the first output, the second and their difference are in a sum: how often
    /// the three that go in are in a line that is not below that sum, and what to add. There are two
    /// ways, and this takes the lower one for the `z` given.
    fn above(&self, c: &[f64; 3], z: [f64; 2]) -> ([f64; 3], f64) {
        let relu = |c: f64, which: usize| {
            let (slope, plus) = match self.on[which] {
                Some(on) => (f64::from(on), 0.0),
                None if c > 0.0 => chord(self.z[which].least, self.z[which].most),
                None => (f64::from(z[which] > 0.0), 0.0), // `max(0, z)` is not below 0 or `z`
            };
            (c * slope, c * plus)
        };
        // The difference of what comes out is from `min(0, z)` to `max(0, z)`.
        let both = self.on == [Some(true); 2];
        let (slope, plus) = match &self.z[2] {
            _ if both => (1.0, 0.0),
            z if c[2] > 0.0 => chord(z.least, z.most),
            z => {
                let (slope, plus) = chord(-z.most, -z.least);
                (slope, -plus)
            }
        };
        let ((a, p), (b, q)) = (relu(c[0], 0), relu(c[1], 1));
        let joint = ([a, b, c[2] * slope], p + q + c[2] * plus);
        // or what the two say on their own
        let ((a, p), (b, q)) = (relu(c[0] + c[2], 0), relu(c[1] - c[2], 1));
        let apart = ([a, b, 0.0], p + q);
        // If one is off, the difference is what the other says.
        let off = self.on.contains(&Some(false));
        if both || !off && value(&joint.0, joint.1, z) <= value(&apart.0, apart.1, z) { joint } else { apart }
    }
}

/// A line in what goes into a pair, at some place.
fn value(c: &[f64; 3], plus: f64, [a, b]: [f64; 2]) -> f64 {
    c[0] * a + c[1] * b + c[2] * (a - b) + plus
}

/// What goes into a pair of units, from what comes out of the layer before.
fn goes_in([(wa, sa), (wb, sb), (wd, sd)]: &Decimals, i: usize, [a, b, d]: &[Vec<Between>; 3]) -> [Between; 3] {
    let n = a[0].low.by.len();
    let one = |w: &[f64], h: &[Between], s: f64| Between::sum(n, w.iter().copied().zip(h), s);
    // `A a + s - B b - t` is `A (a - b) + (A - B) b + s - t`
    [one(&wa[i], a, sa[i]), one(&wb[i], b, sb[i]), Between::sum(n, wa[i].iter().copied().zip(d).chain(wd[i].iter().copied().zip(b)), sd[i])]
}

struct Search {
    n: usize,
    k: usize,
    /// The middle of each range, and half its length. The networks here take inputs from -1 to 1.
    scale: Vec<(Rational, Rational)>,
    exact: [Vec<Layer>; 2],
    decimals: Vec<Decimals>,
    /// What goes into the first layer, which is the same in every part.
    first: Vec<[Between; 3]>,
}

impl Search {
    fn new(one: &Network, other: &Network, k: usize, within: &[Range]) -> Result<Self> {
        let half = Rational::new(1.into(), 2.into());
        let scale: Vec<_> = within.iter().map(|(low, high)| ((low + high) * &half, (high - low) * &half)).collect();
        let (mut a, mut b) = alike(one.layers(), other.layers(), within);
        for (matrix, shift) in [&mut a[0], &mut b[0]] {
            for (row, s) in matrix.iter_mut().zip(shift) {
                for (w, (middle, size)) in row.iter_mut().zip(&scale) {
                    *s += &*w * middle;
                    *w *= size;
                }
            }
        }
        let float = |(m, s): &Layer| (m.iter().map(|r| r.iter().map(rat_f64).collect()).collect(), s.iter().map(rat_f64).collect());
        let apart = |(m, s): &Layer, (p, q): &Layer| -> Layer {
            let less = |a: &[Rational], b: &[Rational]| a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>();
            (m.iter().zip(p).map(|(m, p)| less(m, p)).collect(), less(s, q))
        };
        let decimals: Vec<Decimals> = a.iter().zip(&b).map(|(a, b)| [float(a), float(b), float(&apart(a, b))]).collect();
        let mut all = decimals.iter().flatten().flat_map(|(m, s)| m.iter().flatten().chain(s));
        // so that no product of a few of them is too large or too small
        if all.any(|v| !v.is_finite() || v.abs() > 1e60 || (*v != 0.0 && v.abs() < 1e-60)) {
            return Err(Error::Malformed("a number in these networks is too large or too small".into()));
        }
        let n = within.len();
        let input = |i: usize| Between::just(Line { by: (0..n).map(|j| f64::from(i == j)).collect(), plus: 0.0, margin: 0.0 });
        let inputs: Vec<Between> = (0..n).map(input).collect();
        let start = [inputs.clone(), inputs, vec![Between::just(Line::flat(n, 0.0)); n]];
        let first = (0..decimals[0][0].0.len()).map(|i| goes_in(&decimals[0], i, &start)).collect();
        Ok(Self { n, k, scale, exact: [a, b], decimals, first })
    }

    /// A limit for the difference in this part, inputs where it may be high, where to split the
    /// part, and which units are on. There is nothing to split if all are settled, and then the
    /// difference is one straight line.
    #[allow(clippy::type_complexity)]
    fn above(&self, signs: &[(Place, bool)], cuts: &[Line]) -> (f64, Vec<f64>, Option<(Place, Line)>, Vec<Vec<[bool; 2]>>) {
        let n = self.n;
        let mut program = Program::new(n, cuts);
        if program.empty {
            return (f64::MIN, vec![0.0; n], None, vec![]);
        }
        let layers = self.forward(signs, &mut program);
        // Backward, a few times: the line that is lowest where the last one was highest.
        let (mut top, mut x, mut lost, mut next) = (f64::INFINITY, vec![0.0; n], vec![], vec![0.0; n]);
        for _ in 0..ROUNDS {
            let (line, used) = self.backward(&layers, &next);
            let (here, at) = program.most(&line);
            if here >= top {
                break;
            }
            (top, x, lost, next) = (here, at.clone(), used, at);
        }
        // Split the unit where the line is furthest above the difference. A cut can only split what
        // depends on the inputs by one line. In the first layer with anything open, every unit does.
        let zs = self.inside(&x);
        let mut best: Option<(f64, Place)> = None;
        for used in &lost {
            let (l, i) = used.at;
            let [a, b] = zs[l][i];
            let (ha, hb) = (a.max(0.0), b.max(0.0));
            let real = used.out[0] * ha + used.out[1] * hb + used.out[2] * (ha - hb);
            let loss = (value(&used.into, used.plus, zs[l][i]) - real).max(0.0);
            for which in [0, 1] {
                let (z, on) = (&layers[l][i].z[which], layers[l][i].on[which]);
                if on.is_some() || !z.one {
                    continue;
                }
                let even = (-z.least).min(z.most) / (z.most - z.least);
                let gain = loss * (1.0 + even) + 1e-9 * even;
                if best.is_none_or(|(g, _)| gain > g) {
                    best = Some((gain, (l, i, which)));
                }
            }
        }
        let split = best.map(|(_, (l, i, which))| ((l, i, which), layers[l][i].z[which].low.clone()));
        (top, x, split, layers.iter().map(|pairs| pairs.iter().map(|p| p.on.map(|on| on == Some(true))).collect()).collect())
    }

    /// How far what goes into each unit can go in this part.
    fn forward(&self, signs: &[(Place, bool)], program: &mut Program) -> Vec<Vec<Pair>> {
        let last = self.decimals.len() - 1;
        // what comes out of the units of each network, and the first minus the second
        let mut before: [Vec<Between>; 3] = Default::default();
        let mut layers: Vec<Vec<Pair>> = vec![];
        for (l, layer) in self.decimals[..last].iter().enumerate() {
            let mut outs: [Vec<Between>; 3] = Default::default();
            let mut pairs = vec![];
            for i in 0..layer[0].0.len() {
                let mut z = if l == 0 { self.first[i].clone() } else { goes_in(layer, i, &before) };
                let given = [0, 1].map(|which| signs.iter().find(|(p, _)| *p == (l, i, which)).map(|s| s.1));
                for which in 0..3 {
                    // The difference only counts if both are open.
                    if if which < 2 { given[which].is_none() } else { given == [None; 2] } {
                        z[which].narrow(program);
                    }
                }
                let on = [0, 1].map(|which| given[which].or(z[which].on()));
                if l + 1 < last {
                    let (a, b) = (z[0].relu(on[0]), z[1].relu(on[1]));
                    let d = pair(&a, on[0], &b, on[1], &z[2]);
                    [a, b, d].into_iter().zip(&mut outs).for_each(|(h, out)| out.push(h));
                }
                pairs.push(Pair { z, on });
            }
            layers.push(pairs);
            before = outs;
        }
        layers
    }

    /// What goes into each pair of units at some inputs, about.
    fn inside(&self, x: &[f64]) -> Vec<Vec<[f64; 2]>> {
        let mut h = [x.to_vec(), x.to_vec()];
        let mut all = vec![];
        for layer in &self.decimals[..self.decimals.len() - 1] {
            let z = [0, 1].map(|which| {
                let (matrix, shift) = &layer[which];
                matrix.iter().zip(shift).map(|(row, s)| row.iter().zip(&h[which]).map(|(w, h)| w * h).sum::<f64>() + s).collect::<Vec<_>>()
            });
            h = [0, 1].map(|which| z[which].iter().map(|z| z.max(0.0)).collect());
            all.push(z[0].iter().zip(&z[1]).map(|(a, b)| [*a, *b]).collect());
        }
        all
    }

    /// A line that the difference is never above in the part, of all that are at hand the lowest at
    /// `x`, about. It goes from the output back to the inputs: what is in the way is written in what
    /// goes into a layer, then in what comes out of the one before, and so on.
    ///
    /// Nothing in a layer is further from 0 than `far`, so an entry that is off by a share changes the
    /// sum by no more than that share of the entry times `far`.
    fn backward(&self, layers: &[Vec<Pair>], x: &[f64]) -> (Line, Vec<Used>) {
        let zs = self.inside(x);
        let (mut plus, mut margin, mut used) = (0.0, 0.0, vec![]);
        // how often what goes into each pair is in the sum: the first, the second, the difference
        let mut into = vec![[0.0; 3]; self.decimals[layers.len()][0].0.len()];
        into[self.k][2] = 1.0;
        for l in (0..layers.len()).rev() {
            let far = layers[l].iter().flat_map(|p| &p.z).map(|z| z.most.max(-z.least)).fold(0.0, f64::max);
            // `A a + s - B b - t` is `A (a - b) + (A - B) b + s - t`
            let [(wa, sa), (wb, sb), (wd, sd)] = &self.decimals[l + 1];
            let mut outs = vec![[0.0; 3]; layers[l].len()];
            let mut size = 0.0;
            for (i, [a, b, d]) in into.iter().enumerate().filter(|(_, c)| **c != [0.0; 3]) {
                for (j, out) in outs.iter_mut().enumerate() {
                    let more = [a * wa[i][j], b * wb[i][j], d * wd[i][j], d * wa[i][j]];
                    out[0] += more[0];
                    out[1] += more[1] + more[2];
                    out[2] += more[3];
                    size += far * more.iter().map(|v| v.abs()).sum::<f64>();
                }
                let more = [a * sa[i], b * sb[i], d * sd[i]];
                plus += more.iter().sum::<f64>();
                size += more.iter().map(|v| v.abs()).sum::<f64>() + f64::abs(plus);
            }
            // each is a sum of at most two terms for each pair, and those of `plus`
            margin += OFF * (2 * into.len() + 4) as f64 * size + f64::MIN_POSITIVE * (1.0 + far);
            into = vec![];
            for (i, (pair, out)) in layers[l].iter().zip(outs).enumerate() {
                let (line, more) = pair.above(&out, zs[l][i]);
                plus += more;
                margin += 4.0 * OFF * (far * out.iter().map(|c| c.abs()).sum::<f64>() + f64::abs(plus)) + f64::MIN_POSITIVE * (1.0 + far);
                used.push(Used { at: (l, i), out, into: line, plus: more });
                into.push(line);
            }
        }
        let mut line = Line::flat(self.n, plus);
        for (z, c) in self.first.iter().zip(&into) {
            z.iter().zip(c).for_each(|(z, c)| line.add(*c, &z.high));
        }
        line.margin = (line.margin + margin) * (1.0 + 4.0 * OFF * (into.len() + 4) as f64);
        (line, used)
    }

    /// Go to the ends of the ranges as long as that helps. Gives the difference there, about.
    fn climb(&self, x: Vec<f64>) -> (f64, Vec<f64>) {
        let mut x: Vec<f64> = x.into_iter().map(short).collect();
        let mut value = self.about(&x);
        loop {
            let before = value;
            for i in 0..self.n {
                for end in [-1.0, 1.0] {
                    let old = std::mem::replace(&mut x[i], end);
                    let here = self.about(&x);
                    if here > value {
                        value = here;
                    } else {
                        x[i] = old;
                    }
                }
            }
            if value <= before {
                return (value, x);
            }
        }
    }

    /// The inputs of the networks as they were given, for some from -1 to 1.
    fn inputs(&self, x: &[f64]) -> Vec<Rational> {
        x.iter().zip(&self.scale).map(|(x, (middle, size))| middle + size * rat_float(*x).expect("a finite number")).collect()
    }

    /// The difference at some inputs from -1 to 1, in decimals and without a margin.
    fn about(&self, x: &[f64]) -> f64 {
        let end = |which: usize| {
            self.decimals.iter().enumerate().fold(x.to_vec(), |h, (l, both)| {
                let (matrix, shift) = &both[which];
                let sums = matrix.iter().zip(shift).map(|(row, s)| row.iter().zip(&h).map(|(w, h)| w * h).sum::<f64>() + s);
                if l + 1 == self.decimals.len() { sums.collect() } else { sums.map(|z| z.max(0.0)).collect() }
            })
        };
        end(0)[self.k] - end(1)[self.k]
    }

    /// The highest difference in a part where every unit is settled, or nothing if no input is there.
    fn exact(&self, signs: &[(Place, bool)], on: &[Vec<[bool; 2]>]) -> Result<Option<(Rational, Vec<Rational>)>> {
        type Exact = (Vec<Rational>, Rational);
        let n = self.n;
        let mut cuts = Cut::within(&vec![(rat_int(-1), rat_int(1)); n]);
        let mut ends = vec![];
        for (which, net) in self.exact.iter().enumerate() {
            let mut h: Vec<Exact> = (0..n).map(|i| ((0..n).map(|j| rat_int((i == j) as i64)).collect(), rat_int(0))).collect();
            for (l, (matrix, shift)) in net.iter().enumerate() {
                let line = |(row, s): (&Vec<Rational>, &Rational)| -> Exact {
                    let mut out = (vec![rat_int(0); n], s.clone());
                    for (w, (by, plus)) in row.iter().zip(&h).filter(|(w, _)| **w != rat_int(0)) {
                        out.0.iter_mut().zip(by).for_each(|(a, b)| *a += w * b);
                        out.1 += w * plus;
                    }
                    out
                };
                let mut next: Vec<Exact> = matrix.iter().zip(shift).map(line).collect();
                if l + 1 < net.len() {
                    for (i, z) in next.iter_mut().enumerate() {
                        if let Some((_, sign)) = signs.iter().find(|(p, _)| *p == (l, i, which)) {
                            let cut = Cut::at_least(&z.0, &z.1);
                            cuts.push(if *sign { cut } else { Cut { strict: false, ..cut.opposite() } });
                        }
                        if !on[l][i][which] {
                            *z = (vec![rat_int(0); n], rat_int(0));
                        }
                    }
                }
                h = next;
            }
            ends.push(h.swap_remove(self.k));
        }
        let by: Vec<Rational> = ends[0].0.iter().zip(&ends[1].0).map(|(a, b)| a - b).collect();
        let names: Vec<String> = (0..n).map(|i| i.to_string()).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let line = Regions::straight(&Gauss::new(&names, &["y"], &[by], &[&ends[0].1 - &ends[1].1], &[vec![rat_int(0)]])?)?;
        if line.can(0, &cuts)?.is_none() {
            return Ok(None);
        }
        match line.highest("y", &cuts)? {
            Extreme::Is { value, at, .. } => {
                Ok(Some((value, at.1.iter().zip(&self.scale).map(|(x, (middle, size))| middle + size * x).collect())))
            }
            Extreme::Endless { .. } => unreachable!("every input has a range"),
        }
    }
}

/// A number from -1 to 1 with few digits, next to this one.
fn short(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { (x.clamp(-1.0, 1.0) * SHORT).round() / SHORT }
}

/// Looks for the highest value of a line where no cut is below 0.
///
/// Add to the line any number of times what a cut says is not below 0. The new line is not lower
/// there, so its highest value in the whole range is a limit. This looks for how often to add each.
/// Whatever it says, the limit holds.
///
/// The limit is `|by + sum of times cut|` added up over the inputs, plus the shifts. That is a linear
/// program with two unknowns `p, q >= 0` for each input, and `p - q` is the entry. The columns of `q`
/// are those of `p` with a minus, so they are not kept. Another line only changes the values, so
/// what was best for one line is where the search for the next one starts.
struct Program<'a> {
    cuts: &'a [Line],
    n: usize,
    /// One for each input: the cuts, the `p`, and the value.
    rows: Vec<Vec<f64>>,
    /// The unknown of each row: a cut, `p` from `m` on, and `q` from `m + n` on.
    basis: Vec<usize>,
    cost: Vec<f64>,
    /// No input is inside the cuts, which is certain.
    empty: bool,
}

impl<'a> Program<'a> {
    /// It starts with the last cut as the line, and no cut added.
    fn new(n: usize, cuts: &'a [Line]) -> Self {
        let m = cuts.len();
        let by = |i: usize| cuts.last().map_or(0.0, |c| c.by[i]);
        let sign = |i: usize| if by(i) < 0.0 { -1.0 } else { 1.0 };
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let p = (0..n).map(|j| if i == j { sign(i) } else { 0.0 });
                cuts.iter().map(|c| -sign(i) * c.by[i]).chain(p).chain([by(i).abs()]).collect()
            })
            .collect();
        let basis = (0..n).map(|i| if sign(i) > 0.0 { m + i } else { m + n + i }).collect();
        let mut cost: Vec<f64> = cuts.iter().map(|c| c.plus + c.margin).chain(vec![1.0; n]).chain([0.0]).collect();
        for row in &rows {
            cost.iter_mut().zip(row).for_each(|(c, v)| *c -= v);
        }
        let mut out = Self { cuts, n, rows, basis, cost, empty: false };
        for _ in 0..20 * (n + m) {
            // For `q` the cost is 1 plus what for `p` is 1 minus.
            let costs = out.cost[..m + n].iter().copied().chain(out.cost[m..m + n].iter().map(|c| 2.0 - c));
            let Some((enter, _)) = costs.enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).filter(|c| c.1 < -1e-10) else { break };
            let (column, turn) = out.column(enter);
            let ratio = |i: usize| out.rows[i][m + n] / (turn * out.rows[i][column]);
            let leave = (0..n).filter(|&i| turn * out.rows[i][column] > 1e-10).min_by(|&i, &j| ratio(i).total_cmp(&ratio(j)));
            let Some(leave) = leave else {
                // It can fall for ever, so nothing is inside the cuts. Go far, and see if that proves it.
                let least = if turn > 0.0 { out.cost[column] } else { 2.0 - out.cost[column] };
                let last = cuts.last().expect("without cuts nothing falls");
                let far = 1e6 * (1.0 + last.size()) / -least;
                let mut times = out.times(|i| out.rows[i][m + n] - far * turn * out.rows[i][column]);
                if enter < m {
                    times[enter] = far;
                }
                out.empty = out.with(last, &times).most() < 0.0;
                break;
            };
            out.pivot(leave, enter);
        }
        out
    }

    /// The column of an unknown, and what to multiply it by.
    fn column(&self, k: usize) -> (usize, f64) {
        if k < self.cuts.len() + self.n { (k, 1.0) } else { (k - self.n, -1.0) }
    }

    /// Put an unknown in the place of another.
    fn pivot(&mut self, leave: usize, enter: usize) {
        let (column, turn) = self.column(enter);
        let least = if turn > 0.0 { self.cost[column] } else { 2.0 - self.cost[column] };
        let mut row = std::mem::take(&mut self.rows[leave]);
        let by = turn * row[column];
        row.iter_mut().for_each(|v| *v /= by);
        for (_, other) in self.rows.iter_mut().enumerate().filter(|(i, _)| *i != leave) {
            let times = turn * other[column];
            if times == 0.0 {
                continue; // which is so for all others if `p` goes and `q` of the same input comes
            }
            other.iter_mut().zip(&row).for_each(|(v, r)| *v -= times * r);
        }
        self.cost.iter_mut().zip(&row).for_each(|(v, r)| *v -= least * r);
        self.rows[leave] = row;
        self.basis[leave] = enter;
    }

    /// How often to add each cut, if this is the value of each row.
    fn times(&self, value: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut times = vec![0.0; self.cuts.len()];
        for (i, &k) in self.basis.iter().enumerate().filter(|(_, k)| **k < self.cuts.len()) {
            times[k] = if value(i).is_finite() { value(i).max(0.0) } else { 0.0 };
        }
        times
    }

    /// Not lower than the line where no cut is below 0, as no `times` is below 0.
    fn with(&self, line: &Line, times: &[f64]) -> Line {
        let mut all = line.clone();
        times.iter().zip(self.cuts).for_each(|(t, cut)| all.add(*t, cut));
        all
    }

    /// The line is never above this where no cut is below 0. Also the inputs from -1 to 1 where it is
    /// highest, about.
    fn most(&mut self, line: &Line) -> (f64, Vec<f64>) {
        let (n, m) = (self.n, self.cuts.len());
        // The columns of `p` say what became of the values at the start.
        for row in &mut self.rows {
            row[m + n] = row[m..m + n].iter().zip(&line.by).map(|(a, b)| a * b).sum();
        }
        for _ in 0..4 * (n + m) {
            let values = self.rows.iter().map(|r| r[m + n]).enumerate();
            let Some((leave, _)) = values.min_by(|a, b| a.1.total_cmp(&b.1)).filter(|r| r.1 < -1e-12) else { break };
            let (row, cost) = (&self.rows[leave], &self.cost);
            let columns = (0..m + n).map(|j| (j, row[j], cost[j])).chain((m..m + n).map(|j| (j + n, -row[j], 2.0 - cost[j])));
            let ratios = columns.filter(|c| c.1 < -1e-10).map(|c| (c.0, c.2.max(0.0) / -c.1));
            let Some((enter, _)) = ratios.min_by(|a, b| a.1.total_cmp(&b.1)) else { break };
            self.pivot(leave, enter);
        }
        let (alone, all) = (line.most(), self.with(line, &self.times(|i| self.rows[i][m + n])).most());
        // not a number is not less than anything
        (if all < alone { all } else { alone }, self.cost[m..m + n].iter().map(|c| 1.0 - c).collect())
    }
}

/// The difference of what comes out of two units, if `z` more goes into the first.
fn pair(a: &Between, on_a: Option<bool>, b: &Between, on_b: Option<bool>, z: &Between) -> Between {
    match (on_a, on_b) {
        (Some(true), Some(true)) => return z.clone(),
        (Some(false), _) => return b.minus(),
        (_, Some(false)) => return a.clone(),
        _ => {}
    }
    // from `min(0, z)` to `max(0, z)`, or what the two say on their own
    let (low, high) = (z.minus().relu(z.minus().on()).minus().low, z.relu(z.on()).high);
    let far = Between::sum(z.low.by.len(), [(1.0, a), (-1.0, b)], 0.0);
    Between::new(
        if low.least() >= far.least { low } else { far.low },
        if high.most() <= far.most { high } else { far.high },
        false,
    )
}

/// The same two functions inside the range, with as many layers in both and as many units in each.
fn alike(a: &[Layer], b: &[Layer], within: &[Range]) -> (Vec<Layer>, Vec<Layer>) {
    let depth = a.len().max(b.len());
    let (mut a, mut b) = (deeper(a, depth, within), deeper(b, depth, within));
    for l in 0..depth - 1 {
        let wide = a[l].1.len().max(b[l].1.len());
        for net in [&mut a, &mut b] {
            // units that are always 0, and that nothing uses
            let ins = net[l].0[0].len();
            net[l].0.resize(wide, vec![rat_int(0); ins]);
            net[l].1.resize(wide, rat_int(0));
            net[l + 1].0.iter_mut().for_each(|row| row.resize(wide, rat_int(0)));
        }
    }
    (a, b)
}

/// Layers that change nothing, before the last one. What comes out of a hidden layer is not below 0,
/// so one more `max(0, x)` leaves it alone. The same holds for inputs less the lowest that they can be.
fn deeper(net: &[Layer], depth: usize, within: &[Range]) -> Vec<Layer> {
    let mut net = net.to_vec();
    let same = |n: usize| (0..n).map(|i| (0..n).map(|j| rat_int((i == j) as i64)).collect()).collect::<Vec<Vec<_>>>();
    if net.len() == 1 && depth > 1 {
        let (matrix, shift) = &mut net[0];
        for (row, s) in matrix.iter().zip(shift) {
            *s += row.iter().zip(within).map(|(w, (low, _))| w * low).sum::<Rational>();
        }
        net.insert(0, (same(within.len()), within.iter().map(|(low, _)| -low).collect()));
    }
    while net.len() < depth {
        let n = net.last().expect("a layer").0[0].len();
        net.insert(net.len() - 1, (same(n), vec![rat_int(0); n]));
    }
    net
}

#[cfg(test)]
mod tests {
    use super::*;
    use iprob::Space;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    fn some(g: &mut ChaCha8Rng, widths: &[usize]) -> Network {
        let layers: Vec<Layer> = widths
            .windows(2)
            .map(|w| {
                let mut row = |n: usize| (0..n).map(|_| r(g.random_range(-6..7), 2)).collect::<Vec<_>>();
                ((0..w[1]).map(|_| row(w[0])).collect(), row(w[1]))
            })
            .collect();
        named(&layers)
    }

    fn named(layers: &[Layer]) -> Network {
        let outs = ["y", "z"];
        Network::new(&["a", "b", "c"][..layers[0].0[0].len()], &outs[..layers.last().unwrap().1.len()], layers).unwrap()
    }

    fn moved(g: &mut ChaCha8Rng, net: &Network, by: i64) -> Network {
        let mut layers = net.layers().to_vec();
        layers.iter_mut().flat_map(|(m, s)| m.iter_mut().flatten().chain(s)).for_each(|w| *w += r(g.random_range(-1..2), by));
        named(&layers)
    }

    /// By the library alone: subtract the one from the other, and list all regions.
    fn by_regions(one: &Network, other: &Network, k: usize, within: &[Range]) -> Rational {
        let (a, b) = (one.regions().unwrap(), other.regions().unwrap());
        let strs = |s: &[String]| s.to_vec();
        let (from, to) = (strs(a.source().1), strs(a.target().1));
        let from: Vec<&str> = from.iter().map(String::as_str).collect();
        let both = Regions::copy(&Space::unit(), &from).unwrap().then(&a.beside(&b).unwrap()).unwrap();
        let mut row = vec![rat_int(0); 2 * to.len()];
        (row[k], row[to.len() + k]) = (rat_int(1), rat_int(-1));
        let twice: Vec<&str> = to.iter().chain(&to).map(String::as_str).collect();
        let minus = Regions::straight(&Gauss::new(&twice, &["gap"], &[row], &[rat_int(0)], &[vec![rat_int(0)]]).unwrap()).unwrap();
        // the points of `both` are two units side by side
        let one_point = Regions::finite(&iprob::Arrow::function(both.target().0, &Space::unit(), |_| 0).unwrap()).unwrap();
        let minus = one_point.beside(&minus).unwrap();
        match both.then(&minus).unwrap().highest("gap", &Cut::within(within)).unwrap() {
            Extreme::Is { value, .. } => value,
            Extreme::Endless { .. } => unreachable!(),
        }
    }

    #[test]
    fn it_is_what_listing_all_regions_gives() {
        let g = &mut ChaCha8Rng::seed_from_u64(3);
        let shapes: [(&[usize], &[usize]); 7] =
            [(&[1, 3, 1], &[1, 3, 1]), (&[2, 3, 1], &[2, 2, 1]), (&[2, 3, 2, 1], &[2, 3, 2, 1]), (&[2, 1], &[2, 3, 1]), (&[2, 2, 2], &[2, 2, 2, 2]), (&[2, 1], &[2, 1]), (&[1, 3, 2], &[1, 1, 3, 2])];
        let mut split = 0;
        for round in 0..140 {
            let (p, q) = shapes[round % shapes.len()];
            let one = some(g, p);
            let other = if p == q && round % 2 == 0 { moved(g, &one, 5) } else { some(g, q) };
            let within: Vec<Range> = (0..p[0]).map(|_| { let low = r(g.random_range(-4..3), 1); (low.clone(), low + r(g.random_range(0..5), 1)) }).collect();
            let k = g.random_range(0..p[p.len() - 1]);
            for (a, b) in [(&one, &other), (&other, &one)] {
                let close = if round % 3 == 0 { r(0, 1) } else { r(1, 1_000_000) };
                let gap = most_above(a, b, k, &within, &close, 100_000).unwrap();
                let right = by_regions(a, b, k, &within);
                assert!(gap.found <= right && right <= gap.limit && gap.limit <= &gap.found + &close, "round {round}: {gap:?}, {right}");
                assert_eq!(gap.found, &a.at(&gap.at).unwrap()[k] - &b.at(&gap.at).unwrap()[k]);
                assert!(gap.at.iter().zip(&within).all(|(x, (low, high))| low <= x && x <= high));
                split += usize::from(gap.steps > 1);
            }
        }
        assert!(split > 80, "{split}");
    }

    #[test]
    fn a_margin_covers_all_rounding() {
        // the same sums in decimals and in fractions, with numbers of very different sizes
        let g = &mut ChaCha8Rng::seed_from_u64(6);
        let mut off = 0;
        for _ in 0..300 {
            let one = |g: &mut ChaCha8Rng| Rational::new(g.random_range(-9_999_999i64..9_999_999).into(), 3i64.pow(g.random_range(1..25)).into());
            let start = one(g);
            let mut line = Line::flat(3, rat_f64(&start));
            let mut right = vec![rat_int(0), rat_int(0), rat_int(0), start];
            for _ in 0..40 {
                let (times, plus) = (one(g), one(g));
                let mut other = Line::flat(3, rat_f64(&plus));
                let mut exact = vec![rat_int(0), rat_int(0), rat_int(0), plus];
                for i in 0..3 {
                    let w = one(g);
                    let mut unit = Line::flat(3, 0.0);
                    unit.by[i] = 1.0;
                    other.add(rat_f64(&w), &unit);
                    exact[i] = w;
                }
                line.add(rat_f64(&times), &other);
                right.iter_mut().zip(&exact).for_each(|(a, b)| *a += &times * b);
                let float = |v: f64| rat_float(v).unwrap();
                let apart: Rational =
                    line.by.iter().chain([&line.plus]).zip(&right).map(|(a, b)| iprob::rat_abs(&(float(*a) - b))).sum();
                assert!(apart <= float(line.margin));
                let top = right[..3].iter().map(iprob::rat_abs).sum::<Rational>() + &right[3];
                assert!(top <= float(line.most()));
                off += usize::from(apart > rat_int(0));
            }
        }
        assert!(off > 10_000, "{off}");
    }

    #[test]
    fn no_limit_of_a_part_is_below_what_happens_there() {
        // Go down to the part that an input is in, for the inputs with the largest difference and for
        // others, and check all that is said on the way in fractions.
        let g = &mut ChaCha8Rng::seed_from_u64(7);
        let (mut parts, mut tight, mut narrowed) = (0, 0, 0);
        for round in 0..60 {
            let shape: &[usize] = [&[3, 4, 1][..], &[3, 3, 3, 1], &[2, 3, 2, 3, 1]][round % 3];
            let (one, two) = (some(g, shape), some(g, shape));
            let (one, two) = (moved(g, &one, 7), moved(g, &two, 7));
            let other = if round % 2 == 0 { moved(g, &one, 9) } else { two };
            let within = vec![(r(-1, 1), r(1, 1)); shape[0]];
            let search = Search::new(&one, &other, 0, &within).unwrap();
            let best = most_above(&one, &other, 0, &within, &r(1, 1_000_000), 100_000).unwrap().at;
            let others = (0..5).map(|_| (0..shape[0]).map(|_| r(g.random_range(-99..100), 99)).collect()).collect::<Vec<_>>();
            for x in [vec![best], others].concat() {
                let real = &one.at(&x).unwrap()[0] - &other.at(&x).unwrap()[0];
                // what goes into each unit, in fractions
                let zs = [0, 1].map(|which| {
                    let mut h = x.clone();
                    search.exact[which].iter().map(|(m, s)| {
                        let z: Vec<Rational> = m.iter().zip(s).map(|(w, s)| w.iter().zip(&h).map(|(w, h)| w * h).sum::<Rational>() + s).collect();
                        h = z.iter().map(|z| z.clone().max(rat_int(0))).collect();
                        z
                    }).collect::<Vec<_>>()
                });
                let (mut signs, mut cuts) = (vec![], vec![]);
                loop {
                    let (top, middle, split, on) = search.above(&signs, &cuts);
                    let top = rat_float(top).unwrap();
                    assert!(top >= real, "round {round}: {top} is below {real}");
                    parts += 1;
                    let mut program = Program::new(shape[0], &cuts);
                    // the line without the slack that `most` adds
                    let layers = search.forward(&signs, &mut program);
                    for near in [x.iter().map(rat_f64).collect(), middle] {
                        let line = search.backward(&layers, &near).0;
                        let float = |v: f64| rat_float(v).unwrap();
                        let here = line.by.iter().zip(&x).map(|(w, x)| float(*w) * x).sum::<Rational>() + float(line.plus) - &real;
                        assert!(here >= -float(line.margin), "round {round}");
                        assert!(split.is_some() || here <= float(line.margin), "round {round}");
                        assert!(line.margin < 1e-9);
                    }
                    for (i, z) in search.first.iter().enumerate() {
                        for (line, sign) in [(&z[2].high, 1), (&z[2].low.minus(), -1)] {
                            let most = program.most(line).0;
                            assert!(rat_float(most).unwrap() >= (&zs[0][0][i] - &zs[1][0][i]) * rat_int(sign));
                            narrowed += usize::from(most < line.most());
                        }
                    }
                    let Some(((l, i, which), when)) = split else {
                        for (l, row) in on.iter().enumerate() {
                            for (i, both) in row.iter().enumerate() {
                                for which in [0, 1] {
                                    let z = &zs[which][l][i];
                                    assert!(*z == rat_int(0) || both[which] == (*z > rat_int(0)));
                                }
                            }
                        }
                        tight += usize::from(top <= &real + r(1, 1_000_000));
                        break;
                    };
                    let sign = zs[which][l][i] >= rat_int(0);
                    signs.push(((l, i, which), sign));
                    cuts.push(if sign { when } else { when.minus() });
                }
            }
        }
        assert!(parts > 1000 && tight >= 30 && narrowed > 1000, "{parts} {tight} {narrowed}");
    }

    #[test]
    fn a_search_that_is_cut_short_is_still_right() {
        let g = &mut ChaCha8Rng::seed_from_u64(4);
        let mut open = 0;
        for _ in 0..30 {
            let (one, other) = (some(g, &[2, 4, 3, 1]), some(g, &[2, 4, 1]));
            let within = vec![(r(-2, 1), r(2, 1)); 2];
            let all = most_above(&one, &other, 0, &within, &r(0, 1), 100_000).unwrap();
            let mut before: Option<Gap> = None;
            for steps in [1, 3, 9, 27] {
                let some = most_above(&one, &other, 0, &within, &r(0, 1), steps).unwrap();
                assert!(some.found <= all.found && all.found <= some.limit && some.steps <= steps);
                open += usize::from(some.found < some.limit);
                if let Some(b) = before {
                    assert!(some.found >= b.found && some.limit <= b.limit);
                }
                before = Some(some);
            }
        }
        assert!(open > 30, "{open}");
    }

    #[test]
    fn the_same_function_written_in_two_ways_never_differs() {
        // max(0, x) + max(0, -x), with units twice as large and in the other order
        let of = |first: i64, size: i64| {
            named(&[(vec![vec![r(first * size, 1)], vec![r(-first * size, 1)]], vec![r(0, 1); 2]), (vec![vec![r(1, size); 2]], vec![r(0, 1)])])
        };
        let within = [(r(-3, 1), r(5, 1))];
        for (a, b) in [(of(1, 1), of(-1, 2)), (of(-1, 2), of(1, 1))] {
            let gap = most_above(&a, &b, 0, &within, &r(1, 1_000_000), 1000).unwrap();
            assert!(gap.found == r(0, 1) && gap.limit <= r(1, 1_000_000));
        }
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let g = &mut ChaCha8Rng::seed_from_u64(5);
        let (one, two) = (some(g, &[1, 2, 1]), some(g, &[2, 2, 1]));
        let to = |low, high| (r(low, 1), r(high, 1));
        assert!(most_above(&one, &two, 0, &[to(0, 1)], &r(0, 1), 9).is_err());
        assert!(most_above(&one, &one, 1, &[to(0, 1)], &r(0, 1), 9).is_err());
        assert!(most_above(&one, &one, 0, &[to(0, 1), to(0, 1)], &r(0, 1), 9).is_err());
        assert!(most_above(&one, &one, 0, &[to(1, 0)], &r(0, 1), 9).is_err());
        assert!(most_above(&one, &one, 0, &[to(0, 1)], &r(0, 1), 0).is_err());
        assert!(most_above(&one, &one, 0, &[to(0, 1)], &r(-1, 1), 9).is_err());
        assert_eq!(most_above(&one, &one, 0, &[to(1, 1)], &r(1, 1000), 9).unwrap().found, r(0, 1));
    }
}
