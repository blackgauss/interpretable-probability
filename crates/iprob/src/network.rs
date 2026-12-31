//! Train a small neural network, and get one that can be read.
//!
//! [`Network::learn`] looks for weights with decimals, from several random starts. That
//! part has no certificate: a better network may exist. What is around it is exact:
//!
//! - the hidden units are rounded to simple fractions, and then the last layer is the
//!   best there is for them, as that is a linear problem;
//! - the error of the result is worked out in fractions, after all rounding;
//! - `floor` is an error that no model of any kind can go below on these cases, because
//!   the same inputs came with different outcomes. If the network gets there, it is
//!   proved best, whatever the search did.
//!
//! The result is a [`Network`], and [`Network::regions`] writes down all that it does.
//!
//! ```rust
//! use iprob::{Network, Rational};
//! let v = |row: &[i64]| row.iter().map(|&x| Rational::from_integer(x.into())).collect::<Vec<_>>();
//! // the distance from 0, at five points
//! let cases: Vec<_> = [-2, -1, 0, 1, 2].iter().map(|&x: &i64| (v(&[x]), v(&[x.abs()]))).collect();
//! let learned = Network::learn(&["x"], &["y"], &[2], &cases, 20, 1).unwrap();
//! assert!(learned.proved_best());
//! assert!(learned.line > learned.error); // no straight line can do that
//! ```

mod training;
pub use training::{Training, Checkpoint, Export, Recovered, Stop};

use crate::linear::{solve, solve_decimals};
use crate::{rat_f64, rat_float, rat_int, rat_one, rat_zero, Error, Rational, Regions, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// More weights than this are refused.
const MOST: usize = 400;
/// Rounding may add this share of the variance of the outcomes to the error, twice.
const ROUNDING: i64 = 1_000;
/// So many of the best ends are rounded.
const ROUNDED: usize = 10;

/// The weights of a layer, one row for each unit, and what is added to each unit.
pub type Layer = (Vec<Vec<Rational>>, Vec<Rational>);

/// Inputs, and the outcomes that go with them.
pub type Case = (Vec<Rational>, Vec<Rational>);

/// A neural network with units `max(0, x)` in every layer but the last.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Network {
    from: Vec<String>,
    to: Vec<String>,
    layers: Vec<Layer>,
}

/// What [`Network::learn`] finds. All errors are the squared distance from the outcomes,
/// on average over the cases.
#[derive(Debug, Clone, PartialEq)]
pub struct LearnedNetwork {
    /// The best network found, in fractions.
    pub network: Network,
    /// Its error, exactly.
    pub error: Rational,
    /// No model of any kind has a smaller error on these cases.
    pub floor: Rational,
    /// The error of the best straight line, to compare with.
    pub line: Rational,
    /// The error at the end of each start, before rounding. If these differ much, more
    /// starts may find something better.
    pub starts: Vec<f64>,
}

impl LearnedNetwork {
    /// Whether the error is as small as any model could make it. If not, that does not
    /// mean that there is a better network.
    pub fn proved_best(&self) -> bool {
        self.error == self.floor
    }
}

fn dot(a: &[Rational], b: &[Rational]) -> Rational {
    a.iter().zip(b).filter(|(a, b)| **a != rat_zero() && **b != rat_zero()).map(|(a, b)| a * b).sum()
}

fn run_layer((matrix, shift): &Layer, x: &[Rational], hidden: bool) -> Vec<Rational> {
    let out = matrix.iter().zip(shift).map(|(row, s)| dot(row, x) + s);
    out.map(|v| if hidden { v.max(rat_zero()) } else { v }).collect()
}

/// The squared distance between two lists of outcomes, on average.
fn distance<'a>(all: impl Iterator<Item = (Vec<Rational>, &'a Vec<Rational>)>) -> Rational {
    let (mut sum, mut n) = (rat_zero(), 0);
    for (got, want) in all {
        sum += got.iter().zip(want).map(|(g, w)| (g - w) * (g - w)).sum::<Rational>();
        n += 1;
    }
    sum / rat_int(n)
}

/// The weights with the smallest error for a layer that is linear, exactly.
fn best_last(inputs: &[Vec<Rational>], cases: &[Case]) -> (Layer, Rational) {
    let (n, m) = (inputs[0].len(), cases[0].1.len());
    let mut a = vec![vec![rat_zero(); n + 1]; n + 1];
    let mut b = vec![vec![rat_zero(); m]; n + 1];
    let one = rat_one();
    for (x, (_, y)) in inputs.iter().zip(cases) {
        let x: Vec<&Rational> = x.iter().chain([&one]).collect();
        for (i, xi) in x.iter().enumerate().filter(|(_, v)| ***v != rat_zero()) {
            x.iter().enumerate().for_each(|(j, xj)| a[i][j] += *xi * *xj);
            y.iter().enumerate().for_each(|(j, yj)| b[i][j] += *xi * yj);
        }
    }
    // These equations always have an answer. If there are many, all are as good.
    let (x, _) = solve(&a, &b, m).expect("least squares has a solution");
    let matrix = (0..m).map(|j| (0..n).map(|i| x[i][j].clone()).collect()).collect();
    // At a least-squares solution XᵀXβ = XᵀY, even with dependent columns.
    // Thus ||Y - Xβ||² = ||Y||² - ⟨β, XᵀY⟩. Avoid evaluating the often
    // large fractions in β on every case for each candidate rounding.
    let total: Rational = cases.iter().flat_map(|(_, y)| y).map(|v| v * v).sum();
    let explained: Rational = x.iter().zip(&b).map(|(row, rhs)| dot(row, rhs)).sum();
    ((matrix, x[n].clone()), (total - explained) / rat_int(cases.len() as i64))
}

/// The fraction with the smallest bottom from `low` to `high`.
fn simplest(low: &Rational, high: &Rational) -> Rational {
    if *low <= rat_zero() && *high >= rat_zero() {
        return rat_zero();
    }
    if *high < rat_zero() {
        return -simplest(&-high, &-low);
    }
    let up = low.ceil();
    if up <= *high {
        return up;
    }
    let whole = low.floor();
    let rest = simplest(&(rat_one() / (high - &whole)), &(rat_one() / (low - &whole)));
    whole + rat_one() / rest
}

fn near(x: f64, by: f64) -> Rational {
    let (low, high) = (rat_float(x - by), rat_float(x + by));
    simplest(&low.expect("finite"), &high.expect("finite"))
}

/// A network in decimals, on inputs and outcomes of ordinary size.
#[derive(Clone)]
struct Draft {
    widths: Vec<usize>,
    /// Layer by layer and unit by unit: the weights of a unit, then what is added.
    weights: Vec<f64>,
}

impl Draft {
    /// Where the weights of a layer start.
    fn start(&self, layer: usize) -> usize {
        self.widths.windows(2).take(layer).map(|w| (w[0] + 1) * w[1]).sum()
    }

    fn unit(&self, layer: usize, unit: usize) -> std::ops::Range<usize> {
        let n = self.widths[layer] + 1;
        let start = self.start(layer) + unit * n;
        start..start + n
    }

    /// What goes into each layer, and at the end what comes out.
    fn pass(&self, x: &[f64], layers: usize) -> Vec<Vec<f64>> {
        let mut all = vec![x.to_vec()];
        for l in 0..layers {
            let unit = |k: usize| {
                let (w, x) = (&self.weights[self.unit(l, k)], &all[l]);
                let v = x.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() + w[x.len()];
                if l + 2 < self.widths.len() { v.max(0.0) } else { v }
            };
            let next = (0..self.widths[l + 1]).map(unit).collect();
            all.push(next);
        }
        all
    }

    /// Units whose edge goes through one of the cases, so that each has something to do.
    fn random(widths: &[usize], xs: &[Vec<f64>], g: &mut ChaCha8Rng) -> Self {
        let mut out = Self { widths: widths.to_vec(), weights: vec![] };
        out.weights = vec![0.0; out.start(widths.len() - 1)];
        for l in 0..widths.len() - 1 {
            for k in 0..widths[l + 1] {
                let at = out.unit(l, k);
                let mut w: Vec<f64> = (0..widths[l] + 1).map(|_| g.random_range(-1.0..1.0)).collect();
                if l + 2 < widths.len() {
                    let x = out.pass(&xs[g.random_range(0..xs.len())], l).pop().expect("a layer");
                    w[widths[l]] = -x.iter().zip(&w).map(|(x, w)| x * w).sum::<f64>();
                }
                out.weights[at].copy_from_slice(&w);
            }
        }
        out
    }

    /// The error on average.
    fn error(&self, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> f64 {
        let layers = self.widths.len() - 1;
        let one = |(x, y): (&Vec<f64>, &Vec<f64>)| {
            let out = self.pass(x, layers).pop().expect("a layer");
            out.iter().zip(y).map(|(o, y)| (o - y) * (o - y)).sum::<f64>()
        };
        xs.iter().zip(ys).map(one).sum::<f64>() / xs.len() as f64
    }

    /// How each number that comes out changes with each weight.
    fn slopes(&self, all: &[Vec<f64>]) -> Vec<Vec<f64>> {
        let layers = self.widths.len() - 1;
        let one = |k: usize| {
            let mut slope = vec![0.0; self.weights.len()];
            let mut back: Vec<f64> = (0..self.widths[layers]).map(|j| (j == k) as u8 as f64).collect();
            for l in (0..layers).rev() {
                let mut next = vec![0.0; self.widths[l]];
                for (u, b) in back.iter().enumerate() {
                    if *b == 0.0 || (l + 1 < layers && all[l + 1][u] <= 0.0) {
                        continue;
                    }
                    let at = self.unit(l, u);
                    for (i, x) in all[l].iter().enumerate() {
                        slope[at.start + i] = b * x;
                        next[i] += b * self.weights[at.start + i];
                    }
                    slope[at.end - 1] = *b;
                }
                back = next;
            }
            slope
        };
        (0..self.widths[layers]).map(one).collect()
    }

    /// Go down as far as it gets: treat the network as linear in its weights, solve that,
    /// and take a shorter step whenever it did not help (Levenberg and Marquardt).
    fn improve(mut self, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> (f64, Self) {
        const ROUNDS: usize = 500;
        let (n, layers) = (self.weights.len(), self.widths.len() - 1);
        let mut error = self.error(xs, ys);
        let (mut damping, mut idle) = (1e-2, 0);
        for _ in 0..ROUNDS {
            let (mut a, mut b) = (vec![0.0; n * n], vec![0.0; n]);
            for (x, y) in xs.iter().zip(ys) {
                let all = self.pass(x, layers);
                for (k, slope) in self.slopes(&all).iter().enumerate() {
                    let off = y[k] - all[layers][k];
                    let used: Vec<usize> = (0..n).filter(|&i| slope[i] != 0.0).collect();
                    for &i in &used {
                        b[i] += slope[i] * off;
                        used.iter().take_while(|&&j| j <= i).for_each(|&j| a[i * n + j] += slope[i] * slope[j]);
                    }
                }
            }
            let largest = (0..n).map(|i| a[i * n + i]).fold(1e-300, f64::max);
            let mut better = None;
            while better.is_none() && damping < 1e10 {
                let mut damped = a.clone();
                (0..n).for_each(|i| damped[i * n + i] += damping * (a[i * n + i] + 1e-6 * largest));
                let step = solve_decimals(&mut damped, &b, 0.0).filter(|step| step.iter().all(|x| x.is_finite()));
                if let Some(step) = step {
                    let weights = self.weights.iter().zip(&step).map(|(w, s)| w + s).collect();
                    let next = Self { widths: self.widths.clone(), weights };
                    better = Some((next.error(xs, ys), next)).filter(|(e, _)| *e < error);
                }
                damping *= if better.is_some() { 0.2 } else { 5.0 };
            }
            let Some((now, next)) = better else { break };
            idle = if error - now < 1e-9 * error { idle + 1 } else { 0 };
            (error, self) = (now, next);
            damping = damping.max(1e-12);
            if idle > 5 || error < 1e-26 {
                break;
            }
        }
        (error, self)
    }

    /// The same network with 1 as the largest weight of every hidden unit. A unit that
    /// is twice as strong and used half as much is the same.
    fn evened(mut self) -> Self {
        for l in 0..self.widths.len() - 2 {
            for k in 0..self.widths[l + 1] {
                let at = self.unit(l, k);
                let size = self.weights[at.start..at.end - 1].iter().fold(0.0, |m: f64, w| m.max(w.abs()));
                if size > 0.0 {
                    self.weights[at].iter_mut().for_each(|w| *w /= size);
                    for next in 0..self.widths[l + 2] {
                        let at = self.unit(l + 1, next).start + k;
                        self.weights[at] *= size;
                    }
                }
            }
        }
        self
    }
}

/// The mean of each column.
fn means(rows: &[&Vec<Rational>]) -> Vec<Rational> {
    let n = rat_int(rows.len() as i64);
    (0..rows[0].len()).map(|j| rows.iter().map(|r| &r[j]).sum::<Rational>() / &n).collect()
}

impl Network {
    /// A network with these layers.
    pub fn new(from: &[&str], to: &[&str], layers: &[Layer]) -> Result<Self> {
        let mut width = from.len();
        for (matrix, shift) in layers {
            if let Some(row) = matrix.iter().find(|r| r.len() != width) {
                return Err(Error::SizeMismatch { got: row.len(), want: width });
            }
            width = matrix.len();
            if shift.len() != width {
                return Err(Error::SizeMismatch { got: shift.len(), want: width });
            }
        }
        if layers.is_empty() || width != to.len() {
            return Err(Error::SizeMismatch { got: width, want: to.len() });
        }
        let own = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
        Ok(Self { from: own(from), to: own(to), layers: layers.to_vec() })
    }

    /// The layers, first to last.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// What comes out for these inputs.
    pub fn at(&self, x: &[Rational]) -> Result<Vec<Rational>> {
        if x.len() != self.from.len() {
            return Err(Error::SizeMismatch { got: x.len(), want: self.from.len() });
        }
        let last = self.layers.len() - 1;
        Ok(self.layers.iter().enumerate().fold(x.to_vec(), |x, (k, layer)| run_layer(layer, &x, k < last)))
    }

    /// The squared distance from the outcomes, on average. On cases that it did not
    /// learn from, this tells how many units are worth having.
    pub fn error(&self, cases: &[Case]) -> Result<Rational> {
        self.fits(cases)?;
        Ok(distance(cases.iter().map(|(x, y)| (self.at(x).expect("the size is right"), y))))
    }

    /// All that the network does, everywhere.
    pub fn regions(&self) -> Result<Regions> {
        let from: Vec<&str> = self.from.iter().map(String::as_str).collect();
        let to: Vec<&str> = self.to.iter().map(String::as_str).collect();
        Regions::network(&from, &to, &self.layers)
    }

    fn fits(&self, cases: &[Case]) -> Result<()> {
        fits(self.from.len(), self.to.len(), cases)
    }

    /// Learn a network with hidden layers of these widths from cases.
    ///
    /// From each of `tries` random starts it improves the weights until that no longer
    /// helps. The ten best ends are rounded, and the best of those is kept. The same `seed` gives the same
    /// answer. Rounding may add a little to the error, at most about 1/500 of the
    /// variance of the outcomes, unless simple fractions are not good enough even then.
    ///
    /// A network with enough units fits anything, also what is only luck. Keep some
    /// cases apart, and use [`Network::error`] on them to choose the widths.
    pub fn learn(from: &[&str], to: &[&str], hidden: &[usize], cases: &[Case], tries: usize, seed: u64) -> Result<LearnedNetwork> {
        fits(from.len(), to.len(), cases)?;
        let widths = [&[from.len()], hidden, &[to.len()]].concat();
        let size: usize = widths.windows(2).map(|w| w[0].saturating_add(1).saturating_mul(w[1])).fold(0, usize::saturating_add);
        if size > MOST {
            return Err(Error::Malformed(format!("{size} weights are too many; the limit is {MOST}")));
        }
        if widths.contains(&0) || tries == 0 {
            return Err(Error::Malformed("every layer needs a unit, and there has to be a start".into()));
        }

        // inputs and outcomes with mean 0 and an ordinary size
        let (ins, outs): (Vec<_>, Vec<_>) = cases.iter().map(|(x, y)| (x, y)).unzip();
        let (in_mean, out_mean) = (means(&ins), means(&outs));
        let variance = distance(outs.iter().map(|y| (out_mean.clone(), *y)));
        let float = |v: &[Rational]| v.iter().map(rat_f64).collect::<Vec<_>>();
        let (centre, middle) = (float(&in_mean), float(&out_mean));
        let count = cases.len() as f64;
        let ordinary = |v: f64| if v > 0.0 { v } else { 1.0 };
        let raw: Vec<Vec<f64>> = ins.iter().map(|x| float(x)).collect();
        let size: Vec<f64> = (0..from.len())
            .map(|i| ordinary((raw.iter().map(|x| (x[i] - centre[i]).powi(2)).sum::<f64>() / count).sqrt()))
            .collect();
        let scale = ordinary(rat_f64(&variance).sqrt());
        let xs: Vec<Vec<f64>> =
            raw.iter().map(|x| (0..x.len()).map(|i| (x[i] - centre[i]) / size[i]).collect()).collect();
        let ys: Vec<Vec<f64>> =
            outs.iter().map(|y| float(y).iter().zip(&middle).map(|(y, m)| (y - m) / scale).collect()).collect();
        if xs.iter().chain(&ys).flatten().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("a number is too large to learn from".into()));
        }

        let g = &mut ChaCha8Rng::seed_from_u64(seed);
        let drafts: Vec<Draft> = (0..tries).map(|_| Draft::random(&widths, &xs, g)).collect();
        let mut ends: Vec<(f64, Draft)> = drafts.into_par_iter().map(|d| d.improve(&xs, &ys)).collect();
        let starts: Vec<f64> = ends.iter().map(|e| e.0 * scale * scale).collect();
        ends.sort_by(|a, b| a.0.total_cmp(&b.0));

        let floor = floor(cases);
        let (_, line) = best_last(&ins.iter().map(|x| x.to_vec()).collect::<Vec<_>>(), cases);
        // The best in decimals may lose the most in rounding, so that is done for a few.
        ends.truncate(ROUNDED);
        let all: Vec<(Vec<Layer>, Rational)> = ends
            .into_par_iter()
            .map(|(_, d)| rounded(&d.evened(), cases, &centre, &size, scale, &variance, &floor))
            .collect();
        let digits = |layers: &[Layer]| -> u64 {
            let numbers = layers.iter().flat_map(|(m, s)| m.iter().flatten().chain(s));
            numbers.map(|v| v.numer().bits() + v.denom().bits()).sum()
        };
        let (layers, error) =
            all.into_iter().min_by_key(|(layers, e)| (e.clone(), digits(layers))).expect("at least one start");
        Ok(LearnedNetwork { network: Self::new(from, to, &layers)?, error, floor, line, starts })
    }
}

/// The least error that any model can have: cases with the same inputs get the same
/// answer, and the best one is their mean.
fn floor(cases: &[Case]) -> Rational {
    let mut same: BTreeMap<&Vec<Rational>, Vec<&Vec<Rational>>> = BTreeMap::new();
    cases.iter().for_each(|(x, y)| same.entry(x).or_default().push(y));
    let part = |ys: Vec<&Vec<Rational>>| {
        let mean = means(&ys);
        distance(ys.iter().map(|y| (mean.clone(), *y))) * rat_int(ys.len() as i64)
    };
    same.into_values().map(part).sum::<Rational>() / rat_int(cases.len() as i64)
}

/// The network in simple fractions for the original numbers, and its exact error.
fn rounded(
    draft: &Draft,
    cases: &[Case],
    centre: &[f64],
    size: &[f64],
    scale: f64,
    variance: &Rational,
    floor: &Rational,
) -> (Vec<Layer>, Rational) {
    let last = draft.widths.len() - 2;
    let spare = variance / rat_int(ROUNDING);
    let fine = |k: i32| 0.5f64.powi(k);
    // the hidden layers with weights off by at most `by`, and what they give for each case
    let hidden = |by: f64| {
        let mut layers = vec![];
        let mut inputs: Vec<Vec<Rational>> = cases.iter().map(|c| c.0.clone()).collect();
        for l in 0..last {
            let unit = |k: usize| {
                let w = &draft.weights[draft.unit(l, k)];
                let (w, mut add) = (&w[..w.len() - 1], w[w.len() - 1]);
                let row: Vec<Rational> = (0..w.len())
                    .map(|i| {
                        // the first layer was learned on inputs that were moved and scaled
                        let (size, centre) = if l == 0 { (size[i], centre[i]) } else { (1.0, 0.0) };
                        let v = near(w[i] / size, by / size);
                        add -= rat_f64(&v) * centre;
                        v
                    })
                    .collect();
                (row, near(add, by))
            };
            let layer: Layer = (0..draft.widths[l + 1]).map(unit).unzip();
            inputs = inputs.iter().map(|x| run_layer(&layer, x, true)).collect();
            layers.push(layer);
        }
        (layers, inputs)
    };
    let error = |inputs: &[Vec<Rational>], layer: &Layer| {
        distance(inputs.iter().zip(cases).map(|(x, (_, y))| (run_layer(layer, x, false), y)))
    };
    let mut tried = vec![];
    for k in 1.. {
        let (layers, inputs) = hidden(fine(k));
        let (end, e) = best_last(&inputs, cases);
        let done = e == *floor;
        tried.push((layers, inputs, end, e));
        // finer ones are close to the draft, and so to each other
        if done || k >= 16 {
            break;
        }
    }
    // the first, and so the simplest, that is proved best or nearly as good as any
    let least = tried.iter().map(|t| &t.3).min().expect("some").clone();
    let good = |e: &Rational| if least == *floor { *e == least } else { *e <= &least + &spare };
    let (mut layers, inputs, end, exact) = tried.into_iter().find(|t| good(&t.3)).expect("the least one is");
    // the last layer in simple fractions, if they do as well
    let allowed = if exact == *floor { exact.clone() } else { &exact + &spare };
    let reach = |j: usize| inputs.iter().map(|x| rat_f64(&x[j]).abs()).fold(0.0, f64::max).max(1e-300);
    let reach: Vec<f64> = (0..inputs[0].len()).map(reach).collect();
    for k in 1..=30 {
        let by = fine(k) * scale;
        let round = |v: &Rational, by: f64| simplest(&(v - rat_float(by).expect("finite")), &(v + rat_float(by).expect("finite")));
        let matrix = end.0.iter().map(|row| row.iter().zip(&reach).map(|(v, r)| round(v, by / r)).collect()).collect();
        let layer = (matrix, end.1.iter().map(|v| round(v, by)).collect());
        let e = error(&inputs, &layer);
        if e <= allowed {
            layers.push(layer);
            return (layers, e);
        }
    }
    layers.push(end);
    (layers, exact)
}

fn fits(from: usize, to: usize, cases: &[Case]) -> Result<()> {
    if cases.is_empty() || to == 0 {
        return Err(Error::Malformed("there have to be cases with an outcome".into()));
    }
    for (x, y) in cases {
        for (got, want) in [(x.len(), from), (y.len(), to)] {
            if got != want {
                return Err(Error::SizeMismatch { got, want });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};

    fn whole(row: &[i64]) -> Vec<Rational> {
        row.iter().map(|&v| rat_int(v)).collect()
    }

    /// Two switches, and a light that is on if exactly one of them is.
    fn switches() -> Vec<Case> {
        [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|&(a, b)| (whole(&[a, b]), whole(&[a ^ b]))).collect()
    }

    #[test]
    fn slopes_are_what_small_changes_give() {
        let g = &mut rng(100);
        let (mut checked, mut edges) = (0, 0);
        for _ in 0..20 {
            let xs: Vec<Vec<f64>> = (0..5).map(|_| (0..2).map(|_| g.random_range(-1.0..1.0)).collect()).collect();
            let draft = Draft::random(&[2, 3, 3, 2], &xs, g);
            let x = [g.random_range(-1.0..1.0), g.random_range(-1.0..1.0)];
            let slopes = draft.slopes(&draft.pass(&x, 3));
            for i in 0..draft.weights.len() {
                let moved = |by: f64| {
                    let mut d = draft.clone();
                    d.weights[i] += by;
                    d.pass(&x, 3).pop().unwrap()
                };
                let (up, here, down) = (moved(1e-7), moved(0.0), moved(-1e-7));
                for k in 0..2 {
                    let (after, before) = ((up[k] - here[k]) / 1e-7, (here[k] - down[k]) / 1e-7);
                    if (after - before).abs() > 1e-5 {
                        edges += 1; // a unit is just at its edge, and has no slope there
                        continue;
                    }
                    assert!((after - slopes[k][i]).abs() < 1e-5);
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000 && edges < checked / 20, "{checked} checked, {edges} at an edge");
    }

    #[test]
    fn evening_out_the_units_changes_nothing() {
        let g = &mut rng(101);
        let xs: Vec<Vec<f64>> = (0..9).map(|_| (0..2).map(|_| g.random_range(-1.0..1.0)).collect()).collect();
        for _ in 0..20 {
            let draft = Draft::random(&[2, 4, 3, 1], &xs, g);
            let even = draft.clone().evened();
            for x in &xs {
                assert!((draft.pass(x, 3)[3][0] - even.pass(x, 3)[3][0]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn the_simplest_fraction_has_the_smallest_bottom() {
        let g = &mut rng(102);
        for _ in 0..500 {
            let low = r(g.random_range(-400..400), g.random_range(1..60));
            let high = &low + r(1, g.random_range(1..80));
            let found = simplest(&low, &high);
            assert!(low <= found && found <= high);
            let bottom = (1..).find(|&d| (&low * rat_int(d)).ceil() <= &high * rat_int(d)).unwrap();
            assert_eq!(*found.denom(), bottom.into());
        }
    }

    #[test]
    fn last_layer_loss_matches_direct_scoring_with_dependent_inputs() {
        // Two outputs, a duplicated input, and contradictory observations.
        let cases: Vec<Case> = [(-2, 1), (0, 3), (1, 4), (1, 7)]
            .iter()
            .map(|&(x, y)| (vec![r(x, 3), r(x, 3)], vec![r(y, 5), r(x - y, 7)]))
            .collect();
        let inputs: Vec<_> = cases.iter().map(|c| c.0.clone()).collect();
        let (layer, loss) = best_last(&inputs, &cases);
        assert!(loss > rat_zero());
        assert_eq!(loss, distance(cases.iter().map(|(x, y)| (run_layer(&layer, x, false), y))));
    }

    /// The floor and the last layer, by what makes them right: a distance that cannot be
    /// lowered in any direction, and answers that are the same for the same inputs.
    #[test]
    fn the_exact_parts_cannot_be_improved() {
        let g = &mut rng(103);
        for _ in 0..30 {
            let cases: Vec<Case> = (0..12)
                .map(|_| (whole(&[g.random_range(-1..2), g.random_range(-1..2)]), whole(&[g.random_range(-4..5)])))
                .collect();
            let inputs: Vec<Vec<Rational>> = cases.iter().map(|c| c.0.clone()).collect();
            let (best, optimum) = best_last(&inputs, &cases);
            let error = |l: &Layer| distance(cases.iter().map(|(x, y)| (run_layer(l, x, false), y)));
            assert_eq!(optimum, error(&best));
            for i in 0..3 {
                for by in [r(1, 100), r(-1, 100)] {
                    let mut other = best.clone();
                    *(if i < 2 { &mut other.0[0][i] } else { &mut other.1[0] }) += by;
                    assert!(error(&other) >= error(&best));
                }
            }
            let floor = floor(&cases);
            assert!(floor <= error(&best));
            let table = |x: &Vec<Rational>| {
                let ys: Vec<&Vec<Rational>> = cases.iter().filter(|c| c.0 == *x).map(|c| &c.1).collect();
                means(&ys)
            };
            assert_eq!(distance(cases.iter().map(|(x, y)| (table(x), y))), floor);
        }
    }

    #[test]
    fn it_learns_what_no_line_can() {
        let learned = Network::learn(&["a", "b"], &["light"], &[2], &switches(), 30, 1).unwrap();
        assert!(learned.proved_best() && learned.error == rat_zero() && learned.line == r(1, 4));
        for (x, y) in switches() {
            assert_eq!(learned.network.at(&x).unwrap(), y);
        }
        // the same seed gives the same answer, and the errors are those of the network
        assert_eq!(Network::learn(&["a", "b"], &["light"], &[2], &switches(), 30, 1).unwrap(), learned);
        assert_eq!(learned.network.error(&switches()).unwrap(), learned.error);
    }

    /// Cases made by a network, with inputs far from 0 and of very different size.
    #[test]
    fn it_finds_a_network_that_made_the_cases() {
        let g = &mut rng(104);
        let mut close = 0;
        for round in 0..6 {
            let units: Vec<Vec<Rational>> = (0..2).map(|_| vec![r(g.random_range(1..4), 1), r(g.random_range(-3..4), 100)]).collect();
            let shift = units.iter().map(|w| -(&w[0] * rat_int(1005) + &w[1] * rat_int(50))).collect();
            let truth = Network::new(&["a", "b"], &["y"], &[(units, shift), (vec![vec![r(2, 1), r(-1, 1)]], vec![r(500, 1)])]).unwrap();
            let cases: Vec<Case> = (0..60)
                .map(|_| {
                    let x = vec![r(g.random_range(1000..1010), 1), r(g.random_range(0..100), 1)];
                    let y = truth.at(&x).unwrap();
                    (x, y)
                })
                .collect();
            let learned = Network::learn(&["a", "b"], &["y"], &[3], &cases, 20, round).unwrap();
            assert_eq!(learned.network.error(&cases).unwrap(), learned.error);
            assert!(learned.floor == rat_zero() && learned.starts.len() == 20);
            let all: Vec<&Vec<Rational>> = cases.iter().map(|c| &c.1).collect();
            let mean = means(&all);
            let variance = distance(all.iter().map(|y| (mean.clone(), *y)));
            close += (learned.error <= variance / rat_int(400)) as i32;
        }
        assert!(close >= 5, "{close} of 6");
    }

    #[test]
    fn a_learned_network_can_be_read() {
        let g = &mut rng(105);
        let cases: Vec<Case> = (-6..=6).map(|x: i64| (whole(&[x]), vec![r(x * x, 1) + r(g.random_range(-1..2), 2)])).collect();
        for hidden in [&[3][..], &[2, 2], &[]] {
            let learned = Network::learn(&["x"], &["y"], hidden, &cases, 10, 3).unwrap();
            let regions = learned.network.regions().unwrap();
            for x in -20..20 {
                let x = [r(x, 3)];
                assert_eq!(regions.at(0, &x).unwrap().1, learned.network.at(&x).unwrap());
            }
            assert!(learned.error >= learned.floor);
            if hidden.is_empty() {
                assert!(learned.error <= &learned.line * r(102, 100) && learned.error >= learned.line);
            } else {
                assert!(learned.error < &learned.line / rat_int(4));
            }
        }
    }

    #[test]
    fn it_refuses_what_it_cannot_learn() {
        let learn = |hidden: &[usize], cases: &[Case], tries| Network::learn(&["a", "b"], &["y"], hidden, cases, tries, 0);
        assert!(learn(&[2], &[], 1).is_err() && learn(&[0], &switches(), 1).is_err());
        assert!(learn(&[2], &switches(), 0).is_err() && learn(&[500], &switches(), 1).is_err());
        assert!(learn(&[2], &[(whole(&[1]), whole(&[1]))], 1).is_err());
        assert!(Network::new(&["a"], &["y"], &[]).is_err());
        assert!(Network::new(&["a"], &["y"], &[(vec![whole(&[1, 2])], whole(&[0]))]).is_err());
        // the same outcome for everything, and an input that never changes
        let flat: Vec<Case> = (0..5).map(|a| (whole(&[a, 7]), whole(&[3]))).collect();
        let learned = learn(&[2], &flat, 3).unwrap();
        assert!(learned.proved_best());
    }
}
