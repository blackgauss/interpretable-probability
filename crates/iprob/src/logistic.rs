//! Arrows given by a formula: logistic regression.
//!
//! A table needs a row for every combination of inputs, a million for twenty yes/no
//! questions. A [`Logistic`] arrow gives each input a weight instead and adds them up,
//! so it needs 21 numbers. It works with inputs that are numbers, too.
//!
//! The price is that inputs cannot depend on each other: each one shifts the odds in
//! the same way whatever the others are. [`interaction`] tests exactly whether a table
//! is like that.
//!
//! The best weights can be found and certified: a [`LogisticFit`] comes with a
//! `ceiling` that no other weights can pass.
//!
//! ```rust
//! use iprob::{Counts, Logistic, Space};
//! let yes_no = |name| Space::new(name, &["yes", "no"]).unwrap();
//! // smoker and exercises, smoker only, exercises only, neither: ill or not
//! let people = yes_no("smokes").times(&yes_no("exercises"));
//! let seen = Counts::new(&people, &yes_no("ill"), &[vec![6, 34], vec![15, 25], vec![2, 58], vec![9, 51]]).unwrap();
//! let fit = Logistic::fit_counts(&seen, 0.0).unwrap();
//! assert!(fit.ceiling - fit.value < 1e-9); // no weights do better
//! assert!(fit.model.weights()[0][1] > 0.0); // smoking raises the odds
//! ```

use crate::arrow::MAX_ENTRIES;
use crate::hidden::millionths;
use crate::{rat_float, rat_zero, Arrow, Counts, Error, Rational, Result, Space};
use rayon::prelude::*;

/// One input of a [`Logistic`] arrow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A number, with a name. It has one weight, for each unit.
    Number(String),
    /// One of the values of a space, given as its number from 0. Each value has a
    /// weight, except the last, which the others are compared with.
    Choice(Space),
}

/// An arrow from some inputs to `outcome`: the logarithm of the odds of each outcome
/// against the last one is a sum of weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Logistic {
    inputs: Vec<Input>,
    outcome: Space,
    weights: Vec<Vec<f64>>,
}

/// What [`Logistic::fit`] found.
#[derive(Debug, Clone)]
pub struct LogisticFit {
    /// The arrow with the best weights found.
    pub model: Logistic,
    /// The natural logarithm of the chance that it gives to what happened, on average. More is
    /// better. For bits, where less is better, use [`crate::misfit`] and [`crate::unseen()`].
    pub score: f64,
    /// The score, less the price of large weights. This is what is made as large as
    /// possible.
    pub value: f64,
    /// No weights have a higher value. This holds up to the rounding of decimals, and
    /// whether or not the search went well.
    pub ceiling: f64,
    /// How many rounds it took.
    pub rounds: usize,
    /// Whether the value came within 1e-10 of the ceiling.
    pub settled: bool,
    /// Whether these weights get every case right, checked exactly. If so, and there is
    /// no price on large weights, there are no best ones: larger is always better, and
    /// the ones given here mean little.
    pub separated: bool,
}

/// One kind of case: the terms, how often each outcome came, and their sum.
struct Row {
    terms: Vec<f64>,
    often: Vec<f64>,
    all: f64,
}

/// What a pass over all cases adds up.
struct Pass {
    /// The average score.
    score: f64,
    slope: Vec<f64>,
    /// How the slope falls with each weight.
    bend: Vec<f64>,
}

impl Logistic {
    /// An arrow with these weights: for each outcome but the last, one for
    /// [`Logistic::terms`] each.
    pub fn new(outcome: &Space, inputs: &[Input], weights: &[Vec<f64>]) -> Result<Self> {
        let model = Self { inputs: inputs.to_vec(), outcome: outcome.clone(), weights: weights.to_vec() };
        let want = model.terms().len();
        if weights.len() + 1 != outcome.size() {
            return Err(Error::SizeMismatch { got: weights.len(), want: outcome.size() - 1 });
        }
        if let Some(row) = weights.iter().find(|w| w.len() != want) {
            return Err(Error::SizeMismatch { got: row.len(), want });
        }
        if weights.iter().flatten().any(|w| !w.is_finite()) {
            return Err(Error::Malformed("a weight is not a number".into()));
        }
        Ok(model)
    }

    /// What the weights belong to: `always`, which every case has, then each number and
    /// each value of a choice except the last.
    pub fn terms(&self) -> Vec<String> {
        let of = |input: &Input| match input {
            Input::Number(name) => vec![name.clone()],
            Input::Choice(s) => (0..s.size() - 1).map(|i| format!("{} = {}", s.name(), s.label(i))).collect(),
        };
        std::iter::once("always".to_string()).chain(self.inputs.iter().flat_map(of)).collect()
    }

    /// The weights, one row for each outcome but the last.
    pub fn weights(&self) -> &[Vec<f64>] {
        &self.weights
    }

    /// The outcomes.
    pub fn outcome(&self) -> &Space {
        &self.outcome
    }

    /// The value of each term for one case.
    fn expand(inputs: &[Input], case: &[f64]) -> Result<Vec<f64>> {
        if case.len() != inputs.len() {
            return Err(Error::SizeMismatch { got: case.len(), want: inputs.len() });
        }
        let mut terms = vec![1.0];
        for (input, &x) in inputs.iter().zip(case) {
            match input {
                Input::Number(_) if x.is_finite() => terms.push(x),
                Input::Choice(s) if x >= 0.0 && x < s.size() as f64 && x.fract() == 0.0 => {
                    terms.extend((0..s.size() - 1).map(|i| (i == x as usize) as u8 as f64));
                }
                _ => return Err(Error::Malformed(format!("the case {case:?} does not fit the inputs"))),
            }
        }
        Ok(terms)
    }

    /// The chance of each outcome for one case.
    pub fn chances(&self, case: &[f64]) -> Result<Vec<f64>> {
        Ok(softmax(&self.weights.concat(), &Self::expand(&self.inputs, case)?).0)
    }

    /// The working behind [`Logistic::chances`]: what each term adds to the logarithm of
    /// the odds of each outcome against the last. Terms that add nothing are left out.
    pub fn working(&self, case: &[f64]) -> Result<Vec<(String, Vec<f64>)>> {
        let terms = Self::expand(&self.inputs, case)?;
        let adds = |j: usize| self.weights.iter().map(|w| w[j] * terms[j]).collect();
        let used = self.terms().into_iter().enumerate().filter(|(j, _)| terms[*j] != 0.0);
        Ok(used.map(|(j, name)| (name, adds(j))).collect())
    }

    /// The whole table, if all inputs are choices, in fractions of about a millionth.
    /// Its rows can go into a [`crate::Diagram`].
    pub fn arrow(&self) -> Result<Arrow> {
        self.table(0)
    }

    /// The table, with no chance below `least` millionths.
    pub(crate) fn table(&self, least: i64) -> Result<Arrow> {
        let space = self.inputs.iter().try_fold(Space::unit(), |all, input| match input {
            Input::Choice(s) if all.size().saturating_mul(s.size()) <= MAX_ENTRIES => Ok(all.times(s)),
            Input::Choice(_) => Err(Error::Malformed("the table would be too large".into())),
            Input::Number(name) => Err(Error::Malformed(format!("`{name}` is a number, so there is no table"))),
        })?;
        if space.size().saturating_mul(self.outcome.size()) > MAX_ENTRIES {
            return Err(Error::Malformed("the table would be too large".into()));
        }
        let row = |i: usize| {
            let case: Vec<f64> = space.split(i).into_iter().map(|x| x as f64).collect();
            Ok(millionths(&self.chances(&case)?, least))
        };
        Arrow::new(&space, &self.outcome, &(0..space.size()).map(row).collect::<Result<Vec<_>>>()?)
    }

    /// Find the best weights for cases, each with its inputs and the number of its
    /// outcome.
    ///
    /// `price` is what large weights cost: half of it times the sum of their squares,
    /// not counting `always`. With 0 this is the likeliest model. More than 0 keeps the
    /// weights small when there are few cases. It then matters in which unit a number is
    /// given, so give numbers of similar size.
    ///
    /// If inputs repeat each other and `price` is 0, the best weights are not unique,
    /// and the error is [`Error::Singular`].
    pub fn fit(outcome: &Space, inputs: &[Input], cases: &[(Vec<f64>, usize)], price: f64) -> Result<LogisticFit> {
        let row = |(case, y): &(Vec<f64>, usize)| {
            if *y >= outcome.size() {
                return Err(Error::IndexOutOfBounds(*y));
            }
            let often = (0..outcome.size()).map(|k| (k == *y) as u8 as f64).collect();
            Ok(Row { terms: Self::expand(inputs, case)?, often, all: 1.0 })
        };
        search(outcome, inputs, &cases.iter().map(row).collect::<Result<Vec<_>>>()?, price, 200)
    }

    /// [`Logistic::fit`] from counts. Each factor of their source is a choice.
    pub fn fit_counts(counts: &Counts, price: f64) -> Result<LogisticFit> {
        let from = counts.source();
        let inputs: Vec<Input> = (0..from.factors()).map(|k| Input::Choice(from.only(k))).collect();
        let rows = counts.rows().iter().enumerate().filter(|(_, row)| row.iter().any(|&c| c > 0));
        let rows = rows.map(|(i, row)| {
            let case: Vec<f64> = from.split(i).into_iter().map(|x| x as f64).collect();
            let often: Vec<f64> = row.iter().map(|&c| c as f64).collect();
            Ok(Row { terms: Self::expand(&inputs, &case)?, all: often.iter().sum(), often })
        });
        search(counts.target(), &inputs, &rows.collect::<Result<Vec<_>>>()?, price, 200)
    }
}

/// The chances of all outcomes, and their logarithms.
fn softmax(weights: &[f64], terms: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let sum = |w: &[f64]| w.iter().zip(terms).map(|(w, t)| w * t).sum::<f64>();
    let mut logs: Vec<f64> = weights.chunks(terms.len()).map(sum).chain([0.0]).collect();
    let most = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = most + logs.iter().map(|l| (l - most).exp()).sum::<f64>().ln();
    logs.iter_mut().for_each(|l| *l -= total);
    (logs.iter().map(|l| l.exp()).collect(), logs)
}

/// Add up something over all rows, in fixed parts, so that the result does not depend
/// on the number of processors.
fn add_up(rows: &[Row], size: usize, one: impl Fn(&Row, &mut [f64]) + Sync) -> Vec<f64> {
    let part = |rows: &[Row]| {
        let mut sum = vec![0.0; size];
        rows.iter().for_each(|row| one(row, &mut sum));
        sum
    };
    let parts: Vec<Vec<f64>> = rows.par_chunks(rows.len().div_ceil(64).max(64)).map(part).collect();
    parts.into_iter().fold(vec![0.0; size], |mut a, b| {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        a
    })
}

fn score(rows: &[Row], total: f64, weights: &[f64]) -> f64 {
    let one = |row: &Row, sum: &mut [f64]| {
        let logs = softmax(weights, &row.terms).1;
        sum[0] += row.often.iter().zip(&logs).filter(|(o, _)| **o > 0.0).map(|(o, l)| o * l).sum::<f64>();
    };
    add_up(rows, 1, one)[0] / total
}

fn pass(rows: &[Row], total: f64, weights: &[f64]) -> Pass {
    let m = weights.len();
    let one = |row: &Row, sum: &mut [f64]| {
        let (p, logs) = softmax(weights, &row.terms);
        let n = row.terms.len();
        sum[0] += row.often.iter().zip(&logs).filter(|(o, _)| **o > 0.0).map(|(o, l)| o * l).sum::<f64>();
        for a in 0..m / n {
            let miss = row.often[a] - row.all * p[a];
            row.terms.iter().enumerate().for_each(|(i, t)| sum[1 + a * n + i] += miss * t);
            for b in 0..=a {
                let both = row.all * p[a] * ((a == b) as u8 as f64 - p[b]);
                for (i, t) in row.terms.iter().enumerate().filter(|(_, t)| **t != 0.0) {
                    let line = 1 + m + (a * n + i) * m + b * n;
                    let by = both * t;
                    sum[line..line + n].iter_mut().zip(&row.terms).for_each(|(s, u)| *s += by * u);
                }
            }
        }
    };
    let mut sum = add_up(rows, 1 + m + m * m, one);
    sum.iter_mut().for_each(|s| *s /= total);
    let bend = sum.split_off(1 + m);
    Pass { score: sum[0], slope: sum.split_off(1), bend }
}

/// Newton's method, with shorter steps where a full one would overshoot.
///
/// Each round also proves a ceiling. Take any chances `q` for the outcomes of each
/// case, whose average of each term, outcome by outcome, misses that of the data by
/// `m`. Then no weights have a value above
///
/// ```text
/// sum of m^2 / (2 price) over the terms with a price  -  average entropy of q
/// ```
///
/// if `m` is 0 for the terms without a price. The full Newton step, carried over to the
/// chances to first order, gives just such a `q`, and a tight one near the best weights.
fn search(outcome: &Space, inputs: &[Input], rows: &[Row], price: f64, most: usize) -> Result<LogisticFit> {
    let Some(first) = rows.first() else { return Err(Error::Malformed("there are no cases".into())) };
    if !(price >= 0.0 && price.is_finite()) {
        return Err(Error::Malformed("the price of weights must not be negative".into()));
    }
    let n = first.terms.len();
    let m = n * (outcome.size() - 1);
    if m > 1_000 {
        return Err(Error::Malformed(format!("{m} weights are too many; the limit is 1000")));
    }
    let total: f64 = rows.iter().map(|r| r.all).sum();
    let prices: Vec<f64> = (0..m).map(|j| if j % n == 0 { 0.0 } else { price }).collect();
    let cost = |w: &[f64]| w.iter().zip(&prices).map(|(w, p)| p * w * w / 2.0).sum::<f64>();

    let mut weights = vec![0.0; m];
    let (mut ceiling, mut rounds, mut settled) = (0.0f64, 0, false);
    let mut value;
    loop {
        let mut now = pass(rows, total, &weights);
        value = now.score - cost(&weights);
        for j in 0..m {
            now.slope[j] -= prices[j] * weights[j];
            now.bend[j * m + j] += prices[j];
        }
        let step = solve(&mut now.bend, &now.slope);
        if let Some(step) = &step {
            let there: Vec<f64> = weights.iter().zip(step).map(|(w, s)| w + s).collect();
            if let Some(entropy) = moved(rows, total, &weights, step) {
                ceiling = ceiling.min(cost(&there) - entropy);
            }
        }
        settled |= ceiling - value <= 1e-10;
        if settled || rounds == most {
            break;
        }
        let Some(step) = step else {
            if price == 0.0 && separates(&weights, rows) {
                break;
            }
            return Err(Error::Singular);
        };
        let climb: f64 = step.iter().zip(&now.slope).map(|(s, g)| s * g).sum();
        let better = (0..40).map(|k| 0.5f64.powi(k)).find_map(|by| {
            let there: Vec<f64> = weights.iter().zip(&step).map(|(w, s)| w + by * s).collect();
            let then = score(rows, total, &there) - cost(&there);
            (then >= value + 1e-4 * by * climb).then_some(there)
        });
        let Some(better) = better else { break }; // as good as decimals allow
        weights = better;
        rounds += 1;
    }
    let separated = separates(&weights, rows);
    let score = value + cost(&weights);
    let model = Logistic::new(outcome, inputs, &weights.chunks(n).map(<[f64]>::to_vec).collect::<Vec<_>>())?;
    // rounding can put the ceiling a hair below
    Ok(LogisticFit { model, score, value, ceiling: ceiling.max(value), rounds, settled, separated })
}

/// The average entropy of the chances after a step, taken to first order. Nothing if
/// one would be negative.
fn moved(rows: &[Row], total: f64, weights: &[f64], step: &[f64]) -> Option<f64> {
    let one = |row: &Row, sum: &mut [f64]| {
        let p = softmax(weights, &row.terms).0;
        let by = |s: &[f64]| s.iter().zip(&row.terms).map(|(s, t)| s * t).sum::<f64>();
        let shift: Vec<f64> = step.chunks(row.terms.len()).map(by).chain([0.0]).collect();
        let mean: f64 = p.iter().zip(&shift).map(|(p, s)| p * s).sum();
        for (p, s) in p.iter().zip(&shift) {
            let q = p * (1.0 + s - mean);
            if q < 0.0 {
                sum[1] += 1.0;
            } else if q > 0.0 {
                sum[0] -= row.all * q * q.ln();
            }
        }
    };
    let sum = add_up(rows, 2, one);
    (sum[1] == 0.0).then_some(sum[0] / total)
}

/// Solve `a x = b` for a symmetric `a`, of which the lower half is given. Nothing if it
/// is not safely positive definite.
fn solve(a: &mut [f64], b: &[f64]) -> Option<Vec<f64>> {
    let m = b.len();
    for i in 0..m {
        let own = a[i * m + i];
        for j in 0..=i {
            let (above, line) = a.split_at_mut(i * m);
            let of = if j < i { &above[j * m..j * m + j] } else { &[] };
            let known: f64 = match j < i {
                true => line[..j].iter().zip(of).map(|(x, y)| x * y).sum(),
                false => line[..j].iter().map(|x| x * x).sum(),
            };
            let left = line[j] - known;
            if j < i {
                line[j] = left / above[j * m + j];
            } else if left > 1e-11 * own {
                line[j] = left.sqrt();
            } else {
                return None;
            }
        }
    }
    let mut x = b.to_vec();
    for i in 0..m {
        let known: f64 = (0..i).map(|j| a[i * m + j] * x[j]).sum();
        x[i] = (x[i] - known) / a[i * m + i];
    }
    for i in (0..m).rev() {
        let known: f64 = (i + 1..m).map(|j| a[j * m + i] * x[j]).sum();
        x[i] = (x[i] - known) / a[i * m + i];
    }
    Some(x)
}

/// Whether the weights put what happened strictly first in every case, in exact
/// arithmetic.
fn separates(weights: &[f64], rows: &[Row]) -> bool {
    let n = rows[0].terms.len();
    // decimals first, as they nearly always settle it
    let clear = |row: &Row| {
        let Some(y) = row.often.iter().position(|&o| o > 0.0) else { return true };
        let p = softmax(weights, &row.terms).0;
        row.often[y] == row.all && p.iter().enumerate().all(|(k, q)| k == y || p[y] > 0.999 * q)
    };
    let exact = |x: &f64| rat_float(*x).expect("finite");
    let strict = |row: &Row| {
        let Some(y) = row.often.iter().position(|&o| o > 0.0) else { return true };
        let terms: Vec<Rational> = row.terms.iter().map(exact).collect();
        let sum = |w: &[f64]| w.iter().zip(&terms).map(|(w, t)| exact(w) * t).sum::<Rational>();
        let sums: Vec<Rational> = weights.chunks(n).map(sum).chain([rat_zero()]).collect();
        sums.iter().enumerate().all(|(k, s)| k == y || sums[y] > *s)
    };
    rows.iter().all(clear) && rows.par_iter().all(strict)
}

/// Whether the inputs of a table depend on each other, so that no [`Logistic`] arrow
/// can give it. Checked exactly.
///
/// `None` means that some weights give this table. Otherwise it is a point of the
/// source where the odds are not what the inputs do one at a time, starting from their
/// last values. Chances of 0 are an error, as no weights give them.
pub fn interaction(table: &Arrow) -> Result<Option<usize>> {
    let from = table.source();
    let rows = table.kernel().rows();
    if rows.iter().flatten().any(|p| *p == rat_zero()) {
        return Err(Error::Malformed("a chance of 0 has no odds".into()));
    }
    let sizes: Vec<usize> = (0..from.factors()).map(|k| from.only(k).size()).collect();
    let base = from.size() - 1; // the last value of every input
    let odds = |i: usize, y: usize| &rows[i][y] / rows[i].last().expect("not empty");
    Ok((0..from.size()).find(|&i| {
        let at = from.split(i);
        // the points where only one input differs from the base
        let mut by = 1;
        let mut alone = vec![];
        for k in (0..sizes.len()).rev() {
            alone.push(base - (sizes[k] - 1 - at[k]) * by);
            by *= sizes[k];
        }
        (0..table.target().size() - 1).any(|y| {
            let start = odds(base, y);
            let one = |product: Rational, &j: &usize| product * odds(j, y) / &start;
            alone.iter().fold(start.clone(), one) != odds(i, y)
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, rng};
    use crate::rat_f64;
    use rand::Rng;
    use rand_chacha::ChaCha8Rng;

    fn s(name: &str, n: usize) -> Space {
        Space::numbered(name, n).unwrap()
    }

    type Case = (Vec<f64>, usize);

    /// Random inputs of both kinds, and outcomes that depend on them a little.
    fn some(g: &mut ChaCha8Rng, n: usize) -> (Space, Vec<Input>, Vec<Case>) {
        let k = g.random_range(2..5);
        let inputs = vec![Input::Number("x".into()), Input::Choice(s("c", 3)), Input::Number("z".into())];
        let cases = (0..n)
            .map(|_| {
                let x = g.random_range(-2.0..2.0);
                let y = if x > 0.5 && g.random() { 0 } else { g.random_range(0..k) };
                (vec![x, g.random_range(0..3) as f64, g.random_range(-1.0..3.0)], y)
            })
            .collect();
        (s("y", k), inputs, cases)
    }

    fn value(m: &Logistic, cases: &[Case], price: f64) -> f64 {
        let fit: f64 = cases.iter().map(|(x, y)| m.chances(x).unwrap()[*y].ln()).sum::<f64>() / cases.len() as f64;
        fit - m.weights.iter().flat_map(|w| &w[1..]).map(|w| price * w * w / 2.0).sum::<f64>()
    }

    /// The fit reaches its ceiling, and the ceiling of every round holds for the best
    /// weights, for weights near them and for any others.
    #[test]
    fn no_weights_pass_the_ceiling() {
        let g = &mut rng(50);
        let mut early = 0;
        for round in 0..60 {
            let price = [0.0, 0.01, 1.0][round % 3];
            let (outcome, inputs, cases) = some(g, 80);
            let fit = Logistic::fit(&outcome, &inputs, &cases, price).unwrap();
            assert!(fit.settled && fit.ceiling - fit.value <= 1e-10 && !fit.separated);
            assert!((value(&fit.model, &cases, price) - fit.value).abs() < 1e-12);
            for size in [1e-4, 0.1, 3.0] {
                for _ in 0..20 {
                    let shaken: Vec<Vec<f64>> = fit.model.weights.iter()
                        .map(|w| w.iter().map(|w| w + size * g.random_range(-1.0..1.0)).collect()).collect();
                    let other = Logistic::new(&outcome, &inputs, &shaken).unwrap();
                    assert!(value(&other, &cases, price) <= fit.ceiling);
                }
            }
            let row = |(x, y): &Case| Row {
                terms: Logistic::expand(&inputs, x).unwrap(),
                often: (0..outcome.size()).map(|k| (k == *y) as u8 as f64).collect(),
                all: 1.0,
            };
            let rows: Vec<Row> = cases.iter().map(row).collect();
            for most in 0..fit.rounds {
                let part = search(&outcome, &inputs, &rows, price, most).unwrap();
                assert!(part.ceiling >= fit.value - 1e-13, "round {most}: {} and {}", part.ceiling, fit.value);
                early += (part.ceiling < 0.0 && !part.settled) as i32;
            }
        }
        assert!(early > 60, "{early} early ceilings that say something");
    }

    /// With one choice as the input, any table is possible, and the best is the
    /// frequencies.
    #[test]
    fn one_choice_gives_the_frequencies() {
        let counts = Counts::new(&s("x", 3), &s("y", 3), &[vec![5, 3, 2], vec![1, 8, 1], vec![4, 4, 12]]).unwrap();
        let fit = Logistic::fit_counts(&counts, 0.0).unwrap();
        let (table, want) = (fit.model.arrow().unwrap(), counts.frequencies().unwrap());
        for (p, q) in table.kernel().rows().iter().flatten().zip(want.kernel().rows().iter().flatten()) {
            assert!((rat_f64(p) - rat_f64(q)).abs() < 2e-6);
        }
        assert_eq!(interaction(&want).unwrap(), None);
    }

    /// The 23 shuttle flights before the Challenger accident: temperature at launch in
    /// degrees Fahrenheit, and whether a seal was damaged. The weights are the published
    /// ones.
    #[test]
    fn it_finds_the_published_weights() {
        let flights = [
            (66, 0), (70, 1), (69, 0), (68, 0), (67, 0), (72, 0), (73, 0), (70, 0), (57, 1), (63, 1), (70, 1), (78, 0),
            (67, 0), (53, 1), (67, 0), (75, 0), (70, 0), (81, 0), (76, 0), (79, 0), (75, 1), (76, 0), (58, 1),
        ];
        let cases: Vec<Case> = flights.iter().map(|&(t, d)| (vec![t as f64], 1 - d)).collect();
        let damage = Space::new("damage", &["yes", "no"]).unwrap();
        let fit = Logistic::fit(&damage, &[Input::Number("degrees".into())], &cases, 0.0).unwrap();
        assert!((fit.model.weights[0][0] - 15.0429).abs() < 1e-4);
        assert!((fit.model.weights[0][1] + 0.2322).abs() < 1e-4);
        assert!(fit.settled);
        let working = fit.model.working(&[31.0]).unwrap();
        let sum: f64 = working.iter().map(|w| w.1[0]).sum();
        let p = fit.model.chances(&[31.0]).unwrap()[0];
        assert!((p / (1.0 - p) / sum.exp() - 1.0).abs() < 1e-9 && p > 0.999);
    }

    /// Turning naive Bayes round gives a logistic arrow, whose weights are logarithms of
    /// ratios of its chances.
    #[test]
    fn naive_bayes_turned_round_is_logistic() {
        let g = &mut rng(51);
        for _ in 0..20 {
            let (y, a, b) = (s("y", 3), s("a", 2), s("b", 3));
            let row = |g: &mut ChaCha8Rng, n: usize| {
                let w: Vec<i64> = (0..n).map(|_| g.random_range(1..9)).collect();
                w.iter().map(|&x| r(x, w.iter().sum())).collect::<Vec<_>>()
            };
            let prior = Arrow::state(&y, &row(g, 3)).unwrap();
            let make = |g: &mut ChaCha8Rng, to: &Space| {
                Arrow::new(&y, to, &(0..3).map(|_| row(g, to.size())).collect::<Vec<_>>()).unwrap()
            };
            let (to_a, to_b) = (make(g, &a), make(g, &b));
            let both = Arrow::copy(&y).unwrap().then(&to_a.beside(&to_b).unwrap()).unwrap();
            let back = both.invert(&prior).unwrap().arrow;
            assert_eq!(interaction(&back).unwrap(), None);
            let log = |x: Rational| rat_f64(&x).ln();
            let weights: Vec<Vec<f64>> = (0..2)
                .map(|k| {
                    let odds = |t: &Arrow, i: usize| t.at(k)[i].clone() / &t.at(2)[i];
                    let mut w = vec![log(&prior.at(0)[k] / &prior.at(0)[2] * odds(&to_a, 1) * odds(&to_b, 2))];
                    w.push(log(odds(&to_a, 0) / odds(&to_a, 1)));
                    w.extend((0..2).map(|i| log(odds(&to_b, i) / odds(&to_b, 2))));
                    w
                })
                .collect();
            let m = Logistic::new(&y, &[Input::Choice(a.clone()), Input::Choice(b.clone())], &weights).unwrap();
            for i in 0..6 {
                let p = m.chances(&[(i / 3) as f64, (i % 3) as f64]).unwrap();
                assert!(p.iter().zip(back.at(i)).all(|(p, q)| (p - rat_f64(q)).abs() < 1e-12));
            }
        }
    }

    /// Exactly one of two is beyond it: the best it can do is toss a coin.
    #[test]
    fn exactly_one_of_two_cannot_be_expressed() {
        let from = s("a", 2).times(&s("b", 2));
        let table = |p: i64| {
            let rows = [vec![r(p, 10), r(10 - p, 10)], vec![r(10 - p, 10), r(p, 10)]];
            Arrow::new(&from, &s("y", 2), &[rows[0].clone(), rows[1].clone(), rows[1].clone(), rows[0].clone()]).unwrap()
        };
        assert_eq!(interaction(&table(9)).unwrap(), Some(0));
        assert_eq!(interaction(&table(5)).unwrap(), None);
        assert!(interaction(&table(10)).is_err());
        let counts = Counts::new(&from, &s("y", 2), &[vec![9, 1], vec![1, 9], vec![1, 9], vec![9, 1]]).unwrap();
        let fit = Logistic::fit_counts(&counts, 0.0).unwrap();
        assert!((fit.ceiling - 0.5f64.ln()).abs() < 1e-9 && (fit.value - 0.5f64.ln()).abs() < 1e-9);
        assert_eq!(fit.model.arrow().unwrap(), table(5));
    }

    #[test]
    fn it_says_when_there_are_no_best_weights() {
        let y = s("y", 2);
        let x = [Input::Number("x".into())];
        let apart: Vec<Case> = (0..10).map(|i| (vec![i as f64], (i >= 5) as usize)).collect();
        let fit = Logistic::fit(&y, &x, &apart, 0.0).unwrap();
        assert!(fit.separated && fit.value > -1e-6);
        let held = Logistic::fit(&y, &x, &apart, 0.1).unwrap();
        assert!(held.settled && held.value < -0.01);
        // the same input twice: many weights are equally good, unless large ones cost
        let twice: Vec<Case> = (0..20).map(|i| (vec![(i % 7) as f64; 2], i % 3 % 2)).collect();
        let two = [x[0].clone(), Input::Number("again".into())];
        assert_eq!(Logistic::fit(&y, &two, &twice, 0.0).unwrap_err(), Error::Singular);
        let shared = Logistic::fit(&y, &two, &twice, 0.1).unwrap();
        assert!(shared.settled && (shared.model.weights[0][1] - shared.model.weights[0][2]).abs() < 1e-9);
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let (y, c) = (s("y", 2), Input::Choice(s("c", 3)));
        let fit = |case: Vec<f64>, y_at, price| Logistic::fit(&y, std::slice::from_ref(&c), &[(case, y_at)], price);
        assert!(fit(vec![3.0], 0, 1.0).is_err() && fit(vec![0.5], 0, 1.0).is_err() && fit(vec![], 0, 1.0).is_err());
        assert!(fit(vec![f64::NAN], 0, 1.0).is_err() && fit(vec![0.0], 2, 1.0).is_err());
        assert!(fit(vec![0.0], 0, -1.0).is_err() && fit(vec![0.0], 0, f64::NAN).is_err());
        assert!(Logistic::fit(&y, &[], &[], 0.0).is_err());
        assert!(Logistic::new(&y, std::slice::from_ref(&c), &[vec![0.0; 2]]).is_err());
        assert!(Logistic::new(&y, std::slice::from_ref(&c), &[vec![0.0, 0.0, f64::INFINITY]]).is_err());
        let many: Vec<Input> = (0..20).map(|k| Input::Choice(s(&k.to_string(), 2))).collect();
        let wide = Logistic::new(&y, &many, &[vec![0.0; 21]]).unwrap();
        assert!(wide.arrow().is_err());
        assert_eq!(wide.chances(&[1.0; 20]).unwrap(), [0.5, 0.5]);
    }

    /// An input with many values is no reason to refuse a small table.
    #[test]
    fn a_thousand_values_are_not_too_many() {
        let from = Space::numbered("day", 1001).unwrap().times(&Space::numbered("x", 2).unwrap());
        let to = Space::numbered("y", 2).unwrap();
        let even = Arrow::new(&from, &to, &vec![vec![Rational::new(1.into(), 2.into()); 2]; 2002]).unwrap();
        assert_eq!(interaction(&even).unwrap(), None);
    }
}
