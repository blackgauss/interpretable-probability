//! Bounded single-worker Adam search on equally weighted cases.
use super::*;
use rand::seq::SliceRandom;
mod recovery;
pub use recovery::{Export, Recovered};

/// Search settings. Use a disjoint validation slice and no test rows.
/// Empty hidden widths fit a linear comparison under the same budget.
#[derive(Clone, Copy, Debug)]
pub struct Training {
    pub seed: u64,
    /// Full passes over the training rows.
    pub epochs: usize,
    /// Cases per update, including a possibly shorter final batch.
    pub batch: usize,
    /// Adam step size.
    pub rate: f64,
    /// Includes biases.
    pub max_parameters: usize,
    /// Converted tables and numeric buffers, excluding caller data.
    pub max_bytes: usize,
}
impl Default for Training {
    fn default() -> Self {
        Self {
            seed: 77,
            epochs: 100,
            batch: 64,
            rate: 0.003,
            max_parameters: 1_000_000,
            max_bytes: 512 << 20,
        }
    }
}
/// Termination reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    EpochLimit,
    Cancelled,
}

/// Numerical validation winner in original coordinates. No optimality claim.
pub struct Checkpoint {
    draft: Draft,
    from: Vec<String>,
    to: Vec<String>,
    pub settings: Training,
    /// Zero means the training mean won.
    pub epoch: usize,
    /// Validation losses starting with the constant.
    pub history: Vec<f64>,
    pub stop: Stop,
    /// Estimated optimizer, scratch, checkpoint, history and indices payload.
    pub workspace_bytes: usize,
    /// Converted table payload.
    pub data_bytes: usize,
}

fn bad(s: impl Into<String>) -> Error {
    Error::Malformed(s.into())
}
fn finite(v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(bad(
            "nonfinite neural value, check input range and learning rate",
        ))
    }
}
fn number(v: &Rational) -> Result<f64> {
    let x = finite(rat_f64(v))?;
    if x == 0. && *v != rat_zero() {
        return Err(bad("neural input underflows f64"));
    }
    Ok(x)
}
struct Table {
    values: Vec<f64>,
    stride: usize,
}
impl Table {
    fn new(rows: &[Case]) -> Result<Self> {
        let stride = rows[0].0.len() + rows[0].1.len();
        let mut values = Vec::with_capacity(rows.len() * stride);
        for (x, y) in rows {
            for v in x.iter().chain(y) {
                values.push(number(v)?)
            }
        }
        Ok(Self { values, stride })
    }
    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.stride..(i + 1) * self.stride]
    }
}

/// Center each column and use one scale across outputs to preserve the objective.
struct Scale {
    mean: Vec<f64>,
    sd: Vec<f64>,
}
impl Scale {
    fn learn(t: &Table, d: usize) -> Result<Self> {
        let mut mean = vec![0.; t.stride];
        let mut sd = mean.clone();
        let n = (t.values.len() / t.stride) as f64;
        for row in t.values.chunks_exact(t.stride) {
            for (m, x) in mean.iter_mut().zip(row) {
                *m += x;
            }
        }
        for m in &mut mean {
            *m = finite(*m / n)?;
        }
        for row in t.values.chunks_exact(t.stride) {
            for ((s, x), m) in sd.iter_mut().zip(row).zip(&mean) {
                *s += (x - m).powi(2);
            }
        }
        let total = sd[d..].iter().sum();
        sd[d..].fill(total);
        for s in &mut sd {
            *s = if *s == 0. {
                1.
            } else {
                finite((*s / n).sqrt())?
            };
        }
        Ok(Self { mean, sd })
    }
    fn apply(&self, t: &mut Table) -> Result<()> {
        for row in t.values.chunks_exact_mut(t.stride) {
            for ((v, m), s) in row.iter_mut().zip(&self.mean).zip(&self.sd) {
                *v = finite((*v - m) / s)?;
            }
        }
        Ok(())
    }
    fn restore(&self, draft: &mut Draft) -> Result<()> {
        let d = draft.widths[0];
        for k in 0..draft.widths[1] {
            let at = draft.unit(0, k);
            let (w, b) = draft.weights[at].split_at_mut(d);
            for (i, v) in w.iter_mut().enumerate() {
                *v = finite(*v / self.sd[i])?;
                b[0] = finite(b[0] - *v * self.mean[i])?;
            }
        }
        let last = draft.widths.len() - 2;
        for k in 0..draft.widths[last + 1] {
            let at = draft.unit(last, k);
            for w in &mut draft.weights[at.clone()] {
                *w = finite(*w * self.sd[d])?;
            }
            let b = &mut draft.weights[at.end - 1];
            *b = finite(*b + self.mean[d + k])?;
        }
        Ok(())
    }
}
// Reuse all activation and derivative storage across cases.
struct Scratch {
    values: Vec<f64>,
    deltas: Vec<f64>,
    starts: Vec<usize>,
}
impl Scratch {
    fn new(widths: &[usize]) -> Self {
        let mut starts = vec![0];
        for w in widths {
            starts.push(starts.last().unwrap() + w);
        }
        let values = vec![0.; *starts.last().unwrap()];
        Self {
            deltas: values.clone(),
            values,
            starts,
        }
    }
    fn forward<'a>(&'a mut self, d: &Draft, x: &[f64]) -> &'a [f64] {
        self.values[..x.len()].copy_from_slice(x);
        let mut weights = &d.weights[..];
        for (l, shape) in d.widths.windows(2).enumerate() {
            let (before, after) = self.values.split_at_mut(self.starts[l + 1]);
            let input = &before[self.starts[l]..];
            let (matrix, rest) = weights.split_at((shape[0] + 1) * shape[1]);
            weights = rest;
            for (out, w) in after.iter_mut().zip(matrix.chunks_exact(shape[0] + 1)) {
                let v = input.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() + w[shape[0]];
                *out = if !rest.is_empty() && v < 0. { 0. } else { v };
            }
        }
        &self.values[self.starts[d.widths.len() - 1]..]
    }
    fn accumulate(&mut self, d: &Draft, row: &[f64], grad: &mut [f64]) {
        let (x, y) = row.split_at(d.widths[0]);
        self.forward(d, x);
        let last = d.widths.len() - 1;
        let offset = self.starts[last];
        for ((delta, v), target) in self.deltas[offset..]
            .iter_mut()
            .zip(&self.values[offset..])
            .zip(y)
        {
            *delta = 2. * (v - target);
        }
        let mut end = grad.len();
        for l in (0..last).rev() {
            let stride = d.widths[l] + 1;
            let start = end - stride * d.widths[l + 1];
            let (before, after) = self.deltas.split_at_mut(self.starts[l + 1]);
            let prev = &mut before[self.starts[l]..];
            prev.fill(0.);
            let x = &self.values[self.starts[l]..self.starts[l + 1]];
            for (j, g) in grad[start..end].chunks_exact_mut(stride).enumerate() {
                if l + 1 < last && self.values[self.starts[l + 1] + j] <= 0. {
                    continue;
                }
                let delta = after[j];
                let (gw, gb) = g.split_at_mut(x.len());
                gb[0] += delta;
                for (v, input) in gw.iter_mut().zip(x) {
                    *v += delta * input;
                }
                if l != 0 {
                    let pos = start + j * stride;
                    for (a, b) in prev.iter_mut().zip(&d.weights[pos..pos + stride - 1]) {
                        *a += delta * b;
                    }
                }
            }
            end = start;
        }
    }
    fn loss(&mut self, d: &Draft, t: &Table) -> Result<f64> {
        let mut sum = 0.;
        for row in t.values.chunks_exact(t.stride) {
            let (x, y) = row.split_at(d.widths[0]);
            sum += self
                .forward(d, x)
                .iter()
                .zip(y)
                .map(|(v, t)| (v - t).powi(2))
                .sum::<f64>();
        }
        finite(sum / (t.values.len() / t.stride) as f64)
    }
}

impl Training {
    /// Use the full epoch budget, retaining the lowest validation loss.
    pub fn fit(
        &self,
        from: &[&str],
        to: &[&str],
        hidden: &[usize],
        train: &[Case],
        validation: &[Case],
    ) -> Result<Checkpoint> {
        self.fit_until(from, to, hidden, train, validation, |_, _| true)
    }
    /// Called after each epoch with its index and validation loss.
    /// Returning false stops before the next epoch and returns the best checkpoint.
    pub fn fit_until(
        &self,
        from: &[&str],
        to: &[&str],
        hidden: &[usize],
        train: &[Case],
        validation: &[Case],
        mut keep_going: impl FnMut(usize, f64) -> bool,
    ) -> Result<Checkpoint> {
        let d = from.len();
        fits(d, to.len(), train)?;
        fits(d, to.len(), validation)?;
        if d == 0
            || hidden.contains(&0)
            || self.batch == 0
            || self.epochs == 0
            || !self.rate.is_finite()
            || self.rate <= 0.
        {
            return Err(bad(
                "training requires positive widths, epochs, batch size and finite positive rate",
            ));
        }
        let widths = [&[d], hidden, &[to.len()]].concat();
        let p = widths.windows(2).fold(0usize, |n, s| {
            n.saturating_add(s[0].saturating_add(1).saturating_mul(s[1]))
        });
        if p > self.max_parameters || p == usize::MAX {
            return Err(bad(format!(
                "training needs {p} parameters, limit {}",
                self.max_parameters
            )));
        }
        let stride = d + to.len();
        let data_bytes = (train.len() + validation.len())
            .saturating_mul(stride)
            .saturating_mul(8);
        let workspace_bytes = [
            p.saturating_mul(5),
            widths
                .iter()
                .fold(0usize, |a, b| a.saturating_add(*b))
                .saturating_mul(2),
            train.len(),
            self.epochs,
            1,
            2 * stride,
            widths.len() + 1,
        ]
        .into_iter()
        .fold(0usize, usize::saturating_add)
        .saturating_mul(8);
        let bytes = data_bytes.saturating_add(workspace_bytes);
        if bytes > self.max_bytes || bytes > isize::MAX as usize {
            return Err(bad(format!(
                "training needs {bytes} buffer bytes, limit {}",
                self.max_bytes
            )));
        }
        let mut train_table = Table::new(train)?;
        let mut val = Table::new(validation)?;
        let scale = Scale::learn(&train_table, d)?;
        scale.apply(&mut train_table)?;
        scale.apply(&mut val)?;
        let mut rng = ChaCha8Rng::seed_from_u64(self.seed);
        let mut model = Draft {
            widths,
            weights: vec![0.; p],
        };
        let mut scratch = Scratch::new(&model.widths);
        let mut best = model.clone();
        let mut history = Vec::with_capacity(self.epochs + 1);
        let score =
            |s: &mut Scratch, w: &Draft| finite(s.loss(w, &val)? * scale.sd[d] * scale.sd[d]);
        history.push(score(&mut scratch, &best)?);
        let mut epoch = 0;
        let mut stop = Stop::EpochLimit;
        for l in 0..model.widths.len() - 1 {
            let bound = (6. / model.widths[l] as f64).sqrt();
            for j in 0..model.widths[l + 1] {
                let at = model.unit(l, j);
                for w in &mut model.weights[at.start..at.end - 1] {
                    *w = rng.random_range(-bound..bound);
                }
            }
        }
        let mut indices: Vec<_> = (0..train.len()).collect();
        let mut grad = vec![0.; p];
        let mut m = grad.clone();
        let mut v = grad.clone();
        let (mut b1, mut b2) = (1., 1.);
        for e in 1..=self.epochs {
            indices.shuffle(&mut rng);
            for batch in indices.chunks(self.batch) {
                grad.fill(0.);
                for &i in batch {
                    scratch.accumulate(&model, train_table.row(i), &mut grad);
                }
                b1 *= 0.9;
                b2 *= 0.999;
                for i in 0..p {
                    let g = grad[i] / batch.len() as f64;
                    m[i] = 0.9 * m[i] + 0.1 * g;
                    v[i] = finite(0.999 * v[i] + 0.001 * g * g)?;
                    model.weights[i] = finite(
                        model.weights[i]
                            - self.rate * (m[i] / (1. - b1)) / ((v[i] / (1. - b2)).sqrt() + 1e-8),
                    )?;
                }
            }
            let loss = score(&mut scratch, &model)?;
            if loss < history[epoch] {
                epoch = e;
                best.weights.copy_from_slice(&model.weights);
            }
            history.push(loss);
            if !keep_going(e, loss) {
                stop = Stop::Cancelled;
                break;
            }
        }
        scale.restore(&mut best)?;
        let names = |s: &[&str]| s.iter().map(|v| v.to_string()).collect();
        let checkpoint = Checkpoint {
            draft: best,
            from: names(from),
            to: names(to),
            settings: *self,
            epoch,
            history,
            stop,
            workspace_bytes,
            data_bytes,
        };
        // Folding centering into a bias can destroy significant digits when
        // inputs have a large offset. Validate the actual returned model.
        let reported = checkpoint.history[epoch];
        let actual = checkpoint.error(validation)?;
        if (actual - reported).abs() > 1e-8 * (1.0 + reported) {
            return Err(bad(format!("restoring original units changed validation loss from {reported} to {actual}, center the data before training")));
        }
        Ok(checkpoint)
    }
}

impl Checkpoint {
    fn values(&self, x: &[Rational], s: &mut Scratch) -> Result<()> {
        if x.len() != self.from.len() {
            return Err(Error::SizeMismatch {
                got: x.len(),
                want: self.from.len(),
            });
        }
        let x = x.iter().map(number).collect::<Result<Vec<_>>>()?;
        s.forward(&self.draft, &x);
        for &v in &s.values {
            finite(v)?;
        }
        Ok(())
    }
    /// Numerical outputs in original units.
    pub fn predict(&self, x: &[Rational]) -> Result<Vec<f64>> {
        let mut s = Scratch::new(&self.draft.widths);
        self.values(x, &mut s)?;
        Ok(s.values[s.values.len() - self.to.len()..].to_vec())
    }
    /// Numerical outputs for a batch of input rows.
    pub fn predict_batch(&self, rows: &[Vec<Rational>]) -> Result<Vec<Vec<f64>>> {
        let mut s = Scratch::new(&self.draft.widths);
        rows.iter()
            .map(|x| {
                self.values(x, &mut s)?;
                Ok(s.values[s.values.len() - self.to.len()..].to_vec())
            })
            .collect()
    }
    /// Post-ReLU activations of a zero-based hidden layer.
    pub fn hidden(&self, x: &[Rational], layer: usize) -> Result<Vec<f64>> {
        if layer >= self.draft.widths.len() - 2 {
            return Err(bad("no such hidden layer"));
        }
        let mut s = Scratch::new(&self.draft.widths);
        self.values(x, &mut s)?;
        Ok(s.values[s.starts[layer + 1]..s.starts[layer + 2]].to_vec())
    }
    /// Numerical mean squared distance, summed across outputs.
    pub fn error(&self, rows: &[Case]) -> Result<f64> {
        fits(self.from.len(), self.to.len(), rows)?;
        let mut sum = 0.;
        for (x, y) in rows {
            for (v, t) in self.predict(x)?.iter().zip(y) {
                sum += (v - number(t)?).powi(2);
            }
        }
        finite(sum / rows.len() as f64)
    }
}

impl Network {
    /// Exact post-ReLU activations of a zero-based hidden layer.
    pub fn hidden(&self, x: &[Rational], layer: usize) -> Result<Vec<Rational>> {
        if layer >= self.layers.len() - 1 {
            return Err(bad("no such hidden layer"));
        }
        if x.len() != self.from.len() {
            return Err(Error::SizeMismatch {
                got: x.len(),
                want: self.from.len(),
            });
        }
        Ok(self.layers[..=layer]
            .iter()
            .fold(x.to_vec(), |a, l| run_layer(l, &a, true)))
    }
}

#[cfg(test)]
mod tests;
