use super::*;
use num_bigint::BigInt;

/// One candidate per call. Coefficients are rounded to the nearest multiple
/// of 2^-bits, ties away from zero. Optional refitting replaces the final layer.
#[derive(Clone, Copy, Debug)]
pub struct Export {
    pub bits: u32,
    pub refit: bool,
    /// Maximum input width of an exact head solve (excluding intercept).
    pub max_head: usize,
    /// Limit on rows times network parameters.
    pub max_products: usize,
    /// Maximum bits per numerator or denominator at rational checkpoints.
    pub bit_limit: u64,
}
impl Default for Export {
    fn default() -> Self {
        Self {
            bits: 16,
            refit: false,
            max_head: 32,
            max_products: 100_000_000,
            bit_limit: 8192,
        }
    }
}

/// An ordinary exact network, scored on the rows supplied to export.
#[derive(Debug)]
pub struct Recovered {
    pub network: Network,
    pub error: Rational,
    pub policy: Export,
    /// Largest checked component of a coefficient, activation or score.
    pub max_bits: u64,
    /// Count of flips between active and inactive hidden units over all rows.
    pub changed_signs: usize,
    /// Largest absolute change from a numerical output on these rows.
    pub max_drift: f64,
}

struct Meter {
    peak: u64,
    limit: u64,
}
impl Meter {
    fn check(&mut self, x: &Rational) -> Result<()> {
        self.peak = self.peak.max(x.numer().bits()).max(x.denom().bits());
        if self.peak > self.limit {
            return Err(bad(format!(
                "export arithmetic requires {} bits, limit {}",
                self.peak, self.limit
            )));
        }
        Ok(())
    }
}

// For integer observations a layer applied to X/D has numerator W X + b D
// and denominator 2^bits D. Positive denominators preserve the ReLU test.
// A checked overflow abandons this row and restarts in arbitrary precision.
struct Fixed {
    weights: Vec<i128>,
    base: i128,
}
impl Fixed {
    fn pass(
        &self,
        x: &[Rational],
        widths: &[usize],
        s: &Scratch,
    ) -> Option<(Vec<Rational>, usize, u64)> {
        let mut a = x
            .iter()
            .map(|v| {
                if v.is_integer() {
                    i128::try_from(v.numer()).ok()
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let mut den = 1i128;
        let mut changed = 0;
        let mut peak = 0;
        let mut weights = &self.weights[..];
        for (l, size) in widths.windows(2).enumerate() {
            let (matrix, rest) = weights.split_at((size[0] + 1) * size[1]);
            weights = rest;
            let mut out = Vec::with_capacity(size[1]);
            for (j, w) in matrix.chunks_exact(size[0] + 1).enumerate() {
                let mut v = w[size[0]].checked_mul(den)?;
                for (x, b) in a.iter().zip(w) {
                    v = v.checked_add(x.checked_mul(*b)?)?;
                }
                peak = peak.max(128 - v.unsigned_abs().leading_zeros());
                if !rest.is_empty() {
                    changed += usize::from((v > 0) != (s.values[s.starts[l + 1] + j] > 0.));
                    v = v.max(0);
                }
                out.push(v);
            }
            den = den.checked_mul(self.base)?;
            a = out;
        }
        peak = peak.max(128 - den.leading_zeros());
        Some((
            a.into_iter()
                .map(|v| Rational::new(v.into(), den.into()))
                .collect(),
            changed,
            peak.into(),
        ))
    }
}

impl Checkpoint {
    /// Convert one numerical candidate and compute its exact squared loss.
    /// With refit, these observations also train the head. Never pass test rows.
    pub fn export(&self, rows: &[Case], policy: Export) -> Result<Recovered> {
        fits(self.from.len(), self.to.len(), rows)?;
        if policy.bits > 52 {
            return Err(bad(format!(
                "export precision {} exceeds 52 fractional bits",
                policy.bits
            )));
        }
        let cost = rows.len().saturating_mul(self.draft.weights.len());
        if cost > policy.max_products {
            return Err(bad(format!(
                "export needs {cost} parameter visits, limit {}",
                policy.max_products
            )));
        }
        let widths = &self.draft.widths;
        let last = widths.len() - 2;
        if policy.refit && widths[last] > policy.max_head {
            return Err(bad(format!(
                "export head width {}, limit {}",
                widths[last], policy.max_head
            )));
        }
        let mut meter = Meter {
            peak: 0,
            limit: policy.bit_limit,
        };
        let base = 1i128 << policy.bits;
        let mut layers = vec![];
        let mut fixed = Some(Vec::new());
        for l in 0..=last {
            let mut matrix = vec![];
            let mut bias = vec![];
            for j in 0..widths[l + 1] {
                let mut row = vec![];
                for w in &self.draft.weights[self.draft.unit(l, j)] {
                    let scaled = rat_float(*w).ok_or_else(|| bad("nonfinite export weight"))?
                        * BigInt::from(base);
                    let n = scaled.round().to_integer();
                    if let Some(v) = &mut fixed {
                        if let Ok(i) = i128::try_from(&n) {
                            v.push(i)
                        } else {
                            fixed = None;
                        }
                    }
                    let r = Rational::new(n, base.into());
                    meter.check(&r)?;
                    row.push(r);
                }
                bias.push(row.pop().expect("unit bias"));
                matrix.push(row);
            }
            layers.push((matrix, bias));
        }
        let fixed = fixed.map(|weights| Fixed { weights, base });
        let mut scratch = Scratch::new(widths);
        let mut changed_signs = 0;
        let mut max_drift = 0f64;
        let mut sum = rat_zero();
        let mut inputs = vec![];
        for (x, y) in rows {
            for v in x.iter().chain(y) {
                meter.check(v)?;
            }
            self.values(x, &mut scratch)?;
            let out = if let Some((out, count, bits)) = fixed
                .as_ref()
                .filter(|_| !policy.refit && policy.bit_limit >= 128)
                .and_then(|f| f.pass(x, widths, &scratch))
            {
                changed_signs += count;
                meter.peak = meter.peak.max(bits);
                out
            } else {
                let mut a = x.clone();
                for (l, layer) in layers.iter().take(last).enumerate() {
                    a = checked_layer(layer, &a, true, &mut meter)?;
                    for (j, v) in a.iter().enumerate() {
                        changed_signs += usize::from(
                            (*v > rat_zero()) != (scratch.values[scratch.starts[l + 1] + j] > 0.),
                        );
                    }
                }
                if policy.refit {
                    inputs.push(a);
                    continue;
                }
                checked_layer(&layers[last], &a, false, &mut meter)?
            };
            score(&out, y, &scratch, &mut max_drift, &mut sum, &mut meter)?;
        }
        if policy.refit {
            check_solve(&inputs, rows, policy.bit_limit)?;
            let (head, optimum) = best_last(&inputs, rows);
            for w in head.0.iter().flatten().chain(&head.1) {
                meter.check(w)?;
            }
            layers[last] = head;
            for (a, (x, y)) in inputs.iter().zip(rows) {
                self.values(x, &mut scratch)?;
                let out = checked_layer(&layers[last], a, false, &mut meter)?;
                score(&out, y, &scratch, &mut max_drift, &mut sum, &mut meter)?;
            }
            if sum != optimum * rat_int(rows.len() as i64) {
                return Err(bad("exact head score disagrees with normal equations"));
            }
        }
        let error = sum / rat_int(rows.len() as i64);
        meter.check(&error)?;
        let network = Network {
            from: self.from.clone(),
            to: self.to.clone(),
            layers,
        };
        Ok(Recovered {
            network,
            error,
            policy,
            max_bits: meter.peak,
            changed_signs,
            max_drift,
        })
    }
}
fn checked_layer(
    layer: &Layer,
    x: &[Rational],
    hidden: bool,
    meter: &mut Meter,
) -> Result<Vec<Rational>> {
    layer
        .0
        .iter()
        .zip(&layer.1)
        .map(|(w, b)| {
            let mut v = b.clone();
            for (a, k) in x.iter().zip(w) {
                let term = a * k;
                meter.check(&term)?;
                v += term;
                meter.check(&v)?;
            }
            Ok(if hidden { v.max(rat_zero()) } else { v })
        })
        .collect()
}
fn score(
    out: &[Rational],
    y: &[Rational],
    s: &Scratch,
    drift: &mut f64,
    sum: &mut Rational,
    meter: &mut Meter,
) -> Result<()> {
    let outputs = &s.values[s.values.len() - y.len()..];
    for ((v, t), n) in out.iter().zip(y).zip(outputs) {
        *drift = drift.max(finite((rat_f64(v) - n).abs())?);
        let r = v - t;
        meter.check(&r)?;
        *sum += &r * &r;
        meter.check(sum)?;
    }
    Ok(())
}

// Bound the size of the normal equations before entering the shared solver.
// Clearing denominators with D makes every augmented Gram entry at most
// N (D max(1, |x|, |y|))² in absolute value. Every pivot and reduced entry
// is a ratio of minors, including when the solver skips dependent columns.
// Bound a k-minor by k^k times the largest entry to the kth power. Allow
// extra space for products and differences during elimination.
fn check_solve(inputs: &[Vec<Rational>], rows: &[Case], limit: u64) -> Result<()> {
    use num_integer::Integer;
    let mut common = BigInt::from(1);
    let mut top = 1;
    for v in inputs
        .iter()
        .flatten()
        .chain(rows.iter().flat_map(|r| &r.1))
    {
        common = common.lcm(v.denom());
        if common.bits() > limit {
            return Err(bad(format!(
                "export head common denominator exceeds {limit} bits"
            )));
        }
        top = top.max(v.numer().bits());
    }
    let k = inputs[0].len() as u64 + 1;
    let gram = 2 * (common.bits() + top) + u64::from(rows.len().ilog2()) + 1;
    let bound = (gram + u64::from(k.ilog2()) + 1)
        .saturating_mul(k)
        .saturating_mul(4)
        .saturating_add(1);
    if bound > limit {
        return Err(bad(format!(
            "export head elimination bound {bound} bits, limit {limit}"
        )));
    }
    Ok(())
}
