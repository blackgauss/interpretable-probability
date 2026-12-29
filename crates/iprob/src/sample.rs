//! The sampling engine: seeded, multi-threaded, and honest about its error.
//!
//! It draws atoms i.i.d. from the measure with a seeded generator
//! (`rand_chacha::ChaCha8Rng`, inverse-CDF draws) across `rayon` threads and
//! estimates the same quantities the exact engine computes, reporting the
//! estimate **and its standard error** so a confidence interval can be formed.
//!
//! Determinism does not depend on the thread count: the sample is cut into a
//! fixed number of chunks determined by `n` alone, chunk `c` is drawn with
//! `seed` mixed with `c`, and the chunk results are combined in chunk order.
//! The same seed and the same `n` therefore give the same answer bit for bit.

use crate::{rat_f64, Measure, Rational, Result, Error};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

/// A chunk target: the sample is cut into `ceil(n / CHUNK_TARGET)` chunks,
/// capped, so that the chunking depends only on `n`.
const CHUNK_TARGET: u64 = 1 << 20;
const MAX_CHUNKS: u64 = 512;

/// The number of chunks the sample of `n` draws is cut into.
pub fn chunks_for(n: u64) -> usize {
    if n == 0 {
        return 1;
    }
    n.div_ceil(CHUNK_TARGET).clamp(1, MAX_CHUNKS) as usize
}

/// The `[lo, hi)` range of chunk `c` of a sample of `n` draws.
pub fn chunk_bounds(n: u64, chunks: usize, c: usize) -> (u64, u64) {
    let k = chunks as u64;
    let base = n / k;
    let rem = (n % k) as usize;
    let lo = base * c as u64 + (c.min(rem)) as u64;
    let hi = lo + base + if c < rem { 1 } else { 0 };
    (lo, hi)
}

/// The seed of chunk `c`: `seed` mixed with the chunk index, so that chunks are
/// independent streams and the whole thing is reproducible.
pub fn chunk_seed(seed: u64, c: usize) -> u64 {
    const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
    const MIX: u64 = 0x853C_49E6_748F_EA9B;
    seed.wrapping_mul(GOLDEN).wrapping_add((c as u64).wrapping_mul(MIX))
}

/// A running mean and sum of squared deviations (Welford), with the stable
/// pairwise combination of Chan, Golub and LeVeque.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleStats {
    /// The number of draws these statistics were taken over.
    pub count: u64,
    /// The mean of the drawn values, each scaled by the measure's total mass so
    /// that it estimates the exact engine's `Σ μᵢ fᵢ` rather than a normalised
    /// mean.
    pub mean: f64,
    /// The sum of squared deviations `Σ (x − mean)²` over the draws.
    pub m2: f64,
}

impl SampleStats {
    fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// One draw, online (Welford). Kept for the library's users; the chunked
    /// sampler accumulates sums instead, which is faster per draw.
    pub fn add(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (x - self.mean);
    }

    fn combine(&mut self, other: &SampleStats) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = *other;
            return;
        }
        let n = (self.count + other.count) as f64;
        let delta = other.mean - self.mean;
        self.mean += delta * other.count as f64 / n;
        self.m2 += other.m2 + delta * delta * self.count as f64 * other.count as f64 / n;
        self.count += other.count;
    }

    /// The variance of the estimate of the mean: `s² / n` with `s²` the sample
    /// variance. Zero when there is less than one observation.
    pub fn stderr(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        let var = self.m2 / (self.count as f64 - 1.0);
        (var / self.count as f64).max(0.0).sqrt()
    }

    /// The unbiased variance of the drawn values, `m2 / (count − 1)`; zero when
    /// there is a single draw or none.
    pub fn variance(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        self.m2 / (self.count as f64 - 1.0)
    }
}

/// A per-chunk accumulator: the sum and the sum of squares of the drawn values,
/// which is what a mean and a variance need. Accumulating these instead of a
/// Welford update removes a division from every draw, and the chunks are
/// combined with the stable Chan–Golub–LeVeque formula afterwards.
#[derive(Debug, Clone, Copy, Default)]
struct RawAccum {
    count: u64,
    sum: f64,
    sumsq: f64,
}

impl RawAccum {
    fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn add(&mut self, x: f64) {
        self.count += 1;
        self.sum += x;
        self.sumsq += x * x;
    }

    fn into_stats(self) -> SampleStats {
        if self.count == 0 {
            return SampleStats::new();
        }
        let n = self.count as f64;
        let mean = self.sum / n;
        let m2 = (self.sumsq - n * mean * mean).max(0.0);
        SampleStats {
            count: self.count,
            mean,
            m2,
        }
    }
}

/// An estimate: the value, its standard error, and how many draws it came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// The estimate, in the same units as the exact engine's answer.
    pub value: f64,
    /// Its standard error: the 95% interval is `value ± 1.96 · stderr`.
    pub stderr: f64,
    /// The number of draws it came from.
    pub n: u64,
}

impl Estimate {
    /// Build an estimate from its parts, without checking that they are
    /// consistent.
    pub fn new(value: f64, stderr: f64, n: u64) -> Self {
        Self { value, stderr, n }
    }

    /// The 95% interval `value ± 1.96 · stderr`.
    pub fn interval(&self) -> (f64, f64) {
        let z = 1.96;
        (self.value - z * self.stderr, self.value + z * self.stderr)
    }
}

/// `2^-53`: the divisor that turns a 53-bit integer into a uniform in `[0, 1)`.
const INV_2_POW_53: f64 = 1.0 / (1u64 << 53) as f64;

/// A uniform draw in `[0, 1)` from a ChaCha8 stream, as an f64.
#[inline]
pub fn unit(rng: &mut ChaCha8Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 * INV_2_POW_53
}

/// The inverse-CDF pick of an atom.
#[inline]
pub fn pick(cdf: &[f64], u: f64) -> usize {
    let j = cdf.partition_point(|&c| c <= u);
    if j >= cdf.len() {
        cdf.len() - 1
    } else {
        j
    }
}

/// The float sibling of [`pick_bits`], for a caller that already holds a uniform in
/// `[0, 1)`. The sampling engine's own loops use the integer thresholds, which make
/// the same draws without converting; see the measurement in [`pick_bits`]'s
/// comment. On a space of a few dozen atoms or fewer this scans the cumulative
/// distribution rather than branching through a binary search, which is the
/// cheaper of the two there.
#[inline]
pub fn pick_linear(cdf: &[f64], u: f64) -> usize {
    if cdf.len() <= 32 {
        let mut j = 0usize;
        for (k, &c) in cdf.iter().enumerate() {
            j += (c <= u) as usize;
            let _ = k;
        }
        return j.min(cdf.len() - 1);
    }
    pick(cdf, u)
}

/// The inverse-CDF thresholds as integers, in units of 2⁻⁵³. For an integer
/// `u < 2^53` and a cumulative probability `c`, the test `c <= u/2^53` is
/// equivalent to `ceil(c·2^53) <= u` because `u` is an integer, and `c·2^53` is
/// exact in `f64` (a power-of-two scale). So a draw can be made with integer
/// comparisons alone, and it makes exactly the draws the float test makes.
fn thresholds(cdf: &[f64]) -> Vec<u64> {
    const SCALE: f64 = (1u64 << 53) as f64;
    cdf.iter().map(|c| (c * SCALE).ceil() as u64).collect()
}

/// The atom a uniform integer `u < 2^53` falls into: a branchless count of the
/// thresholds at or below `u` for a small space, a search for a large one. This
/// is the scan `pick_bucketed` starts from rather than replaces — the sampling
/// engine's loops use the bucketed form, and the `bucketed_is_exact` test checks
/// the two against each other. Both names are private to this module, so they are
/// code spans rather than links.
///
/// The count is written as a loop over a slice so that the vectoriser can take
/// it: four or eight comparisons at a time, with a horizontal reduction, beats
/// both a hand-unrolled chain of dependent adds and a binary search with an
/// unpredictable branch. Measured at 2·10^8 draws on a 20-thread Xeon E5-2660 v3: this
/// loop 1.13·10^9 draws/s, a four-accumulator version 7.6·10^8, a binary search
/// 8.9·10^8.
#[inline]
pub fn pick_bits(t: &[u64], u: u64) -> usize {
    if t.len() <= 32 {
        let mut j = 0usize;
        for &c in t {
            j += (c <= u) as usize;
        }
        return j.min(t.len() - 1);
    }
    t.partition_point(|&c| c <= u).min(t.len() - 1)
}

/// The number of bits of the uniform that index [`bucket_table`]: 2^14 entries of
/// one byte each, 16KB in all — which fits inside the L1d cache (32KB per core on
/// a Xeon E5-2660 v3) rather than walking memory. A cache *line* is 64
/// bytes; the point of the size is the cache, not the line.
const BUCKET_BITS: u32 = 14;

/// The largest space a one-byte table index can name. Beyond it `bucket_table`
/// returns an empty table and `pick_bucketed` falls back to the scan, which makes
/// the same draws and is exact for any number of atoms.
///
/// The alternative — two-byte entries, which would carry 65535 atoms — was
/// measured rather than assumed, twice. In the sampling engine's own loop, three
/// alternating rounds put the byte table's median at 1,792 M/s against 1,639 for a
/// two-byte table: the ranges overlap (1,687–1,939 against 1,617–1,743) and two of
/// the three rounds favour the byte table, so an earlier claim that the two-byte
/// table was "5% slower", derived from the midpoints of those overlapping ranges,
/// was too strong. In an isolated measurement of the pick alone, in one process
/// over the same draws, the two came within 0.5% in one run (medians of rounds 2
/// to 4, 2,169 against 2,159 M/s) and within 1.5% the other way in another (2,110
/// against 2,143), with the first two rounds — before the caches settle — favouring
/// the two-byte table both times. [`table_width::paired_u8_against_u16`] is that
/// measurement, and it asserts what a single run supports: that the two tables name
/// the same atom for every draw of the uniform, and that their steady-state medians
/// are within a factor of two. So in the pick alone the two forms are within a
/// couple of percent of each other once the caches settle, and the byte table's
/// advantage appears in the engine's own loop, where a 32KB table has to share the
/// cache with the thresholds, the RNG state and three floating-point accumulations.
/// Neither measurement says the byte table is never slower; they say the two are
/// close enough that the choice between them is about capability, not speed.
///
/// Hence the two forms are chosen by atom count: 16KB of one-byte entries fits the
/// L1d with room to spare, while 32KB would fill it.
const MAX_BUCKETED_ATOMS: usize = 256;

/// Name the atom at the *left edge* of every bucket of the uniform's top
/// [`BUCKET_BITS`] bits. The count of thresholds at or below a draw can then
/// start at that atom instead of at zero, which is exact: every threshold before
/// the bucket's atom is at or below the bucket's left edge, hence at or below the
/// draw itself, so the count only has to run from there upwards. Nothing is
/// approximated — a bucket that straddles an atom boundary simply runs the
/// comparison loop a step further, and `bucketed_is_exact` checks a million
/// draws against the scan from zero.
fn bucket_table(t: &[u64]) -> Vec<u8> {
    if t.len() > MAX_BUCKETED_ATOMS {
        return Vec::new();
    }
    let step = 1u64 << (53 - BUCKET_BITS);
    (0..(1u32 << BUCKET_BITS))
        .map(|b| {
            let u = (b as u64) * step;
            let mut j = 0usize;
            for &c in t {
                j += (c <= u) as usize;
            }
            j.min(t.len() - 1) as u8
        })
        .collect()
}

/// The atom a uniform integer `u < 2^53` falls into, starting the count from the
/// bucket's atom rather than from zero. Exact, and one comparison in the common
/// case where the atom is wider than a bucket.
#[inline]
fn pick_bucketed(t: &[u64], tab: &[u8], u: u64) -> usize {
    if tab.is_empty() {
        // a space too large for a one-byte index: the scan, which makes the same
        // draws and is exact for any number of atoms
        return pick_bits(t, u);
    }
    let mut j = tab[(u >> (53 - BUCKET_BITS)) as usize] as usize;
    while j < t.len() && t[j] <= u {
        j += 1;
    }
    j.min(t.len() - 1)
}

/// Counts of the values a function takes on i.i.d. draws from `mu`: the
/// sampled distribution of a discrete random variable.
#[derive(Debug, Clone, Default)]
pub struct Frequency {
    /// The values seen, in increasing order.
    pub keys: Vec<usize>,
    /// How often each was seen.
    pub counts: Vec<u64>,
    /// The number of draws.
    pub total: u64,
    /// The total mass of the measure: the frequencies are scaled by it, so that
    /// they estimate the exact engine's masses `Σ_{f=k} μᵢ` and not the
    /// normalised probabilities.
    pub scale: f64,
}

impl Frequency {
    /// The empirical distribution, scaled by the total mass.
    pub fn freq(&self) -> Vec<f64> {
        let t = self.total.max(1) as f64;
        self.counts
            .iter()
            .map(|c| *c as f64 / t * self.scale)
            .collect()
    }

    /// The standard error of each empirical mass. The estimator is
    /// `scale · count/total`, a Bernoulli mean scaled by `scale`, whose standard
    /// error is `sqrt(p (scale − p) / t)` with `p` the *scaled* mass: the scaling
    /// is already inside `p`, so multiplying by `scale` again would overstate the
    /// interval by that factor whenever the measure does not have total mass 1.
    pub fn stderr(&self) -> Vec<f64> {
        let t = self.total.max(1) as f64;
        self.freq()
            .iter()
            .map(|p| ((p * (self.scale - p)) / t).max(0.0).sqrt())
            .collect()
    }

    /// The empirical distribution and its standard errors padded with zeros to a
    /// fixed length. The exact engine's pushforward has `max(f) + 1` entries and
    /// its stopping-time law `max(τ) + 1`, including the zeros for values that
    /// were never drawn; a sampled answer of the same shape is comparable to it
    /// entry by entry, where a vector built only from the observed keys is not.
    pub fn dense(&self, len: usize) -> (Vec<f64>, Vec<f64>) {
        let f = self.freq();
        let e = self.stderr();
        let mut out_f = vec![0.0f64; len];
        let mut out_e = vec![0.0f64; len];
        for (i, &k) in self.keys.iter().enumerate() {
            if k < len {
                out_f[k] = f[i];
                out_e[k] = e[i];
            }
        }
        (out_f, out_e)
    }

    /// The mean of the values themselves, `Σ k·count_k / total`, unscaled.
    pub fn mean_unscaled(&self) -> f64 {
        let t = self.total.max(1) as f64;
        self.keys
            .iter()
            .zip(self.counts.iter())
            .map(|(k, c)| *k as f64 * *c as f64)
            .sum::<f64>()
            / t
    }

    /// The sampled mean of the values, scaled by the total mass: the estimate of
    /// the exact engine's `Σ_i μ_i k_i`.
    pub fn mean(&self) -> f64 {
        self.mean_unscaled() * self.scale
    }

    /// The standard error of that mean. The variance is taken around the mean of
    /// the *values*, which is what the draws are of; the scaling then multiplies
    /// the whole standard error, and only the whole of it.
    pub fn mean_stderr(&self) -> f64 {
        if self.total < 2 || self.scale == 0.0 {
            return 0.0;
        }
        let t = self.total as f64;
        let m = self.mean_unscaled();
        let var = self
            .keys
            .iter()
            .zip(self.counts.iter())
            .map(|(k, c)| *c as f64 * ((*k as f64 - m) * (*k as f64 - m)))
            .sum::<f64>()
            / (t - 1.0);
        self.scale * (var / t).max(0.0).sqrt()
    }
}

/// Count the values of `g` over `n` i.i.d. draws from `mu`.
pub fn sample_frequency<F>(mu: &Measure, n: u64, seed: u64, g: F) -> Frequency
where
    F: Fn(usize) -> usize + Sync + Send,
{
    let chunks = chunks_for(n);
    let cdf = mu.cdf();
    if cdf.is_empty() {
        return Frequency::default();
    }
    let thr = thresholds(&cdf);
    let tab = bucket_table(&thr);
    let parts: Vec<std::collections::BTreeMap<usize, u64>> = (0..chunks)
        .into_par_iter()
        .map(move |c| {
            let (lo, hi) = chunk_bounds(n, chunks, c);
            let mut rng = ChaCha8Rng::seed_from_u64(chunk_seed(seed, c));
            let mut counts: std::collections::BTreeMap<usize, u64> = Default::default();
            for _ in lo..hi {
                let i = pick_bucketed(&thr, &tab, rng.next_u64() >> 11);
                *counts.entry(g(i)).or_insert(0) += 1;
            }
            counts
        })
        .collect();
    let mut total: std::collections::BTreeMap<usize, u64> = Default::default();
    for p in parts {
        for (k, v) in p {
            *total.entry(k).or_insert(0) += v;
        }
    }
    let sum: u64 = total.values().sum();
    Frequency {
        keys: total.keys().copied().collect(),
        counts: total.values().copied().collect(),
        total: sum,
        scale: mu.total_mass(),
    }
}

/// Draw `n` atoms i.i.d. from `mu` with the seeded generator, applying `f` to
/// each drawn index, and return the running mean and sum of squares.
///
/// `f` must be `Sync`; it is called once per draw on whichever thread owns the
/// chunk. The secondary uniform of a draw is passed as the second argument when
/// you use [`sample_draws`].
pub fn sample_stats<F>(mu: &Measure, n: u64, seed: u64, f: F) -> SampleStats
where
    F: Fn(usize) -> f64 + Sync + Send,
{
    // Its own loop rather than `sample_draws` with the uniform ignored: the
    // sampled case kinds never look at the second uniform, and dropping it
    // removes a `u64 → f64` conversion and a multiplication from every one of
    // the 10^8 draws. The draws themselves are the same ones `sample_draws`
    // would make, because the integer threshold test is equivalent to the float
    // one (see `thresholds`).
    let chunks = chunks_for(n);
    let cdf = mu.cdf();
    if cdf.is_empty() {
        return SampleStats::new();
    }
    // The exact engine reports `Σ μᵢ fᵢ`, which is the total mass times the mean
    // under the normalised measure; scale every draw by it, so that the estimate
    // and its standard error both estimate the exact engine's quantity.
    let scale = mu.total_mass();
    let thr = thresholds(&cdf);
    let tab = bucket_table(&thr);
    let parts: Vec<SampleStats> = (0..chunks)
        .into_par_iter()
        .map(move |c| {
            let (lo, hi) = chunk_bounds(n, chunks, c);
            let mut rng = ChaCha8Rng::seed_from_u64(chunk_seed(seed, c));
            let mut acc = RawAccum::new();
            for _ in lo..hi {
                let u = rng.next_u64() >> 11;
                let i = pick_bucketed(&thr, &tab, u);
                acc.add(f(i) * scale);
            }
            acc.into_stats()
        })
        .collect();
    let mut total = SampleStats::new();
    for p in &parts {
        total.combine(p);
    }
    total
}

/// As [`sample_stats`], but the closure also sees a fresh uniform draw in
/// `[0, 1)` — for kernels and other two-stage draws.
pub fn sample_draws<F>(mu: &Measure, n: u64, seed: u64, f: F) -> SampleStats
where
    F: Fn(usize, f64) -> f64 + Sync + Send,
{
    let chunks = chunks_for(n);
    let cdf = mu.cdf();
    if cdf.is_empty() {
        return SampleStats::new();
    }
    // The exact engine reports `Σ μᵢ fᵢ`, which is the total mass times the mean
    // under the normalised measure; scale every draw by it, so that the estimate
    // and its standard error both estimate the exact engine's quantity.
    let scale = mu.total_mass();
    let thr = thresholds(&cdf);
    let tab = bucket_table(&thr);
    let parts: Vec<SampleStats> = (0..chunks)
        .into_par_iter()
        .map(move |c| {
            let (lo, hi) = chunk_bounds(n, chunks, c);
            let mut rng = ChaCha8Rng::seed_from_u64(chunk_seed(seed, c));
            let mut acc = RawAccum::new();
            for _ in lo..hi {
                // The same uniform `unit` would produce, drawn once and used for
                // both the atom and the closure's second stage.
                let bits = rng.next_u64() >> 11;
                let i = pick_bucketed(&thr, &tab, bits);
                acc.add(f(i, bits as f64 * INV_2_POW_53) * scale);
            }
            acc.into_stats()
        })
        .collect();
    let mut total = SampleStats::new();
    for p in &parts {
        total.combine(p);
    }
    total
}

/// The sampled estimate of `E[f(X)]` for `X ~ mu`: the mean of `f` over `n`
/// i.i.d. draws, with its standard error. `f` is given as floats, converted once
/// rather than once per draw.
pub fn sample_estimate_f64(mu: &Measure, f: &[f64], n: u64, seed: u64) -> Estimate {
    let stats = sample_stats(mu, n, seed, |i| f[i]);
    Estimate::new(stats.mean, stats.stderr(), stats.count)
}

/// The same, from a vector of rationals.
pub fn sample_estimate(mu: &Measure, f: &[Rational], n: u64, seed: u64) -> Estimate {
    let values: Vec<f64> = f.iter().map(crate::rat_f64).collect();
    sample_estimate_f64(mu, &values, n, seed)
}

/// The sampled estimate of `P(event)`.
pub fn sample_mass(mu: &Measure, event: &[usize], n: u64, seed: u64) -> Result<Estimate> {
    for &i in event {
        if i >= mu.n() {
            return Err(Error::IndexOutOfBounds(i));
        }
    }
    let ind = mu.indicator(event);
    Ok(sample_estimate(mu, &ind, n, seed))
}

/// Per-variable running means and co-moments: what the `moments` case kind
/// needs when the sampling engine answers it.
#[derive(Debug, Clone)]
pub struct VectorStats {
    /// The number of draws these statistics were taken over.
    pub count: u64,
    /// The mean of each coordinate over the draws, scaled as in
    /// [`SampleStats::mean`].
    pub means: Vec<f64>,
    /// The matrix `Σ (x − mean)(x − mean)ᵀ` over the draws in this chunk.
    pub comom: Vec<Vec<f64>>,
}

impl VectorStats {
    fn new(k: usize) -> Self {
        Self {
            count: 0,
            means: vec![0.0; k],
            comom: vec![vec![0.0; k]; k],
        }
    }

    /// One draw, online (vector Welford).
    fn push(&mut self, x: &[f64]) {
        self.count += 1;
        let n = self.count as f64;
        let mut delta = vec![0.0; x.len()];
        for a in 0..x.len() {
            delta[a] = x[a] - self.means[a];
            self.means[a] += delta[a] / n;
        }
        for a in 0..x.len() {
            let dx = x[a] - self.means[a];
            // the whole row gets the same increment, so iterate the row rather
            // than index it twice (clippy: the loop variable is only used to index)
            for slot in &mut self.comom[a] {
                *slot += delta[a] * dx;
            }
        }
    }

    /// Merge two chunks (Chan, Golub, LeVeque).
    fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let n = (self.count + other.count) as f64;
        let delta: Vec<f64> = (0..self.means.len())
            .map(|a| other.means[a] - self.means[a])
            .collect();
        for a in 0..self.means.len() {
            self.means[a] += delta[a] * other.count as f64 / n;
        }
        let w = self.count as f64 * other.count as f64 / n;
        for a in 0..self.means.len() {
            for b in 0..self.means.len() {
                self.comom[a][b] += other.comom[a][b] + w * delta[a] * delta[b];
            }
        }
        self.count += other.count;
    }

    /// The estimate of the exact engine's covariance `Σ_i w_i (x − m)(y − m)`,
    /// with the raw weights and the raw means — the quantity `moments` answers
    /// exactly. The draws are scaled by the total mass `W`, so a scaled value has
    /// mean `m` exactly; centring the scaled values at `W·m` rather than at their
    /// own mean and dividing by `W` recovers the raw quantity:
    ///
    /// ```text
    /// Σ w (x−m)(y−m) = W·E_draw[(x − m)(y − m)]
    ///                  = (1/W)·E_draw[(v − W v̄)(w − W w̄)],   v = W x.
    /// ```
    ///
    /// Expanding the second form in terms of the accumulated comoments gives the
    /// formula below. With `W = 1` it is the ordinary covariance.
    pub fn raw_covariance(&self, scale: f64) -> Vec<Vec<f64>> {
        let k = self.means.len();
        if self.count == 0 || scale == 0.0 {
            return vec![vec![0.0; k]; k];
        }
        let t = self.count as f64;
        let shift = (1.0 - scale) * (1.0 - scale);
        (0..k)
            .map(|a| {
                (0..k)
                    .map(|b| {
                        (self.comom[a][b] / t + shift * self.means[a] * self.means[b]) / scale
                    })
                    .collect()
            })
            .collect()
    }

    /// The sample covariance matrix (unbiased), of the scaled values.
    pub fn covariance(&self) -> Vec<Vec<f64>> {
        let k = self.means.len();
        if self.count < 2 {
            return vec![vec![0.0; k]; k];
        }
        let d = (self.count as f64 - 1.0).max(1.0);
        self.comom
            .iter()
            .map(|row| row.iter().map(|x| x / d).collect())
            .collect()
    }

    /// The standard error of each mean.
    pub fn stderr(&self) -> Vec<f64> {
        let k = self.means.len();
        if self.count < 2 {
            return vec![0.0; k];
        }
        let d = self.count as f64;
        (0..k)
            .map(|a| ((self.comom[a][a] / (d - 1.0)) / d).max(0.0).sqrt())
            .collect()
    }
}

/// The sampled means and covariance of a vector of random variables.
pub fn sample_vector_stats(
    mu: &Measure,
    xs: &[Vec<Rational>],
    n: u64,
    seed: u64,
) -> VectorStats {
    let k = xs.len();
    let chunks = chunks_for(n);
    let cdf = mu.cdf();
    let scale = mu.total_mass();
    let values: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| x.iter().map(|v| rat_f64(v) * scale).collect())
        .collect();
    let thr = thresholds(&cdf);
    let tab = bucket_table(&thr);
    let parts: Vec<VectorStats> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let (lo, hi) = chunk_bounds(n, chunks, c);
            let mut rng = ChaCha8Rng::seed_from_u64(chunk_seed(seed, c));
            let mut acc = VectorStats::new(k);
            for _ in lo..hi {
                let i = pick_bucketed(&thr, &tab, rng.next_u64() >> 11);
                let row: Vec<f64> = (0..k).map(|a| values[a][i]).collect();
                acc.push(&row);
            }
            acc
        })
        .collect();
    let mut total = VectorStats::new(k);
    for p in &parts {
        total.merge(p);
    }
    total
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::Measure;
    use num_rational::BigRational;
    use std::str::FromStr;
    use std::time::Instant;

    fn r(s: &str) -> BigRational {
        BigRational::from_str(s).unwrap()
    }

    #[test]
    fn rng_only() {
        use rayon::prelude::*;
        let t = Instant::now();
        let parts: Vec<u64> = (0..96)
            .into_par_iter()
            .map(|c| {
                let mut rng = ChaCha8Rng::seed_from_u64(c as u64);
                let mut acc = 0u64;
                for _ in 0..2_000_000 {
                    acc ^= rng.next_u64();
                }
                acc
            })
            .collect();
        let dt = t.elapsed().as_secs_f64();
        println!("rng only: {} draws in {:.3}s = {:.1}M/s", parts.len() * 2_000_000, dt, (parts.len() * 2_000_000) as f64 / dt / 1e6);
    }

    /// Not part of the ordinary tests: the floor below was measured on a 20-thread
    /// workstation, and a slower machine is not a bug. `cargo bench` reports the
    /// rate instead; run this one with `--ignored`.
    #[test]
    #[ignore = "a speed floor for one particular machine"]
    fn throughput() {
        let mu = Measure::from_weights_unchecked(
            (0..8).map(|i| r(&format!("{i}/100"))).collect::<Vec<_>>(),
        );
        let f = [0.0f64; 8];
        // The draw count is scaled by the profile: 2·10⁸ draws take 18.3 s in a
        // debug build against 0.11 s in a release one, and what the test measures
        // is a *rate*, which a smaller batch measures just as well. Without this,
        // `cargo test` spent 43 s of its 44 on one assertion.
        let draws = if cfg!(debug_assertions) { 20_000_000 } else { 200_000_000 };
        let t = Instant::now();
        let st = sample_stats(&mu, draws, 7, |i| f[i]);
        let dt = t.elapsed().as_secs_f64();
        let rate = st.count as f64 / dt;
        println!(
            "{} draws in {:.3}s = {:.1}M/s, mean {}",
            st.count,
            dt,
            rate / 1e6,
            st.mean
        );
        // A floor, not a target: about a quarter of what a 20-thread workstation
        // reached, to catch a large regression without failing on a busy machine. A
        // debug build is far slower, so it has a floor of its own.
        let (floor, profile, shown) = if cfg!(debug_assertions) {
            (2e6, "debug", "2·10⁶")
        } else {
            (5e8, "release", "5·10⁸")
        };
        assert!(
            rate > floor,
            "{} draws in {:.3}s = {:.1}M/s, under the {shown} floor of the {profile} build",
            st.count,
            dt,
            rate / 1e6
        );
    }

    #[test]
    fn reproducibility() {
        let mu = Measure::from_weights_unchecked(vec![r("1/2"), r("1/4"), r("1/4")]);
        let f = vec![1.0f64, 2.0, 3.0];
        let a = sample_estimate_f64(&mu, &f, 1_000_000, 42);
        let b = sample_estimate_f64(&mu, &f, 1_000_000, 42);
        assert_eq!(a.value, b.value);
        assert_eq!(a.stderr, b.stderr);
        // E[f] = 1/2 + 1/2 + 3/4 = 1.75
        let (lo, hi) = a.interval();
        assert!(lo < 1.75 && 1.75 < hi, "{a:?}");
    }
}

#[cfg(test)]
mod scaling_tests {
    use super::*;
    use crate::Measure;
    use num_rational::BigRational;
    use std::str::FromStr;

    fn r(s: &str) -> BigRational {
        BigRational::from_str(s).unwrap()
    }

    /// The reviewer's example: measure [1,1,1], X = [0,1,2]. The exact engine
    /// answers Σ w (x − m)² = 9 + 4 + 1 = 14 with the raw weights; the scaled
    /// draws have mean 3 and covariance 6, so the estimator has to centre at
    /// W·m and divide by W to recover 14.
    #[test]
    fn raw_covariance_recovers_the_exact_quantity() {
        let mu = Measure::from_weights_unchecked(vec![r("1"), r("1"), r("1")]);
        let xs = vec![vec![r("0"), r("1"), r("2")]];
        let exact = crate::moments(&mu, &xs).unwrap();
        assert_eq!(exact.0, vec![r("3")]);
        assert_eq!(exact.1, vec![vec![r("14")]]);

        let stats = sample_vector_stats(&mu, &xs, 200_000, 11);
        assert!(
            (stats.means[0] - 3.0).abs() < 0.05,
            "the scaled mean estimates the raw mean: {}",
            stats.means[0]
        );
        let raw = stats.raw_covariance(3.0);
        assert!(
            (raw[0][0] - 14.0).abs() < 0.5,
            "raw covariance {} should estimate 14",
            raw[0][0]
        );
        // the covariance of the scaled draws is a different quantity, 9·Var(X) = 6
        assert!(
            (stats.covariance()[0][0] - 6.0).abs() < 0.5,
            "scaled covariance {}",
            stats.covariance()[0][0]
        );
        // with a measure of total mass 1 the raw quantity is the ordinary
        // covariance, E[X²] − E[X]² = 5/3 − 1 = 2/3
        let mu1 = Measure::new(&[r("1/3"), r("1/3"), r("1/3")]).unwrap();
        let stats1 = sample_vector_stats(&mu1, &xs, 200_000, 11);
        assert!(
            (stats1.raw_covariance(1.0)[0][0] - 2.0 / 3.0).abs() < 0.05,
            "{}",
            stats1.raw_covariance(1.0)[0][0]
        );
    }

    /// The standard error of a scaled empirical mass. The estimator is
    /// `scale · count/total`, so its standard error is `sqrt(p (scale − p) / t)`
    /// with `p` the scaled mass — not that quantity times `scale` again.
    #[test]
    fn frequency_stderr_is_not_scaled_twice() {
        let mu = Measure::from_weights_unchecked(vec![r("1"), r("1")]);
        let f = [0usize, 1];
        let freq = sample_frequency(&mu, 1_000_000, 3, |i| f[i]);
        let p = freq.freq();
        let e = freq.stderr();
        // the exact masses are Σ μ = 1 on each value
        assert!((p[0] - 1.0).abs() < 0.01 && (p[1] - 1.0).abs() < 0.01, "{p:?}");
        // the standard error of a Bernoulli mean of 1/2 scaled by 2 is 2·0.5/√t
        assert!(
            (e[0] - 0.001).abs() < 0.0004,
            "stderr {} should be near 1/√10⁶ = 0.001, not 0.002",
            e[0]
        );
    }

    /// The same for the mean of a vector of values: the variance is taken around
    /// the mean of the values, and the scaling multiplies the standard error once.
    #[test]
    fn frequency_mean_stderr_matches_the_scaled_mean() {
        let mu = Measure::from_weights_unchecked(vec![r("1"), r("1")]);
        let f = [0usize, 1];
        let freq = sample_frequency(&mu, 1_000_000, 3, |i| f[i]);
        // E[f] = Σ μ f = 1, and the sampled estimate is 1 too
        assert!((freq.mean() - 1.0).abs() < 0.01, "{}", freq.mean());
        // Var(f) = 1/4 under the draws, so SE(mean) = 2·(1/2)/√t = 0.001
        assert!(
            (freq.mean_stderr() - 0.001).abs() < 0.0004,
            "mean_stderr {} should be near 0.001",
            freq.mean_stderr()
        );
    }

    /// A sampled pushforward has the shape of the exact one: `max(f) + 1`
    /// entries, zeros for values that were never drawn.
    #[test]
    fn dense_fills_the_unobserved_values() {
        let mu = Measure::from_weights_unchecked(vec![r("1/2"), r("1/2")]);
        let f = vec![0usize, 2];
        let freq = sample_frequency(&mu, 100_000, 5, |i| f[i]);
        assert_eq!(freq.keys, vec![0, 2], "only the observed keys");
        let (p, e) = freq.dense(3);
        assert_eq!(p.len(), 3);
        assert_eq!(p[1], 0.0, "the unobserved value 1 is a zero");
        assert_eq!(e[1], 0.0);
        // the exact pushforward has the same shape
        let exact = crate::pushforward(&mu, &f);
        assert_eq!(exact.len(), 3);
        assert_eq!(exact[1], crate::rat_zero());
        assert!((p[0] - crate::rat_f64(&exact[0])).abs() < 0.01);
        assert!((p[2] - crate::rat_f64(&exact[2])).abs() < 0.01);
    }
}

#[cfg(test)]
mod bucket_check {
    use super::*;

    /// The bucketed pick makes exactly the draws the scan from zero makes, on a
    /// space of 9 atoms and on spaces larger
    /// than a one-byte index can name, where `bucket_table` returns nothing and
    /// `pick_bucketed` scans. The large cases are the ones a truncated `u8`
    /// would get wrong: 257 and 300 atoms, checked at the extremes of the uniform
    /// including the last bucket.
    #[test]
    fn bucketed_is_exact() {
        for n in [9usize, 16, 256, 257, 300] {
            let mu = Measure::from_weights_unchecked(
                (0..n)
                    .map(|i| Rational::from_float((i as f64 + 0.5) / (n as f64)).unwrap())
                    .collect::<Vec<_>>(),
            );
            let t = thresholds(&mu.cdf());
            let tab = bucket_table(&t);
            assert_eq!(
                tab.is_empty(),
                n > MAX_BUCKETED_ATOMS,
                "{n} atoms: the table is {} entries",
                tab.len()
            );
            let mut bad = 0usize;
            let mut first = None;
            for b in 0..(1u64 << 18) {
                let u = b.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11;
                let a = pick_bits(&t, u);
                let c = pick_bucketed(&t, &tab, u);
                if a != c {
                    bad += 1;
                    if first.is_none() {
                        first = Some((u, a, c));
                    }
                }
            }
            // the extremes a truncated index would have been worst at: the first
            // draw of the last bucket, its middle, and the largest draw there is
            let last =
                ((1u64 << BUCKET_BITS) - 1) * (1u64 << (53 - BUCKET_BITS));
            for u in [
                last,
                last + (1u64 << (53 - BUCKET_BITS)) / 2,
                (1u64 << 53) - 1,
            ] {
                assert_eq!(
                    pick_bits(&t, u),
                    pick_bucketed(&t, &tab, u),
                    "{n} atoms, u = {u}"
                );
            }
            assert_eq!(bad, 0, "{n} atoms: {first:?}");
        }
    }
}

/// The paired measurement behind [`MAX_BUCKETED_ATOMS`]'s comment: the same draws,
/// in one process, through a byte-indexed table and through a two-byte one, in
/// alternating rounds so neither form keeps the caches to itself. It asserts
/// nothing — it is a benchmark, like [`throughput`] — and prints both rates so the
/// comparison can be re-run rather than taken on trust.
#[cfg(test)]
mod table_width {
    use super::*;
    use std::time::Instant;

    fn tab_u16(t: &[u64]) -> Vec<u16> {
        let step = 1u64 << (53 - BUCKET_BITS);
        (0..(1u32 << BUCKET_BITS))
            .map(|b| {
                let u = (b as u64) * step;
                let mut j = 0usize;
                for &c in t {
                    j += (c <= u) as usize;
                }
                j.min(t.len() - 1) as u16
            })
            .collect()
    }

    #[inline]
    fn pick_u16(t: &[u64], tab: &[u16], u: u64) -> usize {
        let mut j = tab[(u >> (53 - BUCKET_BITS)) as usize] as usize;
        while j < t.len() && t[j] <= u {
            j += 1;
        }
        j.min(t.len() - 1)
    }

    #[test]
    fn paired_u8_against_u16() {
        let mu = Measure::from_weights_unchecked(
            (0..16)
                .map(|i| Rational::from_float((i as f64 + 0.5) / 16.0).unwrap())
                .collect::<Vec<_>>(),
        );
        let thr = thresholds(&mu.cdf());
        let t8 = bucket_table(&thr);
        let t16 = tab_u16(&thr);
        // The invariant the two forms must share: the same atom for the same draw.
        // The strided sweep below covers every 2^33-th draw of the uniform, which
        // includes the first draw of the last bucket — that bucket's left edge is a
        // multiple of 2^33 — but not the bucket's middle nor the largest draw there
        // is, so those three are asserted separately rather than left to the sweep.
        let shift = 53 - BUCKET_BITS;
        let edge = ((1u64 << BUCKET_BITS) - 1) << shift; // the last bucket's first draw
        for u in (0..(1u64 << 20)).map(|u| u << 33) {
            assert_eq!(
                pick_bucketed(&thr, &t8, u),
                pick_u16(&thr, &t16, u),
                "the two table widths disagree at draw {u}"
            );
        }
        for u in [edge, edge + (1u64 << (shift - 1)), (1u64 << 53) - 1] {
            assert_eq!(
                pick_bucketed(&thr, &t8, u),
                pick_u16(&thr, &t16, u),
                "the two table widths disagree at draw {u}"
            );
        }
        // then the rates, in alternating rounds so that neither form keeps the
        // caches to itself
        //
        // Scaled by the profile: what is asserted below is a *ratio* between the
        // two table widths, and both forms slow down together, so a tenth of the
        // draws measures the same thing. At 10⁸ the debug build spent 30 s of the
        // crate's 38 s debug suite on this one test.
        let n = if cfg!(debug_assertions) { 10_000_000u64 } else { 100_000_000u64 };
        let chunks = 96usize;
        let per = n / chunks as u64;
        let mut rates = [Vec::new(), Vec::new()];
        for round in 0..5 {
            for wide in [false, true] {
                let start = Instant::now();
                let total: u64 = (0..chunks)
                    .into_par_iter()
                    .map(|c| {
                        let mut rng = ChaCha8Rng::seed_from_u64(chunk_seed(7, c));
                        let mut acc = 0u64;
                        for _ in 0..per {
                            let u = rng.next_u64() >> 11;
                            let i = if wide {
                                pick_u16(&thr, &t16, u)
                            } else {
                                pick_bucketed(&thr, &t8, u)
                            };
                            acc = acc.wrapping_add(i as u64);
                        }
                        acc
                    })
                    .sum();
                let dt = start.elapsed().as_secs_f64();
                let rate = n as f64 / dt / 1e6;
                rates[wide as usize].push(rate);
                println!(
                    "round {round} {} {:8.1}M/s (total {total})",
                    if wide { "u16" } else { "u8 " },
                    rate
                );
            }
        }
        // The medians of the last three rounds, once the caches have settled, are
        // what [`MAX_BUCKETED_ATOMS`]'s comment quotes. They are asserted here so
        // that the claim is captured by `cargo test` rather than by an interactive
        // run nobody kept: the two forms are within a factor of two, which is the
        // whole of what the measurement supports on any given machine.
        let median = |v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            s[s.len() / 2]
        };
        let m8 = median(&rates[0][2..]);
        let m16 = median(&rates[1][2..]);
        println!("steady-state medians: u8 {m8:.1}M/s, u16 {m16:.1}M/s");
        assert!(
            m16 > m8 / 2.0 && m16 < m8 * 2.0,
            "the two forms are within a factor of two: {m8} against {m16} M/s"
        );
    }
}
