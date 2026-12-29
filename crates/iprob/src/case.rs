//! The case dispatch: one JSON case in, one JSON answer out.
//!
//! This is the whole of what `iprob` does; the shell reads a file, calls
//! [`answer_case`] once per case and prints the answers. The format is fixed in
//! `docs/iprob-json.md`: `id`, `kind`, `engine`, and the payload of the
//! kind. Rationals arrive as strings `"a/b"` or as JSON numbers and are parsed
//! exactly, never rounded.

use crate::sample::{sample_estimate_f64, sample_frequency, sample_vector_stats, Frequency};
use crate::{
    AtomSpace, Blp, Error, Filtration, Kernel, KernelLaws, Measure, Result,
    best_linear_predictor, classification, conditional_expectation, doob, kernel_laws,
    martingale_test, moments, projection_matrix, pushforward, stopping_time,
};
use crate::Rational;
use serde::Serialize;
use serde_json::Value;
use std::str::FromStr;

use rand::SeedableRng;

use rayon::prelude::*;

/// One answer, in the shape `docs/iprob-json.md` describes.
#[derive(Debug, Clone, Serialize)]
pub struct Answer {
    /// The case's `id`, echoed back.
    pub id: String,
    /// The case's `kind`, echoed back.
    pub kind: String,
    /// Which engine answered: `"exact"` or `"sample"`.
    pub engine: String,
    /// False when the payload was malformed or a number could not be formed.
    pub ok: bool,
    /// The scalar answer: a rational string in the exact engine, a number in
    /// the sampling engine.
    pub value: Option<String>,
    /// The vector answer, when the kind answers with one.
    pub vector: Option<Vec<String>>,
    /// The matrix answer, when the kind answers with one.
    pub matrix: Option<Vec<Vec<String>>>,
    /// The standard error of `value`, for `engine: "sample"`.
    pub stderr: Option<f64>,
    /// Why the case failed, or what the answer is (`"martingale"`).
    pub note: Option<String>,
}

impl Answer {
    fn new(id: String, kind: String, engine: String) -> Self {
        Self {
            id,
            kind,
            engine,
            ok: false,
            value: None,
            vector: None,
            matrix: None,
            stderr: None,
            note: None,
        }
    }
}

/// What a handler produces. Scalars and rationals are kept as strings so that
/// both engines can fill the same fields: the exact engine writes `"a/b"`, the
/// sampling engine writes a decimal.
#[derive(Debug, Default)]
struct Out {
    value: Option<String>,
    vector: Option<Vec<String>>,
    matrix: Option<Vec<Vec<String>>>,
    stderr: Option<f64>,
    note: Option<String>,
}

impl Out {
    fn rational(&mut self, v: Rational) -> &mut Self {
        self.value = Some(v.to_string());
        self
    }

    fn rationals(&mut self, v: &[Rational]) -> &mut Self {
        self.vector = Some(v.iter().map(Rational::to_string).collect());
        self
    }

    fn matrix_of(&mut self, m: &[Vec<Rational>]) -> &mut Self {
        self.matrix = Some(
            m.iter()
                .map(|row| row.iter().map(Rational::to_string).collect())
                .collect(),
        );
        self
    }

    fn floats(&mut self, v: &[f64]) -> &mut Self {
        self.vector = Some(v.iter().map(|x| fmt_f64(*x)).collect());
        self
    }

    fn estimated(&mut self, value: f64, stderr: f64) -> &mut Self {
        self.value = Some(fmt_f64(value));
        self.stderr = Some(stderr);
        self
    }
}

/// A float as a JSON number, in the shortest form that round-trips: Rust's
/// `Display` for `f64` is exactly that. `NaN` and the infinities have no JSON
/// number, so they are emitted as the strings `"NaN"`, `"inf"` and `"-inf"`.
fn fmt_f64(x: f64) -> String {
    if x.is_nan() {
        "\"NaN\"".to_string()
    } else if x.is_infinite() {
        if x > 0.0 {
            "\"inf\"".to_string()
        } else {
            "\"-inf\"".to_string()
        }
    } else {
        format!("{x}")
    }
}

// ------------------------------------------------------------------- parsing

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 60 {
        format!("{}…", s.chars().take(60).collect::<String>())
    } else {
        s
    }
}

/// A rational: a string `"a/b"`, or a bare JSON number.
///
/// Integers go through `as_i64`/`as_u64` and are exact. A decimal literal is
/// parsed from its *text* rather than through `f64`, because
/// `Rational::from_float` takes the nearest double and would turn `0.1` into
/// 3602879701896397/36028797018963968 rather than 1/10 — a rounding of the input. `Number::to_string` gives the shortest form
/// that round-trips, so `0.1` arrives here as `"0.1"`.
fn as_rational(v: &Value) -> Option<Rational> {
    match v {
        Value::String(s) => Rational::from_str(s.trim()).ok(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(crate::rat_int(i))
            } else if let Some(u) = n.as_u64() {
                // `Rational` is `BigRational`, so an integer above `i64::MAX`
                // needs no squeezing through `i64`: `u as i64` would have wrapped
                // it negative, and `u64::MAX` would have answered -1.
                Rational::from_str(&format!("{u}/1")).ok()
            } else {
                rat_decimal(&n.to_string())
            }
        }
        _ => None,
    }
}

/// How many digits a decimal literal may expand to. Beyond it the exact rational
/// is larger than any case could ask for, and building its `a/b` string would
/// allocate more than the case is worth. The answer past it is `"ok": false` rather than a number that is wrong.
const MAX_DECIMAL_DIGITS: i64 = 10_000;

/// Parse a decimal literal — `0.1`, `-2.50`, `3.0`, `1e-3` — exactly, by
/// building the `a/b` string that `Rational::from_str` takes. Neither form is
/// touched by a double: with serde_json's `arbitrary_precision` the `Number`
/// carries the literal's own text, so `0.1234567890123456789` becomes
/// 1234567890123456789/10^19 and not the nearest double's rational.
///
/// The exponent is parsed as `i64` and the subtraction is checked, so a literal
/// like `1e2147483647` — which would ask for a two-billion-digit string — is
/// malformed rather than a gigabyte of allocation or a panic in debug, and a
/// literal exact within [`MAX_DECIMAL_DIGITS`] digits is exact.
fn rat_decimal(s: &str) -> Option<Rational> {
    // an exponent, if the literal carries one: `1e-3` is 1/1000 exactly
    let (mant, exp) = match s.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i64>().ok()?),
        None => (s, 0),
    };
    let (sign, rest) = match mant.strip_prefix('-') {
        Some(r) => ("-", r),
        None => ("", mant.strip_prefix('+').unwrap_or(mant)),
    };
    let (int, frac) = match rest.split_once('.') {
        Some((a, b)) => (a, b),
        None => (rest, ""),
    };
    let digits = format!("{int}{frac}");
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    // the value is sign · digits · 10^(exp − |frac|)
    let scale = exp.checked_sub(frac.len() as i64)?;
    if scale.unsigned_abs() > MAX_DECIMAL_DIGITS as u64 {
        return None;
    }
    let zeros = |n: usize| "0".repeat(n);
    if scale >= 0 {
        Rational::from_str(&format!("{sign}{digits}{}", zeros(scale as usize))).ok()
    } else {
        Rational::from_str(&format!("{sign}{digits}/1{}", zeros((-scale) as usize))).ok()
    }
}


fn as_usize(v: &Value) -> Option<usize> {
    match v {
        Value::Number(n) => n.as_u64().and_then(|u| usize::try_from(u).ok()),
        Value::String(s) => s.trim().parse::<usize>().ok(),
        _ => None,
    }
}

fn field<T>(input: &Value, key: &str, parse: fn(&Value) -> Option<T>) -> Result<T> {
    let v = input
        .get(key)
        .ok_or_else(|| Error::Malformed(format!("no field `{key}`")))?;
    parse(v).ok_or_else(|| Error::Malformed(format!("`{key}`: {}", short(v))))
}

fn rat_array(v: &Value) -> Option<Vec<Rational>> {
    let a = v.as_array()?;
    a.iter().map(as_rational).collect()
}

fn usize_array(v: &Value) -> Option<Vec<usize>> {
    let a = v.as_array()?;
    a.iter().map(as_usize).collect()
}

fn rat_matrix(v: &Value) -> Option<Vec<Vec<Rational>>> {
    let a = v.as_array()?;
    a.iter().map(rat_array).collect()
}

fn usize_matrix(v: &Value) -> Option<Vec<Vec<usize>>> {
    let a = v.as_array()?;
    a.iter().map(usize_array).collect()
}

/// A list of partitions: the `steps` of a filtration, each step a list of atoms.
fn step_matrix(v: &Value) -> Option<Vec<Vec<Vec<usize>>>> {
    let a = v.as_array()?;
    a.iter().map(usize_matrix).collect()
}

fn measure_of(input: &Value) -> Result<Measure> {
    let w: Vec<Rational> = field(input, "measure", rat_array)?;
    // The weights are kept as given, not normalised: `Measure::new` would refuse
    // ones that do not add to 1. A negative weight is still an error.
    if w.iter().any(|x| *x < crate::rat_zero()) {
        return Err(Error::NegativeWeight);
    }
    Ok(Measure::from_weights_unchecked(w))
}

fn atoms_of(input: &Value, key: &str) -> Result<AtomSpace> {
    let p: Vec<Vec<usize>> = field(input, key, usize_matrix)?;
    AtomSpace::new(&p)
}

fn kernel_of(input: &Value, key: &str) -> Result<Kernel> {
    let rows: Vec<Vec<Rational>> = field(input, key, rat_matrix)?;
    if rows.iter().any(|row| row.len() != rows[0].len()) {
        return Err(Error::Malformed(format!("the rows of `{key}` differ in length")));
    }
    // A kernel whose rows do not sum to 1 is still a matrix; keep it as given.
    Ok(Kernel::from_rows_unchecked(rows))
}

/// One value for each outcome of the measure.
fn one_each<T>(mu: &Measure, values: &[T]) -> Result<()> {
    if values.len() != mu.n() {
        return Err(Error::SizeMismatch { got: values.len(), want: mu.n() });
    }
    Ok(())
}

/// An event whose outcomes are all in the space.
fn event_of(input: &Value, mu: &Measure) -> Result<Vec<usize>> {
    let event: Vec<usize> = field(input, "event", usize_array)?;
    match event.iter().find(|&&i| i >= mu.n()) {
        Some(&i) => Err(Error::IndexOutOfBounds(i)),
        None => Ok(event),
    }
}

// -------------------------------------------------------------- the dispatch

/// Answer one case: the whole of `iprob`, minus reading and printing.
pub fn answer_case(input: &Value) -> Value {
    let id = input
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let kind = input
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let engine = input
        .get("engine")
        .and_then(Value::as_str)
        .unwrap_or("exact")
        .to_string();

    let mut out = Out::default();
    // The fields are checked in a fixed order, starting with `id`, and one that is
    // present and of the wrong type is reported rather than replaced by a default.
    let id_error = match input.get("id") {
        None | Some(Value::Null) => Some(Error::Malformed("no field `id`".into())),
        Some(v) if v.is_string() => None,
        Some(v) => Some(Error::Malformed(format!("`id`: {v} is not a string"))),
    };
    let result = match id_error {
        Some(e) => Err(e),
        None => match engine.as_str() {
            "sample" => answer_sample(input, &kind, &mut out),
            "exact" => answer_exact(input, &kind, &mut out),
            other => Err(Error::Malformed(format!("unknown engine `{other}`"))),
        },
    };

    let mut a = Answer::new(id, kind, engine);
    match result {
        Ok(()) => {
            a.ok = true;
            a.value = out.value;
            a.vector = out.vector;
            a.matrix = out.matrix;
            a.stderr = out.stderr;
            a.note = out.note;
        }
        Err(e) => {
            a.ok = false;
            a.note = Some(e.to_string());
        }
    }
    serde_json::to_value(&a).unwrap_or(Value::Null)
}

/// Answer a file: one case object, or an array of them answered in order.
pub fn answer_file(input: &Value) -> Value {
    match input {
        Value::Array(cases) => Value::Array(cases.iter().map(answer_case).collect()),
        Value::Object(_) => answer_case(input),
        // Neither a case nor an array of cases, so say that rather than answer it as a
        // case of unknown kind.
        other => {
            let mut a = Answer::new(String::new(), String::new(), String::from("exact"));
            a.note = Some(
                Error::Malformed(format!(
                    "the file is a case object or an array of them, not {other}"
                ))
                .to_string(),
            );
            serde_json::to_value(a).unwrap_or(Value::Null)
        }
    }
}

fn answer_exact(input: &Value, kind: &str, out: &mut Out) -> Result<()> {
    match kind {
        "atoms" => answer_atoms(input, out),
        "event_mass" => answer_event_mass(input, out),
        "expectation" => answer_expectation(input, out),
        "pushforward" => answer_pushforward(input, out),
        "classification" => answer_classification(input, out),
        "moments" => answer_moments(input, out),
        "cond_expectation" => answer_cond_expectation(input, out),
        "projection_matrix" => answer_projection(input, out),
        "best_linear_predictor" => answer_blp(input, out),
        "kernel_apply" => answer_kernel_apply(input, out),
        "kernel_compose" => answer_kernel_compose(input, out),
        "kernel_laws" => answer_kernel_laws(input, out),
        "filtration" => answer_filtration(input, out),
        "martingale_test" => answer_martingale(input, out),
        "stopping_time" => answer_stopping(input, out),
        "doob" => answer_doob(input, out),
        other => Err(Error::Malformed(format!("unknown kind `{other}`"))),
    }
}

/// The sampling engine answers `expectation`, `event_mass`, `moments`,
/// `pushforward`, `kernel_apply` and `stopping_time`, each with its standard
/// error. Every other kind is answered exactly, with a zero standard error and
/// a note saying that no estimator is defined for it.
///
/// `seed` and `samples` default to 0 and 10⁶ when absent; a case carrying neither is still reproducible, because both are fixed
/// and the chunk seed is `(seed, chunk)`.
fn u64_field(input: &Value, name: &str) -> Result<Option<u64>> {
    match input.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().map(Some).ok_or_else(|| {
            Error::Malformed(format!("`{name}`: {v} is not a u64"))
        }),
    }
}
fn answer_sample(input: &Value, kind: &str, out: &mut Out) -> Result<()> {
    // An absent field takes its default, 10⁶ samples and seed 0, so the case is
    // still reproducible. One that is present and not a u64 is malformed, and so is
    // `samples: 0`: without a draw there is no estimate.
    let n = match u64_field(input, "samples")? {
        Some(0) => return Err(Error::Malformed("no samples".into())),
        Some(n) => n,
        None => 1_000_000,
    };
    let seed = u64_field(input, "seed")?.unwrap_or(0);
    match kind {
        "expectation" | "event_mass" | "moments" | "pushforward" | "kernel_apply"
        | "stopping_time" => {
            let mu = measure_of(input)?;
            match kind {
                "expectation" => {
                    let f: Vec<Rational> = field(input, "f", rat_array)?;
                    if f.len() != mu.n() {
                        return Err(Error::SizeMismatch {
                            got: f.len(),
                            want: mu.n(),
                        });
                    }
                    // one conversion per value, not per draw
                    let values: Vec<f64> = f.iter().map(crate::rat_f64).collect();
                    let est = sample_estimate_f64(&mu, &values, n, seed);
                    out.estimated(est.value, est.stderr);
                }
                "event_mass" => {
                    let event = event_of(input, &mu)?;
                    let ind: Vec<Rational> = mu.indicator(&event);
                    let values: Vec<f64> = ind.iter().map(crate::rat_f64).collect();
                    let est = sample_estimate_f64(&mu, &values, n, seed);
                    out.estimated(est.value, est.stderr);
                }
                "moments" => {
                    let xs: Vec<Vec<Rational>> = field(input, "X", rat_matrix)?;
                    for (a, x) in xs.iter().enumerate() {
                        one_each(&mu, x).map_err(|e| e.with_variable(a))?;
                    }
                    let stats = sample_vector_stats(&mu, &xs, n, seed);
                    out.value = Some(fmt_f64(
                        stats.means.first().copied().unwrap_or(0.0),
                    ));
                    out.stderr = stats.stderr().first().copied();
                    out.vector = Some(stats.means.iter().map(|m| fmt_f64(*m)).collect());
                    // the exact engine answers Σ w (x − m)(y − m) with the raw
                    // weights, so the sampled matrix must estimate that and not
                    // the covariance of the scaled draws
                    out.matrix = Some(
                        stats
                            .raw_covariance(mu.total_mass())
                            .iter()
                            .map(|row| row.iter().map(|x| fmt_f64(*x)).collect())
                            .collect(),
                    );
                }
                "pushforward" => {
                    let f: Vec<usize> = field(input, "f", usize_array)?;
                    one_each(&mu, &f)?;
                    let freq: Frequency = sample_frequency(&mu, n, seed, |i| f[i]);
                    // the same shape as the exact answer: max(f) + 1 entries
                    let len = f.iter().map(|&k| k + 1).max().unwrap_or(0);
                    let (p, e) = freq.dense(len);
                    out.floats(&p);
                    out.estimated(*p.first().unwrap_or(&0.0), *e.first().unwrap_or(&0.0));
                }
                "kernel_apply" => {
                    let k = kernel_of(input, "K")?;
                    if k.n_rows() != mu.n() {
                        return Err(Error::SizeMismatch { got: mu.n(), want: k.n_rows() });
                    }
                    Kernel::new(k.rows())?; // only chances can be drawn from
                    let freq = kernel_frequency(&mu, &k, n, seed);
                    // the same shape as the exact answer: one entry per column
                    let len = k.n_cols();
                    let (p, e) = freq.dense(len);
                    out.floats(&p);
                    out.estimated(*p.first().unwrap_or(&0.0), *e.first().unwrap_or(&0.0));
                }
                "stopping_time" => {
                    let tau: Vec<usize> = field(input, "tau", usize_array)?;
                    if tau.len() != mu.n() {
                        return Err(Error::SizeMismatch {
                            got: tau.len(),
                            want: mu.n(),
                        });
                    }
                    let freq = sample_frequency(&mu, n, seed, |i| tau[i]);
                    // the same shape as the exact answer: max(τ) + 1 entries
                    let len = tau.iter().map(|&k| k + 1).max().unwrap_or(0);
                    let (p, _) = freq.dense(len);
                    out.floats(&p);
                    out.estimated(freq.mean(), freq.mean_stderr());
                }
                _ => unreachable!(),
            }
        }
        _ => {
            // no estimator is defined: answer the case exactly
            answer_exact(input, kind, out)?;
            out.stderr = Some(0.0);
            if out.note.is_none() {
                out.note = Some(
                    "the sampling engine has no estimator for this kind; \
                     the answer is the exact one"
                        .to_string(),
                );
            }
        }
    }
    Ok(())
}

/// Draw atoms, then draw the kernel's second stage from the drawn row, and
/// count the outcomes.
fn kernel_frequency(mu: &Measure, k: &Kernel, n: u64, seed: u64) -> Frequency {
    let chunks = crate::sample::chunks_for(n);
    let cdf = mu.cdf();
    let row_cdf: Vec<Vec<f64>> = k
        .rows()
        .iter()
        .map(|row| {
            let mut acc = 0.0;
            row.iter()
                .map(|x| {
                    acc += crate::rat_f64(x);
                    acc
                })
                .collect()
        })
        .collect();
    let cols = k.n_cols();
    if cdf.is_empty() || cols == 0 {
        return Frequency::default();
    }
    let parts: Vec<Vec<u64>> = (0..chunks)
        .into_par_iter()
        .map(|c| {
            let (lo, hi) = crate::sample::chunk_bounds(n, chunks, c);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(crate::sample::chunk_seed(
                seed, c,
            ));
            let mut counts = vec![0u64; cols];
            for _ in lo..hi {
                let i = crate::sample::pick_linear(&cdf, crate::sample::unit(&mut rng));
                let u = crate::sample::unit(&mut rng);
                let j = crate::sample::pick_linear(&row_cdf[i], u);
                counts[j] += 1;
            }
            counts
        })
        .collect();
    let mut total = vec![0u64; cols];
    for p in parts {
        for (t, v) in total.iter_mut().zip(p.iter()) {
            *t += *v;
        }
    }
    Frequency {
        keys: (0..cols).collect(),
        counts: total,
        total: n,
        scale: mu.total_mass(),
    }
}

// ------------------------------------------------------------ the case kinds

/// The atoms of a σ-algebra, one per line, as `i,j,k`.
fn answer_atoms(input: &Value, out: &mut Out) -> Result<()> {
    let p: Vec<Vec<usize>> = field(input, "partition", usize_matrix)?;
    let space = AtomSpace::new(&p)?;
    out.vector = Some(space.atoms().iter().map(|a| join_indices(a)).collect());
    Ok(())
}

fn join_indices(atom: &[usize]) -> String {
    atom.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

/// The mass of an event.
fn answer_event_mass(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let event = event_of(input, &mu)?;
    out.rational(mu.mass_of(&event));
    Ok(())
}

/// The expectation of a random variable.
fn answer_expectation(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let f: Vec<Rational> = field(input, "f", rat_array)?;
    if f.len() != mu.n() {
        return Err(Error::SizeMismatch {
            got: f.len(),
            want: mu.n(),
        });
    }
    out.rational(mu.expectation(&f));
    Ok(())
}

/// The distribution of a random variable, the measure pushed forward.
fn answer_pushforward(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let f: Vec<usize> = field(input, "f", usize_array)?;
    one_each(&mu, &f)?;
    out.rationals(&pushforward(&mu, &f));
    Ok(())
}

/// The fibres of `f`, in order of first appearance.
fn answer_classification(input: &Value, out: &mut Out) -> Result<()> {
    let f: Vec<usize> = field(input, "f", usize_array)?;
    let space = classification(&f);
    out.vector = Some(space.atoms().iter().map(|a| join_indices(a)).collect());
    Ok(())
}

/// The mean vector and the covariance matrix.
fn answer_moments(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let xs: Vec<Vec<Rational>> = field(input, "X", rat_matrix)?;
    let (means, cov) = moments(&mu, &xs)?;
    out.rationals(&means);
    out.matrix_of(&cov);
    Ok(())
}

/// E[f | G], constant on each atom of G.
fn answer_cond_expectation(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let f: Vec<Rational> = field(input, "f", rat_array)?;
    let g = atoms_of(input, "g")?;
    let ce = conditional_expectation(&mu, &f, &g)?;
    out.rationals(&ce);
    Ok(())
}

/// The projection matrix onto the G-measurable functions.
fn answer_projection(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let g = atoms_of(input, "g")?;
    out.matrix_of(&projection_matrix(&mu, &g));
    Ok(())
}

/// The best linear predictor of `y` from `X`, and its error.
fn answer_blp(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let y: Vec<Rational> = field(input, "y", rat_array)?;
    let xs: Vec<Vec<Rational>> = field(input, "X", rat_matrix)?;
    let Blp { alpha, beta, error } = best_linear_predictor(&mu, &y, &xs)?;
    let mut all = vec![alpha];
    all.extend(beta.iter().cloned());
    all.push(error);
    out.rationals(&all);
    Ok(())
}

/// Push a measure through a kernel.
fn answer_kernel_apply(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let k = kernel_of(input, "K")?;
    let pushed = k.apply(&mu)?;
    out.rationals(&pushed);
    Ok(())
}

/// The Kleisli composite, the matrix product.
fn answer_kernel_compose(input: &Value, out: &mut Out) -> Result<()> {
    let k = kernel_of(input, "K")?;
    let l = kernel_of(input, "L")?;
    let composed = k.compose(&l)?;
    let rows = composed.rows();
    // The answer carries the matrix, and its entries in row-major order.
    out.vector = Some(
        rows.iter()
            .flatten()
            .map(Rational::to_string)
            .collect(),
    );
    out.matrix_of(rows);
    Ok(())
}

/// Three laws of composition, each exact 0 when it holds, and whether `K` is a function.
fn answer_kernel_laws(input: &Value, out: &mut Out) -> Result<()> {
    let k = kernel_of(input, "K")?;
    let l = kernel_of(input, "L")?;
    let other = |key: &str, size: usize| match input.get(key).and_then(rat_matrix) {
        Some(_) => kernel_of(input, key),
        None => Ok(Kernel::identity(size)),
    };
    let (k2, l2) = (other("K2", l.n_rows())?, other("L2", k.n_cols())?);
    let laws: KernelLaws = kernel_laws(&k, &l, &k2, &l2);
    out.rationals(&[
        laws.assoc_err,
        laws.unit_err,
        laws.interchange_err,
        laws.copy_comm_err,
    ]);
    Ok(())
}

/// A filtration. The vector is `[increasing, #atoms at step 0, …]`,
/// `increasing` being 1 when every step is contained in the next.
fn answer_filtration(input: &Value, out: &mut Out) -> Result<()> {
    let steps: Vec<Vec<Vec<usize>>> = field(input, "steps", step_matrix)?;
    let f = Filtration::new(&steps)?;
    let mut v = vec![if f.increasing() { "1" } else { "0" }.to_string()];
    v.extend(f.steps().iter().map(|s| s.atoms().len().to_string()));
    out.vector = Some(v);
    Ok(())
}

/// The martingale test. The value is the worst residual
/// `|E[M_{t+1} | F_t] − M_t|`; the note says whether it is zero.
fn answer_martingale(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let m: Vec<Vec<Rational>> = field(input, "M", rat_matrix)?;
    let steps: Vec<Vec<Vec<usize>>> = field(input, "steps", step_matrix)?;
    let f = Filtration::new(&steps)?;
    let report = martingale_test(&mu, &m, &f)?;
    out.rational(report.max_residual);
    out.note = Some(if report.is_martingale {
        "martingale".to_string()
    } else {
        "not a martingale".to_string()
    });
    Ok(())
}

/// The law of a stopping time over the steps `0..max(τ)`, and `E[τ]`.
fn answer_stopping(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let tau: Vec<usize> = field(input, "tau", usize_array)?;
    if tau.len() != mu.n() {
        return Err(Error::SizeMismatch {
            got: tau.len(),
            want: mu.n(),
        });
    }
    let report = stopping_time(&mu, &tau)?;
    out.rationals(&report.distribution);
    out.rational(report.mean);
    Ok(())
}

/// The Doob decomposition, as `2T+1` rows: `M_0`, then the predictable
/// part `A_1..A_T`, then the martingale part `N_t = M_t − M_0 − A_t`.
fn answer_doob(input: &Value, out: &mut Out) -> Result<()> {
    let mu = measure_of(input)?;
    let m: Vec<Vec<Rational>> = field(input, "M", rat_matrix)?;
    let steps: Vec<Vec<Vec<usize>>> = field(input, "steps", step_matrix)?;
    let f = Filtration::new(&steps)?;
    let parts = doob(&mu, &m, &f)?;
    out.matrix_of(&parts.rows());
    Ok(())
}
#[cfg(test)]
mod fmt_tests {
    use super::*;

    /// The shortest form that round-trips, and the three values JSON has no
    /// number for.
    #[test]
    fn floats_are_printed_shortest_and_json_safe() {
        assert_eq!(fmt_f64(3.34), "3.34");
        assert_eq!(fmt_f64(0.1), "0.1");
        assert_eq!(fmt_f64(-0.001), "-0.001");
        assert_eq!(fmt_f64(1.0), "1");
        assert_eq!(fmt_f64(1e20), "100000000000000000000");
        assert_eq!(fmt_f64(f64::NAN), "\"NaN\"");
        assert_eq!(fmt_f64(f64::INFINITY), "\"inf\"");
        assert_eq!(fmt_f64(f64::NEG_INFINITY), "\"-inf\"");
        // and what comes back is what went in
        for x in [3.34f64, 0.1, -1e-8, 123456.789] {
            assert_eq!(fmt_f64(x).parse::<f64>().unwrap(), x);
        }
    }

    /// An absent `engine` means exact; one that is present must be `"exact"` or
    /// `"sample"`.
    #[test]
    fn an_unknown_engine_is_malformed_rather_than_silently_exact() {
        let case = |engine: Value| {
            serde_json::json!({
                "id": "e", "kind": "expectation",
                "engine": engine, "measure": ["1/2", "1/2"], "f": ["0", "2"]
            })
        };
        // absent: the default, and the exact answer
        let mut absent = case(Value::Null);
        absent.as_object_mut().unwrap().remove("engine");
        let out = answer_case(&absent);
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["engine"], "exact", "{out}");
        assert_eq!(out["value"], "1", "{out}");
        // present and exact: the same answer
        let out = answer_case(&case(Value::from("exact")));
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["value"], "1", "{out}");
        // present and neither: malformed, and the engine is echoed as given
        let out = answer_case(&case(Value::from("bogus")));
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["engine"], "bogus", "{out}");
        assert_eq!(out["value"], Value::Null, "{out}");
        assert_eq!(
            out["note"], "malformed: unknown engine `bogus`",
            "{out}"
        );
        // an empty string is as malformed as a misspelling
        let out = answer_case(&case(Value::from("")));
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["note"], "malformed: unknown engine ``", "{out}");
    }

    /// Both engines answer Σ wᵢ fᵢ for weights that do not add to 1, rather than a
    /// normalised mean, and a negative weight is an error in both.
    #[test]
    fn both_engines_read_a_measure_that_does_not_sum_to_one_as_raw_weights() {
        let case = |engine: &str| {
            serde_json::json!({
                "id": "raw", "kind": "expectation", "engine": engine,
                "samples": 200_000, "seed": 5,
                "measure": ["1", "3"], "f": ["0", "4"]
            })
        };
        let exact = answer_case(&case("exact"));
        assert_eq!(exact["ok"], true, "{exact}");
        // 1·0 + 3·4 = 12, the raw sum; the normalised mean would be 3
        assert_eq!(exact["value"], "12", "{exact}");

        let sampled = answer_case(&case("sample"));
        assert_eq!(sampled["ok"], true, "{sampled}");
        let value: f64 = sampled["value"].as_str().unwrap().parse().unwrap();
        let stderr: f64 = sampled["stderr"].as_f64().unwrap();
        assert!(
            (value - 12.0).abs() < 4.0 * stderr,
            "the sampling engine must land on the same raw sum: {sampled}"
        );
        assert!(stderr > 0.0 && stderr < 0.05, "{sampled}");

        // a negative weight is an error in both engines, with the same note
        let negative = |engine: &str| {
            serde_json::json!({
                "id": "neg", "kind": "expectation", "engine": engine,
                "samples": 200_000, "seed": 5,
                "measure": ["1", "-1"], "f": ["0", "4"]
            })
        };
        for engine in ["exact", "sample"] {
            let out = answer_case(&negative(engine));
            assert_eq!(out["ok"], false, "{engine}: {out}");
            assert_eq!(out["note"], "a weight is negative", "{engine}: {out}");
        }
    }

    /// A file holds one case or an array of them. Anything else says so, an empty
    /// array stays an empty array, and an empty object is a case with no id.
    #[test]
    fn a_top_level_scalar_names_its_own_problem() {
        for input in ["42", "\"hi\"", "null", "true", "3.5"] {
            let v = serde_json::from_str::<Value>(input).unwrap();
            let out = answer_file(&v);
            assert!(out.is_object(), "{input}: {out}");
            assert_eq!(out["ok"], false, "{input}: {out}");
            let note = out["note"].as_str().unwrap();
            assert!(
                note.starts_with("malformed: the file is a case object or an array of them, not "),
                "{input}: {note}"
            );
        }
        // an array, of any length, is answered element by element
        let out = answer_file(&serde_json::from_str::<Value>("[]").unwrap());
        assert_eq!(out, serde_json::json!([]), "{out}");
        // an array element that is not a case object is still answered as a case,
        // and reports its own problem rather than the file's — for a scalar that
        // is the missing id, which is checked first
        let out = answer_file(&serde_json::from_str::<Value>("[-1]").unwrap());
        let v = out.as_array().unwrap();
        assert_eq!(v.len(), 1, "{out}");
        assert_eq!(v[0]["ok"], false, "{out}");
        assert_eq!(v[0]["note"], "malformed: no field `id`", "{out}");
        let cases = serde_json::json!([
            {"id": "a", "kind": "expectation", "engine": "exact",
             "measure": ["1/2", "1/2"], "f": ["0", "2"]},
            {"id": "b", "kind": "expectation", "engine": "sample", "samples": 64,
             "measure": ["1/2", "1/2"], "f": ["0", "2"], "seed": "7"},
            {"id": "c", "kind": "expectation", "engine": "exact",
             "measure": ["1/2", "1/2"], "f": ["0", "2"], "seed": "7"}
        ]);
        let out = answer_file(&cases);
        let v = out.as_array().unwrap();
        assert_eq!(v.len(), 3, "{out}");
        assert_eq!(v[0]["id"], "a", "{out}");
        assert_eq!(v[0]["ok"], true, "{out}");
        // the second carries a bad `seed` under the sampling engine, and is
        // reported on its own
        assert_eq!(v[1]["id"], "b", "{out}");
        assert_eq!(v[1]["ok"], false, "{out}");
        // the third carries the same bad `seed` under the exact engine, which
        // does not read it, so the case is answered
        assert_eq!(v[2]["id"], "c", "{out}");
        assert_eq!(v[2]["ok"], true, "{out}");
        assert_eq!(v[2]["engine"], "exact", "{out}");
        // An empty object is a case, not a file-level problem, and the id is
        // checked first, so `{}` and a kind-only object are
        // both reported for the missing id, and the id in the answer is empty.
        let out = answer_file(&serde_json::from_str::<Value>("{}").unwrap());
        assert_eq!(out["note"], "malformed: no field `id`", "{out}");
        assert_eq!(out["id"], "", "{out}");
        let out = answer_file(&serde_json::json!({"kind": "expectation"}));
        assert_eq!(out["note"], "malformed: no field `id`", "{out}");
        // one note per answer: supplying an id reveals the next problem
        let out = answer_file(&serde_json::json!({"kind": "expectation", "id": "z"}));
        assert_eq!(out["ok"], false, "{out}");
        assert!(out["note"].as_str().unwrap().contains("`measure`"), "{out}");
    }

    /// `id` is a string and is echoed; a missing or non-string one is reported.
    #[test]
    fn the_id_is_echoed_or_reported() {
        let case = |id: Value| {
            serde_json::json!({
                "id": id, "kind": "expectation", "engine": "exact",
                "measure": ["1/2", "1/2"], "f": ["0", "2"]
            })
        };
        // a string id: echoed, and the case answered
        let out = answer_case(&case(Value::from("example")));
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["id"], "example", "{out}");
        // absent: reported
        let mut absent = case(Value::Null);
        absent.as_object_mut().unwrap().remove("id");
        let out = answer_case(&absent);
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["id"], "", "{out}");
        assert_eq!(out["note"], "malformed: no field `id`", "{out}");
        // present and not a string: reported, naming the value
        for id in [Value::from(5), Value::Bool(true), Value::from(["1"])] {
            let out = answer_case(&case(id.clone()));
            assert_eq!(out["ok"], false, "{id}: {out}");
            assert_eq!(out["id"], "", "{out}");
            let note = out["note"].as_str().unwrap();
            assert!(note.contains("`id`") && note.contains("is not a string"),
                    "{id}: {note}");
        }
    }

    /// `seed` and `samples` have defaults when absent. When present they must be
    /// unsigned 64-bit integers, and `samples` at least 1: a bad value must not be
    /// quietly replaced by the default.
    #[test]
    fn a_seed_or_sample_count_that_is_not_a_u64_is_malformed() {
        let base = serde_json::json!({
            "id": "s", "kind": "expectation", "engine": "sample",
            "measure": ["1/2", "1/2"], "f": ["0", "2"]
        });
        let with = |field: &str, value: serde_json::Value| {
            let mut o = base.clone();
            o[field] = value;
            o
        };
        // absent: the defaults, and an answer that carries a standard error
        let out = answer_case(&base);
        assert_eq!(out["ok"], true, "{out}");
        assert!(out["stderr"].as_f64().unwrap() > 0.0, "{out}");
        // present and a u64: honoured, and a smaller count widens the interval
        let out = answer_case(&with("samples", serde_json::json!(4096)));
        assert_eq!(out["ok"], true, "{out}");
        assert!(
            out["stderr"].as_f64().unwrap() > 0.01,
            "4096 samples has a wider interval than the default: {out}"
        );
        // present and not a u64: malformed, and the field is named
        for (field, value) in [
            ("samples", serde_json::json!(-5)),
            ("samples", serde_json::json!("1000")),
            ("seed", serde_json::json!(-1)),
            ("seed", serde_json::json!("7")),
            ("seed", serde_json::json!(1e30)),
        ] {
            let shown = value.to_string();
            let out = answer_case(&with(field, value));
            assert_eq!(out["ok"], false, "{field} = {shown}: {out}");
            let note = out["note"].as_str().unwrap();
            assert!(note.contains(&format!("`{field}`")), "{note}");
            assert!(note.contains("is not a u64"), "{note}");
        }
        // zero samples: no draw, so no estimate
        let out = answer_case(&with("samples", serde_json::json!(0)));
        assert_eq!(out["ok"], false, "{out}");
        assert_eq!(out["note"], "malformed: no samples", "{out}");
    }

    /// A sampled answer carries its standard error.
    #[test]
    fn a_sampled_answer_carries_its_interval() {
        let case = serde_json::json!({
            "id": "s", "kind": "expectation", "engine": "sample",
            "samples": 200_000, "seed": 7,
            "measure": ["1/2", "1/2"], "f": ["0", "2"]
        });
        let out = answer_case(&case);
        assert_eq!(out["ok"], true, "{out}");
        let value: f64 = out["value"].as_str().unwrap().parse().unwrap();
        let stderr: f64 = out["stderr"].as_f64().unwrap();
        // E[f] = 1; the interval must contain it
        assert!((value - 1.0).abs() < 4.0 * stderr, "{out}");
        assert!(stderr > 0.0 && stderr < 0.01, "{stderr}");
    }

    /// A sampled pushforward has the shape of the exact one.
    #[test]
    fn a_sampled_pushforward_has_the_exact_shape() {
        let case = serde_json::json!({
            "id": "p", "kind": "pushforward", "engine": "sample",
            "samples": 100_000, "seed": 3,
            "measure": ["1/2", "1/2"], "f": [0, 2]
        });
        let out = answer_case(&case);
        assert_eq!(out["ok"], true, "{out}");
        let v = out["vector"].as_array().unwrap();
        assert_eq!(v.len(), 3, "max(f) + 1 entries, the unobserved 1 included");
        assert_eq!(v[1].as_str().unwrap(), "0");
    }
    /// Fractions are strings `"a/b"` or bare JSON numbers, and neither is rounded.
    #[test]
    fn bare_json_numbers_are_parsed_exactly() {
        let v = |s: &str| serde_json::from_str::<Value>(s).unwrap();
        let q = |s: &str| s.parse::<Rational>().unwrap();
        // integers: the most common form
        assert_eq!(as_rational(&v("0")), Some(q("0/1")));
        assert_eq!(as_rational(&v("-7")), Some(q("-7/1")));
        // decimal literals, exact rather than nearest-double: `Rational::from_float`
        // would have made 0.1 into 3602879701896397/36028797018963968
        assert_eq!(as_rational(&v("0.1")), Some(q("1/10")));
        assert_eq!(as_rational(&v("-2.50")), Some(q("-5/2")));
        assert_eq!(as_rational(&v("3.0")), Some(q("3/1")));
        // exponent notation, parsed from its text rather than through a double:
        // `Rational::from_float(1e-3)` is 1152921504606847/1152921504606846976,
        // the nearest double, and not 1/1000
        assert_eq!(as_rational(&v("1e-3")), Some(q("1/1000")));
        assert_eq!(as_rational(&v("1e3")), Some(q("1000/1")));
        assert_eq!(as_rational(&v("2.5e-4")), Some(q("1/4000")));
        // a literal with more significant digits than an f64 carries. This is
        // exact because serde_json's `arbitrary_precision` keeps the text: the
        // default parser would have handed over 0.12345678901234568 and rounded.
        assert_eq!(
            as_rational(&v("0.1234567890123456789")),
            Some(q("1234567890123456789/10000000000000000000"))
        );
        // an integer above i64::MAX, which `u as i64` would have wrapped negative
        assert_eq!(
            as_rational(&v("18446744073709551615")),
            Some(q("18446744073709551615/1"))
        );
        // an enormous exponent: exact within MAX_DECIMAL_DIGITS, malformed beyond,
        // and never a gigabyte of allocation or a panic on the subtraction
        assert_eq!(
            as_rational(&v("1e10000")),
            Some(q(&format!("1{}", "0".repeat(10000))))
        );
        assert_eq!(as_rational(&v("1e10001")), None);
        assert_eq!(as_rational(&v("1e-10001")), None);
        assert_eq!(as_rational(&v("1e2147483647")), None);
        assert_eq!(as_rational(&v("1e-2147483647")), None);
        // and the string form, which reduces
        assert_eq!(as_rational(&v("\"334/100\"")), Some(q("167/50")));
        // a value that is neither is malformed, not zero
        assert_eq!(as_rational(&v("true")), None);
        assert_eq!(as_rational(&v("null")), None);
    }
    /// The example in `docs/iprob-json.md`.
    #[test]
    fn the_documented_example() {
        let case = serde_json::json!({
            "id": "example", "kind": "expectation", "engine": "exact",
            "measure": ["11/100", "3/10", "3/50", "9/100", "3/20", "11/50",
                        "1/25", "1/25"],
            "f": ["0", "2", "10", "10", "0", "2", "10", "10"]
        });
        let out = answer_case(&case);
        assert_eq!(out["ok"], true, "{out}");
        assert_eq!(out["id"], "example");
        assert_eq!(out["kind"], "expectation");
        assert_eq!(out["engine"], "exact");
        assert_eq!(out["value"].as_str().unwrap(), "167/50");
        assert_eq!(out["vector"], serde_json::Value::Null);
        assert_eq!(out["matrix"], serde_json::Value::Null);
        assert_eq!(out["stderr"], serde_json::Value::Null);
        assert_eq!(out["note"], serde_json::Value::Null);
    }
    /// The same seed and `samples` give the same bytes, whatever the number of
    /// threads, because `n` draws are split into chunks that depend on `n` alone and
    /// chunk `c` is seeded with `(seed, c)`. A different seed gives a different
    /// answer.
    #[test]
    fn the_same_seed_gives_the_same_answer_bit_for_bit() {
        let case = |seed: u64| {
            serde_json::json!({
                "id": "d", "kind": "expectation", "engine": "sample",
                "samples": 200_000, "seed": seed,
                "measure": ["1/4", "1/4", "1/4", "1/4"],
                "f": ["0", "1", "2", "3"]
            })
        };
        let a = serde_json::to_string(&answer_case(&case(11))).unwrap();
        let b = serde_json::to_string(&answer_case(&case(11))).unwrap();
        assert_eq!(a, b, "the same seed and the same number of samples");
        let c = serde_json::to_string(&answer_case(&case(12))).unwrap();
        assert_ne!(a, c, "the seed is not ignored");
        // and the pool size does not either: the chunk count is determined by
        // `samples` alone and each chunk is seeded with `(seed, chunk)`, so a
        // three-thread pool must give the bytes the global pool gave. The process
        // half of the claim — that `iprob` run twice agrees, and that
        // `RAYON_NUM_THREADS` does not change it — is `iprob/tests/determinism.rs`.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let three = pool.install(|| serde_json::to_string(&answer_case(&case(11))).unwrap());
        assert_eq!(a, three, "the pool size does not change the answer");
        // and what came back is a sampled answer: a number with its interval
        let v: Value = serde_json::from_str(&a).unwrap();
        assert_eq!(v["ok"], true, "{v}");
        assert_eq!(v["engine"], "sample");
        assert!(v["stderr"].as_f64().unwrap() > 0.0, "{v}");
    }
}

#[cfg(test)]
mod sample_kind_tests {
    use super::*;
    use serde_json::json;

    /// Under `engine: "sample"`, six kinds answer with an estimate and a non-zero
    /// standard error, and the other ten with the exact answer, a zero standard error
    /// and a note saying why. Every answer has all nine fields.
    #[test]
    fn every_kind_answers_under_the_sampling_engine() {
        let mu = serde_json::json!(["1/4", "1/4", "1/4", "1/4"]);
        let m = |id: &str, kind: &str, rest: serde_json::Value| {
            let mut o = serde_json::json!({"id": id, "kind": kind, "engine": "sample", "samples": 4096});
            let serde_json::Value::Object(map) = rest else {
                panic!("{id}: the payload must be an object")
            };
            for (k, v) in map {
                o[k] = v;
            }
            o
        };
        let cases = serde_json::json!([
            m("atoms", "atoms", json!({"partition": [[0, 1], [2, 3]]})),
            m("event_mass", "event_mass", json!({"measure": mu, "event": [0, 2]})),
            m("expectation", "expectation", json!({"measure": mu, "f": ["1", "2", "3", "4"]})),
            m("pushforward", "pushforward", json!({"measure": mu, "f": [0, 0, 1, 1]})),
            m("classification", "classification", json!({"f": [0, 0, 1, 1]})),
            m("moments", "moments", json!({"measure": mu, "X": [["1", "2", "3", "4"], ["1", "1", "2", "3"]]})),
            m("cond_expectation", "cond_expectation", json!({"measure": mu, "f": ["1", "2", "3", "4"], "g": [[0, 1], [2, 3]]})),
            m("projection_matrix", "projection_matrix", json!({"measure": mu, "g": [[0, 1], [2, 3]]})),
            m("best_linear_predictor", "best_linear_predictor", json!({"measure": mu, "y": ["1", "2", "3", "4"], "X": [["1", "2", "3", "4"]]})),
            m("kernel_apply", "kernel_apply", json!({"measure": mu, "K": [["1/2", "1/2"], ["1/4", "3/4"], ["1", "0"], ["0", "1"]]})),
            m("kernel_compose", "kernel_compose", json!({"K": [["1/2", "1/2"], ["1", "0"]], "L": [["1/4", "3/4"], ["1/2", "1/2"]]})),
            m("kernel_laws", "kernel_laws", json!({"K": [["1", "0"], ["0", "1"]], "L": [["1/2", "1/2"], ["1/2", "1/2"]]})),
            m("filtration", "filtration", json!({"steps": [[[0, 1, 2, 3]], [[0, 1], [2, 3]], [[0], [1, 2, 3]]]})),
            m("martingale_test", "martingale_test", json!({"measure": mu, "M": [["1", "1", "1", "1"], ["2", "1", "1", "1"], ["2", "2", "2", "2"]], "steps": [[[0, 1, 2, 3]], [[0, 1], [2, 3]]]})),
            m("stopping_time", "stopping_time", json!({"measure": mu, "tau": [0, 1, 2, 3]})),
            m("doob", "doob", json!({"measure": mu, "M": [["1", "1", "1", "1"], ["2", "1", "1", "1"], ["2", "2", "2", "2"]], "steps": [[[0, 1, 2, 3]], [[0, 1], [2, 3]]]})),
        ]);

        let sampled = [
            "expectation",
            "event_mass",
            "moments",
            "pushforward",
            "kernel_apply",
            "stopping_time",
        ];
        let answers = answer_file(&cases);
        let Value::Array(answers) = &answers else {
            panic!("answer_file on an array of cases must answer an array")
        };
        assert_eq!(answers.len(), 16, "every kind must be answered");

        for a in answers {
            let kind = a["kind"].as_str().unwrap_or("");
            // the output shape: all nine fields, on every kind
            for field in [
                "id",
                "kind",
                "engine",
                "ok",
                "value",
                "vector",
                "matrix",
                "stderr",
                "note",
            ] {
                assert!(a.get(field).is_some(), "{kind} is missing `{field}`: {a}");
            }
            assert_eq!(a["ok"], true, "{kind} failed under engine \"sample\": {a}");
            assert_eq!(a["engine"], "sample", "{kind}");
            let se = a["stderr"].as_f64().unwrap_or(-1.0);
            if sampled.contains(&kind) {
                // one of the six sampled kinds: an estimate, with an error to put an
                // interval on. The seed is fixed and every one of the six has a
                // genuine variance on these payloads, so the error is strictly
                // positive rather than merely non-negative.
                assert!(se > 0.0 && se.is_finite(), "{kind}: stderr {se}");
                assert!(
                    a["value"].is_string() || a["value"].is_number(),
                    "{kind} answered no value: {a}"
                );
            } else {
                // the other ten: the exact answer, whose standard error is zero,
                // and a note saying so — except `martingale_test`, which carries
                // its own note
                assert_eq!(se, 0.0, "{kind} has no estimator, so its error is zero");
                let note = a["note"].as_str().unwrap_or("");
                assert!(
                    note.contains("no estimator") || note.contains("martingale"),
                    "{kind} should say why its error is zero, got {note:?}"
                );
            }
        }
    }

    fn both(kind: &str, payload: Value) -> [Value; 2] {
        ["exact", "sample"].map(|engine| {
            let mut case = serde_json::json!({"id": "x", "kind": kind, "engine": engine, "samples": 100_000, "seed": 1});
            payload.as_object().unwrap().iter().for_each(|(k, v)| case[k] = v.clone());
            answer_case(&case)
        })
    }

    /// Input of the wrong size is an error in both engines, not a crash or a wrong answer.
    #[test]
    fn sizes_that_do_not_fit_are_refused_by_both_engines() {
        let half = serde_json::json!(["1/2", "1/2"]);
        for (kind, payload) in [
            ("pushforward", serde_json::json!({"measure": half, "f": [0]})),
            ("pushforward", serde_json::json!({"measure": half, "f": [0, 1, 1]})),
            ("moments", serde_json::json!({"measure": half, "X": [["1"]]})),
            ("moments", serde_json::json!({"measure": half, "X": [["1", "2"], ["1", "2", "3"]]})),
            ("kernel_apply", serde_json::json!({"measure": half, "K": [["1", "0"], ["1"]]})),
            ("kernel_apply", serde_json::json!({"measure": half, "K": [["1", "0"]]})),
            ("event_mass", serde_json::json!({"measure": half, "event": [99]})),
            ("kernel_compose", serde_json::json!({"K": [["1", "0"], ["1"]], "L": [["1"], ["1"]]})),
            ("kernel_laws", serde_json::json!({"K": [["1", "0"], ["0", "1"]], "L": [["1"], ["1"]], "K2": [["1", "0"], ["1"]]})),
        ] {
            let [exact, sampled] = both(kind, payload.clone());
            assert_eq!(exact["ok"], false, "{kind} {payload}: {exact}");
            assert_eq!(sampled["ok"], false, "{kind} {payload}: {sampled}");
            assert_eq!(exact["note"], sampled["note"], "{kind} {payload}");
        }
    }

    /// The two engines answer the same question.
    #[test]
    fn an_outcome_named_twice_counts_once_in_both_engines() {
        let [exact, sampled] = both("event_mass", serde_json::json!({"measure": ["1/2", "1/2"], "event": [0, 0]}));
        assert_eq!(exact["value"], "1/2");
        assert!((sampled["value"].as_str().unwrap().parse::<f64>().unwrap() - 0.5).abs() < 0.01);
    }

    /// Chances that do not add to 1 cannot be drawn from. The exact engine still multiplies.
    #[test]
    fn a_kernel_that_is_none_is_not_sampled() {
        let [exact, sampled] = both("kernel_apply", serde_json::json!({"measure": ["1"], "K": [["1/2", "0"]]}));
        assert_eq!(exact["vector"], serde_json::json!(["1/2", "0"]));
        assert_eq!(sampled["ok"], false, "{sampled}");
    }

    /// A list of lists of up to 3 things, `deep` levels of them.
    fn some(g: &mut rand_chacha::ChaCha8Rng, deep: usize, thing: &dyn Fn(usize) -> Value) -> Value {
        use rand::Rng;
        if deep == 0 {
            return thing(g.random_range(0..4));
        }
        (0..g.random_range(0..4)).map(|_| some(g, deep - 1, thing)).collect()
    }

    /// Whatever numbers and sizes a case has, there is an answer or a reason.
    #[test]
    fn no_case_brings_the_program_down() {
        use rand::{Rng, SeedableRng};
        let g = &mut rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let kinds = [
            "atoms", "event_mass", "expectation", "pushforward", "classification", "moments", "cond_expectation", "projection_matrix",
            "best_linear_predictor", "kernel_apply", "kernel_compose", "kernel_laws", "filtration", "martingale_test", "stopping_time", "doob",
        ];
        let share = |k: usize| Value::from(["0", "1", "1/2", "-1"][k]);
        let mut answered = 0;
        for round in 0..40_000 {
            let kind = kinds[round % kinds.len()];
            let engine = if g.random_bool(0.5) { "exact" } else { "sample" };
            let mut case = serde_json::json!({"id": "x", "kind": kind, "engine": engine, "samples": 5, "seed": 1});
            for (key, deep) in [("measure", 1), ("y", 1), ("X", 2), ("K", 2), ("L", 2), ("K2", 2), ("L2", 2), ("M", 2)] {
                case[key] = some(g, deep, &share);
            }
            for (key, deep) in [("event", 1), ("tau", 1), ("partition", 2), ("g", 2), ("steps", 3)] {
                case[key] = some(g, deep, &|k| Value::from(k));
            }
            case["f"] = if ["pushforward", "classification"].contains(&kind) { some(g, 1, &|k| Value::from(k)) } else { some(g, 1, &share) };
            // Few random lists are partitions, so help with half of them.
            if g.random_bool(0.5) {
                (case["g"], case["steps"]) = (serde_json::json!([[0], [1]]), serde_json::json!([[[0, 1]], [[0], [1]]]));
            }
            let answer = std::panic::catch_unwind(|| answer_case(&case));
            assert!(answer.is_ok(), "{case}");
            answered += (answer.unwrap()["ok"] == true) as usize;
        }
        assert!(answered > 5_000, "{answered}");
    }
}
