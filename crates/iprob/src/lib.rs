//! Exact probability on finite spaces, with answers that show their working.
//!
//! A space is a list of outcomes with weights ([`Measure`]). Knowing something
//! is a partition of the outcomes ([`AtomSpace`]), and everything else is
//! arithmetic on those: conditional expectation, kernels, martingales, stopping
//! times and the Doob decomposition.
//!
//! Two engines answer the same questions:
//!
//! * the **exact** engine, in [`Rational`] arithmetic, never rounds;
//! * the **sampling** engine in [`sample`] is seeded and multi-threaded, and
//!   reports each estimate **with its standard error**.
//!
//! [`quantity`] has numbers on a space, with events among them, and [`information`] says
//! which points can be told apart. Neither needs any chances. [`mod@nearest`] explains a
//! quantity by the nearest one that is simple enough, which is conditional expectation,
//! regression or a split into main effects and patterns, by what counts as simple.
//!
//! [`arrow`] puts this in one picture: spaces, and Markov kernels as arrows
//! between them, which compose, run side by side and invert. [`mod@given`] is conditional
//! expectation given any arrow out of a space, and [`mod@change`] turns one distribution into
//! another by weights. [`decide`] builds
//! hypothesis tests, sufficient statistics and the comparison of experiments out
//! of those arrows, and [`causal`] keeps a diagram of them that can be edited, to
//! ask what would happen if. [`classes`] looks at all models of one shape at once.
//! [`counts`] says how sure a sample can make you of any of this, [`mod@pool`] lets small
//! groups learn from each other, and
//! [`hidden`] deals with what no data show directly. [`logistic`] has arrows given by a
//! formula instead of a table. [`sketch`] has commutative diagrams, which can be checked
//! and completed. [`gauss`] does for normal distributions what [`arrow`] does for finite
//! spaces, and [`mixed`] has arrows with a finite value and numbers at once.
//! [`regions`] has arrows without chance that cut space into regions, such as decision
//! trees and small neural networks, and [`network`] trains such networks.
//!
//! [`formula`] reads a statistical model written as a formula, and says what it assumes.
//!
//! [`explain()`] gives a conditional probability or mean together with every step
//! that led to it.
//!
//! # Bad input
//!
//! A partition that is not one, a negative weight, masses that do not add to 1,
//! a singular system or a kernel of the wrong size comes back as an [`Error`].
//! Three functions are total instead: [`Measure::mass_of`],
//! [`Measure::indicator`] and [`Measure::expectation`] treat an index outside
//! the space as absent, so `mass_of(&[99])` is 0. Constructors that skip a check
//! say so in their name, such as [`Measure::from_weights_unchecked`].

#![forbid(unsafe_code)]

pub mod arrow;
pub mod bits;
pub mod candidates;
pub mod case;
pub mod causal;
pub mod change;
pub mod classes;
pub mod counts;
pub mod decide;
mod eliminate;
pub mod explain;
pub mod formula;
pub mod gauss;
pub mod given;
pub mod hidden;
pub mod information;
pub mod learner;
mod linear;
pub mod logistic;
pub mod luck;
pub mod mixed;
pub mod nearest;
pub mod network;
pub mod order;
pub mod pool;
pub mod quantity;
pub mod regions;
pub mod sample;
pub mod sketch;
pub mod unseen;

pub use arrow::{Arrow, Inverse, Space};
pub use bits::{Assumption, Bits, Gap};
pub use candidates::{Candidates, Shape};
pub use causal::{adjust, bounds, Bounds, Diagram};
pub use change::{change, reweigh, Change};
pub use classes::{Containment, Independence, ModelClass, Rule};
pub use counts::{adjusted_effect, effect_bounds, fisher, proportion, Counts, Interval};
pub use decide::{compare, most_powerful_test, sufficient, value, Comparison};
pub use case::{answer_case, answer_file, Answer};
pub use explain::{explain, Explanation, Term};
pub use formula::{read, typical_shared, Fitted, Reading, Step};
pub use gauss::{Gauss, GaussComparison, GaussInverse};
pub use given::{given, Given, View};
pub use hidden::{AtMost, HiddenClass, Learned, Meaning};
pub use information::Information;
pub use learner::{check, misfit, unseen, Check, Place};
pub use logistic::{interaction, Input, Logistic, LogisticFit};
pub use luck::Test;
pub use mixed::{Mixed, Moments, Part};
pub use nearest::{effects, nearest, overlap, steps, Family, Nearest, Span, Split};
pub use network::{Case, Layer, LearnedNetwork, Network};
pub use order::{Extra, Group, Order};
pub use pool::{pool, Beta, Chance, Pool};
pub use quantity::{Quantity, Values};
pub use regions::{Cut, Extreme, Piece, Reason, Regions};
pub use sketch::{Filled, Mismatch, Never, Sketch};
pub use unseen::Shortfall;
pub use sample::{
    Estimate, Frequency, SampleStats, VectorStats, sample_estimate, sample_frequency,
    sample_mass, sample_stats, sample_vector_stats,
};

use eliminate::over_one_denominator;
use num_bigint::{BigInt, Sign};
use std::cell::OnceCell;
use std::str::FromStr;
use std::fmt;

/// The one big-rational crate: every exact number in this library is a
/// `BigRational`, and every one that leaves it is printed as `"a/b"`.
pub use num_rational::BigRational as Rational;

/// An integer as a rational, exactly.
pub fn rat_int(i: i64) -> Rational {
    Rational::from_str(&i.to_string()).expect("an integer is a rational")
}

/// A float as a rational, exactly when the float is a dyadic rational.
pub fn rat_float(f: f64) -> Option<Rational> {
    Rational::from_float(f)
}

/// Round the exact binary input to a decimal grid, ties away from zero.
/// Returns None for nonfinite numbers or more than 4096 fractional places.
/// For exact decimal text use iprob_data::number instead.
pub fn rat_rounded(value: f64, places: u32) -> Option<Rational> {
    if places > 4096 {
        return None;
    }
    let scale = BigInt::from(10).pow(places);
    Some(Rational::new(
        (rat_float(value)? * &scale).round().to_integer(),
        scale,
    ))
}

/// Zero, without naming a trait: `Ratio`'s `Default` instance is zero.
pub fn rat_zero() -> Rational {
    Rational::default()
}

/// One, without naming a trait.
pub fn rat_one() -> Rational {
    Rational::from_float(1.0).expect("1 is a dyadic rational")
}

/// The absolute value.
pub fn rat_abs(r: &Rational) -> Rational {
    if *r < rat_zero() {
        -r.clone()
    } else {
        r.clone()
    }
}

/// A rational as a float, to within the rounding of three steps. The length of the
/// fraction does not matter, though its size may be beyond the largest float.
pub fn rat_f64(r: &Rational) -> f64 {
    let float = |x: &num_bigint::BigInt| x.to_string().parse::<f64>().expect("digits are a number");
    let (top, bottom) = (float(r.numer()), float(r.denom()));
    if top.is_finite() && bottom.is_finite() {
        return top / bottom;
    }
    // One of them is beyond the largest float, but their ratio need not be. Keep the
    // leading binary digits of each, and put the powers of 2 back in two halves, so that
    // neither is out of range on its own.
    let lead = |x: &num_bigint::BigInt| {
        let cut = x.bits().saturating_sub(64);
        (float(&(x >> cut)), cut as i64)
    };
    let ((top, a), (bottom, b)) = (lead(r.numer()), lead(r.denom()));
    let twos = (a - b).clamp(-4000, 4000) as i32;
    top / bottom * 2f64.powi(twos / 2) * 2f64.powi(twos - twos / 2)
}

/// The library's error type. Every failure is a statement about the case, not
/// about the arithmetic: a partition that is not a partition, a measure whose
/// masses do not add to one, a singular covariance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A field is missing, has the wrong shape, or holds a bad number.
    Malformed(String),
    /// An atom of the partition is empty.
    EmptyAtom,
    /// The blocks overlap, or some index is not covered.
    NotAPartition(String),
    /// A weight is negative.
    NegativeWeight,
    /// The masses add to something other than 1.
    MassNotOne(Rational),
    /// Two arrays that must have the same length do not.
    SizeMismatch {
        /// The length that was found.
        got: usize,
        /// The length that was required.
        want: usize,
    },
    /// The linear system is singular: no unique best linear predictor.
    Singular,
    /// An index is outside the space.
    IndexOutOfBounds(usize),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Malformed(s) => write!(f, "malformed: {s}"),
            Error::EmptyAtom => write!(f, "an atom of the partition is empty"),
            Error::NotAPartition(s) => write!(f, "not a partition: {s}"),
            Error::NegativeWeight => write!(f, "a weight is negative"),
            Error::MassNotOne(r) => write!(f, "the masses add to {r}, not to 1"),
            Error::SizeMismatch { got, want } => {
                write!(f, "size mismatch: got {got}, want {want}")
            }
            Error::Singular => write!(f, "the system is singular"),
            Error::IndexOutOfBounds(i) => write!(f, "index {i} is outside the space"),
        }
    }
}

impl std::error::Error for Error {}

/// The library's result type.
pub type Result<T> = std::result::Result<T, Error>;

fn size_mismatch<T>(got: usize, want: &[T]) -> Error {
    Error::SizeMismatch {
        got,
        want: want.len(),
    }
}

// ---------------------------------------------------------------- σ-algebras

/// A finite σ-algebra given by its atoms: a partition of the outcomes `0..n`.
/// The atoms are the blocks of the partition, listed in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtomSpace {
    atoms: Vec<Vec<usize>>,
    n: usize,
}

impl AtomSpace {
    /// Build a σ-algebra from a partition of `0..n`. Fails when a block is
    /// empty, when two blocks share an index, or when an index is missing.
    pub fn new(partition: &[Vec<usize>]) -> Result<Self> {
        if partition.is_empty() {
            return Err(Error::NotAPartition("the partition is empty".into()));
        }
        let n = partition
            .iter()
            .flatten()
            .copied()
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let mut seen = vec![false; n];
        for (k, atom) in partition.iter().enumerate() {
            if atom.is_empty() {
                return Err(Error::EmptyAtom);
            }
            for &i in atom {
                if i >= n {
                    return Err(Error::IndexOutOfBounds(i));
                }
                if seen[i] {
                    return Err(Error::NotAPartition(format!("atom {} twice", i)));
                }
                seen[i] = true;
            }
            let _ = k;
        }
        if !seen.iter().all(|&s| s) {
            return Err(Error::NotAPartition("an index is not covered".into()));
        }
        Ok(Self {
            atoms: partition.to_vec(),
            n,
        })
    }

    /// The atoms, in order.
    pub fn atoms(&self) -> &[Vec<usize>] {
        &self.atoms
    }

    /// The number of outcomes.
    pub fn n(&self) -> usize {
        self.n
    }

    /// The index of the atom containing `i`.
    pub fn atom_of(&self, i: usize) -> usize {
        self.atoms
            .iter()
            .position(|a| a.contains(&i))
            .unwrap_or_else(|| panic!("atom_of: index {i} is not covered"))
    }

    /// One σ-algebra refines the other: `finer` refines `self` when
    /// every atom of `self` is a union of atoms of `finer`, i.e. when
    /// `self ⊆ finer`. This is exactly the test the `filtration`
    /// case kind applies to consecutive steps of a filtration.
    pub fn refine(&self, finer: &AtomSpace) -> bool {
        for atom in &self.atoms {
            let mut covered = 0usize;
            for other in &finer.atoms {
                let inter = other.iter().filter(|&&i| atom.contains(&i)).count();
                if inter == 0 {
                    continue;
                }
                if inter != other.len() {
                    // `other` sticks out of `atom`: `atom` is not a union of them
                    return false;
                }
                covered += inter;
            }
            if covered != atom.len() {
                return false;
            }
        }
        true
    }
}

/// The σ-algebra a measurable function generates: its atoms are the fibres of
/// `f`, in order of first appearance.
pub fn classification(f: &[usize]) -> AtomSpace {
    let top = f.iter().max().map(|&m| m + 1).unwrap_or(0);
    let mut label: Vec<Option<usize>> = vec![None; top];
    let mut atoms: Vec<Vec<usize>> = Vec::new();
    for (i, &v) in f.iter().enumerate() {
        let idx = match label[v] {
            Some(k) => k,
            None => {
                label[v] = Some(atoms.len());
                atoms.push(Vec::new());
                atoms.len() - 1
            }
        };
        atoms[idx].push(i);
    }
    // A non-empty f always yields a partition; `new` re-checks it.
    AtomSpace::new(&atoms).unwrap_or(AtomSpace {
        atoms,
        n: f.len(),
    })
}

/// A measurable function into a finite target: `f` is constant on each atom of
/// `space`.
#[cfg(test)]
pub(crate) fn is_measurable(f: &[usize], space: &AtomSpace) -> bool {
    if f.len() != space.n() {
        return false;
    }
    space.atoms().iter().all(|atom| {
        atom.iter()
            .map(|&i| f[i])
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            == 1
    })
}

// -------------------------------------------------------------- measures

/// A measure: non-negative weights on the outcomes. [`Measure::new`] requires a
/// total mass of 1. [`Measure::from_weights_unchecked`] does not, and then every
/// answer is computed from the raw weights, `Σ μᵢ fᵢ`, without dividing by the
/// total.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measure {
    weights: Vec<Rational>,
}

impl Measure {
    /// Build a measure from weights, requiring non-negativity and total mass 1.
    pub fn new(weights: &[Rational]) -> Result<Self> {
        if weights.iter().any(|w| *w < rat_zero()) {
            return Err(Error::NegativeWeight);
        }
        let total: Rational = weights.iter().sum();
        if total != rat_one() {
            return Err(Error::MassNotOne(total));
        }
        Ok(Self {
            weights: weights.to_vec(),
        })
    }

    /// Build a measure without checking the weights. If they do not add to 1, both
    /// engines still answer `Σ μᵢ fᵢ`: the sampling engine draws from the
    /// normalised distribution and scales by the total mass.
    pub fn from_weights_unchecked(weights: Vec<Rational>) -> Self {
        Self { weights }
    }

    /// The same measure with the total mass divided out.
    pub fn normalized(weights: &[Rational]) -> Result<Self> {
        let total: Rational = weights.iter().sum();
        if total == rat_zero() {
            return Err(Error::MassNotOne(total));
        }
        Ok(Self {
            weights: weights.iter().map(|w| w / &total).collect(),
        })
    }

    /// The masses μᵢ of the outcomes, in order: entry `i` is the mass of
    /// outcome `i`. They need not add to 1 — see [`Measure::from_weights_unchecked`].
    pub fn weights(&self) -> &[Rational] {
        &self.weights
    }

    /// The number of outcomes, n.
    pub fn n(&self) -> usize {
        self.weights.len()
    }

    /// The mass of an event: the sum of the weights of its outcomes. An event is a set, so
    /// an outcome that is named twice counts once.
    pub fn mass_of(&self, event: &[usize]) -> Rational {
        let mass = |event: &[usize]| event.iter().filter_map(|&i| self.weights.get(i)).sum();
        if event.windows(2).all(|w| w[0] < w[1]) {
            return mass(event); // as the atoms of a partition mostly are
        }
        let mut once = event.to_vec();
        once.sort_unstable();
        once.dedup();
        mass(&once)
    }

    /// Every outcome a partition names must be an outcome of the space. A
    /// partition of a larger space is a well-formed `AtomSpace` on its own, so
    /// the check lives here rather than in the constructor: the answer is then
    /// an error, not a panic on an out-of-range index.
    fn names_only(&self, atoms: &[Vec<usize>]) -> Result<()> {
        for atom in atoms {
            for &i in atom {
                if i >= self.weights().len() {
                    return Err(Error::Malformed(format!(
                        "the partition names outcome {i} of a space of {n} outcomes",
                        n = self.weights().len()
                    )));
                }
            }
        }
        Ok(())
    }

    /// The expectation `E[f] = Σ_i μ_i f_i`.
    pub fn expectation(&self, f: &[Rational]) -> Rational {
        f.iter()
            .enumerate()
            .map(|(i, x)| match self.weights.get(i) {
                Some(w) => w * x,
                None => rat_zero(),
            })
            .sum()
    }

    /// The indicator of an event as a function on the atoms.
    pub fn indicator(&self, event: &[usize]) -> Vec<Rational> {
        let mut out = vec![rat_zero(); self.n()];
        for &i in event {
            if let Some(slot) = out.get_mut(i) {
                *slot = rat_one();
            }
        }
        out
    }

    /// The total mass of the weights: 1 unless the measure was built unchecked.
    pub fn total_mass(&self) -> f64 {
        self.weights.iter().map(rat_f64).sum()
    }

    /// The cumulative distribution of the measure, as floats, for the sampling
    /// engine's inverse-CDF draws. It is the distribution of the *normalised*
    /// measure: a draw lands on atom `j` with probability `μⱼ / Σμ`.
    pub fn cdf(&self) -> Vec<f64> {
        let total = self.total_mass();
        let scale = if total > 0.0 { 1.0 / total } else { 0.0 };
        let mut out = Vec::with_capacity(self.n());
        let mut acc = 0.0f64;
        for w in &self.weights {
            acc += rat_f64(w);
            out.push(acc * scale);
        }
        out
    }
}

/// The distribution of a random variable: the measure pushed forward along `f`.
/// Entry `k` is the mass of `{f = k}`.
pub fn pushforward(mu: &Measure, f: &[usize]) -> Vec<Rational> {
    let values = f.iter().max().map(|&m| m + 1).unwrap_or(0);
    let mut out = vec![rat_zero(); values];
    for (i, &k) in f.iter().enumerate() {
        if let (Some(slot), Some(w)) = (out.get_mut(k), mu.weights().get(i)) {
            *slot += w;
        }
    }
    out
}

/// The mean vector and the covariance matrix of a vector of random variables. The
/// covariance is positive semi-definite.
/// `xs[a]` is variable `a` over the atoms.
pub fn moments(mu: &Measure, xs: &[Vec<Rational>]) -> Result<(Vec<Rational>, Vec<Vec<Rational>>)> {
    let n = mu.n();
    for (a, x) in xs.iter().enumerate() {
        if x.len() != n {
            return Err(Error::SizeMismatch {
                got: x.len(),
                want: n,
            }
            .with_variable(a));
        }
    }
    let means: Vec<Rational> = xs.iter().map(|x| mu.expectation(x)).collect();
    let cent: Vec<Vec<Rational>> = xs
        .iter()
        .zip(means.iter())
        .map(|(x, m)| x.iter().map(|v| v - m).collect())
        .collect();
    let k = xs.len();
    let mut cov = vec![vec![rat_zero(); k]; k];
    for (i, w) in mu.weights().iter().enumerate() {
        for a in 0..k {
            for b in a..k {
                let term = w * &cent[a][i] * &cent[b][i];
                cov[a][b] += &term;
                if b != a {
                    cov[b][a] += &term;
                }
            }
        }
    }
    Ok((means, cov))
}

// ------------------------------------------------------- conditioning

/// E[f | G]: the conditional expectation as the orthogonal projection of `f`
/// onto the G-measurable functions — a vector constant on each atom of `G`.
/// An atom of zero mass gets 0. [`given()`] is the general form, for any view of the space.
pub fn conditional_expectation(
    mu: &Measure,
    f: &[Rational],
    g: &AtomSpace,
) -> Result<Vec<Rational>> {
    if f.len() != mu.n() {
        return Err(size_mismatch(f.len(), mu.weights()));
    }
    mu.names_only(g.atoms())?;
    let mut out = Vec::with_capacity(g.atoms().len());
    for atom in g.atoms() {
        let mass = mu.mass_of(atom);
        let value = if mass == rat_zero() {
            rat_zero()
        } else {
            atom.iter()
                .map(|i| &mu.weights()[*i] * &f[*i])
                .sum::<Rational>()
                / mass
        };
        out.push(value);
    }
    Ok(out)
}

/// The projection matrix in its density form:
/// `P[i][j] = 1/μ(atom(i))` when `i` and `j` lie in the same atom of `G`, and 0
/// otherwise. Applied to the *density* `μ ∘ f` it gives
/// [`conditional_expectation`], `(P (μ∘f))_i = Σ_{j∈atom} μ_j f_j / μ(atom)`.
/// Applied to `f` itself it gives the atom sum rescaled by `1/μ(atom)`, which is
/// `E[f | G]` exactly when every outcome has weight 1, so that each atom has mass
/// equal to its size. For any other measure, use [`conditional_expectation`].
pub(crate) fn projection_matrix(mu: &Measure, g: &AtomSpace) -> Vec<Vec<Rational>> {
    let n = mu.n();
    // an out-of-range atom index would index past `p`; skip it rather than panic
    if g.atoms().iter().flatten().any(|&i| i >= n) {
        return vec![vec![rat_zero(); n]; n];
    }
    let mut p = vec![vec![rat_zero(); n]; n];
    for atom in g.atoms() {
        let mass = mu.mass_of(atom);
        if mass == rat_zero() {
            continue;
        }
        let inv = rat_one() / mass;
        for &i in atom {
            for &j in atom {
                p[i][j] = inv.clone();
            }
        }
    }
    p
}

/// The L²(μ) projection onto the G-measurable functions: `P[i][j] =
/// μ_j / μ(atom(i))` when `i` and `j` lie in the same atom of `G`, and 0
/// otherwise, so that `P f = E[f | G]` for every `f` and every measure. The two
/// matrices agree exactly when every outcome has weight 1.
#[cfg(test)]
pub(crate) fn projection_matrix_l2(mu: &Measure, g: &AtomSpace) -> Vec<Vec<Rational>> {
    let n = mu.n();
    let mut p = vec![vec![rat_zero(); n]; n];
    for atom in g.atoms() {
        let mass = mu.mass_of(atom);
        if mass == rat_zero() {
            continue;
        }
        for &i in atom {
            for &j in atom {
                if let (Some(w), Some(row)) = (mu.weights().get(j), p.get_mut(i)) {
                    if let Some(slot) = row.get_mut(j) {
                        *slot = w.clone() / &mass;
                    }
                }
            }
        }
    }
    p
}

// ---------------------------------------------------- the best predictor

/// The best linear predictor of `y` from `X` and the error of it, which is the
/// Schur complement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blp {
    /// The constant term of the best linear predictor.
    pub alpha: Rational,
    /// The coefficient on each predictor, in the order the predictors are given.
    pub beta: Vec<Rational>,
    /// The *expectation of the residual*, `E[Y − (α + β·X)]`, not its square:
    /// zero under a normalised measure, which is the orthogonality the projection
    /// is named for, and 7228/870221 on the grid whose measure sums to 101/100.
    /// It is 0 for a measure of total mass 1. It is not the mean squared error.
    pub error: Rational,
}

/// The mean squared error the best linear predictor leaves,
/// `E[(y − α − β·X)²]` under the measure as given — the Schur complement of the
/// covariance matrix. [`Blp::error`] is a different quantity: the expectation of
/// the residual itself, not of its square.
#[cfg(test)]
pub(crate) fn blp_mean_squared_error(
    mu: &Measure,
    y: &[Rational],
    xs: &[Vec<Rational>],
) -> Result<Rational> {
    let blp = best_linear_predictor(mu, y, xs)?;
    let n = mu.n();
    let squared: Vec<Rational> = (0..n)
        .map(|k| {
            let resid = &y[k]
                - &blp.alpha
                - blp
                    .beta
                    .iter()
                    .enumerate()
                    .map(|(a, b)| b * &xs[a][k])
                    .sum::<Rational>();
            resid.clone() * &resid
        })
        .collect();
    Ok(mu.expectation(&squared))
}

/// The best linear predictor of `y` from `X`: `alpha + beta · X`, with
/// [`Blp::error`] the expectation of the residual it leaves.
pub fn best_linear_predictor(
    mu: &Measure,
    y: &[Rational],
    xs: &[Vec<Rational>],
) -> Result<Blp> {
    let n = mu.n();
    if y.len() != n {
        return Err(size_mismatch(y.len(), mu.weights()));
    }
    let (means, cov) = moments(mu, xs)?;
    let my = mu.expectation(y);
    let sxy: Vec<Vec<Rational>> = means
        .iter()
        .enumerate()
        .map(|(a, _)| {
            mu.weights()
                .iter()
                .enumerate()
                .map(|(k, w)| w * &(&xs[a][k] - &means[a]) * &(&y[k] - &my))
                .sum()
        })
        .map(|both| vec![both])
        .collect();
    let (beta, _) = linear::solve(&cov, &sxy, 1).filter(|(_, rank)| *rank == xs.len()).ok_or(Error::Singular)?;
    let beta = beta.concat();
    let alpha = my - beta
        .iter()
        .zip(means.iter())
        .map(|(b, m)| b * m)
        .sum::<Rational>();
    let resid: Vec<Rational> = (0..n)
        .map(|k| {
            &y[k]
                - &alpha
                - beta
                    .iter()
                    .enumerate()
                    .map(|(a, b)| b * &xs[a][k])
                    .sum::<Rational>()
        })
        .collect();
    // The expectation of the residual, not of its square: with a normalised
    // measure that is 0, which is the orthogonality the projection is named for,
    // unlike the mean squared error.
    let error = mu.expectation(&resid);
    Ok(Blp {
        alpha,
        beta,
        error,
    })
}

impl Error {
    fn with_variable(self, a: usize) -> Error {
        match self {
            Error::SizeMismatch { got, want } => Error::Malformed(format!(
                "variable {a} has {got} entries, the space has {want}"
            )),
            other => other,
        }
    }
}

// ------------------------------------------------------------- kernels

/// A stochastic kernel: a matrix with non-negative entries whose rows sum
/// to 1. The Kleisli composite is the matrix product.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    rows: Vec<Vec<Rational>>,
}

impl Kernel {
    /// Build a kernel, requiring non-negative entries and rows of mass 1.
    pub fn new(rows: &[Vec<Rational>]) -> Result<Self> {
        if rows.is_empty() || rows[0].is_empty() {
            return Err(Error::Malformed("the kernel is empty".into()));
        }
        let w = rows[0].len();
        for row in rows {
            if row.len() != w {
                return Err(Error::Malformed("ragged kernel".into()));
            }
            if row.iter().any(|x| *x < rat_zero()) {
                return Err(Error::NegativeWeight);
            }
            let total: Rational = row.iter().sum();
            if total != rat_one() {
                return Err(Error::MassNotOne(total));
            }
        }
        Ok(Self {
            rows: rows.to_vec(),
        })
    }

    /// Build a kernel without checking the row sums.
    pub fn from_rows_unchecked(rows: Vec<Vec<Rational>>) -> Self {
        Self { rows }
    }

    /// The rows of the matrix, each in order.
    pub fn rows(&self) -> &[Vec<Rational>] {
        &self.rows
    }

    /// The number of rows.
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    /// The number of columns, equal to the length of every row.
    pub fn n_cols(&self) -> usize {
        self.rows.first().map(|r| r.len()).unwrap_or(0)
    }

    /// The identity kernel on `size` outcomes.
    pub fn identity(size: usize) -> Self {
        Self {
            rows: (0..size)
                .map(|i| {
                    (0..size)
                        .map(|j| if i == j { rat_one() } else { rat_zero() })
                        .collect()
                })
                .collect(),
        }
    }

    /// The Kleisli composite: matrix product. `self` is n×a, `other` a×b.
    pub fn compose(&self, other: &Kernel) -> Result<Kernel> {
        if self.n_cols() != other.n_rows() {
            return Err(Error::SizeMismatch {
                got: other.n_rows(),
                want: self.n_cols(),
            });
        }
        // Past this, unrelated denominators can cost more together than the sums do.
        const MOST_BITS: u64 = 8192;
        let (between, width) = (other.n_rows(), other.n_cols());
        let some = |v: &BigInt| v.sign() != Sign::NoSign;
        // The rows of `other` in whole numbers, each made when it is first needed.
        let whole: Vec<OnceCell<_>> = vec![OnceCell::new(); between];
        let row = |row: &Vec<Rational>| -> Vec<Rational> {
            let steps: Vec<(usize, &Rational)> = row[..between].iter().enumerate().filter(|(_, p)| some(p.numer())).collect();
            // Adding fractions means reducing each sum. Whole numbers are reduced once, at the end.
            let in_whole_numbers = || {
                let next: Vec<&(Vec<BigInt>, BigInt)> = steps
                    .iter()
                    .map(|&(t, _)| whole[t].get_or_init(|| over_one_denominator(&other.rows[t][..width], MOST_BITS)).as_ref())
                    .collect::<Option<_>>()?;
                let shares: Vec<Rational> =
                    steps.iter().zip(&next).map(|((_, p), (_, under))| Rational::new(p.numer().clone(), p.denom() * under)).collect();
                let (shares, under) = over_one_denominator(&shares, MOST_BITS)?;
                let mut totals = vec![BigInt::default(); width];
                for (share, (values, _)) in shares.iter().zip(next) {
                    for (total, v) in totals.iter_mut().zip(values).filter(|(_, v)| some(v)) {
                        *total += share * v;
                    }
                }
                Some(totals.into_iter().map(|n| if some(&n) { Rational::new(n, under.clone()) } else { rat_zero() }).collect())
            };
            // That only pays if there is something to add up, unlike in a function that takes few
            // points to the same place.
            let products = || steps.iter().map(|&(t, _)| other.rows[t][..width].iter().filter(|q| some(q.numer())).count()).sum::<usize>();
            let adds_up = steps.len() > 2 && products() > width;
            if let Some(out) = adds_up.then(in_whole_numbers).flatten() {
                return out;
            }
            let mut totals = vec![rat_zero(); width];
            for (t, p) in steps {
                for (total, q) in totals.iter_mut().zip(&other.rows[t][..width]).filter(|(_, q)| some(q.numer())) {
                    if some(total.numer()) {
                        *total += p * q;
                    } else {
                        *total = p * q;
                    }
                }
            }
            totals
        };
        Ok(Kernel { rows: self.rows.iter().map(row).collect() })
    }

    /// Push a measure through the kernel: `out[j] = Σ_i μ_i K[i][j]`.
    pub fn apply(&self, mu: &Measure) -> Result<Vec<Rational>> {
        if mu.n() != self.n_rows() {
            return Err(size_mismatch(mu.n(), &self.rows));
        }
        Ok((0..self.n_cols())
            .map(|j| {
                mu.weights()
                    .iter()
                    .enumerate()
                    .map(|(i, w)| w * &self.rows[i][j])
                    .sum()
            })
            .collect())
    }
}

/// The Kronecker (block) product of two matrices.
pub(crate) fn kron(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> Vec<Vec<Rational>> {
    let (n, m) = (a.len(), b.len());
    let (p, q) = (a.first().map(|r| r.len()).unwrap_or(0), b.first().map(|r| r.len()).unwrap_or(0));
    let mut out = vec![vec![rat_zero(); p * q]; n * m];
    for i in 0..n {
        for j in 0..p {
            for k in 0..m {
                for l in 0..q {
                    out[i * m + k][j * q + l] = &a[i][j] * &b[k][l];
                }
            }
        }
    }
    out
}

/// The laws of kernel composition, as functions you can test.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct KernelLaws {
    /// `max |K L L₂ − K (L L₂)|`: associativity of composition.
    pub assoc_err: Rational,
    /// `max |K I − K|` and `max |I K − K|`: the identity kernel is a unit.
    pub unit_err: Rational,
    /// `max |(K × K₂)(L × L₂) − (K L) × (K₂ L₂)|`: the interchange law.
    pub interchange_err: Rational,
    /// A flag, not an error: 1 when every entry of `K` is 0 or 1, i.e. when `K`
    /// is a deterministic map and the copy law applies.
    pub copy_comm_err: Rational,
}

fn max_abs_diff(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> Rational {
    let mut worst = rat_zero();
    for (ra, rb) in a.iter().zip(b.iter()) {
        for (x, y) in ra.iter().zip(rb.iter()) {
            let d = rat_abs(&(x - y));
            if d > worst {
                worst = d;
            }
        }
    }
    worst
}

/// The matrix product, or `None` when the shapes do not compose: `a` is n×p and
/// `b` is q×m, and the product exists only when `p == q`.
fn mul_opt(a: &[Vec<Rational>], b: &[Vec<Rational>]) -> Option<Vec<Vec<Rational>>> {
    let n = a.len();
    let p = a.first().map(|r| r.len()).unwrap_or(0);
    if b.len() != p {
        return None;
    }
    let m = b.first().map(|r| r.len()).unwrap_or(0);
    Some(
        (0..n)
            .map(|i| {
                (0..m)
                    .map(|j| {
                        (0..b.len())
                            .map(|t| &a[i][t] * &b[t][j])
                            .sum::<Rational>()
                    })
                    .collect()
            })
            .collect(),
    )
}

/// The residual of a law whose two sides may both fail to compose: a law with
/// nothing to compare contributes no residual.
fn residual(
    lhs: Option<Vec<Vec<Rational>>>,
    rhs: Option<Vec<Vec<Rational>>>,
) -> Rational {
    match (lhs, rhs) {
        (Some(x), Some(y)) => max_abs_diff(&x, &y),
        _ => rat_zero(),
    }
}

/// Associativity of composition: the residual of `K(L L₂) = (K L) L₂`.
pub(crate) fn associativity(k: &Kernel, l: &Kernel, l2: &Kernel) -> Rational {
    let (kr, lr, l2r) = (k.rows(), l.rows(), l2.rows());
    let lhs = mul_opt(lr, l2r).as_ref().and_then(|m| mul_opt(kr, m));
    let rhs = mul_opt(kr, lr).as_ref().and_then(|m| mul_opt(m, l2r));
    residual(lhs, rhs)
}

/// The unit law: the residual of `K I = K = I K`.
pub(crate) fn unit_law(k: &Kernel) -> Rational {
    let ia = Kernel::identity(k.n_cols());
    let inn = Kernel::identity(k.n_rows());
    let left = mul_opt(k.rows(), ia.rows())
        .map(|m| max_abs_diff(&m, k.rows()))
        .unwrap_or_else(rat_zero);
    let right = mul_opt(inn.rows(), k.rows())
        .map(|m| max_abs_diff(&m, k.rows()))
        .unwrap_or_else(rat_zero);
    if right > left {
        right
    } else {
        left
    }
}

/// The interchange law: `(K × K₂)(L × L₂) = (K L) × (K₂ L₂)`.
pub(crate) fn interchange(k: &Kernel, l: &Kernel, k2: &Kernel, l2: &Kernel) -> Rational {
    let kl = mul_opt(k.rows(), l.rows());
    let k2l2 = mul_opt(k2.rows(), l2.rows());
    let lhs = mul_opt(&kron(k.rows(), k2.rows()), &kron(l.rows(), l2.rows()));
    let rhs = match (kl, k2l2) {
        (Some(a), Some(b)) => Some(kron(&a, &b)),
        _ => None,
    };
    residual(lhs, rhs)
}

/// The copy flag: 1 when every entry of `K` is 0 or 1.
pub(crate) fn copy_flag(k: &Kernel) -> Rational {
    let deterministic = k
        .rows()
        .iter()
        .flatten()
        .all(|x| *x == rat_zero() || *x == rat_one());
    if deterministic {
        rat_one()
    } else {
        rat_zero()
    }
}

/// All four laws at once, as the `kernel_laws` case kind answers them.
///
/// It takes four kernels because the interchange law
/// `(K × L)(K' × L') = KK' × LL'` needs four.
pub(crate) fn kernel_laws(k: &Kernel, l: &Kernel, k2: &Kernel, l2: &Kernel) -> KernelLaws {
    KernelLaws {
        assoc_err: associativity(k, l, l2),
        unit_err: unit_law(k),
        interchange_err: interchange(k, l, k2, l2),
        copy_comm_err: copy_flag(k),
    }
}

// ------------------------------------------------------------- filtrations

/// A filtration: an increasing chain of σ-algebras on the same space. Each step is given by its atoms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filtration {
    steps: Vec<AtomSpace>,
}

impl Filtration {
    /// Build a filtration from a list of partitions of `0..n`. For what [`Information`]
    /// tells at each step, that is `information.atoms().atoms().to_vec()`.
    pub fn new(steps: &[Vec<Vec<usize>>]) -> Result<Self> {
        let built: Vec<AtomSpace> = steps
            .iter()
            .enumerate()
            .map(|(t, s)| {
                AtomSpace::new(s)
                    .map_err(|e| Error::Malformed(format!("step {t}: {e}")))
            })
            .collect::<Result<_>>()?;
        if let Some(first) = built.first() {
            let n = first.n();
            for (t, s) in built.iter().enumerate().skip(1) {
                if s.n() != n {
                    return Err(Error::Malformed(format!(
                        "step {t} has {} outcomes, step 0 has {n}",
                        s.n()
                    )));
                }
            }
        }
        Ok(Self { steps: built })
    }

    /// The σ-algebras F₀ ⊆ F₁ ⊆ …, each as a partition of the outcomes into
    /// atoms, in increasing order of refinement.
    pub fn steps(&self) -> &[AtomSpace] {
        &self.steps
    }

    /// The number of steps in the filtration.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// True when the filtration has no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// True when every step is contained in the next: each atom of `F_t` is a
    /// union of atoms of `F_{t+1}`.
    pub fn increasing(&self) -> bool {
        self.steps
            .windows(2)
            .all(|w| w[0].refine(&w[1]))
    }
}

/// E[v | atoms], as a vector over the outcomes: constant on each atom, the
/// mass-weighted average on it.
fn condition_on(mu: &Measure, v: &[Rational], atoms: &[Vec<usize>]) -> Vec<Rational> {
    let mut out = vec![rat_zero(); mu.n()];
    for atom in atoms {
        let mass = mu.mass_of(atom);
        let value = if mass == rat_zero() {
            rat_zero()
        } else {
            atom.iter()
                .filter_map(|&i| {
                    mu.weights().get(i).zip(v.get(i)).map(|(w, x)| w * x)
                })
                .sum::<Rational>()
                / mass
        };
        for &i in atom {
            if let Some(slot) = out.get_mut(i) {
                *slot = value.clone();
            }
        }
    }
    out
}

// ------------------------------------------------------------ martingales

/// The result of a martingale test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MartingaleReport {
    /// The worst `|E[M_{t+1} | F_t] − M_t|` over every step and every outcome that can occur.
    pub max_residual: Rational,
    /// True when every residual is zero, i.e. when `M` is a martingale.
    pub is_martingale: bool,
}

/// Is `M` a martingale for `f`? `M[t]` is the value at time `t` over the
/// outcomes; the residual is `|E[M_{t+1} | F_t] − M_t|`, worst over all steps
/// and all outcomes that can occur.
pub fn martingale_test(
    mu: &Measure,
    m: &[Vec<Rational>],
    f: &Filtration,
) -> Result<MartingaleReport> {
    let n = mu.n();
    for (t, row) in m.iter().enumerate() {
        if row.len() != n {
            return Err(Error::SizeMismatch {
                got: row.len(),
                want: n,
            }
            .with_variable(t));
        }
    }
    if m.len() > f.len() + 1 {
        return Err(Error::SizeMismatch {
            got: m.len(),
            want: f.len() + 1,
        });
    }
    let mut worst = rat_zero();
    for t in 0..m.len().saturating_sub(1) {
        let cond = condition_on(mu, &m[t + 1], f.steps()[t].atoms());
        for i in (0..n).filter(|&i| mu.weights()[i] != rat_zero()) {
            let d = rat_abs(&(&cond[i] - &m[t][i]));
            if d > worst {
                worst = d;
            }
        }
    }
    let is_martingale = worst == rat_zero();
    Ok(MartingaleReport {
        max_residual: worst,
        is_martingale,
    })
}

// ---------------------------------------------------------- stopping times

/// The law of a stopping time and its expectation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoppingReport {
    /// Entry `k` is `P(τ = k)`, for `k = 0..max(τ)`.
    pub distribution: Vec<Rational>,
    /// `E[τ] = Σ_k k · P(τ = k)`, in rational arithmetic.
    pub mean: Rational,
}

/// The law of `τ` and `E[τ]`.
pub fn stopping_time(mu: &Measure, tau: &[usize]) -> Result<StoppingReport> {
    if tau.len() != mu.n() {
        return Err(size_mismatch(tau.len(), mu.weights()));
    }
    let top = tau.iter().max().copied().unwrap_or(0);
    let mut dist = vec![rat_zero(); top + 1];
    for (i, &k) in tau.iter().enumerate() {
        dist[k] += &mu.weights()[i];
    }
    let mean: Rational = dist
        .iter()
        .enumerate()
        .map(|(k, p)| p * &rat_int(k as i64))
        .sum();
    Ok(StoppingReport {
        distribution: dist,
        mean,
    })
}

// --------------------------------------------------------- the Doob parts

/// The Doob decomposition `M = M_0 + A + N` with `A` predictable and `N` a
/// martingale: `A_t = Σ_{s≤t} (E[M_s | F_{s−1}] − M_{s−1})`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DoobParts {
    /// The initial value `M_0`, one entry per outcome.
    pub initial: Vec<Rational>,
    /// `A_1..A_T`, one row per step.
    pub predictable: Vec<Vec<Rational>>,
    /// `N_t = M_t − M_0 − A_t`, one row per step.
    pub martingale: Vec<Vec<Rational>>,
}

impl DoobParts {
    /// The rows the `doob` case kind answers with: `M_0`, then `A_1..A_T`, then
    /// `N_1..N_T` — `2T+1` rows in all.
    pub fn rows(&self) -> Vec<Vec<Rational>> {
        let mut rows = vec![self.initial.clone()];
        rows.extend(self.predictable.iter().cloned());
        rows.extend(self.martingale.iter().cloned());
        rows
    }
}

/// The Doob decomposition of `M` along the filtration `f`.
pub fn doob(mu: &Measure, m: &[Vec<Rational>], f: &Filtration) -> Result<DoobParts> {
    if m.is_empty() {
        return Err(Error::Malformed("the process is empty".into()));
    }
    let n = mu.n();
    for (t, row) in m.iter().enumerate() {
        if row.len() != n {
            return Err(Error::SizeMismatch {
                got: row.len(),
                want: n,
            }
            .with_variable(t));
        }
    }
    if m.len() - 1 > f.len() {
        return Err(Error::SizeMismatch {
            got: m.len() - 1,
            want: f.len(),
        });
    }
    let mut acc = vec![rat_zero(); n];
    let mut rows_a: Vec<Vec<Rational>> = Vec::new();
    let mut rows_n: Vec<Vec<Rational>> = Vec::new();
    for t in 1..m.len() {
        let cond = condition_on(mu, &m[t], f.steps()[t - 1].atoms());
        for i in 0..n {
            let step = &cond[i] - &m[t - 1][i];
            acc[i] += step;
        }
        rows_a.push(acc.clone());
        rows_n.push(
            (0..n)
                .map(|i| &m[t][i] - &m[0][i] - &acc[i])
                .collect(),
        );
    }
    Ok(DoobParts {
        initial: m[0].clone(),
        predictable: rows_a,
        martingale: rows_n,
    })
}
// ---------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    /// Shapes used in several tests.
    type Matrix = Vec<Vec<Rational>>;
    type Atoms = Vec<Vec<usize>>;

    /// One `best_linear_predictor` case: its id, the measure, the target, the
    /// predictors, the residual the case expects and the squared residual the
    /// decimal figures stand for.
    type BlpCase<'a> = (
        &'a str,
        Vec<Rational>,
        Vec<Rational>,
        Matrix,
        Vec<Rational>,
        Rational,
    );

    fn r(s: &str) -> Rational {
        Rational::from_str(s).unwrap()
    }

    fn rats(v: &[&str]) -> Vec<Rational> {
        v.iter().map(|s| r(s)).collect()
    }

    /// Eight outcomes whose weights add to 101/100, to exercise the raw-weight
    /// answers of [`Measure::from_weights_unchecked`]. The same
    /// weights with 1/10 in first place add to 1. `f` is 0 on that
    /// outcome, so both give the same expectation but a different variance.
    fn grid() -> (Measure, Vec<Rational>, Vec<usize>) {
        let mu = Measure::from_weights_unchecked(rats(&[
            "11/100", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]));
        let rev = rats(&["0", "2", "10", "10", "0", "2", "10", "10"]);
        let stage = vec![0, 1, 2, 3, 0, 1, 2, 3];
        (mu, rev, stage)
    }

    /// The two grids differ in total mass and variance, not in expectation.
    #[test]
    fn the_perturbed_first_mass_leaves_the_expectation_alone() {
        let (mu, rev, _) = grid();
        let every: Vec<usize> = (0..mu.n()).collect();
        assert_eq!(mu.expectation(&mu.indicator(&every)), r("101/100"));
        assert_eq!(mu.expectation(&rev), r("167/50"));

        let unit = Measure::new(&rats(&[
            "1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]))
        .unwrap();
        assert_eq!(
            unit.expectation(&unit.indicator(&every)),
            r("1"),
            "the unit grid sums to 1"
        );
        assert_eq!(unit.expectation(&rev), r("167/50"));

        let one: Vec<Vec<Rational>> = vec![rev.clone()];
        let (mp, cp) = moments(&unit, &one).unwrap();
        let (mf, cf) = moments(&mu, &one).unwrap();
        assert_eq!(mp[0], r("167/50"));
        assert_eq!(mf[0], r("167/50"));
        assert_eq!(cp[0][0], r("34811/2500"), "Var under the unit measure");
        assert_eq!(
            cf[0][0],
            r("3508989/250000"),
            "Var under the fixture's, 101/100 total"
        );
        assert!(cf[0][0] > cp[0][0]);
    }

    #[test]
    fn atoms_and_classification() {
        let space = AtomSpace::new(&[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert_eq!(space.atoms(), &vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        assert_eq!(space.n(), 8);
        assert!(AtomSpace::new(&[vec![0], vec![0]]).is_err());
        assert!(AtomSpace::new(&[vec![0, 2]]).is_err());

        let (_, _, stage) = grid();
        let fibres = classification(&stage);
        assert_eq!(
            fibres.atoms(),
            &vec![vec![0, 4], vec![1, 5], vec![2, 6], vec![3, 7]]
        );
        // the stage function is measurable exactly on the algebra it generates
        let coarser = AtomSpace::new(&[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert!(!is_measurable(&stage, &coarser));
        assert!(is_measurable(&stage, &fibres));
        // `a.refine(b)`: b is finer than a, i.e. every atom of a is a union
        // of atoms of b. The stage partition and the device partition cross each
        // other, so neither refines the other; singletons refine everything.
        assert!(!fibres.refine(&coarser));
        assert!(!coarser.refine(&fibres));
        let singletons = AtomSpace::new(&(0..8).map(|i| vec![i]).collect::<Vec<_>>()).unwrap();
        assert!(coarser.refine(&singletons));
        assert!(fibres.refine(&singletons));
        assert!(!singletons.refine(&coarser));
    }

    #[test]
    fn measure_mass_and_expectation() {
        let (mu, rev, _) = grid();
        assert_eq!(mu.mass_of(&[2, 6]), r("1/10"));
        assert_eq!(mu.expectation(&rev), r("167/50"));
        // E is linear
        let two: Vec<Rational> = rev.iter().map(|x| x * rat_int(2)).collect();
        assert_eq!(mu.expectation(&two), mu.expectation(&rev) * rat_int(2));
        // the same weights with 1/10 in first place, which add to 1
        let mu2 = Measure::new(&rats(&[
            "1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]))
        .unwrap();
        assert_eq!(mu2.mass_of(&[2, 6]), r("1/10"));
        assert_eq!(mu2.total_mass(), 1.0);
        assert_eq!(mu.total_mass(), 1.01);
    }

    #[test]
    fn pushforward_is_the_inherited_measure() {
        let (mu, _, stage) = grid();
        assert_eq!(
            pushforward(&mu, &stage),
            rats(&["13/50", "13/25", "1/10", "13/100"])
        );
        let phone = vec![1, 1, 1, 1, 0, 0, 0, 0];
        assert_eq!(pushforward(&mu, &phone), rats(&["9/20", "14/25"]));
        // the same pushforward under the unit measure
        let mu2 = Measure::new(&rats(&[
            "1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]))
        .unwrap();
        assert_eq!(pushforward(&mu2, &stage), rats(&["1/4", "13/25", "1/10", "13/100"]));
    }

    #[test]
    fn conditioning_is_the_projection() {
        let (mu, rev, stage) = grid();
        let g = AtomSpace::new(&[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert_eq!(
            conditional_expectation(&mu, &rev, &g).unwrap(),
            rats(&["15/4", "124/45"])
        );
        let p = projection_matrix(&mu, &g);
        assert_eq!(p[0][0], r("25/14"));
        assert_eq!(p[0][4], rat_zero());
        assert_eq!(p[4][4], r("20/9"));
        // P[i][j] = 1/mu(atom), so applying P to the *density* mu*f rescales
        // the atom sum by the atom's mass and gives E[f | G] exactly.
        let expect = conditional_expectation(&mu, &rev, &g).unwrap();
        let weighted: Vec<Rational> = (0..8).map(|j| &mu.weights()[j] * &rev[j]).collect();
        let applied: Vec<Rational> = (0..8)
            .map(|i| (0..8).map(|j| &p[i][j] * &weighted[j]).sum::<Rational>())
            .collect();
        for (i, atom) in g.atoms().iter().enumerate() {
            for &j in atom {
                assert_eq!(applied[j], expect[i]);
            }
        }
        // applied to f itself it is the atom sum rescaled by 1/mu(atom)
        let plain: Vec<Rational> = (0..8)
            .map(|i| (0..8).map(|j| &p[i][j] * &rev[j]).sum::<Rational>())
            .collect();
        for atom in g.atoms().iter() {
            let rescaled: Rational = atom.iter().map(|&j| &rev[j]).sum::<Rational>()
                / mu.mass_of(atom);
            for &j in atom {
                assert_eq!(plain[j], rescaled);
            }
        }
        // The L²(μ) projection gives E[f | G] from f for any measure, and
        // agrees with `projection_matrix` when every outcome has weight 1
        let p2 = projection_matrix_l2(&mu, &g);
        let applied2: Vec<Rational> = (0..8)
            .map(|i| (0..8).map(|j| &p2[i][j] * &rev[j]).sum::<Rational>())
            .collect();
        for (i, atom) in g.atoms().iter().enumerate() {
            for &j in atom {
                assert_eq!(applied2[j], expect[i]);
            }
        }
        let unit_weight = Measure::from_weights_unchecked(vec![r("1"); 8]);
        assert_eq!(
            projection_matrix(&unit_weight, &g),
            projection_matrix_l2(&unit_weight, &g)
        );

        // conditioning on the stage algebra recovers the level sets of a stage
        // measurable function
        let fibres = classification(&stage);
        let ce = conditional_expectation(&mu, &rev, &fibres).unwrap();
        assert_eq!(ce.len(), 4);
    }

    #[test]
    fn moments_covariance_and_blp() {
        let (mu, rev, stage) = grid();
        let phone: Vec<Rational> = [1, 1, 1, 1, 0, 0, 0, 0]
            .iter()
            .map(|x| rat_int(*x as i64))
            .collect();
        let click: Vec<Rational> = [0, 0, 1, 1, 0, 0, 1, 1]
            .iter()
            .map(|x| rat_int(*x as i64))
            .collect();
        let (means, cov) = moments(&mu, &[phone, click, rev.clone()]).unwrap();
        assert_eq!(means, rats(&["14/25", "23/100", "167/50"]));
        assert_eq!(cov[0][0], r("3899/15625"));
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(cov[a][b], cov[b][a]);
            }
        }
        // the covariance is positive semi-definite: every diagonal entry ≥ 0
        for (a, row) in cov.iter().enumerate() {
            assert!(row[a] >= rat_zero(), "diagonal entry {a} is negative");
        }

        let blp = best_linear_predictor(&mu, &rev, &[stage.iter().map(|x| rat_int(*x as i64)).collect()]).unwrap();
        assert_eq!(blp.alpha, r("-722800/870221"));
        assert_eq!(blp.beta, vec![r("3269674/870221")]);
        assert_eq!(blp.error, r("7228/870221"));
        // E[y - alpha - beta X] is the orthogonality the projection names
        let mu2 = Measure::new(&rats(&[
            "1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]))
        .unwrap();
        let xs: Vec<Vec<Rational>> = vec![stage.iter().map(|x| rat_int(*x as i64)).collect()];
        let blp2 = best_linear_predictor(&mu2, &rev, &xs).unwrap();
        assert_eq!(blp2.error, rat_zero());

        // The Schur complement, about 1.744 on the measure above, which sums to 1.
        let mse2 = blp_mean_squared_error(&mu2, &rev, &xs).unwrap();
        let off = mse2.clone() - r("218/125");   // 1.744
        assert!(
            rat_abs(&off) <= r("1/1000"),
            "expected about 1.744, got {mse2}"
        );
        // On the unnormalised grid, which sums to 101/100, the mean squared error is a
        // different number from Blp::error.
        let mse = blp_mean_squared_error(&mu, &rev, &xs).unwrap();
        assert!(mse > rat_zero(), "{mse}");
        assert_ne!(mse, blp.error);
        // 7618078/4351105 = 1.750837546… on the unnormalised grid, and
        // 74802/42895 = 1.743839608… on the one that sums to 1
        assert_eq!(mse, r("7618078/4351105"));
        assert_eq!(mse2, r("74802/42895"));
    }

    /// With a measure of total mass 1 the residual has mean 0, while the mean squared
    /// error is positive. Checking both keeps the two from being confused.
    #[test]
    fn blp_error_is_the_residual_not_its_square() {
        let cases: &[BlpCase] = &[
        // random-000: E[r] = 0 by orthogonality, and
        // E[r^2] = 374535125/737894248 = 0.507573 — beside the rational the test asserts
        (
            "random-000",
            rats(&["1235/3829", "38/547", "1710/3829", "418/3829", "200/3829"]),
            rats(&["1/2", "1/2", "2/1", "5/2", "2/1"]),
            vec![rats(&["0/1", "1/2", "1/2", "0/1", "0/1"])],
            rats(&["4125/3706", "132011/96356", "0/1"]),
            r("374535125/737894248"),
        ),
        // random-001: E[r] = 0 by orthogonality, and
        // E[r^2] = 113241368476145/105336311252234 = 1.075046 — beside the rational the test asserts
        (
            "random-001",
            rats(&["30030/400793", "24752/400793", "1456/400793", "54600/400793", "54600/400793", "16380/400793", "23520/400793", "49140/400793", "14560/400793", "9555/400793", "69160/400793", "53040/400793"]),
            rats(&["1/2", "1/2", "-2/1", "-3/2", "-3/2", "1/1", "0/1", "1/1", "2/1", "2/1", "0/1", "-1/2"]),
            vec![rats(&["1/2", "3/2", "3/2", "1/1", "0/1", "3/2", "1/2", "0/1", "1/2", "1/2", "0/1", "3/2"])],
            rats(&["-6404369/131409869", "-18062076/131409869", "0/1"]),
            r("113241368476145/105336311252234"),
        ),
        // random-002: E[r] = 0 by orthogonality, and
        // E[r^2] = 799311/682496 = 1.171159 — beside the rational the test asserts
        (
            "random-002",
            rats(&["19/62", "209/496", "57/496", "39/248"]),
            rats(&["-3/2", "-1/2", "-2/1", "2/1"]),
            vec![rats(&["0/1", "1/2", "1/2", "1/2"])],
            rats(&["-3/2", "907/344", "0/1"]),
            r("799311/682496"),
        ),
        // random-003: E[r] = 0 by orthogonality, and
        // E[r^2] = 92371025668740/89243769890647 = 1.035042 — beside the rational the test asserts
        (
            "random-003",
            rats(&["216580/3161161", "139230/3161161", "125307/6322322", "417690/3161161", "765765/3161161", "81900/3161161", "139230/3161161", "46410/3161161", "53550/3161161", "1044225/6322322", "556920/3161161", "159120/3161161"]),
            rats(&["-2/1", "3/2", "-5/2", "1/2", "-3/2", "3/2", "-2/1", "-1/1", "-3/2", "-1/2", "0/1", "-1/2"]),
            vec![rats(&["1/2", "0/1", "3/2", "0/1", "0/1", "3/2", "1/1", "1/2", "0/1", "1/2", "1/2", "0/1"])],
            rats(&["-32044787/56462654", "-4112876/28231327", "0/1"]),
            r("92371025668740/89243769890647"),
        ),
        // random-004: E[r] = 0 by orthogonality, and
        // E[r^2] = 2320289886375/1102522631486 = 2.104528 — beside the rational the test asserts
        (
            "random-004",
            rats(&["19890/797467", "179010/797467", "1170/797467", "28730/797467", "19890/72497", "13770/797467", "19890/797467", "8840/797467", "5967/797467", "19890/797467", "278460/797467", "3060/797467"]),
            rats(&["-5/2", "-3/2", "-1/2", "-1/2", "2/1", "-2/1", "2/1", "-2/1", "-5/2", "2/1", "0/1", "-1/2"]),
            vec![rats(&["1/1", "1/1", "0/1", "1/1", "1/1", "1/1", "1/1", "1/1", "1/1", "1/2", "1/2", "1/1"])],
            rats(&["1356237/15207838", "601199/7603919", "0/1"]),
            r("2320289886375/1102522631486"),
        ),

        ];
        for (id, mu, y, xs, expect, mse_expected) in cases {
            let measure = Measure::new(mu).unwrap();
            assert_eq!(
                measure.expectation(&vec![rat_one(); mu.len()]),
                rat_one(),
                "{id}: the case's measure must be normalised for E[r] to be 0"
            );
            let blp = best_linear_predictor(&measure, y, xs).unwrap();
            assert_eq!(blp.alpha, expect[0], "{id}: alpha");
            assert_eq!(blp.beta, vec![expect[1].clone()], "{id}: beta");
            assert_eq!(
                blp.error,
                rat_zero(),
                "{id}: E[residual] is 0 by orthogonality"
            );
            let mse = blp_mean_squared_error(&measure, y, xs).unwrap();
            assert_eq!(mse, *mse_expected, "{id}: E[residual^2]");
            assert!(mse > rat_zero(), "{id}: a positive mean squared error");
        }
    }

    #[test]
    fn kernels_and_their_laws() {
        // the validating constructor takes rows that each sum to 1
        let k = Kernel::from_rows_unchecked(vec![
            rats(&["1/2", "1/4", "1/4"]),
            rats(&["0", "1/3", "2/3"]),
        ]);
        let l = Kernel::from_rows_unchecked(vec![
            rats(&["1", "0"]),
            rats(&["1/2", "1/2"]),
            rats(&["1/5", "4/5"]),
        ]);
        let kl = k.compose(&l).unwrap();
        assert_eq!(
            kl.rows(),
            &vec![rats(&["27/40", "13/40"]), rats(&["3/10", "7/10"])]
        );
        let mu = Measure::from_weights_unchecked(rats(&["1/2", "1/2"]));
        assert_eq!(kl.apply(&mu).unwrap(), rats(&["39/80", "41/80"]));
        // associativity, the unit and the interchange all hold exactly
        let k2 = Kernel::from_rows_unchecked(vec![rats(&["1/3", "2/3"]), rats(&["1/2", "1/2"])]);
        let l2 = Kernel::from_rows_unchecked(vec![
            rats(&["1", "0", "0"]),
            rats(&["0", "1/2", "1/2"]),
            rats(&["0", "0", "1"]),
        ]);
        let laws = kernel_laws(&k, &l, &k2, &l2);
        assert_eq!(laws.assoc_err, rat_zero());
        assert_eq!(laws.unit_err, rat_zero());
        assert_eq!(laws.interchange_err, rat_zero());
        assert_eq!(laws.copy_comm_err, rat_zero());
        // the copy flag is 1 for a deterministic kernel
        let det = Kernel::from_rows_unchecked(vec![rats(&["1", "0"]), rats(&["0", "1"])]);
        assert_eq!(copy_flag(&det), rat_one());
        assert_eq!(unit_law(&det), rat_zero());
        assert_eq!(associativity(&det, &det, &det), rat_zero());
        // a kernel whose rows do not sum to 1 is kept as given, not repaired
        let bad = Kernel::new(&[rats(&["1/2", "1/4"])]).unwrap_err();
        assert!(matches!(bad, Error::MassNotOne(_)));
    }

    #[test]
    fn composing_is_the_sum_over_every_step() {
        use rand::{Rng, SeedableRng};
        let g = &mut rand_chacha::ChaCha8Rng::seed_from_u64(14);
        // common denominators that stay small, that differ in each row, and that are far too long
        let bottoms: [&dyn Fn(usize, usize) -> BigInt; 3] = [
            &|_, _| 12.into(),
            &|t, j| (7 + 2 * t + j).into(),
            &|t, j| (BigInt::from(1) << (90 + 7 * t + 31 * j)) + 1,
        ];
        for trial in 0..600 {
            let (n, between, m) = (g.random_range(1..6), g.random_range(1..12), g.random_range(1..6));
            let often = [0.1, 0.5, 1.0][trial % 3];
            // some numbers are below 0, as an unchecked kernel can have them, so sums can be 0 too
            let mut matrix = |rows: usize, cols: usize, bottom: &dyn Fn(usize, usize) -> BigInt| -> Vec<Vec<Rational>> {
                let mut number = |t, j| if g.random_bool(often) { Rational::new(g.random_range(-3..9).into(), bottom(t, j)) } else { rat_zero() };
                (0..rows).map(|t| (0..cols).map(|j| number(t, j)).collect()).collect()
            };
            let (a, b) = (matrix(n, between, bottoms[trial / 3 % 3]), matrix(between, m, bottoms[trial / 9 % 3]));
            let cell = |i: usize, j: usize| (0..between).map(|t| &a[i][t] * &b[t][j]).sum::<Rational>();
            let want: Vec<Vec<Rational>> = (0..n).map(|i| (0..m).map(|j| cell(i, j)).collect()).collect();
            let found = Kernel::from_rows_unchecked(a.clone()).compose(&Kernel::from_rows_unchecked(b.clone())).unwrap();
            assert_eq!(found.rows(), want, "trial {trial}");
            // equal fractions could be written differently, but these are always reduced
            assert!(found.rows().iter().flatten().zip(want.iter().flatten()).all(|(x, y)| x.denom() == y.denom()));
        }
    }

    /// A random stochastic kernel: every entry is a non-negative integer weight
    /// divided by the row's total, so `Kernel::new` accepts it and each row sums
    /// to exactly 1 in `Rational` arithmetic. The seed is fixed, so the sixty-four
    /// trials below are reproducible.
    fn random_stochastic(rng: &mut impl rand::Rng, rows: usize, cols: usize) -> Kernel {
        let mut out = Vec::new();
        for _ in 0..rows {
            let w: Vec<i64> = (0..cols).map(|_| rng.random_range(1..8)).collect();
            let total: i64 = w.iter().sum();
            out.push(w.iter().map(|x| rat_int(*x) / rat_int(total)).collect());
        }
        Kernel::new(&out).expect("a row of non-negative weights sums to itself")
    }

    /// A random deterministic kernel: each row puts its whole mass on one column,
    /// so `copy_flag` is 1 and the copy law applies.
    fn random_deterministic(rng: &mut impl rand::Rng, rows: usize, cols: usize) -> Kernel {
        let mut out = Vec::new();
        for _ in 0..rows {
            let j = rng.random_range(0..cols);
            out.push(
                (0..cols)
                    .map(|i| if i == j { rat_one() } else { rat_zero() })
                    .collect(),
            );
        }
        Kernel::new(&out).expect("a 0/1 row sums to 1")
    }

    /// The four kernel laws on random kernels, and one more: that pushing a measure
    /// through a composite kernel is the same as pushing it through each in turn.
    ///
    /// Each law's residual is 0 when either side fails to compose, so a shape
    /// mismatch would make the test pass without testing anything. The shapes are
    /// therefore asserted as well: K is 2×3, L is 3×2, L₂ is 2×2 and K₂ is 2×2,
    /// which makes `L·L₂`, `K·L`, `K₂·L₂` and both Kronecker products well
    /// defined, and `compose` is called on the pairs the laws need.
    #[test]
    fn the_kernel_laws_hold_on_random_kernels() {
        // `Rng` is in scope inside the two helpers through their `impl rand::Rng`
        // bound; only `SeedableRng` is needed here, to fix the seed.
        use rand::SeedableRng;
        // the seed is the date this test was written, grouped in threes as the
        // crate's other literals are (`5_242_424`, `1_000_000`)
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20_261_217);
        for trial in 0..64 {
            for deterministic in [false, true] {
                let make = |rng: &mut rand_chacha::ChaCha8Rng, rows, cols| {
                    if deterministic {
                        random_deterministic(rng, rows, cols)
                    } else {
                        random_stochastic(rng, rows, cols)
                    }
                };
                let k = make(&mut rng, 2, 3);
                let l = make(&mut rng, 3, 2);
                let l2 = make(&mut rng, 2, 2);
                let k2 = make(&mut rng, 2, 2);

                // the shapes the laws need, asserted so a mismatch cannot pass
                // silently: every product below composes, and `residual` has two
                // sides to compare rather than a vacuous zero.
                assert_eq!((k.n_rows(), k.n_cols()), (2, 3), "trial {trial}");
                assert_eq!((l.n_rows(), l.n_cols()), (3, 2), "trial {trial}");
                assert_eq!((l2.n_rows(), l2.n_cols()), (2, 2), "trial {trial}");
                assert_eq!((k2.n_rows(), k2.n_cols()), (2, 2), "trial {trial}");
                assert!(k.compose(&l).is_ok(), "trial {trial}: K L");
                assert!(l.compose(&l2).is_ok(), "trial {trial}: L L2");
                assert!(k2.compose(&l2).is_ok(), "trial {trial}: K2 L2");

                // and the comparison the residuals are built from is live: two
                // different matrices differ, and a side that does not compose
                // contributes nothing. Without this the four assertions below
                // would still pass if `max_abs_diff` always returned zero.
                assert_ne!(
                    max_abs_diff(&[rats(&["0", "0"])], &[rats(&["0", "1"])]),
                    rat_zero(),
                    "trial {trial}: max_abs_diff sees a difference"
                );
                assert_eq!(
                    residual(None, Some(vec![vec![rat_zero()]])),
                    rat_zero(),
                    "trial {trial}: the vacuous branch is the one that does not compose"
                );

                let laws = kernel_laws(&k, &l, &k2, &l2);
                assert_eq!(laws.assoc_err, rat_zero(), "trial {trial}: associativity");
                assert_eq!(laws.unit_err, rat_zero(), "trial {trial}: unit");
                assert_eq!(
                    laws.interchange_err,
                    rat_zero(),
                    "trial {trial}: interchange"
                );
                assert_eq!(
                    laws.copy_comm_err,
                    if deterministic { rat_one() } else { rat_zero() },
                    "trial {trial}: the copy flag"
                );

                // pushing a measure through K then L is the same as through K L.
                // The weights are 1 and 1 rather than 1/2 and 1/2 on purpose: the
                // law is matrix associativity, and the raw weights are what `apply`
                // uses, so it must hold for a measure that does not sum to 1 too.
                let mu = Measure::from_weights_unchecked(vec![rat_int(1), rat_int(1)]);
                let once = k.compose(&l).unwrap().apply(&mu).unwrap();
                let twice = l
                    .apply(&Measure::from_weights_unchecked(k.apply(&mu).unwrap()))
                    .unwrap();
                assert_eq!(once, twice, "trial {trial}: apply commutes with compose");
            }
        }
    }

    /// A random partition of `0..n`: cut the space at each index with probability
    /// a half. Every block is non-empty, the blocks are disjoint, and together
    /// they cover the space, so `AtomSpace::new` accepts it.
    fn random_partition(rng: &mut impl rand::Rng, n: usize) -> Vec<Vec<usize>> {
        let cuts: Vec<usize> = (1..n).filter(|_| rng.random_bool(0.5)).collect();
        let mut blocks = Vec::new();
        let mut start = 0;
        for &c in &cuts {
            blocks.push((start..c).collect());
            start = c;
        }
        blocks.push((start..n).collect());
        blocks
    }

    /// A random *increasing* chain of σ-algebras: start from the trivial
    /// partition and split one block at each step, so every step refines the one
    /// before. The chain may stop early once every block is a singleton, so the
    /// caller must not assume the requested number of steps.
    fn random_refining_chain(
        rng: &mut impl rand::Rng,
        n: usize,
        want: usize,
    ) -> Vec<Vec<Vec<usize>>> {
        let mut cur: Vec<Vec<usize>> = vec![(0..n).collect()];
        let mut out = vec![cur.clone()];
        for _ in 1..want {
            let candidates: Vec<usize> = cur
                .iter()
                .enumerate()
                .filter(|(_, b)| b.len() >= 2)
                .map(|(i, _)| i)
                .collect();
            if candidates.is_empty() {
                break;
            }
            let i = candidates[rng.random_range(0..candidates.len())];
            let at = rng.random_range(1..cur[i].len());
            let (left, right) = cur[i].split_at(at);
            let mut next = cur.clone();
            next[i] = left.to_vec();
            next.push(right.to_vec());
            next.sort();
            cur = next;
            out.push(cur.clone());
        }
        out
    }

    /// `Filtration::increasing` is true exactly when every step is contained
    /// in the next. A chain built by splitting is increasing by construction, and
    /// two independent random partitions agree with `AtomSpace::refine` — in both
    /// directions, which the counts below assert, so a test that only ever saw
    /// `true` could not pass.
    #[test]
    fn a_filtration_is_increasing_exactly_when_each_step_refines_the_next() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20_261_217);
        let mut monotone = 0usize;
        let (mut yes, mut no) = (0usize, 0usize);
        for _ in 0..48 {
            let n = rng.random_range(4..10usize);

            // a chain built by splitting: increasing, and of the length built
            let want = rng.random_range(2..6);
            let chain = random_refining_chain(&mut rng, n, want);
            assert!(chain.len() >= 2, "a chain has at least two steps");
            let f = Filtration::new(&chain).expect("every step is a partition");
            assert!(f.increasing(), "{chain:?}");
            assert_eq!(f.len(), chain.len());
            assert_eq!(f.steps()[0].atoms().len(), 1, "the chain starts trivial");
            monotone += 1;

            // two independent partitions: the report must equal `refine`, either
            // way round, and both outcomes must occur
            let a = random_partition(&mut rng, n);
            let b = random_partition(&mut rng, n);
            let g = Filtration::new(&[a.clone(), b.clone()]).expect("partitions");
            let expected = AtomSpace::new(&a)
                .unwrap()
                .refine(&AtomSpace::new(&b).unwrap());
            assert_eq!(g.increasing(), expected, "{a:?} against {b:?}");
            if expected {
                yes += 1;
            } else {
                no += 1;
            }
        }
        assert_eq!(monotone, 48, "every chain is increasing by construction");
        assert!(yes >= 8, "only {yes} of 48 pairs refined, so `true` is untested");
        assert!(no >= 8, "only {no} of 48 pairs failed to refine");
    }

    /// The process laws on random data: the stopping-time law sums to
    /// the mass and its mean is `E[τ]`; the Doob decomposition reconstructs `M`
    /// and leaves a martingale; the predictable part of a martingale is zero; and
    /// the Doob martingale `E[g | F_t]` is a martingale, which is the tower
    /// property. The six `filtration`, `martingale_test`, `stopping_time` and
    /// `doob` cases pin these on their own data alone.
    #[test]
    fn the_process_laws_hold_on_random_data() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20_261_217);
        let mut trials = 0usize;
        let mut unadapted = 0usize;
        for _ in 0..32 {
            let n = rng.random_range(3..8usize);
            let w: Vec<Rational> =
                (0..n).map(|_| rat_int(rng.random_range(1..9i64))).collect();
            let mu = Measure::normalized(&w).expect("the weights are positive");
            let ones = vec![rat_one(); n];
            let mass = mu.expectation(&ones);
            assert_eq!(mass, rat_one(), "a normalised measure has total mass 1");

            let want = rng.random_range(2..5);
            let chain = random_refining_chain(&mut rng, n, want);
            let f = Filtration::new(&chain).expect("every step is a partition");
            let steps = f.len();

            // the stopping time: its law is a probability distribution and
            // its mean is the expectation of tau as a function
            let tau: Vec<usize> = (0..n)
                .map(|_| rng.random_range(0..=steps))
                .collect();
            let report = stopping_time(&mu, &tau).unwrap();
            let total: Rational = report.distribution.iter().sum();
            assert_eq!(total, mass, "the law of tau sums to the mass");
            assert_eq!(
                report.distribution.len(),
                tau.iter().max().copied().unwrap_or(0) + 1,
                "the law runs from 0 to the largest value tau takes"
            );
            let tau_r: Vec<Rational> = tau.iter().map(|&k| rat_int(k as i64)).collect();
            assert_eq!(report.mean, mu.expectation(&tau_r), "E[tau]");
            for (k, p) in report.distribution.iter().enumerate() {
                let direct: Rational = tau
                    .iter()
                    .enumerate()
                    .filter(|(_, &t)| t == k)
                    .map(|(i, _)| mu.weights()[i].clone())
                    .sum();
                assert_eq!(p, &direct, "P(tau = {k})");
            }

            // the Doob decomposition: it reconstructs M, and N is a
            // martingale. M has one more row than the filtration has steps, and
            // every row is constant on an atom of the finest σ-algebra the step
            // index reaches — which is what makes N a martingale. Without that
            // hypothesis N need not be one, and the negative control below counts
            // how often it is not.
            let gs: Vec<Vec<Rational>> = (0..=steps)
                .map(|_| {
                    (0..n)
                        .map(|_| rat_int(rng.random_range(-6..12i64)))
                        .collect()
                })
                .collect();
            let m: Vec<Vec<Rational>> = (0..=steps)
                .map(|t| condition_on(&mu, &gs[t], f.steps()[t.min(steps - 1)].atoms()))
                .collect();
            let parts = doob(&mu, &m, &f).unwrap();
            assert_eq!(parts.initial.len(), n);
            assert_eq!(parts.predictable.len(), steps);
            assert_eq!(parts.martingale.len(), steps);
            assert_eq!(parts.rows().len(), 2 * steps + 1, "M_0, A_1..A_T, N_1..N_T");
            for t in 0..steps {
                for i in 0..n {
                    let rebuilt = &parts.initial[i] + &parts.predictable[t][i] + &parts.martingale[t][i];
                    assert_eq!(rebuilt, m[t + 1][i], "M_0 + A_t + N_t = M_t");
                }
            }
            // N, with its forced N_0 = 0 in front, is a martingale
            let mut n_rows = vec![vec![rat_zero(); n]];
            n_rows.extend(parts.martingale.iter().cloned());
            let nm = martingale_test(&mu, &n_rows, &f).unwrap();
            assert!(nm.is_martingale, "the Doob N is a martingale: {}", nm.max_residual);
            assert_eq!(nm.max_residual, rat_zero());

            // the negative control: the same decomposition on a process whose
            // rows are not constant on any atom. N is then not a martingale in
            // general, so the hypothesis above is doing work and the assertion
            // above is not vacuous.
            let wild: Vec<Vec<Rational>> = (0..=steps)
                .map(|_| {
                    (0..n)
                        .map(|_| rat_int(rng.random_range(-6..12i64)))
                        .collect()
                })
                .collect();
            let wp = doob(&mu, &wild, &f).unwrap();
            let mut w_rows = vec![vec![rat_zero(); n]];
            w_rows.extend(wp.martingale.iter().cloned());
            let wn = martingale_test(&mu, &w_rows, &f).unwrap();
            if !wn.is_martingale {
                unadapted += 1;
            }
            // the reconstruction still holds, adapted or not
            for t in 0..steps {
                for i in 0..n {
                    let rebuilt =
                        &wp.initial[i] + &wp.predictable[t][i] + &wp.martingale[t][i];
                    assert_eq!(rebuilt, wild[t + 1][i], "M_0 + A_t + N_t = M_t");
                }
            }

            // the tower property: the Doob martingale E[g | F_t] is a
            // martingale, and then the Doob decomposition of it is predictable-free
            let g: Vec<Rational> = (0..n)
                .map(|_| rat_int(rng.random_range(-6..12i64)))
                .collect();
            let tower: Vec<Vec<Rational>> = f
                .steps()
                .iter()
                .map(|space| condition_on(&mu, &g, space.atoms()))
                .collect();
            let tm = martingale_test(&mu, &tower, &f).unwrap();
            assert!(
                tm.is_martingale,
                "E[g | F_t] is a martingale: {}",
                tm.max_residual
            );
            let tp = doob(&mu, &tower, &f).unwrap();
            for (t, row) in tp.predictable.iter().enumerate() {
                for (i, a) in row.iter().enumerate() {
                    assert_eq!(a, &rat_zero(), "A_{t} on outcome {i} of a martingale");
                }
            }
            trials += 1;
        }
        assert_eq!(trials, 32, "every trial ran");
        assert!(
            unadapted >= 8,
            "only {unadapted} of 32 unadapted processes failed to give a martingale N"
        );
    }

    /// The sampling engine against the exact engine on random measures. Four
    /// claims are made here, on 16 random measures and 64 seeds each:
    ///
    /// * the estimate is **unbiased** — the mean of 64 independent estimates is
    ///   within four standard errors of `mu.expectation`, the exact engine's
    ///   `Σ μᵢ fᵢ` under the raw weights;
    /// * the **standard error covers at the stated rate** — at least 85 per cent
    ///   of the 1024 estimates land inside their own `± 1.96 · stderr`, against
    ///   the 95 per cent the interval is for;
    /// * the **z-scores are centred** — their mean is within 0.3 of zero, where
    ///   the standard error of a mean of 1024 standard normals is 1/32;
    /// * the error **halves when the draw count quadruples** — the mean standard
    ///   error at 4n is within 0.44–0.56 of the mean standard error at n, which
    ///   is the 1/√n law;
    /// * the estimator is **linear** on the same draws, to floating-point
    ///   rounding;
    /// * and `sample_mass` covers the exact engine's `mass_of` at the same rate,
    ///   over all 1024 draws rather than one seed per measure.
    ///
    /// The bounds are far outside the sampling noise, so a run that passes has
    /// not been tuned to pass: they are stated here and asserted, not fitted.
    /// The first version of this test bound the mass coverage at 0.85 over one
    /// seed per measure and failed at 10 of 16 — sixteen correlated draws cannot
    /// pin a 95 per cent rate, so the check moved inside the seed loop.
    #[test]
    fn the_sampling_engine_is_unbiased_and_its_standard_error_is_right() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20_261_217);
        // n is 5,000 rather than 20,000 because the quantities this test bounds
        // — a coverage rate, a centred mean of z-scores, a ratio of standard
        // errors — do not depend on n, and the debug suite runs this test 5×
        // slower than the release one: 30.7M draws rather than 123M.
        let (seeds, n) = (64u64, 5_000u64);
        let trials = 16usize;
        let (mut covered, mut total) = (0usize, 0usize);
        let (mut mass_covered, mut mass_total) = (0usize, 0usize);
        let mut z_sum = 0f64;
        let mut err_at_n = Vec::new();
        let mut err_at_4n = Vec::new();
        for _ in 0..trials {
            let k = rng.random_range(2..7usize);
            let w: Vec<Rational> =
                (0..k).map(|_| rat_int(rng.random_range(1..9i64))).collect();
            // the raw weights, not a normalised measure: the estimate must
            // estimate the exact engine's quantity, total mass included
            let mu = Measure::from_weights_unchecked(w);
            let f: Vec<Rational> =
                (0..k).map(|_| rat_int(rng.random_range(-9..25i64))).collect();
            let exact = crate::rat_f64(&mu.expectation(&f));

            // linearity on the same draws
            let g: Vec<Rational> =
                (0..k).map(|_| rat_int(rng.random_range(-9..25i64))).collect();
            let sum: Vec<Rational> = f.iter().zip(&g).map(|(a, b)| a + b).collect();
            let both = sample::sample_estimate(&mu, &sum, n, 7).value;
            let alone_f = sample::sample_estimate(&mu, &f, n, 7).value;
            let alone_g = sample::sample_estimate(&mu, &g, n, 7).value;
            assert!(
                (both - (alone_f + alone_g)).abs() <= 1e-9 * (1.0 + alone_f.abs() + alone_g.abs()),
                "the estimator is linear on the same draws: {both} against {alone_f} + {alone_g}"
            );

            // the event mass, against the exact engine's `mass_of`
            let event: Vec<usize> = (0..k).filter(|_| rng.random_bool(0.5)).collect();
            let mass = crate::rat_f64(&mu.mass_of(&event));

            let mut mean = 0f64;
            let mut stderr_sum = 0f64;
            for seed in 0..seeds {
                let e = sample::sample_estimate(&mu, &f, n, seed);
                assert_eq!(e.n, n, "the estimate reports its draw count");
                assert!(e.stderr > 0.0, "a sampled answer carries its standard error");
                mean += e.value;
                stderr_sum += e.stderr;
                total += 1;
                if (e.value - exact).abs() <= 1.96 * e.stderr {
                    covered += 1;
                }
                z_sum += (e.value - exact) / e.stderr;
                err_at_n.push(e.stderr);
                err_at_4n.push(sample::sample_estimate(&mu, &f, 4 * n, seed).stderr);

                let sm = sample::sample_mass(&mu, &event, n, seed).unwrap();
                mass_total += 1;
                if (sm.value - mass).abs() <= 1.96 * sm.stderr {
                    mass_covered += 1;
                }
            }
            mean /= seeds as f64;
            let stderr_mean = stderr_sum / seeds as f64;
            let se_of_the_mean = stderr_mean / (seeds as f64).sqrt();
            assert!(
                (mean - exact).abs() <= 4.0 * se_of_the_mean,
                "the mean of {seeds} estimates missed {exact} by {} against a standard error of {se_of_the_mean}",
                (mean - exact).abs()
            );
        }

        let frac = covered as f64 / total as f64;
        assert!(
            frac >= 0.85,
            "only {covered} of {total} estimates landed inside their interval"
        );
        let mfrac = mass_covered as f64 / mass_total as f64;
        assert!(mfrac >= 0.85, "only {mass_covered} of {mass_total} masses landed inside");
        assert!(
            (z_sum / total as f64).abs() < 0.3,
            "the mean z-score is {}",
            z_sum / total as f64
        );
        let mean_n: f64 = err_at_n.iter().sum::<f64>() / err_at_n.len() as f64;
        let mean_4n: f64 = err_at_4n.iter().sum::<f64>() / err_at_4n.len() as f64;
        let ratio = mean_4n / mean_n;
        assert!(
            (0.44..0.56).contains(&ratio),
            "quadrupling the draws changed the standard error by a factor of {ratio}"
        );
        eprintln!(
            "coverage {covered}/{total}, mass coverage {mass_covered}/{mass_total}, \
             mean z {:.4}, standard-error ratio {ratio:.4} at 4n/n",
            z_sum / total as f64
        );
    }

    /// The orthogonality principle in full. `Blp::error` is `E[r]`, and the six
    /// `best_linear_predictor` cases pin that — which is the j = 0 member of the
    /// family `E[r·X_j] = 0`, the one for the constant predictor. This test pins
    /// the whole family on random data, and pins the identity that says when the
    /// family is zero at all: with raw weights totalling `W`,
    ///
    ///     E[r] = (1 − W) · alpha
    ///
    /// so the residual is orthogonal to the constant exactly when the measure has
    /// total mass 1. That is what `Blp::error`'s doc means by "zero under a
    /// normalised measure", and neither half of it had been pinned.
    ///
    /// The grid confirms it from numbers already in the crate: on the fixture
    /// whose masses total 101/100, `alpha = −722800/870221` and `Blp::error =
    /// 7228/870221`, and `(1 − 101/100) · (−722800/870221) = 7228/870221`
    /// exactly. Both are asserted in `moments_covariance_and_blp`.
    ///
    /// A random predictor matrix can be singular, in which case there is no
    /// solution and the law says nothing; those trials are counted rather than
    /// asserted, and the count is asserted, so a run in which every trial was
    /// singular cannot pass.
    #[test]
    fn the_residual_is_orthogonal_to_every_predictor() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(20_261_217);
        let (n, p) = (6usize, 3usize);
        let ones = vec![rat_one(); n];
        let mut solved = 0usize;
        let mut with_residual = 0usize;
        for trial in 0..64 {
            let w: Vec<Rational> =
                (0..n).map(|_| rat_int(rng.random_range(1..9i64))).collect();
            let y: Vec<Rational> =
                (0..n).map(|_| rat_int(rng.random_range(-4..20i64))).collect();
            let xs: Vec<Vec<Rational>> = (0..p)
                .map(|_| (0..n).map(|_| rat_int(rng.random_range(0..6i64))).collect())
                .collect();

            // both measures: raw weights, and the normalised one the law is stated for
            for normalised in [false, true] {
                let mu = if normalised {
                    Measure::normalized(&w).expect("the weights are positive")
                } else {
                    Measure::from_weights_unchecked(w.clone())
                };
                let blp = match best_linear_predictor(&mu, &y, &xs) {
                    Ok(b) => b,
                    Err(Error::Singular) => continue,
                    Err(e) => panic!("trial {trial}: {e}"),
                };
                let r: Vec<Rational> = (0..n)
                    .map(|i| {
                        let pred = blp
                            .beta
                            .iter()
                            .enumerate()
                            .fold(blp.alpha.clone(), |acc, (j, b)| acc + b * &xs[j][i]);
                        &y[i] - &pred
                    })
                    .collect();

                // the identity, for any total mass W: E[r] = (1 - W) * alpha
                let mass = mu.expectation(&ones);
                // `Ratio`'s Mul moves its left-hand side, so the product is built
                // against references. Note there is no factor of W here: the W in
                // `alpha_raw = W * alpha_norm` cancels the W in `sum w_i alpha`,
                // leaving (1 - W) * alpha. With W = 1 that is zero, which is the
                // orthogonality `best_linear_predictor` relies on.
                let expected = &(rat_one() - mass) * &blp.alpha;
                assert_eq!(
                    mu.expectation(&r),
                    expected,
                    "trial {trial}, normalised {normalised}: E[r] = (1 - W) alpha"
                );

                if !normalised {
                    continue;
                }
                solved += 1;
                assert_eq!(
                    mu.expectation(&r),
                    rat_zero(),
                    "trial {trial}: E[r] = 0 under a unit measure"
                );
                assert_eq!(
                    mu.expectation(&r),
                    blp.error,
                    "trial {trial}: the quantity `best_linear_predictor` relies on"
                );
                for (j, x) in xs.iter().enumerate() {
                    let rx: Vec<Rational> =
                        r.iter().zip(x).map(|(a, b)| a * b).collect();
                    assert_eq!(
                        mu.expectation(&rx),
                        rat_zero(),
                        "trial {trial}: E[r X_{j}] = 0"
                    );
                }
                // and the fit is not exact: the Schur complement is positive, so
                // the orthogonality above is a statement about a real residual
                let mse = blp_mean_squared_error(&mu, &y, &xs).unwrap();
                if mse > rat_zero() {
                    with_residual += 1;
                }
            }
        }
        assert!(solved >= 40, "only {solved} of 64 trials had a solvable system");
        assert_eq!(
            with_residual, solved,
            "every solved trial should leave a nonzero residual on random data"
        );
    }

    /// Sixteen outcomes: a click rate θ ∈ {1/10, 1/2}, three trials, and the
    /// filtration generated by the first n clicks.
    fn click() -> (Measure, Matrix, Vec<Atoms>) {
        let theta = |lo: bool| if lo { r("1/10") } else { r("1/2") };
        let mut mu = Vec::new();
        let mut ys_of = Vec::new();
        for &lo in &[true, false] {
            for a in 0..8 {
                let ys = [(a >> 2) & 1, (a >> 1) & 1, a & 1];
                let mut m = rat_int(1) / rat_int(2);
                for &y in &ys {
                    let p = if y == 1 { theta(lo) } else { rat_one() - theta(lo) };
                    m *= p;
                }
                mu.push(m);
                ys_of.push(ys);
            }
        }
        let mu = Measure::from_weights_unchecked(mu);
        // steps[n]: the atoms grouped by the first n clicks
        let steps: Vec<Atoms> = (0..4)
            .map(|n| {
                let mut groups: Vec<(Vec<u8>, Vec<usize>)> = Vec::new();
                for (i, ys) in ys_of.iter().enumerate() {
                    let key: Vec<u8> = ys[..n].to_vec();
                    match groups.iter().position(|(k, _)| *k == key) {
                        Some(p) => groups[p].1.push(i),
                        None => groups.push((key, vec![i])),
                    }
                }
                groups.into_iter().map(|(_, v)| v).collect()
            })
            .collect();
        // M_n = C_n − Σ_k φ̂(F_{k−1}), the compensated click count: a martingale
        let mut m = vec![vec![rat_zero(); 16]; 4];
        for i in 0..16 {
            let ys = &ys_of[i];
            let mass = |prefix: &[u8]| -> (Rational, Rational) {
                let (mut num, mut den) = (rat_zero(), rat_zero());
                for (j, ys2) in ys_of.iter().enumerate() {
                    if ys2[..prefix.len()] == *prefix {
                        num += &mu.weights()[j] * theta(j < 8);
                        den += &mu.weights()[j];
                    }
                }
                (num, den)
            };
            for t in 0..4 {
                let c: i64 = ys[..t].iter().map(|y| *y as i64).sum();
                let mut a = rat_zero();
                for k in 0..t {
                    let (num, den) = mass(&ys[..k]);
                    if den != rat_zero() {
                        a += num / den;
                    }
                }
                m[t][i] = rat_int(c) - a;
            }
        }
        (mu, m, steps)
    }

    #[test]
    fn filtration_martingale_stopping_and_doob() {
        let (mu, m, steps) = click();
        let f = Filtration::new(&steps).unwrap();
        assert!(f.increasing());
        assert_eq!(f.steps()[0].atoms().len(), 1);
        assert_eq!(f.steps()[3].atoms().len(), 8);
        // a non-increasing chain is caught
        let mut backwards = steps.clone();
        backwards.swap(0, 3);
        assert!(!Filtration::new(&backwards).unwrap().increasing());

        let report = martingale_test(&mu, &m, &f).unwrap();
        assert_eq!(report.max_residual, rat_zero());
        assert!(report.is_martingale);

        // the stopping time "the first click, or 3 if there is none", which is the
        // case file's own `tau`. Outcomes i and i + 8 are the same bit-triple on
        // the two devices, so one expression serves both: the branch clippy found
        // identical is not a lost branch, it was never a difference.
        let tau: Vec<usize> = (0..16)
            .map(|i| {
                let ys = [(i >> 2) & 1, (i >> 1) & 1, i & 1];
                (1..4).find(|k| ys[k - 1] == 1).unwrap_or(3)
            })
            .collect();
        // and it is the case file's tau, entry for entry
        assert_eq!(
            tau,
            vec![3, 3, 2, 2, 1, 1, 1, 1, 3, 3, 2, 2, 1, 1, 1, 1]
        );
        let stop = stopping_time(&mu, &tau).unwrap();
        assert_eq!(
            stop.distribution,
            rats(&["0", "3/10", "17/100", "53/100"])
        );
        assert_eq!(stop.mean, r("223/100"));
        assert_eq!(stop.distribution.iter().sum::<Rational>(), rat_one());

        // the Doob decomposition: M_0 + A + N with A predictable, N a martingale
        let parts = doob(&mu, &m, &f).unwrap();
        let rows = parts.rows();
        assert_eq!(rows.len(), 2 * 3 + 1);
        assert_eq!(rows[0], m[0]);
        // M = M_0 + A + N at every step
        for t in 1..4 {
            for i in 0..16 {
                let sum = &m[0][i] + &parts.predictable[t - 1][i] + &parts.martingale[t - 1][i];
                assert_eq!(sum, m[t][i]);
            }
        }
        // and N is a martingale for the same filtration
        // N_t is indexed from t = 1, so the filtration it is a martingale for is
        // F_1 .. F_T: step t of that chain conditions m[t + 1] on F_t.
        let n_report = martingale_test(&mu, &parts.martingale, &Filtration::new(&steps[1..]).unwrap()).unwrap();
        assert!(n_report.is_martingale, "{n_report:?}");
    }

    #[test]
    fn sampling_is_reproducible_and_unbiased() {
        let (mu, rev, _) = grid();
        let f: Vec<Rational> = rev.clone();
        let a = sample::sample_estimate(&mu, &f, 1_000_000, 5_242_424);
        let b = sample::sample_estimate(&mu, &f, 1_000_000, 5_242_424);
        assert_eq!(a.value, b.value);
        assert_eq!(a.stderr, b.stderr);
        assert_eq!(a.n, 1_000_000);
        // the exact value is 167/50 = 3.34; the interval must contain it
        let exact = 167.0f64 / 50.0;
        let (lo, hi) = a.interval();
        assert!(lo < exact && exact < hi, "{a:?} vs [{lo}, {hi}]");
        // and the estimate is of the exact engine's quantity, not of the mean
        // under the normalised measure: |estimate − 3.34| is a few standard errors
        assert!((a.value - exact).abs() < 6.0 * a.stderr, "{a:?}");

        // the same with a normalised measure, where the scale is 1
        let mu2 = Measure::new(&rats(&[
            "1/10", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25",
        ]))
        .unwrap();
        let est = sample::sample_estimate(&mu2, &f, 200_000, 9);
        let exact2 = rat_f64(&mu2.expectation(&f));
        assert!((est.value - exact2).abs() < 6.0 * est.stderr);

        // chunking does not depend on the thread count
        assert_eq!(sample::chunks_for(1_000_000), 1);
        assert_eq!(sample::chunks_for(100_000_000), 96);
        // the chunks tile [0, n) exactly, in order, for any n and chunk count
        for (n, chunks) in [(10u64, 3usize), (97, 96), (1_000_000, 96), (7, 2)] {
            let mut covered = 0u64;
            let mut prev_end = 0u64;
            for c in 0..chunks {
                let (lo, hi) = sample::chunk_bounds(n, chunks, c);
                assert!(lo <= hi && lo >= prev_end, "{n} {chunks} {c}: {lo} {hi}");
                covered += hi - lo;
                prev_end = hi;
            }
            assert_eq!(covered, n, "{n} {chunks}");
        }
    }

    #[test]
    fn the_answer_shape_is_the_json_of_readme() {
        let case = serde_json::json!({
            "id": "example", "kind": "expectation", "engine": "exact",
            "measure": ["11/100", "3/10", "3/50", "9/100", "3/20", "11/50", "1/25", "1/25"],
            "f": ["0", "2", "10", "10", "0", "2", "10", "10"]
        });
        let out = super::case::answer_case(&case);
        assert_eq!(out["id"], "example");
        assert_eq!(out["kind"], "expectation");
        assert_eq!(out["ok"], true);
        assert_eq!(out["value"], "167/50");
        assert!(out["vector"].is_null());
        assert!(out["stderr"].is_null());

        // a malformed case is still an object, with ok = false
        let bad = serde_json::json!({"id": "x", "kind": "expectation", "measure": ["1/2", "1/2"], "f": ["1"]});
        let out = super::case::answer_case(&bad);
        assert_eq!(out["ok"], false);
        assert!(out["note"].is_string());

        // a file of cases is answered case by case, in order
        let file = serde_json::json!([case, bad]);
        let out = super::case::answer_file(&file);
        assert_eq!(out.as_array().unwrap().len(), 2);
        assert_eq!(out[0]["ok"], true);
        assert_eq!(out[1]["ok"], false);
    }

    /// The crate docs say the library checks its inputs rather than panicking or
    /// silently accepting them, and name [`Error`]'s variants. This drives all
    /// eight through public entry points and asserts which one each produces, so
    /// that the claim is measured rather than asserted.
    ///
    /// One branch is defensive rather than reachable, and is noted here instead of
    /// being tested: [`AtomSpace::new`] infers the size of the space from the
    /// largest index in the partition, so its own `i >= n` test can never fire.
    /// `IndexOutOfBounds` comes from [`sample_mass`] instead.
    #[test]
    fn every_error_variant_is_reachable_from_a_public_call() {
        // EmptyAtom: a block of the partition is empty.
        assert!(matches!(
            AtomSpace::new(&[vec![], vec![1]]),
            Err(Error::EmptyAtom)
        ));

        // NotAPartition: an empty partition, an index in two blocks, and an index
        // covered by none of them.
        assert!(matches!(AtomSpace::new(&[]), Err(Error::NotAPartition(_))));
        assert!(matches!(
            AtomSpace::new(&[vec![0], vec![0]]),
            Err(Error::NotAPartition(_))
        ));
        assert!(matches!(
            AtomSpace::new(&[vec![0, 2]]),
            Err(Error::NotAPartition(_))
        ));

        // NegativeWeight, which `Measure::new` checks before the total mass.
        assert!(matches!(
            Measure::new(&rats(&["-1/2", "3/2"])),
            Err(Error::NegativeWeight)
        ));

        // MassNotOne: non-negative, but not summing to one.
        assert!(matches!(
            Measure::new(&rats(&["1", "2"])),
            Err(Error::MassNotOne(_))
        ));

        // SizeMismatch: a kernel applied to a measure of the wrong size.
        let one_by_one = Kernel::from_rows_unchecked(vec![rats(&["1"])]);
        let two_outcomes = Measure::from_weights_unchecked(rats(&["1/2", "1/2"]));
        assert!(matches!(
            one_by_one.apply(&two_outcomes),
            Err(Error::SizeMismatch { .. })
        ));

        // Malformed: an empty kernel.
        assert!(matches!(Kernel::new(&[]), Err(Error::Malformed(_))));

        // Singular: the second predictor is twice the first, so the covariance
        // matrix has determinant zero and there is no unique best linear predictor.
        let (mu, rev, _) = grid();
        let doubled: Vec<Rational> = rev.iter().map(|x| x * rat_int(2)).collect();
        assert!(matches!(
            best_linear_predictor(&mu, &rev, &[rev.clone(), doubled]),
            Err(Error::Singular)
        ));

        // IndexOutOfBounds: an event naming an outcome the measure does not have.
        assert!(matches!(
            sample_mass(&mu, &[99], 10, 0),
            Err(Error::IndexOutOfBounds(99))
        ));
    }

    /// `E[1_A] = P(A)`, and normalising a measure divides out its total mass.
    #[test]
    fn indicator_and_the_normalised_measure() {
        let (mu, _, _) = grid();

        // the indicator of an event is the 0/1 vector of its outcomes
        assert_eq!(
            mu.indicator(&[1, 5]),
            rats(&["0", "1", "0", "0", "0", "1", "0", "0"])
        );
        // E[1_A] = P(A)
        assert_eq!(mu.mass_of(&[1, 5]), r("13/25"));
        assert_eq!(mu.expectation(&mu.indicator(&[1, 5])), r("13/25"));
        // the indicator of the whole space is the constant 1, whose expectation is
        // the total mass: 101/100 on this grid, not 1
        let every: Vec<usize> = (0..mu.n()).collect();
        assert_eq!(mu.expectation(&mu.indicator(&every)), r("101/100"));
        // two disjoint events add, which is finite additivity
        let left: Vec<usize> = (0..4).collect();
        let right: Vec<usize> = (4..8).collect();
        assert_eq!(
            mu.mass_of(&left) + mu.mass_of(&right),
            mu.mass_of(&[0, 1, 2, 3, 4, 5, 6, 7])
        );
        // an index outside the space is dropped rather than an error, so the event
        // with it answers as the event without it
        assert_eq!(mu.indicator(&[1, 99]), mu.indicator(&[1]));
        assert_eq!(mu.mass_of(&[1, 99]), mu.mass_of(&[1]));

        // normalized divides the total mass out, and is the constructor the
        // sampling engine uses on a measure that does not sum to one
        let total: Rational = mu.weights().iter().sum();
        assert_eq!(total, r("101/100"));
        let rescaled = Measure::normalized(mu.weights()).unwrap();
        assert_eq!(rescaled.n(), mu.n());
        for (a, b) in rescaled.weights().iter().zip(mu.weights()) {
            assert_eq!(*a, b / &total);
        }
        // the rescaled measure sums to one, so the checking constructor accepts it
        assert_eq!(Measure::new(rescaled.weights()).unwrap().total_mass(), 1.0);
        // a total of zero is an error rather than a division by zero
        assert!(matches!(
            Measure::normalized(&[rat_zero(), rat_zero()]),
            Err(Error::MassNotOne(_))
        ));
        // `normalized` checks the total but not the signs, which is why
        // `Measure::new` is the checking one and `normalized` is not
        let mixed = Measure::normalized(&[rat_int(-1), rat_int(3)]).unwrap();
        let want = vec![rat_float(-0.5).unwrap(), rat_float(1.5).unwrap()];
        assert_eq!(mixed.weights(), want.as_slice());
    }
}

#[cfg(test)]
mod trait_free_tests {
    use super::*;

    /// The constants and the float conversion without naming a trait: the crate
    /// list admits num-traits only as far as num-rational pulls it in, so the
    /// library builds zero, one, the absolute value and the float form itself.
    /// Fractions with more digits than the largest float has are still ordinary numbers.
    #[test]
    fn long_fractions_become_ordinary_floats() {
        let long = |digits: u32| num_bigint::BigInt::from(10).pow(digits);
        for digits in [0, 100, 300, 307, 308, 309, 310, 400, 5000] {
            for (a, b) in [(1, 3), (-22, 7), (999, 1000), (5, 1)] {
                let r = Rational::new(long(digits) * a + 1, long(digits) * b + 7);
                let want = if digits == 0 { (a + 1) as f64 / (b + 7) as f64 } else { a as f64 / b as f64 };
                assert!((rat_f64(&r) / want - 1.0).abs() < 1e-15, "{digits} {a}/{b}: {}", rat_f64(&r));
            }
        }
        // only one side is long
        assert!((rat_f64(&Rational::new(long(300), long(310) + 1)) / 1e-10 - 1.0).abs() < 1e-15);
        assert!((rat_f64(&Rational::new(-long(320) - 1, long(20))) / -1e300 - 1.0).abs() < 1e-15);
        assert_eq!(rat_f64(&Rational::new(long(900), 1.into())), f64::INFINITY);
        assert_eq!(rat_f64(&Rational::new(1.into(), long(900))), 0.0);
    }

    #[test]
    fn zero_one_abs_and_float() {
        assert_eq!(rat_zero(), rat_int(0));
        assert_eq!(rat_one(), rat_int(1));
        assert_eq!(rat_abs(&rat_int(-3)), rat_int(3));
        assert_eq!(rat_abs(&rat_int(3)), rat_int(3));
        assert_eq!(rat_abs(&rat_zero()), rat_zero());
        // the float form is the correctly rounded value of the ratio
        assert_eq!(rat_f64(&rat_one()), 1.0);
        assert_eq!(rat_f64(&rat_zero()), 0.0);
        assert_eq!(rat_f64(&rat_int(-7)), -7.0);
        let a = rat_f64(&r_at("3899/15625"));
        assert!((a - 0.249536).abs() < 1e-6, "{a}");
        let b = rat_f64(&r_at("-722800/870221"));
        assert!((b + 0.8305936).abs() < 1e-6, "{b}");
        // and it is the correctly rounded value of the ratio
        assert!((rat_f64(&r_at("1/3")) - 1.0 / 3.0).abs() < 1e-16);
        assert!((rat_f64(&r_at("22/7")) - 22.0 / 7.0).abs() < 1e-15);
        assert!((rat_f64(&r_at("-101/100")) + 1.01).abs() < 1e-15);
        assert_eq!(rat_f64(&r_at("17")), 17.0);
        // a ratio whose halves do not fit an f64 exactly still rounds correctly
        let big = r_at("12345678901234567890/7");
        assert!((rat_f64(&big) - 12345678901234567890.0 / 7.0).abs() < 1e3);
    }

    fn r_at(s: &str) -> Rational {
        Rational::from_str(s).unwrap()
    }

    /// A partition of a larger space is a well-formed `AtomSpace`, so the
    /// functions that condition on one must answer an error rather than index
    /// past the measure.
    #[test]
    fn a_partition_bigger_than_the_space_is_an_error() {
        let mu = Measure::from_weights_unchecked(vec![r_at("1/2"), r_at("1/2")]);
        let f = vec![r_at("0"), r_at("1")];
        let too_big = AtomSpace::new(&[vec![0, 1, 2]]).unwrap();
        let out = conditional_expectation(&mu, &f, &too_big);
        assert!(out.is_err(), "{out:?}");
        // the projection answers the zero matrix instead of panicking
        assert_eq!(projection_matrix(&mu, &too_big), vec![vec![rat_zero(); 2]; 2]);
        // and a partition of the space itself still works
        let ok = AtomSpace::new(&[vec![0, 1]]).unwrap();
        assert_eq!(
            conditional_expectation(&mu, &f, &ok).unwrap(),
            vec![r_at("1/2")]
        );
    }
    /// The decimals in the comments of `blp_error_is_the_residual_not_its_square`
    /// are the correct roundings of the fractions beside them.
    #[test]
    fn the_decimal_figures_round_to_the_rationals() {
        let pairs = [
            ("374535125/737894248", 0.507573f64),
            ("113241368476145/105336311252234", 1.075046),
            ("799311/682496", 1.171159),
            ("92371025668740/89243769890647", 1.035042),
            ("2320289886375/1102522631486", 2.104528),
        ];
        for (rat, decimal) in pairs {
            let v = rat.parse::<Rational>().unwrap();
            let f = crate::rat_f64(&v);
            // a six-place rounding is within half a unit of the last place; a
            // changed digit in the sixth place would be a unit off, which is twice
            // this bound
            assert!(
                (f - decimal).abs() < 1e-6,
                "{rat} = {f:.9}, which does not round to {decimal}"
            );
        }
    }

    /// What cannot happen does not decide whether a process is a martingale.
    #[test]
    fn a_martingale_may_do_anything_where_nothing_happens() {
        let rats = |v: &[&str]| v.iter().map(|s| std::str::FromStr::from_str(s).unwrap()).collect::<Vec<Rational>>();
        let mu = Measure::new(&rats(&["1", "0"])).unwrap();
        let constant = vec![rats(&["0", "5"]), rats(&["0", "5"])];
        let known = Filtration::new(&[vec![vec![0], vec![1]]]).unwrap();
        assert!(martingale_test(&mu, &constant, &known).unwrap().is_martingale);
        let moves = vec![rats(&["0", "5"]), rats(&["1", "5"])];
        assert_eq!(martingale_test(&mu, &moves, &known).unwrap().max_residual, rat_one());
    }

    /// An event is a set, so naming an outcome twice changes nothing.
    #[test]
    fn an_outcome_named_twice_counts_once() {
        let rats = |v: &[&str]| v.iter().map(|s| std::str::FromStr::from_str(s).unwrap()).collect::<Vec<Rational>>();
        let mu = Measure::new(&rats(&["1/2", "1/3", "1/6"])).unwrap();
        for event in [vec![0, 0], vec![2, 0, 2], vec![1, 0, 1, 99], vec![]] {
            assert_eq!(mu.mass_of(&event), mu.expectation(&mu.indicator(&event)), "{event:?}");
        }
    }
}
