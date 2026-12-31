//! Comparisons on observed rows, shared by trees and geometric partitions.
//! Labels can be arbitrary. A row index must refer to the same point in both
//! observations. Use [aligned] for separately obtained population orders.
use super::{r, Information, Result, Space, Q};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Reject duplicate or misordered row IDs before comparing two assignments.
pub fn aligned(
    a: (&[usize], &[usize]),
    b: (&[usize], &[usize]),
    weights: Option<&[Q]>,
) -> Result<Value> {
    if a.0 != b.0
        || a.0.len() != a.1.len()
        || a.0.iter().collect::<std::collections::BTreeSet<_>>().len() != a.0.len()
    {
        return Err("expected identical ordered, unique row IDs".into());
    }
    compare(a.1, b.1, weights)
}

/// Compare A relative to B. The disagreement probability uses two independent
/// draws with replacement. The logical relation includes zero-mass rows.
/// No table indexed by the product of the group counts is allocated.
pub fn compare(a: &[usize], b: &[usize], weights: Option<&[Q]>) -> Result<Value> {
    if a.is_empty() || a.len() != b.len() {
        return Err("expected two aligned nonempty observations".into());
    }
    let n = a.len();
    let total = super::evaluation::total(n, weights)?;
    let s = Space::numbered("row", n).map_err(|e| e.to_string())?;
    let x = Information::by(&s, |i| a[i]);
    let y = Information::by(&s, |i| b[i]);
    let both = x.with(&y).map_err(|e| e.to_string())?;
    let relation = match (
        x.tells(&y).map_err(|e| e.to_string())?,
        y.tells(&x).map_err(|e| e.to_string())?,
    ) {
        (true, true) => "equivalent",
        (true, false) => "refinement",
        (false, true) => "coarsening",
        _ => "incomparable",
    };
    let collision = |p: &Information| -> Q {
        if let Some(w) = weights {
            let mut masses = vec![r(0); p.groups()];
            for (&k, v) in p.group().iter().zip(w) {
                masses[k] += v
            }
            masses.iter().map(|v| v * v).sum()
        } else {
            let mut sizes = vec![0usize; p.groups()];
            for &k in p.group() {
                sizes[k] += 1
            }
            let sum: u128 = sizes.into_iter().map(|v| (v as u128).pow(2)).sum();
            Q::from_integer(sum.into())
        }
    };
    let xy = collision(&both);
    let disagreement = (collision(&x) + collision(&y) - r(2) * xy) / (&total * &total);
    Ok(
        json!({"relation":relation,"disagreement":disagreement.to_string(),"rows":n,"mass":total.to_string(),"groups":x.groups(),"other_groups":y.groups(),"joint_groups":both.groups()}),
    )
}

/// Validation indices only. A constrained split can supply its own indices.
pub fn folds(n: usize, k: usize, seed: u64) -> Result<Vec<Vec<usize>>> {
    if !(2..=n).contains(&k) {
        return Err("need 2 through n folds".into());
    }
    let mut ids: Vec<_> = (0..n).collect();
    ids.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let mut start = 0;
    Ok((0..k)
        .map(|i| {
            let end = start + n / k + usize::from(i < n % k);
            let v = ids[start..end].to_vec();
            start = end;
            v
        })
        .collect())
}

/// Descriptive fold dispersion. Overlapping fits need not be independent.
pub fn paired(a: &[f64], b: &[f64]) -> Result<Value> {
    let n = a.len();
    if n == 0 || n != b.len() {
        return Err("need aligned fold scores".into());
    }
    let d: Vec<_> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let mean = d.iter().sum::<f64>() / n as f64;
    let se = (n > 1).then(|| {
        (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64 * (n - 1) as f64)).sqrt()
    });
    if !mean.is_finite() || se.is_some_and(|x| !x.is_finite()) {
        return Err("nonfinite score difference or dispersion".into());
    }
    Ok(
        json!({"mean_delta":mean,"se":se,"deltas":d,"n":n,"interpretation":"descriptive fold dispersion"}),
    )
}

/// Resample independent groups, carrying both losses and original row mass
/// together. The percentile endpoints are empirical order statistics.
/// No refitting is implied. Inputs are per-row losses in the same units.
pub fn resample(
    a: &[Q],
    b: &[Q],
    ids: &[usize],
    weights: Option<&[Q]>,
    draws: usize,
    seed: u64,
) -> Result<Value> {
    if a.len() != b.len() || a.len() != ids.len() || a.is_empty() || draws == 0 {
        return Err("need aligned scores, group IDs and positive draws".into());
    }
    let total = super::evaluation::total(a.len(), weights)?;
    let mut sums = BTreeMap::new();
    let unit = r(1);
    for (i, &id) in ids.iter().enumerate() {
        let w = weights.map_or(&unit, |v| &v[i]);
        if w == &r(0) {
            continue;
        }
        let (diff, mass) = sums.entry(id).or_insert_with(|| (r(0), r(0)));
        *diff += (&a[i] - &b[i]) * w;
        *mass += w
    }
    let groups: Vec<_> = sums.into_values().collect();
    let n = groups.len();
    if n < 2 || draws.saturating_mul(n) > 2_000_000 {
        return Err("need >=2 positive groups and at most 2 million group draws".into());
    }
    let delta = groups.iter().map(|t| &t.0).sum::<Q>() / total;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut samples = Vec::with_capacity(draws);
    for _ in 0..draws {
        let (mut diff, mut mass) = (r(0), r(0));
        for _ in 0..n {
            let (d, w) = &groups[rng.random_range(0..n)];
            diff += d;
            mass += w
        }
        samples.push(diff / mass);
    }
    samples.sort_unstable();
    Ok(
        json!({"delta":delta.to_string(),"groups":n,"draws":draws,"seed":seed,
        "percentiles":[samples[(draws-1)/40].to_string(),samples[(draws-1)*39/40].to_string()],"unit":"resampled groups, fixed predictions"}),
    )
}
