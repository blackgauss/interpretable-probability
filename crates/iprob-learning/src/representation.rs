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

/// Compare observations under one law per row. Always include the constant.
/// Break exact gain ties by group count then input order. This computes
/// decision value under supplied laws, not expected performance on fresh data.
pub fn decide(
    population: &Space,
    candidates: &[(&str, &Information<'_>)],
    laws: &[Vec<Q>],
    weights: Option<&[Q]>,
    utility: &[Vec<Q>],
    max_cells: usize,
) -> Result<Value> {
    let cost = population
        .size()
        .saturating_mul(candidates.len().saturating_add(1))
        .saturating_mul(utility.len())
        .saturating_mul(utility.first().map_or(0, Vec::len));
    if cost > max_cells {
        return Err("decision comparison exceeds cell budget".into());
    }
    let base = Information::nothing(population);
    let mut names = std::collections::BTreeSet::new();
    let mut observations = vec![];
    let mut evidence = vec![];
    let mut ranking = vec![];
    for (i, (name, p)) in std::iter::once(("constant", &base))
        .chain(candidates.iter().copied())
        .enumerate()
    {
        if name.is_empty() || !names.insert(name) {
            return Err("need distinct nonempty candidate names, constant is reserved".into());
        }
        if p.space() != population {
            return Err("decision population mismatch".into());
        }
        let decision = super::evaluation::evaluate(p, laws, weights, utility)?;
        ranking.push((std::cmp::Reverse(decision.gain.clone()), p.groups(), i));
        observations.push((name, p));
        evidence.push(json!({"name":name,"groups":p.groups(),"decision":decision.explanation()}));
    }
    ranking.sort_unstable();
    let (_, _, best) = ranking[0];
    for (row, (_, p)) in evidence.iter_mut().zip(&observations) {
        row["vs_selected"] = compare(p.group(), observations[best].1.group(), weights)?;
    }
    Ok(
        json!({"selected":observations[best].0,"runner_up":ranking.get(1).map(|r|observations[r.2].0),
        "units":"expected utility under supplied laws","direction":"maximize","candidates":evidence,
        "utility":utility.iter().map(|u|super::qs(u)).collect::<Vec<_>>(),
        "reason":"Maximum exact expected gain, then fewest groups, then input order"}),
    )
}

/// Choose the first acceptable loss in increasing complexity order.
/// The tolerance is absolute and in the units of the supplied losses.
pub fn simplest(losses: &[Q], tolerance: &Q) -> Result<usize> {
    if tolerance < &r(0) {
        return Err("tolerance must be nonnegative".into());
    }
    let limit = losses.iter().min().ok_or("need at least one candidate")? + tolerance;
    Ok(losses
        .iter()
        .position(|v| v <= &limit)
        .expect("minimum within tolerance"))
}
