//! A probability *as an observed feature*. These operations never sample a
//! latent value or count multiple hypotheses as independent training rows.
//! For generative marginalization use ordinary shared graph wiring instead.
use crate::Res;
use iprob::{rat_int as r, Rational as Q};
use iprob_learning::{evaluation, representation, Config, Model, Task};
use std::collections::BTreeSet;

/// Disjoint chronological fitting stages (including validation and test).
/// IDs are stable positions, not ordering keys. Use a group ID for correlated
/// observations; a group may repeat within a stage only.
pub fn check_stages(stages: &[Vec<usize>], time: &[usize], group: &[usize]) -> Res<()> {
    if stages.is_empty() || time.len() != group.len() {
        return Err("missing stages or misaligned keys".into());
    }
    let mut seen = BTreeSet::new();
    let mut groups = BTreeSet::new();
    let mut latest = None;
    for stage in stages {
        if stage.is_empty() {
            return Err("empty stage".into());
        }
        let mut end = 0;
        for &i in stage {
            if i >= time.len()
                || !seen.insert(i)
                || groups.contains(&group[i])
                || latest.is_some_and(|v| time[i] <= v)
            {
                return Err(
                    format!("invalid, reused or out-of-order row or group at row {i}").into(),
                );
            }
            end = end.max(time[i]);
        }
        latest = Some(end);
        groups.extend(stage.iter().map(|&i| group[i]));
    }
    Ok(())
}

/// Fit a frozen binary predictor to the exact positive-class probabilities
/// from earlier experts. Each inner vector is a row in names order. Call on
/// disjoint predictions (see [check_stages]) or valid out-of-fold scores.
/// The learner minimizes within-leaf squared error greedily, with shrinkage
/// controlled by Config. It estimates no posterior over model parameters.
pub fn fit_head(
    names: Vec<String>,
    positive: &[Vec<Q>],
    labels: &[Q],
    mass: Option<&[Q]>,
    config: Config,
) -> Res<Model> {
    if positive.iter().flatten().any(|p| p < &r(0) || p > &r(1)) {
        return Err("expected probabilities in [0,1]".into());
    }
    Ok(Model::fit_weighted(
        names,
        positive,
        labels,
        mass,
        None,
        Task::Classification(2),
        config,
    )?)
}

/// Reports in input order. The earliest acceptable candidate wins.
#[derive(Debug)]
pub struct Selection {
    /// Chosen index, also valid in the input.
    pub chosen: usize,
    /// Name, exact sum-of-classes Brier, reason for each decision.
    pub scores: Vec<(String, Q, &'static str)>,
}
/// Compare binary forecasts in increasing order of complexity. Include a
/// constant first to allow stopping. All forecasts must use the same
/// validation rows and order. Never call this on the final test population.
pub fn select(
    candidates: &[(&str, &[Q])],
    targets: &[Q],
    mass: Option<&[Q]>,
    tolerance: &Q,
) -> Res<Selection> {
    let mut names = BTreeSet::new();
    let mut losses = vec![];
    for &(name, p) in candidates {
        if name.is_empty() || !names.insert(name) {
            return Err("expected distinct nonempty candidate names".into());
        }
        let rows: Vec<_> = p.iter().map(|q| vec![r(1) - q, q.clone()]).collect();
        losses.push(evaluation::score(
            Task::Classification(2),
            &rows,
            targets,
            mass,
        )?);
    }
    let chosen = representation::simplest(&losses, tolerance)?;
    let limit = losses.iter().min().unwrap() + tolerance;
    Ok(Selection {
        chosen,
        scores: losses
            .into_iter()
            .enumerate()
            .map(|(i, q)| {
                let reason = if i == chosen {
                    "first within tolerance"
                } else if q > limit {
                    "excess validation loss"
                } else {
                    "earlier candidate sufficient"
                };
                (candidates[i].0.into(), q, reason)
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard_stages() {
        let ids = [0, 1, 2];
        let split = [vec![0, 1], vec![2]];
        check_stages(&split, &ids, &[4, 4, 5]).unwrap();
        assert!(check_stages(&split, &ids, &[4, 3, 4]).is_err());
        assert!(check_stages(&split, &[1, 2, 2], &ids).is_err());
        assert!(check_stages(&[vec![0], vec![0]], &ids, &ids).is_err());
    }
    #[test]
    fn stop_when_deeper_is_worse_or_tied() {
        let y = [r(0), r(1)];
        let flat = [r(1) / r(2), r(1) / r(2)];
        let noisy = [r(1), r(0)];
        let c: [(&str, &[Q]); 3] = [("constant", &flat), ("tied", &flat), ("deep", &noisy)];
        let s = select(&c, &y, None, &r(0)).unwrap();
        assert_eq!(s.chosen, 0);
        assert_eq!(s.scores[2].2, "excess validation loss");
        assert!(select(&c, &y, Some(&[r(0), r(0)]), &r(0)).is_err());
        assert!(select(&[], &y, None, &r(0)).is_err());
        let s = select(
            &[("zero", &[r(0), r(0)]), ("one", &[r(1), r(1)])],
            &y,
            Some(&[r(1), r(3)]),
            &r(0),
        )
        .unwrap();
        assert_eq!(s.chosen, 1);
    }
}
