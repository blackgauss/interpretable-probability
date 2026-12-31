//! Exact decision and predictive scores on an indexed population.
//! Inputs must be aligned to the same observation order. No fitted tree required.

use super::{qs, r, rat_zero, Information, Result, Rows, Task, Q};
use serde_json::{json, Value};

pub(super) fn total(n: usize, weights: Option<&[Q]>) -> Result<Q> {
    if n == 0 {
        return Err("empty evaluation population".into());
    }
    let Some(w) = weights else { return Ok(r(n)) };
    if w.len() != n || w.iter().any(|x| x < &rat_zero()) {
        return Err("expected one nonnegative mass per observation".into());
    }
    let mass: Q = w.iter().sum();
    if mass == rat_zero() {
        return Err("zero total evaluation mass".into());
    }
    Ok(mass)
}

fn check_law(p: &[Q], k: usize) -> Result<()> {
    if p.len() != k || p.iter().any(|x| x < &rat_zero()) || p.iter().sum::<Q>() != r(1) {
        return Err("expected aligned probability rows with unit sum".into());
    }
    Ok(())
}

/// Weighted held-out mean squared error or sum-of-classes Brier loss.
/// For two classes this is twice the single-coordinate binary Brier loss.
/// Targets are scalar responses or integer class indices.
pub fn score(task: Task, predictions: &Rows, targets: &[Q], weights: Option<&[Q]>) -> Result<Q> {
    if predictions.len() != targets.len() {
        return Err("target length mismatch".into());
    }
    score_by(task, targets, weights, |i| &predictions[i])
}

// Consume one prediction at a time when selecting depth.
pub(super) fn score_by<P: AsRef<[Q]>>(
    task: Task,
    targets: &[Q],
    weights: Option<&[Q]>,
    mut predict: impl FnMut(usize) -> P,
) -> Result<Q> {
    task.check()?;
    let mass = total(targets.len(), weights)?;
    let mut terms = Vec::with_capacity(targets.len());
    for (i, y) in targets.iter().enumerate() {
        if weights.is_some_and(|w| w[i] == rat_zero()) {
            continue;
        }
        let prediction = predict(i);
        let p = prediction.as_ref();
        let mut loss = match task {
            Task::Regression => {
                if p.len() != 1 {
                    return Err("expected one regression prediction per row".into());
                }
                let e = &p[0] - y;
                &e * &e
            }
            Task::Classification(k) => {
                check_law(p, k)?;
                let j = task.class(y)?;
                p.iter()
                    .enumerate()
                    .map(|(a, q)| {
                        let e = q - r(usize::from(a == j));
                        &e * &e
                    })
                    .sum()
            }
        };
        if let Some(w) = weights {
            loss *= &w[i];
        }
        terms.push(loss);
    }
    // Keep denominators balanced for mixtures with many distinct leaf masses.
    while terms.len() > 1 {
        terms = terms.chunks(2).map(|p| p.iter().sum()).collect();
    }
    Ok(terms.pop().unwrap() / mass)
}

#[derive(Debug)]
struct Choice {
    law: Vec<Q>,
    value: Q,
    optimal_actions: Vec<usize>,
}

fn choose(law: Vec<Q>, u: &Rows) -> Choice {
    let expected: Vec<Q> = (0..u[0].len())
        .map(|a| law.iter().zip(u).map(|(p, row)| p * &row[a]).sum())
        .collect();
    let value = expected.iter().max().unwrap().clone();
    let optimal_actions = expected
        .iter()
        .enumerate()
        .filter_map(|(i, q)| (q == &value).then_some(i))
        .collect();
    Choice {
        law,
        value,
        optimal_actions,
    }
}

/// Exact expected improvements over discarding the observation.
#[derive(Debug)]
pub struct Decision {
    pub gain: Q,
    /// Scalar Brier reduction for two classes, sum over classes otherwise.
    pub brier_reduction: Q,
    baseline: Choice,
    groups: Vec<(Q, Option<Choice>)>,
}

impl Decision {
    /// Rational strings and zero-based action and group indices. Zero-mass
    /// groups have no posterior law. All maximizing actions are returned.
    pub fn explanation(&self) -> Value {
        let b = &self.baseline;
        let groups:Vec<_>=self.groups.iter().enumerate().map(|(i,(mass,c))|{
            json!({"group":i,"mass":mass.to_string(),"law":c.as_ref().map(|x|qs(&x.law)),
            "optimal_actions":c.as_ref().map(|x|&x.optimal_actions),"value":c.as_ref().map(|x|x.value.to_string())})
        }).collect();
        json!({"prior":qs(&b.law),"baseline":b.value.to_string(),"optimal_actions":b.optimal_actions,
        "value":(&b.value+&self.gain).to_string(),"gain":self.gain.to_string(),
        "laws_differ":self.brier_reduction>rat_zero(),"brier_reduction":self.brier_reduction.to_string(),
        "groups":groups})
    }
}

/// Evaluate an observation of a partition under a reference population.
/// Each row supplies a conditional class distribution. Utility is indexed
/// by class then action. Accumulate the joint class/group mass directly,
/// equivalent to inversion followed by the partition arrow and iprob::value.
/// This avoids constructing the dense row-to-group table. The result
/// describes these laws and masses, not held-out performance or causality.
pub fn evaluate(
    info: &Information<'_>,
    laws: &Rows,
    weights: Option<&[Q]>,
    utility: &Rows,
) -> Result<Decision> {
    let mass = total(info.space().size(), weights)?;
    let k = utility.len();
    Task::Classification(k).check()?;
    let actions = utility[0].len();
    if actions == 0 || utility.iter().any(|row| row.len() != actions) {
        return Err("each class needs utilities for the same nonempty action list".into());
    }
    if laws.len() != info.group().len() {
        return Err("reference population and laws must align".into());
    }
    // Tie lists can contain every action for every group.
    if k.saturating_mul(info.groups().max(actions)) > 1_000_000
        || info.groups().saturating_mul(actions) > 1_000_000
    {
        return Err("evaluation exceeds one million cells".into());
    }
    let mut joint = vec![vec![rat_zero(); k]; info.groups()];
    for (i, (law, &g)) in laws.iter().zip(info.group()).enumerate() {
        check_law(law, k)?;
        for (a, p) in joint[g].iter_mut().zip(law) {
            if let Some(w) = weights {
                *a += p * &w[i]
            } else {
                *a += p
            }
        }
    }
    let prior = (0..k)
        .map(|j| joint.iter().map(|row| &row[j]).sum::<Q>() / &mass)
        .collect();
    let baseline = choose(prior, utility);
    let mut value = rat_zero();
    let mut reduction = rat_zero();
    let mut groups = Vec::with_capacity(joint.len());
    for mut row in joint {
        let m: Q = row.iter().sum();
        if m == rat_zero() {
            groups.push((m, None));
            continue;
        }
        for p in &mut row {
            *p /= &m;
        }
        let c = choose(row, utility);
        value += &m * &c.value;
        // Total variance identity for the Bayes squared-error predictor.
        for (p, q) in c
            .law
            .iter()
            .zip(&baseline.law)
            .take(if k == 2 { 1 } else { k })
        {
            let delta = p - q;
            reduction += &m * &delta * delta;
        }
        groups.push((m, Some(c)));
    }
    Ok(Decision {
        gain: value / &mass - &baseline.value,
        brier_reduction: reduction / mass,
        baseline,
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{value, Arrow, Space};
    #[test]
    fn rare_class() {
        let s = Space::numbered("i", 3).unwrap();
        let info = Information::everything(&s);
        let rows = vec![
            vec![r(49) / r(50), r(1) / r(50)],
            vec![r(43) / r(50), r(7) / r(50)],
            vec![r(0), r(1)],
        ];
        let w = [r(9) / r(2), r(9) / r(2), r(0)];
        let acc = vec![vec![r(1), r(0)], vec![r(0), r(1)]];
        let u = vec![vec![r(0), -r(1)], vec![-r(9), r(0)]];
        let accurate = evaluate(&info, &rows, Some(&w), &acc).unwrap();
        assert_eq!(accurate.gain, r(0));
        assert_eq!(accurate.brier_reduction, r(9) / r(2500));
        let special = evaluate(&info, &rows, Some(&w), &u).unwrap();
        assert_eq!(special.gain, r(1) / r(5));
        assert_eq!(special.explanation()["prior"], json!(["23/25", "2/25"]));
        assert!(special.explanation()["groups"][2]["law"].is_null());
        let reversed = rows
            .iter()
            .map(|row| row.iter().rev().cloned().collect())
            .collect::<Vec<_>>();
        assert_eq!(
            evaluate(&info, &reversed, Some(&w), &[u[1].clone(), u[0].clone()])
                .unwrap()
                .gain,
            special.gain
        );
        let tie = evaluate(&info, &rows, None, &[vec![r(1), r(1)], vec![r(1), r(1)]]).unwrap();
        assert_eq!(tie.explanation()["optimal_actions"], json!([0, 1]));
        assert!(evaluate(&info, &rows, None, &[vec![r(1)], vec![]]).is_err());
        assert!(evaluate(&info, &rows, Some(&[-r(1), r(1), r(3)]), &u).is_err());
        assert!(evaluate(&info, &rows, Some(&[r(0), r(0), r(0)]), &u).is_err());
        assert!(evaluate(&info, &rows[..2], None, &u).is_err());
    }
    #[test]
    fn dense_oracle_and_refinement() {
        let s = Space::numbered("row", 6).unwrap();
        let y = Space::numbered("y", 3).unwrap();
        let w: Vec<_> = (1..7).map(r).collect();
        let pop = Arrow::state(&s, &w.iter().map(|q| q / r(21)).collect::<Vec<_>>()).unwrap();
        let rows: Vec<_> = (0..6)
            .map(|i| vec![r(i) / r(6), r(5 - i) / r(6), r(1) / r(6)])
            .collect();
        let pred = Arrow::new(&s, &y, &rows).unwrap();
        let prior = pop.then(&pred).unwrap();
        let inv = pred.invert(&pop).unwrap().arrow;
        let u = vec![vec![r(3), -r(1)], vec![-r(2), r(4)], vec![r(0), r(0)]];
        let baseline = value(&Arrow::discard(&y).unwrap(), &prior, &u).unwrap();
        let mut last = (r(0), r(0));
        for per in [6, 3, 1] {
            let part = Information::by(&s, |i| i / per);
            let obs = inv.then(&part.arrow().unwrap()).unwrap();
            let d = evaluate(&part, &rows, Some(&w), &u).unwrap();
            assert_eq!(d.gain, value(&obs, &prior, &u).unwrap() - &baseline);
            if per == 6 {
                assert_eq!(d.gain, r(0));
            }
            assert!(d.gain >= last.0 && d.brier_reduction >= last.1);
            last = (d.gain, d.brier_reduction);
        }
        assert!(last.0 > r(0));
    }

    #[test]
    fn score_oracle() {
        let w = [r(2), r(1)];
        let y = [r(1), r(0)];
        let p = [vec![r(1) / r(2), r(1) / r(2)], vec![r(0), r(1)]];
        assert_eq!(
            score(Task::Classification(2), &p, &y, Some(&w)).unwrap(),
            r(1)
        );
        assert_eq!(
            score(
                Task::Regression,
                &[vec![r(1) / r(2)], vec![r(1)]],
                &y,
                Some(&w)
            )
            .unwrap(),
            r(1) / r(2)
        );
        assert!(score(Task::Classification(2), &p, &y, Some(&[])).is_err());
    }
}
