//! Training-only proposals and source-paired validation.
use super::{evidence::Evidence, *};
use iprob_compiler::{Budget, Shape};
type R<T> = Result<T, String>;

/// Lower loss wins. Prefer the simplest candidate within one source-cluster
/// standard error of the best. Equal complexity follows input order.
pub fn select(validation: &Evidence, loss: &[Vec<f64>], complexity: &[usize]) -> R<(usize, Value)> {
    if loss.is_empty()
        || loss.len() > 64
        || loss.len() != complexity.len()
        || loss
            .iter()
            .any(|l| l.len() != validation.rows.len() || l.iter().any(|v| !v.is_finite()))
    {
        return Err("invalid loss bank".into());
    }
    let mass = validation.weights.iter().sum::<u64>() as f64;
    let means: Vec<_> = loss
        .iter()
        .map(|v| {
            v.iter()
                .zip(&validation.weights)
                .map(|(x, &w)| x * w as f64)
                .sum::<f64>()
                / mass
        })
        .collect();
    let best = (0..means.len())
        .min_by(|&a, &b| means[a].total_cmp(&means[b]))
        .unwrap();
    let mut trace = vec![];
    let mut chosen = best;
    for (i, v) in loss.iter().enumerate() {
        let diff = means[i] - means[best];
        let mut clusters = BTreeMap::new();
        for (j, &x) in v.iter().enumerate() {
            *clusters.entry(validation.ids[j]).or_insert(0.) +=
                (x - loss[best][j] - diff) * validation.weights[j] as f64;
        }
        let n = clusters.len() as f64;
        if n < 2. {
            return Err("need independent validation sources".into());
        }
        let se = (clusters.values().map(|x| x * x).sum::<f64>() * n / (n - 1.)).sqrt() / mass;
        if !se.is_finite() {
            return Err("score overflow".into());
        }
        let eligible = diff <= se + 1e-12;
        if eligible && (complexity[i], i) < (complexity[chosen], chosen) {
            chosen = i
        }
        trace.push(json!({"mean":means[i],"delta":diff,"se":se,"eligible":eligible,"complexity":complexity[i]}));
    }
    Ok((
        chosen,
        json!({"comparisons":trace,"best":best,"chosen":chosen}),
    ))
}
impl Spec {
    /// Estimate before fitting. Outputs index original observations.
    pub fn estimate(&self, outputs: &[usize], budget: Budget) -> R<Shape> {
        self.validate()?;
        let h = self.groups.len();
        let mut widths = vec![self.k; h];
        let mut p = vec![vec![]; h];
        for &(a, b) in &self.edges {
            p[b].push(a);
        }
        let mut map = vec![0; self.order.len()];
        for &i in &self.order {
            map[i] = p.len();
            widths.push(2);
            p.push(
                self.parents[i]
                    .iter()
                    .map(|&j| if h == 0 { map[j] } else { j })
                    .collect(),
            );
        }
        let o = outputs
            .iter()
            .map(|&i| map.get(i).copied().ok_or("unknown output"))
            .collect::<Result<Vec<_>, _>>()?;
        iprob_compiler::estimate(&widths, &p, &o, budget).map_err(|e| e.to_string())
    }
}
impl Fit {
    pub fn predict_logs(&self, data: &Evidence) -> R<Vec<f64>> {
        if data.rows[0].len() != self.spec.order.len() {
            return Err("width mismatch".into());
        }
        self.class
            .log_probabilities(&self.model, &reorder(&data.rows, &self.spec.order))
            .map_err(|e| e.to_string())
    }
}
/// Four-family legacy screen, for integer-weighted folds. Each possible pair
/// receives the original association floor before the more expensive minor.
pub fn screen(train: &Evidence) -> (Vec<Spec>, Value) {
    let (r, mi) = train.pairs();
    let d = r.len();
    let tested = (0..d)
        .map(|i| r[i][..i].iter().filter(|v| v.abs() >= 0.18).count())
        .sum::<usize>();
    let g = group(&r, true);
    let mut tree = plain("observed", d);
    tree.order = vec![0];
    for (a, b) in spanning(&mi) {
        tree.parents[b].push(a);
        tree.order.push(b);
    }
    (
        vec![
            plain("independent", d),
            tree,
            grouped("flat2", &r, vec![(0..d).collect()], 2),
            grouped("tetrad", &r, g, 2),
        ],
        json!({"pairs":d*(d-1)/2,"minor_tests":tested,"witness_pairs":tested*12.min(d-2)*12.min(d-2)}),
    )
}
/// Fit under an optional preflight budget. A rejected proposal contributes
/// diagnostics only. No test data enters this interface.
pub fn discover(
    train: &Evidence,
    val: &Evidence,
    bank: Vec<Spec>,
    seed: u64,
    limit: Option<Budget>,
) -> R<(Fit, Value)> {
    train.disjoint(val)?;
    if bank.len() > 64 {
        return Err("proposal limit".into());
    }
    let mut costs = vec![];
    let mut fits = vec![];
    let mut loss = vec![];
    let mut params = vec![];
    for model in bank {
        let name = model.label.clone();
        let time = std::time::Instant::now();
        let cost = model.estimate(&[0, 1], limit.unwrap_or_default());
        if let Err(ref e) = cost {
            if limit.is_some() {
                costs.push(json!({"label":name,"preflight_refusal":e}));
                continue;
            }
        }
        let fit = match model.fit_weighted(&train.rows, &train.weights, seed, None) {
            Ok(m) => m,
            Err(e) => {
                costs.push(json!({"label":name,"fit_error":e.to_string()}));
                continue;
            }
        };
        let v = fit.predict_logs(val)?;
        if v.iter().any(|v| !v.is_finite()) {
            costs.push(json!({"label":name,"score_error":"nonfinite"}));
            continue;
        }
        costs.push(json!({"label":name,"index":fits.len(),"cost":cost,"largest":fit.peak,"rounds":fit.rounds,"settled":fit.settled,"ms":time.elapsed().as_secs_f64()*1000.}));
        params.push(fit.params);
        loss.push(v.into_iter().map(|z| -z).collect());
        fits.push(fit);
    }
    if fits.is_empty() {
        return Err(format!("no feasible model {costs:?}"));
    }
    let (winner, decision) = select(val, &loss, &params)?;
    Ok((
        fits.swap_remove(winner),
        json!({"trials":costs,"decision":decision}),
    ))
}
