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
    discover_for(train, val, bank, seed, &[0, 1], limit)
}
/// Apply the observable query's shape budget before EM.
/// With no limit, preserve candidates even when lowering is unsupported.
pub fn discover_for(
    train: &Evidence,
    val: &Evidence,
    bank: Vec<Spec>,
    seed: u64,
    outputs: &[usize],
    limit: Option<Budget>,
) -> R<(Fit, Value)> {
    let mut session = Session::new(train, val, seed)?;
    let (slot, trace) = session.compare(bank, outputs, limit)?;
    Ok((session.scored.swap_remove(slot).0, trace))
}

/// Fit and score an exact ordered specification once per immutable pair
/// of folds and optimizer seed. Each query checks its own budget afresh.
/// Scores are never reused across parameter changes, edits or refits.
pub struct Session<'a> {
    train: &'a Evidence,
    val: &'a Evidence,
    seed: u64,
    scored: Vec<(Fit, Vec<f64>)>,
}
impl<'a> Session<'a> {
    pub fn new(train: &'a Evidence, val: &'a Evidence, seed: u64) -> R<Self> {
        train.disjoint(val)?;
        Ok(Self {
            train,
            val,
            seed,
            scored: vec![],
        })
    }
    pub fn fitted(&self, slot: usize) -> Option<&Fit> {
        self.scored.get(slot).map(|t| &t.0)
    }
    /// Returns an index into this session, valid while the session lives.
    pub fn compare(
        &mut self,
        bank: Vec<Spec>,
        outputs: &[usize],
        limit: Option<Budget>,
    ) -> R<(usize, Value)> {
        let (train, val, seed) = (self.train, self.val, self.seed);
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
            let cost = model.estimate(outputs, limit.unwrap_or_default());
            if let Err(ref e) = cost {
                if limit.is_some() {
                    costs.push(json!({"label":name,"preflight_refusal":e}));
                    continue;
                }
            }
            let known = self.scored.iter().position(|(f, _)| f.spec == model);
            let slot = if let Some(i) = known {
                i
            } else {
                if self.scored.len() >= 64 {
                    return Err("session candidate limit".into());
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
                self.scored.push((fit, v.into_iter().map(|z| -z).collect()));
                self.scored.len() - 1
            };
            let (fit, values) = &self.scored[slot];
            costs.push(json!({"label":name,"index":fits.len(),"reused":known.is_some(),"cost":cost,"largest":fit.peak,"rounds":fit.rounds,"settled":fit.settled,"ms":time.elapsed().as_secs_f64()*1000.}));
            params.push(fit.params);
            loss.push(values.clone());
            fits.push(slot);
        }
        if fits.is_empty() {
            return Err(format!("no feasible model {costs:?}"));
        }
        let (winner, decision) = select(val, &loss, &params)?;
        Ok((fits[winner], json!({"trials":costs,"decision":decision})))
    }
}
