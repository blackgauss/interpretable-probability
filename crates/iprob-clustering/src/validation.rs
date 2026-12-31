use super::*;
use density::{proportions, Fold, Transform};
use iprob_learning::representation::{compare, folds, paired};
use serde_json::{json, Value};
use std::collections::BTreeMap;
/// Numerical comparison of coordinate proposal rules. Each fold contains
/// held-out row indices and training uses the complement. Empty uses five
/// seeded folds. Pilot reproduces historical 2D full-fit screening.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    pub policy: String,
    pub pilot: bool,
    pub raw: bool,
    pub budget: usize,
    pub folds: Vec<Vec<usize>>,
}
impl Default for Evaluation {
    fn default() -> Self {
        Self {
            policy: "guarded".into(),
            pilot: false,
            raw: false,
            budget: 100_000_000,
            folds: vec![],
        }
    }
}
#[derive(Debug)]
pub(crate) struct Record {
    pub options: Evaluation,
    pub report: Value,
    pub raw: Vec<Vec<f64>>,
    pub transform: Transform,
}
type Scores = BTreeMap<String, [f64; 2]>;
fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
fn gather<T: Clone>(a: &[T], ids: &[usize]) -> Vec<T> {
    ids.iter().map(|&i| a[i].clone()).collect()
}
fn divide(
    v: &[Vec<f64>],
    w: &[Q],
    ids: &[usize],
    config: &Config,
    raw: bool,
) -> Result<(Cluster, Transform, Vec<f64>)> {
    let x = gather(v, ids);
    let weights = gather(w, ids);
    let p = proportions(&weights)?;
    let t = Transform::fit(&x, &p, raw);
    Ok((
        Cluster::fit(t.apply(&x)?, Some(weights), config.clone())?,
        t,
        p,
    ))
}
struct Trial<'a> {
    x: &'a [Vec<f64>],
    w: &'a [Q],
    cfg: &'a Config,
    opt: &'a Evaluation,
}
impl Trial<'_> {
    fn run(&self, model: &Cluster) -> Result<Value> {
        let opt = self.opt;
        let (n, d) = (self.x.len(), self.x[0].len());
        let mut costs: Vec<Scores> = vec![];
        let mut kde = [vec![], vec![], vec![]];
        let mut splits = vec![];
        let timed = std::env::var_os("IPROB_EVAL_TIMING").is_some();
        let mut gaussian_work = 0usize;
        let mut stable = Value::Null;
        for (fold, test) in opt.folds.iter().enumerate() {
            let clock = timed.then(std::time::Instant::now);
            let mut keep = vec![true; n];
            for &i in test {
                keep[i] = false
            }
            let train: Vec<_> = (0..n).filter(|&i| keep[i]).collect();
            let (m, t, p) = divide(self.x, self.w, &train, self.cfg, opt.raw)?;
            let q = t.apply(&gather(self.x, test))?;
            let idx = m.route(&q)?.into_iter().map(|(i, _)| i).collect();
            let test_w = gather(self.w, test);
            let f = Fold {
                model: &m,
                p,
                q,
                w: proportions(&test_w)?,
                idx,
            };
            if fold == 0 && train.len() >= 4 {
                let mut sets = vec![];
                for j in 0..2 {
                    let ids: Vec<_> = train.iter().skip(j).step_by(2).copied().collect();
                    let (sub, map, _) = divide(self.x, self.w, &ids, self.cfg, opt.raw)?;
                    sets.push(sub.predict(&map.apply(&gather(self.x, test))?)?);
                }
                stable = compare(&sets[0], &sets[1], Some(&test_w))?;
            }
            let micros = || clock.map_or(0, |t| t.elapsed().as_micros());
            let refit = micros();
            let mut c = Scores::new();
            // Different generators can realize the same canonical observation.
            // Keep each rule for coverage, but solve identical laws only once.
            let mut solved = BTreeMap::new();
            for candidate in m.candidates() {
                if let Some(&value) = solved.get(&candidate.labels) {
                    c.insert(candidate.name.clone(), value);
                    continue;
                }
                gaussian_work = gaussian_work
                    .saturating_add(d * d * (train.len() + candidate.groups * (d + test.len())));
                if gaussian_work > 2_000_000_000 {
                    return Err("Gaussian evaluation exceeds two billion covariance and triangular solve terms".into());
                }
                let value = f.gaussian(candidate)?;
                solved.insert(&candidate.labels, value);
                c.insert(candidate.name.clone(), value);
            }
            c.insert("native".into(), c[&m.selected().name]);
            costs.push(c);
            let gaussian = micros() - refit;
            for (list, v) in kde.iter_mut().zip(f.kde()?) {
                list.push(v)
            }
            if timed {
                eprintln!(
                    "evaluation_us fold={fold} refit={refit} gaussian={gaussian} kernel={}",
                    micros() - refit - gaussian
                )
            }
            splits.push(json!({
                "fold":fold,
                "native": m.selected().name,
                "training_rows": train.len(),
                "training_mass": m.weights.iter().sum::<Q>().to_string(),
                "validation_rows": test.len(),
                "validation_mass": test_w.iter().sum::<Q>().to_string()
            }));
        }
        let b = (0..3)
            .min_by(|&i, &j| mean(&kde[i]).total_cmp(&mean(&kde[j])))
            .unwrap();
        let kde_bits = mean(&kde[b]);
        let kde_se = (kde[b].iter().map(|v| (v - kde_bits).powi(2)).sum::<f64>()
            / ((costs.len() - 1) * costs.len()) as f64)
            .sqrt();
        if !kde_bits.is_finite() || !kde_se.is_finite() {
            return Err("numerical overflow in reference density".into());
        }
        let native: Vec<_> = costs.iter().map(|c| c["native"][0]).collect();
        let incumbent = model.selected();
        let mut keys = vec!["trivial".to_string()];
        if opt.pilot {
            keys = model.candidates().iter().map(|c| c.name.clone()).collect()
        } else {
            for family in model.families() {
                for count in 2..=self.cfg.scales {
                    keys.push(format!("{}-{count}", family.name))
                }
            }
        }
        keys.push("native".into());
        let mut rules = vec![];
        let mut ranks: [Vec<(f64, String)>; 3] = Default::default();
        let charge = (1 + d + d * (d + 1) / 2) as f64 * 0.5 * (n as f64).log2() / n as f64;
        for key in &keys {
            let missing = costs.iter().filter(|c| !c.contains_key(key)).count();
            let values: Vec<_> = costs
                .iter()
                .map(|c| c.get(key).unwrap_or(&c["native"])[0])
                .collect();
            let marginal: Vec<_> = costs
                .iter()
                .map(|c| c.get(key).unwrap_or(&c["native"])[1])
                .collect();
            let candidate = if key == "native" {
                Some(incumbent)
            } else {
                model.candidates().iter().find(|c| &c.name == key)
            };
            let eligible = missing == 0 || opt.pilot;
            let bits = mean(&values);
            let mix = mean(&marginal);
            if key != "native" {
                if eligible {
                    ranks[0].push((bits, key.clone()));
                    ranks[1].push((mix, key.clone()))
                }
                ranks[2].push((bits, key.clone()));
            }
            let groups = candidate.map(|c| c.groups);
            rules.push(json!({
                "name":key,
                "groups": groups,
                "missing": missing,
                "missing_folds": costs.iter().enumerate().filter_map(|(i,c)|(!c.contains_key(key)).then_some(i)).collect::<Vec<_>>(),
                "eligible": eligible,
                "bits": eligible.then_some(bits),
                "marginal": eligible.then_some(mix),
                "folds": costs.iter().enumerate().map(|(i,c)| (opt.pilot||c.contains_key(key)).then_some(values[i])).collect::<Vec<_>>(),
                "fallback_bits": bits,
                "paired": if eligible{paired(&values,&native)?}else{Value::Null},
                "penalty": groups.map(|g|charge*g.saturating_sub(incumbent.groups) as f64)
            }));
        }
        for rank in &mut ranks {
            rank.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        let winner = |i: usize| model.candidates().iter().find(|c| c.name == ranks[i][0].1);
        let code = winner(0).unwrap_or(incumbent);
        let relation = compare(&code.labels, &incumbent.labels, Some(self.w))?;
        let penalty = charge * code.groups.saturating_sub(incumbent.groups) as f64;
        let guard = |policy: &str, rank: usize| {
            let Some(c) = winner(rank) else {
                return (incumbent, "requested rule missing on refit");
            };
            let bits = ranks[rank][0].0;
            if policy != "no_split" && incumbent.groups == 1 {
                return (incumbent, "incumbent did not split");
            }
            if c.groups <= incumbent.groups {
                return (incumbent, "no increase in group count");
            }
            if policy == "refinement" && relation["relation"] != "refinement" {
                return (incumbent, "not a strict refinement");
            }
            if policy != "no_kde" && bits >= kde_bits + kde_se {
                return (incumbent, "continuous density preferred");
            }
            let paid = if policy == "no_penalty" {
                0.
            } else {
                charge * (c.groups - incumbent.groups) as f64
            };
            if bits + paid >= mean(&native) {
                return (incumbent, "insufficient improvement after charge");
            }
            (c, "passed guards")
        };
        let mut choices = json!({
            "native":incumbent.name,
            "trivial": "trivial",
            "code": code.name,
            "marginal": winner(1).unwrap_or(incumbent).name
        });
        let mut reasons = json!({
            "native":"geometric choice",
            "trivial": "one group",
            "code": if winner(0).is_some(){"lowest two-part loss"}else{"requested rule missing on refit"},
            "marginal": if winner(1).is_some(){"lowest marginal loss"}else{"requested rule missing on refit"}
        });
        for policy in [
            "guarded",
            "no_split",
            "no_kde",
            "no_penalty",
            "refinement",
            "fallback",
        ] {
            let (selected, msg) = guard(policy, if policy == "fallback" { 2 } else { 0 });
            choices[policy] = json!(selected.name);
            reasons[policy] = json!(msg);
        }
        if !choices[&opt.policy].is_string() {
            return Err("unknown evaluation policy".into());
        }
        Ok(json!({
            "gaussian_work":gaussian_work,
            "version": 1,
            "question": "Predict held-out coordinates",
            "units": "bits per observation, minimize",
            "compiler": "not requested",
            "options": opt,
            "splits": splits,
            "rules": rules,
            "choices": choices,
            "reason": reasons[&opt.policy],
            "reasons": reasons,
            "stability_native": stable,
            "code_vs_native": relation,
            "code_request": ranks[0][0].1,
            "runner_up": ranks[0].get(1),
            "marginal_request": ranks[1][0].1,
            "fallback_request": ranks[2][0].1,
            "penalty": penalty,
            "kde_bits": kde_bits,
            "kde_se": kde_se,
            "kde_folds": kde,
            "kde_factor": ([0.25,0.5,1.0][b])
        }))
    }
}
impl Cluster {
    /// Evidence for the original evaluation. Later manual choices and
    /// external pair observations leave this report intact.
    pub fn report(&self) -> Option<&Value> {
        self.evaluated.as_ref().map(|e| &e.report)
    }
    /// Nearest training indices and distances in the fitted metric.
    pub fn route(&self, q: &[Vec<f64>]) -> Result<Vec<(usize, f64)>> {
        if let Some(e) = &self.evaluated {
            geometry::nearest(&self.points, &e.transform.apply(q)?, self.cfg.max_checks)
        } else {
            geometry::nearest(&self.points, q, self.cfg.max_checks)
        }
    }
    /// Refit the native search inside each development fold, then select
    /// on the development population. Keep outer test rows separate.
    pub fn fit_evaluated(
        x: Vec<Vec<f64>>,
        weights: Option<Vec<Q>>,
        cfg: Config,
        mut opt: Evaluation,
    ) -> Result<Self> {
        let n = x.len();
        cfg.check(n)?;
        let d = x[0].len();
        if !(1..=64).contains(&d)
            || x.iter()
                .any(|v| v.len() != d || v.iter().any(|s| !s.is_finite() || s.abs() > 1e130))
        {
            return Err(
                "expected finite rectangular coordinates in 1..64 dimensions of magnitude <= 1e130"
                    .into(),
            );
        }
        let w = weights.unwrap_or_else(|| vec![r(1); n]);
        if w.len() != n {
            return Err("mass count mismatch".into());
        }
        if opt.pilot {
            opt.raw = true;
            if d != 2 || w.iter().any(|q| q != &r(1)) || cfg.k != 16 {
                return Err("pilot assumes 2D unit weights and k=16".into());
            }
        }
        if opt.folds.is_empty() {
            opt.folds = folds(n, 5, 72)?
        }
        let mut seen = vec![false; n];
        let mut work = 0usize;
        if !(2..=32).contains(&opt.folds.len()) {
            return Err("expected 2..32 folds".into());
        }
        for ids in &opt.folds {
            if ids.is_empty()
                || ids.len() > n - 2
                || ids
                    .iter()
                    .any(|&i| i >= n || std::mem::replace(&mut seen[i], true))
            {
                return Err("invalid folds, need disjoint indices, nonempty validation and two training rows".into());
            }
            work = work.saturating_add(ids.len().saturating_mul(n - ids.len()).saturating_mul(d));
        }
        if !seen.iter().all(|&s| s) {
            return Err("validation folds must cover all development rows once".into());
        }
        if work > opt.budget {
            return Err(format!(
                "kernel work {work} exceeds evaluation budget {}",
                opt.budget
            ));
        }
        let transform = Transform::fit(&x, &proportions(&w)?, opt.raw);
        let mut m = Self::fit(transform.apply(&x)?, Some(w.clone()), cfg.clone())?;
        let mut report = Trial {
            x: &x,
            w: &w,
            cfg: &cfg,
            opt: &opt,
        }
        .run(&m)?;
        report["config"] = json!(cfg);
        report["policy"] = json!(opt.policy);
        report["kernel_work"] = json!(work);
        report["standardization"] = json!({"mean":transform.mean,"scale":transform.scale});
        m.select(report["choices"][&opt.policy].as_str().unwrap())?;
        m.decision = "evaluated".into();
        m.evaluated = Some(Record {
            raw: x,
            report,
            options: opt,
            transform,
        });
        Ok(m)
    }
}
