//! Out-of-sample comparisons of existing fitted tree prefixes.
use super::{Config, Dataset, Fitted, Population, Result, Weights};
use iprob::{Rational as Q, Space};
use iprob_data::{number, SplitSize};
use iprob_learning::{
    evaluation::score,
    representation::{aligned, folds, resample, simplest},
};
use iprob_train::rat_usize as r;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub depth: usize,
    pub min_leaf: usize,
    pub trees: usize,
    pub prior: usize,
    pub seed: u64,
    pub regression: bool,
    pub group: Option<String>,
    pub time: Option<String>,
    pub weight: Option<String>,
    /// One for a fixed three-way split. Otherwise grouped or shuffled cross-validation.
    pub folds: usize,
    pub tolerance: String,
    pub draws: usize,
    pub max_cells: usize,
    /// Optional two chronological cut points for a fixed split.
    pub boundaries: Option<[String; 2]>,
}
impl Default for Options {
    fn default() -> Self {
        let c = Config::default();
        Self {
            depth: c.max_depth,
            min_leaf: c.min_leaf,
            trees: c.trees,
            prior: c.prior_weight,
            seed: c.seed,
            regression: false,
            group: None,
            time: None,
            weight: None,
            folds: 1,
            tolerance: "0".into(),
            draws: 0,
            max_cells: 10_000_000,
            boundaries: None,
        }
    }
}
/// Evidence and the ordinary fitted model can be stored independently.
pub struct Selection {
    pub model: Fitted,
    pub report: Value,
}

struct Trial<'a> {
    data: &'a Dataset,
    target: &'a str,
    opt: &'a Options,
    columns: Vec<usize>,
}
impl Trial<'_> {
    fn rows(&self, ids: &[usize]) -> Result<Dataset> {
        Dataset::new(
            self.columns
                .iter()
                .map(|&i| self.data.names()[i].clone())
                .collect(),
            ids.iter()
                .map(|&i| {
                    self.columns
                        .iter()
                        .map(|&j| self.data.row(i)[j].clone())
                        .collect()
                })
                .collect(),
        )
    }
    fn fit(&self, ids: &[usize]) -> Result<Fitted> {
        let o = self.opt;
        Fitted::fit_weighted(
            &self.rows(ids)?,
            self.target,
            o.regression,
            None,
            Config {
                max_depth: o.depth,
                min_leaf: o.min_leaf,
                trees: o.trees,
                prior_weight: o.prior,
                seed: o.seed,
                ..Config::default()
            },
            o.max_cells,
            Weights {
                train: o.weight.as_deref(),
                validation: None,
            },
        )
    }
}
fn labels(m: &Fitted, d: &Dataset, ids: &[usize]) -> Result<Vec<usize>> {
    let space = Space::numbered("row", ids.len()).map_err(|e| e.to_string())?;
    Ok(m.model()
        .information(&space, &m.encode(d, ids)?)?
        .group()
        .to_vec())
}
fn losses(m: &Fitted, d: &Dataset, active: &[usize]) -> Result<Vec<Q>> {
    let t = d.column(&m.target)?;
    m.predictions_for(d, active)?
        .iter()
        .zip(active)
        .map(|(p, &i)| {
            let s = &d.row(i)[t];
            let y = if m.classes.is_empty() {
                number(s)?
            } else {
                r(m.classes.binary_search(s).map_err(|_| "unseen outcome")?)
            };
            score(m.model.task(), std::slice::from_ref(p), &[y], None)
        })
        .collect()
}

/// IDs index the supplied table. Fitted row IDs index refit_ids.
pub fn evaluate(data: &Dataset, target: &str, o: &Options) -> Result<Selection> {
    let group = o.group.as_deref();
    let time = o.time.as_deref();
    let weight = o.weight.as_deref();
    let tol = number(&o.tolerance)?;
    if tol < r(0) || o.depth > 32 || !(1..=32).contains(&o.folds) || time.is_some() && o.folds != 1
    {
        return Err(
            "require nonnegative tolerance, depth <=32, folds 1..32 and fixed split for time"
                .into(),
        );
    }
    let keys: Vec<_> = [Some(target), group, time, weight]
        .into_iter()
        .flatten()
        .collect();
    if keys.iter().collect::<BTreeSet<_>>().len() != keys.len() {
        return Err("target and metadata must be distinct".into());
    }
    data.column(target)?;
    let cols: Vec<_> = data
        .names()
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (![group, time].contains(&Some(s.as_str()))).then_some(i))
        .collect();
    if data
        .len()
        .saturating_mul(cols.len().max(o.depth + 1))
        .saturating_mul(o.folds)
        > o.max_cells
    {
        return Err("evaluation row-column or row-depth budget exceeded".into());
    }
    let trial = Trial {
        data,
        target,
        opt: o,
        columns: cols,
    };
    let size = if let Some([a, b]) = &o.boundaries {
        SplitSize::Boundaries(number(a)?, Some(number(b)?))
    } else if o.folds == 1 {
        SplitSize::Shares(r(3) / r(5), r(1) / r(5))
    } else {
        SplitSize::Shares(r(4) / r(5), r(0))
    };
    let split = data.split_report(group, time, o.seed, size, weight)?;
    let mut dev = split.train.clone();
    dev.extend(&split.validation);
    let windows = if o.folds == 1 {
        vec![(split.train.clone(), split.validation.clone())]
    } else {
        let view = data.view(&dev)?;
        let ids = if let Some(g) = group {
            view.information(g)?.group().to_vec()
        } else {
            (0..dev.len()).collect()
        };
        let blocks = ids.iter().max().ok_or("empty development split")? + 1;
        folds(blocks, o.folds, o.seed)?
            .into_iter()
            .map(|v| {
                let held: BTreeSet<_> = v.into_iter().collect();
                let mut train = vec![];
                let mut valid = vec![];
                for (&i, g) in dev.iter().zip(&ids) {
                    if held.contains(g) {
                        valid.push(i)
                    } else {
                        train.push(i)
                    }
                }
                (train, valid)
            })
            .collect()
    };
    let mut evidence = vec![];
    let mut total = r(0);
    let mut sums = vec![r(0); o.depth + 1];
    let mut refs = vec![];
    for (train, val) in &windows {
        let m = trial.fit(train)?;
        let v = trial.rows(val)?;
        let mass = data.view(val)?.mass(weight)?;
        let validation = Population::new(&v, weight)?;
        if v.len().saturating_mul(m.encoder.names().len()) > o.max_cells {
            return Err("encoded validation exceeds evaluation budget".into());
        }
        let (x, y) = validation.sample(&v, &m.encoder, target, m.classes())?;
        let by_depth = m
            .model
            .prefix_losses(&x, &y, validation.weights.as_deref())?;
        for (sum, loss) in sums.iter_mut().zip(&by_depth) {
            *sum += loss * &mass;
        }
        total += &mass;
        evidence.push(json!({
            "train": train, "validation": val, "validation_mass": mass.to_string(),
            "loss": by_depth.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "classes": m.classes()
        }));
        if refs.len() < 2 {
            refs.push(m)
        }
    }
    let scores: Vec<_> = sums.into_iter().map(|q| q / &total).collect();
    let mut rank: Vec<_> = (0..scores.len()).collect();
    rank.sort_by_key(|&i| &scores[i]);
    let limit = &scores[rank[0]] + &tol;
    let winner = simplest(&scores, &tol)?;
    let incumbent = trial.fit(&dev)?;
    let model = Fitted {
        target: incumbent.target.clone(),
        classes: incumbent.classes.clone(),
        encoder: incumbent.encoder.clone(),
        model: incumbent.model.selected_prefix(&scores, &tol)?,
    };
    let test = trial.rows(&split.test)?;
    let p = Population::new(&test, weight)?;
    let ids: Vec<_> = p.ids.iter().map(|&i| split.test[i]).collect();
    let weights = p.active_weights();
    let w = weights.as_deref();
    let compare = |a: &[usize], b: &[usize]| aligned((&ids, a), (&ids, b), w);
    let z = labels(&model, &test, &p.ids)?;
    let mut candidates = vec![];
    for (depth, loss) in scores.iter().enumerate() {
        let prefix = incumbent.simplified(depth)?;
        let groups = labels(&prefix, &test, &p.ids)?;
        let stability = if refs.len() == 2 {
            Some(compare(
                &labels(&refs[0].simplified(depth)?, &test, &p.ids)?,
                &labels(&refs[1].simplified(depth)?, &test, &p.ids)?,
            )?)
        } else {
            None
        };
        candidates.push(json!({
            "depth": depth,
            "validation_loss": loss.to_string(),
            "test_loss": prefix.loss(&test,weight)?.to_string(),
            "improvement_over_constant": (&scores[0]-loss).to_string(),
            "improvement_over_previous": depth.checked_sub(1).map(|k|(&scores[k]-loss).to_string()),
            "within_tolerance": loss<=&limit,
            "selected": depth==winner,
            "test_vs_selected": compare(&groups,&z)?,
            "test_membership": groups,
            "stability_first_two_fits": stability
        }));
    }
    let boot = if o.draws > 0 {
        let g = if let Some(name) = group {
            data.view(&ids)?.information(name)?.group().to_vec()
        } else {
            ids.clone()
        };
        let a = losses(&model, &test, &p.ids)?;
        let b = losses(&incumbent, &test, &p.ids)?;
        Some(resample(&a, &b, &g, w, o.draws, o.seed)?)
    } else {
        None
    };
    let report = json!({
        "policy": "prefix/1",
        "question": target,
        "config": o,
        "split": split,
        "units": if o.regression {"squared error"} else {"sum Brier"},
        "direction": "minimize",
        "compiler": "not requested",
        "refit_ids": dev,
        "active_test_ids": ids,
        "folds": evidence,
        "validation_mass": total.to_string(),
        "original": o.depth,
        "selected": winner,
        "best_loss_depth": rank[0],
        "runner_up": rank.into_iter().find(|&d|d!=winner),
        "reason": format!("Depth {winner} is the shallowest with validation loss at most {limit}. Test outcomes did not choose it."),
        "candidates": candidates,
        "test_selected_minus_original": boot
    });
    Ok(Selection { model, report })
}
