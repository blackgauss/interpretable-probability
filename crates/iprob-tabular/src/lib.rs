//! A fitted row encoder and an exact empirical predictor.
pub mod selection;
use iprob::Rational;
use iprob_data::{number, Dataset, Encoder};
pub use iprob_learning::{Config, Model, Task};
use iprob_train::rat_usize;
use serde_json::{json, Value};
type Result<T> = std::result::Result<T, String>;
type Sample = (Vec<Vec<Rational>>, Vec<Rational>);
pub struct Fitted {
    target: String,
    classes: Vec<String>,
    encoder: Encoder,
    model: Model,
}
/// Column names are local to each population. None gives each row unit mass.
#[derive(Default, Clone, Copy)]
pub struct Weights<'a> {
    pub train: Option<&'a str>,
    pub validation: Option<&'a str>,
}

struct Population {
    ids: Vec<usize>,
    weights: Option<Vec<Rational>>,
}
impl Population {
    fn new(d: &Dataset, weight: Option<&str>) -> Result<Self> {
        let mut ids: Vec<_> = (0..d.len()).collect();
        let weights = if let Some(name) = weight {
            let w = d.view(&ids)?.weights(Some(name))?;
            ids.retain(|&i| w[i] > rat_usize(0));
            if ids.is_empty() {
                return Err("population has zero total weight".into());
            }
            Some(w)
        } else {
            None
        };
        Ok(Self { ids, weights })
    }

    // Evaluation works only on active rows, unlike evidence-bearing training.
    fn active_weights(&self) -> Option<std::borrow::Cow<'_, [Rational]>> {
        self.weights.as_ref().map(|w| {
            if w.len() == self.ids.len() {
                std::borrow::Cow::Borrowed(w.as_slice())
            } else {
                std::borrow::Cow::Owned(self.ids.iter().map(|&i| w[i].clone()).collect())
            }
        })
    }
    fn sample(
        &self,
        d: &Dataset,
        encoder: &Encoder,
        target: &str,
        classes: &[String],
    ) -> Result<Sample> {
        let t = d.column(target)?;
        let mut y = Vec::with_capacity(d.len());
        let mut x = encoder.transform(d, &self.ids)?;
        let sparse = self.ids.len() != d.len();
        for &i in &self.ids {
            let label = &d.row(i)[t];
            if label.is_empty() {
                return Err(format!("missing target at row {i}"));
            }
            let value = if classes.is_empty() {
                number(label)?
            } else {
                rat_usize(
                    classes
                        .binary_search(label)
                        .map_err(|_| format!("unseen validation class {label}"))?,
                )
            };
            if sparse {
                y.resize(i, rat_usize(0))
            }
            y.push(value);
        }
        // Keep original input positions for evidence. Never encode zero-mass cells.
        if sparse {
            y.resize(d.len(), rat_usize(0));
            let mut aligned = vec![Vec::new(); d.len()];
            for (&i, row) in self.ids.iter().zip(x) {
                aligned[i] = row
            }
            for row in &mut aligned {
                if row.is_empty() {
                    row.resize(encoder.names().len(), rat_usize(0))
                }
            }
            x = aligned;
        }
        Ok((x, y))
    }
}
impl Fitted {
    /// Supply a separate validation table for depth selection.
    pub fn fit(
        train: &Dataset,
        target: &str,
        regression: bool,
        validation: Option<&Dataset>,
        cfg: Config,
    ) -> Result<Self> {
        Self::fit_bounded(train, target, regression, validation, cfg, 10_000_000)
    }

    /// Check the combined size of encoded fit and validation tables before
    /// allocating them. This count excludes evidence, labels and fit workspaces.
    pub fn fit_bounded(
        train: &Dataset,
        target: &str,
        regression: bool,
        validation: Option<&Dataset>,
        cfg: Config,
        max_cells: usize,
    ) -> Result<Self> {
        Self::fit_weighted(
            train,
            target,
            regression,
            validation,
            cfg,
            max_cells,
            Weights::default(),
        )
    }

    /// Fit with exact row frequencies or fractional mass. Leaf thresholds and
    /// shrinkage are in raw mass units. Zero-mass rows keep their input positions.
    pub fn fit_weighted(
        train: &Dataset,
        target: &str,
        regression: bool,
        validation: Option<&Dataset>,
        cfg: Config,
        max_cells: usize,
        weights: Weights<'_>,
    ) -> Result<Self> {
        if weights.validation.is_some() && validation.is_none() {
            return Err("validation weight requires validation data".into());
        }
        if [weights.train, weights.validation].contains(&Some(target)) {
            return Err("target cannot be a weight".into());
        }
        let train_pop = Population::new(train, weights.train)?;
        let valid_pop = validation
            .map(|d| Population::new(d, weights.validation))
            .transpose()?;
        let t = train.column(target)?;
        let mut classes = vec![];
        if !regression {
            classes = train_pop
                .ids
                .iter()
                .map(|&i| train.row(i)[t].clone())
                .collect();
            classes.sort();
            classes.dedup();
            if classes.len() < 2 {
                return Err("classification needs at least two training classes".into());
            }
        }
        let features: Vec<_> = train
            .names()
            .iter()
            .filter(|s| s.as_str() != target && Some(s.as_str()) != weights.train)
            .cloned()
            .collect();
        if features
            .iter()
            .any(|s| Some(s.as_str()) == weights.validation)
        {
            return Err("validation weight conflicts with training feature".into());
        }
        let encoder = Encoder::fit(train, &train_pop.ids, &features)?;
        let cells = train
            .len()
            .checked_add(validation.map_or(0, Dataset::len))
            .and_then(|n| n.checked_mul(encoder.names().len()))
            .ok_or("encoded size overflow")?;
        if cells > max_cells {
            return Err(format!("{cells} encoded cells exceed budget {max_cells}. Check identifier columns or increase --max-cells"));
        }
        let (x, y) = train_pop.sample(train, &encoder, target, &classes)?;
        let val = validation
            .zip(valid_pop.as_ref())
            .map(|(v, p)| p.sample(v, &encoder, target, &classes))
            .transpose()?;
        let task = if regression {
            Task::Regression
        } else {
            Task::Classification(classes.len())
        };
        let model = Model::fit_weighted(
            encoder.names().to_vec(),
            &x,
            &y,
            train_pop.weights.as_deref(),
            val.as_ref()
                .zip(valid_pop.as_ref())
                .map(|((a, b), p)| (a.as_slice(), b.as_slice(), p.weights.as_deref())),
            task,
            cfg,
        )?;
        Ok(Self {
            target: target.into(),
            classes,
            encoder,
            model,
        })
    }
    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn classes(&self) -> &[String] {
        &self.classes
    }
    pub fn encode(&self, data: &Dataset, ids: &[usize]) -> Result<Vec<Vec<Rational>>> {
        self.encoder.transform(data, ids)
    }
    pub fn summary(&self) -> Value {
        let model = self.model.summary();
        let depths:Vec<_>=model["history"].as_array().unwrap().iter().enumerate().map(|(i,q)|{
            let loss=q.as_str().unwrap().parse::<Rational>().unwrap();
            json!({"depth":i,"loss":q,"decimal":iprob::rat_f64(&loss),"best":q==&model["best_loss"],"selected":model["selected_depth"]==i,"current":model["depth"]==i})
        }).collect();
        json!({"target":self.target,"classes":self.classes,"model":model,"depths":depths})
    }
    pub fn to_value(&self) -> Value {
        json!({"format":"iprob-tabular/2","target":self.target,"classes":self.classes,"encoder":self.encoder,"model":self.model.to_value()})
    }
    pub fn from_value(v: &Value) -> Result<Self> {
        if !matches!(
            v["format"].as_str(),
            Some("iprob-tabular/1" | "iprob-tabular/2")
        ) {
            return Err("unknown model format".into());
        }
        let target = v["target"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("missing target")?
            .to_owned();
        let classes: Vec<String> =
            serde_json::from_value(v["classes"].clone()).map_err(|e| e.to_string())?;
        let encoder: Encoder =
            serde_json::from_value(v["encoder"].clone()).map_err(|e| e.to_string())?;
        encoder.validate()?;
        if (v["format"] == "iprob-tabular/1") != (v["model"]["format"] == "iprob-learning/1") {
            return Err("inconsistent model versions".into());
        }
        let model = Model::from_value(&v["model"])?;
        if encoder.uses(&target)
            || model.names() != encoder.names()
            || classes.windows(2).any(|a| a[0] >= a[1])
            || classes.iter().any(String::is_empty)
            || model.task()
                != if classes.is_empty() {
                    Task::Regression
                } else {
                    Task::Classification(classes.len())
                }
        {
            return Err("inconsistent schema or class map".into());
        }
        Ok(Self {
            target,
            classes,
            encoder,
            model,
        })
    }
    /// Inspect unseen levels and missing indicators. Strict mode rejects unseen levels.
    pub fn diagnostics(&self, d: &Dataset, strict: bool) -> Result<Vec<iprob_data::Diagnostic>> {
        self.encoder
            .diagnostics(d, &(0..d.len()).collect::<Vec<_>>(), strict)
    }
    pub fn predict(&self, d: &Dataset) -> Result<Vec<Vec<Rational>>> {
        let mut out = Vec::with_capacity(d.len());
        for start in (0..d.len()).step_by(256) {
            let ids: Vec<_> = (start..(start + 256).min(d.len())).collect();
            for row in self.encode(d, &ids)? {
                out.push(self.model.predict(&row)?)
            }
        }
        Ok(out)
    }
    pub fn explain(&self, d: &Dataset, i: usize) -> Result<Value> {
        if i >= d.len() {
            return Err("observation outside dataset".into());
        }
        let x = self.encode(d, &[i])?;
        Ok(
            json!({"target":self.target,"classes":self.classes,"row":i,"diagnostics":self.encoder.diagnostics(d,&[i],false)?,"evidence":self.model.explain(&x[0])?}),
        )
    }
}

impl Fitted {
    /// Export the final conditional-law calculation for one fixed observation.
    /// The finite proof covers the mixture after routing, not the fit or unseen rows.
    pub fn event_program(&self, d: &Dataset, i: usize, label: &str) -> Result<Value> {
        let class = self
            .classes
            .iter()
            .position(|s| s == label)
            .ok_or("unknown class")?;
        if i >= d.len() {
            return Err("observation outside dataset".into());
        }
        let x = self.encode(d, &[i])?;
        let p = self.model.alternatives(&x[0])?;
        let weights = vec![rat_usize(1) / rat_usize(p.len()); p.len()];
        let component = json!({"name":"component","labels":(0..p.len()).map(|j|j.to_string()).collect::<Vec<_>>()});
        let target = json!({"name":"class","labels":self.classes});
        let event = json!({"name":"event","labels":["no","yes"]});
        let laws: Vec<_> = p
            .iter()
            .map(|row| iprob_train::rationals_value(row))
            .collect();
        let membership: Vec<_> = (0..self.classes.len())
            .map(|j| if j == class { ["0", "1"] } else { ["1", "0"] })
            .collect();
        let answer = self.model.predict(&x[0])?[class].to_string();
        Ok(
            json!({"question":{"outputs":["event"],"domain":"all"},"expr":{"then":[
            {"table":{"from":[],"to":[component],"rows":[iprob_train::rationals_value(&weights)]}},
            {"table":{"from":[component],"to":[target],"rows":laws}},
            {"table":{"from":[target],"to":[event],"rows":membership}}
        ]},"expected":answer,"label":label,"row":i}),
        )
    }
}

impl Fitted {
    /// Compare empirical groups and the value of one observable for a population.
    /// The target law is the fitted prediction, not a measured causal effect.
    /// Utility rows follow classes, columns follow actions.
    pub fn value_of_information(
        &self,
        d: &Dataset,
        field: &str,
        utility: &[Vec<Rational>],
    ) -> Result<Rational> {
        Ok(self.decision(d, field, utility, None)?.gain)
    }

    /// Group the fitted laws over positive-mass reference observations. The
    /// returned decision measures information before seeing any other field.
    pub fn decision(
        &self,
        d: &Dataset,
        field: &str,
        utility: &[Vec<Rational>],
        weight: Option<&str>,
    ) -> Result<FieldDecision> {
        if !self.encoder.uses(field)
            || self.classes.is_empty()
            || utility.len() != self.classes.len()
        {
            return Err(
                "expected a fitted classification feature and one utility row per class".into(),
            );
        }
        if weight.is_some_and(|name| self.encoder.uses(name) || name == self.target) {
            return Err("reference weight must be separate from target and features".into());
        }
        let pop = Population::new(d, weight)?;
        let view = d.view(&pop.ids)?;
        let info = view.information(field)?;
        let weights = pop.active_weights();
        let predictions = self.predictions_for(d, &pop.ids)?;
        let decision =
            iprob_learning::evaluation::evaluate(&info, &predictions, weights.as_deref(), utility)?;
        let mut levels = vec![String::new(); info.groups()];
        let j = d.column(field)?;
        for (&i, &g) in pop.ids.iter().zip(info.group()) {
            levels[g].clone_from(&d.row(i)[j]);
        }
        let used = (0..self.encoder.names().len())
            .any(|i| self.encoder.source(i) == Some(field) && self.model.uses_column(i));
        Ok(FieldDecision {
            gain: decision.gain.clone(),
            brier_reduction: decision.brier_reduction.clone(),
            used,
            levels,
            decision,
        })
    }

    fn predictions_for(&self, d: &Dataset, ids: &[usize]) -> Result<Vec<Vec<Rational>>> {
        if ids.len().saturating_mul(self.classes.len().max(1)) > 1_000_000 {
            return Err("evaluation exceeds one million prediction cells".into());
        }
        let mut out = Vec::with_capacity(ids.len());
        for batch in ids.chunks(256) {
            for row in self.encode(d, batch)? {
                out.push(self.model.predict(&row)?)
            }
        }
        Ok(out)
    }

    /// Observed mean squared error for regression or sum-of-classes Brier
    /// loss for classification. Supply a held-out table including the target.
    pub fn loss(&self, d: &Dataset, weight: Option<&str>) -> Result<Rational> {
        if weight.is_some_and(|name| self.encoder.uses(name) || name == self.target) {
            return Err("evaluation weight must be separate from target and features".into());
        }
        let pop = Population::new(d, weight)?;
        let t = d.column(&self.target)?;
        let y = pop
            .ids
            .iter()
            .map(|&i| {
                let label = &d.row(i)[t];
                if self.classes.is_empty() {
                    number(label)
                } else {
                    self.classes
                        .binary_search(label)
                        .map(rat_usize)
                        .map_err(|_| format!("unknown target at row {i}"))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let weights = pop.active_weights();
        iprob_learning::evaluation::score(
            self.model.task(),
            &self.predictions_for(d, &pop.ids)?,
            &y,
            weights.as_deref(),
        )
    }

    /// Recompute pooled leaf estimates from a prefix, without fitting a new tree.
    pub fn simplified(&self, depth: usize) -> Result<Self> {
        Ok(Self {
            target: self.target.clone(),
            classes: self.classes.clone(),
            encoder: self.encoder.clone(),
            model: self.model.simplified(depth)?,
        })
    }
}

impl Fitted {
    /// A readable rendering of the exact comparisons and aggregate evidence.
    /// Use explain for row membership and unrounded machine-readable fields.
    pub fn describe(&self, data: &Dataset, row: usize) -> Result<String> {
        let explanation = self.explain(data, row)?;
        let evidence = &explanation["evidence"];
        let show = |q: &Value| {
            q.as_array()
                .unwrap()
                .iter()
                .map(|v| {
                    let exact = v.as_str().unwrap();
                    let x = iprob::rat_f64(&exact.parse::<Rational>().unwrap());
                    if x.is_finite() {
                        format!("{x:.6}")
                    } else {
                        exact.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut output = vec![if self.classes.is_empty() {
            format!(
                "Estimated mean of {:?} is {}.",
                self.target,
                show(&evidence["prediction"])
            )
        } else {
            format!(
                "Estimated probabilities of {:?} in order {:?} are {}.",
                self.target,
                self.classes,
                show(&evidence["prediction"])
            )
        }];
        for d in explanation["diagnostics"].as_array().unwrap() {
            output.push(format!(
                "Field {} is {}. Used {}.",
                d["field"],
                d["kind"].as_str().unwrap(),
                d["fallback"].as_str().unwrap()
            ));
        }
        let summary = self.model.summary();
        if let Some(depth) = summary["selected_depth"].as_u64() {
            let approx =
                |v: &Value| iprob::rat_f64(&v.as_str().unwrap().parse::<Rational>().unwrap());
            output.push(format!("Validation selected depth {depth}, the shallowest within {:.6} of best loss {:.6}.",approx(&summary["tolerance"]),approx(&summary["best_loss"])));
        }
        if summary["manual"] == true {
            output.push(format!(
                "Manually simplified to depth {}.",
                summary["depth"]
            ));
        }
        for (j, c) in evidence["components"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let path = c["path"]
                .as_array()
                .unwrap()
                .iter()
                .map(|step| {
                    self.encoder.predicate(
                        step["column"].as_u64().unwrap() as usize,
                        &number(step["threshold"].as_str().unwrap())?,
                        step["operator"] == "<=",
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let rule = if path.is_empty() {
                "all rows".into()
            } else {
                path.join(" and ")
            };
            output.push(format!(
                "Tree {} kept {} rows (mass {}) and excluded {} using {}. Weighted target totals [{}] give [{}].",
                j + 1,
                c["n"],c["mass"].as_str().unwrap(),
                c["excluded"],
                rule,
                show(&c["sum"]),
                show(&c["prediction"])
            ));
        }
        if evidence["prior_weight"] != 0 {
            output.push(format!(
                "Each group adds {} pseudo-observations at the training mean [{}].",
                evidence["prior_weight"],
                show(&evidence["prior"])
            ));
        }
        output.push(format!(
            "Each tree has weight {}. Groups may overlap.",
            evidence["weight"].as_str().unwrap()
        ));
        Ok(output.join("\n"))
    }
}

/// Structural usage is independent of utility. A proxy may be valuable even
/// when no split uses it. Groups are raw observed field values.
pub struct FieldDecision {
    pub gain: Rational,
    pub brier_reduction: Rational,
    pub used: bool,
    levels: Vec<String>,
    decision: iprob_learning::evaluation::Decision,
}
impl FieldDecision {
    pub fn explanation(&self) -> Value {
        let mut out = self.decision.explanation();
        out["used_in_splits"] = json!(self.used);
        out["improves_decision"] = json!(self.gain > rat_usize(0));
        for (g, v) in out["groups"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(&self.levels)
        {
            g["observed"] = json!(v);
        }
        out
    }
}
