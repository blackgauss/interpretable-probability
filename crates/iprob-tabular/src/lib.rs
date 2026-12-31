//! A fitted row encoder and an exact empirical predictor.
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
fn sample(d: &Dataset, encoder: &Encoder, target: &str, classes: &[String]) -> Result<Sample> {
    let t = d.column(target)?;
    let y = (0..d.len())
        .map(|i| {
            let label = &d.row(i)[t];
            if label.is_empty() {
                return Err(format!("missing target at row {i}"));
            }
            if classes.is_empty() {
                number(label)
            } else {
                classes
                    .binary_search(label)
                    .map(rat_usize)
                    .map_err(|_| format!("unseen validation class {label}"))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((encoder.transform(d, &(0..d.len()).collect::<Vec<_>>())?, y))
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
        let t = train.column(target)?;
        let mut classes = vec![];
        if !regression {
            classes = (0..train.len()).map(|i| train.row(i)[t].clone()).collect();
            classes.sort();
            classes.dedup();
            if classes.len() < 2 {
                return Err("classification needs at least two training classes".into());
            }
        }
        let features: Vec<_> = train
            .names()
            .iter()
            .filter(|s| s.as_str() != target)
            .cloned()
            .collect();
        let encoder = Encoder::fit(train, &(0..train.len()).collect::<Vec<_>>(), &features)?;
        let cells = train
            .len()
            .checked_add(validation.map_or(0, Dataset::len))
            .and_then(|n| n.checked_mul(encoder.names().len()))
            .ok_or("encoded size overflow")?;
        if cells > max_cells {
            return Err(format!("{cells} encoded cells exceed budget {max_cells}. Check identifier columns or increase --max-cells"));
        }
        let (x, y) = sample(train, &encoder, target, &classes)?;
        let val = validation
            .map(|v| sample(v, &encoder, target, &classes))
            .transpose()?;
        let task = if regression {
            Task::Regression
        } else {
            Task::Classification(classes.len())
        };
        let model = Model::fit(
            encoder.names().to_vec(),
            &x,
            &y,
            val.as_ref().map(|(a, b)| (a.as_slice(), b.as_slice())),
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
        json!({"target":self.target,"classes":self.classes,"model":self.model.summary()})
    }
    pub fn to_value(&self) -> Value {
        json!({"format":"iprob-tabular/1","target":self.target,"classes":self.classes,"encoder":self.encoder,"model":self.model.to_value()})
    }
    pub fn from_value(v: &Value) -> Result<Self> {
        if v["format"] != "iprob-tabular/1" {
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
            json!({"target":self.target,"classes":self.classes,"row":i,"evidence":self.model.explain(&x[0])?}),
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
        use iprob::{value, Arrow};
        if !self.encoder.uses(field) || self.classes.is_empty() {
            return Err("expected a fitted input column and a classification model".into());
        }
        let ids: Vec<_> = (0..d.len()).collect();
        let view = d.view(&ids)?;
        let info = view.information(field)?;
        // Bound all explicit channels, including the observation arrow.
        if d.len()
            .saturating_mul(info.groups().max(self.classes.len()))
            > 1_000_000
        {
            return Err(
                "value query exceeds one million cells, supply a smaller reference sample".into(),
            );
        }
        let rows = self.encode(d, &ids)?;
        let predictions = self.model.arrow(view.space(), &rows)?;
        let compute = || -> iprob::Result<Rational> {
            let population = Arrow::uniform(view.space())?;
            let prior = population.then(&predictions)?;
            let observations = predictions
                .invert(&population)?
                .arrow
                .then(&info.arrow()?)?;
            let baseline = Arrow::discard(predictions.target())?;
            Ok(value(&observations, &prior, utility)? - value(&baseline, &prior, utility)?)
        };
        compute().map_err(|e| e.to_string())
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
        let evidence = &self.explain(data, row)?["evidence"];
        let show = |q: &Value| {
            q.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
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
                    format!(
                        "{} (observed {}) {} {}",
                        step["feature"],
                        step["value"].as_str().unwrap(),
                        step["operator"].as_str().unwrap(),
                        step["threshold"].as_str().unwrap()
                    )
                })
                .collect::<Vec<_>>();
            let rule = if path.is_empty() {
                "all rows".into()
            } else {
                path.join(" and ")
            };
            output.push(format!(
                "Tree {} kept {} rows and excluded {} using {}. Target totals [{}] give [{}].",
                j + 1,
                c["n"],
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
