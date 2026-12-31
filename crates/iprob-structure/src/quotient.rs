//! Supervised deterministic quotient of the input columns predicting the last bit.
//! A certified question is conditional on a block. Routing is checked separately.
use super::{evidence::Evidence, search::select};
use iprob::{rat_f64, rat_int, Rational};
use iprob_learning::{Config, Model, Task};
use serde_json::{json, Value};
use std::collections::BTreeMap;
type R<T> = Result<T, String>;
fn input(x: &[usize]) -> Vec<Rational> {
    x[..x.len() - 1]
        .iter()
        .map(|&v| rat_int(v as i64))
        .collect()
}
fn strings(q: &[Rational]) -> Vec<String> {
    q.iter().map(ToString::to_string).collect()
}

pub fn fit(train: &Evidence, val: &Evidence) -> R<Value> {
    train.disjoint(val)?;
    let d = train.rows[0].len() - 1;
    if d > 64 || train.rows.len() * d > 500000 {
        return Err("tree input budget".into());
    }
    let x: Vec<_> = train.rows.iter().map(|r| input(r)).collect();
    let y: Vec<_> = train.rows.iter().map(|r| rat_int(r[d] as i64)).collect();
    let w: Vec<_> = train.weights.iter().map(|&a| rat_int(a as i64)).collect();
    let tree = Model::fit_weighted(
        (0..d).map(super::xname).collect(),
        &x,
        &y,
        Some(&w),
        None,
        Task::Classification(2),
        Config {
            max_depth: 3,
            prior_weight: 1,
            ..Config::default()
        },
    )?;
    let mut costs = vec![];
    let mut loss = vec![];
    let mut choices = vec![];
    for depth in 0..=tree.summary()["depth"].as_u64().ok_or("depth")? as usize {
        let m = tree.simplified(depth)?;
        let mut l = vec![];
        for r in &val.rows {
            l.push((rat_f64(&m.predict(&input(r))?[1]) - r[d] as f64).powi(2))
        }
        loss.push(l);
        costs.push(depth);
        choices.push(m);
    }
    let (i, decision) = select(val, &loss, &costs)?;
    let m = &choices[i];
    let mut blocks = BTreeMap::new();
    for (r, &mass) in train.rows.iter().zip(&train.weights) {
        let row = input(r);
        let id = m.assignments(&row)?[0];
        let entry = blocks
            .entry(id)
            .or_insert((0u64, strings(&m.predict(&row)?)));
        entry.0 += mass;
    }
    let total = rat_int(train.weights.iter().sum::<u64>() as i64);
    let prior: Vec<_> = blocks
        .values()
        .map(|(w, _)| rat_int(*w as i64) / &total)
        .collect();
    let rows: Vec<_> = blocks.values().map(|(_, q)| q).collect();
    let (_, mi) = train.pairs();
    Ok(
        json!({"selected":format!("tree-depth-{i}"),"tree":m.to_value(),"decision":decision,
 "features":d,"training_mutual_information":mi[d][..d],"blocks":blocks.keys().collect::<Vec<_>>(),
 "observed":["block","label"],"nodes":[{"name":"block","parents":[],"rows":[strings(&prior)]},
 {"name":"label","parents":["block"],"rows":rows}]}),
    )
}

/// Load the original tree, route each row and cross-check the saved block law.
pub fn predict(packet: &Value, data: &Evidence) -> R<Vec<(usize, Rational)>> {
    predict_inputs(packet, data.rows.iter().map(|r| &r[..r.len() - 1]))
}
/// Route fresh feature vectors with no label column.
pub fn predict_inputs<'a>(
    packet: &Value,
    rows: impl IntoIterator<Item = &'a [usize]>,
) -> R<Vec<(usize, Rational)>> {
    let m = Model::from_value(&packet["tree"])?;
    if m.task() != Task::Classification(2) || packet["features"] != m.names().len() {
        return Err("expected binary classifier and matching feature map".into());
    }
    let blocks: Vec<usize> =
        serde_json::from_value(packet["blocks"].clone()).map_err(|e| e.to_string())?;
    if blocks.is_empty() || blocks.len() > 8 || blocks.windows(2).any(|w| w[0] >= w[1]) {
        return Err("bad block mapping".into());
    }
    rows.into_iter()
        .map(|r| {
            if r.len() != m.names().len() || r.iter().any(|&b| b > 1) {
                return Err("expected complete binary features".into());
            }
            let row: Vec<_> = r.iter().map(|&b| rat_int(b as i64)).collect();
            let i = blocks
                .binary_search(&m.assignments(&row)?[0])
                .map_err(|_| "missing block")?;
            let q = m.predict(&row)?;
            if packet["nodes"][1]["rows"][i] != json!(strings(&q)) {
                return Err("changed conditional".into());
            }
            Ok((i, q[1].clone()))
        })
        .collect()
}
