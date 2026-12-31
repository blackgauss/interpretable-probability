//! Evaluate partial pooling over the leaves of the saved binary benchmark trees.
//! Run from workspace root after benchmarks/learning/run.py 1.
use iprob::{pool, rat_f64, rat_int as r, Beta, Rational};
use iprob_data::Dataset;
use iprob_tabular::Fitted;
use serde_json::Value;
use std::fs;
fn counts(node: &Value, out: &mut Vec<(u64, u64)>) {
    if let Some(i) = node["leaf"].as_u64() {
        assert_eq!(i as usize, out.len());
        out.push((
            node["sum"][1].as_str().unwrap().parse().unwrap(),
            node["rows"].as_array().unwrap().len() as u64,
        ));
    } else {
        counts(&node["left"], out);
        counts(&node["right"], out);
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("task,fold,leaves,exact,raw_brier,fixed_brier,mixed_brier");
    for task in ["Wine", "Bank", "Breast", "Spam"] {
        for fold in 0..5 {
            let root = format!("benchmarks/learning/cache/{task}{fold}");
            let v: Value =
                serde_json::from_str(&fs::read_to_string(format!("{root}/model1.json"))?)?;
            let model = Fitted::from_value(&v)?;
            assert_eq!(model.classes(), ["0", "1"]);
            assert_eq!(v["model"]["trees"].as_array().unwrap().len(), 1);
            let mut groups = vec![];
            counts(&v["model"]["trees"][0], &mut groups);
            let mean: Rational = v["model"]["prior"][1].as_str().unwrap().parse()?;
            let candidates = [1, 4, 16, 64].map(|w| (Beta::around(&mean, &r(w)).unwrap(), r(1)));
            let law = pool(&candidates, &groups)?;
            let estimates: Vec<_> = groups
                .iter()
                .enumerate()
                .map(|(j, &(y, n))| {
                    let fixed = candidates[1].0.after(y, n).unwrap().mean();
                    [
                        r(y as i64) / r(n as i64),
                        fixed,
                        law.group(j).unwrap().mean(),
                    ]
                })
                .collect();
            let test = Dataset::from_csv(&fs::read_to_string(format!("{root}/test.csv"))?)?;
            let rows = model.encode(&test, &(0..test.len()).collect::<Vec<_>>())?;
            let labels = fs::read_to_string(format!("{root}/truth.txt"))?;
            assert_eq!(labels.lines().count(), rows.len());
            let mut loss = [0.; 3];
            for (row, label) in rows.iter().zip(labels.lines()) {
                let pred = &estimates[model.model().assignments(row)?[0]];
                assert_eq!(model.model().predict(row)?[1], pred[0]);
                let actual = label.parse::<f64>()?;
                for (x, q) in loss.iter_mut().zip(pred) {
                    *x += (rat_f64(q) - actual).powi(2);
                }
            }
            let [a, b, c] = loss.map(|x| x / rows.len() as f64);
            println!(
                "{task},{fold},{},{},{a:.8},{b:.8},{c:.8}",
                groups.len(),
                law.exact()
            );
        }
    }
    Ok(())
}
