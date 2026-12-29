//! Naive Bayes as a diagram: copy the label once per feature, send each copy
//! through its own likelihood, and invert. The trained model must be that.

use iprob::{Arrow, Rational, Space};
use serde_json::{json, Value};
use std::str::FromStr;

fn numbers(v: &Value) -> Vec<Rational> {
    let one = |x: &Value| Rational::from_str(x.as_str().unwrap()).unwrap();
    v.as_array().unwrap().iter().map(one).collect()
}

#[test]
fn naive_bayes_is_copy_likelihoods_and_invert() {
    let levels = [2, 3, 2];
    let every: Vec<[usize; 3]> =
        (0..12).map(|i| [i / 6, i / 2 % 3, i % 2]).collect();
    let answer = iprob_train::answer_file(&json!({
        "id": "diagram", "model": "naive_bayes",
        "params": {"classes": 3, "levels": levels, "alpha": "1/2"},
        "data": {"x": [[0, 0, 1], [0, 1, 1], [1, 2, 0], [1, 2, 1], [0, 2, 0], [1, 0, 0], [0, 0, 0]],
                 "y": [0, 0, 1, 1, 2, 2, 0]},
        "predict": every
    }));
    assert_eq!(answer["ok"], true, "{answer}");

    let label = Space::numbered("label", 3).unwrap();
    let prior = Arrow::state(&label, &numbers(&answer["fitted"]["priors"])).unwrap();
    let features: Vec<Arrow> = levels
        .iter()
        .zip(answer["fitted"]["likelihoods"].as_array().unwrap())
        .enumerate()
        .map(|(k, (&n, table))| {
            let rows: Vec<_> = table.as_array().unwrap().iter().map(numbers).collect();
            Arrow::new(&label, &Space::numbered(&format!("feature {k}"), n).unwrap(), &rows).unwrap()
        })
        .collect();
    let model = Arrow::wires(&label, &[0, 0, 0])
        .unwrap()
        .then(&features[0].beside(&features[1]).unwrap().beside(&features[2]).unwrap())
        .unwrap();
    let posterior = model.invert(&prior).unwrap().arrow;

    for (i, row) in every.iter().enumerate() {
        assert_eq!(posterior.source().label(i), row.map(|v| v.to_string()).join(", "));
        assert_eq!(posterior.at(i), numbers(&answer["predictions"][i]["posterior"]), "{row:?}");
    }
}
