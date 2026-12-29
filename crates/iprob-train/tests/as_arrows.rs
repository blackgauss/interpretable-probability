//! Trained models as diagrams. Naive Bayes copies the label once per feature, sends
//! each copy through its own likelihood, and inverts. A Markov chain uses one arrow
//! at every step.

use iprob::{Arrow, ModelClass, Rational, Space};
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

#[test]
fn a_markov_chain_is_one_arrow_used_at_every_step() {
    let sequences =
        vec![vec![0, 1, 1, 2, 0, 1], vec![2, 2, 0], vec![1], vec![1, 0, 0, 1, 2, 2, 2], vec![0, 2], vec![2, 1, 0, 2]];
    let state = Space::numbered("s", 3).unwrap();
    let longest = ModelClass::chain(&state, 7).unwrap();
    for alpha in ["0", "1/2", "3"] {
        let every: Vec<Value> =
            (0..3).flat_map(|i| [0, 1, 5, 12].map(|k| json!({"state": i, "steps": k}))).collect();
        let answer = iprob_train::answer_file(&json!({
            "id": "diagram", "model": "markov_chain",
            "params": {"states": 3, "alpha": alpha}, "data": {"sequences": sequences}, "predict": every
        }));
        assert_eq!(answer["ok"], true, "{answer}");
        let model = longest.learn(&sequences, &Rational::from_str(alpha).unwrap()).unwrap();
        let step = model.conditional(&["s 3"], &["s 4"]).unwrap().arrow;
        for i in 0..3 {
            assert_eq!(step.at(i), numbers(&answer["fitted"]["transition"][i]));
        }
        if alpha == "0" {
            // the trainer adds alpha to the moves only, not to the starts
            assert_eq!(model.joint(&["s 1"]).unwrap().at(0), numbers(&answer["fitted"]["initial"]));
        }
        // further ahead than any sequence went
        let long = ModelClass::chain(&state, 13).unwrap().carry(&model).unwrap();
        for (ask, said) in every.iter().zip(answer["predictions"].as_array().unwrap()) {
            let from = long.set("s 1", &ask["state"].to_string()).unwrap();
            let then = from.joint(&[&format!("s {}", ask["steps"].as_u64().unwrap() + 1)]).unwrap();
            let said = if said.is_array() { said } else { said.as_object().unwrap().values().next().unwrap() };
            assert_eq!(then.at(0), numbers(said), "{ask}");
        }
    }
}
