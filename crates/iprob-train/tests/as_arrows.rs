//! Trained models as diagrams. Naive Bayes copies the label once per feature, sends
//! each copy through its own likelihood, and inverts. A Markov chain uses one arrow
//! at every step. Linear regression and ridge condition a normal distribution. A decision
//! tree cuts space into regions.

use iprob::{Arrow, Cut, Extreme, Gauss, ModelClass, Rational, Regions, Space};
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

/// Regression fits a normal distribution to the data and conditions on the inputs.
/// Ridge does the same, but takes the inputs to be measured with noise of variance
/// lambda.
#[test]
fn regression_is_conditioning() {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let rows: Vec<[i64; 3]> =
        vec![[1, 2, 3], [2, 0, 1], [3, 5, 9], [4, 1, 2], [0, 3, 7], [5, 5, 8], [-2, 1, 4], [3, -4, -6]];
    let table: Vec<Vec<Rational>> = rows.iter().map(|row| row.iter().map(|&v| r(v, 1)).collect()).collect();
    let data = Gauss::of_data(&["a", "b", "y"], &table).unwrap();
    let request = |model: &str, params: Value| {
        let x: Vec<_> = rows.iter().map(|v| [v[0], v[1]]).collect();
        let y: Vec<_> = rows.iter().map(|v| v[2]).collect();
        let answer = iprob_train::answer_file(&json!({
            "id": "diagram", "model": model, "params": params, "data": {"x": x, "y": y}, "predict": []
        }));
        assert_eq!(answer["ok"], true, "{answer}");
        let intercept = Rational::from_str(answer["fitted"]["intercept"].as_str().unwrap()).unwrap();
        (numbers(&answer["fitted"]["coefficients"]), intercept)
    };

    let line = data.conditional(&["a", "b"], &["y"]).unwrap();
    assert!(line.unique);
    assert_eq!((line.arrow.matrix()[0].clone(), line.arrow.shift()[0].clone()), request("linear_regression", json!({})));

    for lambda in [r(1, 10), r(3, 1)] {
        let o = r(0, 1);
        let measure = Gauss::new(
            &["a", "b"],
            &["a", "b"],
            &[vec![r(1, 1), o.clone()], vec![o.clone(), r(1, 1)]],
            &[o.clone(), o.clone()],
            &[vec![lambda.clone(), o.clone()], vec![o.clone(), lambda.clone()]],
        )
        .unwrap();
        let blurred = data.then(&measure.beside(&Gauss::identity(&["y"]).unwrap()).unwrap()).unwrap();
        let line = blurred.conditional(&["a", "b"], &["y"]).unwrap().arrow;
        let ridge = request("ridge", json!({"lambdas": [lambda.to_string()]}));
        assert_eq!((line.matrix()[0].clone(), line.shift()[0].clone()), ridge);

        // or: small coefficients are likelier, and the noise in y is n times lambda
        let n = r(rows.len() as i64, 1);
        let away: Vec<Vec<Rational>> =
            table.iter().map(|row| row.iter().zip(data.shift()).map(|(x, m)| x - m).collect()).collect();
        let names: Vec<String> = (0..rows.len()).map(|i| format!("y{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let square = |n: usize, v: Rational| -> Vec<Vec<Rational>> {
            (0..n).map(|i| (0..n).map(|j| if i == j { v.clone() } else { o.clone() }).collect()).collect()
        };
        let prior = Gauss::state(&["a", "b"], &[o.clone(), o.clone()], &square(2, r(1, 1))).unwrap();
        let inputs: Vec<Vec<Rational>> = away.iter().map(|row| row[..2].to_vec()).collect();
        let make = Gauss::new(&["a", "b"], &names, &inputs, &vec![o.clone(); names.len()], &square(names.len(), n * &lambda)).unwrap();
        let seen: Vec<Rational> = away.iter().map(|row| row[2].clone()).collect();
        let coefficients = make.invert(&prior).unwrap().arrow.at(&seen).unwrap();
        assert_eq!(coefficients.shift(), ridge.0);
    }
}

/// A decision tree asks one question after another. As an arrow it is a list of boxes, and
/// one can ask about all inputs at once.
#[test]
fn a_decision_tree_is_a_list_of_regions() {
    let whole = |v: i64| Rational::from_integer(v.into());
    let x: Vec<[i64; 2]> = (0..24).map(|i| [i * 7 % 12, i * 5 % 9]).collect();
    let y: Vec<i64> = x.iter().map(|x| if x[0] > 5 { 3 * x[1] } else { x[0] * x[0] - x[1] }).collect();
    // halves are where the tree cuts, so ask there as well
    let ask: Vec<[String; 2]> =
        (0..24 * 20).map(|i| [format!("{}/2", i % 24), format!("{}/2", i / 24)]).collect();
    let answer = iprob_train::answer_file(&json!({
        "id": "diagram", "model": "decision_tree", "params": {"max_depth": 4, "min_leaf": 1},
        "data": {"x": x, "y": y}, "predict": ask
    }));
    assert_eq!(answer["ok"], true, "{answer}");

    fn arrow(tree: &Value, leaves: &mut Vec<Rational>) -> Regions {
        let number = |v: &Value| Rational::from_str(v.as_str().unwrap()).unwrap();
        let o = Rational::default();
        if let Some(leaf) = tree.get("leaf") {
            leaves.push(number(leaf));
            return Regions::network(&["a", "b"], &["y"], &[(vec![vec![o.clone(), o]], vec![number(leaf)])]).unwrap();
        }
        let mut weights = vec![o.clone(), o];
        weights[tree["feature"].as_u64().unwrap() as usize] -= Rational::from_integer(1.into());
        let left = Cut::at_least(&weights, &number(&tree["threshold"]));
        Regions::split(&left, &arrow(&tree["left"], leaves), &arrow(&tree["right"], leaves)).unwrap()
    }
    let mut leaves = vec![];
    let tree = arrow(&answer["fitted"]["tree"], &mut leaves);
    assert!(leaves.len() > 8 && tree.rows()[0].len() == leaves.len());
    for (ask, said) in ask.iter().zip(numbers(&answer["predictions"])) {
        let ask: Vec<Rational> = ask.iter().map(|v| Rational::from_str(v).unwrap()).collect();
        assert_eq!(tree.at(0, &ask).unwrap().1, [said]);
    }
    let Extreme::Is { value, reached: true, .. } = tree.highest("y", &[]).unwrap() else { panic!() };
    assert_eq!(Some(&value), leaves.iter().max());
    // with fewer inputs allowed it can only be lower
    let limits = Cut::within(&[(whole(0), whole(3)), (whole(0), whole(8))]);
    let Extreme::Is { value: less, .. } = tree.highest("y", &limits).unwrap() else { panic!() };
    assert!(less < value);
    assert_eq!(tree.differ(&tree.simplify().unwrap(), &[]).unwrap(), None);
}
