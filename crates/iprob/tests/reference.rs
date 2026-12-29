//! The library against independently computed answers in exact fractions, and
//! estimates that must land inside their own 95% interval.

use iprob::{answer_file, rat_f64, Rational};
use serde_json::Value;
use std::str::FromStr;

fn cases(text: &str) -> Vec<(Value, Value)> {
    let cases: Value = serde_json::from_str(text).unwrap();
    let answers = answer_file(&cases);
    let pairs = cases.as_array().unwrap().iter().cloned();
    pairs.zip(answers.as_array().unwrap().iter().cloned()).collect()
}

fn text(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), String::from)
}

/// Equal as written, or equal as fractions.
fn same(got: &Value, want: &Value) -> bool {
    match (got, want) {
        (Value::Array(g), Value::Array(w)) => {
            g.len() == w.len() && g.iter().zip(w).all(|(g, w)| same(g, w))
        }
        (Value::Array(g), w) => g.len() == 1 && same(&g[0], w),
        _ => {
            let (g, w) = (text(got), text(want));
            g == w || matches!((Rational::from_str(&g), Rational::from_str(&w)), (Ok(g), Ok(w)) if g == w)
        }
    }
}

fn exact(data: &str, count: usize) {
    let cases = cases(data);
    assert_eq!(cases.len(), count);
    for (case, got) in cases {
        assert_eq!(got["ok"], true, "{}: {got}", case["id"]);
        let mut compared = 0;
        for field in ["value", "vector", "matrix"] {
            if let Some(want) = case["expect"].get(field) {
                assert!(same(&got[field], want), "{} {field}: {}, not {want}", case["id"], got[field]);
                compared += 1;
            }
        }
        assert!(compared > 0, "{} expects nothing", case["id"]);
    }
}

#[test]
fn worked_examples() {
    exact(include_str!("data/examples.json"), 22);
}

#[test]
fn random_spaces() {
    exact(include_str!("data/random.json"), 75);
}

/// The seeds are fixed, so this either always passes or never does.
#[test]
fn estimates_land_inside_their_interval() {
    let cases = cases(include_str!("data/sampling.json"));
    assert_eq!(cases.len(), 6);
    for (case, got) in cases {
        let number = |v: &Value| text(v).parse::<f64>().unwrap();
        let want = rat_f64(&Rational::from_str(&text(&case["exact_value"])).unwrap());
        let (value, error) = (number(&got["value"]), number(&got["stderr"]));
        assert!((value - want).abs() <= 1.96 * error, "{}: {value} ± {error}, not {want}", case["id"]);
    }
}
