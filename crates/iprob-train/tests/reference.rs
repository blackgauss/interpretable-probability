//! Every model against frozen answers: ordinary requests checked by an independent
//! implementation, then very large numbers, ties and broken fields. Whatever makes
//! a model faster must not change one of them.

use serde_json::Value;

fn check(data: &str) {
    let cases: Vec<Value> = serde_json::from_str(data).unwrap();
    assert!(cases.len() > 150);
    let (mut answered, mut refused) = (0, 0);
    for case in &cases {
        let mut got = iprob_train::answer_file(&case["request"]);
        got.as_object_mut().unwrap().remove("note"); // wording is free to change
        assert_eq!(got, case["answer"], "request: {}", case["request"]);
        if got["ok"] == true { answered += 1 } else { refused += 1 }
    }
    assert!(answered > 50 && refused > 10, "{answered} answered, {refused} refused");
}

#[test]
fn linear_regression() {
    check(include_str!("data/linear_regression.json"));
}

#[test]
fn ridge() {
    check(include_str!("data/ridge.json"));
}

#[test]
fn naive_bayes() {
    check(include_str!("data/naive_bayes.json"));
}

#[test]
fn markov_chain() {
    check(include_str!("data/markov_chain.json"));
}

#[test]
fn decision_tree() {
    check(include_str!("data/decision_tree.json"));
}
