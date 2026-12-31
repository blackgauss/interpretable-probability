//! Measure extracting the tree with and without also evaluating all training rows.
use iprob_train::{
    models::{decision_tree::DecisionTree, Model},
    rat_int as r, Data, FitInput, Params, Predict,
};
use std::time::Instant;
fn main() {
    let n = 10000;
    let input = FitInput {
        train: Data::Rows {
            x: (0..n).map(|i| vec![r(i), r(i % 41)]).collect(),
            y: (0..n).map(|i| r((i % 41 < 10) as i64)).collect(),
        },
        validation: None,
    };
    let fit = DecisionTree::fit(
        &Params::DecisionTree {
            max_depth: 5,
            min_leaf: 5,
        },
        &input,
    )
    .unwrap();
    let start = Instant::now();
    let old = DecisionTree::predict(&fit, &input.train, &Predict::Rows(vec![])).unwrap();
    let evaluated = start.elapsed();
    let start = Instant::now();
    let tree = fit.structure();
    let extraction = start.elapsed();
    assert_eq!(tree, old.fitted["tree"]);
    println!("{n} rows, evaluation + extraction {evaluated:?}, extraction only {extraction:?}");
}
