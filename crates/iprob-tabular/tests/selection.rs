//! Independent hand calculations on binary outcomes under two loss functions.
use iprob_data::Dataset;
use iprob_tabular::{
    selection::{evaluate, Options},
    Fitted,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

fn data(flip: bool) -> Dataset {
    let mut csv = String::from("id,t,x,y,w\n");
    for (id, t) in [("A", 1), ("B", 1), ("C", 2), ("D", 2), ("E", 3), ("F", 3)] {
        for x in 0..2 {
            let y = if t == 3 && (flip || id == "F") {
                1 - x
            } else {
                x
            };
            let w = match id {
                "E" => "1/2",
                "F" => "3/2",
                _ => "1",
            };
            csv.push_str(&format!("{id},{t},{x},{y},{w}\n"));
        }
    }
    // A repeated person, and a row of zero mass with an unknown outcome.
    csv.push_str("A,3,0,unseen,500\nE,3,0,unseen,0\n");
    Dataset::from_csv(&csv).unwrap()
}

fn fixed() -> Options {
    Options {
        group: Some("id".into()),
        time: Some("t".into()),
        weight: Some("w".into()),
        boundaries: Some(["2".into(), "3".into()]),
        draws: 400,
        depth: 2,
        min_leaf: 1,
        ..Options::default()
    }
}

#[test]
fn regression_paired_against_two_group_oracle() {
    // Mean 1/2 predicts every row at squared loss 1/4. A split is perfect
    // in validation. On test it errs on F only, carrying 3/4 of total mass.
    let o = Options {
        regression: true,
        tolerance: "1/4".into(),
        ..fixed()
    };
    let d = data(false);
    let result = evaluate(&d, "y", &o).unwrap();
    let v = &result.report;
    assert_eq!(v["selected"], 0);
    assert_eq!(v["best_loss_depth"], 1);
    assert_eq!(v["split"]["excluded"], json!([12]));
    assert_eq!(v["active_test_ids"], json!([8, 9, 10, 11]));
    assert_eq!(v["refit_ids"], json!([0, 1, 2, 3, 4, 5, 6, 7]));
    assert_eq!(v["folds"][0]["loss"], json!(["1/4", "0", "0"]));
    assert_eq!(v["candidates"][0]["test_loss"], "1/4");
    assert_eq!(v["candidates"][2]["test_loss"], "3/4");
    let b = &v["test_selected_minus_original"];
    assert_eq!(b["groups"], 2);
    assert_eq!(b["delta"], "-1/2");
    // A group bootstrap can draw EE, EF, FE or FF.
    assert_eq!(b["percentiles"], json!(["-3/4", "1/4"]));
    let model = Fitted::from_value(&result.model.to_value()).unwrap();
    assert_eq!(
        model.predict(&d).unwrap(),
        result.model.predict(&d).unwrap()
    );
    assert_eq!(v, &evaluate(&d, "y", &o).unwrap().report);
}
#[test]
fn test_outcomes_never_choose_depth() {
    let a = evaluate(&data(false), "y", &fixed()).unwrap();
    let b = evaluate(&data(true), "y", &fixed()).unwrap();
    assert_eq!(a.model.to_value(), b.model.to_value());
    assert_eq!(a.model.model().names(), ["x"]);
    assert_eq!(a.report["folds"], b.report["folds"]);
    assert_eq!(a.report["selected"], 1);
    assert_eq!(a.report["folds"][0]["loss"], json!(["1/2", "0", "0"]));
    assert_eq!(a.report["candidates"][1]["test_loss"], "3/2");
    assert_eq!(b.report["candidates"][1]["test_loss"], "2");
    assert_eq!(a.report["test_selected_minus_original"]["delta"], "0");
}

#[test]
fn grouped_cross_validation_preserves_units() {
    let mut csv = String::from("id,x,y,w\n");
    for group in 0..20 {
        for x in 0..2 {
            csv.push_str(&format!("{group},{x},{x},{}\n", group + 1));
        }
    }
    let d = Dataset::from_csv(&csv).unwrap();
    let o = Options {
        time: None,
        boundaries: None,
        folds: 4,
        ..fixed()
    };
    let v = evaluate(&d, "y", &o).unwrap().report;
    let units = |a: &Value| {
        a.as_array()
            .unwrap()
            .iter()
            .map(|id| id.as_u64().unwrap() / 2)
            .collect::<BTreeSet<_>>()
    };
    let test = units(&v["active_test_ids"]);
    assert_eq!(test.len(), 4);
    let mut all = BTreeSet::new();
    for f in v["folds"].as_array().unwrap() {
        let tr = units(&f["train"]);
        let va = units(&f["validation"]);
        assert_eq!((tr.len(), va.len()), (12, 4));
        assert!(tr.is_disjoint(&va) && test.is_disjoint(&tr) && test.is_disjoint(&va));
        for id in va {
            assert!(all.insert(id))
        }
    }
    assert_eq!(all, units(&v["refit_ids"]));
    assert_eq!(
        v["candidates"][1]["stability_first_two_fits"]["disagreement"],
        "0"
    );
    assert_eq!(v["test_selected_minus_original"]["groups"], 4);
}

#[test]
fn invalid_evaluation_guards() {
    let d = data(false);
    for change in [
        json!({"folds":0}),
        json!({"folds":2}),
        json!({"weight":"y"}),
        json!({"time":"id"}),
        json!({"boundaries":["3","2"]}),
        json!({"depth":33}),
        json!({"max_cells":1}),
        json!({"tolerance":"-1/10"}),
        json!({"draws":1000001}),
    ] {
        let mut cfg = serde_json::to_value(fixed()).unwrap();
        cfg.as_object_mut()
            .unwrap()
            .extend(change.as_object().unwrap().clone());
        let opts: Options = serde_json::from_value(cfg).unwrap();
        assert!(evaluate(&d, "y", &opts).is_err(), "{change}");
    }
}
