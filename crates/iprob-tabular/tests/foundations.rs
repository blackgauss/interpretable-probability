use iprob::rat_int as r;
use iprob_data::Dataset;
use iprob_tabular::{Config, Fitted, Weights};
use serde_json::json;

fn train(d: &Dataset, regression: bool) -> Fitted {
    Fitted::fit_weighted(
        d,
        "y",
        regression,
        Some(d),
        Config {
            min_leaf: 1,
            ..Default::default()
        },
        1000,
        Weights {
            train: Some("count"),
            validation: Some("count"),
        },
    )
    .unwrap()
}

#[test]
fn rare_proxy_decision_and_support() {
    let d =
        Dataset::from_csv("x,proxy,count,y\nbad,bad,0,third\n0,0,49,0\n0,0,1,1\n1,1,43,0\n1,1,7,1")
            .unwrap();
    let m = train(&d, false);
    let re = Fitted::from_value(&m.to_value()).unwrap();
    assert_eq!(re.model().names(), ["x", "proxy"]);
    let q = Dataset::from_csv("x,proxy\n0,0\n1,1").unwrap();
    assert_eq!(re.predict(&q).unwrap()[1][1], r(7) / r(50));
    let c = &m.explain(&q, 1).unwrap()["evidence"]["components"][0];
    assert_eq!(c["rows"], json!([3, 4]));
    assert_eq!(c["mass"], "50");
    let u = [vec![r(0), r(-1)], vec![r(-9), r(0)]];
    let v = re.decision(&d, "proxy", &u, Some("count")).unwrap();
    assert!(!v.used);
    assert_eq!(v.gain, r(1) / r(5));
    assert_eq!(v.brier_reduction, r(9) / r(2500));
    let g = train(&d, true);
    assert_eq!(g.predict(&q).unwrap()[1][0], r(7) / r(50));
    assert_eq!(
        m.loss(&d, Some("count")).unwrap(),
        r(2) * g.loss(&d, Some("count")).unwrap()
    );
    assert!(re.decision(&q, "x", &u[..1], None).is_err());
    assert_eq!(m.summary()["model"]["selected_depth"], 1);
    assert_eq!(m.simplified(0).unwrap().summary()["model"]["manual"], true);
}

#[test]
fn legacy_and_diagnostics() {
    let v =
        serde_json::from_str(include_str!("../../../benchmarks/foundations/legacy.json")).unwrap();
    let old = Fitted::from_value(&v).unwrap();
    let re = Fitted::from_value(&old.to_value()).unwrap();
    let d = Dataset::from_csv("app,x\nb,1\nz,2").unwrap();
    assert_eq!(re.predict(&d).unwrap(), old.predict(&d).unwrap());
    assert!(re.summary()["model"]["selected_depth"].is_null());
    assert!(re.describe(&d, 0).unwrap().contains("app is not a"));
    assert!(re.describe(&d, 1).unwrap().contains("unseen"));
    assert!(re.diagnostics(&d, true).is_err());
    assert_eq!(re.diagnostics(&d, false).unwrap()[0].row, 1);
}
