use iprob::rat_int as r;
use iprob_data::Dataset;
use iprob_tabular::{Config, Fitted};
use serde_json::json;

#[test]
fn unseen_rows_roundtrip_and_class_contract() {
    let train = Dataset::from_csv("x,tag,y\n0,a,no\n0,b,no\n1,a,yes\n1,,yes\n").unwrap();
    let d = Dataset::from_csv("tag,x\nc,1\na,0\n").unwrap();
    let m = Fitted::fit(
        &train,
        "y",
        false,
        Some(&train),
        Config {
            min_leaf: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut v = m.to_value();
    let re = Fitted::from_value(&v).unwrap();
    assert_eq!(re.classes(), ["no", "yes"]);
    assert_eq!(
        re.predict(&d).unwrap(),
        [vec![r(0), r(1)], vec![r(1), r(0)]]
    );
    assert_eq!(
        re.explain(&d, 0).unwrap()["evidence"]["prediction"],
        json!(["0", "1"])
    );
    assert!(re.explain(&d, 2).is_err());
    v["classes"] = json!(["yes", "no"]);
    assert!(Fitted::from_value(&v).is_err());
}
#[test]
fn schema_and_labels_do_not_leak() {
    let d = Dataset::from_csv("x,y\n1,a\n2,b\n").unwrap();
    let v = Dataset::from_csv("x,y\n3,c\n").unwrap();
    assert!(Fitted::fit(&d, "y", false, Some(&v), Config::default()).is_err());
    let m = Fitted::fit(&d, "y", false, None, Config::default()).unwrap();
    assert!(m.predict(&Dataset::from_csv("y\na\n").unwrap()).is_err());
}
#[test]
fn regression_mean_is_exact() {
    let d = Dataset::from_csv("x,y\n0,0.1\n0,0.3\n").unwrap();
    let m = Fitted::fit(&d, "y", true, None, Config::default()).unwrap();
    assert_eq!(m.predict(&d).unwrap()[0], [r(1) / r(5)]);
}

#[test]
fn value_and_prefix_are_empirical() {
    let d = Dataset::from_csv("x,z,y\n0,a,no\n0,b,no\n1,a,yes\n1,b,yes\n").unwrap();
    let m = Fitted::fit(
        &d,
        "y",
        false,
        None,
        Config {
            min_leaf: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let u = [vec![r(1), r(0)], vec![r(0), r(1)]];
    assert_eq!(m.value_of_information(&d, "x", &u).unwrap(), r(1) / r(2));
    assert_eq!(m.value_of_information(&d, "z", &u).unwrap(), r(0));
    assert!(m.value_of_information(&d, "y", &u).is_err());
    let mut v = m.simplified(0).unwrap().to_value();
    let simple = Fitted::from_value(&v).unwrap();
    assert_eq!(simple.value_of_information(&d, "x", &u).unwrap(), r(0));
    v["target"] = json!("x");
    assert!(Fitted::from_value(&v).is_err());
}

#[test]
fn reject_large_one_hot_before_materialization() {
    let d = Dataset::from_csv("id,y\na,0\nb,1\nc,1").unwrap();
    assert!(Fitted::fit_bounded(&d, "y", false, None, Config::default(), 8).is_err());
    assert!(Fitted::fit_bounded(&d, "y", false, None, Config::default(), 9).is_ok());
    assert!(Fitted::fit_bounded(&d, "y", false, Some(&d), Config::default(), 17).is_err());
}
