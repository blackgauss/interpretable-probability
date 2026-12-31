use iprob::{Rational as Q, Space};
use iprob_learning::{Config, Model, Task};
use iprob_train::{parse_rational, rat_usize as r};
use serde_json::json;

#[test]
fn replay_multiclass_ensemble() {
    let x: Vec<_> = (0..27)
        .map(|i| vec![r(i / 9), r((i / 3) % 3), r(i % 3)])
        .collect();
    let y: Vec<_> = x.iter().map(|row| row[0].clone()).collect();
    let m = Model::fit(
        vec!["a".into(), "b".into(), "c".into()],
        &x,
        &y,
        None,
        Task::Classification(3),
        Config {
            trees: 3,
            min_leaf: 1,
            prior_weight: 2,
            ..Config::default()
        },
    )
    .unwrap();
    let copy = Model::from_value(&m.to_value()).unwrap();
    let s = Space::numbered("training", 27).unwrap();
    let q = copy.information(&s, &x).unwrap();
    let a = copy.arrow(&s, &x).unwrap();
    assert_eq!(q.groups(), 3);
    for (i, row) in x.iter().enumerate() {
        let why = m.explain(row).unwrap();
        let mut actual = vec![r(0); 3];
        for component in why["components"].as_array().unwrap() {
            let rows: Vec<usize> = serde_json::from_value(component["rows"].clone()).unwrap();
            for (j, val) in actual.iter_mut().enumerate() {
                let n = rows.iter().filter(|&&idx| y[idx] == r(j)).count();
                let pred = (r(n) + r(2) / r(3)) / r(rows.len() + 2);
                assert_eq!(pred, parse_rational(&component["prediction"][j]).unwrap());
                *val += pred / r(9);
            }
        }
        assert_eq!(actual, a.at(i));
    }
}
#[test]
fn regression_routes_boundaries_and_uses_unseen_rows() {
    let x = vec![vec![r(0)], vec![r(4)]];
    let m = Model::fit(
        vec!["a".into()],
        &x,
        &[-r(3), r(5)],
        None,
        Task::Regression,
        Config {
            min_leaf: 1,
            ..Config::default()
        },
    )
    .unwrap();
    assert_eq!(m.predict(&[r(2)]).unwrap(), [-r(3)]);
    assert_eq!(m.predict(&[r(3)]).unwrap(), [r(5)]);
    assert_eq!(m.predict(&[r(99)]).unwrap(), [r(5)]);
    assert!(m.predict(&[]).is_err());
    let mut bad = m.to_value();
    bad["trees"][0]["left"]["rows"] = json!([1]);
    assert!(Model::from_value(&bad).is_err());
    let mut bad = m.to_value();
    bad["trees"][0]["right"]["prediction"] = json!(["7"]);
    assert!(Model::from_value(&bad).is_err());
}
#[test]
fn selection_can_reject_all_splits() {
    let x = vec![vec![r(0)], vec![r(4)]];
    let m = Model::fit(
        vec!["a".into()],
        &x,
        &[r(0), r(1)],
        Some((&x, &[r(1), r(0)])),
        Task::Classification(2),
        Config {
            min_leaf: 1,
            ..Config::default()
        },
    )
    .unwrap();
    assert_eq!(m.summary()["depth"], 0);
    assert_eq!(m.summary()["history"][0], "1/2");
    assert_eq!(m.summary()["history"][1], "2");
    let m = Model::from_value(&m.to_value()).unwrap();
    assert_eq!(m.predict(&[r(1)]).unwrap(), [r(1) / r(2), r(1) / r(2)]);
}
#[test]
fn no_joint_and_invalid_labels() {
    let names: Vec<_> = (0..150).map(|i| format!("feature_{i}")).collect();
    let x = vec![vec![r(0); 150], vec![r(1); 150]];
    let fit = |y: &[Q]| {
        Model::fit(
            names.clone(),
            &x,
            y,
            None,
            Task::Classification(2),
            Config {
                min_leaf: 1,
                ..Config::default()
            },
        )
    };
    let m = fit(&[r(0), r(1)]).unwrap();
    assert_eq!(m.summary()["leaves"], 2);
    assert!(fit(&[r(0), r(2)]).is_err());
    assert!(fit(&[r(0), r(1) / r(2)]).is_err());
}

#[test]
fn exhaustive_binary_prefix_pruning_agrees_with_refit() {
    let x: Vec<_> = (0..5).map(|i| vec![r(i)]).collect();
    for bits in 0..32 {
        let y: Vec<_> = (0..5).map(|j| r((bits >> j) & 1)).collect();
        let fit = |d| {
            Model::fit(
                vec!["x".into()],
                &x,
                &y,
                None,
                Task::Classification(2),
                Config {
                    min_leaf: 1,
                    max_depth: d,
                    ..Config::default()
                },
            )
            .unwrap()
        };
        let full = fit(4);
        for d in 0..=4 {
            let small = Model::from_value(&full.simplified(d).unwrap().to_value()).unwrap();
            let direct = fit(d);
            for j in 0..=10 {
                let row = [r(j) / r(2)];
                assert_eq!(small.explain(&row).unwrap(), direct.explain(&row).unwrap());
            }
        }
    }
}
