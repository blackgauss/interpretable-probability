use iprob::Rational as Q;
use iprob_learning::{Config, Model, Task};
use iprob_train::{parse_rational, rat_usize as r};
use serde_json::json;

#[test]
fn replication_including_validation_and_replay() {
    let x: Vec<_> = (0..12)
        .map(|i| vec![r(i / 4), r(i % 3), r(i % 5)])
        .collect();
    let frequencies = [0, 2, 4, 1, 3, 1, 3, 2, 2, 4, 3, 0];
    let w: Vec<_> = frequencies.iter().copied().map(r).collect();
    let idx: Vec<_> = frequencies
        .iter()
        .enumerate()
        .flat_map(|(i, n)| std::iter::repeat_n(i, *n))
        .collect();
    let expanded: Vec<_> = idx.iter().map(|&i| x[i].clone()).collect();
    for task in [
        Task::Classification(3),
        Task::Classification(2),
        Task::Regression,
    ] {
        let y: Vec<_> = (0..12)
            .map(|i| match task {
                Task::Classification(k) => r((i / 4) % k),
                Task::Regression => r(i * i) / r(7) - r(4),
            })
            .collect();
        let ey: Vec<_> = idx.iter().map(|&i| y[i].clone()).collect();
        let cfg = Config {
            min_leaf: 3,
            trees: 3,
            prior_weight: 2,
            tolerance: r(1) / r(100),
            ..Config::default()
        };
        let names = vec!["a".into(), "b".into(), "c".into()];
        let m = Model::fit_weighted(
            names.clone(),
            &x,
            &y,
            Some(&w),
            Some((&x, &y, Some(&w))),
            task,
            cfg.clone(),
        )
        .unwrap();
        let e = Model::fit(names, &expanded, &ey, Some((&expanded, &ey)), task, cfg).unwrap();
        for field in [
            "history",
            "selected_depth",
            "training_mass",
            "leaves",
            "prior",
        ] {
            assert_eq!(m.summary()[field], e.summary()[field]);
        }
        for d in 0..=m.summary()["depth"].as_u64().unwrap() as usize {
            let a = Model::from_value(&m.simplified(d).unwrap().to_value()).unwrap();
            let b = e.simplified(d).unwrap();
            for row in &x {
                assert_eq!(a.alternatives(row).unwrap(), b.alternatives(row).unwrap());
                assert_eq!(a.assignments(row).unwrap(), b.assignments(row).unwrap());
            }
        }
        let mut bad = m.to_value();
        bad["masses"][0] = json!("1");
        assert!(Model::from_value(&bad).is_err());
        let mut bad = m.to_value();
        bad["selected_depth"] = json!(32);
        assert!(Model::from_value(&bad).is_err());
    }
}

#[test]
fn fractional_ties_zero_and_huge_mass() {
    let x: Vec<_> = (0..4).map(|i| vec![r(i), r(i)]).collect();
    let fit = |task, w: Option<&[Q]>| {
        Model::fit_weighted(
            vec!["a".into(), "b".into()],
            &x,
            &[r(0), r(1), r(0), r(99)],
            w,
            None,
            task,
            Config {
                min_leaf: 1,
                max_depth: 1,
                ..Config::default()
            },
        )
    };
    let binary = Task::Classification(2);
    let tie = fit(binary, Some(&[r(3) / r(2), r(1), r(3) / r(2), r(0)])).unwrap();
    assert!(tie.uses_column(0) && !tie.uses_column(1));
    assert_eq!(tie.to_value()["trees"][0]["threshold"], "1/2");
    assert_eq!(tie.predict(&x[2]).unwrap()[1], r(2) / r(5));
    assert_eq!(
        tie.explain(&x[2]).unwrap()["components"][0]["rows"],
        json!([1, 2])
    );
    let huge = r(usize::MAX) * r(usize::MAX);
    let w = [r(1), r(1), huge.clone(), r(0)];
    let b = fit(binary, Some(&w)).unwrap();
    assert_eq!(b.to_value()["trees"][0]["threshold"], "3/2");
    assert_eq!(b.summary()["training_rows"], 3);
    assert_eq!(
        parse_rational(&b.summary()["training_mass"]).unwrap(),
        huge + r(2)
    );
    let reg = fit(Task::Regression, Some(&w)).unwrap();
    for row in &x {
        assert_eq!(reg.predict(row).unwrap()[0], b.predict(row).unwrap()[1]);
    }
    assert_eq!(
        Model::from_value(&b.to_value()).unwrap().to_value(),
        b.to_value()
    );
    for invalid in [vec![r(0); 4], vec![-r(1), r(1), r(2), r(0)], vec![r(1)]] {
        assert!(fit(binary, Some(&invalid)).is_err());
    }
}
#[test]
fn unit_weights_and_frequency_change_root() {
    let x = vec![vec![r(1), r(0)], vec![r(0), r(0)], vec![r(0), r(1)]];
    let fit = |w: Option<&[Q]>| {
        Model::fit_weighted(
            vec!["first".into(), "later".into()],
            &x,
            &[r(1), r(0), r(1)],
            w,
            None,
            Task::Classification(2),
            Config {
                min_leaf: 1,
                max_depth: 1,
                ..Config::default()
            },
        )
        .unwrap()
    };
    let a = fit(None);
    let b = fit(Some(&[r(1), r(1), r(1)]));
    assert_eq!(a.to_value()["trees"], b.to_value()["trees"]);
    assert!(a.uses_column(0));
    assert!(fit(Some(&[r(1), r(1), r(40)])).uses_column(1));
}

#[test]
fn ignored_row_scaled_to_i128_min_cannot_change_fit() {
    // Common denominator two turns -2^126 into i128::MIN. The magnitude
    // guard must fall back before computing abs(), even for a zero mass.
    let x = vec![
        vec![Q::from_integer((i128::MIN / 2).into())],
        vec![r(1) / r(2)],
        vec![r(1)],
    ];
    let m = Model::fit_weighted(
        vec!["x".into()],
        &x,
        &[r(4), r(0), r(1)],
        Some(&[r(0), r(1), r(1)]),
        None,
        Task::Classification(2),
        Config {
            min_leaf: 1,
            ..Config::default()
        },
    )
    .unwrap();
    assert_eq!(m.to_value()["trees"][0]["threshold"], "3/4");
}

#[test]
fn exact_rational_stump_matches_direct_residuals() {
    // An independent search over all cuts. Evaluate individual residuals
    // rather than the prefix-gain formula used by the native implementation.
    for seed in 1..=12 {
        let x: Vec<_> = (0..11)
            .map(|i| vec![r(i % 4), r((i * 3 + seed) % 5)])
            .collect();
        let y: Vec<_> = (0..11).map(|i| r((i * seed + 3) % 7) / r(5)).collect();
        let w: Vec<_> = (0..11)
            .map(|i| r(1 + (i * seed) % 8) / r(2 + i % 3))
            .collect();
        let m = Model::fit_weighted(
            vec!["a".into(), "b".into()],
            &x,
            &y,
            Some(&w),
            None,
            Task::Regression,
            Config {
                max_depth: 1,
                min_leaf: 2,
                ..Default::default()
            },
        )
        .unwrap();
        // Some populations have insufficient mass for two legal children.
        let mean = y.iter().zip(&w).map(|(y, w)| y * w).sum::<Q>() / w.iter().sum::<Q>();
        let null_loss = y
            .iter()
            .zip(&w)
            .map(|(y, w)| w * (y - &mean) * (y - &mean))
            .sum::<Q>();
        let mut best = (null_loss, vec![mean; 11]);
        for (j, k) in [(0, 4), (1, 5)] {
            for cut in 0..k - 1 {
                let side = |i: usize| usize::from(x[i][j] > r(cut));
                let mut mass = [r(0), r(0)];
                let mut sum = [r(0), r(0)];
                for i in 0..11 {
                    mass[side(i)] += &w[i];
                    sum[side(i)] += &w[i] * &y[i];
                }
                if mass.iter().any(|v| v < &r(2)) {
                    continue;
                }
                let predicted: Vec<_> = (0..11).map(|i| &sum[side(i)] / &mass[side(i)]).collect();
                let loss: Q = (0..11)
                    .map(|i| {
                        let e = &predicted[i] - &y[i];
                        &w[i] * &e * &e
                    })
                    .sum();
                if loss < best.0 {
                    best = (loss, predicted)
                }
            }
        }
        for (row, expected) in x.iter().zip(best.1) {
            assert_eq!(m.predict(row).unwrap(), [expected]);
        }
    }
}
