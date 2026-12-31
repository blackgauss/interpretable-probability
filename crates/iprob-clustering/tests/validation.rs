use iprob::rat_int as r;
use iprob_clustering::{Cluster, Config, Evaluation};
fn cloud() -> Vec<Vec<f64>> {
    (0..60)
        .map(|i| vec![(i % 5 + 100 * (i / 30)) as f64, (i % 7) as f64])
        .collect()
}
fn fit(opt: Evaluation) -> Cluster {
    Cluster::fit_evaluated(cloud(), None, Config::default(), opt).unwrap()
}
#[test]
fn replay_weighted_policy() {
    let weights: Vec<_> = (1..=60).map(|i| r(i) / r(7)).collect();
    let mut m = Cluster::fit_evaluated(
        cloud(),
        Some(weights),
        Config::default(),
        Evaluation::default(),
    )
    .unwrap();
    let report = m.report().unwrap().clone();
    assert_eq!(report["code_vs_native"]["mass"], "1830/7");
    assert_eq!(report["kernel_work"], 5760);
    assert_eq!(m.selected().name, report["choices"]["guarded"]);
    let mut altered: serde_json::Value = serde_json::from_slice(&m.save().unwrap()).unwrap();
    altered["evaluation"][1]["penalty"] = serde_json::json!(100);
    assert!(Cluster::load(altered.to_string().as_bytes()).is_err());
    let p = m.predict(&cloud()).unwrap();
    assert_eq!(p, m.assignments());
    m.select("trivial").unwrap();
    let mut restored = Cluster::load(&m.save().unwrap()).unwrap();
    assert_eq!(restored.status(), "manual");
    assert_eq!(restored.report(), Some(&report));
    restored.observe_pair(1, 33, true, r(3) / r(4)).unwrap();
    let updated = Cluster::load(&restored.save().unwrap()).unwrap();
    assert_eq!(updated.status(), "updated");
    assert_eq!(updated.assignments(), restored.assignments());
    assert_eq!(updated.report(), Some(&report));
}
#[test]
fn validation_failure_modes() {
    for opts in [
        Evaluation {
            folds: vec![vec![1], vec![1]],
            ..Default::default()
        },
        Evaluation {
            folds: vec![vec![1], vec![2]],
            ..Default::default()
        },
        Evaluation {
            folds: vec![vec![1], vec![60]],
            ..Default::default()
        },
        Evaluation {
            budget: 10,
            ..Default::default()
        },
        Evaluation {
            policy: "invalid".into(),
            ..Default::default()
        },
    ] {
        assert!(Cluster::fit_evaluated(cloud(), None, Config::default(), opts).is_err())
    }
    for w in [r(0), r(-1), r(1) / r(10).pow(500)] {
        let mut weights = vec![r(1); 60];
        weights[0] = w;
        assert!(Cluster::fit_evaluated(
            cloud(),
            Some(weights),
            Config::default(),
            Evaluation::default()
        )
        .is_err())
    }
}
#[test]
fn fold_isolation_and_pilot() {
    let x = cloud();
    let raw = Cluster::fit(x.clone(), None, Config::default()).unwrap();
    let pilot = fit(Evaluation {
        pilot: true,
        ..Default::default()
    });
    let p = pilot.report().unwrap();
    assert_eq!(p["choices"]["native"], raw.selected().name);
    for (a, b) in pilot.candidates().iter().zip(raw.candidates()) {
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.weight, b.weight)
    }
    let clean = fit(Evaluation::default());
    let report = clean.report().unwrap();
    let rules = report["rules"].as_array().unwrap();
    assert!(rules
        .iter()
        .any(|c| c["missing"] != 0 && c["bits"].is_null()));
    let mut changed = x;
    for i in report["options"]["folds"][0].as_array().unwrap() {
        changed[i.as_u64().unwrap() as usize][0] += 1.
    }
    let other =
        Cluster::fit_evaluated(changed, None, Config::default(), Evaluation::default()).unwrap();
    let stats = other.report().unwrap();
    assert_eq!(report["splits"][0], stats["splits"][0]);
    for (a, b) in rules.iter().zip(stats["rules"].as_array().unwrap()) {
        assert_eq!(a["folds"][0].is_null(), b["folds"][0].is_null());
    }
}
#[test]
fn singular_and_rescaled() {
    let m = Cluster::fit_evaluated(
        vec![vec![0., 0.]; 8],
        None,
        Config::default(),
        Evaluation::default(),
    )
    .unwrap();
    assert!(m.report().unwrap()["kde_bits"].is_number());
    let x: Vec<_> = cloud()
        .into_iter()
        .map(|row| vec![row[0] * 8., row[1] / 4.])
        .collect();
    let a = fit(Evaluation::default());
    let b = Cluster::fit_evaluated(x, None, Config::default(), Evaluation::default()).unwrap();
    assert_eq!(a.assignments(), b.assignments());
    assert_eq!(
        a.report().unwrap()["kde_bits"],
        b.report().unwrap()["kde_bits"]
    );
}
