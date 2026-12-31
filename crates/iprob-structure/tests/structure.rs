use iprob_compiler::{certify, verify, Budget};
use iprob_structure::{
    evidence::Evidence,
    search::{discover, screen, select},
    *,
};
#[test]
fn counts_keep_source_identity() {
    let ds = iprob_data::Dataset::new(
        ["a", "b", "id", "n"].map(String::from).to_vec(),
        vec![vec!["0", "1", "4", "1000000"], vec!["1", "1", "4", "2"]]
            .into_iter()
            .map(|r| r.into_iter().map(String::from).collect())
            .collect(),
    )
    .unwrap();
    let v = ds.view(&[0, 1]).unwrap();
    let mut e = Evidence::from_view(&v, &["a", "b"], "id", Some("n")).unwrap();
    let w = e.witness(&[0, 1]).unwrap();
    assert_eq!(w.sources, 1);
    assert_eq!(w.mass, 1000002);
    assert!(w.se.is_none());
    assert_eq!(w.counts().unwrap().rows()[0], [0, 1000000, 0, 2]);
    assert!(Evidence::from_view(&v, &["a", "id"], "id", None).is_err());
    assert!(e.disjoint(&e).is_err());
    assert!(e.witness(&[0, 0]).is_err());
    assert!(e.witness(&[2]).is_err());
    assert_eq!(e.cache_stats(), (1, 0));
    e.witness(&[0, 1]).unwrap();
    assert_eq!(e.cache_stats(), (1, 1));
    let mut unweighted = Evidence::from_view(&v, &["a", "b"], "id", None).unwrap();
    assert_eq!(unweighted.witness(&[0, 1]).unwrap().mass, 2);
    assert_eq!(unweighted.cache_stats(), (1, 0));
    assert!(select(&e, &[vec![0.; 2]], &[1]).is_err());
}
#[test]
fn parity_and_empty_cells() {
    let mut e = Evidence::new(
        vec![vec![0, 0, 0], vec![0, 1, 1], vec![1, 0, 1], vec![1, 1, 0]],
        vec![0, 1, 2, 3],
        vec![1; 4],
        1,
    )
    .unwrap();
    assert_eq!(e.witness(&[0, 1]).unwrap().sign, 0.);
    assert_eq!(e.witness(&[0, 1, 2]).unwrap().sign, -1.);
    assert_eq!(e.cache_stats(), (1, 0));
    assert_eq!(e.pairs().0, vec![vec![0.; 3]; 3]);
    for row in [vec![0], vec![0, 2], vec![0; 1025]] {
        assert!(Evidence::new(vec![row], vec![0], vec![1], 1).is_err())
    }
    assert!(Evidence::new(vec![vec![0, 1]], vec![0], vec![0], 1).is_err());
}
#[test]
fn exact_screen_matches_full_sort() {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(80);
    for d in 3..38 {
        let rows: Rows = (0..32)
            .map(|_| (0..d).map(|_| rng.random_range(0..2)).collect())
            .collect();
        let (r, _) = moments(&rows);
        let mut joins = vec![];
        for i in 0..d {
            for j in 0..i {
                let counts = rows.iter().fold([0; 4], |mut c, row| {
                    c[2 * row[i] + row[j]] += 1;
                    c
                });
                let a = counts[2] + counts[3];
                let b = counts[1] + counts[3];
                let exact = (32 * counts[3] - a * b) as f64
                    / ((a * b * (32 - a) * (32 - b)) as f64).sqrt().max(1.);
                assert_eq!(r[i][j], exact);
                if exact.abs() >= 0.18 && residual(&r, i, j) <= 0.15 {
                    joins.push((i, j))
                }
            }
        }
        let p = iprob_symmetry::Partition::joining(d, joins).unwrap();
        let mut refg = vec![vec![]; p.blocks()];
        for (i, &k) in p.ids().iter().enumerate() {
            refg[k].push(i)
        }
        refg.retain(|g| g.len() >= 2);
        assert_eq!(group(&r, true), refg);
    }
}
#[test]
fn counted_fit_validation_and_replay() {
    let rows = vec![vec![0, 0, 0], vec![1, 1, 1], vec![0, 0, 1], vec![1, 1, 0]];
    let train = Evidence::new(rows.clone(), vec![1, 2, 3, 4], vec![50, 50, 1, 1], 2).unwrap();
    let expanded: Rows = rows
        .iter()
        .zip(train.weights())
        .flat_map(|(x, &w)| std::iter::repeat_n(x.clone(), w as usize))
        .collect();
    assert_eq!(train.pairs(), moments(&expanded));
    let val = Evidence::new(rows, vec![5, 6, 7, 8], vec![50, 50, 1, 1], 2).unwrap();
    let (bank, _) = screen(&train);
    for z in bank.clone() {
        let a = z
            .clone()
            .fit_weighted(train.rows(), train.weights(), 7, None)
            .unwrap();
        let b = z.fit(&expanded, 7).unwrap();
        assert_eq!(a.model, b.model);
    }
    let (fit, trace) = discover(
        &train,
        &val,
        bank,
        7,
        Some(Budget {
            entries: 4,
            operations: 4,
        }),
    )
    .unwrap();
    assert_eq!(fit.spec.label, "independent");
    assert!(trace["trials"][1]["preflight_refusal"].is_string());
    let m = fit.packet();
    let proof = certify(&m).unwrap();
    verify(&m, &proof).unwrap();
    let mut bad = m;
    bad["selected"] = "other".into();
    assert!(verify(&bad, &proof).is_err());
}
#[test]
fn abstain_and_route_without_target() {
    let rows: Rows = (0..40).map(|i| vec![i % 2, (i / 2) % 2, i % 2]).collect();
    let train = Evidence::new(rows.clone(), (0..40).collect(), vec![1; 40], 4).unwrap();
    let val = Evidence::new(rows.clone(), (40..80).collect(), vec![1; 40], 4).unwrap();
    let saved = quotient::fit(&train, &val).unwrap();
    let routed = quotient::predict_inputs(&saved, [[1, 0].as_slice()]).unwrap();
    assert!(routed[0].1 > iprob::rat_int(1) / iprob::rat_int(2));
    assert!(quotient::predict_inputs(&saved, [[2, 0].as_slice()]).is_err());
    verify(&saved, &certify(&saved).unwrap()).unwrap();
    let mut invalid = saved.clone();
    invalid["nodes"][1]["rows"][routed[0].0] = serde_json::json!(["1", "0"]);
    assert!(quotient::predict_inputs(&invalid, [[1, 0].as_slice()]).is_err());
    let noise: Rows = (0..80)
        .map(|i| vec![i % 2, (i / 2) % 2, (i / 4) % 2])
        .collect();
    let test = Evidence::new(noise, (80..160).collect(), vec![1; 80], 4).unwrap();
    let flat = quotient::fit(&train, &test).unwrap();
    assert_eq!(flat["selected"], "tree-depth-0");
    verify(&flat, &certify(&flat).unwrap()).unwrap();
}
#[test]
fn cache_budget_change_and_edited_structure() {
    let make = |start| {
        Evidence::new(
            vec![vec![0, 0, 0], vec![1, 1, 1]],
            vec![start, start + 1],
            vec![2; 2],
            1,
        )
        .unwrap()
    };
    let a = make(1);
    let b = make(3);
    let mut session = search::Session::new(&a, &b, 4).unwrap();
    let bank = vec![plain("none", 3)];
    let (i, _) = session.compare(bank.clone(), &[0, 1], None).unwrap();
    let (j, v) = session.compare(bank.clone(), &[0, 1], None).unwrap();
    assert_eq!(i, j);
    assert_eq!(v["trials"][0]["reused"], true);
    assert!(session
        .compare(
            bank.clone(),
            &[0, 1],
            Some(Budget {
                entries: 1,
                operations: 1
            })
        )
        .is_err());
    let mut edit = bank;
    edit[0].parents[1].push(0);
    let (_, v) = session.compare(edit, &[0, 1], None).unwrap();
    assert_eq!(v["trials"][0]["reused"], false);
    assert!((blend(&[vec![-1100.], vec![-1100.]], &[0.2, 0.8])[0] + 1100.).abs() < 1e-10);
}
