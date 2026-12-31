use iprob::{rat_int as r, Information, Rational, Space};
use iprob_clustering::{components, Cluster, Config};
use iprob_symmetry::{Partition, Relation};
fn fit() -> Cluster {
    let x = (0..12)
        .map(|i| vec![(i % 6 + 100 * (i / 6)) as f64])
        .collect();
    let w = (1..=12).map(|i| r(i) / r(3)).collect();
    Cluster::fit(
        x,
        Some(w),
        Config {
            k: 3,
            ..Default::default()
        },
    )
    .unwrap()
}
#[test]
fn all_five_vertex_graphs_and_prefixes() {
    let n = 5;
    let space = Space::numbered("points", n).unwrap();
    let pairs: Vec<_> = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).collect();
    for mask in 0..1usize << pairs.len() {
        let edges: Vec<_> = pairs
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(k, e)| ((mask >> k) & 1 == 1).then_some(e))
            .collect();
        let rel = Relation::new(&[0; 5], edges.iter().map(|&(i, j)| (i, j, 1))).unwrap();
        let mut taken = vec![];
        let final_p =
            Partition::joining_with(n, edges.iter().copied(), |t, _, _| taken.push(t)).unwrap();
        let mut oracle = Information::everything(&space);
        for (t, &(i, j)) in edges.iter().enumerate() {
            let step = Information::by(&space, |p| if p == i { j } else { p });
            oracle = oracle.shared(&step).unwrap();
            let trace = Partition::joining(n, taken.iter().filter(|&&k| k <= t).map(|&k| edges[k]))
                .unwrap();
            assert_eq!(oracle.group(), trace.ids());
        }
        assert_eq!(oracle, components(&space, &rel).unwrap());
        assert_eq!(oracle.group(), final_p.ids());
    }
}

#[test]
fn masses_decisions_filtrations_and_simplification() {
    let mut m = fit();
    assert_eq!(m.masses(), [r(7), r(19)]);
    let s = Space::numbered("rows", 12).unwrap();
    let p = m.information(&s).unwrap();
    let y = Information::by(&s, |i| i % 2);
    assert_eq!(m.compose(&y, true).unwrap().groups(), 4);
    assert_eq!(m.compose(&y, false).unwrap().groups(), 1);
    for j in 0..m.families().len() {
        assert!(m.filtration(j).unwrap().increasing())
    }
    let u = [vec![r(1), r(0)], vec![r(0), r(1)]];
    let laws: Vec<_> = p.group().iter().map(|&g| u[g].clone()).collect();
    assert_eq!(m.evaluate(&laws, &u).unwrap().gain, r(7) / r(26));
    assert_eq!(m.predict(&[vec![0.5], vec![104.5]]).unwrap(), [0, 1]);
    assert_eq!(m.predict(&[vec![52.5]]).unwrap(), [0]);
    let name = m.selected().name.clone();
    m.simplify("trivial").unwrap();
    assert!(m.simplify(&name).is_err());
    m.select(&name).unwrap();
    assert_eq!(m.information(&s).unwrap(), p);
    assert!(
        m.explain_pair(0, 5).unwrap()["path"]
            .as_array()
            .unwrap()
            .len()
            >= 2
    );
    assert!(m.explain_pair(0, 11).unwrap()["reason"]
        .as_str()
        .unwrap()
        .contains("No path"));
    assert!(m.explain_pair(0, 100).is_err());
}

#[test]
fn evidence_and_replay() {
    let mut m = fit();
    let p = m.together(0, 11).unwrap();
    assert!(p > r(0) && p < r(1));
    assert_eq!(m.group_counts().values().sum::<Rational>(), r(1));
    m.observe_pair(0, 11, true, r(3) / r(4)).unwrap();
    assert_eq!(m.together(0, 11).unwrap(), &p * r(3) / (r(1) + r(2) * p));
    m.observe_pair(0, 11, true, r(1)).unwrap();
    assert_eq!(m.selected().groups, 1);
    assert!(m.observe_pair(0, 11, false, r(1)).is_err());
    let bytes = m.save().unwrap();
    let restored = Cluster::load(&bytes).unwrap();
    assert_eq!(m.summary(), restored.summary());
    let mut v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    v["labels"][0] = serde_json::json!(88);
    assert!(Cluster::load(v.to_string().as_bytes()).is_err());
}

#[test]
fn matrix_and_limits() {
    let x: Vec<_> = (0..12)
        .map(|i| vec![(i % 6 + 100 * (i / 6)) as f64])
        .collect();
    let d = x
        .iter()
        .map(|a| x.iter().map(|b| (a[0] - b[0]).abs()).collect())
        .collect();
    let m = Cluster::from_distances(
        d,
        None,
        Config {
            k: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(m.assignments(), fit().assignments());
    assert!(m.predict(&x).is_err());
    assert_eq!(
        Cluster::load(&m.save().unwrap()).unwrap().summary(),
        m.summary()
    );
    assert!(Cluster::fit(x.clone(), Some(vec![r(0); 12]), Config::default()).is_err());
    assert!(Cluster::fit(
        x,
        None,
        Config {
            max_checks: 1,
            ..Default::default()
        }
    )
    .is_err());
}
