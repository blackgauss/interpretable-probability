use iprob::rat_int as r;
use iprob_data::{Dataset, Encoder, SplitSize::*};

#[test]
fn raw_weight_and_measure_match() {
    let d = Dataset::from_csv("w\n1/3\n0\n2/3\n-1\n?").unwrap();
    let v = d.view(&[2, 1, 0, 2]).unwrap();
    assert_eq!(
        v.weights(Some("w")).unwrap(),
        [r(2) / r(3), r(0), r(1) / r(3), r(2) / r(3)]
    );
    assert_eq!(v.mass(Some("w")).unwrap(), r(5) / r(3));
    assert_eq!(
        v.measure(Some("w"))
            .unwrap()
            .expectation(&[r(1), r(1), r(0), r(1)]),
        r(4) / r(5)
    );
    for i in [1, 3, 4] {
        assert!(d.view(&[i]).unwrap().weights(Some("w")).is_err())
    }
}
#[test]
fn chronology_and_novel_groups() {
    let d = Dataset::from_csv("g,t,w\na,3,1\nb,2,2\na,1,3\nc,3.0,1/2\nb,3,0\nb,2.0,1").unwrap();
    let run = |size| {
        d.split_report(Some("g"), Some("t"), 0, size, Some("w"))
            .unwrap()
    };
    let s = run(Counts(1, 1));
    assert_eq!(s, run(Boundaries(r(2), Some(r(3)))));
    assert_eq!(s, run(Shares(r(1) / r(3), r(1) / r(3))));
    assert_eq!(s.train, [2]);
    assert_eq!(s.validation, [1, 5]);
    assert_eq!(s.test, [3]);
    assert_eq!(s.excluded, [0, 4]);
    assert_eq!(s.stats["test"].mass, "1/2");
    assert_eq!(s.stats["validation"].groups, Some(1));
    assert_eq!(s.stats["validation"].period, Some(["2".into(), "2".into()]));
    let reversed = Dataset::new(
        d.names().to_vec(),
        (0..d.len()).rev().map(|i| d.row(i).to_vec()).collect(),
    )
    .unwrap();
    let t = reversed
        .split_report(Some("g"), Some("t"), 0, Counts(1, 1), Some("w"))
        .unwrap();
    assert_eq!(s.stats, t.stats);
    for (a, b) in [
        (s.train, t.train),
        (s.validation, t.validation),
        (s.test, t.test),
        (s.excluded, t.excluded),
    ] {
        let mut ids = b.into_iter().map(|i| d.len() - 1 - i).collect::<Vec<_>>();
        ids.sort();
        assert_eq!(a, ids)
    }
    let p = run(Boundaries(r(2), None));
    assert!(p.validation.is_empty());
    assert_eq!(p.excluded, [0]);
}
#[test]
fn impossible_splits() {
    for rows in ["a,1,1\na,2,1", "a,1,1\nb,2,0", "a,1,1\n,2,1", "a,1,1\nb,,1"] {
        let d = Dataset::from_csv(&format!("g,t,w\n{rows}")).unwrap();
        assert!(d
            .split_report(Some("g"), Some("t"), 2, Counts(1, 0), Some("w"))
            .is_err());
    }
    let d = Dataset::from_csv("g,t\na,1\na,2\nb,3\nc,4\nd,5").unwrap();
    for size in [
        Shares(r(1), r(0)),
        Shares(r(1) / r(6), r(0)),
        Counts(usize::MAX, 1),
        Boundaries(r(2), Some(r(2))),
        Boundaries(r(7) / r(2), Some(r(15) / r(4))),
    ] {
        assert!(d.split_report(None, Some("t"), 2, size, None).is_err());
    }
    let group = || {
        d.split_report(Some("g"), None, 2, Shares(r(3) / r(5), r(0)), None)
            .unwrap()
    };
    assert_eq!(group(), group());
    assert_eq!(group().stats["train"].groups, Some(2));
}
#[test]
fn source_metadata_and_diagnostics() {
    let d = Dataset::from_csv("app,a=b\nx,a=b\ny,missing\n,word\nz,word").unwrap();
    let enc = Encoder::fit(&d, &[0, 1, 2], d.names()).unwrap();
    let half = r(1) / r(2);
    assert_eq!(enc.predicate(0, &half, true).unwrap(), "app is not x");
    assert_eq!(enc.predicate(2, &half, false).unwrap(), "app is missing");
    assert_eq!(enc.predicate(3, &half, false).unwrap(), r#""a=b" is "a=b""#);
    assert_eq!(
        enc.predicate(4, &half, true).unwrap(),
        r#""a=b" is not "missing""#
    );
    assert_eq!(enc.source(5), Some("a=b"));
    let report = enc.diagnostics(&d, &[0, 2, 3], false).unwrap();
    assert_eq!(report.len(), 2);
    assert_eq!(
        (report[0].kind, report[1].kind, report[1].row),
        ("missing", "unseen", 3)
    );
    let loaded: Encoder = serde_json::from_str(&serde_json::to_string(&enc).unwrap()).unwrap();
    assert_eq!(report, loaded.diagnostics(&d, &[0, 2, 3], false).unwrap());
    assert!(loaded.diagnostics(&d, &[3], true).is_err());
}
