use iprob::rat_int as q;
use iprob_learning::representation::*;
#[test]
fn enumerate_all_pairs_of_four_row_partitions() {
    let mut all = vec![];
    for mut v in 0..256usize {
        let a: Vec<_> = (0..4)
            .map(|_| {
                let t = v % 4;
                v /= 4;
                t
            })
            .collect();
        if (0..4).all(|i| a[i] <= a[..i].iter().map(|k| k + 1).max().unwrap_or(0)) {
            all.push(a)
        }
    }
    assert_eq!(all.len(), 15);
    for a in &all {
        for b in &all {
            let mut distinct = [false; 2];
            let mut loss = q(0);
            let w = [q(1) / q(2), q(0), q(2), q(5)];
            for i in 0..4 {
                for j in 0..4 {
                    let same = a[i] == a[j];
                    if same != (b[i] == b[j]) {
                        distinct[same as usize] = true;
                        loss += &w[i] * &w[j];
                    }
                }
            }
            let expected = match distinct {
                [true, true] => "incomparable",
                [true, false] => "refinement",
                [false, true] => "coarsening",
                _ => "equivalent",
            };
            let d = compare(a, b, Some(&w)).unwrap();
            assert_eq!(d["relation"], expected);
            assert_eq!(d["disagreement"], (loss * q(4) / q(225)).to_string());
            let z: Vec<_> = a.iter().rev().map(|k| usize::MAX - k).collect();
            assert_eq!(
                d,
                compare(
                    &z,
                    &b.iter().copied().rev().collect::<Vec<_>>(),
                    Some(&[q(5), q(2), q(0), q(1) / q(2)])
                )
                .unwrap()
            );
        }
    }
}
#[test]
fn paired_units_and_guards() {
    assert!(aligned((&[0, 1], &[1, 2]), (&[1, 0], &[1, 2]), None).is_err());
    assert!(compare(&[0], &[1], Some(&[q(0)])).is_err());
    assert!(compare(&[0], &[1], Some(&[q(-1)])).is_err());
    assert_eq!(
        compare(&[0, 1], &[2, 2], None).unwrap()["disagreement"],
        "1/2"
    );
    let a = paired(&[0., 2.], &[1., 1.]).unwrap();
    assert_eq!(a["se"], 1.);
    assert!(paired(&[f64::NAN], &[0.]).is_err());
    assert!(folds(4, 5, 1).is_err());
    let mut v = folds(101, 7, 9).unwrap().concat();
    v.sort();
    assert_eq!(v, (0..101).collect::<Vec<_>>());
    let huge = q(10).pow(100);
    let b = resample(
        &[q(0), q(1), q(3)],
        &[q(0), q(0), q(0)],
        &[4, 4, 5],
        Some(&[huge.clone(), huge.clone(), huge]),
        100,
        1,
    )
    .unwrap();
    assert_eq!(b["delta"], "4/3");
    assert_eq!(b["percentiles"], serde_json::json!(["1/2", "3"]));
    assert!(resample(&[q(0)], &[q(1)], &[1], None, 10, 1).is_err());
}
