use super::*;
fn row(x: i64, y: i64) -> Case {
    (vec![rat_int(x)], vec![rat_int(y)])
}

#[test]
fn joint_reverse_matches_finite_differences() {
    let mut d = Draft {
        widths: vec![2, 2, 2, 2],
        weights: vec![
            0.2, -0.1, 0.5, 0.1, 0.3, 0.6, 0.7, 0.2, 0.1, 0.4, 0.5, -2., 0.2, -0.1, 0.8, 0.6, 0.1,
            -0.3,
        ],
    };
    let table = Table {
        values: vec![1., -1., 2., 3., -1., 1., 3., -4.],
        stride: 4,
    };
    let mut scratch = Scratch::new(&d.widths);
    let mut grad = vec![0.; d.weights.len()];
    for i in 0..2 {
        let row = table.row(i);
        scratch.accumulate(&d, row, &mut grad);
        assert_eq!(
            scratch.forward(&d, &row[..2]),
            d.pass(&row[..2], 3).last().unwrap()
        );
    }
    for (j, g) in grad.iter().enumerate() {
        let w = d.weights[j];
        let h = 1e-6;
        d.weights[j] = w + h;
        let up = scratch.loss(&d, &table).unwrap();
        d.weights[j] = w - h;
        let down = scratch.loss(&d, &table).unwrap();
        d.weights[j] = w;
        assert!((g / 2. - (up - down) / (2. * h)).abs() < 1e-7, "weight {j}");
    }
    let d = Draft {
        widths: vec![1, 1, 1],
        weights: vec![1., -1., 2., 0.],
    };
    let mut g = vec![0.; 4];
    Scratch::new(&d.widths).accumulate(&d, &[1., 1.], &mut g);
    assert_eq!(g, [0., 0., 0., -2.]);
}
#[test]
fn scale_roundtrip_and_constant_columns() {
    let mut t = Table {
        values: vec![4., 2., -3., 4., 4., 3., 4., 8., 5.],
        stride: 3,
    };
    let original = t.values.clone();
    let norm = Scale::learn(&t, 2).unwrap();
    norm.apply(&mut t).unwrap();
    assert_eq!(norm.sd[0], 1.);
    for hidden in [false, true] {
        let mut d = if hidden {
            Draft {
                widths: vec![2, 1, 1],
                weights: vec![0.4, 0.2, -0.1, 0.5, 1.],
            }
        } else {
            Draft {
                widths: vec![2, 1],
                weights: vec![0.4, 0.2, -0.1],
            }
        };
        let expected = d.clone();
        norm.restore(&mut d).unwrap();
        let last = d.widths.len() - 1;
        for i in 0..3 {
            let y = expected.pass(&t.row(i)[..2], last)[last][0] * norm.sd[2] + norm.mean[2];
            assert!((d.pass(&original[3 * i..3 * i + 2], last)[last][0] - y).abs() < 1e-12);
        }
    }
}
#[test]
fn checkpoint_replay_and_partial_batches() {
    let train: Vec<_> = (-4i64..=4).map(|i| row(i, i.abs())).collect();
    let val = [row(-5, 5), row(5, 5)];
    let settings = Training {
        batch: 4,
        ..Default::default()
    };
    let fit = || settings.fit(&["x"], &["y"], &[8], &train, &val).unwrap();
    let a = fit();
    assert_eq!(a.history, fit().history);
    assert_eq!(a.stop, Stop::EpochLimit);
    assert!(a.epoch > 0);
    assert!((a.error(&val).unwrap() - a.history[a.epoch]).abs() < 1e-10);
    assert!(a.history.iter().all(|v| *v >= a.history[a.epoch]));
    let b = settings
        .fit_until(&["x"], &["y"], &[8], &train, &val, |e, _| e < 3)
        .unwrap();
    assert_eq!(b.stop, Stop::Cancelled);
    assert_eq!(b.history, a.history[..4]);
    assert_eq!(
        a.predict_batch(&[val[0].0.clone()]).unwrap()[0],
        a.predict(&val[0].0).unwrap()
    );
    assert!(a.hidden(&val[0].0, 1).is_err());
    assert!(a.predict(&[]).is_err());
    let constant = settings
        .fit(&["x"], &["y"], &[2], &[row(1, 0), row(1, 2)], &[row(3, 1)])
        .unwrap();
    assert_eq!(constant.epoch, 0);
    assert_eq!(constant.hidden(&val[0].0, 0).unwrap(), [0., 0.]);
    let rows = [row(1, 0), row(1, 2)];
    let r = constant
        .export(
            &rows,
            Export {
                refit: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(r.error, floor(&rows));
    assert_eq!(r.error, rat_one());
    assert_eq!(r.network.error(&rows).unwrap(), r.error);
    assert!(r.network.hidden(&[], 0).is_err());
    assert!(r.network.hidden(&val[0].0, 1).is_err());
}
#[test]
fn recovery_agrees_with_independent_rowwise_oracle() {
    let rows = [row(-2, 0), row(0, 0), row(1, 1), row(3, 4)];
    let mut fit = Training::default()
        .fit(&["x"], &["y"], &[2], &rows, &rows)
        .unwrap();
    // A tiny positive offset vanishes on the grid. The second unit cancels
    // the first away from the hinge, including for an overflowing integer.
    fit.draft.weights = vec![1., 1e-8, 1., 0., 1., -1., 0.];
    let direct = fit.export(&rows, Export::default()).unwrap();
    assert_eq!(direct.changed_signs, 1);
    assert!(direct.max_drift > 0.);
    assert!(direct.error > floor(&rows));
    let mut mixed = rows.to_vec();
    mixed.push((vec![rat_one() / rat_int(3)], vec![rat_int(2) / rat_int(7)]));
    mixed.push((
        vec![Rational::from_integer(BigInt::from(1) << 110)],
        vec![rat_one()],
    ));
    for data in [&rows[..], &mixed] {
        for bits in [0, 4, 16, 52] {
            for refit in [false, true] {
                let r = fit
                    .export(
                        data,
                        Export {
                            bits,
                            refit,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                let exact = data
                    .iter()
                    .map(|(x, y)| {
                        let err = &r.network.at(x).unwrap()[0] - &y[0];
                        &err * &err
                    })
                    .sum::<Rational>()
                    / rat_int(data.len() as i64);
                assert_eq!(r.error, exact);
                if refit {
                    assert!(
                        exact
                            <= fit
                                .export(
                                    data,
                                    Export {
                                        bits,
                                        ..Default::default()
                                    }
                                )
                                .unwrap()
                                .error
                    );
                }
            }
        }
    }
}
use num_bigint::BigInt;
#[test]
fn malformed_inputs_and_resource_limits() {
    let t = Training::default();
    let rows = [row(1, 2)];
    let run = |t: Training, h: &[usize], r: &[Case]| t.fit(&["x"], &["y"], h, r, &rows);
    assert!(run(t, &[], &[]).is_err());
    assert!(run(t, &[0], &rows).is_err());
    assert!(run(t, &[usize::MAX], &rows).is_err());
    assert!(run(t, &[], &[(vec![], vec![rat_one()])]).is_err());
    assert!(run(t, &[], &[(vec![rat_one()], vec![])]).is_err());
    for cfg in [
        Training { batch: 0, ..t },
        Training {
            epochs: usize::MAX,
            ..t
        },
        Training {
            rate: f64::NAN,
            ..t
        },
        Training { max_bytes: 1, ..t },
    ] {
        assert!(run(cfg, &[], &rows).is_err());
    }
    let huge = Rational::from_integer(BigInt::from(1) << 2000);
    for x in [huge.clone(), huge.recip()] {
        assert!(run(t, &[], &[(vec![x], vec![rat_one()])]).is_err());
    }
    let fit = run(t, &[], &rows).unwrap();
    let p = Export::default();
    for policy in [
        Export {
            max_products: 0,
            ..p
        },
        Export { bits: 53, ..p },
        Export {
            max_head: 0,
            refit: true,
            ..p
        },
        Export { bit_limit: 1, ..p },
    ] {
        assert!(fit.export(&rows, policy).is_err());
    }
    assert!(fit.export(&[], p).is_err());
}

#[test]
fn large_offsets_cannot_silently_change_the_selected_model() {
    let rows: Vec<_> = (-8..=8)
        .map(|i| row((1_i64 << 52) + i, 3 * i + 1))
        .collect();
    let run = Training {
        epochs: 500,
        batch: 4,
        ..Default::default()
    }
    .fit(&["x"], &["y"], &[], &rows[..14], &rows[14..]);
    match run {
        Err(Error::Malformed(s)) => assert!(s.contains("restoring original units")),
        Ok(fit) => assert!((fit.history[fit.epoch] - fit.error(&rows[14..]).unwrap()).abs() < 1e-8),
        _ => panic!("unexpected failure"),
    }
}
