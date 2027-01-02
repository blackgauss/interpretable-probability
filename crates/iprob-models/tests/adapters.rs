use iprob::{rat_int as r, Information, Space};
use iprob_learning::{Config, Model as Tree, Task};
use iprob_models::{
    adapters::{classifier, quotient},
    Budget, Query, Res,
};

#[test]
fn forest_matches_native_including_threshold_and_depth() -> Res<()> {
    let x: Vec<_> = (0..24).map(|i| vec![r(i % 2) * r(2), r(i % 3)]).collect();
    let y: Vec<_> = (0..24).map(|i| r(i % 2)).collect();
    let tree = Tree::fit(
        vec!["x".into(), "z".into()],
        &x,
        &y,
        None,
        Task::Classification(2),
        Config {
            min_leaf: 1,
            trees: 3,
            max_depth: 2,
            prior_weight: 1,
            ..Default::default()
        },
    )?;
    let features = [
        (
            Space::new("x", &["left", "tie", "right"])?,
            vec![r(0), r(1), r(2)],
        ),
        (Space::numbered("z", 3)?, vec![r(0), r(1), r(2)]),
    ];
    for tr in [Tree::from_value(&tree.to_value())?, tree.simplified(0)?] {
        let model = classifier(&tr, &features)?;
        let q = Query::new(&[model.output("prediction")?], &[]);
        for a in 0..3 {
            for b in 0..3 {
                let row = [features[0].1[a].clone(), features[1].1[b].clone()];
                let frozen = model.bind(&[
                    ("x", &features[0].0.label(a)),
                    ("z", &features[1].0.label(b)),
                ])?;
                assert_eq!(frozen.direct(&q, Budget::default())?, tr.predict(&row)?);
                if a == 1 && b == 1 {
                    let result = frozen.compile(&q, Budget::default())?.run()?.0;
                    assert_eq!(result, tr.predict(&row)?);
                }
            }
        }
    }
    assert!(classifier(&tree, &features[..1]).is_err());
    let mut invalid = features.clone();
    invalid.swap(0, 1);
    assert!(classifier(&tree, &invalid).is_err());
    Ok(())
}

#[test]
fn sixty_four_independent_columns_remain_local() -> Res<()> {
    let cols: Vec<_> = (0..64).map(|j| format!("x{j}")).collect();
    let spec: Vec<_> = cols
        .iter()
        .map(|name| (Space::numbered(name, 2).unwrap(), vec![r(0), r(1)]))
        .collect();
    let mut rows = vec![vec![r(0); 64]; 4];
    rows[1][63] = r(1);
    rows[3][63] = r(1);
    let tree = Tree::fit(
        cols.clone(),
        &rows,
        &[r(0), r(1), r(0), r(1)],
        None,
        Task::Classification(2),
        Config {
            min_leaf: 1,
            ..Default::default()
        },
    )?;
    let model = classifier(&tree, &spec)?;
    let q = Query::new(&[model.output("prediction")?], &[]);
    let values: Vec<_> = cols.iter().map(|x| (x.as_str(), "1")).collect();
    let bound = model.bind(&values)?;
    assert!(bound.packet()?["nodes"].as_array().unwrap().len() < 75);
    assert_eq!(
        bound.compile(&q, Budget::default())?.run()?.0,
        tree.predict(&vec![r(1); 64])?
    );
    Ok(())
}

#[test]
fn quotient_matches_information_and_rejects_wide_inputs() -> Res<()> {
    let s = Space::numbered("row", 4)?;
    let info = Information::by(&s, |i| i % 2);
    let m = quotient(&info)?;
    let q = Query::new(&[m.output("prediction")?], &[]);
    for i in 0..4 {
        let b = m.bind(&[("row", &s.label(i))])?;
        assert_eq!(b.direct(&q, Budget::default())?, info.arrow()?.at(i));
    }
    assert!(quotient(&Information::everything(&Space::numbered("wide", 9)?)).is_err());
    Ok(())
}
