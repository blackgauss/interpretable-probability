use iprob::{rat_int as r, Counts, Space};
use iprob_learning::Config;
use iprob_models::{adapters, learning::fit_head, Budget, Model, Query, Res};

// Two separate calibration stages consume the *whole* upstream probability
// (binary, so one coordinate suffices). No most-likely label can distinguish
// the two rows: both upstream predictions are below 1/2.
#[test]
fn fit_freeze_and_consume_again() -> Res<()> {
    let input = Space::new("observation", &["a", "b"])?;
    let y = Space::numbered("outcome", 2)?;
    let mut source = Model::new();
    source.input(&input)?;
    let fitted = Counts::new(&input, &y, &[vec![9, 1], vec![6, 4]])?.frequencies()?;
    source.add(
        "answer",
        &["observation"],
        &fitted,
        "earlier counted calibration",
    )?;
    source.expose("prediction", "answer")?;
    for labels in [[0, 1], [1, 0]] {
        let mut p = vec![];
        for x in ["a", "b"] {
            let bound = source.bind(&[("observation", x)])?;
            let law = bound.direct(
                &Query::new(&[source.output("prediction")?], &[]),
                Budget::default(),
            )?;
            p.push(law[1].clone());
        }
        assert_ne!(p[0], p[1]);
        let head = fit_head(
            vec!["observation".into()],
            &[vec![p[0].clone()], vec![p[1].clone()]],
            &labels.map(r),
            Some(&[r(2), r(3)]),
            Config {
                max_depth: 1,
                min_leaf: 1,
                prior_weight: 1,
                ..Config::default()
            },
        )?;
        let child = adapters::classifier(&head, &[(input.clone(), p.clone())])?;
        let mut next = Model::new();
        next.input(&input)?;
        next.include("expert", &source, &[("observation", "observation")])?;
        next.include("head", &child, &[("observation", "observation")])?;
        next.expose(
            "prediction",
            &format!("head.{}", child.output("prediction")?),
        )?;
        source = Model::load(&next.save()?)?;
        let q = Query::new(&[source.output("prediction")?], &[]);
        for (i, x) in ["a", "b"].iter().enumerate() {
            let bound = source.bind(&[("observation", x)])?;
            let (output, _) = bound.compile(&q, Budget::default())?.run()?;
            assert_eq!(output, head.predict(&[p[i].clone()])?);
        }
    }
    Ok(())
}
