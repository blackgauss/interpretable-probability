//! Learn a noisy sensor and a downstream classifier on disjoint observations.
//! Numeric sensor learning freezes into an exact law before composition.
use iprob::{rat_int as r, HiddenClass, Information, Network, Space};
use iprob_learning::{Config, Model as Tree, Task};
use iprob_models::{adapters::*, Budget, Model, Query, Res};

fn main() -> Res<()> {
    let bit = |s| Space::numbered(s, 2);
    let readout = Space::numbered("readout", 4)?;
    let hidden_class = HiddenClass::mixture(&bit("source")?, &[readout.clone(), bit("witness")?])?;
    let observed: Vec<_> = (0..60)
        .map(|i| vec![i % 4, usize::from(i % 4 > 1) ^ usize::from(i % 7 == 0)])
        .collect();
    let learned = hidden_class.learn(&observed, 2, 19)?;
    let sensor = hidden(&learned, &["readout", "witness"])?;
    let band = quotient(&Information::by(&readout, |i| i / 2))?;

    let tree = Tree::fit(
        vec!["value".into()],
        &[vec![r(0)], vec![r(0)], vec![r(1)], vec![r(1)]],
        &[r(0), r(0), r(0), r(1)],
        None,
        Task::Classification(2),
        Config {
            min_leaf: 1,
            ..Default::default()
        },
    )?;
    let predictor = classifier(
        &tree,
        &[(band.space(band.output("prediction")?)?, vec![r(0), r(1)])],
    )?;
    let mut stage = Model::new();
    stage.input(&readout)?;
    stage.include("group", &band, &[("readout", "readout")])?;
    let group = stage.output("group.prediction")?.to_owned();
    stage.include("tree", &predictor, &[("value", &group)])?;
    let prediction = stage.output("tree.prediction")?.to_owned();
    stage.expose("prediction", &prediction)?;

    let mut full = Model::new();
    full.include("sensor", &sensor, &[])?;
    let reading = full.output("sensor.readout")?.to_owned();
    full.include("stage", &stage, &[("readout", &reading)])?;
    let output = full.output("stage.prediction")?.to_owned();
    full.expose("forecast", &output)?;
    let loaded = Model::load(&full.save()?)?;
    let q = Query::new(&[loaded.output("forecast")?], &[("sensor.witness", "1")]);
    let budget = Budget::default();
    let law = loaded.direct(&q, budget)?;
    let witness = learned.model.given(&[("witness", "1")], &["readout"])?;
    let expected = (&witness.at(0)[2] + &witness.at(0)[3]) / r(2);
    assert_eq!(law[1], expected);
    let compiled = loaded.compile(&q, budget)?;
    assert_eq!(loaded.verify(&q, budget, &compiled.proof()?)?, law);
    println!("P(forecast = 1 | witness = 1) = {expected}");

    // The frozen rational network itself returns [1-x,x]. It is a law only
    // on a restricted domain. The adapter does not reinterpret arbitrary scores.
    let net = Network::new(
        &["x"],
        &["no", "yes"],
        &[(vec![vec![r(-1)], vec![r(1)]], vec![r(1), r(0)])],
    )?;
    let support = bit("input")?;
    let rows = [vec![r(0)], vec![r(2) / r(3)]];
    let finite = network_law(&net, &support, &rows, &bit("answer")?)?;
    let frozen = finite.bind(&[("input", "1")])?;
    let q = Query::new(&[finite.output("prediction")?], &[]);
    assert_eq!(frozen.compile(&q, budget)?.run()?.0, net.at(&rows[1])?);
    assert!(network_law(&net, &support, &[vec![r(0)], vec![r(2)]], &bit("answer")?).is_err());
    Ok(())
}

#[test]
fn heterogeneous_forecast_and_network_export() -> Res<()> {
    main()
}
