//! Persist and prove a prediction of a freshly trained network with the existing
//! example-only JSON bridge. The proof concerns the exported weights on the
//! specified box. It says nothing about training or generalization.

use crate::plan::{prove, q, Answer, Limits, Model, Net, Outcome, Question, Rules};
use crate::verify::{replay, Verdict};
use iprob::network::{Export, Training};
use iprob::{rat_int, Case};
use serde::Deserialize;
use serde_json::Value;

fn fit(width: usize) -> Outcome<Model> {
    let from = ["x", "y"];
    let to = ["distance", "sum"];
    let mut train = Vec::<Case>::new();
    let mut validation = Vec::<Case>::new();
    for x in -4i64..=4 {
        for y in -4i64..=4 {
            let rows = if (x + 2 * y) % 5 == 0 {
                &mut validation
            } else {
                &mut train
            };
            rows.push((
                vec![rat_int(x), rat_int(y)],
                vec![rat_int((x - y).abs()), rat_int(x + y)],
            ));
        }
    }
    let fit = Training {
        seed: 77,
        epochs: 100,
        batch: 16,
        rate: 0.003,
        ..Default::default()
    }
    .fit(&from, &to, &[width], &train, &validation)?;
    let exported = fit.export(
        &train,
        Export {
            bits: 16,
            refit: false,
            ..Default::default()
        },
    )?;
    let net = &exported.network;
    assert_eq!(net.error(&train)?, exported.error);
    let x = &validation[0].0;
    eprintln!(
        "epoch {}, first hidden feature before and after export: {} and {}",
        fit.epoch,
        fit.hidden(x, 0)?[0],
        net.hidden(x, 0)?[0]
    );
    let model = Model::Network(Net::new(&from, &to, net.layers())?);
    let bytes = serde_json::to_vec(&model.to_json())?;
    let restored = Model::from_json(&serde_json::from_slice(&bytes)?)?;
    let Model::Network(saved) = &restored else {
        unreachable!()
    };
    assert_eq!(saved.network.layers(), net.layers());
    Ok(restored)
}

fn question() -> Question {
    Question::within(
        &["distance"],
        &[(rat_int(-2), rat_int(2)), (rat_int(-2), rat_int(2))],
    )
}

pub fn proof() -> Outcome<Value> {
    let model = fit(16)?;
    let Model::Network(net) = &model else {
        unreachable!()
    };
    let points = vec![
        vec![rat_int(-2), rat_int(2)],
        vec![rat_int(0), rat_int(0)],
        vec![rat_int(1) / rat_int(2), rat_int(-1)],
    ];
    let mut values = Vec::new();
    for point in &points {
        values.push(vec![net.network.at(point)?[0].clone()]);
    }
    let query = question();
    let direct = Answer::Points {
        outputs: query.outputs.clone(),
        points: q(&points),
        values: q(&values),
    };
    let run = |rules| -> Outcome<Value> {
        let evidence = prove(&model, &query, &rules, &Limits::default(), &points)?;
        assert_eq!(Answer::deserialize(&evidence["answer"])?, direct);
        assert!(matches!(replay(&evidence), Verdict::Accepted(_)));
        Ok(evidence)
    };
    run(Rules::none())?;
    run(Rules::all())
}

#[test]
fn reject_changed_prediction() -> Outcome<()> {
    let mut evidence = proof()?;
    let mut answer = Answer::deserialize(&evidence["answer"])?;
    let Answer::Points { values, .. } = &mut answer else {
        unreachable!()
    };
    values[0][0].0 += rat_int(1);
    evidence["answer"] = serde_json::to_value(answer)?;
    assert!(matches!(replay(&evidence), Verdict::Rejected(_)));
    Ok(())
}

#[test]
fn refuse_large_query_under_tiny_budget() -> Outcome<()> {
    let model = fit(96)?;
    let limits = Limits {
        operations: 1,
        ..Default::default()
    };
    let error = prove(&model, &question(), &Rules::all(), &limits, &[]).unwrap_err();
    assert_eq!(error.code, crate::plan::Code::TooLong);
    assert!(error.why.contains("operations"));
    Ok(())
}
