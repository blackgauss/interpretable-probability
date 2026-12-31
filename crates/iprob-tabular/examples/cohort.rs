//! Generate input with python3 benchmarks/foundations/fixture.py /tmp/cohort
use iprob::rat_int as r;
use iprob_data::{Dataset, SplitSize};
use iprob_tabular::{Config, Fitted, Weights};
use serde_json::json;
use std::fs;
fn main() -> Result<(), String> {
    let root = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .ok_or("expected fixture directory")?,
    );
    let d = Dataset::from_csv(
        &fs::read_to_string(root.join("cohort.csv")).map_err(|e| e.to_string())?,
    )?;
    let split = d.split_report(
        Some("person"),
        Some("day"),
        71,
        SplitSize::Boundaries(r(72), Some(r(96))),
        Some("count"),
    )?;
    // Project away person and day. Keep the index lists for provenance.
    let project = |ids: &[usize]| {
        Dataset::new(
            d.names()[2..].to_vec(),
            ids.iter().map(|&i| d.row(i)[2..].to_vec()).collect(),
        )
    };
    let train = project(&split.train)?;
    let val = project(&split.validation)?;
    let test = project(&split.test)?;
    let fit = |validation: Option<&Dataset>| {
        Fitted::fit_weighted(
            &train,
            "y",
            false,
            validation,
            Config {
                max_depth: 6,
                ..Default::default()
            },
            10_000_000,
            Weights {
                train: Some("count"),
                validation: validation.map(|_| "count"),
            },
        )
    };
    let full = fit(None)?;
    let chosen = fit(Some(&val))?;
    let bytes = serde_json::to_vec(&chosen.to_value()).map_err(|e| e.to_string())?;
    let model = Fitted::from_value(&serde_json::from_slice(&bytes).map_err(|e| e.to_string())?)?;
    assert_eq!(model.predict(&test)?, chosen.predict(&test)?);
    let depth = model.summary()["model"]["depth"].as_u64().unwrap() as usize;
    assert_eq!(
        model.predict(&test)?,
        full.simplified(depth)?.predict(&test)?
    );
    let loss = |m: &Fitted| m.loss(&test, Some("count")).map(|q| q.to_string());
    let u = [vec![r(0), r(-1)], vec![r(-9), r(0)]];
    let accuracy = [vec![r(1), r(0)], vec![r(0), r(1)]];
    let decide = |u: &[Vec<_>]| {
        model
            .decision(&test, "proxy", u, Some("count"))
            .map(|d| d.explanation())
    };
    let program = model.event_program(&test, 0, "1")?;
    fs::write(root.join("rust-event.json"), program.to_string()).map_err(|e| e.to_string())?;
    println!(
        "{}",
        json!({"stats":split.stats,"constant":loss(&full.simplified(0)?)?,
      "full":loss(&full)?,"selected":loss(&model)?,"depth":depth,"accuracy":decide(&accuracy)?,"custom":decide(&u)?,
      "diagnostics":model.diagnostics(&test,false)?.len(),"description":model.describe(&test,0)?,"expected":program["expected"]})
    );
    Ok(())
}
