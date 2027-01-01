use iprob::{rat_int as r, value, Arrow, Counts, Space};
use iprob_compiler::{compile, plan::Answer, verify_query, Budget, Res};
use iprob_data::{Dataset, SplitSize};
use iprob_tabular::{Config, Fitted, Weights};
use serde_json::{json, Value};
use std::{env, fs, path::Path, time::Instant};

fn decision() -> Res<()> {
    let state = Space::new("part", &["good", "faulty"])?;
    let light = Space::new("lamp", &["off", "on"])?;
    let counts = Counts::new(&state, &light, &[vec![72, 8], vec![4, 16]])?;
    let sensor = counts.frequencies()?;
    let prior = Arrow::state(&state, &[r(4) / r(5), r(1) / r(5)])?;
    let inverse = sensor.invert(&prior)?;
    assert!(inverse.impossible.is_empty());
    assert!(Counts::new(&state, &light, &[vec![1]]).is_err());
    assert!(Counts::drawn(&light, &[0, 0])?.frequencies().is_err());
    let dark = Arrow::function(&state, &light, |_| 0)?;
    assert_eq!(dark.invert(&prior)?.impossible, vec![1]);
    let posterior = inverse.arrow.at(1);
    assert_eq!(posterior, [r(1) / r(3), r(2) / r(3)]);
    let u = vec![vec![r(1), r(0)], vec![r(0), r(1)]];
    let blind = Arrow::function(&state, &Space::unit(), |_| 0)?;
    let before = value(&blind, &prior, &u)?;
    let after = value(&sensor, &prior, &u)?;
    assert_eq!(before, r(4) / r(5));
    assert_eq!(after, r(22) / r(25));
    let twice = sensor.then(&Arrow::copy(&light)?)?;
    assert_eq!(value(&twice, &prior, &u)?, after);
    println!(
        "Fault given light = {}. Accuracy {} -> {}. Copy gain = 0.",
        posterior[1], before, after
    );
    Ok(())
}
fn table(dir: &Path, replay: bool) -> Res<()> {
    let d=Dataset::from_csv("id,day,x,y,n\na,1,0,no,8\nb,1,1,yes,8\na,2,1,yes,50\nc,2,0,yes,3\nd,2,1,no,3\ne,3,0,no,2\nf,3,1,yes,2")?;
    let s = d.split_report(
        Some("id"),
        Some("day"),
        71,
        SplitSize::Boundaries(r(2), Some(r(3))),
        Some("n"),
    )?;
    assert_eq!(s.train, vec![0, 1]);
    assert_eq!(s.validation, vec![3, 4]);
    assert_eq!(s.test, vec![5, 6]);
    let project = |ids: &[usize]| {
        Dataset::new(
            d.names()[2..].to_vec(),
            ids.iter().map(|&i| d.row(i)[2..].to_vec()).collect(),
        )
    };
    let test = project(&s.test)?;
    let path = dir.join("table.json");
    if !replay {
        let train = project(&s.train)?;
        let val = project(&s.validation)?;
        let fit = |v: Option<&Dataset>| {
            Fitted::fit_weighted(
                &train,
                "y",
                false,
                v,
                Config {
                    min_leaf: 1,
                    ..Default::default()
                },
                10000,
                Weights {
                    train: Some("n"),
                    validation: v.map(|_| "n"),
                },
            )
        };
        let full = fit(None)?;
        let chosen = fit(Some(&val))?;
        let base = full.simplified(0)?;
        assert!(base.loss(&val, Some("n"))? < full.loss(&val, Some("n"))?);
        assert_eq!(chosen.summary()["model"]["depth"], 0);
        assert_eq!(chosen.predict(&test)?, base.predict(&test)?);
        fs::write(&path, serde_json::to_vec(&chosen.to_value())?)?;
        println!(
            "Validation loss: full {}, constant {}. Test loss: full {}, selected {}.",
            full.loss(&val, Some("n"))?,
            base.loss(&val, Some("n"))?,
            full.loss(&test, Some("n"))?,
            chosen.loss(&test, Some("n"))?
        );
    }
    let model = Fitted::from_value(&serde_json::from_slice(&fs::read(path)?)?)?;
    assert_eq!(model.predict(&test)?, vec![vec![r(1) / r(2); 2]; 2]);
    println!("Reloaded depth 0: {}", model.describe(&test, 0)?);
    Ok(())
}
fn query(dir: &Path, replay: bool) -> Res<()> {
    for n in [2, 80] {
        let nodes = (0..n).map(|i| {
            if i == 0 {
                json!({"name":"x0","parents":[],"rows":[["1/2","1/2"]]})
            } else {
                json!({"name":format!("x{i}"),"parents":["x0"],"rows":[["1/4","3/4"],["1","0"]]})
            }
        }).collect::<Vec<_>>();
        let packet = json!({"selected":"star","observed":["x0","x1"],"nodes":nodes});
        let q = ["x0", "x1"];
        let b = Budget::default();
        let path = dir.join(format!("proof{n}.json"));
        if !replay {
            let tight = Budget { entries: 1, ..b };
            assert!(compile(&packet, &q, tight).and_then(|p| p.run()).is_err());
            let start = Instant::now();
            let plan = compile(&packet, &q, b)?;
            let planning = start.elapsed();
            let t = Instant::now();
            let (ans, c) = plan.run()?;
            let execution = t.elapsed();
            let Answer::Table { rows, .. } = ans else {
                panic!("expected table")
            };
            // Direct enumeration of the root and its first child.
            let expected = [r(1) / r(4), r(3) / r(4), r(1), r(0)].map(|p| p / r(2));
            assert!(c.peak_entries <= 4);
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[0].iter().map(|v| v.0.clone()).collect::<Vec<_>>(),
                expected
            );
            let bytes = serde_json::to_vec(&plan.proof()?)?;
            println!("{n} bits: peak {} entries, {} nodes, {} proof bytes. Plan {planning:?}, run {execution:?}.",c.peak_entries,c.nodes,bytes.len());
            fs::write(&path, bytes)?;
        }
        let mut proof: Value = serde_json::from_slice(&fs::read(path)?)?;
        let t = Instant::now();
        verify_query(&packet, &q, b, &proof)?;
        println!("{n} bits: verified in {:?}.", t.elapsed());
        assert!(verify_query(&packet, &["x1", "x0"], b, &proof).is_err());
        proof["answers"] = Value::Null;
        assert!(verify_query(&packet, &q, b, &proof).is_err());
    }
    Ok(())
}
fn main() -> Res<()> {
    let a = env::args().collect::<Vec<_>>();
    match a.get(1).map(String::as_str) {
        Some("legacy") => {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("legacy");
            table(&dir, true)?;
            query(&dir, true)
        }
        Some("decision") => decision(),
        Some(cmd @ ("table" | "query" | "verify")) => {
            let dir = Path::new(a.get(2).ok_or("supply an output directory")?);
            fs::create_dir_all(dir)?;
            match cmd {
                "table" => table(dir, false),
                "query" => query(dir, false),
                _ => query(dir, true),
            }
        }
        _ => Err("use decision, legacy, table DIR, query DIR or verify DIR".into()),
    }
}
