//! Run with path to the wide16 selected model.
use iprob::Rational;
use iprob_compiler::plan::Answer;
use iprob_compiler::{compile, estimate, verify_query, Budget, Cache, Res};
use serde_json::{json, Value};
use std::{hint::black_box, time::Instant};

fn row(a: &Answer, i: usize) -> Vec<Rational> {
    let Answer::Table { rows, .. } = a else {
        unreachable!()
    };
    let n = rows[0].len() / 2;
    let cells = &rows[0][n * i..n * (i + 1)];
    let sum: Rational = cells.iter().map(|v| v.0.clone()).sum();
    cells.iter().map(|v| &v.0 / &sum).collect()
}

fn main() -> Res<()> {
    let raw: Value = serde_json::from_slice(&std::fs::read(
        std::env::args().nth(1).ok_or("missing path")?,
    )?)?;
    let default = Budget::default();
    for query in [&["x0", "x1"][..], &["x0", "x1", "x2", "x3", "x4"]] {
        let mut cache = Cache::default();
        let t = Instant::now();
        let bound = cache.bind(&raw, query, default)?;
        let bind = t.elapsed().as_micros();
        let (first, counters) = bound.run()?;
        let proof = bound.proof()?;
        let t = Instant::now();
        verify_query(&raw, query, default, &proof)?;
        let replay = t.elapsed().as_micros();
        for n in [1, 100, 1000] {
            for repeat in 0..3 {
                let t = Instant::now();
                for i in 0..n {
                    let b = compile(&raw, query, default)?;
                    black_box(row(&b.run()?.0, i % 2));
                }
                let cold = t.elapsed().as_micros();
                let b = cache.bind(&raw, query, default)?;
                let t = Instant::now();
                for i in 0..n {
                    let a = b.run()?.0;
                    assert_eq!(a, first);
                    black_box(row(&a, i % 2));
                }
                let warm = t.elapsed().as_micros();
                let t = Instant::now();
                for i in 0..n {
                    black_box(row(&first, i % 2));
                }
                let saved = t.elapsed().as_micros();
                println!(
                    "{}",
                    json!({"outputs":query,"n":n,"repeat":repeat,"cold_us":cold,"warm_us":warm,"cached_joint_us":saved,"bind_us":bind,"replay_us":replay,"counts":counters,"proof_bytes":serde_json::to_vec(&proof)?.len()})
                );
            }
        }
    }
    let p = vec![
        vec![],
        vec![],
        vec![],
        vec![],
        vec![0, 1],
        vec![0, 2],
        vec![0, 3],
        vec![1, 2],
        vec![1, 3],
        vec![2, 3],
    ];
    for o in [vec![4], (4..10).collect()] {
        println!(
            "{}",
            json!({"query":o,"shape":estimate(&[2;10],&p,&o,default)?})
        );
    }
    Ok(())
}
