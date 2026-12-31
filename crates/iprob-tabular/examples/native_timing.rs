//! Same in-memory harness for the pre-change and current releases.
use iprob_data::Dataset;
use iprob_tabular::{Config, Fitted};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), String> {
    println!("trial,rows,fit_seconds,apply_10k_seconds");
    for n in [10000, 100000] {
        let data = Dataset::new(
            vec!["x".into(), "z".into(), "y".into()],
            (0..n)
                .map(|i| {
                    vec![
                        (i % 7).to_string(),
                        (i % 11).to_string(),
                        usize::from(i % 13 == 0).to_string(),
                    ]
                })
                .collect(),
        )?;
        let query = Dataset::new(
            data.names()[..2].to_vec(),
            (0..10000).map(|i| data.row(i)[..2].to_vec()).collect(),
        )?;
        for trial in 0..3 {
            let t = Instant::now();
            let model = Fitted::fit(
                &data,
                "y",
                false,
                None,
                Config {
                    max_depth: 3,
                    ..Config::default()
                },
            )?;
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let predictions = black_box(model.predict(&query)?);
            let predict = t.elapsed().as_secs_f64();
            assert_eq!(predictions.len(), 10000);
            println!("{trial},{n},{fit:.6},{predict:.6}");
        }
    }
    Ok(())
}
