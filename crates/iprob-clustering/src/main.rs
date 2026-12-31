use iprob_clustering::{Cluster, Config};
use iprob_data::Dataset;
use serde_json::{json, Value};
use std::fs;
type Result<T> = std::result::Result<T, String>;
fn data(path: &str) -> Result<Vec<Vec<f64>>> {
    let d = Dataset::from_csv(&fs::read_to_string(path).map_err(|e| e.to_string())?)?;
    (0..d.len())
        .map(|i| {
            d.row(i)
                .iter()
                .map(|v| {
                    v.parse()
                        .map_err(|_| format!("expected numeric field at row {i}"))
                })
                .collect()
        })
        .collect()
}
fn run() -> Result<Value> {
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() != Some("fit") {
        return Err("expected fit".into());
    }
    let x = data(&args.next().ok_or("expected CSV")?)?;
    let mut details = false;
    let mut test = None;
    let mut cfg = Config::default();
    while let Some(k) = args.next() {
        match k.as_str() {
            "--details" => details = true,
            "--test" => test = Some(data(&args.next().ok_or("expected test path")?)?),
            "--k" => {
                cfg.k = args
                    .next()
                    .ok_or("expected k")?
                    .parse()
                    .map_err(|_| "invalid k")?
            }
            _ => return Err(format!("unexpected {k}")),
        }
    }
    let m = Cluster::fit(x, None, cfg)?;
    let pred = test.map(|t| m.predict(&t)).transpose()?.unwrap_or_default();
    let mut out = json!({"assignments":m.assignments(),"selected":m.selected().name,"status":m.status(),"candidates":m.candidates(),"predictions":pred,"edges":m.geometry().edges.len(),"checks":m.geometry().checks});
    if details {
        out["geometry"] = json!(m.geometry());
        out["families"] = json!(m.families());
        out["minimum"] = json!(m.minimum());
    }
    Ok(out)
}
fn main() {
    match run() {
        Ok(v) => println!("{v}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
