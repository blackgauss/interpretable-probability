mod policies;
use iprob_compiler::{certify, verify, Budget};
use iprob_structure::{evidence::Evidence, mean, quotient, search};
use serde_json::{json, Value};
use std::{fs, io::Read, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error>>;
fn load(file: &Path) -> R<Value> {
    Ok(serde_json::from_reader(
        fs::File::open(file)?.take(128 << 20),
    )?)
}
fn read(dir: &Path, key: &str) -> R<Evidence> {
    let mut s = String::new();
    fs::File::open(dir.join(format!("{key}.txt")))?
        .take(4_000_001)
        .read_to_string(&mut s)?;
    if s.len() > 4_000_000 {
        return Err("input budget".into());
    }
    let mut ids = vec![];
    let mut rows = vec![];
    for line in s.lines() {
        let mut fields = line.split_whitespace();
        ids.push(fields.next().ok_or("empty")?.parse()?);
        rows.push(
            fields
                .take(1025)
                .map(|s| s.parse())
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let w = vec![1; ids.len()];
    Ok(Evidence::new(rows, ids, w, 256)?)
}
fn main() -> R<()> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 3 {
        return Err("client fit|verify|policies DIR".into());
    }
    if a[1] == "policies" {
        return policies::run(&a[2]);
    }
    let d = Path::new(&a[2]);
    if a[1] == "verify" {
        for name in ["latent", "quotient"] {
            let model = load(&d.join(format!("{name}.model")))?;
            let proof = load(&d.join(format!("{name}.proof")))?;
            verify(&model, &proof)?;
            if name == "quotient" {
                for (i, q) in quotient::predict(&model, &read(d, "test")?)? {
                    if proof["conditionals"][0][i][1] != q.to_string() {
                        return Err("route differs from certificate".into());
                    }
                }
            }
        }
        return Ok(());
    }
    if a[1] != "fit" {
        return Err("unknown command".into());
    }
    let mut tr = read(d, "train")?;
    let val = read(d, "val")?;
    let w = tr.witness(&[0, 1])?;
    let (bank, screen) = search::screen(&tr);
    let (diagram, trace) = search::discover(&tr, &val, bank, 17, Some(Budget::default()))?;
    let tree = quotient::fit(&tr, &val)?;
    for (name, m) in [("latent", diagram.packet()), ("quotient", tree.clone())] {
        let path = d.join(format!("{name}.model"));
        fs::write(&path, serde_json::to_vec(&m)?)?;
        let proof = certify(&load(&path)?)?;
        fs::write(d.join(format!("{name}.proof")), serde_json::to_vec(&proof)?)?;
    }
    let test = read(d, "test")?;
    tr.disjoint(&test)?;
    val.disjoint(&test)?;
    let preds = quotient::predict(&tree, &test)?;
    let mut losses = vec![];
    for ((_, q), row) in preds.iter().zip(test.rows()) {
        losses.push((iprob::rat_f64(q) - *row.last().unwrap() as f64).powi(2));
    }
    println!(
        "{}",
        json!({"pair_sign":w.sign,"pair_se":w.se,"screen":screen,"trace":trace,"winner":diagram.spec.label,"latent_nll":-mean(&diagram.predict_logs(&test)?)/test.rows()[0].len() as f64,"tree":tree["decision"],"tree_brier":mean(&losses),"first_block":preds[0].0,"first_p":preds[0].1.to_string()})
    );
    Ok(())
}
