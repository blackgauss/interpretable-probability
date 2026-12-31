use iprob_compiler::{profile as run, verify as verify_all, Res};
use serde_json::Value;
use std::io::Read;
fn read(path: &str, limit: u64) -> Res<Value> {
    let mut s = vec![];
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut s)?;
    if s.len() as u64 > limit {
        return Err("file budget".into());
    }
    Ok(serde_json::from_slice(&s)?)
}
fn main() -> Res<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [model] => println!("{}", run(&read(model, 1 << 22)?)?),
        [model, proof] => {
            verify_all(&read(model, 1 << 22)?, &read(proof, 1 << 27)?)?;
            println!("accepted");
        }
        _ => return Err("usage: factor_proof MODEL.json [CERTIFICATE.json]".into()),
    }
    Ok(())
}
