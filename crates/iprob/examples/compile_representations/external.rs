//! Optional instrumentation for external finite questions. Use the same
//! checker as the benchmark, including comparison with the original problem.
use super::*;
use work::Stage;
fn read(file: &str) -> Outcome<(record::Program, Question)> {
    let input: Value = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    Ok((
        record::Program::Expr(expr::Expr::from_json(&input["expr"])?),
        serde_json::from_value(input["question"].clone())?,
    ))
}
pub(super) fn bound(file: &str, proof: &str) -> Outcome<()> {
    let (model, q) = read(file)?;
    said(
        proof,
        recheck::about(&std::fs::read_to_string(proof)?, &model.text(), &json!(q)),
    )
}
pub(super) fn profile(file: &str, word: &str) -> Outcome<()> {
    Heap::watch();
    let mut w = Work::new(Caps::default());
    let (model, q) = w.stage(Stage::Parse, |_| read(file))?;
    let done = compile(&model, &q, mode(word)?, &mut w)?;
    let kept = w.stage(Stage::Plan, |_| Kept::new(&model, &q, &done))?;
    let laws = kept.laws(&model, &q)?;
    let proof = match done.certificate {
        Certificate::Plain(t) => t,
        Certificate::Reduced(r) => w.stage(Stage::Write, |w| r.text(w))?,
    };
    let original = model.text();
    let question = json!(q);
    let check = w.stage(Stage::Check, |_| {
        Ok(recheck::about(&proof, &original, &question))
    })?;
    require(matches!(check, Verdict::Accepted(_)), "bound proof")?;
    let start = std::time::Instant::now();
    for _ in 0..100 {
        let answer = kept.answer(&laws, &mut Work::inside(Caps::default()))?.0;
        require(answer == done.answer, "repeated answer")?;
    }
    let repeat_ns = start.elapsed().as_nanos() as u64;
    println!(
        "{}",
        json!({"answer":done.answer,"proof":proof,"stages":w.stages,"repeat_ns":repeat_ns})
    );
    Ok(())
}
