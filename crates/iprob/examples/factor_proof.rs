#[allow(dead_code)]
#[path = "compile_exactly/expr.rs"]
mod expr;
#[allow(dead_code)]
#[path = "compile_exactly/finite.rs"]
mod finite;
#[allow(dead_code)]
#[path = "compile_exactly/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
#[path = "compile_exactly/neural.rs"]
mod neural;
#[allow(dead_code)]
#[path = "compile_exactly/plan.rs"]
mod plan;
#[allow(dead_code)]
#[path = "compile_exactly/repeat.rs"]
mod repeat;
#[allow(dead_code)]
#[path = "compile_exactly/verify.rs"]
mod verify;

use expr::Expr;
use iprob::{rat_zero, Diagram, Rational, Space};
use plan::{prove, Answer, Limits, Model, Question, Rules, Q};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Read,
    time::Instant,
};
use verify::{replay, Verdict};
type Res<T> = Result<T, Box<dyn std::error::Error>>;
#[derive(Deserialize)]
struct Artifact {
    selected: String,
    nodes: Vec<Node>,
    observed: Vec<String>,
}
#[derive(Deserialize)]
struct Node {
    name: String,
    parents: Vec<String>,
    rows: Vec<Vec<Q>>,
}
struct Bundle {
    d: Diagram,
    model: Model,
    queries: Vec<Question>,
    width: BTreeMap<String, usize>,
    tiny: bool,
}
fn build(raw: &Value) -> Res<Bundle> {
    let a: Artifact = serde_json::from_value(raw.clone())?;
    if a.selected.is_empty() || a.nodes.len() > 256 || a.observed.len() < 2 {
        return Err("node budget or missing selection".into());
    }
    let mut width = BTreeMap::new();
    let mut d = Diagram::new();
    let mut steps = vec![];
    let mut wires: Vec<Space> = vec![];
    let mut tiny = 1usize;
    let mut levels = BTreeMap::new();
    let mut layers = BTreeMap::<usize, Vec<_>>::new();
    for node in &a.nodes {
        let n = &node.name;
        let k = node.rows.first().ok_or("empty rows")?.len();
        if n.starts_with('@')
            || n.is_empty()
            || n.len() > 128
            || width.contains_key(n)
            || !(1..=8).contains(&k)
            || node.parents.len() > 3
        {
            return Err("node identity or local table budget".into());
        }
        let expected = node.parents.iter().try_fold(1usize, |a, p| {
            width.get(p).map(|&x: &usize| a * x).ok_or("missing parent")
        })?;
        if node.rows.len() != expected
            || node.rows.iter().any(|r| {
                r.len() != k
                    || r.iter()
                        .any(|v| v.0.numer().bits() > 512 || v.0.denom().bits() > 512)
            })
        {
            return Err("local shape or coefficient budget".into());
        }
        let rows: Vec<Vec<_>> = node
            .rows
            .iter()
            .map(|r| r.iter().map(|q| q.0.clone()).collect())
            .collect();
        let out = Space::numbered(n, k)?;
        let parents: Vec<_> = node.parents.iter().map(String::as_str).collect();
        d = d.with(&out, &parents, &rows)?;
        let depth = parents.iter().map(|p| levels[*p] + 1).max().unwrap_or(0);
        levels.insert(n.clone(), depth);
        layers.entry(depth).or_default().push((out, parents, rows));
        width.insert(n.clone(), k);
        tiny = tiny.saturating_mul(k);
    }
    // Share one draw across every child. Emit a whole layer in one step.
    for layer in layers.into_values() {
        let mut names: Vec<_> = wires.iter().map(|w| (w.name(), w.name())).collect();
        for (_, parents, _) in &layer {
            for p in parents {
                names.push((format!("@{}", names.len()), p.to_string()));
            }
        }
        let picks = Expr::pick(
            &wires,
            &names
                .iter()
                .map(|(x, y)| (x.as_str(), y.as_str()))
                .collect::<Vec<_>>(),
        )?;
        let mut parts = vec![Expr::identity(&wires)?];
        let mut offset = wires.len();
        for (out, parents, rows) in layer {
            let inputs = &picks.to()[offset..offset + parents.len()];
            parts.push(Expr::table(inputs, std::slice::from_ref(&out), &rows)?);
            offset += parents.len();
            wires.push(out);
        }
        steps.push(picks);
        steps.push(Expr::beside(parts)?);
    }
    let obs: BTreeSet<_> = a.observed.iter().collect();
    if obs.len() != a.observed.len() || obs.iter().any(|n| !width.contains_key(*n)) {
        return Err("bad observation mapping".into());
    }
    let x = a.observed[0].as_str();
    let y = a.observed[1].as_str();
    let mut queries = vec![Question::about(&[x, y]), Question::about(&[y])];
    if let Some(h) = a.nodes.iter().find(|node| !obs.contains(&node.name)) {
        queries.push(Question::about(&[x, &h.name]));
    }
    Ok(Bundle {
        d,
        model: Model::Finite(Expr::then(steps)?),
        queries,
        width,
        tiny: tiny <= 32,
    })
}
// Joint certificate covers each evidence value. Check the normalized
// distributions against Diagram::given, which eliminates independently.
fn check(b: &Bundle, q: &Question, p: &Value) -> Res<Value> {
    if p["model"] != b.model.to_json()
        || p["question"] != json!(q)
        || !matches!(replay(p), Verdict::Accepted(_))
    {
        return Err("unbound or invalid certificate".into());
    }
    let Answer::Table { rows, .. } = serde_json::from_value(p["answer"].clone())? else {
        return Err("wrong type".into());
    };
    let out: Vec<_> = q.outputs.iter().map(String::as_str).collect();
    let expected = b.d.joint(&out)?;
    if rows.len() != 1 || rows[0].iter().map(|v| &v.0).ne(expected.at(0).iter()) {
        return Err("different joint".into());
    }
    if let [x, y] = out.as_slice() {
        let mut values = vec![];
        for (i, chunk) in expected.at(0).chunks_exact(b.width[*y]).enumerate() {
            let mass: Rational = chunk.iter().cloned().sum();
            let native = b.d.given(&[(x, &i.to_string())], &[y]);
            if mass == rat_zero() {
                if native.is_ok() {
                    return Err("undefined conditioning".into());
                }
                values.push(Value::Null);
            } else {
                let row = chunk.iter().map(|v| v / &mass).collect::<Vec<_>>();
                if native?.at(0) != row {
                    return Err("wrong posterior".into());
                }
                values.push(json!(row.into_iter().map(Q).collect::<Vec<_>>()));
            }
        }
        Ok(json!(values))
    } else {
        Ok(json!(rows))
    }
}
fn verify_all(raw: &Value, proof: &Value) -> Res<()> {
    let b = build(raw)?;
    let ps = proof["proofs"].as_array().ok_or("missing proofs")?;
    if proof["artifact"] != *raw || ps.len() != b.queries.len() {
        return Err("wrong model or proof count".into());
    }
    let answers = b
        .queries
        .iter()
        .zip(ps)
        .map(|(q, p)| check(&b, q, p))
        .collect::<Res<Vec<_>>>()?;
    if proof["conditionals"] != json!(answers) {
        return Err("changed conditional".into());
    }
    Ok(())
}
fn run(raw: &Value) -> Res<Value> {
    let b = build(raw)?;
    let Model::Finite(e) = &b.model else {
        unreachable!()
    };
    let lim = Limits {
        operations: 500_000,
        ..Limits::default()
    };
    let mut proofs = vec![];
    let mut answers = vec![];
    for q in &b.queries {
        let t = Instant::now();
        let (plan, ready) = finite::compile(e, q, &Rules::all(), &lim)?;
        let cold = t.elapsed().as_micros();
        let t = Instant::now();
        let mut counts = plan::Counts::default();
        let first = ready.run(&mut counts)?;
        let first_us = t.elapsed().as_micros();
        let t = Instant::now();
        for _ in 0..5 {
            assert_eq!(first, ready.run(&mut ())?);
        }
        let warm = t.elapsed().as_nanos() / 5;
        if b.tiny && lim.allow(&e.eager_cost()).is_ok() {
            assert_eq!(e.eager_answer(&e.eager(&lim)?, q)?, first);
        }
        let off = match prove(&b.model, q, &Rules::none(), &lim, &[]) {
            Ok(p) => {
                check(&b, q, &p)?;
                json!(p["plan"]["observed"])
            }
            Err(r) => json!({"refused":r.why}),
        };
        let proof = prove(&b.model, q, &Rules::all(), &lim, &[])?;
        let t = Instant::now();
        let checked = check(&b, q, &proof)?;
        let checked_us = t.elapsed().as_micros();
        eprintln!(
            "{}",
            json!({"outputs":q.outputs,"off":off,"compile_us":cold,"run_us":first_us,"warm_ns":warm,"replay_and_direct_us":checked_us,"unreduced":plan.no_rules,"estimate":plan.estimate,"observed":counts,"proof_bytes":serde_json::to_vec(&proof)?.len(),"answers":checked})
        );
        proofs.push(proof);
        answers.push(checked);
    }
    Ok(json!({"artifact":raw,"proofs":proofs,"conditionals":answers}))
}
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

#[cfg(test)]
mod tests {
    use super::*;
    fn twin() -> Value {
        json!({"selected":"shared","observed":["x0","x1"],"nodes":[
 {"name":"h","parents":[],"rows":[["1/2","1/2"]]},
 {"name":"x0","parents":["h"],"rows":[["3/4","1/4"],["1/4","3/4"]]},
 {"name":"x1","parents":["h"],"rows":[["3/4","1/4"],["1/4","3/4"]]}]})
    }
    #[test]
    fn bound() {
        let a = twin();
        let p = run(&a).unwrap();
        verify_all(&a, &p).unwrap();
        assert_eq!(p["conditionals"][0][0], json!(["5/8", "3/8"]));
        assert_eq!(p["conditionals"][2][0], json!(["3/4", "1/4"]));
        for path in ["/selected", "/observed/0", "/nodes/0/rows/0/0"] {
            let mut changed = a.clone();
            *changed.pointer_mut(path).unwrap() = json!("changed");
            assert!(verify_all(&changed, &p).is_err());
        }
        let mut changed = a.clone();
        changed["observed"] = json!(["x1", "x0"]);
        assert!(verify_all(&changed, &p).is_err());
        let mut copy = a["nodes"][0].clone();
        copy["name"] = json!("other");
        changed = a.clone();
        changed["nodes"].as_array_mut().unwrap().insert(1, copy);
        changed["nodes"][3]["parents"] = json!(["other"]);
        assert!(verify_all(&changed, &p).is_err());
        assert_eq!(
            run(&changed).unwrap()["conditionals"][0][0],
            json!(["1/2", "1/2"])
        );
        for path in [
            "/conditionals/0/0",
            "/proofs/0/question/outputs/0",
            "/proofs/0/answer/table/rows/0",
            "/proofs/0/plan/body",
        ] {
            let mut altered = p.clone();
            *altered.pointer_mut(path).unwrap() = json!(["1/2", "1/2"]);
            assert!(verify_all(&a, &altered).is_err());
        }
        let mut unsupported = a.clone();
        unsupported["nodes"][1]["rows"] = json!([["0", "1"], ["0", "1"]]);
        assert_eq!(
            run(&unsupported).unwrap()["conditionals"][0][0],
            Value::Null
        );
    }
    #[test]
    fn refuses_width() {
        let mut a = twin();
        a["nodes"][2]["parents"] = json!(["p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"]);
        assert!(build(&a).is_err());
        let b = build(&twin()).unwrap();
        let lim = Limits {
            entries: 1,
            ..Default::default()
        };
        assert_eq!(
            prove(&b.model, &b.queries[0], &Rules::all(), &lim, &[])
                .unwrap_err()
                .code,
            plan::Code::TooLarge
        );
    }
}
