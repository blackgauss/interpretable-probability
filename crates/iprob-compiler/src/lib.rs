//! Exact planning and replay for probability programs.
#![doc = include_str!("../README.md")]
pub mod category;
pub mod expr;
pub mod finite;
pub mod fixtures;
pub mod neural;
pub mod plan;
pub mod repeat;
pub mod verify;
use expr::Expr;
use iprob::{rat_zero, Diagram, Rational, Space};
use plan::{prove, Answer, Limits, Model, Question, Rules, Q};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};
use verify::{replay, Verdict};
pub type Res<T> = Result<T, Box<dyn std::error::Error>>;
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
    lower(raw, None)
}
fn lower(raw: &Value, custom: Option<&[&str]>) -> Res<Bundle> {
    guard(raw, 4 << 20)?;
    // Reject oversized decimal numerals before constructing BigInt values.
    let nodes = raw["nodes"].as_array().ok_or("missing nodes")?;
    if nodes.len() > 1536 {
        return Err("node budget".into());
    }
    if let Some(q) = custom {
        if q.is_empty() || q.len() > 16 || q.iter().any(|n| n.len() > 128) {
            return Err("output limits".into());
        }
    }
    for n in nodes {
        let rows = n["rows"].as_array().ok_or("rows")?;
        if rows.len() > 512 {
            return Err("local rows".into());
        }
        for row in rows {
            let items = row.as_array().ok_or("missing local row")?;
            if items.len() > 8
                || items
                    .iter()
                    .any(|v| v.as_str().is_none_or(|s| s.len() > 320))
            {
                return Err("local coefficient limit".into());
            }
        }
    }
    let a: Artifact = serde_json::from_value(raw.clone())?;
    if a.selected.is_empty() || a.nodes.len() > 1536 || (custom.is_none() && a.observed.len() < 2) {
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
        d.push(&out, &parents, &rows)?;
        let depth = parents.iter().map(|p| levels[*p] + 1).max().unwrap_or(0);
        levels.insert(n.clone(), depth);
        layers.entry(depth).or_default().push((out, parents, rows));
        width.insert(n.clone(), k);
        tiny = tiny.saturating_mul(k);
    }
    let obs: BTreeSet<_> = a.observed.iter().collect();
    if obs.len() != a.observed.len() || obs.iter().any(|n| !width.contains_key(*n)) {
        return Err("bad observation mapping".into());
    }
    let queries = if let Some(outputs) = custom {
        vec![Question::about(outputs)]
    } else {
        let x = a.observed[0].as_str();
        let y = a.observed[1].as_str();
        let mut queries = vec![Question::about(&[x, y]), Question::about(&[y])];
        if let Some(h) = a.nodes.iter().find(|node| !obs.contains(&node.name)) {
            queries.push(Question::about(&[x, &h.name]));
        }
        queries
    };
    let mut keep = BTreeSet::new();
    for q in &queries {
        let (w, p, o) = indices(&a, &q.outputs)?;
        let (_, active) = shape(&w, &p, &o, Budget::default())?;
        keep.extend(active.into_iter().map(|i| a.nodes[i].name.clone()));
    }
    if a.nodes.len() > 256 || custom.is_some() {
        for layer in layers.values_mut() {
            layer.retain(|(s, _, _)| keep.contains(&s.name()));
        }
        layers.retain(|_, layer| !layer.is_empty());
    }
    if layers.len() > 128 || layers.len() * layers.values().map(Vec::len).sum::<usize>() > 32768 {
        return Err("expression wire limit".into());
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
/// Check the three standard questions (two for fully observed models)
/// against an independently supplied artifact, without fitting or planning coefficients.
pub fn verify(raw: &Value, proof: &Value) -> Res<()> {
    guard(proof, 128 << 20)?;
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
/// Prove the first observed pair, second marginal and first hidden posterior.
/// A pair's answer contains all conditional rows. Impossible evidence gives JSON null.
pub fn certify(raw: &Value) -> Res<Value> {
    certificates(raw, false)
}
/// Research harness. Also compute the rules-off baseline and timings.
pub fn profile(raw: &Value) -> Res<Value> {
    certificates(raw, true)
}
fn certificates(raw: &Value, profile: bool) -> Res<Value> {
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
        if !profile {
            let proof = prove(&b.model, q, &Rules::all(), &lim, &[])?;
            answers.push(check(&b, q, &proof)?);
            proofs.push(proof);
            continue;
        }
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
    let record = json!({"artifact":raw,"proofs":proofs,"conditionals":answers});
    guard(&record, 128 << 20)?;
    Ok(record)
}
#[cfg(test)]
mod tests {
    #[test]
    fn wide_and_stale() {
        let mut packet = twin();
        for i in 2..1024 {
            let name = format!("x{i}");
            packet["nodes"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":name,"parents":["h"],"rows":[["3/4","1/4"],["1/4","3/4"]]}));
            packet["observed"].as_array_mut().unwrap().push(json!(name));
        }
        let cert = certify(&packet).unwrap();
        verify(&packet, &cert).unwrap();
        packet["nodes"][1000]["rows"][0] = json!(["1/2", "1/2"]);
        assert!(verify(&packet, &cert).is_err());
        packet["nodes"][1000]["rows"][0] = json!(["1/2", "3/4"]);
        assert!(certify(&packet).is_err());
    }
    #[test]
    fn cached() {
        let m = twin();
        let mut cache = Cache::default();
        let b = Budget::default();
        let small = Budget { entries: 1, ..b };
        let p = [vec![], vec![0], vec![0]];
        for _ in 0..2 {
            cache.estimate(&[2; 3], &p, &[1, 2], b).unwrap();
        }
        assert_eq!(cache.shape_hits, 1);
        assert!(cache.estimate(&[2; 3], &p, &[1, 2], small).is_err());
        assert!(cache.estimate(&[2; 3], &p, &[1, 1], b).is_err());
        assert!(cache
            .estimate(&[2; 3], &[vec![1], vec![0], vec![0]], &[1, 2], b)
            .is_err());
        let q = ["x0", "x1"];
        let a = cache.bind(&m, &q, b).unwrap().proof().unwrap();
        verify_query(&m, &q, b, &a).unwrap();
        let claim = EvidenceClaim {
            index: 0,
            distribution: &a["answers"][0],
        };
        verify_at(&m, ["x0", "x1"], b, &a, &claim).unwrap();
        let changed = EvidenceClaim { index: 1, ..claim };
        assert!(verify_at(&m, ["x0", "x1"], b, &a, &changed).is_err());
        let observed = cache.bind(&m, &q, b).unwrap().run().unwrap().0;
        assert_eq!(cache.plan_hits, 1);
        let mut other = m.clone();
        other["nodes"][0]["rows"][0] = json!(["3/4", "1/4"]);
        assert_ne!(
            observed,
            cache.bind(&other, &q, b).unwrap().run().unwrap().0
        );
        assert!(verify_query(&other, &q, b, &a).is_err());
        assert!(verify_query(&m, &["x1", "x0"], b, &a).is_err());
        assert!(verify_query(&m, &q, small, &a).is_err());
        assert!(cache.bind(&m, &q, small).is_err());
        other["nodes"][0]["rows"][0] = json!(["1/3", "1/3", "1/3"]);
        assert!(cache.bind(&other, &q, b).is_err());
        assert_eq!(cache.plan_hits, 1);
    }
    #[test]
    fn width_cost() {
        // Pair children form a clique over their four parents.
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
        let narrow = vec![
            vec![],
            vec![],
            vec![],
            vec![],
            vec![0, 1],
            vec![0, 1],
            vec![0, 1],
            vec![2, 3],
            vec![2, 3],
            vec![2, 3],
        ];
        let o = (4..10).collect::<Vec<_>>();
        let default = Budget::default();
        let a = estimate(&[2; 10], &p, &o, default).unwrap();
        let b = estimate(&[2; 10], &narrow, &o, default).unwrap();
        assert!(a.operations > b.operations);
        let limit = Budget {
            operations: b.operations,
            ..default
        };
        assert!(estimate(&[2; 10], &p, &o, limit).is_err());
        assert!(estimate(&[2; 10], &narrow, &o, limit).is_ok());
        assert!(estimate(&[2; 10], &p, &[4], limit).is_ok());
    }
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
        let p = certify(&a).unwrap();
        verify(&a, &p).unwrap();
        assert_eq!(p["conditionals"][0][0], json!(["5/8", "3/8"]));
        assert_eq!(p["conditionals"][2][0], json!(["3/4", "1/4"]));
        for path in ["/selected", "/observed/0", "/nodes/0/rows/0/0"] {
            let mut changed = a.clone();
            *changed.pointer_mut(path).unwrap() = json!("changed");
            assert!(verify(&changed, &p).is_err());
        }
        let mut changed = a.clone();
        changed["observed"] = json!(["x1", "x0"]);
        assert!(verify(&changed, &p).is_err());
        let mut copy = a["nodes"][0].clone();
        copy["name"] = json!("other");
        changed = a.clone();
        changed["nodes"].as_array_mut().unwrap().insert(1, copy);
        changed["nodes"][3]["parents"] = json!(["other"]);
        assert!(verify(&changed, &p).is_err());
        assert_eq!(
            certify(&changed).unwrap()["conditionals"][0][0],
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
            assert!(verify(&a, &altered).is_err());
        }
        let mut unsupported = a.clone();
        unsupported["nodes"][1]["rows"] = json!([["0", "1"], ["0", "1"]]);
        assert_eq!(
            certify(&unsupported).unwrap()["conditionals"][0][0],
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

/// Enforce the replay size limit after adding application-specific claims.
pub fn check_record_size(record: &Value) -> Res<()> {
    guard(record, 128 << 20)
}

fn guard(raw: &Value, cap: usize) -> Res<()> {
    struct Quota(usize);
    impl std::io::Write for Quota {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_sub(data.len())
                .ok_or_else(|| std::io::Error::other("serialization budget"))?;
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Quota(cap), raw)?;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, Deserialize)]
pub struct Budget {
    pub entries: usize,
    pub operations: usize,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            entries: 1_000_000,
            operations: 500_000,
        }
    }
}
impl Budget {
    fn limits(self) -> Limits {
        Limits {
            entries: self.entries.min(1_000_000),
            operations: self.operations.min(500_000),
            ..Limits::default()
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Shape {
    pub live: usize,
    pub peak: usize,
    pub operations: usize,
}
type Graph = (Vec<usize>, Vec<Vec<usize>>, Vec<usize>);
fn indices(a: &Artifact, outputs: &[String]) -> Res<Graph> {
    let names: BTreeMap<_, _> = a
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (&n.name, i))
        .collect();
    let ix = |xs: &[String]| {
        xs.iter()
            .map(|x| names.get(x).copied().ok_or("unknown name".into()))
            .collect::<Res<Vec<_>>>()
    };
    Ok((
        a.nodes.iter().map(|n| n.rows[0].len()).collect(),
        a.nodes.iter().map(|n| ix(&n.parents)).collect::<Res<_>>()?,
        ix(outputs)?,
    ))
}
/// Plan elimination over the query's ancestors before learning parameters.
/// Operations measure factor cell visits, not coefficient-dependent arithmetic.
pub fn estimate(
    widths: &[usize],
    parents: &[Vec<usize>],
    outputs: &[usize],
    budget: Budget,
) -> Res<Shape> {
    Ok(shape(widths, parents, outputs, budget)?.0)
}
/// Return the same preflight as [estimate], plus topological node indices
/// required by the question. The caller must still validate every local law.
pub fn estimate_scope(
    widths: &[usize],
    parents: &[Vec<usize>],
    outputs: &[usize],
    budget: Budget,
) -> Res<(Shape, BTreeSet<usize>)> {
    shape(widths, parents, outputs, budget)
}

fn shape(
    w: &[usize],
    p: &[Vec<usize>],
    outputs: &[usize],
    budget: Budget,
) -> Res<(Shape, BTreeSet<usize>)> {
    let lim = budget.limits();
    if w.len() != p.len()
        || w.len() > 1536
        || outputs.is_empty()
        || outputs.len() > 16
        || outputs.iter().any(|&i| i >= w.len())
    {
        return Err("shape limits".into());
    }
    let mut live: BTreeSet<_> = outputs.iter().copied().collect();
    if live.len() != outputs.len() {
        return Err("duplicate output".into());
    }
    let mut near = finite::Near::new();
    let mut operations = 0usize;
    let mut peak = 1usize;
    for i in (0..w.len()).rev() {
        if !(1..=8).contains(&w[i])
            || p[i].len() > 3
            || p[i].iter().any(|&u| u >= i)
            || p[i].iter().collect::<BTreeSet<_>>().len() != p[i].len()
        {
            return Err("unsupported local shape or order".into());
        }
        if live.contains(&i) {
            live.extend(&p[i]);
            let mut scope = p[i].clone();
            scope.push(i);
            let cells = scope.iter().map(|&j| w[j]).product::<usize>();
            peak = peak.max(cells);
            operations = operations.saturating_add(cells);
            for &u in &scope {
                near.entry(u)
                    .or_default()
                    .extend(scope.iter().copied().filter(|&v| v != u));
            }
        }
    }
    let hidden = live
        .iter()
        .copied()
        .filter(|u| !outputs.contains(u))
        .collect::<Vec<_>>();
    if peak > lim.entries {
        return Err("local table limit".into());
    }
    let answer = outputs.iter().fold(1usize, |s, &u| s.saturating_mul(w[u]));
    if answer > lim.entries {
        return Err("output table limit".into());
    }
    let order = finite::order(&near, &hidden, peak, |u| w[u], &lim)?;
    peak = peak.max(answer);
    for u in order {
        let around = near.remove(&u).ok_or("missing wire")?;
        let n = around.iter().fold(1usize, |s, &v| s.saturating_mul(w[v]));
        peak = peak.max(n);
        operations = operations.saturating_add(n.saturating_mul(w[u]));
        for &v in &around {
            let set = near.get_mut(&v).ok_or("missing neighbor")?;
            set.remove(&u);
            set.extend(around.iter().copied().filter(|&j| j != v));
        }
    }
    if peak > lim.entries || operations > lim.operations {
        return Err("shape exceeds budget".into());
    }
    Ok((
        Shape {
            live: live.len(),
            peak,
            operations,
        },
        live,
    ))
}

impl From<iprob_symmetry::Error> for plan::Refusal {
    fn from(why: iprob_symmetry::Error) -> Self {
        Self {
            code: plan::Code::Malformed,
            why: why.to_string(),
        }
    }
}

/// Executable bound to the exact supplied model, output ordering and limits.
pub struct Bound {
    model: Value,
    bundle: Bundle,
    budget: Budget,
    plan: plan::Plan,
    ready: finite::Ready,
}

/// Bind a single question. For a conditional, specify evidence first, target last.
pub fn compile(raw: &Value, outputs: &[&str], budget: Budget) -> Res<Bound> {
    let bundle = lower(raw, Some(outputs))?;
    let Model::Finite(expr) = &bundle.model else {
        unreachable!()
    };
    let (plan, ready) = finite::compile(expr, &bundle.queries[0], &Rules::all(), &budget.limits())?;
    Ok(Bound {
        model: raw.clone(),
        bundle,
        budget,
        plan,
        ready,
    })
}

impl Bound {
    /// Shape and arithmetic estimates for this bound plan.
    pub fn metrics(&self) -> &plan::Estimate {
        &self.plan.estimate
    }
    /// Execute the joint without using a cached answer.
    pub fn run(&self) -> Res<(Answer, plan::Counts)> {
        let mut meter = plan::Counts::default();
        Ok((self.ready.run(&mut meter)?, meter))
    }
    /// Certify the joint once. Its two-axis form also proves every conditional row.
    pub fn proof(&self) -> Res<Value> {
        let b = &self.bundle;
        let q = &b.queries[0];
        let proof = prove(&b.model, q, &Rules::all(), &self.budget.limits(), &[])?;
        let answer = check(b, q, &proof)?;
        let v = json!({"artifact":self.model,"budget":self.budget,"proof":proof,"answers":answer});
        guard(&v, 128 << 20)?;
        Ok(v)
    }
}

/// Replay using externally supplied model, outputs and budget.
pub fn verify_query(raw: &Value, outputs: &[&str], budget: Budget, record: &Value) -> Res<()> {
    guard(record, 128 << 20)?;
    if record["artifact"] != *raw || record["budget"] != json!(budget) {
        return Err("changed artifact or budget".into());
    }
    let b = lower(raw, Some(outputs))?;
    let proof = &record["proof"];
    let est: plan::Estimate = serde_json::from_value(proof["plan"]["estimate"].clone())?;
    budget.limits().allow(&est)?;
    if record["answers"] != check(&b, &b.queries[0], proof)? {
        return Err("changed answer".into());
    }
    Ok(())
}

/// Single-slot cache. Query shape is reusable across coefficient changes.
/// The executable has the full model and budget as key. Evidence indexes the
/// joint's conditional rows and is never baked into the plan.
#[derive(Default)]
pub struct Cache {
    shape: Option<(Graph, Budget, Shape)>,
    bound: Option<Bound>,
    pub shape_hits: usize,
    pub plan_hits: usize,
}
impl Cache {
    pub fn estimate(
        &mut self,
        w: &[usize],
        p: &[Vec<usize>],
        o: &[usize],
        budget: Budget,
    ) -> Res<Shape> {
        if let Some(((ww, pp, oo), bb, s)) = &self.shape {
            if (*bb == budget) && ww == w && pp == p && oo == o {
                self.shape_hits += 1;
                return Ok(s.clone());
            }
        }
        let s = estimate(w, p, o, budget)?;
        self.shape = Some(((w.to_vec(), p.to_vec(), o.to_vec()), budget, s.clone()));
        Ok(s)
    }
    pub fn bind(&mut self, raw: &Value, outputs: &[&str], budget: Budget) -> Res<&Bound> {
        if self.bound.as_ref().is_some_and(|b| {
            b.budget == budget && b.model == *raw && b.bundle.queries[0].outputs == outputs
        }) {
            self.plan_hits += 1;
        } else {
            self.bound = Some(compile(raw, outputs, budget)?);
        }
        Ok(self.bound.as_ref().unwrap())
    }
}

/// Expected conditioning value and distribution supplied independently of the certificate.
pub struct EvidenceClaim<'a> {
    pub index: usize,
    pub distribution: &'a Value,
}

/// Replay the joint proof and check a specific row of the exact conditional law.
pub fn verify_at(
    raw: &Value,
    outputs: [&str; 2],
    budget: Budget,
    record: &Value,
    claim: &EvidenceClaim<'_>,
) -> Res<()> {
    verify_query(raw, &outputs, budget, record)?;
    if record["answers"].get(claim.index) != Some(claim.distribution) {
        return Err("unexpected conditional for evidence".into());
    }
    Ok(())
}
