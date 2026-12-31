//! Certify exact decision inputs for learned observations. See docs/evaluation/compiler.md.
use iprob::{rat_int as r, Information, Rational as Q, Space};
use iprob_clustering::{Cluster, Config};
use iprob_learning::{evaluation, Config as Learn, Model, Task};
use serde_json::{json, Value};
use std::{fs, hint::black_box, path::Path, process::Command, time::Instant};

struct Problem<'a> {
    observation: Information<'a>,
    laws: Vec<Vec<Q>>,
    masses: Vec<Q>,
    source: Value,
}
fn strings(xs: &[Q]) -> Vec<String> {
    xs.iter().map(ToString::to_string).collect()
}
fn wire(name: &str, n: usize) -> Value {
    json!({"name":name,"labels":(0..n).map(|i|i.to_string()).collect::<Vec<_>>()})
}
impl Problem<'_> {
    // All three queries use the same program. Only the requested outputs change.
    fn expression(&self, ask: usize, limit: usize) -> Option<Value> {
        let g = self.observation.groups();
        let n = self.laws.len();
        let width = n.checked_mul(g)?.checked_mul(2)?;
        if width.checked_mul(n)?.checked_add(n)? > limit {
            return None;
        }
        let ids = wire("start", n);
        let outputs = [wire("group", g), wire("class", 2), wire("id", n)];
        let table: Vec<_> = self
            .laws
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut row = vec!["0".to_string(); width];
                for k in 0..2 {
                    row[(self.observation.group()[i] * 2 + k) * n + i] = p[k].to_string()
                }
                row
            })
            .collect();
        let names = &["group", "class", "id"][..ask];
        Some(
            json!({"expr":{"then":[{"table":{"from":[],"to":[ids],"rows":[strings(&self.masses)]}},{"table":{"from":[ids],"to":outputs,"rows":table}}]},"question":{"outputs":names,"domain":"all"}}),
        )
    }
    fn direct(&self, ask: usize) -> Vec<Q> {
        let mut v = vec![r(0); self.observation.groups() * [0, 1, 2, 2 * self.laws.len()][ask]];
        for (i, (&g, m)) in self
            .observation
            .group()
            .iter()
            .zip(&self.masses)
            .enumerate()
        {
            if ask == 1 {
                v[g] += m;
                continue;
            }
            for j in 0..2 {
                let k = if ask == 2 {
                    2 * g + j
                } else {
                    (2 * g + j) * self.laws.len() + i
                };
                v[k] += m * &self.laws[i][j]
            }
        }
        v
    }
    fn report(&self) -> Value {
        let u = [vec![r(1), r(0)], vec![r(0), r(1)]];
        let d =
            evaluation::evaluate(&self.observation, &self.laws, Some(&self.masses), &u).unwrap();
        let joint = self.direct(2);
        let mut totals = [r(0), r(0)];
        let mut value = r(0);
        let explanation = d.explanation();
        for (i, row) in joint.chunks(2).enumerate() {
            let best = row.iter().max().unwrap();
            value += best;
            let mass = &row[0] + &row[1];
            if mass > r(0) {
                assert_eq!(
                    explanation["groups"][i]["law"],
                    json!(strings(&[&row[0] / &mass, &row[1] / &mass]))
                );
                let actions: Vec<_> = (0..2).filter(|&k| &row[k] == best).collect();
                assert_eq!(explanation["groups"][i]["optimal_actions"], json!(actions));
            }
            for j in 0..2 {
                totals[j] += &row[j]
            }
        }
        assert_eq!(&value - totals.iter().max().unwrap(), d.gain);
        explanation
    }
}
fn compiler() -> Command {
    Command::new(
        std::env::var("IPROB_COMPILER")
            .unwrap_or_else(|_| "target/release/examples/compile_representations".into()),
    )
}
fn replay(dir: &Path, expr: &Value, proof: &str) -> bool {
    let input = dir.join("request.json");
    let cert = dir.join("proof");
    fs::write(&input, expr.to_string()).unwrap();
    fs::write(&cert, proof).unwrap();
    compiler()
        .arg("bound")
        .arg(input)
        .arg(cert)
        .output()
        .unwrap()
        .status
        .success()
}
fn bound(p: &Problem, ask: usize, dir: &Path, packet: &Value) -> bool {
    let Some(input) = p.expression(ask, 4096) else {
        return false;
    };
    let Some(text) = packet["proof"].as_str() else {
        return false;
    };
    if packet["source"] != p.source
        || packet["request"] != input
        || packet["decision"] != p.report()
    {
        return false;
    }
    // Check exported transitions row by row. Even a zero-mass row must
    // point to its exact prediction, identity and fitted group.
    let n = p.laws.len();
    let tables = &input["expr"]["then"];
    for i in 0..n {
        if tables[0]["table"]["rows"][0][i] != p.masses[i].to_string() {
            return false;
        }
        for (j, v) in tables[1]["table"]["rows"][i]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let expected = if j % n == i && j / n / 2 == p.observation.group()[i] {
                p.laws[i][(j / n) % 2].to_string()
            } else {
                String::from("0")
            };
            if *v != expected {
                return false;
            }
        }
    }
    if !replay(dir, &input, text) {
        return false;
    }
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    last["answer"] == packet["answer"]
        && last["answer"]["table"]["rows"] == json!([strings(&p.direct(ask))])
}
fn check(dir: &Path, p: &Problem, ask: usize, name: &str, mode: &str) -> Value {
    let request = p.expression(ask, 4096).unwrap();
    let input = dir.join("request.json");
    fs::write(&input, request.to_string()).unwrap();
    let started = Instant::now();
    let result = compiler()
        .arg("profile")
        .arg(input)
        .arg(mode)
        .output()
        .unwrap();
    let wall = started.elapsed().as_nanos() as u64;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let record: Value = serde_json::from_slice(&result.stdout).unwrap();
    let proof = record["proof"].as_str().unwrap();
    let packet = json!({"request":request,"source":p.source,"decision":p.report(),"proof":proof,"answer":record["answer"]});
    assert!(bound(p, ask, dir, &packet));
    if let Ok(out) = std::env::var("IPROB_PACKETS") {
        let path = Path::new(&out).join(format!("{name}-{ask}-{mode}.json"));
        if !path.exists() {
            use std::io::Write;
            fs::File::create_new(&path)
                .unwrap()
                .write_all(packet.to_string().as_bytes())
                .unwrap();
        }
        let saved: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        assert!(
            bound(p, ask, dir, &saved),
            "stale or malformed saved evidence"
        );
    }
    let n = p.laws.len();
    let mut widths = vec![n, p.observation.groups(), 2, n];
    if mode == "on" {
        let mut lines: Vec<Value> = proof
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let ids = &lines.iter().find(|x| x.get("how").is_some()).unwrap()["how"]["maps"]["of"];
        let maps = &lines.iter().find(|x| x.get("maps").is_some()).unwrap()["maps"];
        widths = ids
            .as_array()
            .unwrap()
            .iter()
            .map(|i| {
                1 + maps[i.as_u64().unwrap() as usize]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .max()
                    .unwrap()
            })
            .collect();
        assert_eq!(widths[0], [0, p.observation.groups(), 3, n][ask]);
        let mut bad = packet.clone();
        bad["source"]["rows"].as_array_mut().unwrap().swap(1, 2);
        assert!(!bound(p, ask, dir, &bad));
        bad = packet.clone();
        bad["source"]["model"] = json!(null);
        assert!(!bound(p, ask, dir, &bad));
        let mut stale = request.clone();
        stale["question"]["outputs"] = if ask == 1 {
            json!(["group", "class"])
        } else {
            json!(["group"])
        };
        assert!(!replay(dir, &stale, proof));
        let mut changed = request.clone();
        changed["expr"]["then"][1]["table"]["rows"]
            .as_array_mut()
            .unwrap()
            .swap(0, n - 1);
        assert!(!replay(dir, &changed, proof));
        let mut mass = request.clone();
        mass["expr"]["then"][0]["table"]["rows"][0]
            .as_array_mut()
            .unwrap()
            .swap(0, 1);
        assert!(!replay(dir, &mass, proof));
        assert!(!replay(dir, &request, &proof[..proof.len() / 2]));
        let encode = |v: &[Value]| v.iter().map(|l| format!("{l}\n")).collect::<String>();
        let mut wrong = lines.clone();
        wrong.last_mut().unwrap()["answer"]["table"]["rows"][0]
            .as_array_mut()
            .unwrap()
            .reverse();
        assert!(!replay(dir, &request, &encode(&wrong)));
        lines.iter_mut().find(|x| x.get("maps").is_some()).unwrap()["maps"][0][0] = json!(100);
        assert!(!replay(dir, &request, &encode(&lines)));
    }
    let start = Instant::now();
    for _ in 0..100 {
        black_box(p.direct(black_box(ask)));
    }
    let elapsed = start.elapsed().as_nanos() as u64;
    // A fairer specialized baseline for repeated evaluation with the same
    // transitions and potentially different priors. Keep only distinct rows.
    let space = p.observation.space();
    let reduced = Information::by(space, |i| {
        (
            p.observation.group()[i],
            (ask >= 2).then(|| p.laws[i].clone()),
            (ask == 3).then_some(i),
        )
    });
    let representatives: Vec<_> = (0..reduced.groups())
        .map(|g| reduced.group().iter().position(|&k| k == g).unwrap())
        .collect();
    let expected = p.direct(ask);
    let start = Instant::now();
    for _ in 0..100 {
        let mut masses = vec![r(0); reduced.groups()];
        for (&g, m) in reduced.group().iter().zip(black_box(&p.masses)) {
            masses[g] += m
        }
        let mut out = vec![r(0); expected.len()];
        for (m, &i) in masses.iter().zip(&representatives) {
            let g = p.observation.group()[i];
            match ask {
                1 => out[g] += m,
                2 => {
                    for j in 0..2 {
                        out[2 * g + j] += m * &p.laws[i][j]
                    }
                }
                _ => {
                    for j in 0..2 {
                        out[(2 * g + j) * n + i] += m * &p.laws[i][j]
                    }
                }
            }
        }
        assert_eq!(out, expected);
    }
    let specialized = start.elapsed().as_nanos() as u64;
    json!({"fixture":name,"outputs":ask,"mode":mode,"cells":widths[0]+widths.iter().product::<usize>(),"widths":widths,"wall_ns":wall,"direct100_ns":elapsed,"specialized100_ns":specialized,"reuse100_ns":record["repeat_ns"],"bytes":proof.len(),"stages":record["stages"],"decision":packet["decision"]})
}
fn main() {
    let dir = std::env::temp_dir().join(format!("iprob-evaluation-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let rows: Vec<_> = (0..12).map(|i| vec![r(i % 6 + 100 * (i / 6))]).collect();
    let train: Vec<_> = [0, 5, 100]
        .into_iter()
        .flat_map(|x| vec![vec![r(x)]; 6])
        .collect();
    let labels: Vec<_> = [1, 2, 5]
        .into_iter()
        .flat_map(|k| (0..6).map(move |i| r(i64::from(i < k))))
        .collect();
    let model = Model::fit(
        vec!["x".into()],
        &train,
        &labels,
        None,
        Task::Classification(2),
        Learn {
            max_depth: 2,
            ..Learn::default()
        },
    )
    .unwrap();
    let fit = Cluster::fit(
        rows.iter().map(|x| vec![iprob::rat_f64(&x[0])]).collect(),
        None,
        Config {
            k: 3,
            ..Config::default()
        },
    )
    .unwrap();
    let space = Space::numbered("case", 12).unwrap();
    let cluster = fit.information(&space).unwrap();
    let leaves = model.information(&space, &rows).unwrap();
    let laws: Vec<_> = rows.iter().map(|x| model.predict(x).unwrap()).collect();
    assert_eq!(cluster.groups(), 2);
    assert_eq!(leaves.groups(), 3);
    let law = Information::by(&space, |i| laws[i].clone());
    let actions = Information::by(&space, |i| laws[i][1] > laws[i][0]);
    assert!(cluster.tells(&actions).unwrap() && !cluster.tells(&law).unwrap());
    assert!(leaves.tells(&law).unwrap());
    assert_eq!(
        cluster,
        Information::by(&space, |i| 10 - cluster.group()[i])
    );
    // The same predictive laws support different optimal observations.
    let masses: Vec<_> = (0..12).map(|i| r(i) / r(66)).collect();
    let choose = |cost| {
        iprob_learning::representation::decide(
            &space,
            &[("cluster", &cluster), ("tree", &leaves)],
            &laws,
            Some(&masses),
            &[vec![r(1), r(0)], vec![r(0), r(cost)]],
            1024,
        )
        .unwrap()
    };
    let accuracy = choose(1);
    let asymmetric = choose(3);
    assert_eq!(accuracy["selected"], "cluster");
    assert_eq!(asymmetric["selected"], "tree");
    if let Some(path) = std::env::var_os("IPROB_DECISIONS") {
        fs::write(
            path,
            serde_json::to_vec_pretty(&json!([accuracy, asymmetric])).unwrap(),
        )
        .unwrap();
    }
    for (name, observation) in [("cluster", cluster), ("tree", leaves)] {
        let source = json!({"model":model.to_value(),"cluster":serde_json::from_slice::<Value>(&fit.save().unwrap()).unwrap(),"observation":name,"rows":rows.iter().map(|row|strings(row)).collect::<Vec<_>>(),"groups":observation.group()});
        let p = Problem {
            observation,
            laws: laws.clone(),
            masses: (0..12).map(|i| r(i) / r(66)).collect(),
            source,
        };
        let fallback = match p.expression(2, 10) {
            Some(_) => panic!("budget"),
            None => json!({"status":"direct only","answer":strings(&p.direct(2))}),
        };
        assert!(fallback.get("proof").is_none());
        println!("{fallback}");
        for ask in 1..=3 {
            for mode in ["off", "on"] {
                println!("{}", check(&dir, &p, ask, name, mode));
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
