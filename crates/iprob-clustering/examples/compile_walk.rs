//! Full conditional distribution over destinations for every starting point.
//! Build iprob's compile_representations example before running this example.
use iprob::{rat_int as r, Information, Rational, Space};
use iprob_clustering::geometry::build;
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command, time::Instant};

fn wire(step: usize, n: usize) -> Value {
    json!({"name":format!("x{step}"),"labels":(0..n).map(|i|i.to_string()).collect::<Vec<_>>()})
}

// Each step follows an edge or stays. Every allowed move has equal mass.
fn query(walk: &[Vec<usize>], q: &Information, steps: usize) -> Value {
    let n = walk.len();
    let moves: Vec<_> = walk
        .iter()
        .map(|adj| {
            (0..n)
                .map(|j| {
                    if adj.contains(&j) {
                        format!("1/{}", adj.len())
                    } else {
                        "0".into()
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut tables = vec![];
    for t in 0..steps {
        tables.push(json!({"table":{"from":[wire(t,n)],"to":[wire(t+1,n)],"rows":moves}}));
    }
    let observe: Vec<_> = q
        .group()
        .iter()
        .map(|&g| {
            (0..q.groups())
                .map(|h| if g == h { "1" } else { "0" })
                .collect::<Vec<_>>()
        })
        .collect();
    tables.push(
        json!({"table":{"from":[wire(steps,n)],"to":[wire(steps+1,q.groups())],"rows":observe}}),
    );
    json!({"expr":{"then":tables},"question":{"outputs":[format!("x{}",steps+1)],"domain":"all"}})
}

// Independent path expansion, deliberately limited to tiny fixtures.
fn enumerate(
    walk: &[Vec<usize>],
    q: &Information,
    i: usize,
    t: usize,
    mass: Rational,
    out: &mut [Rational],
) {
    if t == 0 {
        out[q.group()[i]] += mass;
        return;
    }
    let p = mass / r(walk[i].len() as i64);
    for &j in &walk[i] {
        enumerate(walk, q, j, t - 1, p.clone(), out)
    }
}

fn check(root: &Path, name: &str, walk: &[Vec<usize>], q: &Information, steps: usize) {
    let compiler = std::env::var("IPROB_COMPILER")
        .unwrap_or_else(|_| "target/debug/examples/compile_representations".to_string());
    let file = root.join("input.json");
    fs::write(&file, query(walk, q, steps).to_string()).unwrap();
    let expected: Vec<_> = (0..walk.len())
        .map(|i| {
            let mut row = vec![r(0); q.groups()];
            enumerate(walk, q, i, steps, r(1), &mut row);
            row.iter().map(ToString::to_string).collect::<Vec<_>>()
        })
        .collect();
    for mode in ["off", "on"] {
        let t = Instant::now();
        let result = Command::new(&compiler)
            .arg("expression")
            .arg(&file)
            .arg(mode)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let record: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(record["answer"]["table"]["rows"], json!(expected));
        let proof = record["proof"].as_str().unwrap();
        let cert = root.join("proof");
        let replay = || {
            Command::new(&compiler)
                .arg("replay")
                .arg(&cert)
                .output()
                .unwrap()
                .status
                .success()
        };
        fs::write(&cert, proof).unwrap();
        assert!(replay());
        let mut lines: Vec<Value> = proof
            .lines()
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let mut widths = vec![walk.len(); steps + 1];
        widths.push(q.groups());
        if mode == "on" {
            let maps = &lines.iter().find(|v| v.get("maps").is_some()).unwrap()["maps"];
            let ids = &lines.iter().find(|v| v.get("how").is_some()).unwrap()["how"]["maps"]["of"];
            widths = ids
                .as_array()
                .unwrap()
                .iter()
                .map(|id| {
                    let m = maps[id.as_u64().unwrap() as usize].as_array().unwrap();
                    1 + m
                        .iter()
                        .map(|x| x.as_u64().unwrap() as usize)
                        .max()
                        .unwrap()
                })
                .collect();
            if name == "near" {
                assert_eq!(widths[1..=steps], vec![2; steps])
            }
            let last = lines.last_mut().unwrap();
            let row = last["answer"]["table"]["rows"][0].as_array_mut().unwrap();
            if let Some(j) = row.iter().position(|v| v != &row[0]) {
                row.swap(0, j);
            } else {
                row[0] = json!("2");
            }
            fs::write(
                &cert,
                lines.iter().map(|l| format!("{l}\n")).collect::<String>(),
            )
            .unwrap();
            assert!(!replay());
        }
        let cells: usize = widths.windows(2).map(|p| p[0] * p[1]).sum();
        println!(
            "{name} steps={steps} {mode} widths={widths:?} cells={cells} bytes={} ms={ms:.2}",
            proof.len()
        );
    }
}

fn main() {
    let root = std::env::temp_dir().join(format!("iprob-walk-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    // Three nearest neighbors within each square, fourth across the gap.
    let x: Vec<_> = (0..8)
        .map(|i| vec![(i % 2) as f64, (i / 2 % 2) as f64, 5. * (i / 4) as f64])
        .collect();
    let graph = build(&x, 4, 1000).unwrap();
    let s = Space::numbered("point", x.len()).unwrap();
    let mut q = Information::everything(&s);
    let mut walk: Vec<_> = (0..8).map(|i| vec![i]).collect();
    for e in graph.edges {
        walk[e.a].push(e.b);
        walk[e.b].push(e.a);
        if e.rank <= 3 {
            let edge = Information::by(&s, |i| if i == e.b { e.a } else { i });
            q = q.shared(&edge).unwrap();
        }
    }
    assert_eq!(q.groups(), 2);
    let fit = iprob_clustering::Cluster::fit(
        x,
        None,
        iprob_clustering::Config {
            k: 3,
            ..Default::default()
        },
    )
    .unwrap();
    check(&root, "fitted", &walk, &fit.information(&s).unwrap(), 3);
    for t in [1, 3, 5] {
        check(&root, "near", &walk, &q, t)
    }
    check(&root, "trivial", &walk, &Information::nothing(&s), 3);
    check(&root, "points", &walk, &Information::everything(&s), 3);
    walk[0].retain(|&j| j != 4);
    walk[4].retain(|&j| j != 0);
    check(&root, "broken", &walk, &q, 3);
    fs::remove_dir_all(root).unwrap();
}
