use iprob_structure::*;
use serde_json::{json, Value};
use std::{collections::BTreeSet, fs, io::Read, time::Instant};
fn read(path: &str) -> Result<Data, String> {
    let mut s = String::new();
    fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(4_000_001)
        .read_to_string(&mut s)
        .map_err(|e| e.to_string())?;
    if s.len() > 4_000_000 {
        return Err("input exceeds 4MB".into());
    }
    let mut ids = vec![];
    let mut rows: Rows = vec![];
    for line in s.lines() {
        let mut a = line.split_whitespace();
        ids.push(
            a.next()
                .ok_or("empty line")?
                .parse()
                .map_err(|_| "bad source")?,
        );
        let x = a
            .take(129)
            .map(|b| match b {
                "1" => Ok(1),
                "0" => Ok(0),
                _ => Err("expected complete binary observations"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !(3..=128).contains(&x.len())
            || rows.first().is_some_and(|r| r.len() != x.len())
            || rows.len() >= 10000
        {
            return Err("row or width limit, or inconsistent width".into());
        }
        rows.push(x);
    }
    if rows.is_empty() {
        return Err("empty data".into());
    }
    Ok(Data { ids, rows })
}
fn output(path: &str, name: &str, value: &Value) {
    fs::write(
        format!("{path}/{name}.json"),
        serde_json::to_vec_pretty(value).unwrap(),
    )
    .unwrap()
}
mod checks;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 4 && args[3] == "--diagnose" {
        return checks::oracle(&args[1], args[2].parse().unwrap());
    }
    assert!(args.len() == 3, "factors DIRECTORY SEED [--diagnose]");
    let dir = &args[1];
    let seed = args[2].parse::<u64>().unwrap();
    let t = Instant::now();
    let train = read(&format!("{dir}/train.txt")).unwrap();
    let val = read(&format!("{dir}/val.txt")).unwrap();
    let d = train.rows[0].len();
    assert_eq!(val.rows[0].len(), d);
    let mut used: BTreeSet<_> = train.ids.iter().copied().collect();
    assert!(
        used.len() >= 2
            && val.ids.iter().all(|v| !used.contains(v))
            && val.ids.iter().collect::<BTreeSet<_>>().len() >= 2
    );
    used.extend(&val.ids);
    let specs = proposals(&train.rows, seed);
    let (r, _) = moments(&train.rows);
    let residuals: Mat = (0..d)
        .map(|i| {
            (0..d)
                .map(|j| if i == j { 0. } else { residual(&r, i, j) })
                .collect()
        })
        .collect();
    let search = t.elapsed();
    let f: Vec<_> = specs
        .into_iter()
        .map(|sp| sp.fit(&train.rows, seed).unwrap())
        .collect();
    let fitted = t.elapsed();
    let v: Vec<_> = f.iter().map(|m| m.logs(&val.rows)).collect();
    let chosen = pick(&f, &v, &val.ids, 256);
    let tight = pick(&f, &v, &val.ids, 4);
    let (uniform, votes) = if d <= 15 {
        weights(&train, &f, seed)
    } else {
        (vec![], vec![])
    };
    let mut packets: Vec<_> = f.iter().map(Fit::packet).collect();
    for (q, s) in packets.iter_mut().zip(&v) {
        q["val_nll"] = json!(-mean(s) / d as f64);
    }
    let mut selected = packets[chosen].clone();
    selected["seed"] = json!(seed);
    output(dir, "model", &selected);
    println!(
        "{} {} search {:?} fits {:?} through validation {:?}",
        dir,
        f[chosen].spec.label,
        search,
        fitted - search,
        t.elapsed()
    );
    let test = read(&format!("{dir}/test.txt")).unwrap();
    assert!(test.ids.iter().all(|v| !used.contains(v)));
    assert_eq!(test.rows[0].len(), d);
    let mut flipped = test.rows.clone();
    for row in &mut flipped {
        row[d - 1] ^= 1;
    }
    let logs: Vec<_> = f.iter().map(|m| m.logs(&test.rows)).collect();
    let alt: Vec<_> = f.iter().map(|m| m.logs(&flipped)).collect();
    let mut scores = serde_json::Map::new();
    let mut score = |name: &str, z: &[f64], other: &[f64]| {
        let nll: Vec<_> = z.iter().map(|a| -a / d as f64).collect();
        let brier: Vec<_> = z
            .iter()
            .zip(other)
            .map(|(a, b)| 1. / (1. + (a - b).exp()).powi(2))
            .collect();
        assert!(mean(&nll).is_finite());
        scores.insert(
            name.into(),
            json!({"nll":mean(&nll),"brier":mean(&brier),"loss":nll,"masked":brier}),
        );
    };
    for (i, m) in f.iter().enumerate() {
        score(&m.spec.label, &logs[i], &alt[i]);
    }
    if d <= 15 {
        for (n, w) in [("uniform", &uniform), ("votes", &votes)] {
            score(n, &blend(&logs, w), &blend(&alt, w));
        }
    }
    let first = &test.rows[0];
    let labels: Vec<_> = first[..d - 1].iter().map(ToString::to_string).collect();
    let names: Vec<_> = (0..d).map(xname).collect();
    let obs: Vec<_> = names
        .iter()
        .zip(&labels)
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let model = &f[chosen].model;
    let law = model.given(&obs, &[&names[d - 1]]).unwrap();
    let exact = law.at(0)[first[d - 1]].clone();
    assert!(
        (iprob::rat_f64(&exact) - 1. / (1. + (alt[chosen][0] - logs[chosen][0]).exp())).abs()
            < 1e-8
    );
    let posterior = if f[chosen].spec.groups.is_empty() {
        vec![]
    } else {
        model
            .given(&obs, &["h0"])
            .unwrap()
            .at(0)
            .iter()
            .map(ToString::to_string)
            .collect()
    };
    output(
        dir,
        "report",
        &json!({"candidates":packets,"correlation":r,"residual":residuals,"winner":chosen,"tight":tight,"votes":votes,"uniform":uniform,"scores":scores,"ids":test.ids,"first":first,"posterior":posterior,"exact":exact.to_string(),"elapsed":t.elapsed().as_secs_f64()}),
    );
}
