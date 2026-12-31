//! Native structure search on anonymous binary measurements. See benchmarks/factors.
use iprob::{rat_int, Diagram, HiddenClass, Meaning, ModelClass, Space};
use iprob_symmetry::Partition;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    time::Instant,
};
type Rows = Vec<Vec<usize>>;
type Block = Vec<Vec<usize>>;
struct Data {
    ids: Vec<usize>,
    rows: Rows,
}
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
type Mat = Vec<Vec<f64>>;
fn moments(x: &Rows) -> (Mat, Mat) {
    let d = x[0].len();
    let n = x.len() as f64;
    let mut corr = vec![vec![0.; d]; d];
    let mut mi = corr.clone();
    for i in 0..d {
        for j in 0..i {
            let mut t = [0.; 4];
            for row in x {
                t[2 * row[i] + row[j]] += 1.;
            }
            let a = t[2] + t[3];
            let b = t[1] + t[3];
            let r = (n * t[3] - a * b) / (a * b * (n - a) * (n - b)).sqrt().max(1.);
            let mut m = 0.;
            for (k, &v) in t.iter().enumerate() {
                if v > 0. {
                    m += v / n * (n * v / ((v + t[k ^ 1]) * (v + t[k ^ 2]))).ln();
                }
            }
            corr[i][j] = r;
            corr[j][i] = r;
            mi[i][j] = m;
            mi[j][i] = m;
        }
    }
    (corr, mi)
}
// Test cross minors against a bounded set of strongest outside witnesses.
fn residual(r: &Mat, i: usize, j: usize) -> f64 {
    let mut w: Vec<_> = (0..r.len()).filter(|&k| k != i && k != j).collect();
    w.sort_by(|&a, &b| {
        r[i][b]
            .abs()
            .max(r[j][b].abs())
            .total_cmp(&r[i][a].abs().max(r[j][a].abs()))
    });
    w.truncate(12);
    let mut v = 0.0_f64;
    for &a in &w {
        for &b in &w {
            v = v.max((r[i][a] * r[j][b] - r[j][a] * r[i][b]).abs())
        }
    }
    v
}
fn group(r: &Mat, tetrad: bool) -> Block {
    let mut joins = vec![];
    for i in 0..r.len() {
        for j in 0..i {
            if if tetrad {
                r[i][j].abs() >= 0.18 && residual(r, i, j) <= 0.15
            } else {
                r[i][j].abs() >= 0.45
            } {
                joins.push((i, j))
            }
        }
    }
    let p = Partition::joining(r.len(), joins).unwrap();
    let mut b = vec![vec![]; p.blocks()];
    for (i, &g) in p.ids().iter().enumerate() {
        b[g].push(i);
    }
    b.retain(|a| a.len() >= 2);
    b
}
fn spanning(r: &Mat) -> Vec<(usize, usize)> {
    if r.is_empty() {
        return vec![];
    }
    let mut used = vec![false; r.len()];
    used[0] = true;
    let mut edges = vec![];
    while edges.len() + 1 < r.len() {
        let mut best = (-1., 0, 0);
        for (i, row) in r.iter().enumerate() {
            if used[i] {
                for (j, &v) in row.iter().enumerate() {
                    if !used[j] && v > best.0 {
                        best = (v, i, j);
                    }
                }
            }
        }
        used[best.2] = true;
        edges.push((best.1, best.2));
    }
    edges
}
#[derive(Clone)]
struct Spec {
    label: String,
    groups: Block,
    edges: Vec<(usize, usize)>,
    order: Vec<usize>,
    parents: Block,
    k: usize,
}
fn plain(s: &str, d: usize) -> Spec {
    Spec {
        label: s.into(),
        groups: vec![],
        edges: vec![],
        order: (0..d).collect(),
        parents: vec![vec![]; d],
        k: 2,
    }
}
fn grouped(name: &str, r: &Mat, mut groups: Block, k: usize) -> Spec {
    let mut z = plain(name, r.len());
    z.k = k;
    // Contract groups and estimate between-group affinities without replicating evidence.
    let affinity: Mat = groups
        .iter()
        .map(|a| {
            groups
                .iter()
                .map(|b| {
                    a.iter()
                        .flat_map(|&i| b.iter().map(move |&j| r[i][j].abs()))
                        .sum::<f64>()
                        / (a.len() * b.len()) as f64
                })
                .collect()
        })
        .collect();
    let tree = spanning(&affinity);
    if !groups.is_empty() {
        let mut ord = vec![0];
        for (a, b) in tree {
            z.edges
                .push((ord.iter().position(|&i| i == a).unwrap(), ord.len()));
            ord.push(b);
        }
        groups = ord.iter().map(|&i| groups[i].clone()).collect();
    }
    for (h, g) in groups.iter().enumerate() {
        for &i in g {
            z.parents[i].push(h);
        }
    }
    z.groups = groups;
    z
}
fn proposals(x: &Rows, seed: u64) -> Vec<Spec> {
    let (r, mi) = moments(x);
    let d = r.len();
    let mut tree = plain("observed", d);
    tree.order = vec![0];
    for (a, b) in spanning(&mi) {
        tree.parents[b].push(a);
        tree.order.push(b);
    }
    let mut out = vec![
        plain("independent", d),
        tree,
        grouped("flat2", &r, vec![(0..d).collect()], 2),
    ];
    let g = group(&r, true);
    out.push(grouped("tetrad", &r, g.clone(), 2));
    if d > 15 {
        return out;
    }
    for k in 3..=4 {
        out.push(grouped(&format!("flat{k}"), &r, vec![(0..d).collect()], k));
    }
    out.push(grouped("distance", &r, group(&r, false), 2));
    let mut random = g.clone();
    let mut ids: Vec<_> = (0..d).collect();
    ids.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    for a in random.iter_mut().flatten() {
        *a = ids[*a];
    }
    out.push(grouped("random", &r, random, 2));
    let mut split = g.clone();
    if let Some(a) = split
        .iter_mut()
        .max_by_key(|v| v.len())
        .filter(|v| v.len() >= 4)
    {
        let i = a[0];
        a.sort_by(|&j, &k| r[i][k].abs().total_cmp(&r[i][j].abs()));
        let b = a.split_off(a.len() / 2);
        split.push(b);
    }
    out.push(grouped("split", &r, split, 2));
    let mut merge = g;
    if merge.len() > 1 {
        let a = merge.pop().unwrap();
        merge[0].extend(a);
    }
    out.push(grouped("merge", &r, merge, 2));
    // Centered third moment screens pairs that jointly explain a child even under zero correlation.
    let mut best = (-1., 0, 1, 2);
    let means: Vec<_> = (0..d)
        .map(|i| x.iter().map(|q| q[i] as f64).sum::<f64>() / x.len() as f64)
        .collect();
    for i in 0..d {
        for j in 0..i {
            for k in 0..j {
                let v = x
                    .iter()
                    .map(|row| {
                        (row[i] as f64 - means[i])
                            * (row[j] as f64 - means[j])
                            * (row[k] as f64 - means[k])
                    })
                    .sum::<f64>()
                    .abs();
                if v > best.0 {
                    best = (v, i, j, k);
                }
            }
        }
    }
    let (_, i, j, k) = best;
    let mut triple = plain("triple", d);
    triple.parents[i] = vec![j, k];
    out.push(triple);
    let mut shared = out[3].clone();
    shared.label = "shared".into();
    if shared.groups.len() >= 2 {
        for (child, a, b) in [(i, j, k), (k, i, j), (j, k, i)] {
            if shared.parents[child].is_empty()
                && !shared.parents[a].is_empty()
                && !shared.parents[b].is_empty()
                && shared.parents[a] != shared.parents[b]
            {
                shared.parents[child] = vec![shared.parents[a][0], shared.parents[b][0]];
                break;
            }
        }
    }
    out.push(shared);
    if d <= 8 {
        let mut sat = plain("saturated", d);
        for (i, parents) in sat.parents.iter_mut().enumerate() {
            *parents = (0..i).collect();
        }
        out.push(sat);
    }
    out
}
fn xname(i: usize) -> String {
    format!("x{i}")
}
fn hname(i: usize) -> String {
    format!("h{i}")
}
fn refs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}
struct Fit {
    spec: Spec,
    class: HiddenClass,
    model: Diagram,
    params: usize,
    rounds: usize,
    settled: bool,
    drift: f64,
    peak: usize,
}
impl Spec {
    fn fit(self, data: &Rows, seed: u64) -> iprob::Result<Fit> {
        let mut m = ModelClass::new();
        let h = self.groups.len();
        let mut peak = 0;
        let names: Vec<_> = (0..h).map(hname).collect();
        for (i, name) in names.iter().enumerate() {
            let pa: Vec<_> = self
                .edges
                .iter()
                .filter(|(_, b)| *b == i)
                .map(|(a, _)| hname(*a))
                .collect();
            peak = peak.max(self.k.pow(1 + pa.len() as u32));
            m = m.with(&Space::numbered(name, self.k)?, &refs(&pa))?;
        }
        for &i in &self.order {
            let pa: Vec<_> = self.parents[i]
                .iter()
                .map(|&j| if h == 0 { xname(j) } else { hname(j) })
                .collect();
            peak = peak.max(2 * self.k.pow(pa.len() as u32));
            m = m.with(&Space::numbered(&xname(i), 2)?, &refs(&pa))?;
        }
        let class = m.hide(&refs(&names))?;
        let rows = reorder(data, &self.order);
        let (model, rounds, settled, drift) = if h == 0 {
            (m.learn(&rows, &(rat_int(1) / rat_int(2)))?, 0, true, 0.)
        } else {
            class.learn_smoothed(&rows, 2, seed, if self.order.len() > 15 { 12 } else { 40 })?
        };
        Ok(Fit {
            spec: self,
            class,
            model,
            params: m.parameters(),
            rounds,
            settled,
            drift,
            peak,
        })
    }
}
fn reorder(x: &Rows, order: &[usize]) -> Rows {
    x.iter()
        .map(|r| order.iter().map(|&i| r[i]).collect())
        .collect()
}
impl Fit {
    fn logs(&self, x: &Rows) -> Vec<f64> {
        self.class
            .log_probabilities(&self.model, &reorder(x, &self.spec.order))
            .unwrap()
    }
    fn packet(&self) -> Value {
        let nodes: Vec<_> = self
            .model
            .causes()
            .iter()
            .map(|(n, parents)| {
                let rows: Vec<Vec<_>> = self
                    .model
                    .mechanism(n)
                    .unwrap()
                    .kernel()
                    .rows()
                    .iter()
                    .map(|r| r.iter().map(ToString::to_string).collect())
                    .collect();
                json!({"name":n,"parents":parents,"rows":rows})
            })
            .collect();
        let meaning = if self.spec.groups.is_empty() {
            "observed"
        } else {
            match self.class.meaning(&self.model, "h0").unwrap() {
                Meaning::Unique => "unique",
                Meaning::Twin(_) => "twin",
                Meaning::Unsettled => "unsettled",
            }
        };
        json!({"selected":self.spec.label,"observed":(0..self.spec.order.len()).map(xname).collect::<Vec<_>>(),"nodes":nodes,"groups":self.spec.groups,"edges":self.spec.edges,"k":self.spec.k,"meaning":meaning,"parameters":self.params,"largest_local":self.peak,"rounds":self.rounds,"settled":self.settled,"drift":self.drift})
    }
}
fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}
fn se(x: &[f64], ids: &[usize]) -> f64 {
    let m = mean(x);
    let mut clusters = BTreeMap::new();
    for (&v, &id) in x.iter().zip(ids) {
        *clusters.entry(id).or_insert(0.) += v - m;
    }
    let n = clusters.len() as f64;
    (clusters.values().map(|a| a * a).sum::<f64>() * n / (n - 1.)).sqrt() / x.len() as f64
}
fn pick(f: &[Fit], v: &[Vec<f64>], ids: &[usize], budget: usize) -> usize {
    let which = (0..v.len()).filter(|&i| f[i].peak <= budget);
    let best = which
        .clone()
        .max_by(|&i, &j| mean(&v[i]).total_cmp(&mean(&v[j])))
        .unwrap();
    which
        .filter(|&i| {
            let dif: Vec<_> = v[best].iter().zip(&v[i]).map(|(a, b)| a - b).collect();
            mean(&dif) <= se(&dif, ids) + 1e-12
        })
        .min_by_key(|&i| (f[i].params, i))
        .unwrap()
}
// Duplicate deterministic proposals get only one seat in a mixture.
fn weights(train: &Data, f: &[Fit], seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut unique = BTreeSet::new();
    let mut w: Vec<f64> = f
        .iter()
        .map(|m| {
            let key = format!("{:?}", m.model.causes());
            if unique.insert((key, m.spec.k)) {
                1.
            } else {
                0.
            }
        })
        .collect();
    let sum = w.iter().sum::<f64>();
    for a in &mut w {
        *a /= sum;
    }
    let ids: BTreeSet<_> = train.ids.iter().copied().collect();
    let mut ids: Vec<_> = ids.into_iter().collect();
    ids.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
    let left: BTreeSet<_> = ids[..ids.len() / 2].iter().copied().collect();
    let mut probs = vec![vec![]; w.len()];
    for side in [true, false] {
        let (mut x, mut y) = (vec![], vec![]);
        for (i, r) in train.rows.iter().enumerate() {
            if left.contains(&train.ids[i]) == side {
                x.push(r.clone())
            } else {
                y.push(r.clone())
            }
        }
        for (i, sp) in proposals(&x, seed).into_iter().enumerate() {
            assert_eq!(sp.label, f[i].spec.label);
            if w[i] > 0. {
                probs[i].extend(sp.fit(&x, seed).unwrap().logs(&y).iter().map(|a| a.exp()));
            }
        }
    }
    let mut tally = vec![0.; w.len()];
    let mut current = vec![0.; train.rows.len()];
    for _ in 0..24 {
        let cost = |i: usize| {
            current
                .iter()
                .zip(&probs[i])
                .map(|(x, p): (&f64, &f64)| (x + p).ln())
                .sum::<f64>()
        };
        let i = (0..w.len())
            .filter(|&i| w[i] > 0.)
            .max_by(|&a, &b| cost(a).total_cmp(&cost(b)))
            .unwrap();
        tally[i] += 1. / 24.;
        for (a, p) in current.iter_mut().zip(&probs[i]) {
            *a += p;
        }
    }
    (w, tally)
}
fn blend(logs: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    (0..logs[0].len())
        .map(|i| {
            logs.iter()
                .zip(w)
                .map(|(l, t)| l[i].exp() * t)
                .sum::<f64>()
                .ln()
        })
        .collect()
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
