//! Native structure search on anonymous binary measurements. See benchmarks/factors.
#![doc = include_str!("../README.md")]
pub mod edits;
pub mod quotient;
pub mod search;
use iprob::{rat_int, Diagram, HiddenClass, Meaning, ModelClass, Space};
use iprob_symmetry::Partition;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
pub type Rows = Vec<Vec<usize>>;
pub type Block = Vec<Vec<usize>>;
pub struct Data {
    pub ids: Vec<usize>,
    pub rows: Rows,
}
pub type Mat = Vec<Vec<f64>>;
pub mod evidence;
pub fn moments(x: &Rows) -> (Mat, Mat) {
    evidence::pairs(x, &vec![1; x.len()])
}
// Test cross minors against a bounded set of strongest outside witnesses.
pub fn residual(r: &Mat, i: usize, j: usize) -> f64 {
    let mut w: Vec<_> = (0..r.len()).filter(|&k| k != i && k != j).collect();
    minor(r, i, j, &mut w)
}
fn minor(r: &Mat, i: usize, j: usize, w: &mut Vec<usize>) -> f64 {
    w.sort_by(|&a, &b| {
        r[i][b]
            .abs()
            .max(r[j][b].abs())
            .total_cmp(&r[i][a].abs().max(r[j][a].abs()))
    });
    w.truncate(12);
    let mut v = 0.0_f64;
    for &a in w.iter() {
        for &b in w.iter() {
            v = v.max((r[i][a] * r[j][b] - r[j][a] * r[i][b]).abs())
        }
    }
    v
}
pub fn group(r: &Mat, tetrad: bool) -> Block {
    // Top twelve by max of two rows must be among their individual
    // top fourteen before dropping the two tested indices. Preserve ties.
    let top: Block = r
        .iter()
        .map(|row| {
            let mut ids: Vec<_> = (0..r.len()).collect();
            ids.sort_by(|&a, &b| row[b].abs().total_cmp(&row[a].abs()));
            ids.truncate(14);
            ids
        })
        .collect();
    let residual = |i: usize, j: usize| {
        let mut w: Vec<_> = top[i]
            .iter()
            .chain(&top[j])
            .copied()
            .filter(|&k| k != i && k != j)
            .collect();
        w.sort_unstable();
        w.dedup();
        minor(r, i, j, &mut w)
    };
    let mut joins = vec![];
    for (i, row) in r.iter().enumerate() {
        for (j, cell) in row[..i].iter().enumerate() {
            if if tetrad {
                cell.abs() >= 0.18 && residual(i, j) <= 0.15
            } else {
                cell.abs() >= 0.45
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
pub fn spanning(r: &Mat) -> Vec<(usize, usize)> {
    if r.is_empty() {
        return vec![];
    }
    // Prim frontier, with legacy (source,destination) tie order.
    let mut used = vec![false; r.len()];
    let mut best = vec![(-1., 0); r.len()];
    let mut edges = vec![];
    let mut i = 0;
    while edges.len() + 1 < r.len() {
        used[i] = true;
        let mut top = (-1., usize::MAX, usize::MAX);
        for (j, &v) in r[i].iter().enumerate() {
            if used[j] {
                continue;
            }
            if v > best[j].0 || (v == best[j].0 && i < best[j].1) {
                best[j] = (v, i);
            }
            let (a, b) = best[j];
            if a > top.0 || (a == top.0 && (b, j) < (top.1, top.2)) {
                top = (a, b, j);
            }
        }
        edges.push((top.1, top.2));
        i = top.2;
    }
    edges
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub label: String,
    pub groups: Block,
    pub edges: Vec<(usize, usize)>,
    pub order: Vec<usize>,
    pub parents: Block,
    pub k: usize,
}
pub fn plain(s: &str, d: usize) -> Spec {
    Spec {
        label: s.into(),
        groups: vec![],
        edges: vec![],
        order: (0..d).collect(),
        parents: vec![vec![]; d],
        k: 2,
    }
}
pub fn grouped(name: &str, r: &Mat, mut groups: Block, k: usize) -> Spec {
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
pub fn proposals(x: &Rows, seed: u64) -> Vec<Spec> {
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
pub fn xname(i: usize) -> String {
    format!("x{i}")
}
pub fn hname(i: usize) -> String {
    format!("h{i}")
}
pub fn refs(names: &[String]) -> Vec<&str> {
    names.iter().map(String::as_str).collect()
}
pub struct Fit {
    pub spec: Spec,
    pub class: HiddenClass,
    pub model: Diagram,
    pub params: usize,
    pub rounds: usize,
    pub settled: bool,
    pub drift: f64,
    pub peak: usize,
}
impl Spec {
    pub fn fit(self, data: &Rows, seed: u64) -> iprob::Result<Fit> {
        self.fit_weighted(data, &vec![1; data.len()], seed, None)
    }
    pub fn fit_weighted(
        self,
        data: &Rows,
        weights: &[u64],
        seed: u64,
        warm: Option<&Diagram>,
    ) -> iprob::Result<Fit> {
        self.validate().map_err(iprob::Error::Malformed)?;
        if data.is_empty()
            || data.len() > 100000
            || data.len() * self.order.len() > 16_777_216
            || data.len() != weights.len()
            || data.iter().any(|r| r.len() != self.order.len())
        {
            return Err(iprob::Error::Malformed("bad training rows".into()));
        }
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
            m.push(&Space::numbered(name, self.k)?, &refs(&pa))?;
        }
        for &i in &self.order {
            let pa: Vec<_> = self.parents[i]
                .iter()
                .map(|&j| if h == 0 { xname(j) } else { hname(j) })
                .collect();
            peak = peak.max(2 * self.k.pow(pa.len() as u32));
            m.push(&Space::numbered(&xname(i), 2)?, &refs(&pa))?;
        }
        let class = m.hide(&refs(&names))?;
        let rows = reorder(data, &self.order);
        let (model, rounds, settled, drift) = if h == 0 {
            (
                m.learn_weighted(&rows, weights, &(rat_int(1) / rat_int(2)))?,
                0,
                true,
                0.,
            )
        } else {
            class.learn_weighted(
                &rows,
                weights,
                2,
                seed,
                if self.order.len() > 15 { 12 } else { 40 },
                warm,
            )?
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
pub fn reorder(x: &Rows, order: &[usize]) -> Rows {
    x.iter()
        .map(|r| order.iter().map(|&i| r[i]).collect())
        .collect()
}
impl Fit {
    pub fn logs(&self, x: &Rows) -> Vec<f64> {
        self.class
            .log_probabilities(&self.model, &reorder(x, &self.spec.order))
            .unwrap()
    }
    pub fn packet(&self) -> Value {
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
pub fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}
pub fn se(x: &[f64], ids: &[usize]) -> f64 {
    let m = mean(x);
    let mut clusters = BTreeMap::new();
    for (&v, &id) in x.iter().zip(ids) {
        *clusters.entry(id).or_insert(0.) += v - m;
    }
    let n = clusters.len() as f64;
    (clusters.values().map(|a| a * a).sum::<f64>() * n / (n - 1.)).sqrt() / x.len() as f64
}
pub fn pick(f: &[Fit], v: &[Vec<f64>], ids: &[usize], budget: usize) -> usize {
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
pub fn weights(train: &Data, f: &[Fit], seed: u64) -> (Vec<f64>, Vec<f64>) {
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
pub fn blend(logs: &[Vec<f64>], w: &[f64]) -> Vec<f64> {
    (0..logs[0].len())
        .map(|i| {
            let terms = logs
                .iter()
                .zip(w)
                .filter(|(_, t)| **t > 0.)
                .map(|(l, t)| l[i] + t.ln());
            let peak = terms.clone().fold(f64::NEG_INFINITY, f64::max);
            if peak == f64::NEG_INFINITY {
                return peak;
            }
            peak + terms.map(|v| (v - peak).exp()).sum::<f64>().ln()
        })
        .collect()
}
