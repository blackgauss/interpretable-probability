//! Blinded separator experiment.
use iprob::{rat_int, ModelClass};
use iprob_structure::{
    edits::{recursive, Edit, EditBudget},
    *,
};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::time::Instant;
fn generate(seed: u64, kind: &str) -> (Rows, Rows, Rows, Spec) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let d = 12 + usize::from(kind == "nuisance");
    let mut order: Vec<_> = (0..d).collect();
    order.shuffle(&mut rng);
    let flips: Vec<usize> = (0..d).map(|_| rng.random_range(0..2)).collect();
    let mut truth = plain("oracle", d);
    if kind != "noise" {
        truth.groups = vec![vec![]; 6];
        truth.edges = vec![(0, 1), (0, 2), (0, 3), (1, 4), (1, 5)];
        if kind == "branch" {
            truth.edges[2] = (1, 3);
        }
        for (i, &o) in order.iter().enumerate() {
            if o < 12 {
                let j = o / 3 + 2;
                truth.groups[j].push(i);
                truth.parents[i] = vec![j];
            }
        }
    }
    let mut draw = |n| -> Rows {
        (0..n)
            .map(|_| {
                let mut bit = |p: f64| usize::from(rng.random::<f64>() < p);
                let mut h = [0; 6];
                h[0] = bit(0.5);
                for &(a, b) in &truth.edges {
                    let rate = if b == 1 {
                        if kind == "weak" {
                            0.01
                        } else {
                            0.30
                        }
                    } else {
                        0.16
                    };
                    h[b] = h[a] ^ bit(rate);
                }
                order
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        if kind == "noise" || x >= 12 {
                            bit(0.5)
                        } else {
                            h[x / 3 + 2] ^ flips[i] ^ bit(0.08)
                        }
                    })
                    .collect()
            })
            .collect()
    };
    (draw(2000), draw(500), draw(500), truth)
}
fn signature(s: &Spec) -> Block {
    let mut below = s.groups.clone();
    for i in (0..s.groups.len()).rev() {
        if let Some(&(a, _)) = s.edges.iter().find(|e| e.1 == i) {
            let g = below[i].clone();
            below[a].extend(g);
        }
    }
    let all: Vec<_> = (0..s.parents.len())
        .filter(|&i| !s.parents[i].is_empty())
        .collect();
    let mut cuts = vec![all.clone()];
    for &(_, b) in &s.edges {
        let mut g = below[b].clone();
        g.sort();
        let other = all.iter().filter(|x| !g.contains(x)).copied().collect();
        cuts.push(g.min(other));
    }
    cuts.sort();
    cuts
}
fn hard(f: &Fit, tr: &Rows) -> Option<Fit> {
    let s = &f.spec;
    if s.groups.is_empty() || s.groups.iter().any(Vec::is_empty) {
        return None;
    }
    let r = moments(tr).0;
    let cases: Rows = tr
        .iter()
        .map(|row| {
            let mut expanded: Vec<_> = s
                .groups
                .iter()
                .map(|g| {
                    let n: usize = g
                        .iter()
                        .map(|&i| row[i] ^ usize::from(r[g[0]][i] < 0.))
                        .sum();
                    usize::from(n * 2 > g.len())
                })
                .collect();
            expanded.extend(s.order.iter().map(|&i| row[i]));
            expanded
        })
        .collect();
    let mut model = s.clone().fit(tr, 1).unwrap();
    model.model = ModelClass::of(&f.model)
        .unwrap()
        .learn(&cases, &(rat_int(1) / rat_int(2)))
        .unwrap();
    model.spec.label = "hard".into();
    model.rounds = 0;
    model.drift = 0.;
    model.settled = true;
    Some(model)
}
fn experiment(seed: u64, kind: &str) -> Value {
    let (tr, val, te, truth) = generate(seed, kind);
    let start = Instant::now();
    let mut bank = proposals(&tr, seed);
    bank.retain(|s| {
        matches!(
            s.label.as_str(),
            "independent" | "observed" | "flat2" | "flat3" | "flat4" | "tetrad"
        )
    });
    let baseline = bank.len();
    let base = bank[3].clone();
    if let Ok(candidates) = recursive(&tr, &base) {
        bank.extend(candidates)
    }
    let level = bank.len();
    let mut parents = vec![None; level];
    for parent in baseline..level {
        let s = bank[parent].clone();
        let n = s.groups.iter().take_while(|g| g.is_empty()).count();
        if n < 2 {
            continue;
        }
        for &(a, b) in &s.edges {
            if b < n || bank.len() >= 32 {
                continue;
            }
            let op = Edit::Reconnect {
                child: b,
                parent: Some((a + 1) % n),
            };
            if let Ok(rev) = s.edit(op, EditBudget::default()) {
                let mut z = rev.after;
                if bank
                    .iter()
                    .any(|x| x.groups == z.groups && signature(x) == signature(&z))
                {
                    continue;
                }
                z.label = format!("{}-move-{b}", s.label);
                parents.push(Some(parent));
                bank.push(z);
            }
        }
    }
    let mut fits: Vec<_> = bank
        .into_iter()
        .map(|s| s.fit(&tr, seed).unwrap())
        .collect();
    let logs: Vec<_> = fits.iter().map(|f| f.logs(&val)).collect();
    let cold = start.elapsed().as_micros();
    let ids: Vec<_> = (0..val.len()).collect();
    let mut levels: Vec<_> = (baseline..level).collect();
    levels.sort_by(|&i, &j| mean(&logs[j]).total_cmp(&mean(&logs[i])));
    let mut trace = vec![];
    let mut best = 0;
    for (limit, width) in [
        (1, 0),
        (baseline, 0),
        (level, 0),
        (fits.len(), 1),
        (fits.len(), 2),
        (fits.len(), 32),
    ] {
        let mut filtered = logs.clone();
        let mut active = 0;
        for (i, z) in filtered.iter_mut().enumerate() {
            if i >= limit || parents[i].is_some_and(|p| !levels.iter().take(width).any(|&j| j == p))
            {
                z.fill(-1e6)
            } else {
                active += 1
            }
        }
        let cached = Instant::now();
        best = pick(&fits, &filtered, &ids, 256);
        trace.push(json!({"beam":width,"active":active,"best":fits[best].spec.label,"reuse_us":cached.elapsed().as_micros()}));
    }
    assert_eq!(best, pick(&fits, &logs, &ids, 256));
    let chosen = fits[best].packet();
    let total = fits.len();
    if let Some(model) = hard(&fits[3], &tr) {
        fits.push(model)
    }
    fits.push(truth.clone().fit(&tr, seed).unwrap());
    let d = tr[0].len() as f64;
    let candidates:Vec<_>=fits.iter().enumerate().map(|(i,f)|{
 let z=f.logs(&te);
 let mut changed=te.clone();for row in &mut changed{*row.last_mut().unwrap()^=1}
 let alt=f.logs(&changed);
 let brier=z.iter().zip(alt).map(|(a,b)|1./(1.+(a-b).exp()).powi(2)).sum::<f64>()/z.len() as f64;
 let recovered=if truth.groups.is_empty(){f.spec.label=="independent"}else{signature(&truth)==signature(&f.spec)&&truth.groups.len()==f.spec.groups.len()&&f.spec.k==2};
 json!({"name":f.spec.label,"parent":parents.get(i).copied().flatten(),"groups":f.spec.groups,"edges":f.spec.edges,"parameters":f.params,"valid":logs.get(i).map(|l|-mean(l)/d),"test":-mean(&z)/d,"brier":brier,"recovered":recovered,"settled":f.settled,"eligible":i<total})
 }).collect();
    json!({"seed":seed,"case":kind,"trace":trace,"selected":chosen,"index":best,"all":candidates,"cold_us":cold})
}
fn main() {
    for kind in ["balanced", "weak", "noise", "branch", "nuisance"] {
        for seed in 7811..=7813 {
            println!("{}", experiment(seed, kind));
        }
    }
}
