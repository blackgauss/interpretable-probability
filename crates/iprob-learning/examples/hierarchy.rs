//! A two-level supervised experiment. See hierarchy.md for budgets and controls.
use iprob::{rat_f64, Rational as Q};
use iprob_learning::{Config, Model, Task};
use iprob_train::rat_usize as r;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{collections::BTreeMap, fs, path::Path, time::Instant};

type Rows = Vec<Vec<Q>>;
struct Sample {
    x: Rows,
    y: Vec<Q>,
    test: Rows,
    truth: Vec<Q>,
    clean: Vec<Q>,
}

// Only the numeric, unquoted Wine benchmark fixture is accepted.
fn wine(root: &Path) -> Sample {
    fn parse(s: &str) -> Q {
        let (a, b) = s.split_once('.').unwrap_or((s, ""));
        format!("{a}{b}").parse::<Q>().unwrap() / r(10).pow(b.len() as i32)
    }
    let read = |name| -> Rows {
        fs::read_to_string(root.join(name))
            .unwrap()
            .lines()
            .skip(1)
            .map(|s| s.split(',').map(parse).collect())
            .collect()
    };
    let mut x = read("train.csv");
    let y = x.iter_mut().map(|row| row.pop().unwrap()).collect();
    let test = read("test.csv");
    let truth = fs::read_to_string(root.join("truth.txt"))
        .unwrap()
        .lines()
        .map(parse)
        .collect();
    Sample {
        x,
        y,
        test,
        truth,
        clean: vec![],
    }
}

fn synthetic(seed: u64) -> Sample {
    let mut rng = ChaCha8Rng::seed_from_u64(13000 + seed);
    let mut x = vec![];
    let mut y = vec![];
    let mut clean = vec![];
    for i in 0..1600 {
        let a: [usize; 10] = std::array::from_fn(|_| rng.random_range(0..100));
        let label = usize::from(if a[0] < 50 { a[1] < 30 } else { a[2] < 80 });
        x.push(a.into_iter().map(r).collect());
        y.push(r(label ^ usize::from(rng.random_ratio(1, 8))));
        if i >= 1280 {
            clean.push(r(label))
        }
    }
    let test = x.split_off(1280);
    let truth = y.split_off(1280);
    Sample {
        x,
        y,
        test,
        truth,
        clean,
    }
}

fn fit(x: &Rows, y: &[Q], seed: u64, trees: usize) -> Model {
    Model::fit(
        (0..x[0].len()).map(|i| i.to_string()).collect(),
        x,
        y,
        None,
        Task::Classification(2),
        Config {
            trees,
            max_depth: 4,
            min_leaf: 12,
            seed,
            ..Config::default()
        },
    )
    .unwrap()
}
fn features(m: &Model, row: &[Q]) -> Vec<Q> {
    m.alternatives(row)
        .unwrap()
        .into_iter()
        .map(|mut pair| pair.pop().unwrap())
        .collect()
}
fn score(p: &[Q], y: &[Q]) -> Q {
    assert_eq!(p.len(), y.len());
    let mut a: Vec<_> = p.iter().zip(y).map(|(p, y)| (p - y).pow(2)).collect();
    while a.len() > 1 {
        a = a.chunks(2).map(|c| c.iter().sum()).collect()
    }
    a.pop().unwrap() / r(y.len())
}
fn trial(task: &str, seed: u64, data: Sample) {
    let Sample {
        x,
        y,
        test,
        truth,
        clean,
    } = data;
    let mut rng = ChaCha8Rng::seed_from_u64(400 + seed);
    let mut by_group = BTreeMap::new();
    let mut fold = vec![];
    let mut train = vec![];
    let mut label = vec![];
    let mut eval = vec![];
    let mut val = vec![];
    for (row, t) in x.into_iter().zip(y) {
        let group = *by_group
            .entry(row.clone())
            .or_insert_with(|| rng.random_range(0..15));
        if group < 3 {
            eval.push(row);
            val.push(t)
        } else {
            fold.push(group % 3);
            train.push(row);
            label.push(t)
        }
    }
    assert!(test.iter().all(|row| !by_group.contains_key(row)));
    let n = val.len();
    eval.extend(test);
    let show = |name: &str, p: &[Q], leaves: u64, seconds: f64, alpha: usize| {
        let held = &p[n..];
        let hits = |target: &[Q]| -> String {
            if target.is_empty() {
                return String::new();
            }
            let correct = held
                .iter()
                .zip(target)
                .filter(|(q, t)| usize::from(**q >= r(1) / r(2)) == usize::from(**t == r(1)))
                .count();
            format!("{:.6}", correct as f64 / target.len() as f64)
        };
        println!(
            "{task},{seed},{name},{leaves},{seconds:.6},{alpha},{:.6},{:.6},{},{}",
            rat_f64(&score(&p[..n], &val)),
            rat_f64(&score(held, &truth)),
            hits(&truth),
            hits(&clean)
        );
    };
    let mut base = vec![];
    let mut timed = vec![];
    let mut count = 0;
    let mut cost = 0.;
    let leaves = |m: &Model| m.summary()["leaves"].as_u64().unwrap();
    for (name, k) in [
        ("direct", 1),
        ("equal_capacity", 8),
        ("equal_row_trees", 16),
        ("equal_fits", 20),
        ("flat", 4),
    ] {
        let start = Instant::now();
        let m = fit(&train, &label, seed, k);
        let p: Vec<_> = eval
            .iter()
            .map(|row| m.predict(row).unwrap()[1].clone())
            .collect();
        let elapsed = start.elapsed().as_secs_f64();
        if k == 4 {
            base = eval.iter().map(|row| features(&m, row)).collect();
            count = leaves(&m);
            cost = start.elapsed().as_secs_f64()
        }
        show(name, &p, leaves(&m), elapsed, 0);
        timed.push((k, p, leaves(&m), elapsed));
    }
    let start = Instant::now();
    let mut oof = vec![vec![]; train.len()];
    for part in 0..3 {
        let keep = |i: &usize| fold[*i] != part;
        let tx = (0..train.len())
            .filter(keep)
            .map(|i| train[i].clone())
            .collect();
        let ty: Vec<_> = (0..train.len())
            .filter(keep)
            .map(|i| label[i].clone())
            .collect();
        let m = fit(&tx, &ty, seed, 4);
        for (i, row) in train.iter().enumerate() {
            if fold[i] == part {
                oof[i] = features(&m, row)
            }
        }
    }
    let second = fit(&oof, &label, seed + 111, 4);
    let p: Vec<Q> = base
        .iter()
        .map(|row| row.iter().sum::<Q>() / r(4))
        .collect();
    let q: Vec<_> = base
        .iter()
        .map(|row| second.predict(row).unwrap()[1].clone())
        .collect();
    let blend = |j| {
        p.iter()
            .zip(&q)
            .map(|(a, b)| (a * r(4 - j) + b * r(j)) / r(4))
            .collect::<Vec<_>>()
    };
    let elapsed = cost + start.elapsed().as_secs_f64();
    let penalty = r(1) / r(500);
    let mut choice = 0;
    let mut best = score(&p[..n], &val);
    for j in 1..=4 {
        let risk = score(&blend(j)[..n], &val) + &penalty;
        if risk < best {
            choice = j;
            best = risk
        }
    }
    let total = count + leaves(&second);
    let auto = blend(choice);
    let charged = cost + start.elapsed().as_secs_f64();
    // Ex post budget comparison using only elapsed time, never test outcomes.
    if let Some((_, candidate, n_leaves, wall)) =
        timed.iter().filter(|e| e.3 <= charged).max_by_key(|e| e.0)
    {
        show("within_time", candidate, *n_leaves, *wall, 0);
    }
    show("second", &q, total, elapsed, 4);
    show("even", &blend(2), total, elapsed, 2);
    show(
        "adaptive",
        &auto,
        if choice == 0 { count } else { total },
        charged,
        choice,
    );
}
fn main() {
    println!(
        "task,seed,model,leaves,seconds,second_quarters,val_brier,brier,accuracy,latent_accuracy"
    );
    let root = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "benchmarks/learning/cache".into());
    for f in 0..5 {
        let seed = 71 + f;
        trial("synthetic", seed, synthetic(seed));
        trial(
            "wine",
            seed,
            wine(&Path::new(&root).join(format!("Wine{f}"))),
        );
    }
}
