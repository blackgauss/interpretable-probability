//! Run factor_controls OUTPUT_DIRECTORY. See benchmarks/factors/controls.md.
use iprob::{rat_int, Diagram, Rational as Q, Space};
fn q(a: i64, b: i64) -> Q {
    Q::new(a.into(), b.into())
}
fn channel(c: Q) -> Vec<Vec<Q>> {
    let p = (rat_int(1) + c) / rat_int(2);
    vec![vec![p.clone(), rat_int(1) - &p], vec![rat_int(1) - &p, p]]
}
const N: [&str; 6] = ["A", "B", "C", "D", "E", "F"];
fn moments(link: Q) -> Vec<Vec<Q>> {
    let mut d = Diagram::new()
        .with(&bit("u"), &[], &[vec![q(1, 2); 2]])
        .unwrap()
        .with(&bit("v"), &["u"], &channel(link))
        .unwrap();
    for (i, n) in N.iter().enumerate() {
        let parent = ["u", "v", "v", "u", "v", "u"][i];
        d = d
            .with(&bit(n), &[parent], &channel(q([9, 6, 8, 5, 7, 4][i], 10)))
            .unwrap();
    }
    let full = d.joint(&N).unwrap(); // tiny oracle only
    let mut r = vec![vec![rat_int(1); 6]; 6];
    for i in 0..6 {
        for j in 0..i {
            let a = d.joint(&[N[i], N[j]]).unwrap();
            let p = a.at(0);
            r[i][j] = &p[0] + &p[3] - &p[1] - &p[2];
            let brute: Q = full
                .at(0)
                .iter()
                .enumerate()
                .map(|(k, mass)| {
                    let ids = |col: usize| (k >> (5 - col)) & 1;
                    if ids(i) == ids(j) {
                        mass.clone()
                    } else {
                        -mass.clone()
                    }
                })
                .sum();
            assert_eq!(brute, r[i][j]);
            r[j][i] = r[i][j].clone();
        }
    }
    r
}
// Input is only the 15 observable pair moments, no parent assignments.
type Split = (Vec<usize>, Vec<usize>, Q);
fn infer(r: &[Vec<Q>]) -> Vec<Split> {
    let mut found = vec![];
    for mask in (1u32..64).step_by(2).filter(|m| m.count_ones() == 3) {
        let (a, b): (Vec<_>, Vec<_>) = (0..6).partition(|i| mask & (1 << i) != 0);
        let (i, j) = (a[0], b[0]);
        if a.iter().all(|&k| {
            b.iter()
                .all(|&l| &r[i][j] * &r[k][l] == &r[i][l] * &r[k][j])
        }) {
            let link2 = &r[i][j] * &r[a[1]][b[1]] / (&r[i][a[1]] * &r[j][b[1]]);
            found.push((a, b, link2));
        }
    }
    found
}
fn exact() {
    let r = moments(q(3, 5));
    let f = infer(&r);
    assert_eq!(f, vec![(vec![0, 3, 5], vec![1, 2, 4], q(9, 25))]);
    for (a, b, t) in f {
        println!(
            "Split {:?} | {:?}, squared link {}",
            a.iter().map(|&i| N[i]).collect::<Vec<_>>(),
            b.iter().map(|&i| N[i]).collect::<Vec<_>>(),
            t
        );
        for side in [&a, &b] {
            for t in 0..3 {
                let (i, j, k) = (side[t], side[(t + 1) % 3], side[(t + 2) % 3]);
                println!(
                    "{} squared loading {}",
                    N[i],
                    &r[i][j] * &r[i][k] / &r[j][k]
                );
            }
        }
    }
    let tied = infer(&moments(rat_int(1)));
    assert_eq!(tied.len(), 10);
    println!(
        "Indistinguishable hidden states: {} compatible splits",
        tied.len()
    );
}
use iprob::{rat_f64, HiddenClass, Meaning};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::{fs, io::Write, path::Path};
fn bit(name: &str) -> Space {
    Space::numbered(name, 2).unwrap()
}
fn twins(dir: &Path) {
    let d = Diagram::new()
        .with(&bit("h0"), &[], &[vec![q(1, 2); 2]])
        .unwrap()
        .with(&bit("x0"), &["h0"], &channel(q(1, 2)))
        .unwrap()
        .with(&bit("x1"), &["h0"], &channel(q(1, 2)))
        .unwrap();
    let class = HiddenClass::mixture(&bit("h0"), &[bit("x0"), bit("x1")]).unwrap();
    let Meaning::Twin(t) = class.meaning(&d, "h0").unwrap() else {
        panic!()
    };
    let observed = ["x0", "x1"];
    let law = d.joint(&observed).unwrap();
    assert_eq!(law, t.joint(&observed).unwrap());
    // Nonzero determinant certifies at least two states for a product mixture.
    let r = law.at(0);
    assert_eq!(&r[0] * &r[3] - &r[1] * &r[2], q(1, 16));
    assert_ne!(d.joint(&["h0"]).unwrap(), t.joint(&["h0"]).unwrap());
    for (i, m) in [&d, &t].iter().enumerate() {
        let strings = |xs: &[Q]| xs.iter().map(ToString::to_string).collect::<Vec<_>>();
        let prior = m.joint(&["h0"]).unwrap();
        let mut nodes = vec![json!({"name":"h0","parents":[],"rows":[strings(prior.at(0))]})];
        for name in observed {
            let k = m.conditional(&["h0"], &[name]).unwrap();
            nodes.push(json!({"name":name,"parents":["h0"],"rows":[strings(k.arrow.at(0)),strings(k.arrow.at(1))]}));
        }
        let posterior = m.conditional(&["x0"], &["h0"]).unwrap();
        assert_eq!(posterior.arrow.at(0)[0], [q(3, 4), q(1, 2)][i]);
        println!(
            "twin{i} prior {} posterior {} observable {:?}",
            prior.at(0)[0],
            posterior.arrow.at(0)[0],
            strings(r)
        );
        let v = json!({"selected":format!("twin{i}"),"nodes":nodes,"observed":observed});
        fs::write(dir.join(format!("twin{i}.json")), v.to_string()).unwrap();
    }
    let class = HiddenClass::mixture(&bit("h0"), &[bit("x0"), bit("x1"), bit("x2")]).unwrap();
    for (corr, out) in [(q(1, 2), Meaning::Unique), (rat_int(0), Meaning::Unsettled)] {
        let m = d.with(&bit("x2"), &["h0"], &channel(corr)).unwrap();
        assert_eq!(class.meaning(&m, "h0").unwrap(), out);
    }
    // Both distributions on {0,1,2} have mean one. The expected multiclass
    // Brier excess of using their mean law instead is the squared L2 distance.
    let a = vec![q(1, 2), rat_int(0), q(1, 2)];
    let b = vec![rat_int(0), rat_int(1), rat_int(0)];
    let mean = |x: &[Q]| &x[1] + rat_int(2) * &x[2];
    assert_eq!(mean(&a), mean(&b));
    let brier: Q = a
        .iter()
        .zip(b)
        .map(|(p, v)| {
            let e = (p - v) / rat_int(2);
            &e * &e
        })
        .sum();
    assert_eq!(brier, q(3, 8));
    println!("three informative Unique, blind third Unsettled, equal-mean excess Brier {brier}");
}
fn stress(dir: &Path) {
    let mut f = std::io::BufWriter::new(fs::File::create(dir.join("stress.csv")).unwrap());
    writeln!(
        f,
        "link,n,trial,hit,covered,set_size,random_hit,association_hit,retained_best"
    )
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(314);
    let parts: Vec<_> = (1u32..64)
        .step_by(2)
        .filter(|m| m.count_ones() == 3)
        .map(|m| (0..6).partition::<Vec<usize>, _>(|&i| m & (1 << i) != 0))
        .collect();
    for link in [0.6, 0.95, 1.0] {
        for n in [100, 1000, 10000] {
            // Hoeffding for sign variables and union bound over 15 pair moments.
            let eps = (2. * 600f64.ln() / n as f64).sqrt();
            let product = |x: f64, y: f64| {
                let corners = [
                    (x - eps) * (y - eps),
                    (x - eps) * (y + eps),
                    (x + eps) * (y - eps),
                    (x + eps) * (y + eps),
                ];
                (
                    corners.into_iter().fold(f64::INFINITY, f64::min),
                    corners.into_iter().fold(f64::NEG_INFINITY, f64::max),
                )
            };
            for trial in 0..200 {
                let mut ids = [0, 1, 2, 3, 4, 5];
                ids.shuffle(&mut rng);
                let mut sign = || if rng.random::<bool>() { 1 } else { -1 };
                let labels: [i32; 6] = std::array::from_fn(|_| sign());
                let mut sums = [[0; 6]; 6];
                for _ in 0..n {
                    let mut channel = |t: f64| {
                        if rng.random::<f64>() < (1. + t) / 2. {
                            1
                        } else {
                            -1
                        }
                    };
                    let u = channel(0.);
                    let v = u * channel(link);
                    let x: [i32; 6] = std::array::from_fn(|i| {
                        let k = ids[i];
                        labels[i]
                            * [u, v, v, u, v, u][k]
                            * channel([0.9, 0.6, 0.8, 0.5, 0.7, 0.4][k])
                    });
                    for i in 0..6 {
                        for j in 0..6 {
                            sums[i][j] += x[i] * x[j];
                        }
                    }
                }
                let r = sums.map(|row| row.map(|a| a as f64 / n as f64));
                let scores: Vec<_> = parts
                    .iter()
                    .map(|(a, b)| {
                        let mut ok = true;
                        let mut residual = 0.;
                        let mut assoc = 0.;
                        for &i in a {
                            for &j in b {
                                assoc += r[i][j].abs();
                                for &k in a.iter().filter(|&&k| k > i) {
                                    for &l in b.iter().filter(|&&l| l > j) {
                                        let x = product(r[i][j], r[k][l]);
                                        let y = product(r[i][l], r[k][j]);
                                        ok &= x.0 <= y.1 && y.0 <= x.1;
                                        residual += (r[i][j] * r[k][l] - r[i][l] * r[k][j]).powi(2);
                                    }
                                }
                            }
                        }
                        (residual, ok, assoc)
                    })
                    .collect();
                let best = (0..10)
                    .min_by(|&i, &j| scores[i].0.total_cmp(&scores[j].0))
                    .unwrap();
                let distance = (0..10)
                    .min_by(|&i, &j| scores[i].2.total_cmp(&scores[j].2))
                    .unwrap();
                let side = |i: usize| [0, 3, 5].contains(&ids[i]);
                let truth = parts
                    .iter()
                    .position(|(a, _)| a.iter().all(|&i| side(i) == side(0)))
                    .unwrap();
                let set = scores.iter().filter(|v| v.1).count();
                writeln!(
                    f,
                    "{link},{n},{trial},{},{},{set},{},{},{}",
                    (best == truth) as u8,
                    scores[truth].1 as u8,
                    (rng.random_range(0..10) == truth) as u8,
                    (distance == truth) as u8,
                    scores[best].1 as u8
                )
                .unwrap();
            }
        }
    }
}
fn sequences(dir: &Path) {
    let mut f = std::io::BufWriter::new(fs::File::create(dir.join("sequences.csv")).unwrap());
    writeln!(
        f,
        "seed,domain,source,static_nll,hmm_nll,static_brier,hmm_brier,last,static_p,hmm_p"
    )
    .unwrap();
    let step: Vec<_> = (1..=5).map(|i| bit(&format!("x {i}"))).collect();
    let fixed = HiddenClass::mixture(&bit("h"), &step).unwrap();
    let chain = HiddenClass::markov(&bit("h"), &bit("x"), 5).unwrap();
    for seed in [17, 31, 47] {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut generate = |prior, stay| {
            (0..400)
                .map(|_| {
                    let mut state = rng.random_bool(prior);
                    (0..5)
                        .map(|i| {
                            if i > 0 && !rng.random_bool(stay) {
                                state = !state;
                            }
                            (state ^ rng.random_bool(0.1)) as usize
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let train = generate(0.5, 0.8);
        let fit = |c: &HiddenClass| {
            let model = c.learn(&train, 2, seed).unwrap().model;
            let names: Vec<_> = step.iter().map(Space::name).collect();
            let names: Vec<_> = names.iter().map(String::as_str).collect();
            let conditional = model.conditional(&names[..4], &names[4..]).unwrap();
            let law = model.joint(&names).unwrap();
            (0..32)
                .map(|i| {
                    let p = rat_f64(&conditional.arrow.at(i / 2)[1]);
                    (
                        -rat_f64(&law.at(0)[i]).ln() / 5.,
                        (p - (i % 2) as f64).powi(2),
                        p,
                    )
                })
                .collect::<Vec<_>>()
        };
        let a = fit(&fixed);
        let b = fit(&chain);
        for (domain, prior, stay) in [("same", 0.5, 0.8), ("prior", 0.9, 0.8), ("shift", 0.5, 0.2)]
        {
            for (row, x) in generate(prior, stay).iter().enumerate() {
                let i = x.iter().fold(0, |i, v| i * 2 + v);
                writeln!(
                    f,
                    "{seed},{domain},{row},{},{},{},{},{},{},{}",
                    a[i].0, b[i].0, a[i].1, b[i].1, x[4], a[i].2, b[i].2
                )
                .unwrap();
            }
        }
    }
}
fn main() {
    let path = std::env::args().nth(1).expect("output directory");
    let dir = Path::new(&path);
    fs::create_dir_all(dir).unwrap();
    exact();
    twins(dir);
    stress(dir);
    sequences(dir);
}

#[test]
fn exact_oracle() {
    exact()
}

#[test]
fn rank_one_does_not_imply_a_tree() {
    // Valid observed distribution of two independent triples. The first
    // within-group correlations would require a squared loading above one.
    let mut probabilities = vec![];
    for code in 0..64 {
        let x: Vec<i64> = (0..6).map(|i| 1 - 2 * ((code >> i) & 1)).collect();
        let [a, b, c, d, e, f]: [i64; 6] = x.try_into().unwrap();
        probabilities.push(q(
            (20 + 12 * a * b + 12 * a * c + 5 * b * c) * (4 + d * e + d * f + e * f),
            20 * 4 * 64,
        ));
    }
    let space = Space::numbered("oracle", 64).unwrap();
    let p = iprob::Arrow::state(&space, &probabilities).unwrap();
    let r: Vec<Vec<Q>> = (0..6)
        .map(|i| {
            (0..6)
                .map(|j| {
                    p.at(0)
                        .iter()
                        .enumerate()
                        .map(|(k, v)| {
                            if ((k >> i) ^ (k >> j)) & 1usize == 0 {
                                v.clone()
                            } else {
                                -v.clone()
                            }
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    assert!(infer(&r).iter().any(|(a, _, _)| a == &[0, 1, 2]));
    assert_eq!(&r[0][1] * &r[0][2] / &r[1][2], q(36, 25));
}
