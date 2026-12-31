//! Does exact local isomorphism, with or without flat triangle transport, reveal components?
use iprob::{Information, Space};
use iprob_clustering::geometry::build;
use iprob_symmetry::{automorphisms, Limits, Permutation, Relation, Status};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::PI,
};
type P = [f64; 2];
type Edge = (usize, usize);
fn distance(a: P, b: P) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn sample(kind: &str, seed: u64) -> (Vec<P>, Vec<usize>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut samples = vec![];
    for side in 0..2 {
        for i in 0..250 {
            let t = (i as f64 + rng.random::<f64>()) / 250.;
            let a = 2. * PI * t * 1.6 + side as f64 * PI;
            let mut point = [(0.14 + t) * a.cos(), (0.14 + t) * a.sin()];
            let noise = if kind == "noisy" { 0.13 } else { 0.018 };
            for x in &mut point {
                *x = if kind == "uniform" {
                    rng.random_range(-1.0..1.)
                } else {
                    *x + rng.random_range(-noise..noise)
                };
            }
            samples.push((point, side))
        }
    }
    samples.shuffle(&mut rng);
    samples.into_iter().unzip()
}

// A pointed patch has four satellites. Colors distinguish distances shorter
// than the patch radius. A swap generator witnesses an isomorphism.
fn transport(a: &[P], b: &[P]) -> Option<Permutation> {
    let mut colors = vec![];
    for (offset, pts) in [(0, a), (5, b)] {
        let radius = distance(pts[0], pts[4]);
        for i in 0..5 {
            for j in 0..5 {
                if i != j {
                    colors.push((offset + i, offset + j, distance(pts[i], pts[j]) <= radius))
                }
            }
        }
    }
    let rel = Relation::new(&[0, 1, 1, 1, 1, 0, 1, 1, 1, 1], colors).unwrap();
    let answer = automorphisms(
        &rel,
        &Limits {
            nodes: 10000,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(answer.status(), Status::Complete);
    // Project the group orbit onto images of the first patch. There
    // are at most two possible centers and 4! orders of satellites.
    let mut seen = BTreeSet::new();
    let mut todo = vec![[0, 1, 2, 3, 4]];
    let mut best = None;
    while let Some(ids) = todo.pop() {
        if !seen.insert(ids) {
            continue;
        }
        for generator in answer.group().generators() {
            todo.push(ids.map(|i| generator.image(i)))
        }
        if ids[0] != 5 {
            continue;
        }
        let shift = |v: P, c: P| [v[0] - c[0], v[1] - c[1]];
        let error: f64 = (1..5)
            .map(|i| distance(shift(a[i], a[0]), shift(b[ids[i] - 5], b[0])).powi(2))
            .sum();
        if best.as_ref().is_none_or(|(old, _)| error < *old) {
            best = Some((error, ids));
        }
    }
    assert!(seen.len() <= 48);
    let (_, ids) = best?;
    Some(Permutation::new(ids.iter().map(|i| i - 5).collect()).unwrap())
}
fn components<'a>(s: &'a Space, edges: &BTreeSet<Edge>) -> Information<'a> {
    let mut batches: Vec<Vec<usize>> = vec![];
    for &(i, j) in edges {
        let idx = batches
            .iter()
            .position(|b| b[i] == i && b[j] == j)
            .unwrap_or_else(|| {
                batches.push((0..s.size()).collect());
                batches.len() - 1
            });
        batches[idx][i] = j;
        batches[idx][j] = i;
    }
    batches
        .into_iter()
        .fold(Information::everything(s), |q, b| {
            q.shared(&Information::by(s, |i| b[i].min(i))).unwrap()
        })
}
fn pairs(q: &Information) -> f64 {
    let mut sizes = vec![0usize; q.groups()];
    for &i in q.group() {
        sizes[i] += 1
    }
    sizes.iter().map(|&n| n * (n - 1) / 2).sum::<usize>() as f64
}
fn run(kind: &str, seed: u64) {
    let (x, y) = sample(kind, seed);
    let s = Space::numbered("row", x.len()).unwrap();
    let graph = build(&x.iter().map(|v| v.to_vec()).collect::<Vec<_>>(), 6, 500000).unwrap();
    let mut near = vec![vec![]; x.len()];
    let mut base = BTreeSet::new();
    for e in graph.edges {
        base.insert((e.a, e.b));
        near[e.a].push(e.b);
        near[e.b].push(e.a);
    }
    let patches: Vec<Vec<P>> = near
        .iter_mut()
        .enumerate()
        .map(|(i, ids)| {
            ids.sort_by(|&a, &b| distance(x[i], x[a]).total_cmp(&distance(x[i], x[b])));
            std::iter::once(x[i])
                .chain(ids[..4].iter().map(|&j| x[j]))
                .collect()
        })
        .collect();
    let maps: BTreeMap<_, _> = base
        .iter()
        .filter_map(|&(a, b)| transport(&patches[a], &patches[b]).map(|p| ((a, b), p)))
        .collect();
    let mut rejected = BTreeSet::new();
    let mut triangles = 0;
    let mut failed = 0;
    for (&(a, b), p) in &maps {
        for &c in near[b].iter().filter(|&&c| c > b) {
            if let (Some(q), Some(r)) = (maps.get(&(b, c)), maps.get(&(a, c))) {
                triangles += 1;
                if q.compose(p).unwrap() != *r {
                    failed += 1;
                    rejected.extend([(a, b), (a, c), (b, c)]);
                }
            }
        }
    }
    let matched: BTreeSet<_> = maps.keys().copied().collect();
    let consistent = matched.difference(&rejected).copied().collect();
    let truth = Information::by(&s, |i| y[i]);
    for (method, edges) in [("near", &base), ("swap", &matched), ("cycle", &consistent)] {
        let q = components(&s, edges);
        let expected = pairs(&q) * pairs(&truth) / pairs(&Information::nothing(&s));
        let ari = (pairs(&q.with(&truth).unwrap()) - expected)
            / ((pairs(&q) + pairs(&truth)) * 0.5 - expected);
        let score = if kind == "uniform" {
            String::new()
        } else {
            format!("{ari:.6}")
        };
        println!(
            "{kind},{seed},{method},{},{},{triangles},{failed},{score}",
            edges.len(),
            q.groups()
        );
    }
}
fn main() {
    println!("dataset,seed,method,edges,groups,matched_triangles,inconsistent,ari");
    for kind in ["clean", "noisy", "uniform"] {
        for seed in 71..76 {
            run(kind, seed)
        }
    }
}

#[test]
fn compare_transport_with_every_satellite_order() {
    let (x, _) = sample("clean", 71);
    let mut successes = 0;
    for i in 0..50 {
        let patch = |k: usize| {
            let mut copy = x.clone();
            copy.sort_by(|a, b| distance(x[k], *a).total_cmp(&distance(x[k], *b)));
            copy.truncate(5);
            copy
        };
        let a = patch(i);
        let b = patch(i + 1);
        let valid = |order: &[usize]| {
            (0..5).all(|u| {
                (0..5).all(|v| {
                    (distance(a[u], a[v]) <= distance(a[0], a[4]))
                        == (distance(b[order[u]], b[order[v]]) <= distance(b[0], b[4]))
                })
            })
        };
        let mut matched = false;
        for j in 1..5 {
            for k in 1..5 {
                for l in 1..5 {
                    if j != k && k != l && j != l {
                        matched |= valid(&[0, j, k, l, 10 - j - k - l]);
                    }
                }
            }
        }
        let choice = transport(&a, &b);
        assert_eq!(matched, choice.is_some());
        if let Some(p) = choice {
            assert!(valid(p.images()));
            successes += 1;
        }
    }
    assert!(successes > 0 && successes < 50);
}
