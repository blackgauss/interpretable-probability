//! Nonlinear clustering and prediction on unseen maps. See transfer.md.
use iprob::{rat_f64, Information, Space};
use iprob_learning::{Config, Model, Task};
use iprob_train::rat_usize as r;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::{PI, TAU};

type Point = [f64; 2];
fn d(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

fn sample(kind: &str, rng: &mut ChaCha8Rng) -> (Vec<Point>, Vec<usize>) {
    let mut data = vec![];
    for label in 0..2 {
        for i in 0..250 {
            let u = (i as f64 + rng.random::<f64>()) / 250.;
            let angle = TAU * u;
            let side = label as f64;
            let mut p = match kind {
                "rings" => [(1. + side) * angle.cos(), (1. + side) * angle.sin()],
                "moons" => {
                    if label == 0 {
                        [(u * PI).cos(), (u * PI).sin()]
                    } else {
                        [1. - (u * PI).cos(), 0.5 - (u * PI).sin()]
                    }
                }
                _ => {
                    let a = angle * 1.6 + PI * side;
                    let radius = 0.14 + u;
                    [radius * a.cos(), radius * a.sin()]
                }
            };
            let noise = if kind == "noisy_spirals" { 0.13 } else { 0.018 };
            for x in &mut p {
                *x += rng.random_range(-noise..noise)
            }
            data.push((p, label));
        }
    }
    data.shuffle(rng);
    data.into_iter().unzip()
}

// Greedy edge coloring packs disjoint two-point equivalences into each
// Information. Shared information gives precisely their transitive closure.
fn components<'a>(s: &'a Space, x: &[Point], k: usize) -> Information<'a> {
    let mut matchings: Vec<Vec<usize>> = vec![];
    let mut edges = vec![vec![]; x.len()];
    for (i, &p) in x.iter().enumerate() {
        let mut ids: Vec<_> = (0..x.len()).filter(|&j| i != j).collect();
        ids.sort_by(|&a, &b| d(p, x[a]).total_cmp(&d(p, x[b])));
        let limit = d(p, x[ids[k - 1]]);
        for j in ids.into_iter().take_while(|&j| d(p, x[j]) <= limit) {
            edges[i].push(j);
            edges[j].push(i);
            let place = matchings
                .iter()
                .position(|m| m[i] == i && m[j] == j)
                .unwrap_or_else(|| {
                    matchings.push((0..x.len()).collect());
                    matchings.len() - 1
                });
            matchings[place][i] = j;
            matchings[place][j] = i;
        }
    }
    let mut q = Information::everything(s);
    for m in matchings {
        let part = Information::by(s, |i| m[i].min(i));
        q = q.shared(&part).unwrap();
    }
    // Independent flood fill verifies that the quotient has exactly
    // the connected components, including disconnected noise fragments.
    let mut group = vec![usize::MAX; x.len()];
    for i in 0..x.len() {
        if group[i] != usize::MAX {
            continue;
        }
        let mut pending = vec![i];
        group[i] = i;
        while let Some(v) = pending.pop() {
            for &j in &edges[v] {
                if group[j] == usize::MAX {
                    group[j] = i;
                    pending.push(j)
                }
            }
        }
    }
    assert_eq!(q, Information::by(s, |i| group[i]));
    q
}

fn kmeans<'a>(s: &'a Space, x: &[Point]) -> Information<'a> {
    let mut best = f64::INFINITY;
    let mut out = Information::nothing(s);
    for seed in 0..10 {
        let mut means = [x[seed], x[x.len() - seed - 1]];
        let mut ids = vec![0; x.len()];
        for _ in 0..60 {
            let mut sums = [[0.; 2]; 2];
            let mut n = [0.; 2];
            for (i, &p) in x.iter().enumerate() {
                let c = usize::from(d(p, means[1]) < d(p, means[0]));
                ids[i] = c;
                sums[c][0] += p[0];
                sums[c][1] += p[1];
                n[c] += 1.;
            }
            for j in 0..2 {
                if n[j] > 0. {
                    means[j] = sums[j].map(|v| v / n[j]);
                }
            }
        }
        let loss = x.iter().zip(&ids).map(|(&p, &j)| d(p, means[j])).sum();
        if loss < best {
            best = loss;
            out = Information::by(s, |i| ids[i])
        }
    }
    out
}
fn pairs(q: &Information) -> u64 {
    let mut n = vec![0u64; q.groups()];
    for &i in q.group() {
        n[i] += 1
    }
    n.iter().map(|&a| a * (a - 1) / 2).sum()
}
fn ari(a: &Information, b: &Information) -> f64 {
    let all = pairs(&Information::nothing(a.space())) as f64;
    let joint = pairs(&a.with(b).unwrap()) as f64;
    let (x, y) = (pairs(a) as f64, pairs(b) as f64);
    let expected = x * y / all;
    (joint - expected) / ((x + y) * 0.5 - expected)
}
fn geometry(seed: u64, svg: &mut String) {
    for (i, kind) in ["rings", "moons", "spirals", "noisy_spirals"]
        .iter()
        .enumerate()
    {
        let (x, y) = sample(kind, &mut ChaCha8Rng::seed_from_u64(seed));
        let space = Space::numbered("cloud", x.len()).unwrap();
        let baseline = kmeans(&space, &x);
        let small = components(&space, &x, 6);
        let large = components(&space, &x, 12);
        assert!(small.tells(&large).unwrap());
        let truth = Information::by(&space, |i| y[i]);
        for (j, (method, q)) in [
            ("truth", truth.clone()),
            ("kmeans", baseline),
            ("graph6", small),
            ("graph12", large),
        ]
        .into_iter()
        .enumerate()
        {
            let metric = ari(&truth, &q);
            println!("cloud,{kind},{seed},{method},{},{metric:.5}", q.groups());
            if seed != 71 {
                continue;
            }
            let x0 = j * 245 + 124;
            let y0 = i * 256 + 30;
            svg.push_str(&format!(
                r#"<text x="{x0}" y="{y0}">{kind} · {method} · {metric:.2}</text>"#
            ));
            let center = if *kind == "moons" {
                [0.5, 0.25]
            } else {
                [0., 0.]
            };
            let scale = match *kind {
                "moons" => 68.,
                "rings" => 51.,
                _ => 85.,
            };
            for (&p, &g) in x.iter().zip(q.group()) {
                let u = x0 as f64 + (p[0] - center[0]) * scale;
                let v = y0 as f64 + 114. - (p[1] - center[1]) * scale;
                let hue = (g * 137 + 177) % 360;
                svg.push_str(&format!(
                    r#"<circle cx="{u:.2}" cy="{v:.2}" r="1.95" fill="hsl({hue},74%,35%)"/>"#
                ));
            }
        }
    }
}

struct Step {
    tile: usize,
    previous: usize,
    seen: [bool; 4],
    moved: bool,
}
fn trials(maps: &[(i32, i32, i32)], rng: &mut ChaCha8Rng) -> Vec<Step> {
    let mut steps = vec![];
    for &(kx, ky, dy) in maps {
        for _ in 0..12 {
            let mut x = 1;
            let mut y = 1;
            let mut inventory = false;
            let mut seen = [false; 4];
            let mut previous = 4;
            for _ in 0..48 {
                let (dx, delta) = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.random_range(0..4)];
                let (nx, ny) = (x + dx, y + delta);
                let tile =
                    if !(0..5).contains(&nx) || !(0..3).contains(&ny) || (nx == 2 && ny != dy) {
                        1
                    } else if nx == 2 {
                        2
                    } else if (nx, ny) == (kx, ky) {
                        3
                    } else {
                        0
                    };
                let moved = tile != 1 && (tile != 2 || inventory);
                steps.push(Step {
                    tile,
                    previous,
                    seen,
                    moved,
                });
                if moved {
                    x = nx;
                    y = ny;
                    inventory |= (x, y) == (kx, ky)
                }
                previous = tile;
                seen[tile] = true;
            }
        }
    }
    steps
}
fn grid(seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut maps = vec![];
    for x in 0..2 {
        for y in 0..3 {
            if (x, y) != (1, 1) {
                for door in 0..3 {
                    maps.push((x, y, door))
                }
            }
        }
    }
    maps.shuffle(&mut rng);
    let train = trials(&maps[..9], &mut rng);
    let test = trials(&maps[9..], &mut rng);
    let space = Space::numbered("transitions", test.len()).unwrap();
    let target = Information::by(&space, |i| test[i].moved);
    for method in ["constant", "current", "one_step", "history"] {
        let encode = |t: &Step| {
            let mut row = vec![r(usize::from(method != "constant") * t.tile)];
            if method == "one_step" {
                row.push(r(t.previous))
            }
            if method == "history" {
                row.extend(t.seen.iter().map(|&flag| r(usize::from(flag))))
            }
            row
        };
        let x: Vec<_> = train.iter().map(encode).collect();
        let y: Vec<_> = train.iter().map(|t| r(usize::from(t.moved))).collect();
        let m = Model::fit(
            (0..x[0].len()).map(|j| j.to_string()).collect(),
            &x,
            &y,
            None,
            Task::Classification(2),
            Config {
                max_depth: 5,
                min_leaf: 8,
                ..Config::default()
            },
        )
        .unwrap();
        let z: Vec<_> = test.iter().map(encode).collect();
        let groups = m.information(&space, &z).unwrap();
        let mut correct = 0;
        let mut doors = 0;
        let mut hits = 0;
        let mut loss = r(0);
        for (row, t) in z.iter().zip(&test) {
            let p = m.predict(row).unwrap()[1].clone();
            let hit = (p >= r(1) / r(2)) == t.moved;
            correct += usize::from(hit);
            if t.tile == 2 {
                doors += 1;
                hits += usize::from(hit)
            }
            loss += (p - r(usize::from(t.moved))).pow(2);
        }
        let brier = rat_f64(&(loss / r(z.len())));
        assert!(doors > 0);
        println!(
            "map,move,{seed},{method},{},{:.5},{:.5},{brier:.5},{doors},{}",
            groups.groups(),
            correct as f64 / z.len() as f64,
            hits as f64 / doors as f64,
            groups.tells(&target).unwrap()
        );
        if seed == 71 && method == "history" {
            eprintln!(
                "test door path {}",
                m.explain(&z[test.iter().position(|t| t.tile == 2).unwrap()])
                    .unwrap()["components"][0]["path"]
            )
        }
    }
}
fn main() {
    let mut svg = String::from(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 1030" font-family="sans-serif" font-size="13" text-anchor="middle"><rect width="100%" height="100%" fill="white"/>"#,
    );
    for seed in 71..76 {
        geometry(seed, &mut svg);
        grid(seed)
    }
    if let Some(path) = std::env::args().nth(1) {
        svg.push_str("</svg>");
        std::fs::write(path, svg).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_pairs_and_connected_graph() {
        let s = Space::numbered("pairs", 4).unwrap();
        let x = [[0., 0.], [1., 0.], [4., 0.], [5., 0.]];
        let expected = Information::by(&s, |i| i / 2);
        let sparse = components(&s, &x, 1);
        let dense = components(&s, &x, 2);
        assert_eq!(sparse, expected);
        assert_eq!(dense, Information::nothing(&s));
        assert_eq!(ari(&expected, &sparse), 1.);
        assert_eq!(ari(&expected, &dense), 0.);
    }

    #[test]
    fn visible_prefix_matches_hidden_inventory() {
        let mut rng = ChaCha8Rng::seed_from_u64(71);
        let events = trials(&[(0, 0, 0), (1, 2, 2)], &mut rng);
        let mut attempts = [0; 2];
        for episode in events.chunks_exact(48) {
            let mut previous = [false; 4];
            for t in episode {
                assert_eq!(previous, t.seen);
                if t.tile == 2 {
                    assert_eq!(t.moved, previous[3]);
                    attempts[usize::from(t.moved)] += 1;
                }
                previous[t.tile] = true;
            }
        }
        assert!(attempts.iter().all(|&n| n > 0));
    }
}
