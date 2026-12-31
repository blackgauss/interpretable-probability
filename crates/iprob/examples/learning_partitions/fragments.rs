//! The first client: clouds of points, cut into small fragments that are to be joined again.
//!
//! Everything about geometry is here and stays here. The library gets a `Quotient`, the greedy
//! `History`, `Join`s with a score, and a mass for each candidate.
//!
//! | step | what it does |
//! |---|---|
//! | [`cloud`] | spirals with some number of arms, rings, moons, or one disk |
//! | [`Ridge`], [`look`] | pull the points onto a thin curve, cut it into fragments, ask some simple experts |
//! | [`bridges`] | for fragments that are close, numbers about the shortest step between the two |
//! | [`teach`] | from the clouds of `train`: are two fragments together, and how good is a whole partition |
//! | [`choose`] | the candidates of a pool, a mass for each, and the one with the most |
//!
//! **What may see the truth.** Only [`teach`], on clouds of `train`, for how good a partition is, and
//! [`judged`], after the choice was made. [`choose`] gets points and never a [`Cloud`], so it cannot.
//! Whether two fragments belong together is learned without the truth: some points are hidden, and
//! what counts is whether the two are connected once these are back.
//!
//! **What is not as in the pilot.** The ridge, the fragments (Ward), the greedy joins, the noise on
//! the joins, what is seen of a partition and the trees are the same rules written again. On the ten
//! clouds of the pilot the fragments and the groups of each expert are the same. Of the numbers for
//! pairs of fragments, four kinds were compared by their least, largest and mean value, and these
//! are the same to 12 digits. The rest was not compared. The random numbers are others, so the trees
//! and the clouds are too, and the clouds of `train` have two arms or three. Every history has
//! noise, where the pilot had one without. Of its 15 experts there are four here: single linkage,
//! linkage by local covariance, linkage on the ridge, and polar gaps, which can be switched off.
//! Left out are two that always say two groups, seven that change the distance or the density, or
//! need another program, one by corridors and one by loops. Without the polar one, linkage on the
//! ridge was about as good as any of those.
//!
//! Scores are floats, and a mass is the fraction that is exactly that float. So nothing is rounded,
//! and the order of the candidates is that of the floats.

use crate::family::{largest, Budget, Family, Found, Kind, Quotient, Reach};
use crate::inference::{decide, disagreements};
use crate::plan::{refuse, Code, Outcome};
use crate::record::{cases, manifest, Case, Record};
use crate::search::{coarsenings, compete, ends, undone, History, Join, Proposals};
use iprob::{rat_f64, rat_int, Information, Rational, Space};
use rand::seq::SliceRandom;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Point = [f64; 2];

/// Points in the plane. The truth is one group number for each point.
pub struct Cloud {
    pub points: Vec<Point>,
    pub truth: Vec<usize>,
}

/// Streams of the random numbers of a case. 0 makes the cloud, and those from 1 on are for the
/// proposals of `search`.
const POLAR: u64 = 1 << 40;
const HIDE: u64 = 2 << 40;
const TREES: u64 = 3 << 40;

fn stream(random: &ChaCha8Rng, number: u64) -> ChaCha8Rng {
    let mut other = random.clone();
    other.set_stream(number);
    other.set_word_pos(0);
    other
}

// ------------------------------------------------------------------ clouds

/// Make the cloud of a case, from `case.random()` and nothing else.
///
/// Two arms, rings and moons are those of the pilot. With more arms each one turns less, so the
/// distance between arms and the number of points along them stay about the same. `noisy` has a
/// third more noise, and with `gap` each arm misses a stretch that is a little shorter than the
/// distance to the next arm.
pub fn cloud(case: &Case) -> Outcome<Cloud> {
    let mut random = case.random()?;
    let shape = case.shape;
    let groups = match shape {
        "disk" => 1,
        "moons" | "rings" => 2,
        "rings3" => 3,
        _ => match shape.strip_prefix("arms").and_then(|rest| rest[..1].parse().ok()) {
            Some(arms) => arms,
            None => return refuse(Code::Unsupported, format!("there is no cloud `{shape}`")),
        },
    };
    let noise = if shape.ends_with("noisy") { 0.06 } else { 0.045 };
    let gaps: Vec<f64> = (0..groups).map(|_| random.random_range(0.3..0.75)).collect();
    let mut both: Vec<(Point, usize)> = vec![];
    for i in 0..case.size {
        let y = i % groups;
        let mut t: f64 = random.random();
        while shape.ends_with("gap") && (gaps[y]..gaps[y] + 0.04).contains(&t) {
            t = random.random();
        }
        let round = |r: f64, a: f64| [r * a.cos(), r * a.sin()];
        let on = match shape {
            "disk" => round(t.sqrt(), 2. * PI * random.random::<f64>()),
            "rings" => round(0.48 + 0.52 * y as f64, 2. * PI * t),
            "rings3" => round(0.35 * (y + 1) as f64, 2. * PI * t),
            "moons" if y == 0 => [(PI * t).cos() - 0.5, (PI * t).sin() - 0.25],
            "moons" => [0.5 - (PI * t).cos(), 0.25 - (PI * t).sin()],
            _ => round(0.14 + t, PI * (if groups == 1 { 3. } else { 6. / groups as f64 } * t + 2. * y as f64 / groups as f64)),
        };
        let noise = if shape == "disk" { 0. } else { noise };
        both.push((on.map(|x| x + noise * normal(&mut random)), y));
    }
    both.shuffle(&mut random);
    let (points, truth) = both.into_iter().unzip();
    Ok(Cloud { points, truth })
}

fn normal(random: &mut ChaCha8Rng) -> f64 {
    let (u, v): (f64, f64) = (random.random(), random.random());
    (-2. * (1. - u).ln()).sqrt() * (2. * PI * v).cos()
}

/// How well two partitions of the same points agree: the adjusted Rand index, from how many points
/// each pair of blocks has in common. 1 if they are equal, and about 0 if one is by chance.
fn ari(common: &[Vec<f64>]) -> f64 {
    let pairs = |n: f64| n * (n - 1.) / 2.;
    let total = |some: &mut dyn Iterator<Item = f64>| some.map(pairs).sum::<f64>();
    let both = total(&mut common.iter().flatten().copied());
    let rows = total(&mut common.iter().map(|row| row.iter().sum()));
    let columns = total(&mut (0..common[0].len()).map(|j| common.iter().map(|row| row[j]).sum()));
    let chance = rows * columns / pairs(common.iter().flatten().sum());
    // both have one block, or both have only single points
    if rows + columns == 2. * chance { 1. } else { (both - chance) / ((rows + columns) / 2. - chance) }
}

/// How many points each block has of each group. The points come in fragments.
fn common(blocks: &[usize], inside: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.; inside[0].len()]; count(blocks)];
    for (&block, row) in blocks.iter().zip(inside) {
        out[block].iter_mut().zip(row).for_each(|(sum, n)| *sum += n);
    }
    out
}

fn count(blocks: &[usize]) -> usize {
    blocks.iter().max().map_or(0, |most| most + 1)
}

/// Numbers in the order in which they first appear.
fn renumbered(ids: &[usize]) -> Vec<usize> {
    let mut names = BTreeMap::new();
    ids.iter().map(|&id| { let next = names.len(); *names.entry(id).or_insert(next) }).collect()
}

// ------------------------------------------------------------------ the ridge and the fragments

fn minus(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// A number for each pair of points.
struct Square {
    n: usize,
    values: Vec<f64>,
}

impl Square {
    fn new(n: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let mut values = vec![0.; n * n];
        for i in 0..n {
            for j in 0..i {
                let x = f(i, j);
                values[i * n + j] = x;
                values[j * n + i] = x;
            }
        }
        Self { n, values }
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.values[i * self.n..(i + 1) * self.n]
    }

    /// The `k` points with the smallest numbers in a row, the smallest first.
    fn nearest(&self, i: usize, k: usize) -> Vec<usize> {
        let row = self.row(i);
        let mut order: Vec<usize> = (0..self.n).collect();
        let k = k.min(self.n);
        let by = |a: &usize, b: &usize| row[*a].total_cmp(&row[*b]).then(a.cmp(b));
        order.select_nth_unstable_by(k - 1, by);
        order.truncate(k);
        order.sort_by(by);
        order
    }
}

fn distances(points: &[Point]) -> Square {
    Square::new(points.len(), |i, j| { let u = minus(points[i], points[j]); dot(u, u).sqrt() })
}

/// The points moved onto the curve that they lie around, and what a step between two of them
/// costs. A step across the curve costs more than one along it.
struct Ridge {
    on: Vec<Point>,
    cost: Square,
}

fn ridge(points: &[Point]) -> Ridge {
    let n = points.len();
    let mut on = points.to_vec();
    let mut near: Vec<f64> = { let d = distances(points); (0..n).map(|i| d.row(i)[*d.nearest(i, 7).last().unwrap()]).collect() };
    near.sort_by(f64::total_cmp);
    let h = (near[(n - 1) / 2] + near[n / 2]) / 2.;
    let mut across = vec![[0., 0.]; n];
    for step in 0..5 {
        let moved: Vec<(Point, Point)> = (0..n).map(|i| {
            // weight, and the weighted sums of x, y, xx, xy and yy
            let mut sum = [0.; 6];
            for z in &on {
                let u = minus(*z, on[i]);
                let far = if step == 0 { -0.5 * dot(u, u) / (h * h) } else { -0.5 * dot(u, u) / (1.85 * h).powi(2) - 1.5 * (dot(across[i], u) / h).powi(2) };
                if far > -40. {
                    let w = far.exp();
                    [1., u[0], u[1], u[0] * u[0], u[0] * u[1], u[1] * u[1]].iter().zip(&mut sum).for_each(|(x, s)| *s += w * x);
                }
            }
            let [x, y, xx, xy, yy] = [1, 2, 3, 4, 5].map(|k| sum[k] / sum[0]);
            let turn = (2. * (xy - x * y)).atan2(xx - yy - x * x + y * y) / 2.;
            let v = [-turn.sin(), turn.cos()];
            let shift = dot([x, y], v);
            ([on[i][0] + v[0] * shift, on[i][1] + v[1] * shift], v)
        }).collect();
        (on, across) = moved.into_iter().unzip();
    }
    let cost = Square::new(n, |i, j| {
        let u = minus(on[i], on[j]);
        (dot(u, u) + 6. * (dot(across[i], u).powi(2) + dot(across[j], u).powi(2))).sqrt()
    });
    Ridge { on, cost }
}

/// The cheapest tree that connects all points, with its shortest steps first.
fn tree(cost: &Square) -> Vec<(f64, usize, usize)> {
    let mut best: Vec<(f64, usize)> = cost.row(0).iter().map(|&c| (c, 0)).collect();
    let mut left: Vec<usize> = (1..cost.n).collect();
    let mut out = vec![];
    while !left.is_empty() {
        let k = (0..left.len()).min_by(|&a, &b| best[left[a]].0.total_cmp(&best[left[b]].0)).unwrap();
        let i = left.swap_remove(k);
        out.push((best[i].0, best[i].1, i));
        let row = cost.row(i);
        left.iter().for_each(|&j| if row[j] < best[j].0 { best[j] = (row[j], i) });
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

/// Join the two groups that add least to the squared distances from the middle of their group,
/// until only so many are left (Ward).
fn ward(points: &[Point], groups: usize) -> Vec<usize> {
    let n = points.len();
    let mut d = Square::new(n, |i, j| { let u = minus(points[i], points[j]); dot(u, u) });
    let mut size = vec![1.; n];
    let mut ids: Vec<usize> = (0..n).collect();
    let mut alive = ids.clone();
    while alive.len() > groups {
        let mut least = (f64::INFINITY, 0, 0);
        for (k, &i) in alive.iter().enumerate() {
            let row = d.row(i);
            alive[..k].iter().for_each(|&j| if row[j] < least.0 { least = (row[j], j, i) });
        }
        let (between, a, b) = least;
        alive.retain(|&k| k != b);
        for &k in alive.iter().filter(|&&k| k != a) {
            let new = ((size[k] + size[a]) * d.values[k * n + a] + (size[k] + size[b]) * d.values[k * n + b] - size[k] * between) / (size[k] + size[a] + size[b]);
            d.values[k * n + a] = new;
            d.values[a * n + k] = new;
        }
        size[a] += size[b];
        ids.iter_mut().for_each(|id| if *id == b { *id = a });
    }
    renumbered(&ids)
}

// ------------------------------------------------------------------ the experts

/// Where the shortest steps leave the same number of large groups for longest, by the ratio of the
/// steps. A group is large if it has a tenth of all points, and the large ones have to have nine
/// tenths together. All points in one group if there are never two.
fn cut(n: usize, steps: &[(f64, usize, usize)]) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..n).collect();
    let mut size = vec![1; n];
    let (mut last, mut start, mut longest) = (0, 0., 1.);
    let (mut held, mut out) = (vec![0; n], vec![0; n]);
    for &(step, i, j) in steps {
        let (a, b) = (ids[i], ids[j]);
        ids.iter_mut().for_each(|id| if *id == b { *id = a });
        size[a] += std::mem::take(&mut size[b]);
        let large: Vec<usize> = size.iter().copied().filter(|&s| 10 * s >= n).collect();
        let now = if 10 * large.iter().sum::<usize>() >= 9 * n { large.len() } else { 0 };
        if now != last {
            if last >= 2 && step / start > longest {
                longest = step / start;
                out.clone_from(&held);
            }
            (last, start) = (now, step);
        }
        if now >= 2 {
            held.clone_from(&ids);
        }
    }
    out
}

/// Give small groups to the nearest large one. One group if too few points are in large ones.
fn cleaned(ids: &[usize], d: &Square) -> Vec<usize> {
    let ids = renumbered(ids);
    let mut size = vec![0; count(&ids)];
    ids.iter().for_each(|&id| size[id] += 1);
    let keep: Vec<usize> = (0..ids.len()).filter(|&i| 10 * size[ids[i]] >= ids.len()).collect();
    if 10 * keep.len() < 9 * ids.len() {
        return vec![0; ids.len()];
    }
    let near = |i: usize| *keep.iter().min_by(|&&a, &&b| d.row(i)[a].total_cmp(&d.row(i)[b])).unwrap();
    renumbered(&(0..ids.len()).map(|i| ids[if 10 * size[ids[i]] >= ids.len() { i } else { near(i) }]).collect::<Vec<_>>())
}

/// Linkage with a distance that is short along the points around a point and long across them.
fn covariance(points: &[Point], d: &Square) -> Square {
    let inverse: Vec<[f64; 3]> = (0..points.len()).map(|i| {
        let near: Vec<Point> = d.nearest(i, 17).into_iter().map(|j| points[j]).collect();
        let [xx, xy, yy] = spread(&near);
        let more = 0.025 * (xx + yy);
        let det = (xx + more) * (yy + more) - xy * xy;
        [(yy + more) / det, -xy / det, (xx + more) / det]
    }).collect();
    Square::new(points.len(), |i, j| {
        let u = minus(points[i], points[j]);
        let [a, b, c] = [0, 1, 2].map(|k| (inverse[i][k] + inverse[j][k]) / 2.);
        (a * u[0] * u[0] + 2. * b * u[0] * u[1] + c * u[1] * u[1]).sqrt()
    })
}

/// The sums of xx, xy and yy around the middle.
fn spread(points: &[Point]) -> [f64; 3] {
    let n = points.len() as f64;
    let mid = [0, 1].map(|k| points.iter().map(|p| p[k]).sum::<f64>() / n);
    points.iter().map(|&p| minus(p, mid)).fold([0.; 3], |s, u| [s[0] + u[0] * u[0], s[1] + u[0] * u[1], s[2] + u[1] * u[1]])
}

/// Turn a line through the middle as the radius grows, so that it meets few points, and take its
/// two sides. This can only ever say two groups, or one if a line through points at random angles
/// does as well more than 5 times out of 100. It is made for spirals with two arms.
fn polar(points: &[Point], random: &mut ChaCha8Rng) -> Vec<usize> {
    let n = points.len() as f64;
    let mid = [0, 1].map(|k| points.iter().map(|p| p[k]).sum::<f64>() / n);
    let from: Vec<Point> = points.iter().map(|&p| minus(p, mid)).collect();
    let most = from.iter().map(|&u| dot(u, u).sqrt()).fold(0., f64::max);
    let radius: Vec<f64> = from.iter().map(|&u| dot(u, u).sqrt() / most).collect();
    let angle: Vec<f64> = from.iter().map(|u| u[1].atan2(u[0])).collect();
    let (least, line) = rotating(&radius, &angle);
    let as_low = (0..99).filter(|_| rotating(&radius, &radius.iter().map(|_| 2. * PI * random.random::<f64>()).collect::<Vec<_>>()).0 <= least).count();
    if as_low >= 5 {
        return vec![0; points.len()];
    }
    let at = |r: f64| {
        let x = (r * RINGS as f64 - 0.5).clamp(0., RINGS as f64 - 1.);
        let k = (x as usize).min(RINGS - 2);
        line[k] + (x - k as f64) * (line[k + 1] - line[k])
    };
    radius.iter().zip(&angle).map(|(&r, a)| usize::from((a - at(r)).sin() > 0.)).collect()
}

const RINGS: usize = 32;
const ANGLES: usize = 90;

/// The least mean density along a line that turns, and its angle in each ring.
fn rotating(radius: &[f64], angle: &[f64]) -> (f64, Vec<f64>) {
    let mut seen = vec![[0.; ANGLES]; RINGS];
    for (r, a) in radius.iter().zip(angle) {
        let slot = |x: f64, of: usize| ((x * of as f64) as usize).min(of - 1);
        seen[slot(*r, RINGS)][slot(a.rem_euclid(PI) / PI, ANGLES)] += (RINGS * ANGLES) as f64 / radius.len() as f64;
    }
    let bell = |width: f64| -> Vec<(i32, f64)> {
        let reach = (4. * width + 0.5) as i32;
        let all: Vec<(i32, f64)> = (-reach..=reach).map(|k| (k, (-0.5 * (k as f64 / width).powi(2)).exp())).collect();
        let sum: f64 = all.iter().map(|w| w.1).sum();
        all.into_iter().map(|(k, w)| (k, w / sum)).collect()
    };
    let (wide, narrow) = (bell(4.), bell(1.));
    let turned: Vec<Vec<f64>> = seen.iter().map(|row| (0..ANGLES as i32).map(|a| wide.iter().map(|&(k, w)| w * row[(a + k).rem_euclid(ANGLES as i32) as usize]).sum()).collect()).collect();
    // beyond the first and the last ring it is as in a mirror
    let ring = |r: i32| (if r < 0 { -1 - r } else if r >= RINGS as i32 { 2 * RINGS as i32 - 1 - r } else { r }) as usize;
    let smooth: Vec<Vec<f64>> = (0..RINGS as i32).map(|r| (0..ANGLES).map(|a| narrow.iter().map(|&(k, w)| w * turned[ring(r + k)][a]).sum()).collect()).collect();
    let penalty: Vec<f64> = (0..ANGLES).map(|k| 0.002 * (k.min(ANGLES - k) as f64).powi(2)).collect();
    let mut score = smooth[0].clone();
    let mut back = vec![];
    for row in &smooth[1..] {
        let from: Vec<(usize, f64)> = (0..ANGLES).map(|a| {
            score.iter().enumerate().fold((0, f64::INFINITY), |best, (b, s)| { let x = s + penalty[a.abs_diff(b)]; if x < best.1 { (b, x) } else { best } })
        }).collect();
        score = from.iter().zip(row).map(|(f, x)| f.1 + x).collect();
        back.push(from);
    }
    let end = (0..ANGLES).min_by(|&a, &b| score[a].total_cmp(&score[b])).unwrap();
    let mut path = vec![end];
    back.iter().rev().for_each(|from| path.push(from[path[path.len() - 1]].0));
    path.reverse();
    // a line is the same after half a turn, so go the short way from ring to ring
    let mut line = vec![path[0] as f64 + 0.5];
    for w in path.windows(2) {
        let (half, step) = (ANGLES as f64 / 2., w[1] as f64 - w[0] as f64);
        line.push(line[line.len() - 1] + (step + half).rem_euclid(ANGLES as f64) - half);
    }
    (score[end] / RINGS as f64, line.into_iter().map(|a| a * PI / ANGLES as f64).collect())
}

// ------------------------------------------------------------------ what is seen of a cloud

/// Everything that is worked out from the points alone.
struct Look {
    ridge: Ridge,
    /// For each point the direction of the curve there, and how round the points around it are.
    along: Vec<(Point, f64)>,
    /// The groups of each expert. With one group it has nothing to say.
    experts: Vec<Vec<usize>>,
    /// The fragment of each point, numbered as they first appear.
    fragments: Vec<usize>,
}

/// `random` is for the polar expert. Without it there is none.
fn look(points: &[Point], random: Option<&mut ChaCha8Rng>) -> Outcome<Look> {
    let fragments = manifest()?["search"]["fragments"].as_u64().unwrap_or(0) as usize;
    if fragments < 3 || points.len() < 2 * fragments {
        return refuse(Code::Unsupported, format!("{} points are too few for {fragments} fragments", points.len()));
    }
    let ridge = ridge(points);
    let d = distances(points);
    let by = |cost: &Square| cleaned(&cut(points.len(), &tree(cost)), &d);
    let mut experts = vec![by(&d), by(&covariance(points, &d)), by(&ridge.cost)];
    experts.extend(random.map(|random| cleaned(&polar(points, random), &d)));
    let on = distances(&ridge.on);
    let along = (0..points.len()).map(|i| {
        let [xx, xy, yy] = spread(&on.nearest(i, 14).into_iter().map(|j| ridge.on[j]).collect::<Vec<_>>());
        let turn = (2. * xy).atan2(xx - yy) / 2.;
        let (mid, half) = ((xx + yy) / 2., (((xx - yy) / 2.).powi(2) + xy * xy).sqrt());
        ([turn.cos(), turn.sin()], (mid - half).max(0.) / (mid + half + 1e-10))
    }).collect();
    let fragments = ward(&ridge.on, fragments);
    Ok(Look { ridge, along, experts, fragments })
}

/// Two groups that are close, the shortest step between them, and what can be seen there.
struct Bridge {
    groups: [usize; 2],
    ends: [usize; 2],
    sight: Vec<f64>,
}

/// The shortest step between any two groups, if it is one of the three shortest of one of them:
/// the two groups, and the two points.
fn near(cost: &Square, groups: &[usize]) -> Vec<([usize; 2], [usize; 2])> {
    let k = count(groups);
    let mut short = vec![(f64::INFINITY, 0, 0); k * k];
    for i in 0..groups.len() {
        let row = cost.row(i);
        for j in i + 1..groups.len() {
            let (a, b) = (groups[i].min(groups[j]), groups[i].max(groups[j]));
            if a != b && row[j] < short[a * k + b].0 {
                short[a * k + b] = (row[j], i, j);
            }
        }
    }
    let mut order: Vec<usize> = (0..k * k).filter(|&at| short[at].0 < f64::INFINITY).collect();
    order.sort_by(|&a, &b| short[a].0.total_cmp(&short[b].0));
    let mut has = vec![0; k];
    order.retain(|&at| {
        let (a, b) = (at / k, at % k);
        has[a] += 1;
        has[b] += 1;
        has[a] <= 3 || has[b] <= 3
    });
    order.into_iter().map(|at| ([at / k, at % k], [short[at].1, short[at].2])).collect()
}

fn bridges(look: &Look, groups: &[usize]) -> Vec<Bridge> {
    // which part of each group an expert has in each of its own groups
    let shares: Vec<Option<Vec<Vec<f64>>>> = look.experts.iter().map(|ids| (count(ids) > 1).then(|| {
        let mut out = vec![vec![0.; count(ids)]; count(groups)];
        groups.iter().zip(ids).for_each(|(&g, &id)| out[g][id] += 1.);
        out.iter().map(|row| row.iter().map(|n| n / row.iter().sum::<f64>()).collect()).collect()
    })).collect();
    near(&look.ridge.cost, groups).into_iter().map(|([a, b], [i, j])| {
        let u = minus(look.ridge.on[j], look.ridge.on[i]);
        let far = dot(u, u).sqrt();
        let u = u.map(|x| x / (far + 1e-10));
        let ((s, round_s), (t, round_t)) = (look.along[i], look.along[j]);
        let (x, y) = (dot(s, u).abs(), dot(t, u).abs());
        let mut sight = vec![far, look.ridge.cost.row(i)[j], x.min(y), x.max(y), dot(s, t).abs(), round_s + round_t];
        for (ids, shares) in look.experts.iter().zip(&shares) {
            sight.extend(match shares {
                Some(s) => [f64::from(u8::from(ids[i] == ids[j])), s[a].iter().zip(&s[b]).map(|(x, y)| x * y).sum()],
                None => [0.5, 0.5],
            });
        }
        Bridge { groups: [a, b], ends: [i, j], sight }
    }).collect()
}

/// Join pairs with the best score first. Each group is in one pair at most, only scores of at
/// least `from` count, and at least `left` groups stay. `None` if nothing is joined.
fn joined(groups: &[usize], bridges: &[Bridge], scores: &[f64], from: f64, left: usize) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..scores.len()).filter(|&k| scores[k] >= from).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut to: Vec<usize> = (0..count(groups)).collect();
    let (mut used, mut free) = (vec![false; to.len()], to.len().saturating_sub(left));
    for [a, b] in order.into_iter().map(|k| bridges[k].groups) {
        if free > 0 && !used[a] && !used[b] {
            (used[a], used[b], to[b]) = (true, true, a);
            free -= 1;
        }
    }
    used.contains(&true).then(|| renumbered(&groups.iter().map(|&g| to[g]).collect::<Vec<_>>()))
}

// ------------------------------------------------------------------ trees

/// Many trees, each with cuts at random places. At each branch some numbers are tried, each with one
/// random cut, and the one that leaves the least squared error is taken. The answer is the mean.
struct Forest(Vec<Vec<Branch>>);

struct Branch {
    /// Which number is looked at, where it is cut, and where the two sides are. The second side is
    /// right after the first. 0 for a leaf.
    number: usize,
    cut: f64,
    next: usize,
    value: f64,
}

const LEAF: usize = 5;

impl Forest {
    fn grow(rows: &[&[f64]], want: &[f64], trees: usize, tries: usize, random: &mut ChaCha8Rng) -> Self {
        let columns: Vec<Vec<f64>> = (0..rows[0].len()).map(|f| rows.iter().map(|row| row[f]).collect()).collect();
        Self((0..trees).map(|_| Self::one(&columns, want, tries, random)).collect())
    }

    fn one(columns: &[Vec<f64>], want: &[f64], tries: usize, random: &mut ChaCha8Rng) -> Vec<Branch> {
        let mut order: Vec<usize> = (0..want.len()).collect();
        let mut numbers: Vec<usize> = (0..columns.len()).collect();
        let mut out = vec![Branch { number: 0, cut: 0., next: 0, value: 0. }];
        let mut todo = vec![(0, 0, want.len())];
        while let Some((at, from, to)) = todo.pop() {
            let some = &mut order[from..to];
            let own: Vec<f64> = some.iter().map(|&i| want[i]).collect();
            let (n, total) = (own.len() as f64, own.iter().sum::<f64>());
            out[at].value = total / n;
            if own.len() < 2 * LEAF || own.iter().all(|y| *y == own[0]) {
                continue;
            }
            let (mut best, mut tried) = ((0., 0, 0.), 0);
            for k in 0..numbers.len() {
                if tried == tries {
                    break;
                }
                let other = random.random_range(k..numbers.len());
                numbers.swap(k, other);
                let f = numbers[k];
                let here: Vec<f64> = some.iter().map(|&i| columns[f][i]).collect();
                let (low, high) = here.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
                if low == high {
                    continue;
                }
                tried += 1;
                let cut = low + (high - low) * random.random::<f64>();
                let (mut left, mut sum) = (0., 0.);
                for (x, y) in here.iter().zip(&own) {
                    let on = f64::from(u8::from(*x <= cut));
                    left += on;
                    sum += on * y;
                }
                let gain = sum * sum / left + (total - sum).powi(2) / (n - left);
                if left >= LEAF as f64 && n - left >= LEAF as f64 && gain > best.0 {
                    best = (gain, f, cut);
                }
            }
            let (gain, number, cut) = best;
            if gain == 0. {
                continue;
            }
            some.sort_by_key(|&i| columns[number][i] > cut);
            let middle = from + some.partition_point(|&i| columns[number][i] <= cut);
            let next = out.len();
            out[at] = Branch { number, cut, next, value: out[at].value };
            out.extend([0, 1].map(|_| Branch { number: 0, cut: 0., next: 0, value: 0. }));
            todo.extend([(next + 1, middle, to), (next, from, middle)]);
        }
        out
    }

    fn at(&self, row: &[f64]) -> f64 {
        let one = |tree: &Vec<Branch>| {
            let mut at = 0;
            while tree[at].next > 0 {
                at = tree[at].next + usize::from(row[tree[at].number] > tree[at].cut);
            }
            tree[at].value
        };
        self.0.iter().map(one).sum::<f64>() / self.0.len() as f64
    }
}

// ------------------------------------------------------------------ hidden points

/// How long the way between two points is along the cheapest tree, if all its steps are short.
fn ways(ridge: &Ridge) -> Square {
    let n = ridge.on.len();
    let mut next = vec![vec![]; n];
    for (step, i, j) in tree(&ridge.cost) {
        if step < 0.14 {
            next[i].push((step, j));
            next[j].push((step, i));
        }
    }
    let mut out = Square { n, values: vec![f64::INFINITY; n * n] };
    for from in 0..n {
        let mut todo = vec![(0., from)];
        while let Some((far, i)) = todo.pop() {
            out.values[from * n + i] = far;
            todo.extend(next[i].iter().filter(|(_, j)| out.values[from * n + j] == f64::INFINITY).map(|&(step, j)| (far + step, j)));
        }
    }
    out
}

/// Two points are connected if the way between them is shorter than this.
const CLOSE: f64 = 0.45;

/// Six times the points without a tenth of them. What is hidden is in patches: ten small ones, two,
/// or one, twice each.
fn without_some(points: &[Point], random: &mut ChaCha8Rng) -> Vec<Vec<usize>> {
    let (n, d) = (points.len(), distances(points));
    [10, 2, 1, 10, 2, 1].iter().map(|patches| {
        let mut kept: Vec<usize> = (0..n).collect();
        for patch in 0..*patches {
            let size = (patch + 1) * (n / 10) / patches - patch * (n / 10) / patches;
            let row = d.row(kept[random.random_range(0..kept.len())]);
            kept.sort_by(|&a, &b| row[a].total_cmp(&row[b]));
            kept.drain(..size);
        }
        kept.sort();
        kept
    }).collect()
}

/// For fragments that are close, what is seen and whether the two are connected once the hidden
/// points are back. After each round what is connected is joined, so larger ones are there too.
/// No truth is used.
fn lessons(points: &[Point], random: &ChaCha8Rng, with_polar: bool) -> Outcome<Vec<(Vec<f64>, f64)>> {
    let back = ways(&ridge(points));
    let (mut hide, mut turn) = (stream(random, HIDE), stream(random, POLAR + 1));
    let mut out = vec![];
    for kept in without_some(points, &mut hide) {
        let look = look(&kept.iter().map(|&i| points[i]).collect::<Vec<_>>(), with_polar.then_some(&mut turn))?;
        let mut groups = look.fragments.clone();
        while count(&groups) > 2 {
            let some = bridges(&look, &groups);
            let far: Vec<f64> = some.iter().map(|b| back.row(kept[b.ends[0]])[kept[b.ends[1]]]).collect();
            out.extend(some.iter().zip(&far).map(|(b, &far)| (b.sight.clone(), f64::from(u8::from(far < CLOSE)))));
            let scores: Vec<f64> = far.iter().map(|far| -far).collect();
            let Some(next) = joined(&groups, &some, &scores, -CLOSE, 2) else { break };
            groups = next;
        }
    }
    Ok(out)
}

/// Is a fragment connected with another one? One answer for each pair that was close in one of six
/// clouds without a tenth of the points, once the hidden points are back. If they do not agree, most
/// of them decide, and "no" if as many say so.
///
/// The fragments that ask have not seen the hidden points. The candidates have, as they come from
/// the whole cloud.
fn answers(points: &[Point], look: &Look, random: &ChaCha8Rng) -> Vec<([usize; 2], bool)> {
    let back = ways(&look.ridge);
    let mut votes = BTreeMap::<[usize; 2], i32>::new();
    for kept in without_some(points, &mut stream(random, HIDE)) {
        let ridge = ridge(&kept.iter().map(|&i| points[i]).collect::<Vec<_>>());
        let own = ward(&ridge.on, count(&look.fragments));
        for (_, ends) in near(&ridge.cost, &own) {
            let [i, j] = ends.map(|i| kept[i]);
            let (a, b) = (look.fragments[i], look.fragments[j]);
            if a != b {
                *votes.entry([a.min(b), a.max(b)]).or_default() += if back.row(i)[j] < CLOSE { 1 } else { -1 };
            }
        }
    }
    votes.into_iter().map(|(pair, n)| (pair, n > 0)).collect()
}

// ------------------------------------------------------------------ one cloud before a choice

/// The fragments of one cloud, how likely those that are close belong together, and the greedy way
/// to join them. All partitions are about the fragments from here on.
struct Start<'a> {
    look: &'a Look,
    sizes: Vec<u64>,
    bridges: Vec<Bridge>,
    chances: Vec<f64>,
    /// For each expert how many points of each fragment are in each of its groups.
    experts: Vec<Vec<Vec<f64>>>,
    greedy: History<'a>,
}

fn start<'a>(look: &'a Look, quotient: &'a Quotient, relation: &Forest) -> Start<'a> {
    let blocks = quotient.blocks();
    let bridges = bridges(look, &look.fragments);
    Start {
        look,
        sizes: quotient.sizes(),
        chances: bridges.iter().map(|b| relation.at(&b.sight).clamp(0.005, 0.995)).collect(),
        bridges,
        experts: look.experts.iter().map(|ids| inside(&look.fragments, ids)).collect(),
        greedy: History { steps: join(look, relation, 0.5, 1).into_iter().map(|ids| Information::by(blocks, |i| ids[i])).collect(), stream: None },
    }
}

/// How many points of each fragment are in each group.
fn inside(fragments: &[usize], groups: &[usize]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.; count(groups)]; count(fragments)];
    fragments.iter().zip(groups).for_each(|(&f, &g)| out[f][g] += 1.);
    out
}

/// Look at the groups again after each round, and join those that most likely belong together.
fn join(look: &Look, relation: &Forest, from: f64, left: usize) -> Vec<Vec<usize>> {
    let mut steps: Vec<Vec<usize>> = vec![(0..count(&look.fragments)).collect()];
    loop {
        let now = &steps[steps.len() - 1];
        let groups: Vec<usize> = look.fragments.iter().map(|&f| now[f]).collect();
        let some = bridges(look, &groups);
        let scores: Vec<f64> = some.iter().map(|b| relation.at(&b.sight)).collect();
        // The groups of points and of fragments have equal numbers, as both are in order.
        let Some(next) = joined(&groups, &some, &scores, from, left) else { return steps };
        let mut of = vec![0; now.len()];
        look.fragments.iter().zip(next).for_each(|(&f, g)| of[f] = g);
        steps.push(of);
    }
}

impl Start<'_> {
    /// The log of the chance that all fragments that are close are together or apart as they are
    /// here, if each pair were on its own. They are not, so this is only a score.
    fn relations(&self, ids: &[usize]) -> f64 {
        self.bridges.iter().zip(&self.chances).map(|(b, p)| if ids[b.groups[0]] == ids[b.groups[1]] { p.ln() } else { (-p).ln_1p() }).sum()
    }

    /// What the learned score sees of a partition. The first [`SIZES`] are the number of groups, how
    /// large the largest three are, and the chance that two points are together.
    fn sight(&self, ids: &[usize]) -> Vec<f64> {
        let n: f64 = self.sizes.iter().sum::<u64>() as f64;
        let mut size = vec![0.; count(ids)];
        ids.iter().zip(&self.sizes).for_each(|(&g, &s)| size[g] += s as f64);
        let square: f64 = size.iter().map(|s| s * s).sum();
        size.sort_by(|a, b| b.total_cmp(a));
        size.resize(size.len().max(3), 0.);
        let mut out = vec![count(ids) as f64, size[0] / n, size[1] / n, size[2] / n, square / n / n, self.relations(ids)];
        let together: Vec<bool> = self.bridges.iter().map(|b| ids[b.groups[0]] == ids[b.groups[1]]).collect();
        // the chance, both lengths, the smaller of the two angles, and the angle between the two
        for number in [None, Some(0), Some(1), Some(2), Some(4)] {
            let value = |k: usize| number.map_or(self.chances[k], |f| self.bridges[k].sight[f]);
            for side in [true, false] {
                let (mut most, mut least, mut sum, mut all) = (0f64, 1f64, 0., 0.);
                for k in (0..together.len()).filter(|&k| together[k] == side) {
                    let x = value(k);
                    (most, least, sum, all) = (most.max(x), least.min(x), sum + x, all + 1.);
                }
                out.extend([most, least, sum / f64::max(all, 1.)]);
            }
        }
        for expert in &self.experts {
            let both: f64 = common(ids, expert).iter().flatten().map(|c| c * c).sum::<f64>() - n;
            let own: f64 = (0..expert[0].len()).map(|g| expert.iter().map(|row| row[g]).sum::<f64>().powi(2)).sum();
            out.extend([both / (square - n).max(1.), both / (own - n).max(1.) * own / (n * n)]);
        }
        out
    }
}

/// How many of the numbers in [`Start::sight`] are about count and size. The others are not blind to the
/// count: if all is one block, for example, no pair is apart.
const SIZES: usize = 5;

// ------------------------------------------------------------------ candidates

/// How the candidates are found, from the manifest.
struct Search {
    budget: Budget,
    histories: usize,
    noise: f64,
}

fn search() -> Outcome<Search> {
    let all = &manifest()?["search"];
    let (Some(histories), Some(noise)) = (all["histories"].as_u64(), all["noise"].as_f64()) else { return refuse(Code::Malformed, "the manifest has no search") };
    Ok(Search { budget: serde_json::from_value(all["budget"].clone())?, histories: histories as usize, noise })
}

struct Pool<'a> {
    /// Different ones, in the order of a [`Family`].
    found: Found<'a>,
    proposed: u64,
    histories: u64,
}

/// The candidates.
///
/// | name | what |
/// |---|---|
/// | `histories` | the greedy history and others from the fragments on |
/// | `coarsenings` | all coarsenings of the end of the greedy history |
/// | `prefixes` | its steps |
/// | `one history` | both of these: stop earlier or join more, but never join otherwise |
///
/// If there are more coarsenings than the budget allows, histories from the end of the greedy one
/// take their place, under the same budget. `others` is how many histories there are besides the greedy
/// one, if not as many as the manifest says.
fn pool<'a>(start: &Start<'a>, name: &str, others: Option<usize>, relation: &Forest, random: &ChaCha8Rng) -> Outcome<Pool<'a>> {
    let Search { budget, histories, noise } = search()?;
    let histories = others.unwrap_or(histories);
    let proposals = Proposals { random, histories, noise };
    let score = |p: f64| { let p = p.clamp(0.005, 0.995); (p / (1. - p)).ln() };
    let steps = &start.greedy.steps;
    let (mut found, mut proposed, histories) = match name {
        "histories" => {
            let joins: Vec<Join> = start.bridges.iter().zip(&start.chances).map(|(b, &p)| Join { blocks: b.groups, score: score(p) }).collect();
            let all = compete(&start.greedy, &joins, &proposals, &budget)?;
            (ends(&all)?, all.proposed, all.all.len())
        }
        "coarsenings" | "one history" => {
            let end = steps.last().expect("it has a first step").clone();
            let all = coarsenings(&end, &budget);
            if all.reach.kind == Kind::Exhaustive {
                let n = all.partitions.len();
                (Found { reach: Reach::new(Kind::Exhaustive, "all coarsenings of the greedy partition"), ..all }, n as u64, 0)
            } else {
                let groups: Vec<usize> = start.look.fragments.iter().map(|&f| end.group()[f]).collect();
                let joins: Vec<Join> = bridges(start.look, &groups).iter().map(|b| Join { blocks: b.groups, score: score(relation.at(&b.sight)) }).collect();
                let all = compete(&History { steps: vec![end], stream: None }, &joins, &proposals, &budget)?;
                let found = ends(&all)?;
                (Found { reach: Reach::new(found.reach.kind, "coarsenings of the greedy partition"), ..found }, all.proposed, all.all.len())
            }
        }
        "prefixes" => (Found { partitions: steps.clone(), reach: Reach::new(Kind::Exhaustive, "the steps of the greedy history") }, steps.len() as u64, 1),
        _ => return refuse(Code::Unsupported, format!("there are no candidates `{name}`")),
    };
    if name == "one history" {
        found.partitions.extend_from_slice(steps);
        found.reach.domain = format!("the steps of the greedy history and {}", found.reach.domain);
        proposed += steps.len() as u64;
    }
    // The number of times that one was found must not count.
    let (reach, ones) = (found.reach.clone(), vec![rat_int(1); found.partitions.len()]);
    let (family, _) = Family::on_histories("found", found, &ones)?;
    Ok(Pool { found: Found { partitions: family.partitions().to_vec(), reach }, proposed, histories: histories as u64 })
}

// ------------------------------------------------------------------ what is learned

/// What comes from the clouds of `train`.
struct Taught {
    /// The chance that two fragments are connected.
    relation: Forest,
    /// How good a partition is, by its [`Start::sight`]. Only if a way needs it.
    quality: Option<Forest>,
    /// For each number of groups how good the partition with the best relations was.
    counts: Vec<f64>,
}

/// Which clouds are learned from, and what is seen of them.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Course {
    /// With the polar expert.
    polar: bool,
    /// The clouds that it is taught on: nothing for those of `train`, `two arms` for those of them with
    /// two arms, as in the pilot, or a name from `later`.
    on: String,
    /// Whether to learn how good a partition is, and if so, whether the count and the sizes are seen.
    quality: Option<bool>,
    counts: bool,
}

const RELATION_TREES: usize = 60;
const QUALITY_TREES: usize = 80;

/// What was learned in this process. It is the same for every cloud and takes most of the time.
static TAUGHT: Mutex<BTreeMap<Course, Arc<Taught>>> = Mutex::new(BTreeMap::new());

fn taught(course: &Course) -> Outcome<Arc<Taught>> {
    let mut known = TAUGHT.lock().unwrap_or_else(|broken| broken.into_inner());
    if let Some(taught) = known.get(course) {
        return Ok(taught.clone());
    }
    let new = Arc::new(teach(course)?);
    known.insert(course.clone(), new.clone());
    Ok(new)
}

fn teach(course: &Course) -> Outcome<Taught> {
    let mut clouds = vec![];
    let two_arms = course.on == "two arms";
    for id in cases(if two_arms || course.on.is_empty() { "train" } else { &course.on })? {
        let case = Case::read(&id)?;
        if case.family == "cloud" && (!two_arms || case.shape == "arms2") {
            let (random, cloud) = (case.random()?, cloud(&case)?);
            let rows = lessons(&cloud.points, &random, course.polar)?;
            clouds.push((random, cloud, rows));
        }
    }
    let Some(first) = clouds.first() else { return refuse(Code::Malformed, "there are no clouds to learn from") };
    let mut random = stream(&first.0, TREES);
    let mut relation = |left_out: usize| {
        let some: Vec<&(Vec<f64>, f64)> = clouds.iter().enumerate().filter(|(k, _)| *k != left_out).flat_map(|(_, c)| &c.2).collect();
        let (rows, want): (Vec<&[f64]>, Vec<f64>) = some.iter().map(|(row, y)| (row.as_slice(), *y)).unzip();
        let tries = (rows[0].len() as f64).sqrt() as usize;
        Forest::grow(&rows, &want, RELATION_TREES, tries, &mut random)
    };
    let last = relation(usize::MAX);
    let (mut rows, mut want, mut best) = (vec![], vec![], vec![]);
    if course.quality.is_some() || course.counts {
        for (k, (random, cloud, _)) in clouds.iter().enumerate() {
            // The relations of a cloud are judged by what was learned from the others, as it will be
            // with a new one.
            let relation = relation(k);
            let look = look(&cloud.points, course.polar.then_some(&mut stream(random, POLAR)))?;
            let points = Space::numbered("point", cloud.points.len())?;
            let quotient = Quotient::new(Information::by(&points, |i| look.fragments[i]))?;
            let start = start(&look, &quotient, &relation);
            let truth = inside(&look.fragments, &cloud.truth);
            let mut top = BTreeMap::<usize, (f64, f64)>::new();
            for one in pool(&start, "histories", None, &relation, random)?.found.partitions {
                let (good, fit) = (ari(&common(one.group(), &truth)), start.relations(one.group()));
                let held = top.entry(one.groups()).or_insert((fit, good));
                if fit > held.0 {
                    *held = (fit, good);
                }
                if let Some(sizes) = course.quality {
                    rows.push(start.sight(one.group()).split_off(if sizes { 0 } else { SIZES }));
                    want.push(good);
                }
            }
            best.push(top);
        }
    }
    let most = best.iter().flat_map(|top| top.keys()).max().map_or(0, |k| k + 1);
    let counts = (0..most).map(|k| best.iter().filter_map(|top| top.get(&k)).map(|b| b.1).sum::<f64>() / best.len() as f64).collect();
    let quality = course.quality.map(|_| {
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        Forest::grow(&rows, &want, QUALITY_TREES, rows[0].len(), &mut stream(&clouds[0].0, TREES + 1))
    });
    Ok(Taught { relation: last, quality, counts })
}

// ------------------------------------------------------------------ a mass for each candidate

/// The model for `likelihood`, written down before anything was compared.
///
/// Prior: with each further group a partition of the pool has a [`GROUP`]th of the mass. Then each of
/// the [`answers`] is "yes" on its own with chance [`YES`]`[0]` if the two are together, and with
/// chance `YES[1]` if they are apart. `held out` has the same mass on every partition before that.
///
/// All three numbers come from the clouds of `train` alone. The chances are those of the answers by
/// the truth, in tenths and hundredths. For the prior, costs from 0 to 20 for the log of each group
/// were tried, and this is where the choice was best. The prior of the other client, a product of
/// `(s - 1)!`, came first. It was given up after it said "one group" for two clouds with pilot seeds,
/// and it is worse on `train` too: with 40 fragments it is louder than all answers together.
///
/// The answers of a cloud have points in common, so they are not on their own, and the posterior is
/// surer than it should be. It is about the partitions of the pool only.
const YES: [(i64, i64); 2] = [(4, 5), (3, 50)];
const GROUP: i64 = 10_000;

fn likelihood(ids: &[usize], answers: &[([usize; 2], bool)], prior: bool) -> Rational {
    let mut seen = [[0i32; 2]; 2];
    answers.iter().for_each(|([a, b], yes)| seen[usize::from(ids[*a] != ids[*b])][usize::from(!yes)] += 1);
    let mut out = rat_int(1);
    for ((up, down), [yes, no]) in YES.into_iter().zip(seen) {
        out *= Rational::new(up.into(), down.into()).pow(yes) * Rational::new((down - up).into(), down.into()).pow(no);
    }
    if prior { out * Rational::new(1.into(), GROUP.into()).pow(count(ids) as i32) } else { out }
}

/// A mass for each partition. All but `likelihood` are scores, and only their order means anything.
fn masses(start: &Start, taught: &Taught, score: &str, found: &Found, answers: &[([usize; 2], bool)]) -> Outcome<Vec<Rational>> {
    let all = &found.partitions;
    let float = |x: f64| Rational::from_float(x).ok_or(crate::plan::Refusal { code: Code::Malformed, why: "a score is not a number".into() });
    // the largest one is 1, and one that is too small for a float is 0
    let relations = |keep: &dyn Fn(&Information) -> bool| -> Outcome<Vec<Rational>> {
        let logs: Vec<Option<f64>> = all.iter().map(|p| keep(p).then(|| start.relations(p.group()))).collect();
        let most = logs.iter().flatten().copied().fold(f64::NEG_INFINITY, f64::max);
        logs.into_iter().map(|x| x.map_or(Ok(rat_int(0)), |x| float((x - most).exp()))).collect()
    };
    let learned = |skip: usize| -> Outcome<Vec<Rational>> {
        let Some(quality) = &taught.quality else { return refuse(Code::Malformed, "the quality of a partition was not learned") };
        all.iter().map(|p| float(quality.at(&start.sight(p.group())[skip..]).max(0.))).collect()
    };
    match score {
        "relations" => relations(&|_| true),
        "count" => {
            let worth = |p: &Information| taught.counts.get(p.groups()).copied().unwrap_or(0.);
            let most = all.iter().map(worth).fold(0., f64::max);
            relations(&|p| worth(p) == most)
        }
        "likelihood" | "least loss" | "held out" => Ok(all.iter().map(|p| likelihood(p.group(), answers, score != "held out")).collect()),
        "learned" => learned(0),
        // the number of groups of the learned choice, and then the best `relations`
        "relations at the learned count" => {
            let groups = all[largest(&learned(0)?)[0]].groups();
            relations(&|p| p.groups() == groups)
        }
        "learned without count" => learned(SIZES),
        _ => refuse(Code::Unsupported, format!("there is no score `{score}`")),
    }
}

// ------------------------------------------------------------------ one case

/// The parts of the name of a way.
struct Way<'w> {
    score: &'w str,
    pool: Option<&'w str>,
    course: Course,
    /// Take the last of equal ones and not the first. This and `others` are only for `later`.
    last: bool,
    others: Option<usize>,
}

fn read(way: &str) -> Outcome<Way<'_>> {
    let (name, on) = way.split_once(", taught on ").unwrap_or((way, ""));
    let (name, polar) = name.strip_suffix(", with polar").map_or((name, false), |name| (name, true));
    let (name, last) = name.strip_suffix(", last of a tie").map_or((name, false), |name| (name, true));
    let few = name.rsplit_once(", ").and_then(|(name, few)| Some((name, few.strip_suffix(" others").or(few.strip_suffix(" other"))?.parse().ok()?)));
    let (name, others) = few.map_or((name, None), |(name, few)| (name, Some(few)));
    let (score, pool) = name.split_once(" on ").map_or((name, None), |(score, pool)| (score, Some(pool)));
    if pool.is_none() && !["greedy", "two groups", "polar alone"].contains(&score) {
        return refuse(Code::Unsupported, format!("there is no way `{way}`"));
    }
    let quality = match score { "learned" | "relations at the learned count" => Some(true), "learned without count" => Some(false), _ => None };
    Ok(Way { score, pool, course: Course { polar, on: on.into(), quality, counts: score == "count" }, last, others })
}

/// One cloud in one way of `manifest["ways"]["cloud"]`: fills in the answer, the reach, the counts and
/// the metrics. The answer is the block number of each point.
///
/// `prepare` is the time to find the candidates, without the time to learn. `one` is the time to give
/// them their masses and to choose.
pub fn run(case: &Case, way: &str, record: &mut Record) -> Outcome<()> {
    let way = read(way)?;
    let cloud = cloud(case)?;
    let taught = if way.score == "polar alone" { None } else { Some(taught(&way.course)?) };
    let begin = Instant::now();
    let chosen = choose(&cloud.points, &case.random()?, taught.as_deref(), &way, record)?;
    let all = begin.elapsed().as_nanos() as u64;
    let one = record.times.get("one").map_or(0, |t| t[0]);
    record.times.insert("prepare".into(), vec![all - one]);
    judged(&chosen, &cloud.truth, record)
}

/// What was chosen, and from what. The partitions are about the fragments.
struct Chosen {
    /// The fragment of each point.
    fragments: Vec<usize>,
    chosen: Vec<usize>,
    /// All candidates, and the choice with every greedy join put back. Nothing if there was no pool.
    pool: Option<(Vec<Vec<usize>>, Vec<usize>)>,
}

/// The choice for one cloud, from its points alone.
fn choose(points: &[Point], random: &ChaCha8Rng, taught: Option<&Taught>, way: &Way, record: &mut Record) -> Outcome<Chosen> {
    let score = way.score;
    let mut turn = stream(random, POLAR);
    let Some(taught) = taught else {
        let fragments = cleaned(&polar(points, &mut turn), &distances(points));
        return Ok(Chosen { chosen: (0..count(&fragments)).collect(), fragments, pool: None });
    };
    let look = look(points, way.course.polar.then_some(&mut turn))?;
    let space = Space::numbered("point", points.len())?;
    let quotient = Quotient::new(Information::by(&space, |i| look.fragments[i]))?;
    let start = start(&look, &quotient, &taught.relation);
    let greedy = start.greedy.steps.last().expect("it has a first step");
    let Some(name) = way.pool else {
        let chosen = if score == "greedy" { greedy.group().to_vec() } else { join(&look, &taught.relation, 0., 2).pop().expect("it has a first step") };
        return Ok(Chosen { chosen, fragments: look.fragments, pool: None });
    };
    let Pool { found, proposed, histories } = pool(&start, name, way.others, &taught.relation, random)?;
    let begin = Instant::now();
    let real = ["likelihood", "least loss"].contains(&score);
    let asked = if real || score == "held out" { answers(points, &look, random) } else { vec![] };
    let mass = masses(&start, taught, score, &found, &asked)?;
    let (family, _) = Family::on_partitions("candidate", found, &mass)?;
    let ties = largest(family.masses());
    let mut chosen = family.partitions()[if way.last { ties[ties.len() - 1] } else { ties[0] }].clone();
    if real {
        let actions = if score == "least loss" { family.partitions() } else { std::slice::from_ref(&chosen) };
        let decision = decide(&family, actions, &start.sizes)?;
        let first = decision.actions[0];
        record.metrics.insert("expected_loss".into(), rat_f64(&decision.losses[first]));
        chosen = actions[first].clone();
    }
    record.times.insert("one".into(), vec![begin.elapsed().as_nanos() as u64]);
    let all = family.partitions().len() as u64;
    let kept = family.masses().iter().filter(|m| **m != rat_int(0)).count() as u64;
    let long = family.masses().iter().map(|m| m.numer().bits().max(m.denom().bits())).max().unwrap_or(0);
    let back = undone(&start.greedy, &chosen)?.len() as u64;
    let counts = [("proposed", proposed), ("unique", all), ("scored", all), ("retained", kept), ("histories", histories), ("longest_bits", long), ("joins_undone", back)];
    record.counts.extend(counts.map(|(name, n)| (name.to_string(), n)));
    record.reach = Some(family.reach().clone());
    record.weights = Some(if real { "posterior" } else { "score" }.into());
    let candidates = family.partitions().iter().map(|p| p.group().to_vec()).collect();
    let pool = Some((candidates, chosen.shared(greedy)?.group().to_vec()));
    Ok(Chosen { chosen: chosen.group().to_vec(), pool, fragments: look.fragments })
}

/// Hold a choice against the truth. Nothing is chosen any more here.
fn judged(done: &Chosen, truth: &[usize], record: &mut Record) -> Outcome<()> {
    let inside = inside(&done.fragments, truth);
    let good = |ids: &[usize]| ari(&common(ids, &inside));
    let (own, right, mine) = (count(&done.chosen), count(truth), good(&done.chosen));
    let groups: Vec<usize> = done.fragments.iter().map(|&f| done.chosen[f]).collect();
    let space = Space::numbered("point", truth.len())?;
    let [one, other] = [&groups[..], truth].map(|ids| Information::by(&space, |i| ids[i]));
    let mut metrics = vec![("ari", mine), ("count_error", own as f64 - right as f64), ("loss", disagreements(&one, &other, &vec![1; truth.len()])? as f64)];
    if right == 1 {
        metrics.push(("split_disk", f64::from(u8::from(own > 1))));
    }
    if let Some((candidates, greedy)) = &done.pool {
        let best = candidates.iter().map(|ids| good(ids)).fold(f64::NEG_INFINITY, f64::max);
        metrics.extend([("best_ari", best), ("regret", best - mine), ("ari_gain_of_undone", mine - good(greedy))]);
    }
    record.metrics.extend(metrics.into_iter().map(|(name, x)| (name.to_string(), x)));
    record.counts.extend([("groups".to_string(), own as u64), ("true_groups".to_string(), right as u64)]);
    // The points of a block are numbered as they first appear, as the fragments are.
    record.answer = Some(json!(one.group()));
    Ok(())
}

/// The partition where each next join is the one that adds least to the squared distances, worked
/// out from the points each time.
fn slow_ward(points: &[Point], groups: usize) -> Vec<usize> {
    let mut sets: Vec<Vec<usize>> = (0..points.len()).map(|i| vec![i]).collect();
    let around = |set: &[usize]| { let [xx, _, yy] = spread(&set.iter().map(|&i| points[i]).collect::<Vec<_>>()); xx + yy };
    while sets.len() > groups {
        let pairs = (0..sets.len()).flat_map(|b| (0..b).map(move |a| (a, b)));
        let more = |&(a, b): &(usize, usize)| around(&[&sets[a][..], &sets[b]].concat()) - around(&sets[a]) - around(&sets[b]);
        let (a, b) = pairs.min_by(|x, y| more(x).total_cmp(&more(y))).expect("there are two");
        let gone = sets.swap_remove(b);
        sets[a].extend(gone);
    }
    let mut ids = vec![0; points.len()];
    sets.iter().enumerate().for_each(|(k, set)| set.iter().for_each(|&i| ids[i] = k));
    renumbered(&ids)
}

/// The adjusted Rand index by going through all pairs of points.
fn slow_ari(a: &[usize], b: &[usize]) -> f64 {
    let (mut both, mut one, mut other, mut all) = (0., 0., 0., 0.);
    for i in 0..a.len() {
        for j in 0..i {
            let (x, y) = (f64::from(u8::from(a[i] == a[j])), f64::from(u8::from(b[i] == b[j])));
            (both, one, other, all) = (both + x * y, one + x, other + y, all + 1.);
        }
    }
    let (chance, most) = (one * other / all, (one + other) / 2.);
    if most == chance { 1. } else { (both - chance) / (most - chance) }
}

/// Check this client on small cases against slower ways, and say in a few words what was checked.
pub fn check() -> Outcome<String> {
    let mut steps = 0;
    for shape in ["arms1", "arms3", "moons", "disk"] {
        let case = Case::read(&format!("cloud/{shape}/n100/s900"))?;
        let (cloud, random) = (cloud(&case)?, case.random()?);
        let ridge = ridge(&cloud.points);
        let fragments = ward(&ridge.on, 40);
        crate::require(fragments == slow_ward(&ridge.on, 40), &format!("the fragments of {shape}"))?;
        crate::require((ari(&inside(&fragments, &cloud.truth)) - slow_ari(&fragments, &cloud.truth)).abs() < 1e-9, &format!("the index of {shape}"))?;
        // Short steps of the tree connect the same points as all steps that are as short.
        let tree = tree(&ridge.cost);
        for (k, &(most, ..)) in tree.iter().enumerate().step_by(9) {
            let groups = |some: &mut dyn Iterator<Item = (usize, usize)>| iprob_symmetry::Partition::joining(100, some);
            let all = (0..100).flat_map(|i| (0..i).map(move |j| (i, j))).filter(|&(i, j)| ridge.cost.row(i)[j] <= most);
            crate::require(groups(&mut tree[..=k].iter().map(|t| (t.1, t.2)))? == groups(&mut all.into_iter())?, &format!("the tree of {shape}"))?;
            steps += 1;
        }
        // The likelihood of a partition is the product over the answers, one by one.
        let look = look(&cloud.points, None)?;
        let asked = answers(&cloud.points, &look, &random);
        let ids: Vec<usize> = (0..40).map(|f| f % 3).collect();
        let one = |&([a, b], yes): &([usize; 2], bool)| {
            let (up, down) = YES[usize::from(ids[a] != ids[b])];
            Rational::new(if yes { up } else { down - up }.into(), down.into())
        };
        let product: Rational = asked.iter().map(one).product();
        crate::require(likelihood(&ids, &asked, false) == product, &format!("the likelihood for {shape}"))?;
        crate::require(likelihood(&ids, &asked, true) * rat_int(GROUP.pow(3)) == product, &format!("the prior for {shape}"))?;
    }
    Ok(format!("the fragments, {steps} levels of the tree, the index and the likelihood of 4 small clouds are those of slower ways"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slower_ways_agree() {
        println!("{}", check().unwrap());
    }

    #[test]
    fn a_cloud_has_its_groups_and_comes_out_the_same_again() {
        for (shape, groups) in [("arms1", 1), ("arms4", 4), ("arms3-gap", 3), ("arms2-noisy", 2), ("rings", 2), ("rings3", 3), ("moons", 2), ("disk", 1)] {
            let case = Case::read(&format!("cloud/{shape}/n120/s900")).unwrap();
            let (one, other) = (cloud(&case).unwrap(), cloud(&case).unwrap());
            assert_eq!((one.points.len(), count(&one.truth)), (120, groups), "{shape}");
            assert_eq!((one.points, one.truth), (other.points, other.truth));
        }
    }

    #[test]
    fn the_index_is_one_only_for_equal_partitions() {
        let of = |a: &[usize], b: &[usize]| ari(&inside(a, b));
        assert_eq!(of(&[0, 0, 1, 1], &[0, 0, 1, 1]), 1.);
        // one group against one group, and one group torn in two
        assert_eq!(of(&[0; 4], &[0; 4]), 1.);
        assert_eq!(of(&[0, 0, 0, 1], &[0; 4]), 0.);
        assert_eq!(of(&[0, 1, 2, 3], &[0, 1, 2, 3]), 1.);
        for (a, b) in [([0, 0, 1, 1, 2, 2], [0, 1, 1, 0, 2, 2]), ([0, 1, 0, 1, 0, 1], [0, 0, 0, 1, 1, 1])] {
            assert!((of(&a, &b) - slow_ari(&a, &b)).abs() < 1e-12);
        }
    }

    #[test]
    fn trees_learn_a_step_and_keep_to_what_they_saw() {
        let case = Case::read("cloud/arms2/n120/s900").unwrap();
        let mut random = case.random().unwrap();
        let rows: Vec<Vec<f64>> = (0..400).map(|_| (0..3).map(|_| random.random()).collect()).collect();
        let want: Vec<f64> = rows.iter().map(|row| f64::from(u8::from(row[1] > 0.5))).collect();
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let forest = Forest::grow(&rows, &want, 30, 3, &mut random);
        assert!(forest.at(&[0.5, 0.1, 0.5]) < 0.1 && forest.at(&[0.5, 0.9, 0.5]) > 0.9);
        assert!((0. ..=1.).contains(&forest.at(&[9., 9., 9.])));
        assert_eq!(Forest::grow(&rows, &vec![0.25; 400], 3, 3, &mut random).at(&[0., 0., 0.]), 0.25);
    }

    #[test]
    fn a_way_has_to_be_known() {
        let Way { score, pool, course, last, others } = read("learned without count on histories, with polar, taught on two arms").unwrap();
        assert_eq!((score, pool, course.polar, &course.on[..], course.quality, last, others), ("learned without count", Some("histories"), true, "two arms", Some(false), false, None));
        assert!(!read("greedy").unwrap().course.polar && read("best").is_err());
        assert_eq!((read("learned on histories, 1 other").unwrap().others, read("relations on coarsenings, last of a tie").unwrap().last), (Some(1), true));
        let case = Case::read("cloud/arms2/n120/s900").unwrap();
        for bad in ["learned on everything", "luck on histories"] {
            assert_eq!(run(&case, bad, &mut Record::new(&case.id, bad)).unwrap_err().code, Code::Unsupported, "{bad}");
        }
        // too few points for 40 fragments
        let small = Case::read("cloud/arms2/n60/s900").unwrap();
        assert!(run(&small, "greedy", &mut Record::new(&small.id, "greedy")).is_err());
    }

    /// What holds for every way on one small cloud, with the relations that were really learned.
    #[test]
    fn choices_keep_their_promises() {
        let taught = taught(&Course { polar: false, on: "two arms".into(), quality: None, counts: false }).unwrap();
        let case = Case::read("cloud/arms3/n200/s901").unwrap();
        let cloud = cloud(&case).unwrap();
        let done = |way: &str| {
            let mut record = Record::new(&case.id, way);
            let chosen = choose(&cloud.points, &case.random().unwrap(), Some(&taught), &read(way).unwrap(), &mut record).unwrap();
            judged(&chosen, &cloud.truth, &mut record).unwrap();
            record.check().unwrap();
            record
        };
        let ids = |r: &Record| -> Vec<usize> { serde_json::from_value(r.answer.clone().unwrap()).unwrap() };
        let points = Space::numbered("point", 200).unwrap();
        let known = |r: &Record| { let ids = ids(r); Information::by(&points, |i| ids[i]) };
        let greedy = done("greedy");
        assert_eq!(done("two groups").counts["groups"], 2);
        for score in ["relations", "likelihood", "least loss", "held out"] {
            let kept = done(&format!("{score} on coarsenings"));
            assert!(known(&greedy).tells(&known(&kept)).unwrap(), "{score}");
            assert_eq!((kept.counts["joins_undone"], kept.metrics["ari_gain_of_undone"]), (0, 0.), "{score}");
            let free = done(&format!("{score} on histories"));
            assert!(free.metrics["regret"] >= 0. && free.counts["unique"] <= free.counts["proposed"]);
            // nothing is taken back exactly if the greedy partition decides the choice
            assert_eq!(free.counts["joins_undone"] == 0, known(&greedy).tells(&known(&free)).unwrap(), "{score}");
            assert_eq!(free.weights.as_deref(), Some(if ["likelihood", "least loss"].contains(&score) { "posterior" } else { "score" }));
            assert_eq!(done(&format!("{score} on histories")).answer, free.answer);
        }
        let best = |pool: &str| done(&format!("relations on {pool}")).metrics["best_ari"];
        assert_eq!(best("one history"), best("coarsenings").max(best("prefixes")));
        // the choice with the least expected loss does not lose more than the most probable one
        for pool in ["histories", "coarsenings"] {
            assert!(done(&format!("least loss on {pool}")).metrics["expected_loss"] <= done(&format!("likelihood on {pool}")).metrics["expected_loss"]);
        }
    }
}
