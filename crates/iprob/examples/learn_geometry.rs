//! Can nearby points be recognized by where a walk from them ends up?
//! cargo run --release --example learn_geometry
//!
//! The coordinates supply the starting geometry. Neither the labels nor the
//! number of curves enter the walk or the choice of a partition. This is a
//! transductive experiment on a finite sample, not a rule for new points.
use iprob::{
    conditional_expectation, martingale_test, rat_f64, rat_int, Arrow, Filtration, Information,
    Rational, Space,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn distances(n: usize, d: impl Fn(usize, usize) -> f64) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![0.; n]; n];
    for i in 0..n {
        for j in 0..i {
            rows[i][j] = d(i, j);
            rows[j][i] = rows[i][j];
        }
    }
    rows
}

// Each point has 16 equally likely tickets. Give one to each mutual
// eight-nearest neighbor and keep the rest. Exclude ties at the ninth
// distance so a renaming of points cannot change the graph.
fn walk(d: &[Vec<f64>], steps: usize) -> Vec<Vec<u64>> {
    assert!(steps <= 15); // 16^15 paths fit in a u64.
    let n = d.len();
    let near: Vec<Vec<_>> = (0..n)
        .map(|i| {
            let mut ids: Vec<_> = (0..n).filter(|&j| j != i).collect();
            ids.sort_by(|&a, &b| d[i][a].total_cmp(&d[i][b]));
            if ids.len() > 8 {
                let limit = d[i][ids[8]];
                ids.retain(|&j| d[i][j] < limit);
            }
            ids
        })
        .collect();
    let mut rows = vec![vec![0; n]; n];
    for i in 0..n {
        rows[i][i] = 1;
    }
    for _ in 0..steps {
        let mut next = vec![vec![0; n]; n];
        for i in 0..n {
            let mut stay = 16;
            for &j in &near[i] {
                if near[j].contains(&i) {
                    stay -= 1;
                    for (a, b) in next[i].iter_mut().zip(&rows[j]) {
                        *a += b;
                    }
                }
            }
            for (a, b) in next[i].iter_mut().zip(&rows[i]) {
                *a += stay * b;
            }
        }
        rows = next;
    }
    rows
}

// Total variation is one minus the mass shared by two endpoint laws.
fn geometry(d: &[Vec<f64>], steps: usize) -> Vec<Vec<f64>> {
    let paths = walk(d, steps);
    let total = 16u64.pow(steps as u32);
    distances(d.len(), |i, j| {
        let common: u64 = paths[i]
            .iter()
            .zip(&paths[j])
            .map(|(&x, &y)| x.min(y))
            .sum();
        (total - common) as f64 / total as f64
    })
}

// Sweep the distance thresholds in order. Keep the widest additive
// interval with an unchanged partition and at least two substantial
// groups covering 90% of the sample. Small components remain separate.
fn choose<'a>(space: &'a Space, d: &[Vec<f64>]) -> Option<Information<'a>> {
    sweep(space, d, |_| {})
}

fn sweep<'a>(
    space: &'a Space,
    d: &[Vec<f64>],
    mut visit: impl FnMut(&[usize]),
) -> Option<Information<'a>> {
    let n = d.len();
    let mut edges = vec![];
    for i in 0..n {
        for j in 0..i {
            edges.push((d[i][j], i, j));
        }
    }
    edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut id: Vec<_> = (0..n).collect();
    let mut sizes = vec![1; n];
    let (mut start, mut width, mut best) = (0., 0., None);
    for (end, i, j) in edges {
        let (a, b) = (id[i], id[j]);
        if a == b {
            continue;
        }
        // Equal edge lengths represent a single threshold.
        if end > start {
            visit(&id);
        }
        let large = sizes.iter().copied().filter(|&v| 10 * v >= n);
        if end - start > width && large.clone().count() >= 2 && large.sum::<usize>() * 10 >= 9 * n {
            width = end - start;
            best = Some(Information::by(space, |i| id[i]));
        }
        for x in &mut id {
            if *x == b {
                *x = a;
            }
        }
        sizes[a] += sizes[b];
        sizes[b] = 0;
        start = end;
    }
    visit(&id);
    best
}

// Retain roughly logarithmically spaced levels, plus the chosen partition.
// The sweep merges groups, while a filtration reveals distinctions.
fn hierarchy(space: &Space, d: &[Vec<f64>]) -> iprob::Result<(Filtration, Option<usize>)> {
    let mut levels = vec![];
    let mut next = space.size();
    let chosen = sweep(space, d, |ids| {
        let groups = ids.iter().enumerate().filter(|(i, g)| *i == **g).count();
        if groups <= next {
            levels.push(Information::by(space, |i| ids[i]));
            next = (groups / 2).max(1);
        }
    });
    let selected = chosen.as_ref().map(Information::groups);
    levels.extend(chosen);
    levels.sort_by_key(Information::groups);
    levels.dedup_by_key(|q| q.groups());
    let steps = levels
        .iter()
        .map(|q| q.atoms().atoms().to_vec())
        .collect::<Vec<_>>();
    let f = Filtration::new(&steps)?;
    assert!(f.increasing());
    Ok((f, selected))
}

// Labels enter only here. These are empirical conditional means, not
// predictions on fresh data. Keep the arithmetic exact until printing.
fn audit(
    space: &Space,
    f: &Filtration,
    labels: &[bool],
) -> iprob::Result<Vec<(Rational, Rational)>> {
    let mu = Arrow::uniform(space)?.measure()?;
    let y = labels
        .iter()
        .map(|&b| rat_int(b as i64))
        .collect::<Vec<_>>();
    let mut process: Vec<Vec<Rational>> = vec![];
    let mut scores: Vec<(Rational, Rational)> = vec![];
    for atoms in f.steps() {
        let means = conditional_expectation(&mu, &y, atoms)?;
        let m: Vec<_> = (0..labels.len())
            .map(|i| means[atoms.atom_of(i)].clone())
            .collect();
        let mse = |target: &[Rational]| {
            mu.expectation(
                &m.iter()
                    .zip(target)
                    .map(|(a, b)| (a - b) * (a - b))
                    .collect::<Vec<_>>(),
            )
        };
        let loss = mse(&y);
        let gain = process.last().map_or_else(|| rat_int(0), |prev| mse(prev));
        if let Some((before, _)) = scores.last() {
            assert_eq!(before, &(&loss + &gain));
        }
        scores.push((loss, gain));
        process.push(m);
    }
    assert!(martingale_test(&mu, &process, f)?.is_martingale);
    Ok(scores)
}

// Fit a covariance ellipse to each point and its k nearest neighbors,
// including ties. Add 5% of the mean variance to each diagonal so that
// nearly collinear neighborhoods still have a finite transverse cost.
// Average the two squared Mahalanobis distances. The resulting edge
// length is symmetric but need not satisfy the triangle inequality.
fn local_covariance(x: &[[f64; 2]], d: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    assert!(k > 0 && k < x.len());
    let precision: Vec<_> = d
        .iter()
        .map(|row| {
            let mut sorted = row.clone();
            let cutoff = *sorted.select_nth_unstable_by(k, f64::total_cmp).1;
            let near: Vec<_> = x
                .iter()
                .zip(row)
                .filter(|(_, r)| **r <= cutoff)
                .map(|(p, _)| *p)
                .collect();
            let n = near.len() as f64;
            let mean = |i: usize| near.iter().map(|p| p[i]).sum::<f64>() / n;
            let (u, v) = (mean(0), mean(1));
            let (mut a, mut b, mut c) = (0., 0., 0.);
            for [s, t] in near {
                a += (s - u).powi(2) / n;
                b += (s - u) * (t - v) / n;
                c += (t - v).powi(2) / n;
            }
            let ridge = 0.025 * (a + c);
            if ridge == 0. {
                return [1., 0., 1.];
            }
            a += ridge;
            c += ridge;
            let det = a * c - b * b;
            [c / det, -b / det, a / det]
        })
        .collect();
    distances(x.len(), |i, j| {
        let u = x[i][0] - x[j][0];
        let v = x[i][1] - x[j][1];
        let cost = |[a, b, c]: [f64; 3]| a * u * u + 2. * b * u * v + c * v * v;
        ((cost(precision[i]) + cost(precision[j])) / 2.).sqrt()
    })
}

fn spirals(seed: u64) -> (Vec<[f64; 2]>, Vec<bool>) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut labels = vec![];
    let points = (0..500)
        .map(|i| {
            let y = i % 2 == 1;
            labels.push(y);
            let t = rng.random::<f64>();
            let angle = std::f64::consts::PI * (3. * t + f64::from(y));
            let r = 0.045 * (-2. * (1. - rng.random::<f64>()).ln()).sqrt();
            let a = std::f64::consts::TAU * rng.random::<f64>();
            [
                (0.14 + t) * angle.cos() + r * a.cos(),
                (0.14 + t) * angle.sin() + r * a.sin(),
            ]
        })
        .collect();
    (points, labels)
}

fn report(q: Option<Information>, labels: &[bool]) -> String {
    let Some(q) = q else { return "none".into() };
    let mut sizes = vec![[0usize; 2]; q.groups()];
    for (&g, &y) in q.group().iter().zip(labels) {
        sizes[g][y as usize] += 1;
    }
    let pair = |n: usize| (n * n - n) as f64 / 2.;
    let both: f64 = sizes.iter().flatten().map(|&v| pair(v)).sum();
    let same: f64 = sizes.iter().map(|r| pair(r[0] + r[1])).sum();
    let ones = labels.iter().filter(|&&y| y).count();
    let truth = pair(ones) + pair(labels.len() - ones);
    let expected = same * truth / pair(labels.len());
    let ari = (both - expected) / (0.5 * (same + truth) - expected);
    let big = sizes
        .iter()
        .filter(|r| 10 * (r[0] + r[1]) >= labels.len())
        .count();
    format!("{big} / {ari:.3}")
}

fn main() -> iprob::Result<()> {
    let space = Space::numbered("point", 500)?;
    println!("Large groups / adjusted Rand index. All components count in the score.");
    println!("seed     Euclidean      2 steps      4 steps      8 steps     12 steps      cov k=8     cov k=16     cov k=24     cov k=32");
    // Pass a start and count to check fresh samples, e.g. -- 5 20.
    let mut args = std::env::args().skip(1);
    let start = args
        .next()
        .map_or(0, |s| s.parse::<u64>().expect("first seed"));
    let count = args
        .next()
        .map_or(5, |s| s.parse::<u64>().expect("seed count"));
    for seed in start..start + count {
        let (x, y) = spirals(seed);
        let d = distances(x.len(), |i, j| (x[i][0] - x[j][0]).hypot(x[i][1] - x[j][1]));
        print!("{seed:4} {:>13}", report(choose(&space, &d), &y));
        for t in [2, 4, 8, 12] {
            print!(" {:>12}", report(choose(&space, &geometry(&d, t)), &y));
        }
        for k in [8, 16, 24, 32] {
            let local = local_covariance(&x, &d, k);
            print!(" {:>12}", report(choose(&space, &local), &y));
        }
        println!();
        if seed == start {
            let (f, selected) = hierarchy(&space, &local_covariance(&x, &d, 16))?;
            println!("Seed {seed}, covariance k=16. * marks the label-free choice. Empirical label means.");
            println!(" groups    squared error     gain");
            for (atoms, (loss, gain)) in f.steps().iter().zip(audit(&space, &f, &y)?) {
                let n = atoms.atoms().len();
                println!(
                    "{n:6}{}       {:.6}   {:.6}",
                    if Some(n) == selected { "*" } else { " " },
                    rat_f64(&loss),
                    rat_f64(&gain)
                );
            }
            println!(
                "Exact checks passed for refinement, martingale and squared-error decomposition."
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{Arrow, Rational};

    #[test]
    fn equal_distances_split_together() -> iprob::Result<()> {
        let s = Space::numbered("points", 4)?;
        let (f, chosen) = hierarchy(
            &s,
            &distances(4, |i, j| if i / 2 == j / 2 { 1. } else { 3. }),
        )?;
        assert_eq!(chosen, Some(2));
        assert_eq!(f.len(), 3);
        let quarter = Rational::new(1.into(), 4.into());
        let scores = audit(&s, &f, &[false, false, true, true])?;
        assert_eq!(scores[1], (rat_int(0), quarter.clone()));
        let other = audit(&s, &f, &[false, true, false, true])?;
        assert_eq!(other[1], (quarter, rat_int(0)));
        Ok(())
    }

    #[test]
    fn a_step_along_a_line_costs_less_than_a_step_across_it() {
        let x = [[-4., 0.], [-2., 0.], [0., 0.], [1., 0.], [0., 1.], [4., 0.]];
        let d = distances(x.len(), |i, j| {
            f64::hypot(x[i][0] - x[j][0], x[i][1] - x[j][1])
        });
        let local = local_covariance(&x, &d, 5);
        assert_eq!(d[2][3], d[2][4]);
        assert!(local[2][3] < local[2][4]);
        let line = [[0., 0.], [0., 0.], [1., 0.], [2., 0.]];
        let d = distances(line.len(), |i, j| f64::abs(line[i][0] - line[j][0]));
        for k in [1, 3] {
            let local = local_covariance(&line, &d, k);
            assert_eq!(local[0][1], 0.);
            assert!(local.iter().flatten().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn path_counts_agree_with_composition() -> iprob::Result<()> {
        let space = Space::numbered("point", 10)?;
        let d = distances(10, |i, j| i.abs_diff(j) as f64);
        let rows = |steps| {
            walk(&d, steps)
                .into_iter()
                .map(|r| {
                    r.into_iter()
                        .map(|x| Rational::new(x.into(), 16u64.pow(steps as u32).into()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let one = Arrow::new(&space, &space, &rows(1))?;
        let two = one.then(&one)?;
        for (i, row) in rows(2).iter().enumerate() {
            assert_eq!(two.at(i), row);
        }
        Ok(())
    }

    #[test]
    fn two_islands_and_no_tie_breaking() -> iprob::Result<()> {
        let space = Space::numbered("point", 20)?;
        let d = distances(20, |i, j| {
            if i / 10 == j / 10 {
                i.abs_diff(j) as f64
            } else {
                100.
            }
        });
        let q = choose(&space, &geometry(&d, 8)).unwrap();
        assert_eq!(q, Information::by(&space, |i| i / 10));
        assert!(choose(&space, &distances(20, |_, _| 1.)).is_none());
        Ok(())
    }
}
