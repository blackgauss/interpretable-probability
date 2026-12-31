//! CIFAR-10 spatial probe. See patch_probe.md.
use iprob::{
    network::{Export, Training},
    rat_int, Case,
};
use std::path::Path;
const N: usize = 10000;
type Patch = [i64; 16];
fn patch(x: &[u8], r: usize, c: usize) -> Patch {
    let mut f = [0; 16];
    let mut y = [[0i64; 8]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let p = (8 * r + i) * 32 + 8 * c + j;
            let a = x[p] as i64;
            let b = x[1024 + p] as i64;
            let d = x[2048 + p] as i64;
            let v = (a + 2 * b + d) / 4;
            y[i][j] = v;
            f[0] += a;
            f[1] += b;
            f[2] += d;
            f[3] += v;
            f[4] += a - b;
            f[5] += d - (a + b) / 2;
            f[6] += (a - b).abs() + (b - d).abs();
            if i > 0 {
                f[7] += (v - y[i - 1][j]).abs();
            }
            if j > 0 {
                f[8] += (v - y[i][j - 1]).abs();
            }
            f[9] += if i < 4 { v } else { -v };
            f[10] += if j < 4 { v } else { -v };
            f[11] += if (j < 4) == (i < 4) { v } else { -v };
            if i > 0 && j > 0 {
                f[12] += (v - y[i - 1][j - 1]).abs();
            }
            if i > 0 && j < 7 {
                f[13] += (v - y[i - 1][j + 1]).abs();
            }
        }
    }
    f[14] = y.iter().flatten().map(|v| (v - f[3] / 64).abs()).sum();
    f[15] = f[8] - f[7];
    for (j, value) in f.iter_mut().enumerate() {
        *value /= if j <= 3 { 512 } else { 128 };
    }
    f
}
fn read(dir: &Path, file: &str) -> (Vec<Patch>, Vec<usize>) {
    let bytes = std::fs::read(dir.join(format!("{file}.bin"))).unwrap();
    assert_eq!(bytes.len(), N * 3073);
    let mut patches = Vec::new();
    let mut labels = Vec::new();
    for record in bytes.as_chunks::<3073>().0 {
        labels.push(record[0] as usize);
        for k in 0..16 {
            patches.push(patch(&record[1..], k / 4, k % 4));
        }
    }
    (patches, labels)
}

fn target(p: &Patch, dir: usize) -> [i64; 8] {
    let cuts = if dir == 1 {
        [14, 0, -4, 14, 6, 5, 11, 0]
    } else {
        [14, 1, -4, 14, 6, 5, 12, 0]
    };
    let ids = [3, 4, 5, 6, 7, 8, 14, 15];
    std::array::from_fn(|i| i64::from(p[ids[i]] > cuts[i]))
}

fn sample(rows: &[Patch], dir: usize, n: usize, mut seed: u64, shuffle: bool) -> Vec<Case> {
    let mut pick = |n| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 24) as usize % n
    };
    let mut src = vec![];
    let mut targets = vec![];
    for _ in 0..n {
        let i = 16 * pick(10000)
            + 4 * pick(if dir == 1 { 4 } else { 3 })
            + pick(if dir == 1 { 3 } else { 4 });
        src.push(rows[i].iter().map(|&v| rat_int(v)).collect());
        targets.push(target(&rows[i + dir], dir).map(rat_int).to_vec());
    }
    if shuffle {
        for i in (1..n).rev() {
            targets.swap(i, pick(i + 1));
        }
    }
    src.into_iter().zip(targets).collect::<Vec<_>>()
}
// Numerical diagnostic only. Solve (XᵀX + I)W = XᵀY for all ten labels
// by elimination without pivoting (the regularized Gram matrix is SPD).
fn probe(name: &str, mut x: Vec<Vec<f64>>, labels: &[usize]) {
    let d = x[0].len();
    let mut mean = vec![0.; d];
    for row in &x[..N] {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v / N as f64;
        }
    }
    let mut sd = vec![0.; d];
    for row in &x[..N] {
        for ((s, v), m) in sd.iter_mut().zip(row).zip(&mean) {
            *s += (v - m).powi(2) / N as f64;
        }
    }
    for s in &mut sd {
        *s = s.sqrt() + 1e-6;
    }
    for row in &mut x {
        for ((v, m), s) in row.iter_mut().zip(&mean).zip(&sd) {
            *v = (*v - m) / s;
        }
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-10);
        for v in row {
            *v /= norm;
        }
    }
    let mut a = vec![vec![0.; d + 10]; d];
    for (row, &label) in x[..N].iter().zip(labels) {
        for ((r, &v), i) in a.iter_mut().zip(row).zip(0..) {
            for (g, u) in r[..=i].iter_mut().zip(row) {
                *g += v * u;
            }
            for (c, t) in r[d..].iter_mut().enumerate() {
                *t += v * (f64::from(c == label) - 0.1);
            }
        }
    }
    for i in 0..d {
        a[i][i] += 1.;
        for j in 0..i {
            a[j][i] = a[i][j];
        }
    }
    for i in 0..d {
        let (before, rest) = a.split_at_mut(i);
        let (pivot, after) = rest.split_first_mut().unwrap();
        let scale = pivot[i];
        for v in &mut pivot[i..] {
            *v /= scale;
        }
        for r in before.iter_mut().chain(after) {
            let m = r[i];
            for (v, p) in r[i..].iter_mut().zip(&pivot[i..]) {
                *v -= m * p;
            }
        }
    }
    let predictions: Vec<usize> = x[N..]
        .iter()
        .map(|row| {
            let mut score = [0.; 10];
            for (r, v) in a.iter().zip(row) {
                for (s, w) in score.iter_mut().zip(&r[d..]) {
                    *s += v * w;
                }
            }
            (0..10)
                .max_by(|&i, &j| score[i].total_cmp(&score[j]))
                .unwrap()
        })
        .collect();
    let ids: Vec<_> = (N..2 * N).collect();
    let truth = &labels[N..];
    let hits = predictions
        .iter()
        .zip(truth)
        .filter(|(p, y)| p == y)
        .count();
    let comparison =
        iprob_learning::representation::aligned((&ids, &predictions), (&ids, truth), None).unwrap();
    println!("{name} {hits}/{N} {comparison}");
}
fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("provide CIFAR-10 binary directory");
    let path = Path::new(&path);
    let (mut rows, mut labels) = read(path, "data_batch_1");
    let (test, test_labels) = read(path, "test_batch");
    rows.extend(test);
    labels.extend(test_labels);
    for count in [3, 16] {
        probe(
            if count == 3 { "rgb" } else { "raw" },
            rows.as_chunks::<16>()
                .0
                .iter()
                .map(|image| {
                    image
                        .iter()
                        .flat_map(|p| p[..count].iter().map(|&v| v as f64))
                        .collect()
                })
                .collect(),
            &labels,
        );
    }
    let (validation, _) = read(path, "data_batch_2");
    let names: Vec<_> = (0..24).map(|j| format!("f{j}")).collect();
    let names = names.iter().map(String::as_str).collect::<Vec<_>>();
    for shuffle in [false, true] {
        let name = if shuffle { "shuffled" } else { "spatial" };
        let mut features: Vec<Vec<f64>> = (0..2 * N).map(|_| Vec::with_capacity(256)).collect();
        for dir in [1, 4] {
            let train = sample(&rows, dir, 4096, 817, shuffle);
            let valid = sample(&validation, dir, 512, 818, shuffle);
            let fit = Training {
                seed: 77,
                epochs: 100,
                batch: 64,
                rate: 0.003,
                ..Default::default()
            }
            .fit(&names[..16], &names[16..], &[8], &train, &valid)
            .unwrap();
            let recovered = fit
                .export(
                    &train,
                    Export {
                        bits: 16,
                        refit: false,
                        ..Default::default()
                    },
                )
                .unwrap();
            let mut clipped = 0.;
            let mut squared = 0.;
            let mut activation = [[0.; 8]; 2];
            let mut counts = [0; 2];
            for (i, p) in rows.iter().enumerate() {
                let input = p.map(rat_int);
                let hidden = fit.hidden(&input, 0).unwrap();
                if i >= 16 * N {
                    let group = usize::from(p[3] > 14);
                    counts[group] += 1;
                    for (sum, h) in activation[group].iter_mut().zip(&hidden) {
                        *sum += h;
                    }
                    if i / dir % 4 < 3 {
                        for (v, t) in fit
                            .predict(&input)
                            .unwrap()
                            .iter()
                            .zip(target(&rows[i + dir], dir))
                        {
                            clipped += (v.clamp(0., 1.) - t as f64).powi(2);
                            squared += (v - t as f64).powi(2);
                        }
                    }
                }
                features[i / 16].extend(hidden);
            }
            for (a, count) in activation.iter_mut().zip(counts) {
                for h in a {
                    *h /= count as f64;
                }
            }
            let total = (N * 12 * 8) as f64;
            println!("{name} offset {dir} epoch {} exported train mse {:.6} test mse {:.6} clipped {:.6} dark/bright {activation:.3?}",fit.epoch,iprob::rat_f64(&recovered.error)/8.,squared/total,clipped/total);
        }
        probe(name, features, &labels);
    }
}
