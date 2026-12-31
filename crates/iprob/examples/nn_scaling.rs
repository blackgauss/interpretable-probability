//! Reproducible scaling study. See docs/learning/nn-scaling-results.md.
use iprob::{rat_f64, rat_int, Case, Network};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;
fn rss() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}
fn fixture(n: usize, d: usize) -> (Vec<Case>, u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(817);
    let mut hash = 0xcbf29ce484222325_u64;
    let rows = (0..n + 512)
        .map(|_| {
            let x: Vec<i64> = (0..d).map(|_| rng.random_range(-4..=4)).collect();
            let a = (x[0] + x[1]).max(0);
            let b = (x[2] - x[3]).max(0);
            let c = x[4];
            let e = x[5];
            let y = [a + b, a - b, a + c, b + e, a - e, b - c, c + e, c - e];
            for z in x.iter().chain(&y) {
                hash = (hash ^ (*z as u8 as u64)).wrapping_mul(0x100000001b3);
            }
            (
                x.into_iter().map(rat_int).collect(),
                y.into_iter().map(rat_int).collect(),
            )
        })
        .collect();
    (rows, hash)
}
fn main() -> iprob::Result<()> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    let tag = &args[1];
    let seed = args[2].parse().unwrap();
    let (n, d, h) = match tag.as_str() {
        "tiny" => (128, 16, vec![4]),
        "small" => (512, 16, vec![8]),
        "shared" => (4096, 16, vec![8]),
        "deep" => (4096, 16, vec![6, 8]),
        "medium" => (4096, 16, vec![32, 8]),
        "large" => (4096, 256, vec![64, 16]),
        _ => panic!(),
    };
    let (rows, hash) = fixture(n, d);
    let (train, rest) = rows.split_at(n);
    let (val, test) = rest.split_at(256);
    let names: Vec<_> = (0..d).map(|i| format!("x{i}")).collect();
    let from: Vec<_> = names.iter().map(String::as_str).collect();
    let to = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let mean: Vec<_> = (0..8)
        .map(|j| train.iter().map(|r| rat_f64(&r.1[j])).sum::<f64>() / n as f64)
        .collect();
    let control = |s: &[Case]| {
        s.iter()
            .flat_map(|r| r.1.iter().zip(&mean))
            .map(|(v, m)| (rat_f64(v) - m).powi(2))
            .sum::<f64>()
            / s.len() as f64
    };
    let data = rss();
    let setup = start.elapsed().as_secs_f64();
    let model = Network::learn(&from, &to, &h, train, 1, seed)?;
    let fit = start.elapsed().as_secs_f64() - setup;
    let validation = rat_f64(&model.network.error(val)?);
    let total = start.elapsed().as_secs_f64();
    let held = rat_f64(&model.network.error(test)?);
    println!(
        "{tag},{seed},{hash:016x},{setup},{fit},{total},{data},{},{},{},{validation},{held},{}",
        rss(),
        control(val),
        control(test),
        model.error
    );
    Ok(())
}
