//! Standalone sparse-proposal workload. No component selection or serialization.
use iprob_clustering::geometry::build;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let x: Vec<_> = (0..n)
        .map(|_| vec![rng.random::<f64>(), rng.random::<f64>()])
        .collect();
    let start = std::time::Instant::now();
    let g = build(&x, 16, 100_000_000).unwrap();
    println!(
        "{n},{},{},{:.6}",
        g.checks,
        g.edges.len(),
        start.elapsed().as_secs_f64()
    );
}
