//! Measure end-to-end native discovery on a uniform cloud.
use iprob_clustering::{Cluster, Config};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
fn main() {
    let mut rng = ChaCha8Rng::seed_from_u64(71);
    let n: usize = std::env::args().nth(1).unwrap().parse().unwrap();
    let x: Vec<_> = (0..n).map(|_| vec![rng.random(), rng.random()]).collect();
    let t = std::time::Instant::now();
    let m = Cluster::fit(x, None, Config::default()).unwrap();
    let elapsed = t.elapsed().as_secs_f64();
    println!(
        "{n},{},{},{},{},{},{},{elapsed:.6}",
        m.geometry().checks,
        m.geometry().edges.len(),
        m.families().iter().map(|f| f.joins.len()).sum::<usize>(),
        m.candidates().len(),
        m.candidates().len() * n,
        m.selected().groups
    );
}
