//! Refit after adding a measurement. The new conditional gets the same seeded
//! initialization in both arms. The warm arm can reuse other fitted parameters.
use iprob::{HiddenClass, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

fn main() -> iprob::Result<()> {
    println!("seed,repeat,mode,us,rounds,settled,test_log_p");
    for seed in [651, 652, 653] {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let fields: Vec<_> = (0..9)
            .map(|i| Space::numbered(&format!("x{i}"), 2))
            .collect::<iprob::Result<_>>()?;
        let h = Space::numbered("h", 2)?;
        let mut sample = |n: usize| {
            (0..n)
                .map(|_| {
                    let z = rng.random_range(0..2);
                    (0..9)
                        .map(|i| z ^ usize::from(rng.random_bool(0.18 + i as f64 * 0.01)))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let train = sample(2000);
        let test = sample(500);
        let before = HiddenClass::mixture(&h, &fields[..8])?;
        let prefix: Vec<_> = train.iter().map(|c| c[..8].to_vec()).collect();
        let prev = before.learn_smoothed(&prefix, 1, seed, 80)?.0;
        let after = HiddenClass::mixture(&h, &fields)?;
        let weights = vec![1; train.len()];
        for repeat in 0..3 {
            for warm in [repeat % 2 == 1, repeat % 2 == 0] {
                let start = Instant::now();
                let (model, rounds, settled, _) =
                    after.learn_weighted(&train, &weights, 1, seed, 80, warm.then_some(&prev))?;
                let us = start.elapsed().as_micros();
                let score = after.score(&model, &test)?;
                let mode = if warm { "warm" } else { "cold" };
                println!("{seed},{repeat},{mode},{us},{rounds},{settled},{score:.12}");
            }
        }
    }
    Ok(())
}
