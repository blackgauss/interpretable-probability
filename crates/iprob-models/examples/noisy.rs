mod shared;
use iprob::{rat_int as r, Rational as Q};
use iprob_models::Res;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use shared::{experiment, Sample};
fn main() -> Res<()> {
    for (a, b) in [(2, 2), (1, 4)] {
        for seed in [13, 29, 61] {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut rows = vec![];
            for day in 0..2000 {
                let h = rng.random_range(0usize..2);
                let x = h ^ usize::from(rng.random_range(0..10) < a);
                let z = h ^ usize::from(rng.random_range(0..10) < b);
                let y = h ^ usize::from(rng.random_range(0..4) == 0);
                let law = |copies: u32| -> Q {
                    let weight = |u| {
                        r(if x == u { 10 - a } else { a }).pow(copies as i32)
                            * r(if z == u { 10 - b } else { b })
                    };
                    let (no, yes) = (weight(0usize), weight(1usize));
                    (&no + r(3) * &yes) / (r(4) * (no + yes))
                };
                rows.push(Sample {
                    day,
                    key: x,
                    features: vec![r(z as i64)],
                    y,
                    reference: Some((law(1), law(2))),
                });
            }
            println!("seed={seed} errors={a},{b} tenths");
            experiment(&rows, [800, 400, 300, 200])?;
        }
    }
    Ok(())
}
