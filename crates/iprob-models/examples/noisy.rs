mod shared;
use iprob::{rat_int as r, Rational as Q};
use iprob_models::Res;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use shared::{experiment, Sample};
fn main() -> Res<()> {
    for (a, b) in [(2, 2), (1, 4), (5, 5)] {
        let reference = generative(a, b)?;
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
                assert_eq!(reference[2 * x + z], law(1));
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

fn generative(a: i64, b: i64) -> Res<Vec<Q>> {
    use iprob::{Arrow, Space};
    use iprob_models::{Budget, Model, Query};
    let s = Space::numbered("bit", 2)?;
    let mut graph = Model::new();
    graph.add("truth", &[], &Arrow::uniform(&s)?, "oracle fair bit")?;
    for (name, p) in [
        ("x", r(a) / r(10)),
        ("z", r(b) / r(10)),
        ("reward", r(1) / r(4)),
    ] {
        let keep = r(1) - &p;
        let law = Arrow::new(&s, &s, &[vec![keep.clone(), p.clone()], vec![p, keep]])?;
        graph.add(name, &["truth"], &law, "supplied conditional error rate")?;
    }
    let mut answers = vec![];
    let mut cache = iprob_compiler::Cache::default();
    for x in ["0", "1"] {
        for z in ["0", "1"] {
            let q = Query::new(&["reward"], &[("x", x), ("z", z)]);
            let (answer, _) = graph.run_cached(&q, Budget::default(), &mut cache)?;
            assert_eq!(answer, graph.direct(&q, Budget::default())?);
            answers.push(answer[1].clone());
        }
    }
    assert_eq!(cache.plan_hits, 3);
    Ok(answers)
}
