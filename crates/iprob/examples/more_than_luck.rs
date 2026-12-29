//! Which missing links does a sample show, and which could be luck?
//!
//! ```bash
//! cargo run --release --example more_than_luck
//! ```

use iprob::{Counts, Diagram, ModelClass, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    let two = |name| Space::new(name, &["no", "yes"]);
    let (exercise, sleep, mood) = (two("exercise")?, two("sleep")?, two("mood")?);
    let yes = |p: i64| vec![Rational::new((100 - p).into(), 100.into()), Rational::new(p.into(), 100.into())];

    // Made up, as in `where_it_fails`: exercise helps sleep, and both help the mood.
    let truth = Diagram::new()
        .with(&exercise, &[], &[yes(40)])?
        .with(&sleep, &["exercise"], &[yes(50), yes(80)])?
        .with(&mood, &["exercise", "sleep"], &[yes(30), yes(60), yes(45), yes(75)])?;
    let days = truth.joint(&["exercise", "sleep", "mood"])?;
    let chances: Vec<f64> = days.at(0).iter().map(iprob::rat_f64).collect();
    let chain = ModelClass::new().with(&exercise, &[])?.with(&sleep, &["exercise"])?.with(&mood, &["sleep"])?;
    let nothing = ModelClass::new().with(&exercise, &[])?.with(&sleep, &[])?.with(&mood, &[])?;

    let g = &mut ChaCha8Rng::seed_from_u64(3);
    let mut seen = vec![0; 8];
    for n in [50, 500, 5000] {
        while seen.iter().sum::<u64>() < n {
            let mut u = g.random::<f64>();
            seen[chances.iter().position(|p| { u -= p; u < 0.0 }).unwrap_or(0)] += 1;
        }
        println!("After {n} days\n");
        let counts = Counts::drawn(days.target(), &seen)?;
        for (name, class) in [("no links", &nothing), ("exercise -> sleep -> mood", &chain)] {
            let test = class.test(&counts, 9_999, 1)?;
            println!("{name}: {}  ruled out: {} of {}\n", test.describe(), test.ruled_out(&Rational::new(1.into(), 20.into())).len(), test.chances().len());
        }
    }
    Ok(())
}
