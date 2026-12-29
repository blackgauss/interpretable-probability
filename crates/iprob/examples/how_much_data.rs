//! How many draws does it take before a richer model predicts better?
//!
//! ```bash
//! cargo run --release --example how_much_data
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
    let class = |sleep_from: &[&str], mood_from: &[&str]| {
        ModelClass::new().with(&exercise, &[])?.with(&sleep, sleep_from)?.with(&mood, mood_from)
    };
    let classes = [class(&[], &[])?, class(&["exercise"], &["sleep"])?, class(&["exercise"], &["exercise", "sleep"])?];
    let half = Rational::new(1.into(), 2.into());

    println!("How far a learned model is from the truth, in bits: too simple + too little data\n");
    println!("{:>6}  {:^24}  {:^24}  {:^24}", "days", "no links", "chain", "all links");
    for n in [5, 10, 30, 100, 300, 1000] {
        print!("{n:>6}");
        for class in &classes {
            let s = class.shortfall(&days, n, &half)?;
            print!("  {:.4} + {:.4} = {:.4}", s.shape.value(), s.sample, s.total());
        }
        println!();
    }

    // Without the truth: leave out each day in turn. The same world, 200 samples of each size.
    println!("\nHow often leaving out one day at a time picks each of them, of 200 samples\n");
    let chances: Vec<f64> = days.at(0).iter().map(iprob::rat_f64).collect();
    let g = &mut ChaCha8Rng::seed_from_u64(5);
    println!("{:>6}  {:>8}  {:>8}  {:>9}", "days", "no links", "chain", "all links");
    for n in [10, 30, 100, 300, 1000] {
        let mut picked = [0; 3];
        for _ in 0..200 {
            let mut seen = vec![0; 8];
            for _ in 0..n {
                let mut u = g.random::<f64>();
                seen[chances.iter().position(|p| { u -= p; u < 0.0 }).unwrap_or(0)] += 1;
            }
            let counts = Counts::drawn(days.target(), &seen)?;
            let bits: Vec<f64> = classes.iter().map(|c| Ok(c.unseen(&counts, &half)?.value())).collect::<Result<_>>()?;
            picked[(0..3).min_by(|&a, &b| bits[a].total_cmp(&bits[b])).expect("three")] += 1;
        }
        println!("{n:>6}  {:>8}  {:>8}  {:>9}", picked[0], picked[1], picked[2]);
    }
    Ok(())
}
