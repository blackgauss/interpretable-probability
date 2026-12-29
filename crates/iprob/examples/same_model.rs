//! Three stories about exercise, sleep and mood. Which of them can be told apart by
//! looking, and what would it take for the others?
//!
//!     cargo run --example same_model

use iprob::{Containment, Diagram, ModelClass, Rational, Space};

fn main() -> iprob::Result<()> {
    let of = |name| Space::new(name, &["good", "poor"]);
    let (exercise, sleep, mood) = (of("exercise")?, of("sleep")?, of("mood")?);
    let new = ModelClass::new;
    let stories = [
        ("exercise -> sleep -> mood", new().with(&exercise, &[])?.with(&sleep, &["exercise"])?.with(&mood, &["sleep"])?),
        ("exercise <- sleep -> mood", new().with(&sleep, &[])?.with(&exercise, &["sleep"])?.with(&mood, &["sleep"])?),
        ("exercise -> sleep <- mood", new().with(&exercise, &[])?.with(&mood, &[])?.with(&sleep, &["exercise", "mood"])?),
    ];
    for (i, (first, x)) in stories.iter().enumerate() {
        for (second, y) in &stories[i + 1..] {
            println!("{first}   and   {second}");
            if x.equivalent(y)? {
                println!("  The same class: looking cannot tell them apart. Changing exercise could.\n");
                let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
                let rows = [vec![r(3, 4), r(1, 4)], vec![r(1, 4), r(3, 4)]];
                let one = Diagram::new()
                    .with(&exercise, &[], &[vec![r(1, 2), r(1, 2)]])?
                    .with(&sleep, &["exercise"], &rows)?
                    .with(&mood, &["sleep"], &rows)?;
                let other = y.express(&one)?;
                let all = ["exercise", "sleep", "mood"];
                println!("  Two models with the same distribution: {}.", one.joint(&all)? == other.joint(&all)?);
                for (story, model) in [(first, &one), (second, &other)] {
                    let sleeps = model.set("exercise", "good")?.joint(&["sleep"])?;
                    println!("  If everyone exercised, by {story}, {} would sleep well.", sleeps.at(0)[0]);
                }
                println!();
                continue;
            }
            println!("  Different classes.");
            if let Containment::No { broken, witness } = x.contains(y)? {
                println!("  In the first, {broken}. Not so in this model of the second:\n");
                println!("{}", witness.describe());
            }
        }
    }
    Ok(())
}
