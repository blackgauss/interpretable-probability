//! How far three models are from the same data, and which missing link that comes from.
//!
//! ```bash
//! cargo run --example where_it_fails
//! ```

use iprob::{change, Diagram, ModelClass, Rational, Result, Space};

fn main() -> Result<()> {
    let two = |name| Space::new(name, &["no", "yes"]);
    let (exercise, sleep, mood) = (two("exercise")?, two("sleep")?, two("mood")?);
    let yes = |p: i64| vec![Rational::new((100 - p).into(), 100.into()), Rational::new(p.into(), 100.into())];

    // Made up. Exercise helps sleep, sleep helps the mood, and exercise also does so directly.
    let truth = Diagram::new()
        .with(&exercise, &[], &[yes(40)])?
        .with(&sleep, &["exercise"], &[yes(50), yes(80)])?
        .with(&mood, &["exercise", "sleep"], &[yes(30), yes(60), yes(45), yes(75)])?;
    let names = ["exercise", "sleep", "mood"];
    let days = truth.joint(&names)?;

    let class = |sleep_from: &[&str], mood_from: &[&str]| {
        ModelClass::new().with(&exercise, &[])?.with(&sleep, sleep_from)?.with(&mood, mood_from)
    };
    let nothing = class(&[], &[])?;
    let chain = class(&["exercise"], &["sleep"])?;
    let all = class(&["exercise"], &["exercise", "sleep"])?;
    for (name, class) in [("no links", &nothing), ("exercise -> sleep -> mood", &chain), ("all links", &all)] {
        print!("{name}: {}", class.gap(&days)?.describe());
        println!();
    }

    // The nearest models are on the way to each other, as at a right angle.
    let (far, near) = (nothing.gap(&days)?, chain.gap(&days)?);
    let between = change(&far.model().joint(&names)?, &near.model().joint(&names)?)?.bits().expect("nothing is impossible");
    println!("data to chain {:.5}, chain to no links {between:.5}, data to no links {:.5}", near.total(), far.total());
    println!("The first two add up to the third exactly: {}", near.total().plus(&between) == far.total());
    Ok(())
}
