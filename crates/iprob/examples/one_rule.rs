//! One rule for every day: learn tomorrow's weather from short records, and look
//! further ahead than any of them. Then, what sharing a rule changes: it gives time
//! a direction.
//!
//!     cargo run --example one_rule

use iprob::{rat_f64, rat_zero, Containment, ModelClass, Space};

fn main() -> iprob::Result<()> {
    let weather = Space::new("day", &["sun", "rain"])?;
    let (sun, rain) = (0, 1);
    let records = [
        vec![sun, sun, sun, rain, rain, sun],
        vec![rain, sun, sun, sun],
        vec![sun, sun, rain],
        vec![sun, sun, sun, sun, rain, rain],
        vec![rain, rain, sun, sun],
    ];
    let week = ModelClass::chain(&weather, 6)?;
    let model = week.learn(&records, &rat_zero())?;
    println!("Learned from five records of at most six days, {} numbers in all:\n", week.parameters());
    println!("{}", model.conditional(&["day 1"], &["day 2"])?.arrow.describe());

    let month = ModelClass::chain(&weather, 30)?.carry(&model)?.set("day 1", "rain")?;
    println!("The same rule for a month that starts with rain:");
    for day in [2, 3, 5, 30] {
        let then = month.joint(&[&format!("day {day}")])?;
        println!("  the chance of sun on day {day} is about {:.4}", rat_f64(&then.at(0)[0]));
    }

    // three days, told forwards and backwards
    let day = |k: usize| Space::new(&format!("day {k}"), &["sun", "rain"]);
    let start = |k: usize| ModelClass::new().with(&day(k)?, &[]);
    let free = [
        start(1)?.with(&day(2)?, &["day 1"])?.with(&day(3)?, &["day 2"])?,
        start(3)?.with(&day(2)?, &["day 3"])?.with(&day(1)?, &["day 2"])?,
    ];
    let shared = [
        start(1)?.with(&day(2)?, &["day 1"])?.with_same(&day(3)?, &["day 2"], "day 2")?,
        start(3)?.with(&day(2)?, &["day 3"])?.with_same(&day(1)?, &["day 2"], "day 2")?,
    ];
    println!("\nThree days, each made from the one before, or each from the one after:");
    println!("  a rule of its own for each step: the same class, {}", free[0].equivalent(&free[1])?);
    println!("  one rule for every step: the same class, {}", shared[0].equivalent(&shared[1])?);
    if let Containment::No { broken, witness } = shared[0].contains(&shared[1])? {
        println!("\nForwards, {broken}.");
        println!("Not so in this model, which has one rule backwards:\n\n{}", witness.describe());
        for (from, to) in [("day 1", "day 2"), ("day 2", "day 3")] {
            println!("{}", witness.conditional(&[from], &[to])?.arrow.describe());
        }
    }
    Ok(())
}
