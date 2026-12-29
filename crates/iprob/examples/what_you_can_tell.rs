//! Two dice are thrown. You are told the total, or how far apart they are. What does each
//! tell you about the higher one, and what do you know if you are told both?
//!
//! `cargo run --example what_you_can_tell`

use iprob::{given, rat_int, Arrow, Information, Quantity, Result, Space};

fn main() -> Result<()> {
    let die = |name| Space::new(name, &["1", "2", "3", "4", "5", "6"]);
    let dice = die("first")?.times(&die("second")?);
    let first = Quantity::new(&dice, |i| rat_int(i as i64 / 6 + 1));
    let second = Quantity::new(&dice, |i| rat_int(i as i64 % 6 + 1));
    let gap = first.minus(&second)?.map(iprob::rat_abs);
    let total = first.plus(&second)?;
    let higher = total.plus(&gap)?.map(|v| v / rat_int(2));

    // What can be told apart. No chances so far.
    let total = Information::value(&dice, &total)?;
    let gap = Information::value(&dice, &gap)?;
    let both = total.with(&gap)?;
    let shared = total.shared(&gap)?;

    let fair = Arrow::uniform(&dice)?;
    println!("  told          groups  explained  left over  settles the higher die");
    for (name, told) in [("nothing", &Information::nothing(&dice)), ("total", &total), ("gap", &gap), ("both", &both), ("what they share", &shared)] {
        let guess = given(&fair, told, &higher)?;
        let (explained, left) = (guess.explained().to_string(), guess.left_over().to_string());
        println!("  {name:<15} {:<6} {explained:<10} {left:<10} {}", told.groups(), told.settles(&higher)?);
    }

    println!("\nBoth together tell which die is higher: {}", both.settles(&Quantity::event(&dice, |i| i / 6 > i % 6))?);
    let even = Quantity::event(&dice, |i| (i / 6 + i % 6) % 2 == 0);
    println!("What they share is whether the total is even: {}", shared == Information::value(&dice, &even)?);
    Ok(())
}
