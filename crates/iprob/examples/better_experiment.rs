//! Is one medical test better than another, whatever is at stake? Sometimes yes,
//! and then the worse one can be imitated from the better one. Sometimes neither
//! is, and then each has a decision in which it wins.
//!
//!     cargo run --example better_experiment

use iprob::{compare, Arrow, Comparison, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let health = Space::new("health", &["ill", "well"])?;
    let result = Space::new("result", &["positive", "negative"])?;
    let test = |finds: Rational, false_alarms: Rational| {
        let row = |p: Rational| vec![p.clone(), r(1, 1) - p];
        Arrow::new(&health, &result, &[row(finds), row(false_alarms)])
    };
    let sensitive = test(r(9, 10), r(2, 10))?;
    let specific = test(r(7, 10), r(1, 20))?;
    let blurred = test(r(8, 10), r(3, 10))?;

    for (name, first, other, second) in [
        ("sensitive", &sensitive, "blurred", &blurred),
        ("sensitive", &sensitive, "specific", &specific),
        ("specific", &specific, "sensitive", &sensitive),
    ] {
        println!("Is the {name} test at least as good as the {other} one?\n");
        match compare(first, second)? {
            Comparison::Imitates(arrow) => {
                println!("Yes. Report its result like this, and you have the {other} one:\n\n{}", arrow.describe());
            }
            Comparison::Fails { utility, first, second } => {
                println!("No. Suppose acting is worth this much:\n");
                for (state, row) in utility.iter().enumerate() {
                    println!("  {:<5} act A: {}, act B: {}", health.label(state), row[0], row[1]);
                }
                println!("\nThen the {name} test is worth {first} and the {other} one {second}.\n");
            }
        }
    }
    Ok(())
}
