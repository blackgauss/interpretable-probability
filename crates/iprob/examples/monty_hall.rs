//! You pick door 1. The host, who knows where the car is, opens door 3 and shows
//! a goat. Does switching to door 2 help? What matters is how the host chose, so
//! the outcomes are pairs: where the car is, and which door gets opened.
//!
//!     cargo run --example monty_hall

use iprob::{explain, Measure, Rational};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    // (car, opened, weight): with the car behind door 1 the host picks 2 or 3 fairly.
    let outcomes = [(1, 2, r(1, 6)), (1, 3, r(1, 6)), (2, 3, r(1, 3)), (3, 2, r(1, 3))];
    let show = Measure::new(&outcomes.iter().map(|o| o.2.clone()).collect::<Vec<_>>())?;
    let which = |test: fn(u8, u8) -> bool| -> Vec<usize> {
        (0..outcomes.len()).filter(|&i| test(outcomes[i].0, outcomes[i].1)).collect()
    };
    let switching_wins = show.indicator(&which(|car, _| car == 2));
    let why = explain(&show, &switching_wins, &which(|_, opened| opened == 3))?;
    print!(
        "The host opened door 3. How likely is the car behind door 2?\n\n{}",
        why.describe(|i| format!("car behind {}, host opens {}", outcomes[i].0, outcomes[i].1))
    );
    Ok(())
}
