//! One person in 100 is ill. A test finds 9 in 10 of the ill, and is wrong about
//! 1 in 20 of the healthy. It says "ill". How likely is that to be true?
//!
//!     cargo run --example rare_disease

use iprob::{explain, Measure, Rational};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let names = ["ill, test positive", "ill, test negative", "healthy, test positive", "healthy, test negative"];
    let people = Measure::new(&[
        r(1, 100) * r(9, 10),
        r(1, 100) * r(1, 10),
        r(99, 100) * r(1, 20),
        r(99, 100) * r(19, 20),
    ])?;
    let (ill, positive) = ([0, 1], [0, 2]);
    let why = explain(&people, &people.indicator(&ill), &positive)?;
    print!("How likely is someone with a positive test to be ill?\n\n{}", why.describe(|i| names[i].into()));
    Ok(())
}
