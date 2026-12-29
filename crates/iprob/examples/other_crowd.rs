//! Using answers from one crowd to learn about another: a survey that asked too many
//! young people, and patients who were treated because they were ill. Both are the same
//! step, a change of measure, and it says when it cannot be done.
//!
//!     cargo run --example other_crowd

use iprob::{change, rat_f64, rat_int, Arrow, Diagram, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let age = Space::new("age", &["young", "middle", "old"])?;
    let everyone = Arrow::state(&age, &[r(3, 10), r(4, 10), r(3, 10)])?;
    let likes = [r(8, 10), r(5, 10), r(2, 10)]; // the share in each group that likes it

    let asked = Arrow::state(&age, &[r(6, 10), r(3, 10), r(1, 10)])?;
    let weights = change(&asked, &everyone)?;
    println!("From the people asked to everyone:\n\n{}", weights.describe());
    println!("Liked by {} of those asked.", asked.measure()?.expectation(&likes));
    println!("Liked by {} of everyone, from the same answers.", weights.mean(&likes)?);
    println!("But 1000 answers are worth only about {:.0}.\n", 1000.0 * rat_f64(&weights.worth()));

    let online = change(&Arrow::state(&age, &[r(7, 10), r(3, 10), r(0, 1)])?, &everyone)?;
    println!("If no old people were asked, {} of everyone is lost.", online.lost());
    println!("{}.\n", online.mean(&likes).unwrap_err());

    // severe cases are treated more often, and recover less often
    let split = |p: Rational| vec![p.clone(), rat_int(1) - p];
    let world = Diagram::new()
        .with(&Space::new("severity", &["severe", "mild"])?, &[], &[split(r(1, 2))])?
        .with(&Space::new("drug", &["taken", "not taken"])?, &["severity"], &[r(4, 5), r(1, 5)].map(split))?
        .with(
            &Space::new("outcome", &["recovers", "does not"])?,
            &["severity", "drug"],
            &[r(2, 5), r(1, 5), r(9, 10), r(4, 5)].map(split),
        )?;
    let names = ["severity", "drug", "outcome"];
    let step_in = change(&world.joint(&names)?, &world.set("drug", "taken")?.joint(&names)?)?;
    println!("From what is seen to a world where everyone takes the drug:\n\n{}", step_in.describe());
    let recovers: Vec<Rational> = (0..8).map(|i| rat_int((i % 2 == 0) as i64)).collect();
    let seen = world.conditional(&["drug"], &["outcome"])?.arrow;
    println!("Of those who took it, {} recover. If everyone did, {} would.", seen.at(0)[0], step_in.mean(&recovers)?);
    Ok(())
}
