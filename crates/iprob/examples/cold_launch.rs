//! The 23 shuttle flights before the Challenger accident of 1986: how warm it was at
//! launch, and whether a seal was damaged. The launch was planned at 31 degrees
//! Fahrenheit. Then, something that no formula of this kind can say.
//!
//!     cargo run --example cold_launch

use iprob::{interaction, Counts, Input, Logistic, Space};

fn main() -> iprob::Result<()> {
    let damaged = [53, 57, 58, 63, 70, 70, 75];
    let fine = [66, 67, 67, 67, 68, 69, 70, 70, 72, 73, 75, 76, 76, 78, 79, 81];
    let case = |t: &i32, y: usize| (vec![f64::from(*t)], y);
    let flights: Vec<_> = damaged.iter().map(|t| case(t, 0)).chain(fine.iter().map(|t| case(t, 1))).collect();

    let damage = Space::new("damage", &["yes", "no"])?;
    let fit = Logistic::fit(&damage, &[Input::Number("degrees".into())], &flights, 0.0)?;
    println!("Learned from {} flights in {} rounds:\n", flights.len(), fit.rounds);
    for (term, weight) in fit.model.terms().iter().zip(&fit.model.weights()[0]) {
        println!("  {term:<8} {weight:>8.4}");
    }
    println!("\n  Fit {:.6}; no weights can pass {:.6}.\n", fit.value, fit.ceiling);

    for degrees in [75.0, 65.0, 53.0, 31.0] {
        let sum: Vec<String> =
            fit.model.working(&[degrees])?.iter().map(|(term, adds)| format!("{:+.2} ({term})", adds[0])).collect();
        println!("  {degrees} degrees: {}, chance of damage {:.4}", sum.join(" "), fit.model.chances(&[degrees])?[0]);
    }
    println!("\n  No flight had been colder than 53 degrees, so the last line relies on the");
    println!("  formula holding where nobody had looked.\n");

    // a light with two switches
    let switch = |name| Space::new(name, &["up", "down"]);
    let (hall, stairs) = (switch("hall")?, switch("stairs")?);
    let light = Space::new("light", &["on", "off"])?;
    let seen = Counts::new(&hall.times(&stairs), &light, &[vec![1, 19], vec![19, 1], vec![19, 1], vec![1, 19]])?;
    let fit = Logistic::fit_counts(&seen, 0.0)?;
    println!("A light that is on when exactly one of two switches is up:\n\n{}", fit.model.arrow()?.describe());
    println!("  The best weights toss a coin, and no others do better: {:.6} of at most {:.6}.", fit.value, fit.ceiling);
    if let Some(at) = interaction(&seen.frequencies()?)? {
        println!("  At `{}`, what one switch does depends on the other.", seen.source().label(at));
    }
    Ok(())
}
