//! Three questions from three fields, asked in one way: draw what you know, and look
//! for the arrow that makes the drawing commute.
//!
//!     cargo run --example missing_arrow

use iprob::{Arrow, Filled, Rational, Sketch, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let split = |p: Rational| vec![p.clone(), r(1, 1) - p];
    let health = Space::new("health", &["ill", "well"])?;
    let result = |name| Space::new(name, &["positive", "negative"]);
    let lab = Arrow::new(&health, &result("lab")?, &[split(r(9, 10)), split(r(1, 10))])?;

    println!("1. Can the lab test stand in for the quick test?\n");
    for (ill, well) in [(r(7, 10), r(3, 10)), (r(7, 10), r(1, 100))] {
        let quick = Arrow::new(&health, &result("quick")?, &[split(ill), split(well)])?;
        let drawing = Sketch::new()
            .arrow("lab test", "health", "lab", &lab)?
            .arrow("quick test", "health", "quick", &quick)?
            .missing("stand in", "lab", "quick")?;
        println!("{}", drawing.describe());
        match drawing.fill()? {
            Filled::Only(found) => println!("Yes, in one way only:\n\n{}", found["stand in"].describe()),
            Filled::Many(found, _) => println!("Yes, in many ways, such as:\n\n{}", found["stand in"].describe()),
            Filled::Never(never) => {
                println!("No. Give these weights to the two sides, start by start and end by end:");
                for (i, row) in never.weights[0].iter().enumerate() {
                    println!("  {:<5} {}", health.label(i), row.iter().map(|w| format!("{:>7}", w.to_string())).collect::<String>());
                }
                println!("Whatever the missing arrow is, they stay at least {} apart.\n", never.gap);
            }
        }
    }

    println!("2. Two tosses of an unknown coin. Is the number of heads enough?\n");
    let coin = Space::new("coin", &["fair", "bent"])?;
    let tosses = Space::new("tosses", &["HH", "HT", "TH", "TT"])?;
    let heads = Space::new("heads", &["2", "1", "0"])?;
    let toss = Arrow::new(&coin, &tosses, &[vec![r(1, 4); 4], vec![r(4, 9), r(2, 9), r(2, 9), r(1, 9)]])?;
    let count = Arrow::function(&tosses, &heads, |i| [0, 1, 1, 2][i])?;
    let drawing = Sketch::new()
        .arrow("toss twice", "coin", "tosses", &toss)?
        .arrow("toss and count", "coin", "heads", &toss.then(&count)?)?
        .missing("rebuild", "heads", "tosses")?;
    if let Filled::Only(found) = drawing.fill()? {
        println!("Yes. The tosses can be rebuilt without knowing the coin:\n\n{}", found["rebuild"].describe());
    }

    println!("3. One in 100 is ill, and the lab test is positive. How likely is illness?\n");
    let (seen, prior) = (result("lab")?, Arrow::state(&health, &split(r(1, 100)))?);
    let both = Arrow::copy(&health)?.then(&lab.beside(&Arrow::identity(&health)?)?)?;
    let drawing = Sketch::new()
        .arrow("result", "1", "lab", &prior.then(&lab)?)?
        .arrow("copy", "lab", "lab x lab", &Arrow::copy(&seen)?)?
        .arrow("result and health", "1", "lab x health", &prior.then(&both)?)?
        .missing_beside("diagnose", &seen, "lab x lab", "lab x health")?;
    println!("{}", drawing.describe());
    if let Filled::Only(found) = drawing.fill()? {
        println!("Bayes' rule is the only arrow that fits:\n\n{}", found["diagnose"].describe());
    }
    Ok(())
}
