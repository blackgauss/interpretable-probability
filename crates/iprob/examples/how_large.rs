//! How large a diagram can be, with exact answers. In a grid, each variable depends on the
//! one above it and the one to its left. A chain is a line of variables.

use iprob::{Diagram, Rational, Space};
use std::time::Instant;

/// Made-up chances for a yes/no variable, one row for each combination of its causes.
fn rows(place: usize, causes: usize) -> Vec<Vec<Rational>> {
    let chance = |k: usize| Rational::new((1 + (place * 7 + k * 5) % 11).into(), 12.into());
    (0..1 << causes).map(|k| vec![chance(k), Rational::from_integer(1.into()) - chance(k)]).collect()
}

fn grid(high: usize, wide: usize) -> iprob::Result<Diagram> {
    let mut out = Diagram::new();
    for (i, j) in (0..high * wide).map(|k| (k / wide, k % wide)) {
        let mut causes = vec![];
        if i > 0 {
            causes.push(format!("{},{j}", i - 1));
        }
        if j > 0 {
            causes.push(format!("{i},{}", j - 1));
        }
        let causes: Vec<&str> = causes.iter().map(String::as_str).collect();
        let space = Space::new(&format!("{i},{j}"), &["yes", "no"])?;
        out = out.with(&space, &causes, &rows(i * wide + j, causes.len()))?;
    }
    Ok(out)
}

fn main() -> iprob::Result<()> {
    println!("{:<44} {:>7}  answer", "the chance of yes at the end of", "seconds");
    let show = |what: &str, found: iprob::Result<iprob::Arrow>, start: Instant| {
        let answer = match found {
            Ok(arrow) => format!("{:.6}", iprob::rat_f64(&arrow.at(0)[0])),
            Err(why) => why.to_string(),
        };
        println!("{what:<44} {:>7.2}  {answer}", start.elapsed().as_secs_f64());
    };
    for (high, wide) in [(400, 1), (1000, 1), (10, 10), (14, 14), (16, 16), (100, 10), (24, 24)] {
        let model = grid(high, wide)?;
        let end = format!("{},{}", high - 1, wide - 1);
        let start = Instant::now();
        show(&format!("a grid of {high} by {wide}"), model.joint(&[&end]), start);
    }

    // One known value cuts the whole grid off from what comes after it.
    let model = grid(24, 24)?.with(&Space::new("next", &["yes", "no"])?, &["23,23"], &rows(3, 1))?;
    let start = Instant::now();
    show("what follows 24 by 24, if its end is known", model.given(&[("23,23", "yes")], &["next"]), start);
    Ok(())
}
