//! What does a formula say? Its diagram, its arrows and what it takes for granted, before
//! any data. Then data, made up here, that show one of those claims to be wrong.
//!
//!     cargo run --example read_a_formula

use iprob::{rat_int, read, Fitted, Input, Rational, Space};

fn main() -> iprob::Result<()> {
    let choice = |name: &str, labels: &[&str]| Ok::<_, iprob::Error>(Input::Choice(Space::new(name, labels)?));
    let there = [
        choice("click", &["yes", "no"])?,
        choice("site", &["news", "games"])?,
        choice("device", &["desktop", "mobile"])?,
        Input::Number("seconds".into()),
        Input::Number("words".into()),
    ];
    for formula in ["click ~ site", "seconds ~ words", "click ~ (1 | site)"] {
        println!("{}\n", read(formula, &there)?.describe());
    }
    println!("The first one to draw, for example on GitHub:\n\n{}", read("click ~ site", &there)?.mermaid());
    println!("And one it cannot read: {}.\n", read("click ~ words + (1 | site)", &there).unwrap_err());

    // the first model claims that device does not matter once the site is known
    let mut rows: Vec<Vec<Rational>> = vec![];
    for (site, device, clicks, views) in [(0, 0, 3, 300), (0, 1, 12, 200), (1, 0, 1, 100), (1, 1, 44, 400)] {
        for i in 0..views {
            rows.push([(i >= clicks) as i64, site, device, 0, 0].map(rat_int).to_vec());
        }
    }
    for formula in ["click ~ site", "click ~ site + device"] {
        if let Fitted::Odds(fit) = read(formula, &there)?.fit(&rows)? {
            println!("{formula}: these data get a score of {:.4}", fit.score);
            for (site, device, name) in [(0.0, 0.0, "news, desktop"), (0.0, 1.0, "news, mobile")] {
                let case = if fit.model.terms().len() == 2 { vec![site] } else { vec![site, device] };
                println!("  chance of a click on {name}: {:.3}", fit.model.chances(&case)?[0]);
            }
        }
    }
    println!("Really it was 0.010 and 0.060. The claim was there to read before the fit.");
    Ok(())
}
