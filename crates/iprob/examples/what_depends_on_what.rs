//! What depends on what in a table, and does it still hold next month? Nothing here is
//! special to the question: it is `learn_counts` and `score_counts`, used on small classes.
//!
//! The sales of a chain of coffee shops are made up. In the second month the tills hand
//! out the offers by another rule, and nobody has said so.
//!
//!     cargo run --example what_depends_on_what

use iprob::{rat_one, Counts, Diagram, ModelClass, Rational, Result, Space};

/// How well `what` is predicted from `known`, in bits for each sale: learned from one
/// table, and scored on another. Less is better.
fn bits(learn: &Counts, test: &Counts, what: &Space, known: &[&Space]) -> Result<f64> {
    let causes = known.iter().try_fold(ModelClass::new(), |class, s| class.with(s, &[]))?;
    let names: Vec<String> = known.iter().map(|s| s.name()).collect();
    let whole = causes.with(what, &names.iter().map(String::as_str).collect::<Vec<_>>())?;
    // one count extra, so that nothing is held to be impossible
    let score = |c: &ModelClass| c.hide(&[])?.score_counts(&c.learn_counts(learn, &rat_one())?, test);
    let before = if known.is_empty() { 0.0 } else { score(&causes)? };
    Ok((before - score(&whole)?) / std::f64::consts::LN_2)
}

fn main() -> Result<()> {
    let two = |name, a, b| Space::new(name, &[a, b]);
    let columns = [
        Space::new("shop", &["harbour", "station", "campus"])?,
        two("weather", "warm", "cold")?,
        two("card", "yes", "no")?,
        two("drink", "iced", "hot")?,
        two("offer", "yes", "no")?,
        two("cake", "yes", "no")?,
    ];
    let of = |tenths: &[i64]| -> Vec<Vec<Rational>> {
        tenths.iter().map(|&t| vec![Rational::new(t.into(), 10.into()), Rational::new((10 - t).into(), 10.into())]).collect()
    };
    let third = vec![vec![Rational::new(1.into(), 3.into()); 3]];
    let month = |offer_by: &str| -> Result<Counts> {
        let model = Diagram::new()
            .with(&columns[0], &[], &third)?
            .with(&columns[1], &["shop"], &of(&[3, 5, 6]))?
            .with(&columns[2], &["shop"], &of(&[1, 4, 9]))?
            .with(&columns[3], &["weather"], &of(&[8, 1]))?
            .with(&columns[4], &[offer_by], &of(&[9, 2]))?
            .with(&columns[5], &["offer", "drink"], &of(&[5, 9, 1, 3]))?;
        let all = model.joint(&["shop", "weather", "card", "drink", "offer", "cake"])?;
        // as many of each kind as there should be among 30,000 sales
        let often = all.at(0).iter().map(|p| (p * Rational::from_integer(30_000.into())).round().to_integer());
        Counts::drawn(all.target(), &often.map(|n| n.try_into().expect("not negative")).collect::<Vec<u64>>())
    };
    let (first, second) = (month("weather")?, month("card")?);

    println!("{:<9}{:<14}{:>10}{:>8}{:>8}{:>13}", "", "made from", "1st alone", "1st", "2nd", "2nd at best");
    for (at, what) in columns.iter().enumerate() {
        // take the column that helps most, as long as it saves a fiftieth of a bit
        let mut known: Vec<&Space> = vec![];
        let alone = bits(&first, &first, what, &[])?;
        let mut now = alone;
        loop {
            let mut best = None;
            for more in columns[..at].iter().filter(|c| !known.contains(c)) {
                let with = bits(&first, &first, what, &[&known[..], &[more]].concat())?;
                if with < now - 0.02 && best.is_none_or(|(b, _)| with < b) {
                    best = Some((with, more));
                }
            }
            let Some((with, more)) = best else { break };
            known.push(more);
            now = with;
        }
        let later = bits(&first, &second, what, &known)?;
        // the same columns, learned again
        let again = bits(&second, &second, what, &known)?;
        let from: Vec<String> = known.iter().map(|s| s.name()).collect();
        let note = if later - again > 0.05 { "  <- another rule now" } else { "" };
        println!("{:<9}{:<14}{alone:>10.3}{now:>8.3}{later:>8.3}{again:>13.3}{note}", what.name(), from.join(", "));
    }
    println!("\nBits for each sale; less is better. A column is only looked for among those above");
    println!("it, and `made from` says what predicts it, not what causes it.");
    Ok(())
}
