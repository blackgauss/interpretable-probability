//! How much of a plant's growth comes from sun, water and feed one at a time, how much from
//! pairs of them, and how much needs all three? And what if the sunny beds also get more
//! water?
//!
//! `cargo run --example how_complicated`

use iprob::{effects, overlap, rat_int, steps, Arrow, Information, Quantity, Rational, Result, Space, Span};

fn main() -> Result<()> {
    let yes_no = |name| Space::new(name, &["no", "yes"]);
    let bed = yes_no("sun")?.times(&yes_no("water")?).times(&yes_no("feed")?);
    let growth = Quantity::new(&bed, |i| {
        let (sun, water, feed) = (i >> 2 & 1, i >> 1 & 1, i & 1);
        rat_int((2 * sun + 2 * water + 4 * sun * water + 4 * sun * water * feed) as i64)
    });

    println!("Every bed equally likely, allowing more at each step:\n");
    let even = Arrow::uniform(&bed)?;
    let (one, two, three) = (Span::patterns(&bed, 1)?, Span::patterns(&bed, 2)?, Span::patterns(&bed, 3)?);
    println!("{}", steps(&even, &[&one, &two, &three], &growth)?.describe(&["one at a time", "pairs", "all three"]));

    println!("Now sunny beds are watered more often. Sun and water, side by side:\n");
    let chance = |i: usize| Rational::new(if (i >> 2 & 1) == (i >> 1 & 1) { 3 } else { 1 }.into(), 16.into());
    let garden = Arrow::state(&bed, &(0..8).map(chance).collect::<Vec<_>>())?;
    let (sun, water) = (Information::factors(&bed, &["sun"])?, Information::factors(&bed, &["water"])?);
    println!("{}", effects(&garden, &[&sun, &water], &growth)?.describe(&["sun", "water"]));

    println!("Could sun and water overlap when every bed is equally likely? {}", overlap(&even, &sun, &water)?.is_some());
    println!("And in this garden? {}", overlap(&garden, &sun, &water)?.is_some());
    Ok(())
}
