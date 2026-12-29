//! A finite value and numbers together: learn what two kinds of penguin look like, then
//! say which kind one is, from its island and its measurements. (The numbers are made up.)
//!
//!     cargo run --example which_group

use iprob::{Arrow, Mixed, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let kind = Space::new("kind", &["small", "tall"])?;
    let island = Space::new("island", &["north", "south"])?;
    let cases: Vec<(usize, Vec<Rational>)> =
        [(0, 38, 181), (0, 40, 186), (0, 37, 190), (0, 41, 191), (1, 46, 210), (1, 48, 222), (1, 50, 215), (1, 44, 213)]
            .iter()
            .map(|&(k, bill, wing)| (k, vec![r(bill, 1), r(wing, 1)]))
            .collect();

    println!("1. What the kinds look like, learned from eight birds.\n");
    let birds = Mixed::of_data(&kind, &["bill", "wing"], &cases)?;
    println!("{}", birds.describe());

    println!("2. Why bills differ in length.\n");
    let m = birds.moments()?;
    println!("  variance in all                  {}", m.whole.noise()[0][0]);
    println!("  between the kinds                {}", m.between[0][0]);
    println!("  within a kind, on average        {}\n", m.within[0][0]);

    println!("3. Which kind is it? Small ones mostly live in the north, tall ones in the south.\n");
    let lives = Arrow::new(&kind, &island, &[vec![r(4, 5), r(1, 5)], vec![r(1, 10), r(9, 10)]])?;
    // keep the kind and the measurements, and add the island
    let lives = Mixed::from(&lives.graph()?).beside(&Mixed::identity(&Space::unit(), &["bill", "wing"])?)?;
    let all = birds.then(&lives)?;
    let percent = |x: &Rational| format!("{:.10}%", 100.0 * iprob::rat_f64(x));
    let show = |what: &str, birds: &Mixed, seen: &[(&str, Rational)]| -> iprob::Result<()> {
        // the points are (small, north), (small, south), (tall, north), (tall, south)
        let which = birds.which(seen)?;
        let tall = (&which[2].low + &which[3].low, &which[2].high + &which[3].high);
        println!("  {what:<32} tall: {} to {}", percent(&tall.0), percent(&tall.1));
        Ok(())
    };
    let bill = [("bill", r(42, 1))];
    let both = [("bill", r(42, 1)), ("wing", r(200, 1))];
    show("nothing", &all, &[])?;
    show("bill 42", &all, &bill)?;
    show("bill 42, in the south", &all.when("island", "south")?, &bill)?;
    show("bill 42, wing 200", &all, &both)?;
    show("bill 42, wing 200, in the south", &all.when("island", "south")?, &both)
}
