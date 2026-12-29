//! Read a small neural network: everything that it does, how high it can go, and whether
//! another network with the same answers on the examples is the same.
//!
//!     cargo run --example read_a_network

use iprob::{Cut, Extreme, Rational, Regions};

fn main() -> iprob::Result<()> {
    let v = |row: &[i64]| row.iter().map(|&x| Rational::from_integer(x.into())).collect::<Vec<_>>();
    let show = |x: &[Rational]| x.iter().map(Rational::to_string).collect::<Vec<_>>().join(", ");
    let build = |units: [&[i64]; 2], shift: &[i64], sum: &[i64]| {
        let layers = [(vec![v(units[0]), v(units[1])], v(shift)), (vec![v(sum)], v(&[0]))];
        Regions::network(&["a", "b"], &["light"], &layers)
    };

    println!("A light with two switches is on if exactly one of them is. Two networks do that:\n");
    let first = build([&[1, 1], &[1, 1]], &[0, -1], &[1, -2])?;
    let second = build([&[1, -1], &[-1, 1]], &[0, 0], &[1, 1])?;
    println!("  a  b  first  second");
    for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let x = v(&[a, b]);
        println!("  {a}  {b}  {:<5}  {}", show(&first.at(0, &x)?.1), show(&second.at(0, &x)?.1));
    }
    println!("\n1. All that the first one does:\n\n{}", first.describe());
    println!("   All that the second one does:\n\n{}", second.describe());

    println!("2. How far can they go, with both switches anywhere from 0 to 1?\n");
    let zero_to_one = Cut::within(&vec![(v(&[0])[0].clone(), v(&[1])[0].clone()); 2]);
    for (name, net) in [("first", &first), ("second", &second)] {
        for (what, found) in [("highest", net.highest("light", &zero_to_one)?), ("lowest", net.lowest("light", &zero_to_one)?)] {
            if let Extreme::Is { value, at, proof, .. } = found {
                println!("  {name:<6}  {what:<7}  {value} at ({}), proved in {} regions", show(&at.1), proof.len());
            }
        }
    }

    println!("\n3. Are they the same between 0 and 1?\n");
    match first.differ(&second, &zero_to_one)? {
        None => println!("  Yes, everywhere."),
        Some((_, x)) => println!(
            "  No. At ({}) the first gives {} and the second {}.",
            show(&x),
            show(&first.at(0, &x)?.1),
            show(&second.at(0, &x)?.1)
        ),
    }
    Ok(())
}
