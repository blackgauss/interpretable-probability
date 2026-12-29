//! Numbers instead of finite sets: fitting a line, following something that moves and
//! choosing between instruments, all with the same kind of arrow and in exact fractions.
//!
//!     cargo run --example straight_lines

use iprob::{Gauss, GaussComparison, Rational};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());

    println!("1. Fit a line: hours of study and marks.\n");
    let rows: Vec<Vec<Rational>> =
        [[1, 52], [2, 55], [3, 61], [4, 60], [5, 70]].iter().map(|row| row.iter().map(|&v| r(v, 1)).collect()).collect();
    let data = Gauss::of_data(&["hours", "marks"], &rows)?;
    println!("{}", data.conditional(&["hours"], &["marks"])?.arrow.describe());
    println!("The other way round it is another line, not the first one solved for hours:\n");
    println!("{}", data.conditional(&["marks"], &["hours"])?.arrow.describe());

    println!("2. Follow a cart that moves about 1 a second, from blurred sightings.\n");
    let step = Gauss::new(&["cart"], &["cart"], &[vec![r(1, 1)]], &[r(1, 1)], &[vec![r(1, 4)]])?;
    let look = Gauss::new(&["cart"], &["seen"], &[vec![r(1, 1)]], &[r(0, 1)], &[vec![r(1, 1)]])?;
    let mut cart = Gauss::state(&["cart"], &[r(0, 1)], &[vec![r(1, 1)]])?;
    println!("  second  seen  cart        variance");
    for (second, seen) in [r(2, 1), r(2, 1), r(7, 2), r(5, 1)].into_iter().enumerate() {
        let both = cart.then(&step)?.then(&look.graph()?)?;
        cart = both.given(&[("seen", seen.clone())], &["cart"])?;
        println!("  {:<6}  {:<4}  {:<10}  {}", second + 1, seen.to_string(), cart.shift()[0].to_string(), cart.noise()[0][0]);
    }

    println!("\n3. Two scales weigh a and b. Is one of them better for every purpose?\n");
    let o = r(0, 1);
    let scales = |a: [Rational; 2], b: [Rational; 2], v: Rational| {
        let noise = [vec![v.clone(), o.clone()], vec![o.clone(), v.clone()]];
        Gauss::new(&["a", "b"], &["first", "second"], &[a.to_vec(), b.to_vec()], &[o.clone(), o.clone()], &noise)
    };
    let apart = scales([r(1, 1), r(0, 1)], [r(0, 1), r(1, 1)], r(1, 1))?;
    let mixed = scales([r(1, 1), r(1, 1)], [r(1, 1), r(-1, 1)], r(1, 1))?;
    for (name, one, other) in [("sum and difference", &mixed, &apart), ("one at a time", &apart, &mixed)] {
        match one.compare(other)? {
            GaussComparison::Imitates(by) => {
                println!("Weighing {name} can do all that the other can. To imitate it:\n\n{}", by.describe());
            }
            GaussComparison::Fails { direction, first, second } => {
                let by: Vec<String> = direction.iter().map(Rational::to_string).collect();
                println!("Weighing {name} cannot. Change a and b by ({}): that shows with strength", by.join(", "));
                println!("{first} here and {second} in the other.\n");
            }
        }
    }
    Ok(())
}
