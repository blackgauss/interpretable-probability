//! A forecast that is right for every site and wrong for every device. Being right is
//! always relative to a view: a forecast is right for a view if its error has mean 0
//! given that view.
//!
//!     cargo run --example coarser_view

use iprob::{given, rat_int, Arrow, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let place = Space::new("site", &["news", "games"])?.times(&Space::new("device", &["desktop", "mobile"])?);
    let click = Space::new("click", &["yes", "no"])?;
    let visits = Arrow::state(&place, &[r(3, 10), r(2, 10), r(1, 10), r(4, 10)])?;
    let chance = |p: Rational| vec![p.clone(), rat_int(1) - p];
    let clicks = Arrow::new(&place, &click, &[r(1, 100), r(6, 100), r(1, 100), r(11, 100)].map(chance))?;

    let world = visits.then(&clicks.graph()?)?; // site, device and click together
    let all = world.target().clone();
    let (site, device, both) =
        (Arrow::wires(&all, &[0])?, Arrow::wires(&all, &[1])?, Arrow::wires(&all, &[0, 1])?);
    let clicked: Vec<Rational> = (0..all.size()).map(|i| rat_int((i % 2 == 0) as i64)).collect();

    let forecast = given(&world, &site, &clicked)?;
    println!("The best forecast that knows only the site:\n\n{}", forecast.describe());

    let error: Vec<Rational> =
        (0..all.size()).map(|i| &clicked[i] - forecast.at(i / 4).expect("every site is visited")).collect();
    println!("Its error, seen by site:\n\n{}", given(&world, &site, &error)?.describe());
    println!("The same error, seen by device:\n\n{}", given(&world, &device, &error)?.describe());

    let better = given(&world, &both, &clicked)?;
    println!("The best forecast that knows both:\n\n{}", better.describe());
    let again = better.through(&Arrow::wires(better.view(), &[0])?)?;
    println!("Averaged over devices, it is the first forecast again: {}", again == forecast);
    Ok(())
}
