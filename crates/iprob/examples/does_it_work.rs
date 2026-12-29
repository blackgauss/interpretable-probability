//! A drug that helps everyone, and data in which those who took it do worse:
//! doctors give it mostly to severe cases. What can the data say about its effect
//! if severity was recorded, if it was not, and if a lottery offered the drug?
//!
//!     cargo run --example does_it_work

use iprob::{adjust, bounds, Bounds, Diagram, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let split = |p: Rational| vec![p.clone(), r(1, 1) - p];
    let offered = Space::new("offered", &["yes", "no"])?;
    let severity = Space::new("severity", &["severe", "mild"])?;
    let drug = Space::new("drug", &["taken", "not taken"])?;
    let outcome = Space::new("outcome", &["recovers", "does not"])?;

    let world = Diagram::new()
        .with(&offered, &[], &[split(r(1, 2))])?
        .with(&severity, &[], &[split(r(1, 2))])?
        // offered and severe, offered and mild, not offered and severe, ...
        .with(&drug, &["offered", "severity"], &[r(19, 20), r(1, 2), r(3, 5), r(1, 20)].map(split))?
        .with(&outcome, &["drug", "severity"], &[r(2, 5), r(9, 10), r(1, 5), r(4, 5)].map(split))?;

    let seen = world.conditional(&["drug"], &["outcome"])?.arrow;
    println!("Seen: of those who took it {} recover, of the others {}.", seen.at(0)[0], seen.at(1)[0]);

    let effect = |value| Ok(world.set("drug", value)?.joint(&["outcome"])?.at(0)[0].clone());
    let (with, without): (Rational, Rational) = (effect("taken")?, effect("not taken")?);
    println!("True: if all took it {with} would, if nobody did {without}: a gain of {}.\n", &with - &without);

    let by = world.adjustment("drug", "outcome", &["severity"])?.expect("severity is enough");
    let data = world.joint(&["severity", "drug", "outcome"])?;
    let by: Vec<&str> = by.iter().map(String::as_str).collect();
    let after = |value| Ok(adjust(&data, "drug", value, "outcome", &by)?.at(0)[0].clone());
    let (with, without): (Rational, Rational) = (after("taken")?, after("not taken")?);
    println!("With {} recorded, adjusting for it finds the gain from data alone: {}.", by.join(", "), with - without);

    assert_eq!(world.adjustment("drug", "outcome", &[])?, None);
    let gain = [vec![r(1, 1), r(0, 1)], vec![r(-1, 1), r(0, 1)]];
    let without_lottery = world.joint(&["drug", "outcome"])?;
    let with_lottery = world.conditional(&["offered"], &["drug", "outcome"])?.arrow;
    for (what, data) in [("Not recorded", without_lottery), ("Not recorded, but offered by lottery", with_lottery)] {
        if let Bounds::Between { low, high, low_model, .. } = bounds(&data, &gain)? {
            println!("{what}: the gain is between {low} and {high}.");
            let same = low_model.joint(&["drug", "outcome"])? == world.joint(&["drug", "outcome"])?;
            println!("  A model with the lowest gain gives the same data: {same}.");
        }
    }
    Ok(())
}
