//! Do the causes of something add up, or do some of them act together? The answer says how
//! much must be known about them.
//!
//! `cargo run --example do_causes_interact`

use iprob::{Arrow, Rational, Result, Space};

fn main() -> Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let device = Space::new("device", &["desktop", "mobile"])?;
    let hour = Space::new("hour", &["day", "evening"])?;
    let visit = device.times(&hour);
    let click = Space::new("click", &["yes", "no"])?;
    // desktop by day, desktop in the evening, mobile by day, mobile in the evening
    let site = |yes: [i64; 4]| Arrow::new(&visit, &click, &yes.map(|y| vec![r(y, 10), r(10 - y, 10)]));

    let adds_up = site([1, 4, 3, 6])?;
    println!("One site, where the causes add up:\n\n{}", adds_up.order().describe());
    let together = site([1, 4, 3, 8])?;
    println!("Another, where an evening on a mobile does more:\n\n{}", together.order().describe());

    println!("Half of all visits are mobile, and half are in the evening. That is all you know.");
    println!("The chance of a click, if these two\n");
    println!("  {:<22} {:>9} {:>13}", "", "first site", "second site");
    for (what, both) in [("have nothing in common", 1), ("always go together", 2), ("never do", 0)] {
        let visits = Arrow::state(&visit, &[r(both, 4), r(2 - both, 4), r(2 - both, 4), r(both, 4)])?;
        let chance = |site: &Arrow| Ok(visits.then(site)?.at(0)[0].to_string());
        println!("  {what:<22} {:>9} {:>13}", chance(&adds_up)?, chance(&together)?);
    }
    println!("\nFor the first site it makes no difference. For the second, you have to find out.\n");

    // Rules over three switches.
    let switch = |name| Space::new(name, &["off", "on"]);
    let three = switch("a")?.times(&switch("b")?).times(&switch("c")?);
    let light = switch("light")?;
    println!("Three switches and a light:\n");
    println!("The light copies the first switch. {}", Arrow::wires(&three, &[0])?.order().describe());
    let any = Arrow::function(&three, &light, |x| (x > 0) as usize)?;
    println!("Any switch turns it on. {}", any.order().describe());
    Ok(())
}
