//! Which causes add up, and which act together? Do not choose one model, but list the
//! simplest ones that the data do not rule out.
//!
//!     cargo run --release --example which_models

use iprob::{rat_f64, Arrow, Candidates, Counts, Interval, Rational, Result, Space};
use rand::{Rng, SeedableRng};

fn main() -> Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let device = Space::new("device", &["desktop", "mobile"])?;
    let hour = Space::new("hour", &["day", "evening"])?;
    let place = Space::new("place", &["top", "side"])?;
    let causes = device.times(&hour).times(&place);
    let click = Space::new("click", &["yes", "no"])?;

    // The truth, which the search does not see: an evening on a mobile does 15 points more
    // than adding up, and the side of the page always does 5 points less.
    let yes = [20, 15, 30, 25, 25, 20, 50, 45];
    let truth = Arrow::new(&causes, &click, &yes.map(|p| vec![r(p, 100), r(100 - p, 100)]))?;
    println!("The truth: {}", truth.order().describe());

    // In the evening nearly everybody is on a mobile.
    let share = [20, 20, 2, 3, 5, 5, 20, 25];
    let visits = Arrow::state(&causes, &share.map(|p| r(p, 100)))?;
    let clicks = visits.then(&truth)?.at(0)[0].clone();
    println!("The chance of a click over all visits is {:.2}%.\n", 100.0 * rat_f64(&clicks));

    let miss = r(1, 20);
    let points = |i: &Interval| format!("{:.1}% to {:.1}%", 100.0 * rat_f64(&i.low), 100.0 * rat_f64(&i.high));
    for each in [50, 500, 1_500, 5_000, 50_000] {
        let g = &mut rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let mut draw = |p: i64| (0..each).filter(|_| g.random_range(0..100) < p).count() as u64;
        let rows = yes.map(|p| draw(p)).map(|k| vec![k, each - k]);
        let found = Candidates::of_counts(&Counts::new(&causes, &click, &rows)?, &miss)?;
        println!("{each} visits of each kind. {}", found.describe());
        for shape in found.simplest() {
            let range = shape.range(&visits, "yes")?.expect("possible");
            println!("  clicks over all visits, if it is this one: {}", points(&range));
        }
        let any = found.anything().range(&visits, "yes")?.expect("possible");
        println!("  whatever it is:                            {}\n", points(&any));
    }
    println!("With 500 of each, one model gives a very narrow range, and a wrong one. It is narrow");
    println!("because that model is nearly ruled out. Only the last range is safe to rely on.");
    Ok(())
}
