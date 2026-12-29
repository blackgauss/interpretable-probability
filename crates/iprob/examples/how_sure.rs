//! The drug of `does_it_work`, but with a number of patients instead of known
//! chances. How many does it take to be sure that the drug helps?
//!
//!     cargo run --release --example how_sure

use iprob::{adjusted_effect, effect_bounds, fisher, proportion, rat_f64, rat_int, Arrow, Bounds, Counts, Diagram, Rational, Space};

fn main() -> iprob::Result<()> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let split = |p: Rational| vec![p.clone(), r(1, 1) - p];
    let points = |x: &Rational| format!("{:+.1}", 100.0 * rat_f64(x));
    let miss = r(1, 20);

    let group = Space::new("group", &["drug", "no drug"])?;
    let outcome = Space::new("outcome", &["recovers", "does not"])?;
    println!("A small trial: 8 of 10 recover with the drug, 4 of 10 without.");
    for (who, hits) in [("with", 8), ("without", 4)] {
        let i = proportion(hits, 10, &miss)?;
        println!("  The chance {who} it is between {:.3} and {:.3}.", rat_f64(&i.low), rat_f64(&i.high));
    }
    let luck = fisher(&Counts::new(&group, &outcome, &[vec![8, 2], vec![4, 6]])?)?;
    println!("  If the drug did nothing, a split at least as unusual has chance {luck}, about {:.2}.\n", rat_f64(&luck));

    let offered = Space::new("offered", &["yes", "no"])?;
    let severity = Space::new("severity", &["severe", "mild"])?;
    let drug = Space::new("drug", &["taken", "not taken"])?;
    let world = Diagram::new()
        .with(&offered, &[], &[split(r(1, 2))])?
        .with(&severity, &[], &[split(r(1, 2))])?
        .with(&drug, &["offered", "severity"], &[r(19, 20), r(1, 2), r(3, 5), r(1, 20)].map(split))?
        .with(&outcome, &["drug", "severity"], &[r(2, 5), r(9, 10), r(1, 5), r(4, 5)].map(split))?;
    let recorded = world.joint(&["severity", "drug", "outcome"])?;
    let lottery = world.conditional(&["offered"], &["drug", "outcome"])?.arrow;

    // samples in which every share is exactly what it should be
    let sample = |of: &Arrow, patients: i64| {
        let each = rat_int(patients) / rat_int(of.source().size() as i64);
        let count = |p: &Rational| u64::try_from((p * &each).to_integer()).expect("not negative");
        let rows: Vec<Vec<u64>> = of.kernel().rows().iter().map(|r| r.iter().map(count).collect()).collect();
        Counts::new(of.source(), of.target(), &rows)
    };
    let gain = [vec![r(1, 1), r(0, 1)], vec![r(-1, 1), r(0, 1)]];
    println!("The drug that goes to severe cases. It gains 15 points; what can a sample say?\n");
    println!("{:>10}   {:^18}   {:^18}", "patients", "severity recorded", "only a lottery");
    for patients in [1_600, 16_000, 160_000, 1_600_000] {
        let known = adjusted_effect(&sample(&recorded, patients)?, "drug", "outcome", &["severity"], &gain, &miss)?;
        let known = format!("{} to {}", points(&known.low), points(&known.high));
        let blind = match effect_bounds(&sample(&lottery, patients)?, &gain, &miss)? {
            Bounds::Between { low, high, .. } => format!("{} to {}", points(&low), points(&high)),
            Bounds::Refuted { .. } => "refuted".into(),
        };
        println!("{patients:>10}   {known:^18}   {blind:^18}");
    }
    println!("\nMore patients close the first range. The second stops at -33 to +27: what is");
    println!("missing there is not patients, but knowing how severe the cases were.");
    Ok(())
}
