//! Two versions of a model that score the same on a test can still disagree somewhere. How far
//! apart can they get, and where?
//!
//! A small network learns the quality of a red wine from 11 measurements. Then its weights are
//! rounded, as one does to make a model smaller, and each version is compared with the first for
//! every input in the ranges of the data, not only for the wines that were seen.
//!
//!     cargo run --release --example compare_models
//!
//! `gap.rs` has the search. `wine.csv` is `winequality-red.csv` from the UCI archive,
//! <https://doi.org/10.24432/C56S3T>, by P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis,
//! under CC BY 4.0.

mod gap;

use gap::{most_above, Gap, Range};
use iprob::network::{Checkpoint, Export, Training};
use iprob::{rat_f64, rat_int, Case, Network, Rational};
use rand::{Rng, SeedableRng};

/// Stop when the limit is this close to a difference that was found: a thousandth of a point.
fn close() -> Rational {
    Rational::new(1.into(), 1000.into())
}

fn main() -> iprob::Result<()> {
    let (names, rows) = wines();
    let n = names.len() - 1;
    let end = |i: usize| (rows.iter().map(|r| &r[i]).min().expect("a wine"), rows.iter().map(|r| &r[i]).max().expect("a wine"));
    let ends: Vec<Range> = (0..n).map(|i| (end(i).0.clone(), end(i).1.clone())).collect();
    // each measurement from 0, the lowest in the data, to 1, the highest
    let share = |row: &[Rational]| row.iter().zip(&ends).map(|(x, (low, high))| (x - low) / (high - low)).collect::<Vec<_>>();
    let cases: Vec<Case> = rows.iter().map(|r| (share(&r[..n]), vec![r[n].clone()])).collect();
    let part = |which: &[usize]| cases.iter().enumerate().filter(|(i, _)| which.contains(&(i % 5))).map(|c| c.1.clone()).collect::<Vec<_>>();
    let (test, choose, train) = (part(&[0]), part(&[1]), part(&[2, 3, 4]));
    let within = vec![(rat_int(0), rat_int(1)); n];

    let learn = |seed| Training { seed, epochs: 100, ..Default::default() }.fit(&names[..n], &["quality"], &[8], &train, &choose);
    let at_bits = |learned: &Checkpoint, bits| -> iprob::Result<Network> { Ok(learned.export(&train, Export { bits, ..Default::default() })?.network) };
    let learned = learn(1)?;
    let first = at_bits(&learned, 16)?;
    let mut others = vec![];
    for bits in [8, 6, 4] {
        others.push((format!("{bits} bits"), at_bits(&learned, bits)?));
    }
    others.push(("other start".into(), at_bits(&learn(2)?, 16)?));

    println!("{} red wines, {n} measurements each, and a quality from {} to {}. A network with 8 units", rows.len(), end(n).0, end(n).1);
    println!("learns the quality, with 16 bits after the point in each weight. Its mean squared error on");
    println!("{} wines that it did not see is {:.3}.\n", test.len(), rat_f64(&first.error(&test)?));
    println!("How far is another version from it, in points of quality?\n");
    println!("               error on   most on     most on 2,000    most for any input, proved");
    println!("  version      the test   the wines   random inputs   at least    at most     steps");
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);
    let random: Vec<Vec<Rational>> =
        (0..2_000).map(|_| (0..n).map(|_| Rational::new(rng.random_range(0..=1024i64).into(), 1024.into())).collect()).collect();
    let mut worst = None;
    for (name, other) in &others {
        let far = |x: &[Rational]| -> iprob::Result<Rational> { Ok(iprob::rat_abs(&(&other.at(x)?[0] - &first.at(x)?[0]))) };
        let most = |all: Vec<&Vec<Rational>>| all.into_iter().try_fold(rat_int(0), |most, x| Ok::<_, iprob::Error>(most.max(far(x)?)));
        let (wines, random) = (most(cases.iter().map(|c| &c.0).collect())?, most(random.iter().collect())?);
        let above = most_above(other, &first, 0, &within, &close(), 4_000)?;
        let below = most_above(&first, other, 0, &within, &close(), 4_000)?;
        let (limit, steps) = ((&above.limit).max(&below.limit).clone(), above.steps + below.steps);
        let Gap { found, at, .. } = if above.found > below.found { above } else { below };
        println!(
            "  {name:<12} {:<10.3} {:<11.3} {:<16.3} {:<11.3} {:<11.3} {steps}",
            rat_f64(&other.error(&test)?), rat_f64(&wines), rat_f64(&random), rat_f64(&found), up(&limit)
        );
        assert!(far(&at)? == found && wines <= limit && random <= limit);
        if name == "4 bits" {
            worst = Some((at, first.clone(), other.clone()));
        }
    }

    let (at, first, other) = worst.expect("one has 4 bits");
    println!("\nThe version with 4 bits is furthest from the first one here:\n");
    for ((name, x), (low, high)) in names.iter().zip(&at).zip(&ends) {
        println!("  {name:<21} {:>8.3}   of {} to {}", rat_f64(&(low + x * (high - low))), rat_f64(low), rat_f64(high));
    }
    println!("\n  The first says {:.3}, and this one {:.3}.", rat_f64(&first.at(&at)?[0]), rat_f64(&other.at(&at)?[0]));
    println!("\nNobody may ever make such a wine: each measurement is in its range, but not all of them");
    println!("together need to make sense. What is proved is that no input in the ranges does worse.");
    Ok(())
}

/// Three digits after the point, and never less than the number.
fn up(x: &Rational) -> f64 {
    rat_f64(&((x * rat_int(1000)).ceil() / rat_int(1000)))
}

/// The names of the columns, and the numbers as they are written.
fn wines() -> (Vec<&'static str>, Vec<Vec<Rational>>) {
    let number = |text: &str| {
        let (whole, rest) = text.split_once('.').unwrap_or((text, ""));
        let digits: i64 = format!("{whole}{rest}").parse().expect("a number");
        Rational::new(digits.into(), 10i64.pow(rest.len() as u32).into())
    };
    let mut lines = include_str!("wine.csv").lines();
    let names = lines.next().expect("a header").split(';').map(|s| s.trim_matches('"')).collect();
    (names, lines.map(|line| line.split(';').map(number).collect()).collect())
}
