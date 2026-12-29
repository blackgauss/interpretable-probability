//! How little can you remember and still answer the question?
//!
//! Things can be put in one group if the answer hardly depends on which of them it was. What
//! that loses is a number of bits. Losses of one step after another add up, so there can be a
//! budget for them.
//!
//! ```bash
//! cargo run --release --example what_to_remember
//! ```

use iprob::{misfit, rat_f64, unseen, Arrow, Counts, Rational, Result, Space};

/// Some points that are not told apart, and how likely it is to be there with each answer.
struct Group {
    points: Vec<usize>,
    chances: Vec<f64>,
}

fn each_alone(rows: impl IntoIterator<Item = Vec<f64>>) -> Vec<Group> {
    rows.into_iter().enumerate().map(|(x, chances)| Group { points: vec![x], chances }).collect()
}

/// How many bits it takes to tell the answer, times how likely the group is.
fn unknown(chances: &[f64]) -> f64 {
    let all: f64 = chances.iter().sum();
    chances.iter().filter(|p| **p > 0.0).map(|p| p * (all / p).log2()).sum()
}

fn together(a: &Group, b: &Group) -> Vec<f64> {
    a.chances.iter().zip(&b.chances).map(|(p, q)| p + q).collect()
}

/// The two groups that cost the least to put together, and how many bits that loses.
fn cheapest(groups: &[Group]) -> Option<(usize, usize, f64)> {
    let pairs = (0..groups.len()).flat_map(|b| (0..b).map(move |a| (a, b)));
    let cost = |(a, b): (usize, usize)| {
        let (one, two) = (&groups[a], &groups[b]);
        (a, b, unknown(&together(one, two)) - unknown(&one.chances) - unknown(&two.chances))
    };
    pairs.map(cost).min_by(|x, y| x.2.total_cmp(&y.2))
}

fn join(groups: &mut Vec<Group>, a: usize, b: usize) {
    let other = groups.remove(b);
    groups[a].chances = together(&groups[a], &other);
    groups[a].points.extend(other.points);
}

/// Put what you know into `n` groups, two at a time.
fn sorted(counts: &Counts, n: usize) -> Vec<Vec<usize>> {
    let all: u64 = counts.rows().iter().flatten().sum();
    let mut groups = each_alone(counts.rows().iter().map(|row| row.iter().map(|&k| k as f64 / all as f64).collect()));
    while groups.len() > n {
        let (a, b, _) = cheapest(&groups).expect("there are two groups");
        join(&mut groups, a, b);
    }
    groups.into_iter().map(|g| g.points).collect()
}

/// The model that gives every group the rates that were seen in it.
fn grouped(counts: &Counts, n: usize) -> Result<Arrow> {
    let mut rows = vec![vec![]; counts.source().size()];
    for points in sorted(counts, n) {
        let often = |y: usize| points.iter().map(|&x| counts.rows()[x][y]).sum::<u64>();
        let all: u64 = (0..counts.target().size()).map(often).sum();
        let rates: Vec<Rational> = (0..counts.target().size()).map(|y| Rational::new(often(y).into(), all.into())).collect();
        points.iter().for_each(|&x| rows[x] = rates.clone());
    }
    Arrow::new(counts.source(), counts.target(), &rows)
}

/// Watch the machine for some days. After each, put together what costs at most `budget` in
/// all, or nothing without a budget. The result is what is unknown at the end, the most
/// groups there were after a day, and all that was lost on the way.
fn watch(days: usize, budget: Option<f64>) -> Result<(f64, usize, f64)> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let machine = Space::new("machine", &["fine", "worn"])?;
    let light = Space::new("light", &["off", "on"])?;
    let overnight = Arrow::new(&machine, &machine, &[vec![r(19, 20), r(1, 20)], vec![r(1, 10), r(9, 10)]])?;
    let shows = Arrow::new(&machine, &light, &[vec![r(4, 5), r(1, 5)], vec![r(3, 10), r(7, 10)]])?;
    // One day: the state of the machine, and what the light shows.
    let day = overnight.then(&shows.graph()?)?;
    let day = [0, 1].map(|before| day.at(before).iter().map(rat_f64).collect::<Vec<_>>());

    let mut groups = each_alone([vec![1.0, 0.0]]); // it starts out fine
    let (mut most, mut lost) = (1, 0.0);
    for _ in 0..days {
        // What you remember and the new light, with the state of the machine as the answer.
        let with_light = |g: &Group, light: usize| -> Vec<f64> {
            (0..2).map(|now| (0..2).map(|before| g.chances[before] * day[before][2 * now + light]).sum()).collect()
        };
        groups = each_alone(groups.iter().flat_map(|g| [with_light(g, 0), with_light(g, 1)]).collect::<Vec<_>>());
        let mut spent = 0.0;
        while let Some((a, b, cost)) = budget.and_then(|most| cheapest(&groups).filter(|c| spent + c.2 <= most)) {
            spent += cost;
            join(&mut groups, a, b);
        }
        (most, lost) = (most.max(groups.len()), lost + spent);
    }
    Ok((groups.iter().map(|g| unknown(&g.chances)).sum(), most, lost))
}

fn main() -> Result<()> {
    println!("1. Did the treatment work? What you know is the size of the stones and the treatment\n");
    let known = Space::new("stones", &["small", "large"])?.times(&Space::new("treatment", &["A", "B"])?);
    let result = Space::new("result", &["worked", "failed"])?;
    let patients = [vec![81, 6], vec![234, 36], vec![192, 71], vec![55, 25]]; // from the example `kidney_stones`
    let seen = Counts::new(&known, &result, &patients)?;
    println!("{:<6}  {:>9}  {:>11}  what is told apart", "groups", "bits lost", "new patient");
    for n in (1..=4).rev() {
        // The search is part of the model, so a patient who is left out has no say in the groups.
        let model = |counts: &Counts| grouped(counts, n);
        let names: Vec<String> = sorted(&seen, n).iter().map(|g| g.iter().map(|&x| known.label(x)).collect::<Vec<_>>().join(" or ")).collect();
        println!("{n:<6}  {:>9.5}  {:>11.5}  {}", misfit(model, &seen)?.value(), unseen(model, &seen)?.value(), names.join(" | "));
    }

    println!("\n2. A machine wears out, and a light warns of it, but not reliably. Is it worn today?\n");
    println!("{:>4}  {:>15}  {:>8}  {:>13}  {:>13}  {:>11}", "days", "budget each day", "remember", "still unknown", "lost, at most", "really lost");
    for (days, budget) in [(15, 0.01), (15, 0.001), (15, 0.0001), (365, 0.01), (365, 0.001), (365, 0.0001)] {
        let (unknown, most, lost) = watch(days, Some(budget))?;
        // With 15 days, there are few enough histories to remember them all.
        let really = if days == 15 { format!("{:.5}", unknown - watch(days, None)?.0) } else { "?".into() };
        println!("{days:>4}  {budget:>15}  {most:>8}  {unknown:>13.5}  {lost:>13.5}  {really:>11}");
    }

    println!("\n3. A trap: two coins, and the question is whether they differ\n");
    let quarter = |yes: bool| if yes { 0.25 } else { 0.0 };
    let differ = |a: usize, b: usize, answer: usize| quarter((a != b) == (answer == 1));
    // The first coin, against the answer alone, and against the answer and the other coin.
    let alone = each_alone((0..2).map(|a| (0..2).map(|y| differ(a, 0, y) + differ(a, 1, y)).collect()));
    let with_other = each_alone((0..2).map(|a| (0..4).map(|i| differ(a, i / 2, i % 2)).collect()));
    println!("Forgetting the first coin loses {:.0} bits if you look at that coin only,", cheapest(&alone).unwrap().2);
    println!("and {:.0} bit if you look at it together with the other one.", cheapest(&with_other).unwrap().2);
    Ok(())
}
