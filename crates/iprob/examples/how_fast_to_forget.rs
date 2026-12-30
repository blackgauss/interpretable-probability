//! How much should old data count? That follows from how you think the world moves.
//!
//! Something you cannot see changes from day to day, by one arrow. What you see depends on
//! it, by another. Each day you let what you believe move, and then learn from what you see.
//! There is no window to choose: the first arrow says how fast to forget, and the days
//! themselves say which arrow predicts them best.
//!
//! ```bash
//! cargo run --release --example how_fast_to_forget
//! ```

use iprob::{rat_f64, rat_int, reweigh, Arrow, Diagram, Gauss, HiddenClass, Rational, Result, Space};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::LN_2;

const VISITORS: usize = 20;

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

/// What you believe after each day: let it move, then learn from what you see.
fn follow(start: &Arrow, moves: &Arrow, shows: &Arrow, days: &[usize]) -> Result<Vec<Arrow>> {
    let mut now = start.clone();
    let day = |&seen: &usize| {
        let fits: Vec<Rational> = (0..shows.source().size()).map(|x| shows.at(x)[seen].clone()).collect();
        now = reweigh(&now.then(moves)?, &fits)?;
        Ok(now.clone())
    };
    days.iter().map(day).collect()
}

/// All days in one diagram, with the same two arrows every day.
fn story(start: &Arrow, moves: &Arrow, shows: &Arrow, length: usize) -> Result<Diagram> {
    let named = |space: &Space, t: usize| {
        let labels: Vec<String> = (0..space.size()).map(|i| space.label(i)).collect();
        Space::new(&format!("{} {t}", space.name()), &labels.iter().map(String::as_str).collect::<Vec<_>>())
    };
    (1..=length).try_fold(Diagram::new(), |all, t| {
        let (hidden, seen, before) = (named(shows.source(), t)?, named(shows.target(), t)?, format!("{} {}", shows.source().name(), t - 1));
        let all = if t == 1 { all.with(&hidden, &[], start.kernel().rows())? } else { all.with(&hidden, &[&before], moves.kernel().rows())? };
        all.with(&seen, &[&hidden.name()], shows.kernel().rows())
    })
}

fn draw(from: &[Rational], g: &mut ChaCha8Rng) -> usize {
    let mut u = g.random::<f64>();
    from.iter().position(|p| { u -= rat_f64(p); u < 0.0 }).unwrap_or(0)
}

fn main() -> Result<()> {
    // The rate at which visitors to a shop buy something: 5%, 10%, up to 95%.
    let percent: Vec<String> = (1..20).map(|k| format!("{}%", 5 * k)).collect();
    let rate = Space::new("rate", &percent.iter().map(String::as_str).collect::<Vec<_>>())?;
    let rates: Vec<Rational> = (1..20).map(|k| r(k, 20)).collect();
    let n = rate.size();

    // What you see: how many of 20 visitors buy.
    let buyers = Space::numbered("buyers", VISITORS + 1)?;
    let one = |p: &Rational, row: &[Rational]| -> Vec<Rational> {
        let at = |k: usize| row.get(k).cloned().unwrap_or(rat_int(0));
        (0..=row.len()).map(|k| at(k) * (rat_int(1) - p) + if k > 0 { at(k - 1) * p } else { rat_int(0) }).collect()
    };
    let shows = Arrow::new(&rate, &buyers, &rates.iter().map(|p| (0..VISITORS).fold(vec![rat_int(1)], |row, _| one(p, &row))).collect::<Vec<_>>())?;

    // Three ways in which the rate may move overnight.
    let to = |chance: &dyn Fn(usize, usize) -> Rational| -> Result<Arrow> {
        Arrow::new(&rate, &rate, &(0..n).map(|x| (0..n).map(|y| chance(x, y)).collect()).collect::<Vec<_>>())
    };
    let step = |x: usize, y: usize| [x.saturating_sub(1), x, x, x, (x + 1).min(n - 1)].iter().filter(|&&z| z == y).count();
    let worlds = [
        ("stands still", Arrow::identity(&rate)?),
        ("drifts", to(&|x, y| r(step(x, y) as i64, 5))?),
        ("jumps", to(&|x, y| r(1, 20 * n as i64) + if x == y { r(19, 20) } else { rat_int(0) })?),
    ];
    let start = Arrow::uniform(&rate)?;

    println!("1. The rate you believe in, if about 4 of 20 visitors buy, and then suddenly 12\n");
    let days = [4, 5, 3, 4, 4, 3, 5, 4, 12, 11, 13, 12];
    let believed = worlds.iter().map(|(_, moves)| follow(&start, moves, &shows, &days)).collect::<Result<Vec<_>>>()?;
    println!("{:>4}  {:>6}  {:>12}  {:>6}  {:>6}", "day", "buyers", worlds[0].0, worlds[1].0, worlds[2].0);
    for (t, seen) in days.iter().enumerate() {
        let mean = |k: usize| Ok::<_, iprob::Error>(100.0 * rat_f64(&believed[k][t].average(&rates)?[0]));
        println!("{:>4}  {seen:>6}  {:>11.0}%  {:>5.0}%  {:>5.0}%", t + 1, mean(0)?, mean(1)?, mean(2)?);
    }

    println!("\n2. With normal noise, how much each day counts for what you believe on day 6\n");
    let names: Vec<String> = (1..=6).map(|t| format!("day {t}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    println!("{:<12}  {}", "", names.join("  "));
    for (name, moved) in [("stands still", rat_int(0)), ("drifts", r(1, 2))] {
        // It moves with variance `moved`, and is seen with variance 1. Keep all that was seen.
        let mut all = Gauss::state(&["now"], &[rat_int(0)], &[vec![rat_int(1) - &moved]])?;
        for day in &names {
            let kept: Vec<&str> = all.to()[1..].iter().map(String::as_str).collect();
            let moves = Gauss::new(&["now"], &["now"], &[vec![rat_int(1)]], &[rat_int(0)], &[vec![moved.clone()]])?;
            let look = Gauss::new(&["now"], &[day], &[vec![rat_int(1)]], &[rat_int(0)], &[vec![rat_int(1)]])?;
            all = all.then(&moves.then(&look.graph()?)?.beside(&Gauss::identity(&kept)?)?)?;
        }
        let counts = all.conditional(&names, &["now"])?.arrow;
        println!("{name:<12}  {}", counts.matrix()[0].iter().map(|c| format!("{:>5}", c.to_string())).collect::<Vec<_>>().join("  "));
    }

    println!("\n3. Can the days tell which it is? Bits to tell the next day: less is better\n");
    let (runs, length) = (200, 60);
    let class = HiddenClass::markov(&rate, &buyers, length)?;
    let stories = worlds.iter().map(|(_, moves)| story(&start, moves, &shows, length)).collect::<Result<Vec<_>>>()?;
    // The bits for a whole history are those for each day, given the days before it, added up.
    let bits = |story: &Diagram, cases: &[Vec<usize>]| Ok::<_, iprob::Error>(-class.score(story, cases)? * cases.len() as f64 / LN_2);
    // With a window, the rate is taken to stand still, but only the last days are looked at.
    let window = |last: usize, cases: &[Vec<usize>]| {
        let cut = |with: usize| -> Vec<Vec<usize>> {
            cases.iter().flat_map(|days| (0..length).map(move |t| days[t.saturating_sub(last)..t + with].to_vec())).collect()
        };
        Ok::<_, iprob::Error>(bits(&stories[0], &cut(1))? - bits(&stories[0], &cut(0))?)
    };
    print!("{:<17}", "the rate really");
    worlds.iter().for_each(|(name, _)| print!("  {:>14}", format!("\"{name}\"")));
    println!("  {:>14}  {:>14}", "last 7 days", "last 20 days");
    let g = &mut ChaCha8Rng::seed_from_u64(1);
    for (name, truth) in &worlds {
        let mut history = || -> Vec<usize> {
            let mut hidden = draw(start.at(0), g);
            let mut day = |t| {
                if t > 0 {
                    hidden = draw(truth.at(hidden), g);
                }
                draw(shows.at(hidden), g)
            };
            (0..length).map(&mut day).collect()
        };
        let cases: Vec<Vec<usize>> = (0..runs).map(|_| history()).collect();
        let assumed = stories.iter().map(|story| bits(story, &cases));
        let all = assumed.chain([window(7, &cases), window(20, &cases)]).collect::<Result<Vec<_>>>()?;
        println!("{name:<17}{}", all.iter().map(|b| format!("  {:>14.3}", b / (runs * length) as f64)).collect::<String>());
    }
    Ok(())
}
