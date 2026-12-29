//! Can you beat a fair game by choosing when to quit, or how much to bet? And in a game that
//! is not fair, how much of a loss is bad luck?
//!
//! At most four rounds, each won or lost. What you know grows from round to round (a
//! *filtration*). A fair game is a *martingale*: given what you know now, you expect to have
//! later what you have now. A rule for when to quit is a *stopping time*: whether to go on
//! may depend only on what you know by then.
//!
//! ```bash
//! cargo run --example when_to_quit
//! ```

use iprob::{doob, martingale_test, rat_f64, rat_int, stopping_time, Arrow, Filtration, Information, Measure, Quantity, Rational, Result, Space};

const ROUNDS: [&str; 4] = ["1st", "2nd", "3rd", "4th"];

/// Every rule for when to quit with this many rounds left. It says after how many rounds you
/// quit, for each way they can go. You quit now, or play one and follow a rule for each result.
fn rules(left: u32) -> Vec<Vec<usize>> {
    let mut all = vec![vec![0; 1 << left]];
    if left > 0 {
        let later = rules(left - 1);
        for won in &later {
            all.extend(later.iter().map(|lost| won.iter().chain(lost).map(|rounds| rounds + 1).collect()));
        }
    }
    all
}

fn main() -> Result<()> {
    let rounds = ROUNDS.iter().try_fold(Space::unit(), |all, name| Ok(all.times(&Space::new(name, &["won", "lost"])?)))?;
    let ways = rounds.size();
    // Four rounds in which each is won with the same chance.
    let game = |win: Rational| -> Result<Measure> {
        let one = |name| Arrow::state(&Space::new(name, &["won", "lost"])?, &[win.clone(), rat_int(1) - &win]);
        ROUNDS[1..].iter().try_fold(one(ROUNDS[0])?, |all, name| all.beside(&one(name)?))?.measure()
    };
    // What you know after each round, from none to all four.
    let known = (0..=4).map(|t| Information::factors(&rounds, &ROUNDS[..t])).collect::<Result<Vec<_>>>()?;
    let filtration = Filtration::new(&known.iter().map(|k| k.atoms().atoms().to_vec()).collect::<Vec<_>>())?;
    // What you have after each round, if the stake depends on how many rounds were lost before.
    let won = |i: usize, t: usize| i >> (3 - t) & 1 == 0;
    let playing = |stake: &dyn Fn(usize, usize) -> i64| -> Vec<Vec<Rational>> {
        let after = |i, t| (0..t).map(|s| if won(i, s) { stake(i, s) } else { -stake(i, s) }).sum();
        (0..=4).map(|t| (0..ways).map(|i| rat_int(after(i, t))).collect()).collect()
    };
    let quitting = |has: &[Vec<Rational>], rule: &[usize]| -> Vec<Rational> { (0..ways).map(|i| has[rule[i]][i].clone()).collect() };
    // Whether "you have quit by now" is something you know by now.
    let is_rule = |rule: &[usize]| -> Result<bool> {
        known.iter().enumerate().try_fold(true, |ok, (t, k)| Ok(ok && k.settles(&Quantity::event(&rounds, |i| rule[i] <= t))?))
    };

    let fair = game(Rational::new(1.into(), 2.into()))?;
    let flat = playing(&|_, _| 1);
    println!("1. A fair coin, 1 on each round\n");
    println!("A fair game: {}\n", martingale_test(&fair, &flat, &filtration)?.is_martingale);
    let first = |stop: &dyn Fn(usize, usize) -> bool| -> Vec<usize> { (0..ways).map(|i| (0..4).find(|&t| stop(i, t)).unwrap_or(4)).collect() };
    let highest = |i: usize| (0..=4).map(|t| &flat[t][i]).max().unwrap();
    let plans = [
        ("play all four", vec![4; ways]),
        ("when 1 ahead", first(&|i, t| flat[t][i] >= rat_int(1))),
        ("after the first loss", first(&|i, t| t > 0 && !won(i, t - 1))),
        ("at the highest point", first(&|i, t| &flat[t][i] == highest(i))),
    ];
    println!("{:<20}  {:>9}  {:>6}  {:>5}  a rule you can follow", "quit", "end ahead", "rounds", "gain");
    for (name, rule) in &plans {
        let gain = quitting(&flat, rule);
        let ahead: Rational = fair.weights().iter().zip(&gain).filter(|(_, g)| **g > rat_int(0)).map(|(p, _)| p).sum();
        let (length, gain) = (stopping_time(&fair, rule)?.mean, fair.expectation(&gain));
        println!("{name:<20}  {:>9}  {:>6}  {:>5}  {}", ahead.to_string(), length.to_string(), gain.to_string(), is_rule(rule)?);
    }
    let all = rules(4);
    let zero = all.iter().filter(|rule| fair.expectation(&quitting(&flat, rule)) == rat_int(0)).count();
    println!("\nRules that can be followed: {}. With an expected gain of exactly 0: {zero}.", all.len());

    println!("\n2. The same coin, but double the stake after each loss, and quit after a win\n");
    let doubling = playing(&|i, t| if (0..t).any(|s| won(i, s)) { 0 } else { 1 << t });
    println!("A fair game: {}", martingale_test(&fair, &doubling, &filtration)?.is_martingale);
    let chance = |gain: i64| -> Rational { fair.weights().iter().zip(&doubling[4]).filter(|(_, g)| **g == rat_int(gain)).map(|(p, _)| p).sum() };
    println!("You win 1 with chance {} and lose 15 with chance {}: {} on average.", chance(1), chance(-15), fair.expectation(&doubling[4]));

    println!("\n3. The same bets on red at a roulette wheel with 18 red pockets of 38\n");
    let wheel = game(Rational::new(18.into(), 38.into()))?;
    println!("A fair game: {}", martingale_test(&wheel, &doubling, &filtration)?.is_martingale);
    let parts = doob(&wheel, &doubling, &filtration)?;
    let (edge, luck) = (&parts.predictable[3], &parts.martingale[3]);
    println!("What you have is what the wheel takes, known before each round, plus luck, a fair game:\n");
    println!("{:<20}  {:>14}  {:>4}  {:>10}  {:>7}", "rounds", "chance", "have", "wheel", "luck");
    for (name, at) in [("won", 0), ("lost, won", 8), ("lost, lost, won", 12), ("lost 3, won", 14), ("lost all 4", 15)] {
        let same: Vec<usize> = (0..ways).filter(|&i| doubling[4][i] == doubling[4][at] && edge[i] == edge[at]).collect();
        // The last two cost the same, so tell them apart by what you have.
        println!("{name:<20}  {:>14}  {:>4}  {:>10}  {:>7}", wheel.mass_of(&same).to_string(), doubling[4][at].to_string(), edge[at].to_string(), luck[at].to_string());
    }
    let mean = |x: &[Rational]| wheel.expectation(x);
    println!("{:<20}  {:>14}  {:>4.2}  {:>10.4}  {:>7}", "on average", "", rat_f64(&mean(&doubling[4])), rat_f64(&mean(edge)), mean(luck).to_string());
    let best = all.iter().max_by_key(|rule| mean(&quitting(&flat, rule))).unwrap();
    println!("\nWith a stake of 1, the best of the {} rules plays {} rounds.", all.len(), stopping_time(&wheel, best)?.mean);
    Ok(())
}
