//! Deciding from data: tests, sufficient statistics, and which of two
//! experiments is better.
//!
//! An *experiment* is an arrow from the unknown state of the world to what is
//! observed. A decision rule is an arrow from observations to actions, so a rule
//! may be random, and what a rule does in each state is the experiment followed
//! by the rule.

use crate::{rat_int, rat_one, rat_zero, Arrow, Error, Rational, Result, Space};

/// The most powerful test of the first state against the second that wrongly
/// rejects the first with probability at most `level` (Neyman and Pearson).
///
/// The test is an arrow from observations to `keep` or `reject`. It rejects where
/// the second state is likeliest relative to the first, and is random on at most
/// one observation, to use up the level exactly.
///
/// ```rust
/// use iprob::{most_powerful_test, Arrow, Rational, Space};
/// let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
/// let coin = Space::new("coin", &["fair", "loaded"]).unwrap();
/// let heads = Space::numbered("heads", 3).unwrap();
/// let two_flips = Arrow::new(&coin, &heads, &[
///     vec![r(1, 4), r(1, 2), r(1, 4)],
///     vec![r(1, 16), r(6, 16), r(9, 16)],
/// ]).unwrap();
/// let test = most_powerful_test(&two_flips, &r(1, 20)).unwrap();
/// let outcome = two_flips.then(&test).unwrap(); // coin -> keep or reject
/// assert_eq!(outcome.at(0)[1], r(1, 20)); // rejects a fair coin: the size
/// assert_eq!(outcome.at(1)[1], r(9, 80)); // rejects a loaded one: the power
/// ```
pub fn most_powerful_test(experiment: &Arrow, level: &Rational) -> Result<Arrow> {
    if experiment.source().size() != 2 {
        return Err(Error::SizeMismatch { got: experiment.source().size(), want: 2 });
    }
    if *level < rat_zero() || *level > rat_one() {
        return Err(Error::Malformed(format!("a level is between 0 and 1, not {level}")));
    }
    let (null, other) = (experiment.at(0), experiment.at(1));
    // Rejecting where the second state cannot land gains nothing.
    let mut order: Vec<usize> = (0..null.len()).filter(|&x| other[x] > rat_zero()).collect();
    // By other/null from high to low, multiplied out so that null may be 0.
    order.sort_by(|&x, &y| (&other[y] * &null[x]).cmp(&(&other[x] * &null[y])));
    let mut left = level.clone();
    let mut reject = vec![rat_zero(); null.len()];
    for x in order {
        reject[x] = if null[x] <= left { rat_one() } else { &left / &null[x] };
        left -= &reject[x] * &null[x];
        if reject[x] < rat_one() {
            break;
        }
    }
    let rows: Vec<Vec<Rational>> = reject.into_iter().map(|p| vec![rat_one() - &p, p]).collect();
    Arrow::new(experiment.target(), &Space::new("decision", &["keep", "reject"])?, &rows)
}

/// The best expected utility an observer of the experiment can reach.
/// `utility[state][action]` is what an action is worth in a state.
pub fn value(experiment: &Arrow, prior: &Arrow, utility: &[Vec<Rational>]) -> Result<Rational> {
    prior.then(experiment)?; // the prior must be about the experiment's states
    let prior = prior.measure()?;
    let states = prior.weights();
    if utility.len() != states.len() {
        return Err(Error::SizeMismatch { got: utility.len(), want: states.len() });
    }
    let actions = utility[0].len();
    if actions == 0 || utility.iter().any(|row| row.len() != actions) {
        return Err(Error::Malformed("every state needs a utility for the same actions".into()));
    }
    let gain = |seen: usize, action: usize| -> Rational {
        (0..states.len())
            .map(|s| &states[s] * &experiment.at(s)[seen] * &utility[s][action])
            .sum()
    };
    let best = |seen| (0..actions).map(|a| gain(seen, a)).max().expect("there is an action");
    Ok((0..experiment.target().size()).map(best).sum())
}

/// Whether one experiment can stand in for another, with the evidence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Comparison {
    /// It can: the first experiment followed by this arrow is the second, so
    /// whoever sees the first can imitate the second, whatever is at stake.
    Imitates(Arrow),
    /// It cannot, and here is a decision in which the second is worth more.
    Fails {
        /// What each action is worth in each state: `utility[state][action]`.
        utility: Vec<Vec<Rational>>,
        /// What the first experiment is worth, all states being equally likely.
        first: Rational,
        /// What the second is worth; more than `first`.
        second: Rational,
    },
}

/// Is `first` at least as informative as `second` (Blackwell)?
///
/// Blackwell's theorem says that `second` can be imitated from `first` exactly
/// when `first` is worth at least as much in every decision. This finds one or
/// the other: the imitation, or a decision that proves there is none.
pub fn compare(first: &Arrow, second: &Arrow) -> Result<Comparison> {
    if first.source() != second.source() {
        return Err(Error::Malformed(format!(
            "the experiments are about different things: `{}` and `{}`",
            first.source().name(),
            second.source().name()
        )));
    }
    let (states, seen, out) = (first.source().size(), first.target().size(), second.target().size());
    // Unknown: g[y][z], the chance to report z on seeing y. For all states s and
    // reports z, sum_y first[s][y] g[y][z] = second[s][z]; each row of g adds to 1.
    let (unknowns, equations) = (seen * out, states * out + seen);
    if unknowns.saturating_mul(equations) > crate::arrow::MAX_ENTRIES {
        return Err(Error::Malformed("these experiments are too large to compare".into()));
    }
    let mut a = vec![vec![rat_zero(); unknowns]; equations];
    let mut b = vec![rat_one(); equations];
    for z in 0..out {
        for y in 0..seen {
            for s in 0..states {
                a[s * out + z][y * out + z] = first.at(s)[y].clone();
            }
            a[states * out + y][y * out + z] = rat_one();
        }
        for s in 0..states {
            b[s * out + z] = second.at(s)[z].clone();
        }
    }
    match solve_nonnegative(a, b) {
        Ok(g) => {
            let rows: Vec<Vec<Rational>> = g.chunks(out).map(<[Rational]>::to_vec).collect();
            Ok(Comparison::Imitates(Arrow::new(first.target(), second.target(), &rows)?))
        }
        // The multipliers of the first equations are the utilities: reporting z
        // in state s is worth u[s][z]. That they refute the equations says
        // exactly that `first` is worth less than reporting what `second` shows.
        Err(multipliers) => {
            let utility: Vec<Vec<Rational>> =
                multipliers[..states * out].chunks(out).map(<[Rational]>::to_vec).collect();
            let prior = Arrow::uniform(first.source())?;
            let (first, second) = (value(first, &prior, &utility)?, value(second, &prior, &utility)?);
            Ok(Comparison::Fails { utility, first, second })
        }
    }
}

/// Whether a statistic keeps everything the data say about the state: the model
/// can be imitated from the statistic alone. When it cannot, the comparison holds
/// a decision in which throwing the rest away costs something.
pub fn sufficient(model: &Arrow, statistic: &Arrow) -> Result<Comparison> {
    compare(&model.then(statistic)?, model)
}

/// `x >= 0` with `a x = b`, or multipliers `m` that show there is none: `m a <= 0`
/// while `m b > 0`. The simplex method in exact fractions, choosing pivots by
/// Bland's rule so that it always ends. Needs `b >= 0`.
fn solve_nonnegative(
    a: Vec<Vec<Rational>>,
    b: Vec<Rational>,
) -> std::result::Result<Vec<Rational>, Vec<Rational>> {
    let (m, n) = (a.len(), a[0].len());
    // One extra unknown per equation takes up what is missing; make them 0.
    let mut rows: Vec<Vec<Rational>> = a;
    for (i, (row, b)) in rows.iter_mut().zip(b).enumerate() {
        row.extend((0..m).map(|k| rat_int((k == i) as i64)));
        row.push(b);
    }
    let mut basis: Vec<usize> = (n..n + m).collect();
    // What the total shortfall gains from each unknown, and minus the shortfall.
    let mut cost: Vec<Rational> = (0..=n + m)
        .map(|j| rat_int((n..n + m).contains(&j) as i64) - rows.iter().map(|r| &r[j]).sum::<Rational>())
        .collect();
    while let Some(enter) = (0..n + m).find(|&j| cost[j] < rat_zero()) {
        let ratio = |i: usize| &rows[i][n + m] / &rows[i][enter];
        let leave = (0..m)
            .filter(|&i| rows[i][enter] > rat_zero())
            .min_by(|&i, &k| ratio(i).cmp(&ratio(k)).then(basis[i].cmp(&basis[k])))
            .expect("the shortfall cannot fall below 0");
        let pivot = rows[leave][enter].clone();
        rows[leave].iter_mut().for_each(|v| *v /= &pivot);
        let row = rows[leave].clone();
        let clear = |other: &mut Vec<Rational>| {
            let factor = other[enter].clone();
            if factor != rat_zero() {
                other.iter_mut().zip(&row).filter(|(_, r)| **r != rat_zero()).for_each(|(v, r)| *v -= &factor * r);
            }
        };
        rows.iter_mut().enumerate().filter(|(i, _)| *i != leave).for_each(|(_, r)| clear(r));
        clear(&mut cost);
        basis[leave] = enter;
    }
    if cost[n + m] < rat_zero() {
        return Err((n..n + m).map(|j| rat_one() - &cost[j]).collect());
    }
    let mut x = vec![rat_zero(); n];
    for (i, &j) in basis.iter().enumerate().filter(|(_, &j)| j < n) {
        x[j] = rows[i][n + m].clone();
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrow::tests::{r, random, rng, space};
    use rand::Rng;

    /// The best test is a vertex of the set of allowed ones, and a vertex is
    /// random on at most one observation, so all of them can be tried.
    fn best_power_by_trying(e: &Arrow, level: &Rational) -> Rational {
        let (null, other) = (e.at(0), e.at(1));
        let mut best = rat_zero();
        for set in 0..1u32 << null.len() {
            let inside = |x: usize| set >> x & 1 == 1;
            let sum = |p: &[Rational]| (0..p.len()).filter(|&x| inside(x)).map(|x| &p[x]).sum::<Rational>();
            let (size, power) = (sum(null), sum(other));
            if size > *level {
                continue;
            }
            for x in (0..null.len()).filter(|&x| !inside(x)) {
                let room = level - &size;
                let share = if null[x] <= room { rat_one() } else { room / &null[x] };
                best = best.max(&power + share * &other[x]);
            }
            best = best.max(power);
        }
        best
    }

    #[test]
    fn no_test_of_the_same_level_has_more_power() {
        let g = &mut rng(5);
        let states = Space::new("state", &["null", "other"]).unwrap();
        for _ in 0..150 {
            let seen = Space::numbered("seen", g.random_range(1..7)).unwrap();
            let e = random(g, &states, &seen);
            let level = r(g.random_range(0..21), 20);
            let test = most_powerful_test(&e, &level).unwrap();
            let outcome = e.then(&test).unwrap();
            assert!(outcome.at(0)[1] <= level);
            assert_eq!(outcome.at(1)[1], best_power_by_trying(&e, &level));
        }
    }

    /// Both answers of `compare` prove themselves; check the proof.
    fn holds(first: &Arrow, second: &Arrow) -> bool {
        match compare(first, second).unwrap() {
            Comparison::Imitates(arrow) => {
                assert_eq!(&first.then(&arrow).unwrap(), second);
                true
            }
            Comparison::Fails { utility, first: a, second: b } => {
                let prior = Arrow::uniform(first.source()).unwrap();
                assert_eq!(a, value(first, &prior, &utility).unwrap());
                assert_eq!(b, value(second, &prior, &utility).unwrap());
                assert!(b > a, "{b} is not more than {a}");
                false
            }
        }
    }

    #[test]
    fn a_comparison_proves_its_answer() {
        let g = &mut rng(6);
        let (mut yes, mut no) = (0, 0);
        for _ in 0..80 {
            let [states, a, b] = ["state", "a", "b"].map(|n| space(g, n));
            let (first, second) = (random(g, &states, &a), random(g, &states, &b));
            if holds(&first, &second) { yes += 1 } else { no += 1 }
            // whatever is made from the first can be imitated, by construction,
            // and is never worth more
            let made = first.then(&random(g, &a, &b)).unwrap();
            assert!(holds(&first, &made));
            let prior = random(g, &Space::unit(), &states);
            let utility: Vec<Vec<Rational>> =
                (0..states.size()).map(|_| (0..3).map(|_| r(g.random_range(-5..6), 1)).collect()).collect();
            assert!(value(&first, &prior, &utility).unwrap() >= value(&made, &prior, &utility).unwrap());
        }
        assert!(yes > 5 && no > 5, "{yes} yes, {no} no");
    }

    /// The textbook definition: given the statistic, the data have the same
    /// distribution in every state.
    fn sufficient_by_definition(model: &Arrow, labels: &[usize]) -> bool {
        (0..=*labels.iter().max().unwrap()).all(|t| {
            let given = |s: usize| {
                let mass: Rational = (0..labels.len()).filter(|&x| labels[x] == t).map(|x| &model.at(s)[x]).sum();
                (mass != rat_zero()).then(|| {
                    (0..labels.len()).filter(|&x| labels[x] == t).map(|x| &model.at(s)[x] / &mass).collect::<Vec<_>>()
                })
            };
            let mut seen = (0..model.source().size()).filter_map(given);
            let one = seen.next();
            seen.all(|other| Some(other) == one)
        })
    }

    #[test]
    fn sufficiency_agrees_with_its_definition() {
        let g = &mut rng(7);
        let (mut yes, mut no) = (0, 0);
        for round in 0..80 {
            let (states, data) = (Space::numbered("state", 3).unwrap(), Space::numbered("data", 4).unwrap());
            let stat = Space::numbered("statistic", 3).unwrap();
            let labels: Vec<usize> = (0..4).map(|_| g.random_range(0..3)).collect();
            let t = Arrow::function(&data, &stat, |x| labels[x]).unwrap();
            let mut model = random(g, &states, &data);
            if round % 2 == 0 {
                // data made from the statistic alone, so it is sufficient
                let prior = Arrow::uniform(&data).unwrap();
                let fill = t.invert(&prior).unwrap().arrow;
                model = model.then(&t).unwrap().then(&fill).unwrap();
            }
            let got = matches!(sufficient(&model, &t).unwrap(), Comparison::Imitates(_));
            assert_eq!(got, sufficient_by_definition(&model, &labels), "{}", model.describe());
            if got { yes += 1 } else { no += 1 }
        }
        assert!(yes > 10 && no > 10, "{yes} yes, {no} no");
    }

    #[test]
    fn it_refuses_what_does_not_fit() {
        let [two, three] = [2, 3].map(|n| Space::numbered("state", n).unwrap());
        let id = |s| Arrow::identity(s).unwrap();
        assert!(most_powerful_test(&id(&three), &r(1, 20)).is_err());
        assert!(most_powerful_test(&id(&two), &r(21, 20)).is_err());
        assert!(most_powerful_test(&id(&two), &r(-1, 20)).is_err());
        assert!(compare(&id(&two), &id(&three)).is_err());
        let prior = Arrow::uniform(&two).unwrap();
        assert!(value(&id(&two), &prior, &[vec![rat_one()]]).is_err());
        assert!(value(&id(&two), &prior, &[vec![], vec![]]).is_err());
        assert!(value(&id(&two), &prior, &[vec![rat_one()], vec![]]).is_err());
    }
}
