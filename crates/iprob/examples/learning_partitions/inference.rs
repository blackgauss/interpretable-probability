//! What to do, given a law on partitions.
//!
//! Most questions are one expression over what is there already, and have no function here. With
//! `h = family.hypotheses()`, `law = family.law()` and `p = family.partitions()`:
//!
//! | question | expression |
//! |---|---|
//! | the chance that `a` and `b` are together | `Quantity::event(h, \|k\| p[k].group()[a] == p[k].group()[b]).mean(law)` |
//! | the same if there are two groups | `pair.mean(&reweigh(law, &two)?)`, or `given(law, &Information::value(h, &two)?, &pair)` |
//! | the chance of each number of groups | `pushforward(&law.measure()?, &groups)`, where entry `k` is for `k` groups |
//! | the most probable partition | `largest(law.at(0))`, and the first of these |
//! | after seeing something | `family.reweighed(&likelihood)` |
//!
//! A family can be about blocks. Then ask about the blocks of the two points, and give the sizes of
//! the blocks to [`decide`].

use crate::family::{largest, Family};
use iprob::{pushforward, Error, Information, Rational, Result, Space};
use num_bigint::BigInt;
use num_integer::Integer;

/// How many pairs of points one of the two has together and the other has not. A point of the
/// space stands for `sizes[i]` points that are always together. Pairs are not ordered.
///
/// No pair is made. What is together in either is counted block by block, and what is together in
/// both are the blocks of `with`.
pub fn disagreements(one: &Information, other: &Information, sizes: &[u64]) -> Result<u64> {
    fits(one.space(), sizes)?;
    let pairs = |known: &Information| -> u128 {
        let mut points = vec![0u64; known.groups()];
        known.group().iter().zip(sizes).for_each(|(&block, size)| points[block] += size);
        points.into_iter().map(|n| u128::from(n) * u128::from(n.saturating_sub(1)) / 2).sum()
    };
    let both = pairs(&one.with(other)?);
    u64::try_from(pairs(one) - both + (pairs(other) - both)).map_err(|_| Error::Malformed("more pairs than a number can hold".into()))
}

/// One size for each point, with a sum that can be counted.
fn fits(space: &Space, sizes: &[u64]) -> Result<()> {
    if sizes.len() != space.size() {
        return Err(Error::SizeMismatch { got: sizes.len(), want: space.size() });
    }
    match sizes.iter().try_fold(0u64, |sum, &size| sum.checked_add(size)) {
        Some(_) => Ok(()),
        None => Err(Error::Malformed("more points than a number can hold".into())),
    }
}

/// What a law says, and which action is best under it. Places that tie are all there, in order,
/// and the first one is the answer. "Best" is about the partitions of the family only: see
/// `family.reach().best()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    /// The partitions with the most mass, by their number in the family.
    pub partitions: Vec<usize>,
    /// The chance of each number of groups, up to the most that a partition of the family has.
    /// Entry 0 is always 0.
    pub groups: Vec<Rational>,
    /// The expected [`disagreements`] of each action.
    pub losses: Vec<Rational>,
    /// The actions with the smallest one.
    pub actions: Vec<usize>,
}

/// More pairs than this are refused by [`decide`].
const MOST_PAIRS: usize = 1_000_000;

/// The actions are the partitions that may be chosen. They need not be in the family.
///
/// The loss of one action is a mean that can be written down at once, and `iprob::value` of all of
/// them is the smallest loss, with a minus:
///
/// ```text
/// Quantity::new(h, |k| disagreements(&p[k], action, sizes) as a number).mean(law)
/// ```
///
/// That looks at every partition again for every action. A mean of a sum is the sum of the means,
/// so the chance of each pair is enough, and those are added up once, in whole numbers. Points
/// that no partition and no action has apart count as one.
pub fn decide(family: &Family, actions: &[Information], sizes: &[u64]) -> Result<Decision> {
    let (p, masses) = (family.partitions(), family.masses());
    fits(family.space(), sizes)?;
    if actions.is_empty() {
        return Err(Error::Malformed("there is no action".into()));
    }
    let atoms = p.iter().chain(actions).try_fold(Information::nothing(family.space()), |all, one| all.with(one))?;
    let (mut first, mut size) = (vec![None; atoms.groups()], vec![0u64; atoms.groups()]);
    for (i, &atom) in atoms.group().iter().enumerate() {
        first[atom].get_or_insert(i);
        size[atom] += sizes[i];
    }
    let first: Vec<usize> = first.into_iter().flatten().collect();
    let pairs: Vec<[usize; 2]> = match first.len() * (first.len() - 1) / 2 {
        count if count > MOST_PAIRS => return Err(Error::Malformed(format!("the losses need {count} pairs, and the limit is {MOST_PAIRS}"))),
        _ => (0..first.len()).flat_map(|b| (0..b).map(move |a| [a, b])).collect(),
    };
    let together = |known: &Information, [a, b]: [usize; 2]| known.group()[first[a]] == known.group()[first[b]];

    let under = masses.iter().fold(BigInt::from(1), |all, m| all.lcm(m.denom()));
    let mut total = BigInt::default();
    let mut joined = vec![BigInt::default(); pairs.len()];
    for (one, mass) in p.iter().zip(masses).filter(|(_, m)| **m != Rational::default()) {
        let mass = mass.numer() * (&under / mass.denom());
        joined.iter_mut().zip(&pairs).filter(|(_, pair)| together(one, **pair)).for_each(|(sum, _)| *sum += &mass);
        total += mass;
    }
    // With all apart, each pair costs its chance to be together. To join it changes that to the
    // chance to be apart.
    let mut apart = BigInt::default();
    for (sum, &[a, b]) in joined.iter_mut().zip(&pairs) {
        let weight = BigInt::from(size[a]) * size[b];
        apart += &weight * &*sum;
        *sum = weight * (&total - &*sum * 2);
    }
    let loss = |action: &Information| {
        let change: BigInt = joined.iter().zip(&pairs).filter(|(_, pair)| together(action, **pair)).map(|(change, _)| change).sum();
        Rational::new(&apart + change, total.clone())
    };
    let losses: Vec<Rational> = actions.iter().map(loss).collect();
    let groups: Vec<usize> = p.iter().map(Information::groups).collect();
    Ok(Decision {
        partitions: largest(masses),
        groups: pushforward(&family.law().measure()?, &groups),
        actions: largest(&losses.iter().map(std::cmp::Reverse).collect::<Vec<_>>()),
        losses,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::{Budget, Found, Kind, Quotient, Reach};
    use crate::record::Case;
    use crate::search::partitions;
    use iprob::{rat_int, value, Arrow, Quantity};
    use rand::Rng;

    const ALL: Budget = Budget { partitions: 1000, steps: 100_000, bytes: 1 << 20 };

    fn whole(masses: &[i64]) -> Vec<Rational> {
        masses.iter().map(|&m| rat_int(m)).collect()
    }

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// The loss as it is meant: go through all pairs of points.
    fn by_pairs(one: &Information, other: &Information) -> u64 {
        let together = |p: &Information, a: usize, b: usize| p.group()[a] == p.group()[b];
        let n = one.group().len();
        (0..n).flat_map(|b| (0..b).map(move |a| (a, b))).filter(|&(a, b)| together(one, a, b) != together(other, a, b)).count() as u64
    }

    /// The losses by one mean for each action, without any of the shortcuts of `decide`.
    fn losses(family: &Family, actions: &[Information], sizes: &[u64]) -> Vec<Rational> {
        let one = |a: &Information| Quantity::new(family.hypotheses(), |k| rat_int(disagreements(&family.partitions()[k], a, sizes).unwrap() as i64));
        actions.iter().map(|a| one(a).mean(family.law()).unwrap()).collect()
    }

    #[test]
    fn disagreements_are_pairs_that_only_one_has_together() {
        let five = Space::numbered("p", 5).unwrap();
        let all = partitions(&five, &ALL).partitions;
        let sizes = [3, 1, 0, 2, 4];
        let points = Space::numbered("point", 10).unwrap();
        let block = [0, 0, 0, 1, 3, 3, 4, 4, 4, 4];
        for one in &all {
            for other in &all {
                assert_eq!(disagreements(one, other, &[1; 5]).unwrap(), by_pairs(one, other));
                // a point that stands for many, and for none
                let [x, y] = [one, other].map(|p| Information::by(&points, |i| p.group()[block[i]]));
                assert_eq!(disagreements(one, other, &sizes).unwrap(), by_pairs(&x, &y));
            }
        }
        let (top, bottom) = (&all[0], &all[51]);
        assert!(disagreements(top, bottom, &[1; 4]).is_err());
        assert!(disagreements(top, bottom, &[u64::MAX, 1, 0, 0, 0]).is_err());
        assert!(disagreements(top, bottom, &[u64::MAX / 2, u64::MAX / 2, 0, 0, 0]).is_err());
        assert_eq!(disagreements(top, bottom, &[1 << 31, 1 << 31, 0, 0, 0]).unwrap(), 1 << 62);
        assert!(disagreements(top, &Information::nothing(&Space::numbered("q", 5).unwrap()), &[1; 5]).is_err());
    }

    /// Against one mean for each action, against `value`, and by blocks as well as by points.
    #[test]
    fn a_decision_is_what_the_means_say() {
        let g = &mut Case::read("cost/pair/n6/s900").unwrap().random().unwrap();
        let mut empty = 0;
        for _ in 0..150 {
            let n = g.random_range(1..=5);
            let space = Space::numbered("p", n).unwrap();
            let all = partitions(&space, &ALL).partitions;
            let some: Vec<Information> = all.iter().filter(|_| g.random_range(0..3) > 0).cloned().collect();
            let some = if some.is_empty() { all.clone() } else { some };
            let mut masses: Vec<Rational> = some.iter().map(|_| r(g.random_range(0..4), g.random_range(1..8))).collect();
            masses[0] += rat_int(1);
            empty += masses.iter().filter(|m| **m == rat_int(0)).count();
            let sizes: Vec<u64> = (0..n).map(|_| g.random_range(0..4)).collect();
            let actions: Vec<Information> = (0..g.random_range(1..20)).map(|_| all[g.random_range(0..all.len())].clone()).collect();
            let found = Found { partitions: some, reach: Reach::new(Kind::Sampled, "a few") };
            let (family, _) = Family::on_partitions("h", found, &masses).unwrap();

            let decision = decide(&family, &actions, &sizes).unwrap();
            assert_eq!(decision.losses, losses(&family, &actions, &sizes));
            let least = decision.losses.iter().min().unwrap();
            assert_eq!(decision.actions, (0..actions.len()).filter(|&a| decision.losses[a] == *least).collect::<Vec<_>>());
            let utility: Vec<Vec<Rational>> =
                family.partitions().iter().map(|p| actions.iter().map(|a| -rat_int(disagreements(p, a, &sizes).unwrap() as i64)).collect()).collect();
            assert_eq!(value(&Arrow::discard(family.hypotheses()).unwrap(), family.law(), &utility).unwrap(), -least);
            for (k, chance) in decision.groups.iter().enumerate() {
                assert_eq!(*chance, Quantity::event(family.hypotheses(), |h| family.partitions()[h].groups() == k).mean(family.law()).unwrap());
            }

            // the same about the points, if each point here is a block of them
            let sizes: Vec<u64> = sizes.iter().map(|s| s + 1).collect();
            let block: Vec<usize> = sizes.iter().enumerate().flat_map(|(b, &s)| vec![b; s as usize]).collect();
            let points = Space::numbered("point", block.len()).unwrap();
            let quotient = Quotient::new(Information::by(&points, |i| block[i])).unwrap();
            assert_eq!(quotient.sizes(), sizes);
            let lift = |p: &Information| Information::by(&points, |i| p.group()[block[i]]);
            let found = Found { partitions: family.partitions().iter().map(lift).collect(), reach: family.reach().clone() };
            let (large, _) = Family::on_partitions("h", found, &masses).unwrap();
            let lifted: Vec<Information> = actions.iter().map(lift).collect();
            assert_eq!(decide(&large, &lifted, &vec![1; block.len()]).unwrap(), decide(&family, &actions, &sizes).unwrap());
            // and one pair of points is a pair of blocks, without a look at any other pair
            let (a, b) = (g.random_range(0..block.len()), g.random_range(0..block.len()));
            let pair = |f: &Family, a: usize, b: usize| Quantity::event(f.hypotheses(), |k| f.partitions()[k].group()[a] == f.partitions()[k].group()[b]).mean(f.law()).unwrap();
            assert_eq!(pair(&large, a, b), pair(&family, block[a], block[b]));
        }
        assert!(empty > 50, "only {empty} partitions had no mass");
    }

    #[test]
    fn a_decision_needs_actions_about_the_same_points() {
        let space = Space::numbered("p", 3).unwrap();
        let (family, _) = Family::on_partitions("h", partitions(&space, &ALL), &whole(&[1; 5])).unwrap();
        assert!(decide(&family, &[], &[1; 3]).is_err());
        assert!(decide(&family, family.partitions(), &[1; 2]).is_err());
        let other = Space::numbered("q", 3).unwrap();
        assert!(decide(&family, &[Information::nothing(&other)], &[1; 3]).is_err());
        // too many points that something has apart, and as many that nothing has
        let many = Space::numbered("m", 2000).unwrap();
        let one = |p: Information<'_>| p.group().to_vec();
        let ids = [one(Information::nothing(&many)), one(Information::everything(&many))];
        let of = |ids: &[usize]| Found { partitions: vec![Information::by(&many, |i| ids[i])], reach: Reach::new(Kind::Sampled, "one") };
        for (ids, fine) in ids.iter().zip([true, false]) {
            let (family, _) = Family::on_partitions("h", of(ids), &whole(&[1])).unwrap();
            assert_eq!(decide(&family, family.partitions(), &[1; 2000]).is_ok(), fine);
        }
    }

    /// The five partitions of three points, in order: abc, ab/c, ac/b, a/bc, a/b/c.
    fn three<'a>(space: &'a Space, masses: &[i64]) -> Family<'a> {
        Family::on_partitions("h", partitions(space, &ALL), &whole(masses)).unwrap().0
    }

    /// All lists of so many whole numbers with this sum.
    fn sums(places: usize, sum: i64) -> Vec<Vec<i64>> {
        if places == 1 {
            return vec![vec![sum]];
        }
        (0..=sum).flat_map(|n| sums(places - 1, sum - n).into_iter().map(move |rest| [vec![n], rest].concat())).collect()
    }

    /// Go up until some masses on the partitions of three points do it, and give all with that sum.
    fn smallest(space: &Space, does: impl Fn(&Family) -> bool) -> (i64, Vec<Vec<i64>>) {
        let with = |sum| sums(5, sum).into_iter().filter(|masses| does(&three(space, masses))).collect::<Vec<_>>();
        (1..).map(|sum| (sum, with(sum))).find(|(_, found)| !found.is_empty()).unwrap()
    }

    /// The most probable partition need not be the one to choose if each wrong pair costs 1. All
    /// partitions are allowed here, and both answers are the only ones, so no tie rule matters.
    ///
    /// By hand for the masses 1, 1, 2, 1: `a/bc` has most with 2 of 5. Of the pairs, ab and ac are
    /// together in 1 of 5 and bc in 2 of 5. All apart costs 4/5, and joining bc makes it 5/5.
    #[test]
    fn the_most_probable_partition_can_be_the_wrong_choice() {
        let differs = |family: &Family| {
            let decision = decide(family, family.partitions(), &vec![1; family.space().size()]).unwrap();
            decision.partitions.len() == 1 && decision.actions.len() == 1 && decision.partitions != decision.actions
        };
        // with two points there is one pair, and both ask whether it is together
        let two = Space::numbered("p", 2).unwrap();
        for masses in (1..20).flat_map(|sum| sums(2, sum)) {
            assert!(!differs(&Family::on_partitions("h", partitions(&two, &ALL), &whole(&masses)).unwrap().0));
        }
        let space = Space::new("p", &["a", "b", "c"]).unwrap();
        assert_eq!(smallest(&space, differs), (5, vec![vec![0, 1, 1, 2, 1], vec![0, 1, 2, 1, 1], vec![0, 2, 1, 1, 1]]));
        let family = three(&space, &[0, 1, 1, 2, 1]);
        let decision = decide(&family, family.partitions(), &[1; 3]).unwrap();
        assert_eq!((decision.partitions, decision.actions), (vec![3], vec![4]));
        assert_eq!(decision.losses, [11, 7, 7, 5, 4].map(|n| r(n, 5)));

        // Three partitions with mass are enough, for a sum of 7, and the choice can be one without
        // any. Two are not. If p has mass x and q has less, y, then p costs y times the distance
        // of the two, and anything else at least y times the way from p to it and on to q.
        let few = |most: usize| (1..=7).flat_map(|sum| sums(5, sum)).filter(|m| m.iter().filter(|n| **n > 0).count() <= most && differs(&three(&space, m))).collect::<Vec<_>>();
        assert!(few(2).is_empty());
        let found = few(3);
        assert!(found.len() == 15 && found.iter().all(|masses| masses.iter().sum::<i64>() == 7));
        assert!(found.contains(&vec![0, 2, 2, 3, 0]));
        assert_eq!(decide(&three(&space, &[0, 2, 2, 3, 0]), family.partitions(), &[1; 3]).unwrap().actions, [4]);
    }

    /// To join each pair that is more likely together than not need not give a partition.
    ///
    /// By hand for the mass 1 on `abc`, `ab/c` and `a/bc`: ab is together in 2 of 3 and so is bc,
    /// but ac only in 1 of 3. A decision is always a partition: here three of them cost 4/3.
    #[test]
    fn likely_pairs_need_not_fit_together() {
        let space = Space::new("p", &["a", "b", "c"]).unwrap();
        let pairs = |family: &Family| [[0, 1], [0, 2], [1, 2]].map(|[a, b]| Quantity::event(family.hypotheses(), |k| family.partitions()[k].group()[a] == family.partitions()[k].group()[b]).mean(family.law()).unwrap());
        // two of three pairs cannot be all that is together
        let broken = |family: &Family| pairs(family).iter().filter(|p| **p > r(1, 2)).count() == 2;
        assert_eq!(smallest(&space, broken), (3, vec![vec![1, 0, 1, 1, 0], vec![1, 1, 0, 1, 0], vec![1, 1, 1, 0, 0]]));
        let family = three(&space, &[1, 1, 0, 1, 0]);
        assert_eq!(pairs(&family), [r(2, 3), r(1, 3), r(2, 3)]);
        let decision = decide(&family, family.partitions(), &[1; 3]).unwrap();
        assert_eq!((decision.actions, &decision.losses[0]), (vec![0, 1, 3], &r(4, 3)));
    }

    /// Losses go by pairs alone, so two laws with equal pairs have equal losses. Their groups differ.
    #[test]
    fn losses_do_not_need_the_joint_law_and_the_number_of_groups_does() {
        let space = Space::new("p", &["a", "b", "c"]).unwrap();
        let [one, other] = [[0, 1, 1, 1, 0], [1, 0, 0, 0, 2]].map(|masses| {
            let family = three(&space, &masses);
            decide(&family, family.partitions(), &[1; 3]).unwrap()
        });
        assert_eq!((&one.losses, &one.actions), (&other.losses, &other.actions));
        assert_eq!(one.groups, [0, 0, 1, 0].map(rat_int));
        assert_eq!(other.groups, [r(0, 1), r(1, 3), r(0, 1), r(2, 3)]);
    }
}
