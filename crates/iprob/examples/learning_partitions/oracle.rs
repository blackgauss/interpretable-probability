//! Slow and separate checks. What is right is worked out in [`right`] from what the words mean: two
//! points are together or not, and a chance is a sum of masses over all partitions. Nothing of
//! `family.rs`, `inference.rs`, `search.rs` or `compiler.rs` is used to say what is right.
//!
//! | what is checked | against |
//! |---|---|
//! | the list of all partitions, through seven points | all sets of pairs, without those that join `a` to `b` and `b` to `c` but not `a` to `c` |
//! | what joins only whole blocks, the refused pair, lifting | one set of pairs is part of the other |
//! | chances, laws of the number of groups, losses | sums of masses, one partition at a time |
//! | which joins are taken back | all ways to join up to five points one by one |
//! | the files of a run | the cases of the manifest, and every answer again |
//!
//! `REVIEW.md` says which faults were put in on purpose, and which check found each.

use crate::family::{separated, Budget, Family, Found, Kind, Limit, Quotient, Reach};
use crate::inference::{decide, disagreements};
use crate::plan::{refuse, Code, Named, Outcome, Refusal, Q};
use crate::record::{self, Ask, Case, MassOn, Problem, Record, FORMAT};
use crate::require;
use crate::runner::{sha256, Status};
use crate::search::{coarsenings, compete, ends, partitions, supplied, undone, Histories, History, Join, Proposals};
use iprob::{rat_int, Information, Rational, Space};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;

/// What is right. This uses numbers and lists only, and nothing of this experiment.
mod right {
    use iprob::{rat_int, Rational};

    /// How many partitions there are of 0, 1, 2 and up to seven points.
    pub const COUNTS: [usize; 8] = [1, 1, 2, 5, 15, 52, 203, 877];

    /// All pairs of `n` points.
    pub fn pairs(n: usize) -> impl Iterator<Item = [usize; 2]> {
        (0..n).flat_map(|b| (0..b).map(move |a| [a, b]))
    }

    /// The block numbers that belong to a relation: a point has the number of the first point it is
    /// together with, or the next new one.
    pub fn numbers(n: usize, together: impl Fn(usize, usize) -> bool) -> Vec<usize> {
        let (mut out, mut next) = (vec![], 0);
        for b in 0..n {
            let id = (0..b).find(|&a| together(a, b)).map_or(next, |a| out[a]);
            next = next.max(id + 1);
            out.push(id);
        }
        out
    }

    /// All partitions of up to seven points, in the order of their block numbers. Each set of pairs
    /// is tried, and one is a partition unless exactly two pairs of some three points are in it.
    pub fn partitions(n: usize) -> Vec<Vec<usize>> {
        let bit = |a: usize, b: usize| 1u32 << (b * (b - 1) / 2 + a);
        let threes: Vec<u32> = (0..n).flat_map(|c| pairs(c).map(move |[a, b]| bit(a, b) | bit(a, c) | bit(b, c))).collect();
        let sets = (0..1u32 << (n * n.saturating_sub(1) / 2)).filter(|set| threes.iter().all(|three| (set & three).count_ones() != 2));
        let mut out: Vec<Vec<usize>> = sets.map(|set| numbers(n, |a, b| set & bit(a, b) != 0)).collect();
        out.sort();
        out
    }

    /// The number of partitions of `n` things, by the triangle of Peirce, or nothing if it is too large.
    pub fn count(n: usize) -> Option<usize> {
        let mut row = vec![1usize];
        for _ in 0..n {
            let mut next = vec![*row.last()?];
            for k in &row {
                next.push(next.last()?.checked_add(*k)?);
            }
            row = next;
        }
        Some(row[0])
    }

    /// The points that are not together with an earlier one.
    pub fn groups(p: &[usize]) -> usize {
        (0..p.len()).filter(|&b| (0..b).all(|a| p[a] != p[b])).count()
    }

    /// The first pair that `fine` has together and `coarse` has not, by the second point.
    pub fn torn(fine: &[usize], coarse: &[usize]) -> Option<[usize; 2]> {
        pairs(fine.len()).find(|&[a, b]| fine[a] == fine[b] && coarse[a] != coarse[b])
    }

    /// Pairs that one of the two has together and the other has not, if place `i` stands for
    /// `sizes[i]` points.
    pub fn differ(one: &[usize], other: &[usize], sizes: &[u64]) -> u64 {
        pairs(one.len()).filter(|&[a, b]| (one[a] == one[b]) != (other[a] == other[b])).map(|[a, b]| sizes[a] * sizes[b]).sum()
    }

    /// The masses that `keep` picks, over all of them, or nothing if those are 0.
    pub fn share(masses: &[Rational], all: impl Fn(usize) -> bool, keep: impl Fn(usize) -> bool) -> Option<Rational> {
        let sum = |some: &dyn Fn(usize) -> bool| (0..masses.len()).filter(|&k| some(k)).map(|k| &masses[k]).sum::<Rational>();
        let (part, whole) = (sum(&|k| all(k) && keep(k)), sum(&all));
        (whole != rat_int(0)).then(|| part / whole)
    }

    /// The adjusted Rand index. Among `n` points let `s` and `t` pairs be together in the one and in
    /// the other, and `both` in both. By chance `s t / pairs` would be in both, and at most
    /// `(s + t) / 2` could be on average. The index is how far `both` is on the way between.
    ///
    /// That way has no length only if both have all points together, or both have all apart. Then
    /// they are equal, and the index is 1.
    pub fn rand_index(one: &[usize], other: &[usize]) -> Rational {
        let (mut s, mut t, mut both, mut all) = (0i64, 0i64, 0i64, 0i64);
        for [a, b] in pairs(one.len()) {
            let (x, y) = (one[a] == one[b], other[a] == other[b]);
            (s, t, both, all) = (s + i64::from(x), t + i64::from(y), both + i64::from(x && y), all + 1);
        }
        // both times 2 * pairs, so that everything is whole
        let (got, most) = (2 * (both * all - s * t), (s + t) * all - 2 * s * t);
        if most == 0 { rat_int(1) } else { Rational::new(got.into(), most.into()) }
    }
}

/// More than enough for all partitions of seven points.
const ALL: Budget = Budget { partitions: 25_000, steps: 10_000_000, bytes: 64 << 20 };

fn points(n: usize) -> Outcome<Space> {
    Ok(Space::numbered("p", n)?)
}

fn on<'a>(space: &'a Space, ids: &[usize]) -> Information<'a> {
    Information::by(space, |i| ids[i])
}

fn given<'a>(space: &'a Space, some: &[Vec<usize>]) -> Found<'a> {
    Found { partitions: some.iter().map(|ids| on(space, ids)).collect(), reach: Reach::new(Kind::Sampled, "those that were given") }
}

fn lists(some: &[Information]) -> Vec<Vec<usize>> {
    some.iter().map(|p| p.group().to_vec()).collect()
}

/// Masses with some zeros, many ties and different denominators. For `turn` 0 the first one is 0.
fn masses(count: usize, turn: usize) -> Vec<Rational> {
    (0..count).map(|k| Rational::new(((k * k + turn * k + 3 * turn) % 7).into(), [1, 2, 3, 97, 101][(k + turn) % 5].into())).collect()
}

/// Check the library against enumeration, and say in a few words what was compared.
pub fn check() -> Outcome<String> {
    let parts = [metric, listed, stopped, joined, supplied_ones, asked, decided, renamed, refused, taken_back, drawn, proposed, repaired];
    Ok(parts.iter().map(|part| part()).collect::<Outcome<Vec<_>>>()?.join("; "))
}

// ------------------------------------------------------------------ the parts of the check

/// The index by hand and at its ends, as nothing else would show that it is wrong here.
fn metric() -> Outcome<String> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    // the last ones are 6 pairs with 2, 2 and none in common, and 15 pairs with 6, 3 and 2 in common
    let hand: [(&[usize], &[usize], Rational); 6] = [
        (&[0, 0, 1, 1], &[1, 1, 0, 0], r(1, 1)),
        (&[0, 0, 1, 1], &[0, 0, 1, 2], r(4, 7)),
        (&[0, 0, 0, 0], &[0, 0, 1, 1], r(0, 1)),
        (&[0, 1, 2, 3], &[0, 0, 1, 1], r(0, 1)),
        (&[0, 0, 1, 1], &[0, 1, 0, 1], r(-1, 2)),
        (&[0, 0, 0, 1, 1, 1], &[0, 0, 1, 1, 2, 2], r(8, 33)),
    ];
    for (one, other, want) in hand {
        require(right::rand_index(one, other) == want, &format!("the index of {one:?} and {other:?} is not {want}"))?;
    }
    for n in 1..=5 {
        let all = right::partitions(n);
        for one in &all {
            for other in &all {
                let index = right::rand_index(one, other);
                require(index == right::rand_index(other, one) && (index == r(1, 1)) == (one == other), "the index is 1 only for equal ones")?;
                // against one cluster, or all apart, every other answer has 0, however far off it is
                let flat = [1, n].contains(&right::groups(one));
                require(!flat || one == other || index == r(0, 1), "the index says nothing against one cluster")?;
            }
        }
    }
    Ok("the index is right by hand".into())
}

fn listed() -> Outcome<String> {
    for n in 1..=7 {
        let (space, all) = (points(n)?, right::partitions(n));
        require(all.len() == right::COUNTS[n] && right::count(n) == Some(all.len()), "the number of partitions")?;
        let found = partitions(&space, &ALL);
        require(lists(&found.partitions) == all && found.reach.kind == Kind::Exhaustive, &format!("all partitions of {n} points, once and in order"))?;
    }
    Ok("all partitions of 1 to 7 points were listed".into())
}

/// Every limit up to one that is enough, for all partitions and for those that keep two points
/// together. A limit is about the points in both, and not about the blocks.
fn stopped() -> Outcome<String> {
    let mut stops = 0;
    for (n, pair) in (1..=5).map(|n| (n, false)).chain((2..=5).map(|n| (n, true))) {
        let space = points(n)?;
        let fine = right::numbers(n, |a, b| pair && [a, b] == [0, n - 1]);
        let all: Vec<Vec<usize>> = right::partitions(n).into_iter().filter(|p| right::torn(&fine, p).is_none()).collect();
        let most = all.len() * (n * size_of::<usize>() + 128);
        let mut limits: Vec<(Budget, Limit)> = (0..=all.len() + 1).map(|partitions| (Budget { partitions, ..ALL }, Limit::Partitions)).collect();
        limits.extend((0..=all.len() * n + n).map(|steps| (Budget { steps: steps as u64, ..ALL }, Limit::Steps)));
        limits.extend((0..=most).step_by(8).map(|bytes| (Budget { bytes, ..ALL }, Limit::Bytes)));
        for (budget, limit) in limits {
            let found = if pair { coarsenings(&on(&space, &fine), &budget) } else { partitions(&space, &budget) };
            let got = found.partitions.len();
            require(lists(&found.partitions) == all[..got], "a search that stops has the first ones")?;
            let want = if got == all.len() { Kind::Exhaustive } else { Kind::Stopped(limit) };
            require(found.reach.kind == want, &format!("{n} points: {got} of {} is called {:?} with {budget:?}", all.len(), found.reach.kind))?;
            require(got <= budget.partitions && (got * n) as u64 <= budget.steps && got * (n * size_of::<usize>() + size_of::<Information>()) <= budget.bytes, &format!("it stops before the limit, for {n} points and {budget:?}"))?;
            stops += usize::from(got < all.len());
        }
    }
    Ok(format!("{stops} searches that stopped said so"))
}

fn joined() -> Outcome<String> {
    let mut lifted = 0;
    for n in 1..=7 {
        let (space, all) = (points(n)?, right::partitions(n));
        for fine in &all {
            let quotient = Quotient::new(on(&space, fine))?;
            let sizes: Vec<u64> = (0..right::groups(fine)).map(|block| fine.iter().filter(|b| **b == block).count() as u64).collect();
            require(quotient.sizes() == sizes, "the sizes of the blocks")?;
            let coarse = partitions(quotient.blocks(), &ALL).partitions.iter().map(|p| quotient.lift(p)).collect::<iprob::Result<Vec<_>>>()?;
            let want: Vec<Vec<usize>> = all.iter().filter(|p| right::torn(fine, p).is_none()).cloned().collect();
            let direct = coarsenings(&on(&space, fine), &ALL);
            require(lists(&coarse) == want && lists(&direct.partitions) == want && direct.reach.kind == Kind::Exhaustive, &format!("the partitions that join whole blocks of {fine:?}"))?;
            lifted += want.len();
        }
    }
    let mut held = 0;
    for n in 1..=6 {
        let (space, all) = (points(n)?, right::partitions(n));
        let sizes: Vec<u64> = (0..n as u64).map(|i| 1 + i * i % 5).collect();
        let known: Vec<Information> = all.iter().map(|p| on(&space, p)).collect();
        for (a, one) in all.iter().zip(&known) {
            for (b, other) in all.iter().zip(&known) {
                let torn = right::torn(a, b);
                require(one.tells(other)? == torn.is_none(), &format!("whether {a:?} tells {b:?}"))?;
                // the declared pair: the first point that is apart from the first one of its block
                let want = torn.map(|[_, y]| [a.iter().position(|x| *x == a[y]).expect("it is there"), y]);
                require(separated(one, other)? == want, &format!("the pair that {b:?} tears apart in {a:?}"))?;
                require(disagreements(one, other, &sizes)? == right::differ(a, b, &sizes), &format!("the pairs where {a:?} and {b:?} differ"))?;
                if n <= 5 {
                    // together in both, and together in every partition that joins what one of them joins
                    let with = right::numbers(n, |x, y| a[x] == a[y] && b[x] == b[y]);
                    let above: Vec<&Vec<usize>> = all.iter().filter(|p| right::torn(a, p).or(right::torn(b, p)).is_none()).collect();
                    let shared = right::numbers(n, |x, y| above.iter().all(|p| p[x] == p[y]));
                    require(one.with(other)?.group() == with && one.shared(other)?.group() == shared, &format!("what {a:?} and {b:?} tell together and each"))?;
                }
                held += 1;
            }
        }
    }
    Ok(format!("{lifted} joined partitions were found from the blocks, and {held} pairs of partitions held against each other"))
}

fn supplied_ones() -> Outcome<String> {
    let (mut kept, mut empty) = (0, 0);
    for n in 1..=5 {
        let (space, all) = (points(n)?, right::partitions(n));
        for turn in 0..7 {
            let mut masses = masses(all.len(), turn);
            if turn > 3 {
                // mass on one partition only, so that most others refuse all of it
                masses.iter_mut().enumerate().for_each(|(k, m)| *m = rat_int((k == all.len() * (turn - 4) / 2 - usize::from(turn == 6)).into()));
            }
            if masses.iter().all(|m| *m == rat_int(0)) {
                continue;
            }
            let (family, _) = Family::on_partitions("h", given(&space, &all), &masses)?;
            for fine in &all {
                let bad: Vec<usize> = (0..all.len()).filter(|&k| right::torn(fine, &all[k]).is_some()).collect();
                let left = right::share(&masses, |k| !bad.contains(&k), |_| true);
                match supplied(&family, &on(&space, fine)) {
                    Err(why) => {
                        require(left.is_none(), &format!("{fine:?} was refused, but some mass is left: {why}"))?;
                        empty += 1;
                    }
                    Ok(found) => {
                        require(left.is_some(), &format!("no mass is left for {fine:?}, and this was not refused"))?;
                        require(lists(found.family.partitions()) == all, "the numbers of a family stay")?;
                        require(found.family.reach().domain != family.reach().domain, "a smaller domain is another question")?;
                        let law: Vec<Rational> = (0..all.len()).map(|k| right::share(&masses, |k| !bad.contains(&k), |j| j == k).expect("some is left")).collect();
                        require(found.family.law().at(0) == law, &format!("the law on what is allowed by {fine:?}"))?;
                        require(found.refused.iter().map(|r| r.0).eq(bad.iter().copied()), &format!("what {fine:?} refuses"))?;
                        require(found.refused.iter().all(|&(k, [a, b])| fine[a] == fine[b] && all[k][a] != all[k][b]), "a refusal has a pair that is torn apart")?;
                        kept += 1;
                    }
                }
            }
        }
    }
    Ok(format!("{kept} families were cut down and {empty} had nothing left"))
}

/// A problem with all partitions of `n` points and every question about pairs and numbers of groups.
fn everything(n: usize, turn: usize, fine: Option<Vec<usize>>, mass_on: MassOn) -> Problem {
    let mut all = right::partitions(n);
    if mass_on == MassOn::Histories {
        // each one up to three times, with those that are equal far from each other
        all = (0..3).flat_map(|round| all.iter().enumerate().filter(move |(k, _)| k % 3 >= round).map(|(_, p)| p.clone()).collect::<Vec<_>>()).collect();
        all.rotate_left(n);
    }
    let label = |i: usize| i.to_string();
    let mut ask: Vec<Ask> = (0..=n + 1).map(Ask::Groups).collect();
    for [a, b] in right::pairs(n) {
        ask.push(Ask::Together([label(a), label(b)]));
        ask.extend((1..=n).map(|k| Ask::TogetherIfGroups([label(b), label(a)], k)));
    }
    Problem {
        format: FORMAT.into(),
        points: Named { name: "p".into(), labels: (0..n).map(label).collect() },
        mass_on,
        masses: masses(all.len(), turn).into_iter().map(Q).collect(),
        partitions: all,
        reach: Reach::new(Kind::Sampled, "those that were given"),
        fine,
        separated: vec![],
        ask,
        answers: vec![],
    }
}

fn asked() -> Outcome<String> {
    let (mut answers, mut never, mut refused) = (0, 0, 0);
    let mut try_one = |problem: Problem| -> Outcome<()> {
        match problem.solved() {
            Ok(solved) => {
                agrees(&solved).map_err(|why| Refusal { why: format!("{} of {} points: {}", problem.partitions.len(), problem.points.labels.len(), why.why), ..why })?;
                answers += solved.answers.len();
                never += solved.answers.iter().filter(|a| a.is_none()).count();
            }
            // a refusal of the library has to be one here too
            Err(why) => {
                require(agrees(&problem).is_err_and(|own| own.why.contains("no mass")), &format!("a problem was refused: {why}"))?;
                refused += 1;
            }
        }
        Ok(())
    };
    for n in 1..=7 {
        for mass_on in [MassOn::Partitions, MassOn::Histories] {
            for turn in 0..if n == 7 { 1 } else { 3 } {
                try_one(everything(n, turn, None, mass_on))?;
            }
            if n <= 5 {
                right::partitions(n).into_iter().try_for_each(|fine| try_one(everything(n, 0, Some(fine), mass_on)))?;
            }
        }
    }
    Ok(format!("{answers} questions were answered by adding up, {never} of them about what cannot happen, and {refused} families had no mass"))
}

/// Compare a decision with sums over all partitions.
fn agrees_on(all: &[Vec<usize>], masses: &[Rational], actions: &[Vec<usize>], sizes: &[u64], got: &crate::inference::Decision) -> Outcome<()> {
    let law: Vec<Rational> = (0..all.len()).map(|k| right::share(masses, |_| true, |j| j == k).expect("there is mass")).collect();
    let first_of = |values: &[Rational], better: &dyn Fn(&Rational, &Rational) -> bool| (0..values.len()).filter(|&k| values.iter().all(|v| !better(v, &values[k]))).collect::<Vec<_>>();
    let about = format!("for {} partitions of {} points", all.len(), all[0].len());
    require(got.partitions == first_of(&law, &|a, b| a > b), &format!("the partitions with the most mass, with all ties, {about}"))?;
    for k in 0..got.groups.len().max(all[0].len() + 1) {
        let want = right::share(masses, |_| true, |j| right::groups(&all[j]) == k).expect("there is mass");
        require(got.groups.get(k).cloned().unwrap_or_default() == want, &format!("the chance of {k} groups {about}"))?;
    }
    let losses: Vec<Rational> = actions.iter().map(|a| all.iter().zip(&law).map(|(p, m)| m * Rational::from_integer(right::differ(a, p, sizes).into())).sum()).collect();
    require(got.losses == losses, &format!("the expected loss of each action {about}"))?;
    require(got.actions == first_of(&losses, &|a, b| a < b), &format!("the actions with the least loss, with all ties, {about}"))
}

fn decided() -> Outcome<String> {
    let (mut laws, mut other) = (0, 0);
    for n in 1..=6 {
        let (space, all) = (points(n)?, right::partitions(n));
        let actions: Vec<Information> = all.iter().map(|p| on(&space, p)).collect();
        for turn in 1..if n == 6 { 3 } else { 7 } {
            let masses = masses(all.len(), turn);
            let sizes: Vec<u64> = (0..n).map(|i| 1 + ((i * turn) % 4) as u64).collect();
            let (family, _) = Family::on_partitions("h", given(&space, &all), &masses)?;
            let got = decide(&family, &actions, &sizes)?;
            agrees_on(&all, &masses, &all, &sizes, &got)?;
            laws += 1;
            other += usize::from(got.partitions[0] != got.actions[0]);
        }
    }
    // a few partitions, and actions that are not among them
    let (space, all) = (points(5)?, right::partitions(5));
    for k in 0..all.len() {
        let pick = |places: [usize; 3]| places.map(|place| all[(k + place) % all.len()].clone());
        let (some, actions) = (pick([0, 7, 19]), pick([1, 11, 30]));
        let (family, numbers) = Family::on_partitions("h", given(&space, &some), &[2, 1, 2].map(rat_int))?;
        let (mut sorted, mut masses) = (some.clone(), vec![rat_int(0); 3]);
        sorted.sort();
        numbers.iter().zip([2, 1, 2]).for_each(|(&at, m)| masses[at] = rat_int(m));
        let sizes = [3, 1, 4, 1, 5];
        let got = decide(&family, &actions.each_ref().map(|p| on(&space, p)), &sizes)?;
        agrees_on(&sorted, &masses, &actions, &sizes, &got)?;
        laws += 1;
    }
    // a family on blocks with their sizes is the same as one on the points
    let (space, all) = (points(6)?, right::partitions(6));
    for fine in all.iter().filter(|p| right::groups(p) == 4) {
        let quotient = Quotient::new(on(&space, fine))?;
        let small = right::partitions(4);
        let masses = masses(small.len(), 2);
        let below: Vec<Information> = small.iter().map(|p| on(quotient.blocks(), p)).collect();
        let (blocks, _) = Family::on_partitions("blocks", given(quotient.blocks(), &small), &masses)?;
        let lifted: Vec<Vec<usize>> = small.iter().map(|p| fine.iter().map(|&b| p[b]).collect()).collect();
        let above: Vec<Information> = lifted.iter().map(|p| on(&space, p)).collect();
        let (whole, _) = Family::on_partitions("points", given(&space, &lifted), &masses)?;
        let (small, large) = (decide(&blocks, &below, &quotient.sizes())?, decide(&whole, &above, &[1; 6])?);
        require((&small.losses, &small.actions, &small.partitions) == (&large.losses, &large.actions, &large.partitions), "blocks with sizes decide as points do")?;
        agrees_on(&lifted, &masses, &lifted, &[1; 6], &large)?;
        laws += 1;
    }
    // abc has the most mass, 3 of 7, and ab / c loses less: 3 * 2 + 2 * 1 against 2 * 2 + 2 * 3
    let three = points(3)?;
    let some = [vec![0, 0, 0], vec![0, 0, 1], vec![0, 1, 2]];
    let (family, _) = Family::on_partitions("h", given(&three, &some), &[3, 2, 2].map(rat_int))?;
    let got = decide(&family, &some.each_ref().map(|p| on(&three, p)), &[1; 3])?;
    require((&got.partitions[..], &got.actions[..]) == (&[0][..], &[1][..]), "the most probable partition is not the one with the least loss")?;
    require(got.losses == [10, 8, 11].map(|n| Rational::new(n.into(), 7.into())), "their losses by hand")?;
    // a third each for ab / c, a / bc and abc: two pairs are together in two of three, and the last in one
    let thirds = [vec![0, 0, 1], vec![0, 1, 1], vec![0, 0, 0]];
    let (family, _) = Family::on_partitions("h", given(&three, &thirds), &[1, 1, 1].map(rat_int))?;
    let likely = |a: usize, b: usize| right::share(family.masses(), |_| true, |k| family.partitions()[k].group()[a] == family.partitions()[k].group()[b]) > Some(Rational::new(1.into(), 2.into()));
    require([likely(0, 1), likely(1, 2), likely(0, 2)] == [true, true, false], "pairs that are more likely than not need not be a partition")?;
    let got = decide(&family, &right::partitions(3).iter().map(|p| on(&three, p)).collect::<Vec<_>>(), &[1; 3])?;
    require(got.actions == [0, 1, 3], "the least loss is always at a partition, here at three of them")?;
    Ok(format!("{laws} decisions were added up, and in {other} the least loss is not the most probable partition"))
}

/// Move the points around in every way. All answers move with them, and a tie goes to the first one
/// in the new order.
fn renamed() -> Outcome<String> {
    let mut moves = 0;
    for n in [4, 5] {
        let (space, all) = (points(n)?, right::partitions(n));
        let mut orders: Vec<Vec<usize>> = vec![vec![]];
        for i in 0..n {
            orders = orders.iter().flat_map(|order| (0..=i).map(move |at| [&order[..at], &[i], &order[at..]].concat())).collect();
        }
        let masses = masses(all.len(), 4);
        let (family, _) = Family::on_partitions("h", given(&space, &all), &masses)?;
        let own = decide(&family, &all.iter().map(|p| on(&space, p)).collect::<Vec<_>>(), &vec![1; n])?;
        for order in orders {
            let moved = |p: &Vec<usize>| right::numbers(n, |a, b| p[order[a]] == p[order[b]]);
            // the blocks get other names too, and the partitions another order
            let names = |p: &Vec<usize>| p.iter().map(|b| (b * 3 + order[0]) % 7).collect::<Vec<_>>();
            let there: Vec<Vec<usize>> = all.iter().map(|p| names(&moved(p))).collect();
            let (other, numbers) = Family::on_partitions("h", given(&space, &there), &masses)?;
            require(lists(other.partitions()) == all, "the family does not depend on names of blocks or on the order")?;
            require((0..all.len()).all(|k| other.masses()[numbers[k]] == masses[k] && all[numbers[k]] == moved(&all[k])), "each mass goes with its partition")?;
            let got = decide(&other, &all.iter().map(|p| on(&space, p)).collect::<Vec<_>>(), &vec![1; n])?;
            let place = |some: &[usize]| {
                let mut out: Vec<usize> = some.iter().map(|&k| numbers[k]).collect();
                out.sort();
                out
            };
            require(got.groups == own.groups, "the law of the number of groups does not move")?;
            require((0..all.len()).all(|k| got.losses[numbers[k]] == own.losses[k]), "each loss goes with its action")?;
            require((got.partitions, got.actions) == (place(&own.partitions), place(&own.actions)), "the same ones tie, and the first is first")?;
            moves += 1;
        }
    }
    Ok(format!("{moves} orders of the points give the same"))
}

/// Spaces of the right size with another name or another order, and what makes no sense.
fn refused() -> Outcome<String> {
    let labels = ["a", "b", "c", "d"];
    let space = Space::new("p", &labels)?;
    let others = [Space::new("q", &labels)?, Space::new("p", &["b", "a", "c", "d"])?, Space::new("p", &["a", "b", "c"])?];
    let ids = [vec![0, 0, 1, 1], vec![0, 1, 0, 1]];
    let ones = [rat_int(1), rat_int(1)];
    let (family, _) = Family::on_partitions("h", given(&space, &ids), &ones)?;
    let quotient = Quotient::new(on(&space, &ids[0]))?;
    let own = on(&space, &ids[0]);
    let history = |steps: Vec<Information<'_>>| -> Outcome<()> {
        let greedy = History { steps, stream: None };
        ends(&Histories { all: vec![greedy], proposed: 0, reach: Reach::new(Kind::Sampled, "one") })?;
        Ok(())
    };
    let one_history = History { steps: vec![Information::everything(&space), own.clone()], stream: None };
    // the same calls with what fits, as one that always refuses would pass too
    let near = Information::nothing(&space);
    separated(&own, &near)?;
    disagreements(&own, &near, &[1; 4])?;
    supplied(&family, &own)?;
    decide(&family, &[own.clone(), near.clone()], &[1; 4])?;
    undone(&one_history, &near)?;
    history(vec![Information::everything(&space), own.clone(), near])?;
    quotient.lift(&Information::nothing(quotient.blocks()))?;
    family.reweighed(&[rat_int(0), rat_int(1)])?;
    let mut tried = 0;
    let mut no = |what: &str, refused: bool| {
        tried += 1;
        require(refused, &format!("{what} was not refused"))
    };
    for other in &others {
        let far = Information::nothing(other);
        let mut mixed = given(&space, &ids[..1]);
        mixed.partitions.push(far.clone());
        no("a family of two spaces", Family::on_histories("h", mixed, &ones).is_err())?;
        no("a pair of two spaces", separated(&own, &far).is_err() && separated(&far, &own).is_err())?;
        no("a loss of two spaces", disagreements(&own, &far, &[1; 4]).is_err() && disagreements(&far, &own, &[1; 4]).is_err())?;
        no("a family cut down by another space", supplied(&family, &far).is_err())?;
        no("an action on another space", decide(&family, &[own.clone(), far.clone()], &[1; 4]).is_err())?;
        no("a choice on another space", undone(&one_history, &far).is_err())?;
        no("a history through two spaces", history(vec![own.clone(), far]).is_err())?;
    }
    // the blocks of another partition with as many blocks, and the points themselves
    let crossing = Quotient::new(on(&space, &ids[1]))?;
    no("a partition of other blocks", quotient.lift(&Information::nothing(crossing.blocks())).is_err() && quotient.lift(&own).is_err())?;
    no("a choice that tears the first step", undone(&History { steps: vec![own.clone()], stream: None }, &on(&space, &ids[1])).is_err())?;
    no("a list of sizes that is too short", decide(&family, std::slice::from_ref(&own), &[1; 3]).is_err() && disagreements(&own, &own, &[1; 3]).is_err())?;
    no("steps that cross", history(vec![own.clone(), on(&space, &ids[1])]).is_err())?;
    no("a history that splits", history(vec![own.clone(), Information::everything(&space)]).is_err())?;
    no("no mass at all", Family::on_partitions("h", given(&space, &ids), &[rat_int(0), rat_int(0)]).is_err())?;
    no("a negative mass", Family::on_partitions("h", given(&space, &ids), &[rat_int(3), rat_int(-1)]).is_err())?;
    no("a negative mass that is hidden by a sum", Family::on_histories("h", given(&space, &[ids[0].clone(), ids[0].clone()]), &[rat_int(3), rat_int(-1)]).is_err())?;
    no("one partition twice", Family::on_partitions("h", given(&space, &[ids[0].clone(), ids[0].clone()]), &ones).is_err())?;
    no("evidence that cannot be", family.reweighed(&[rat_int(0), rat_int(0)]).is_err())?;
    no("a decision without actions", decide(&family, &[], &[1; 4]).is_err())?;
    Ok(format!("{tried} things that make no sense were refused"))
}

/// All ways to join `n` points one by one until one block is left.
fn chains(n: usize) -> Vec<Vec<Vec<usize>>> {
    let mut out = vec![vec![(0..n).collect::<Vec<usize>>()]];
    for groups in (2..=n).rev() {
        let next = |chain: &Vec<Vec<usize>>| {
            let last = chain.last().expect("it has a step").clone();
            right::pairs(groups).map(move |[a, b]| right::numbers(n, |x, y| last[x] == last[y] || [[a, b], [b, a]].contains(&[last[x], last[y]]))).collect::<Vec<_>>()
        };
        out = out.iter().flat_map(|chain| next(chain).into_iter().map(|step| [&chain[..], &[step]].concat())).collect();
    }
    out
}

/// The joins of a history that a choice does not have. The parts of a new block are what it was made
/// from. Two of them are still joined if the choice has a point of the one with a point of the
/// other, and so on from part to part. Each part that is not joined to an earlier one is one join
/// that was taken back.
fn back(chain: &[Vec<usize>], choice: &[usize]) -> Vec<(usize, [usize; 2])> {
    let n = choice.len();
    let mut out = vec![];
    for t in 1..chain.len() {
        let mut still: Vec<bool> = (0..n * n).map(|k| chain[t][k / n] == chain[t][k % n] && (chain[t - 1][k / n] == chain[t - 1][k % n] || choice[k / n] == choice[k % n])).collect();
        for via in 0..n {
            for k in 0..n * n {
                still[k] |= still[k / n * n + via] && still[via * n + k % n];
            }
        }
        let first = |b: usize| (0..n).find(|&a| chain[t][a] == chain[t][b]).expect("it is there itself");
        out.extend((0..n).filter(|&b| first(b) != b && (0..b).all(|a| !still[a * n + b])).map(|b| (t, [first(b), b])));
    }
    out
}

fn taken_back() -> Outcome<String> {
    let (mut joins, mut none) = (0, 0);
    for n in 1..=5 {
        let (space, all) = (points(n)?, right::partitions(n));
        for chain in chains(n) {
            // and the same with one step left out, so that a step can be more than one join
            let shorter = (1..chain.len()).map(|out| [&chain[..out], &chain[out + 1..]].concat());
            for chain in std::iter::once(chain.clone()).chain(shorter) {
                let greedy = History { steps: chain.iter().map(|p| on(&space, p)).collect(), stream: None };
                for choice in &all {
                    let got: Vec<_> = undone(&greedy, &on(&space, choice))?.into_iter().map(|u| (u.step, u.points)).collect();
                    let want = back(&chain, choice);
                    require(got == want, &format!("{choice:?} takes back {want:?} of {chain:?}, and not {got:?}"))?;
                    let kept = right::torn(chain.last().expect("it has a step"), choice).is_none();
                    require(kept == got.is_empty(), &format!("nothing of {chain:?} is taken back only if {choice:?} joins blocks of its last step"))?;
                    joins += got.len();
                    none += usize::from(kept);
                }
            }
        }
    }
    Ok(format!("{joins} joins that were taken back were found, and {none} choices take back none"))
}

/// The first join is drawn with a chance in proportion to e^(score / noise). Noise with another sign
/// or shape does not give that.
fn drawn() -> Outcome<String> {
    let space = points(3)?;
    let greedy = History { steps: vec![Information::everything(&space)], stream: None };
    let joins = [([0, 1], 4.0), ([0, 2], 2.0), ([1, 2], 0.0)].map(|(blocks, score)| Join { blocks, score });
    let random = Case::read("observed/pairs/n3/s902")?.random()?;
    let found = compete(&greedy, &joins, &Proposals { random: &random, histories: 4000, noise: 2.0 }, &Budget { steps: u64::MAX, bytes: 1 << 30, ..ALL })?;
    let total: f64 = [2.0f64, 1.0, 0.0].iter().map(|s| s.exp()).sum();
    for (Join { blocks: [a, b], .. }, score) in joins.iter().zip([2.0f64, 1.0, 0.0]) {
        let (want, got) = (score.exp() / total, found.all[1..].iter().filter(|h| h.steps[1].group()[*a] == h.steps[1].group()[*b]).count() as f64 / 4000.0);
        require((want - got).abs() < 4.0 * (want * (1.0 - want) / 4000.0).sqrt(), &format!("{a} and {b} are joined first with chance {want:.3}, and this was seen {got:.3} of the time"))?;
    }
    Ok("4000 first joins are drawn as often as their scores say".into())
}

/// Histories that are proposed. What is right about them follows from their steps alone.
fn proposed() -> Outcome<String> {
    let mut seen = 0;
    for seed in [900, 901] {
        let random = Case::read(&format!("observed/pairs/n6/s{seed}"))?.random()?;
        let space = points(6)?;
        let start = [0, 0, 1, 2, 3, 4];
        let scores = [9.0, 8.0, 7.5, 6.0, 5.0, 4.5, 3.0, 2.0, 1.5, 1.0];
        let joins: Vec<Join> = right::pairs(5).zip(scores).map(|(blocks, score)| Join { blocks, score }).collect();
        // the joins in the order of their scores, by hand: take the smaller name of the two
        let by_score = |joins: &[Join]| {
            let (mut name, mut steps) = ((0..5).collect::<Vec<usize>>(), vec![start.to_vec()]);
            for join in joins {
                let [a, b] = join.blocks.map(|b| name[b]);
                if a != b {
                    name.iter_mut().for_each(|n| if *n == a.max(b) { *n = a.min(b) });
                    steps.push(right::numbers(6, |x, y| name[start[x]] == name[start[y]]));
                }
            }
            steps
        };
        let greedy = History { steps: by_score(&joins).iter().map(|p| on(&space, p)).collect(), stream: None };
        let propose = |histories, noise, budget: &Budget| compete(&greedy, &joins, &Proposals { random: &random, histories, noise }, budget);
        let quiet = propose(4, 0.0, &ALL)?;
        require(quiet.all.iter().all(|h| lists(&h.steps) == lists(&greedy.steps)), "without noise every history is the greedy one")?;
        let (few, many) = (propose(3, 4.0, &ALL)?, propose(40, 4.0, &ALL)?);
        let turned: Vec<Join> = joins.iter().rev().map(|j| Join { blocks: [j.blocks[1], j.blocks[0]], ..*j }).collect();
        let again = compete(&greedy, &turned, &Proposals { random: &random, histories: 40, noise: 4.0 }, &ALL)?;
        require(again.all == many.all, "the order in which joins are given does not matter")?;
        require(few.all.iter().zip(&many.all).all(|(a, b)| lists(&a.steps) == lists(&b.steps) && a.stream == b.stream), "a history depends on its own stream only")?;
        require(lists(&many.all[0].steps) == lists(&greedy.steps) && many.all[0].stream.is_none(), "the greedy history is there, and first")?;
        require(many.all.len() == 41 && many.all[1..].iter().map(|h| h.stream).eq((1..=40).map(Some)), "every history says its stream")?;
        require(many.reach.kind == Kind::Sampled, "what was drawn is not called all")?;
        let mut distinct = BTreeSet::new();
        for history in &many.all {
            let steps = lists(&history.steps);
            require(steps[0] == start && steps.windows(2).all(|w| right::torn(&w[0], &w[1]).is_none() && w[0] != w[1]), "each step joins blocks of the last one")?;
            require(steps.windows(2).all(|w| right::groups(&w[0]) == right::groups(&w[1]) + 1), "each step is one join")?;
            distinct.extend(steps);
        }
        let different = many.all.iter().map(|h| lists(&h.steps)).collect::<BTreeSet<_>>().len();
        require(different > 20, &format!("40 streams give only {different} different histories"))?;
        // every step is a place to stop
        let found = ends(&many)?;
        require(lists(&found.partitions).into_iter().collect::<BTreeSet<_>>() == distinct && found.reach.kind == Kind::Sampled, "every step of every history is a candidate")?;
        for budget in (0..60).map(|k| Budget { partitions: k, ..ALL }).chain((0..600).step_by(7).map(|k| Budget { steps: k, ..ALL })).chain((0..4000).step_by(64).map(|k| Budget { bytes: k, ..ALL })) {
            // too little for the greedy one can be an error, but never a wrong name
            let Ok(short) = propose(40, 4.0, &budget) else { continue };
            require(short.all.iter().zip(&many.all).all(|(a, b)| lists(&a.steps) == lists(&b.steps)[..a.steps.len()]), "a search that stops has the first ones")?;
            let whole = short.all.len() == many.all.len() && short.all.iter().zip(&many.all).all(|(a, b)| a.steps.len() == b.steps.len());
            require(whole == !matches!(short.reach.kind, Kind::Stopped(_)) && short.reach.kind != Kind::Exhaustive, &format!("a search with {budget:?} is called {:?}", short.reach.kind))?;
            seen += 1;
        }
    }
    Ok(format!("proposed histories are nested and can be made again, with {seen} limits"))
}

/// The smallest greedy mistake that only a split repairs, and a split that breaks what was right.
fn repaired() -> Outcome<String> {
    let space = Space::new("point", &["a", "b", "c"])?;
    let (apart, truth) = (vec![0, 1, 2], vec![0, 0, 1]);
    let index = |p: &[usize]| right::rand_index(p, &truth);
    // b and c were joined first, and the truth has a with b
    let wrong = [apart.clone(), vec![0, 1, 1], vec![0, 0, 0]];
    let best = right::partitions(3).iter().filter(|p| right::torn(&wrong[1], p).is_none()).map(|p| index(p)).max();
    require(best == Some(rat_int(0)) && index(&truth) == rat_int(1), "no further join repairs a wrong one")?;
    let greedy = |steps: &[Vec<usize>]| History { steps: steps.iter().map(|p| on(&space, p)).collect(), stream: None };
    let back = undone(&greedy(&wrong), &on(&space, &truth))?;
    require(back.first().is_some_and(|u| (u.step, u.points) == (1, [1, 2])), "the split is the join of b and c, taken back")?;
    require(separated(&on(&space, &wrong[1]), &on(&space, &truth))? == Some([1, 2]), "the truth is refused after the wrong join")?;
    // stopping earlier does not either, and with two points it always would
    require(!wrong.contains(&truth) && chains(2).iter().all(|c| right::partitions(2).iter().all(|p| c.contains(p))), "three points are needed")?;
    // now a and b were joined first, which is right, and the same split of b and c takes that back
    let good = [apart, truth.clone(), vec![0, 0, 0]];
    let revised = vec![0, 1, 1];
    let back = undone(&greedy(&good), &on(&space, &revised))?;
    require(back.first().is_some_and(|u| (u.step, u.points) == (1, [0, 1])), "the revision takes the join of a and b back")?;
    require(index(&good[1]) == rat_int(1) && index(&revised) == Rational::new((-1).into(), 2.into()), "and that makes it worse")?;
    Ok("a wrong join was repaired by a split, and a right one was broken by one".into())
}

// ------------------------------------------------------------------ one problem

/// Hold the answers of a problem against sums that are made here. `replay` calls this after the
/// problem was solved by the library.
pub fn agrees(problem: &Problem) -> Outcome<()> {
    let labels = &problem.points.labels;
    let n = labels.len();
    require(problem.format == FORMAT && n > 0 && labels.iter().collect::<BTreeSet<_>>().len() == n, "the points have different names")?;
    let numbered = |p: &Vec<usize>| p.len() == n && right::numbers(n, |a, b| p[a] == p[b]) == *p;
    let all = &problem.partitions;
    require(all.iter().chain(&problem.fine).all(numbered), "blocks are numbered as they first appear")?;
    let masses: Vec<Rational> = problem.masses.iter().map(|m| m.0.clone()).collect();
    require(masses.len() == all.len() && masses.iter().all(|m| *m >= rat_int(0)), "one mass for each partition, and none is negative")?;
    let distinct = all.iter().collect::<BTreeSet<_>>().len();
    require(problem.mass_on == MassOn::Histories || distinct == all.len(), "mass on partitions has each of them once")?;
    if problem.reach.kind == Kind::Exhaustive {
        // the two domains that this program lists itself; nothing can be said about another one
        let blocks = problem.fine.as_ref().map(|p| right::groups(p));
        let want = match problem.reach.domain.as_str() {
            "all ways to join whole fragments" => blocks.map(right::count),
            domain if domain.starts_with("all partitions of ") => Some(right::count(n)),
            _ => None,
        };
        require(want.is_none_or(|want| want == Some(distinct)), "not all partitions are there, and this is called exhaustive")?;
    }

    let torn: Vec<Option<[usize; 2]>> = all.iter().map(|p| problem.fine.as_ref().and_then(|fine| right::torn(fine, p))).collect();
    let said: Vec<Option<[String; 2]>> = match &problem.fine {
        None => vec![],
        // the first point that is apart from the first one of its block, with that one
        Some(fine) => torn.iter().map(|t| t.map(|[_, b]| [fine.iter().position(|x| *x == fine[b]).expect("it is there"), b].map(|i| labels[i].clone()))).collect(),
    };
    let allowed = |k: usize| torn[k].is_none();
    if right::share(&masses, allowed, |_| true).is_none() {
        return refuse(Code::Malformed, "no mass is left, so nothing can be asked");
    }
    require(problem.separated == said, "the points that are torn apart")?;
    require(problem.answers.len() == problem.ask.len(), "one answer for each question")?;
    for (ask, got) in problem.ask.iter().zip(&problem.answers) {
        let pair = |names: &[String; 2]| -> Outcome<[usize; 2]> {
            let [Some(a), Some(b)] = names.each_ref().map(|name| labels.iter().position(|l| l == name)) else { return refuse(Code::Malformed, format!("there is no point in {names:?}")) };
            Ok([a, b])
        };
        let want = match ask {
            Ask::Together(names) => {
                let [a, b] = pair(names)?;
                right::share(&masses, allowed, |k| all[k][a] == all[k][b])
            }
            Ask::Groups(n) => right::share(&masses, allowed, |k| right::groups(&all[k]) == *n),
            Ask::TogetherIfGroups(names, n) => {
                let [a, b] = pair(names)?;
                right::share(&masses, |k| allowed(k) && right::groups(&all[k]) == *n, |k| all[k][a] == all[k][b])
            }
        };
        require(want == got.as_ref().map(|q| q.0.clone()), &format!("the answer to {} is {}, not {}", json!(ask), json!(want.clone().map(Q)), json!(got)))?;
    }
    Ok(())
}

// ------------------------------------------------------------------ the files of a run

/// How long [`verify`] does results again.
const AGAIN: Duration = Duration::from_secs(600);

/// Check the files of a run: the sums, that no case is missing or there twice, every answer and
/// every proof.
pub fn verify(directory: &Path) -> Outcome<()> {
    let (mut bad, said) = examine(directory, &record::cases)?;
    bad.iter().for_each(|why| println!("WRONG: {why}"));
    println!("{said}");
    // the proofs with their blocks, and as many of the results as there is time for, by the same program
    match crate::bench::again(directory, AGAIN) {
        Ok(what) => println!("{what}"),
        Err(why) => {
            println!("WRONG: {}", why.why);
            bad.push(why.why);
        }
    }
    if bad.is_empty() { Ok(()) } else { refuse(Code::Malformed, format!("{} things are wrong", bad.len())) }
}

/// The files below a directory, by their names from there.
fn files(directory: &Path, below: &str) -> Outcome<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for entry in std::fs::read_dir(directory.join(below))? {
        let entry = entry?;
        let name = format!("{below}{}", entry.file_name().to_string_lossy());
        if entry.file_type()?.is_dir() { out.extend(files(directory, &format!("{name}/"))?) } else { out.extend([name]) }
    }
    Ok(out)
}

/// Everything that is wrong with a run, and a summary of the rest. `planned` are the cases of `pilot`,
/// `confirm` or `later`.
fn examine(directory: &Path, planned: &dyn Fn(&str) -> Outcome<Vec<String>>) -> Outcome<(Vec<String>, String)> {
    let read = |name: &str| Outcome::Ok(std::fs::read_to_string(directory.join(name))?);
    let (machine, manifest): (Value, Value) = (serde_json::from_str(&read("machine.json")?)?, serde_json::from_str(&read("manifest.json")?)?);
    let mut bad: Vec<String> = vec![];
    // the sums, as anyone can check them
    let mut there = files(directory, "")?;
    if !there.remove("hashes.txt") {
        bad.push("`hashes.txt` is missing, so the run is not finished".into());
    }
    let sums: BTreeMap<String, String> = read("hashes.txt").unwrap_or_default().lines().filter_map(|l| l.split_once("  ").map(|(sum, name)| (name.into(), sum.into()))).collect();
    for name in there.iter().chain(sums.keys()).collect::<BTreeSet<_>>() {
        if !there.contains(name) || sums.get(name) != Some(&sha256(&read(name)?)?) {
            bad.push(format!("{name}: it is missing, or not what `hashes.txt` says"));
        }
    }
    if manifest != record::manifest()? {
        bad.push("the manifest is not that of this program".into());
    }
    let part = machine["part"].as_str().unwrap_or("?");
    if part == "confirm" && manifest["frozen"] != json!(true) {
        bad.push("a full run needs a frozen manifest".into());
    }
    if machine["release_build"] != json!(true) && !cfg!(test) {
        bad.push("this was not a release build".into());
    }
    // the line of each record, as the answers of all clouds as JSON values take 20 times as much memory
    let text = read("records.jsonl")?;
    let mut records: BTreeMap<(String, String), &str> = BTreeMap::new();
    for (k, line) in text.lines().enumerate() {
        match serde_json::from_str::<Record>(line) {
            Err(why) => bad.push(format!("line {} is no record: {why}", k + 1)),
            Ok(record) => {
                let key = (record.id, record.way);
                if records.insert(key.clone(), line).is_some() {
                    bad.push(format!("{}: {}: there twice", key.0, key.1));
                }
            }
        }
    }
    let (mut right, mut ends) = (0, BTreeMap::<String, usize>::new());
    for id in planned(part)? {
        let case = Case::read(&id)?;
        let ways = crate::bench::ways(&case)?;
        // what was given is made again, and nothing else is asked of the clients
        let given = match case.family {
            "cloud" => crate::fragments::cloud(&case).map(|cloud| json!(cloud.truth)),
            "cost" => crate::compiler::inputs(&case).and_then(|given| priced(&given)),
            _ => Ok(Value::Null),
        };
        for way in ways {
            let Some(line) = records.remove(&(id.clone(), way.clone())) else {
                bad.push(format!("{id}: {way}: missing"));
                continue;
            };
            let record: Record = serde_json::from_str(line)?;
            *ends.entry(json!(record.status).as_str().unwrap_or("?").into()).or_default() += 1;
            let mut wrong = |why: String| bad.push(format!("{id}: {way}: {why}"));
            record.check().unwrap_or_else(|why| wrong(why.to_string()));
            if matches!(record.status, Status::Failed | Status::Wrong) {
                wrong(format!("it ended badly: {}", json!(record.refusal)));
            }
            if record.checked.as_ref().is_some_and(|c| c != "accepted") {
                wrong(format!("the proof was not accepted: {}", json!(record.checked)));
            }
            let Some(answer) = record.answer.clone() else {
                if record.status == Status::Ok {
                    wrong("there is no answer".into());
                }
                continue;
            };
            if record.answer_sum.as_ref().is_some_and(|sum| Ok(sum) != sha256(&answer.to_string()).as_ref()) {
                wrong("the sum of the answer is another one".into());
            }
            let checked = given.clone().and_then(|given| match case.family {
                "cloud" => partition(&record, &answer, &serde_json::from_value::<Vec<usize>>(given)?),
                "cost" => require(answer == given, "the answer is not what adding up gives"),
                _ => observed(case.size, &answer),
            });
            match checked {
                Ok(()) => right += 1,
                Err(why) => wrong(why.why),
            }
        }
    }
    bad.extend(records.keys().map(|(id, way)| format!("{id}: {way}: this was not to be done")));
    let kind = match part { "pilot" => "A pilot", "later" => "What was compared later", _ => "The full run" };
    let ends = ends.iter().map(|(name, n)| format!("{n} {name}")).collect::<Vec<_>>().join(", ");
    Ok((bad, format!("{kind}: {ends}. {right} answers were worked out again and are right")))
}

/// Everything that a case of `observed` says, from what was asked and said there. The partitions are
/// in the order of their block numbers, "no" counts 1 in the number of a list of answers, and the
/// first pair counts most.
fn observed(size: usize, answer: &Value) -> Outcome<()> {
    let read = |name: &str| Outcome::Ok(serde_json::from_value::<Q>(answer[name].clone())?.0);
    let (new, wrong, asked, seen) = (read("new")?, read("wrong")?, serde_json::from_value::<Vec<[usize; 2]>>(answer["asked"].clone())?, answer["seen"].as_u64().unwrap_or(u64::MAX) as usize);
    let all = right::partitions(size);
    let prior = |p: &Vec<usize>| (0..size).map(|i| match (0..i).filter(|&j| p[j] == p[i]).count() { 0 => new.clone(), before => rat_int(before as i64) }).product::<Rational>();
    let masses: Vec<Rational> = all.iter().map(prior).collect();
    let total: Rational = masses.iter().sum();
    let chance = |p: &Vec<usize>, [a, b]: [usize; 2], no: bool| if (p[a] != p[b]) == no { rat_int(1) - &wrong } else { wrong.clone() };
    let after = |list: usize| -> Vec<Rational> {
        all.iter().zip(&masses).map(|(p, m)| asked.iter().rev().enumerate().fold(m / &total, |m, (k, &pair)| m * chance(p, pair, list >> k & 1 == 1))).collect()
    };
    let written = |some: Vec<Rational>| json!(some.into_iter().map(Q).collect::<Vec<_>>());
    let same = |name: &str, want: Value| require(answer[name] == want, &format!("`{name}` is another one"));
    let lists: Vec<Vec<Rational>> = (0..1 << asked.len()).map(after).collect();
    same("chances", written(lists.iter().map(|m| m.iter().sum()).collect()))?;
    let groups: Vec<Value> = lists.iter().map(|m| (0..=size).map(|n| right::share(m, |_| true, |k| right::groups(&all[k]) == n)).collect::<Option<Vec<_>>>().map_or(Value::Null, written)).collect();
    same("groups", json!(groups))?;
    let Some(now) = lists.get(seen).filter(|m| m.iter().any(|m| *m != rat_int(0))) else { return refuse(Code::Malformed, "what was seen cannot happen") };
    let whole: Rational = now.iter().sum();
    same("after", written(now.iter().map(|m| m / &whole).collect()))?;
    // the loss of each choice, not divided by the mass, from the mass where each pair is together
    let losses = |masses: &[Rational]| -> Vec<Rational> {
        let (whole, sums) = (masses.iter().sum::<Rational>(), right::pairs(size).map(|[a, b]| all.iter().zip(masses).filter(|(p, _)| p[a] == p[b]).map(|(_, m)| m).sum::<Rational>()).collect::<Vec<_>>());
        all.iter().map(|p| right::pairs(size).zip(&sums).map(|([a, b], sum)| if p[a] == p[b] { &whole - sum } else { sum.clone() }).sum()).collect()
    };
    let costs = losses(now);
    let (most, least) = (now.iter().max().expect("there is one"), costs.iter().min().expect("there is one"));
    same("most_probable", json!(all.iter().zip(now).filter(|(_, m)| *m == most).map(|(p, _)| p).collect::<Vec<_>>()))?;
    same("least_loss", json!(all.iter().zip(&costs).filter(|(_, l)| *l == least).map(|(p, _)| p).collect::<Vec<_>>()))?;
    same("expected_loss", json!(Q(least / &whole)))?;
    if !answer["worth_of_next"].is_null() {
        let left = |pair, no| losses(&all.iter().zip(now).map(|(p, m)| m * chance(p, pair, no)).collect::<Vec<_>>()).into_iter().min().expect("there is one");
        let worth = (0..size).flat_map(|a| (a + 1..size).map(move |b| [a, b])).map(|pair| (least - left(pair, false) - left(pair, true)) / &whole);
        same("worth_of_next", written(worth.collect()))?;
    }
    Ok(())
}

/// The answers to all questions of a case of `cost`, from what was given there. A question is about
/// pairs, each a digit that is 1 if they are together, with the first one counting most, and then
/// perhaps the number that belongs to the state.
fn priced(given: &Value) -> Outcome<Value> {
    let numbers = |v: &Value| -> Outcome<Vec<Rational>> { Ok(serde_json::from_value::<Vec<Q>>(v.clone())?.into_iter().map(|q| q.0).collect()) };
    let (states, masses) = (serde_json::from_value::<Vec<Vec<usize>>>(given["states"].clone())?, numbers(&given["masses"])?);
    let text = |law: Option<Vec<Rational>>| json!(law.map(|law| law.iter().map(Rational::to_string).collect::<Vec<_>>()));
    if let Some(fine) = given["fine"].as_array() {
        let one = |fine: &Value| -> Outcome<Value> {
            let fine: Vec<usize> = serde_json::from_value(fine.clone())?;
            let allowed: Vec<bool> = states.iter().map(|p| right::torn(&fine, p).is_none()).collect();
            Ok(text((0..=fine.len()).map(|n| right::share(&masses, |k| allowed[k], |k| right::groups(&states[k]) == n)).collect()))
        };
        return Ok(json!(fine.iter().map(one).collect::<Outcome<Vec<_>>>()?));
    }
    let rows = |v: &Value| v.as_array().map(|rows| rows.iter().map(numbers).collect::<Outcome<Vec<_>>>()).transpose();
    let number: Vec<usize> = serde_json::from_value(given["number"].clone())?;
    let from: Vec<usize> = serde_json::from_value(given["from"].clone())?;
    let (step, chances) = (rows(&given["step"])?, rows(&given["chances"])?);
    let points = states[0].len();
    let total: Rational = masses.iter().sum();
    let questions = given["questions"].as_array().cloned().unwrap_or_default();
    let mut out = vec![Value::Null; from.len().max(questions.len())];
    for (e, question) in questions.iter().enumerate() {
        // the chance of each answer from each state, first where it ends and then a step earlier each time
        let mut table = if question.is_null() {
            chances.clone().unwrap_or_default()
        } else {
            let (pairs, count) = (serde_json::from_value::<Vec<[usize; 2]>>(question["pairs"].clone())?, question["count"] == json!(true));
            let size = (1 << pairs.len()) * if count { points + 1 } else { 1 };
            let code = |x: usize| pairs.iter().fold(0, |code, &[a, b]| 2 * code + usize::from(states[x][a] == states[x][b]));
            let place = |x: usize| if count { code(x) * (points + 1) + number[x] } else { code(x) };
            (0..states.len()).map(|x| (0..size).map(|y| rat_int((y == place(x)).into())).collect()).collect()
        };
        for _ in 0..step.as_ref().map_or(0, |_| given["times"].as_u64().unwrap_or(0)) {
            let step = step.as_ref().expect("there is one");
            let back = |row: &Vec<Rational>| {
                let mut out = vec![rat_int(0); table[0].len()];
                row.iter().zip(&table).filter(|(p, _)| **p != rat_int(0)).for_each(|(p, next)| out.iter_mut().zip(next).for_each(|(o, n)| *o += p * n));
                out
            };
            table = step.iter().map(back).collect();
        }
        // a table can be large, so there is one at a time
        for q in (e..out.len()).step_by(questions.len()) {
            out[q] = match from.get(q) {
                Some(&x) => text(Some(table[x].clone())),
                None => text(Some((0..table[0].len()).map(|y| table.iter().zip(&masses).map(|(row, m)| &row[y] * m).sum::<Rational>() / &total).collect())),
            };
        }
    }
    Ok(json!(out))
}

/// The answer for a cloud, and every number that follows from it and the truth.
fn partition(record: &Record, answer: &Value, truth: &[usize]) -> Outcome<()> {
    let p: Vec<usize> = serde_json::from_value(answer.clone())?;
    require(p.len() == truth.len() && p == right::numbers(p.len(), |a, b| p[a] == p[b]), "the answer has one block number for each point, as they first appear")?;
    let close = |name: &str, want: Rational| {
        let got = record.metrics.get(name).and_then(|got| iprob::rat_float(*got));
        let far = |got: &Rational| (got - &want).max(&want - got) > Rational::new(1.into(), 1_000_000_000.into());
        require(got.as_ref().is_none_or(|got| !far(got)), &format!("`{name}` is {}, not {want}", json!(record.metrics.get(name))))
    };
    let (groups, true_groups) = (right::groups(&p), right::groups(truth));
    require(record.metrics.contains_key("ari"), "the index is there")?;
    close("ari", right::rand_index(&p, truth))?;
    close("count_error", rat_int(groups as i64 - true_groups as i64))?;
    if true_groups == 1 {
        close("split_disk", rat_int((groups > 1).into()))?;
    }
    let same = |name: &str, want: usize| require(record.counts.get(name).is_none_or(|got| *got == want as u64), &format!("`{name}` is not {want}"));
    same("groups", groups)?;
    same("true_groups", true_groups)?;
    let [ari, best, regret] = ["ari", "best_ari", "regret"].map(|name| record.metrics.get(name).copied());
    if let (Some(ari), Some(best), Some(regret)) = (ari, best, regret) {
        require((best - ari - regret).abs() < 1e-9 && regret > -1e-9, "the regret is the best index minus this one, and not below 0")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_small_is_right() {
        println!("{}", check().unwrap());
    }

    /// Every number in a problem is held against sums, and not against the library.
    #[test]
    fn a_wrong_problem_is_found() {
        let good = everything(4, 1, Some(vec![0, 0, 1, 2]), MassOn::Partitions).solved().unwrap();
        agrees(&good).unwrap();
        let good = json!(good);
        let at = |k: usize| format!("/answers/{k}");
        let null = good["answers"].as_array().unwrap().iter().position(Value::is_null).unwrap();
        let changes = [
            ("/masses/0".to_string(), json!("9")),
            ("/masses/0".into(), json!("-3")),
            ("/partitions/1".into(), json!([0, 0, 0, 0])),
            ("/partitions/1".into(), json!([1, 1, 1, 0])),
            ("/fine/1".into(), json!(1)),
            ("/fine".into(), Value::Null),
            ("/separated/14".into(), Value::Null),
            ("/separated/14/1".into(), json!("2")),
            (at(0), json!("1")),
            (at(2), Value::Null),
            (at(null), json!("0")),
            ("/ask/2/groups".into(), json!(3)),
            ("/points/labels/3".into(), json!("0")),
            ("/reach".into(), json!({ "kind": "exhaustive", "domain": "all ways to join whole fragments" })),
            ("/format".into(), json!("learning_partitions/0")),
        ];
        for (place, value) in changes {
            let mut bad = good.clone();
            *bad.pointer_mut(&place).unwrap() = value.clone();
            assert!(serde_json::from_value::<Problem>(bad).map_or(true, |p| agrees(&p).is_err()), "{place} = {value}");
        }
        // one that is missing is seen by counting, and it may be missing if nobody says that all are there
        let mut some = everything(4, 1, None, MassOn::Partitions);
        some.partitions.pop();
        some.masses.pop();
        agrees(&some.solved().unwrap()).unwrap();
        some.reach = Reach::new(Kind::Exhaustive, "all partitions of p");
        assert!(agrees(&some.solved().unwrap()).unwrap_err().why.contains("called exhaustive"));
    }

    /// A small run with right answers, written by hand, and then with one change at a time.
    #[test]
    fn a_changed_run_is_found() {
        let ids = ["cloud/arms3/n60/s900", "cost/repeated/n5/s900", "cost/sparse/n5/s900", "cost/chain/n4/s900", "observed/pairs/n4/s900"].map(String::from).to_vec();
        let manifest = record::manifest().unwrap();
        let mut lines: Vec<Value> = vec![];
        for id in &ids {
            let case = Case::read(id).unwrap();
            let own = &manifest["ways"][format!("{}/{}", case.family, case.shape)];
            for way in if own.is_null() { &manifest["ways"][case.family] } else { own }.as_array().unwrap() {
                let mut one = Record::new(id, way.as_str().unwrap());
                one.answer = Some(match case.family {
                    "cloud" => {
                        one.metrics = [("ari", 1.0), ("count_error", 0.0), ("best_ari", 1.0), ("regret", 0.0)].map(|(k, v)| (k.to_string(), v)).into();
                        one.counts = [("groups".to_string(), 3)].into();
                        let truth = crate::fragments::cloud(&case).unwrap().truth;
                        json!(right::numbers(truth.len(), |a, b| truth[a] == truth[b]))
                    }
                    "cost" => priced(&crate::compiler::inputs(&case).unwrap()).unwrap(),
                    _ => {
                        crate::observations::run(&case, "library", &mut one).unwrap();
                        one.answer.take().unwrap()
                    }
                });
                one.answer_sum = Some(sha256(&one.answer.as_ref().unwrap().to_string()).unwrap());
                lines.push(json!(one));
            }
        }
        let directory = std::env::temp_dir().join(format!("learning_partitions_oracle_{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let write = |name: &str, text: &str| std::fs::write(directory.join(name), text).unwrap();
        // with new sums, so that only what is said can be wrong
        let look = |lines: &[Value], machine: Value, manifest: &Value| {
            write("machine.json", &machine.to_string());
            write("manifest.json", &manifest.to_string());
            write("records.jsonl", &lines.iter().map(|l| format!("{l}\n")).collect::<String>());
            let sums = ["machine.json", "manifest.json", "records.jsonl"].map(|name| format!("{}  {name}\n", sha256(&std::fs::read_to_string(directory.join(name)).unwrap()).unwrap()));
            write("hashes.txt", &sums.concat());
            examine(&directory, &|_| Ok(ids.clone())).unwrap().0
        };
        let machine = json!({ "part": "pilot", "release_build": true });
        assert_eq!(look(&lines, machine.clone(), &manifest), Vec::<String>::new());
        let place = |id: usize| lines.iter().position(|l| l["id"] == json!(ids[id])).unwrap();
        let changes: [(usize, &str, Value, &str); 17] = [
            (0, "/answer/0", json!(1), "as they first appear"),
            (0, "/metrics/ari", json!(0.99), "`ari`"),
            (0, "/metrics/count_error", json!(1.0), "`count_error`"),
            (0, "/metrics/regret", json!(0.25), "regret"),
            (0, "/counts/groups", json!(2), "`groups`"),
            (1, "/answer/0/0", json!("1/7"), "adding up"),
            (2, "/answer/99", Value::Null, "adding up"),
            (3, "/answer/50/1", json!("0"), "adding up"),
            (4, "/answer/chances/0", json!("1/7"), "`chances`"),
            (4, "/answer/after/0", json!("1/7"), "`after`"),
            (4, "/answer/groups/0/1", json!("1/7"), "`groups`"),
            (4, "/answer/least_loss/0", json!([0, 1, 2, 2]), "`least_loss`"),
            (4, "/answer/expected_loss", json!("1/7"), "`expected_loss`"),
            (4, "/answer/worth_of_next/3", json!("1/7"), "`worth_of_next`"),
            (4, "/checked", json!("rejected"), "not accepted"),
            (1, "/status", json!("wrong"), "ended badly"),
            (1, "/way", json!("by hand"), "missing"),
        ];
        for (id, at, value, want) in changes {
            let mut bad = lines.clone();
            let place = place(id);
            assert_ne!(bad[place].pointer(at), Some(&value), "{at} changes nothing");
            *bad[place].pointer_mut(at).unwrap() = value;
            let sum = sha256(&bad[place]["answer"].to_string()).unwrap();
            bad[place]["answer_sum"] = json!(sum);
            let found = look(&bad, machine.clone(), &manifest);
            assert!(found.iter().any(|why| why.contains(want)), "{at}: {found:?}");
        }
        assert!(look(&lines[1..], machine.clone(), &manifest)[0].contains("missing"));
        assert!(look(&[&lines[..], &lines[..1]].concat(), machine.clone(), &manifest)[0].contains("there twice"));
        let mut other = manifest.clone();
        other["samples"] = json!(1);
        assert!(look(&lines, machine.clone(), &other)[0].contains("the manifest is not"));
        look(&lines, machine, &manifest);
        write("records.jsonl", "");
        assert!(examine(&directory, &|_| Ok(ids.clone())).unwrap().0[0].contains("not what `hashes.txt` says"));
        std::fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn numbers_of_partitions_by_two_ways() {
        assert_eq!((0..=9).map(|n| right::count(n).unwrap()).collect::<Vec<_>>(), [1, 1, 2, 5, 15, 52, 203, 877, 4140, 21147]);
        assert_eq!(right::count(40), None);
        assert_eq!((right::partitions(1), right::groups(&[0, 1, 0, 2])), (vec![vec![0]], 3));
        assert_eq!([1, 2, 3, 4, 5].map(|n| chains(n).len()), [1, 1, 3, 18, 180]);
    }

    /// Hypotheses are only numbered, so a name is all that keeps two families apart.
    #[test]
    fn two_families_with_one_name_take_quantities_of_each_other() {
        let space = points(3).unwrap();
        let family = |name: &str, ids: [Vec<usize>; 2]| Family::on_partitions(name, given(&space, &ids), &[rat_int(1), rat_int(3)]).unwrap().0;
        let one = family("h", [vec![0, 0, 0], vec![0, 0, 1]]);
        let (same, other) = (family("h", [vec![0, 1, 1], vec![0, 1, 2]]), family("g", [vec![0, 1, 1], vec![0, 1, 2]]));
        let single = iprob::Quantity::event(one.hypotheses(), |k| one.partitions()[k].groups() == 1);
        assert!(single.mean(other.law()).is_err());
        // no partition of this family has one group, and still there is an answer
        assert_eq!(single.mean(same.law()).unwrap(), Rational::new(1.into(), 4.into()));
    }

    /// The problems in `REVIEW.md` can be done again as they are written there. The last one is wrong,
    /// and only the separate check sees that.
    #[test]
    fn the_problems_in_the_review_are_as_it_says() {
        let written = |end: &str| -> Vec<Problem> {
            let (start, end) = (format!("<<'{end}'\n"), format!("\n{end}\n"));
            include_str!("REVIEW.md").split(&start).skip(1).map(|text| Problem::replay(text.split(&end).next().unwrap()).unwrap()).collect()
        };
        let (good, bad) = (written("END"), written("WRONG"));
        good.iter().for_each(|p| agrees(p).unwrap());
        assert_eq!((good.len(), bad.len()), (5, 1));
        assert!(agrees(&bad[0]).unwrap_err().why.contains("called exhaustive"));
    }
}
