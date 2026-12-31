//! Which partitions to look at. There are three domains, and each result says which one it is
//! about and how much of it was looked at.
//!
//! | domain | the call | the best it can say |
//! |---|---|---|
//! | a family that was given | [`supplied`] | the best of those given |
//! | all coarsenings of a partition, or all partitions of a space | [`coarsenings`], [`partitions`] | the best of all |
//! | the steps of some competing histories | [`compete`], [`ends`] | the best that was proposed |
//!
//! Scores come from outside and are only compared here. No truth ever gets in.

use crate::family::{separated, Budget, Family, Found, Kind, Limit, Reach};
use iprob::{Error, Filtration, Information, Quantity, Result, Space};
use rand::{distr::Open01, Rng};
use rand_chacha::ChaCha8Rng;
use std::collections::HashSet;

/// All partitions of a space: all coarsenings of the one that has every point apart.
pub fn partitions<'a>(space: &'a Space, budget: &Budget) -> Found<'a> {
    let all = coarsenings(&Information::everything(space), budget);
    Found { reach: Reach::new(all.reach.kind, &format!("all partitions of {}", space.name())), ..all }
}

/// All partitions that join whole blocks of `fine`, in the order of [`crate::family`]: the block
/// numbers go up as a word in a dictionary does.
///
/// It lists the partitions of the blocks. Each one is written for the points, as
/// `Quotient::lift` does, so that the budget is about what is kept in the end. It stops before a
/// partition that would go over the budget.
pub fn coarsenings<'a>(fine: &Information<'a>, budget: &Budget) -> Found<'a> {
    let (space, block) = (fine.space(), fine.group());
    let n = space.size();
    let (mut ids, mut out, mut steps) = (vec![0; fine.groups()], vec![], 0u64);
    let kind = loop {
        steps += n as u64;
        if out.len() >= budget.partitions {
            break Kind::Stopped(Limit::Partitions);
        }
        if steps > budget.steps {
            break Kind::Stopped(Limit::Steps);
        }
        if (out.len() + 1) * bytes(n) > budget.bytes {
            break Kind::Stopped(Limit::Bytes);
        }
        out.push(Information::by(space, |i| ids[block[i]]));
        // A number can be at most one more than all before it. Raise the last one that can go up.
        let mut top = 0;
        let mut last = None;
        for (i, &id) in ids.iter().enumerate().skip(1) {
            if id <= top {
                last = Some(i);
            }
            top = top.max(id);
        }
        let Some(last) = last else { break Kind::Exhaustive };
        ids[last] += 1;
        ids[last + 1..].fill(0);
    };
    Found { partitions: out, reach: Reach::new(kind, "all coarsenings of the given partition") }
}

/// What it takes to keep a partition of so many points.
fn bytes(points: usize) -> usize {
    size_of::<Information>() + points * size_of::<usize>()
}

/// What came of holding a family against a partition that has to be kept.
pub struct Supplied<'a> {
    /// The same family with mass only on what is allowed. Its numbers stay the same.
    pub family: Family<'a>,
    /// Each partition that was refused, with two points that it tears apart.
    pub refused: Vec<(usize, [usize; 2])>,
}

/// Keep only the partitions that join whole blocks of `fine`. An error if none of them has mass.
/// This is `reweighed` by an event. But the best of what is left is not the best of the family, so
/// the reach has to say what was asked.
pub fn supplied<'a>(family: &Family<'a>, fine: &Information) -> Result<Supplied<'a>> {
    let torn = family.partitions().iter().map(|p| separated(fine, p)).collect::<Result<Vec<_>>>()?;
    let kept = family.reweighed(&Quantity::event(family.hypotheses(), |k| torn[k].is_none()))?;
    let reach = Reach::new(family.reach().kind, &format!("{} that keep each given block whole", family.reach().domain));
    // They are different and in order already, so each one gets the number it had.
    let found = Found { partitions: kept.partitions().to_vec(), reach };
    let (family, _) = Family::on_partitions(&family.hypotheses().name(), found, kept.masses())?;
    Ok(Supplied { family, refused: torn.into_iter().enumerate().filter_map(|(k, pair)| Some((k, pair?))).collect() })
}

/// One way to join more and more. The first step is the finest, and each step tells at least as
/// much as the next one. This is a `Filtration` read backwards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct History<'a> {
    pub steps: Vec<Information<'a>>,
    /// Which stream of the random numbers of the case it was made with. `None` for one that was
    /// given, such as the greedy one.
    pub stream: Option<u64>,
}

/// Two blocks of the first step that could be joined, and how good that is. Larger is better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Join {
    pub blocks: [usize; 2],
    pub score: f64,
}

/// How other histories are proposed: each one takes the joins in the order of their scores, after
/// adding Gumbel noise times `noise` to each. History `t` uses stream `t + 1` of `random`, from its
/// start. So it is the same however many others there are, and whatever was drawn before.
pub struct Proposals<'r> {
    pub random: &'r ChaCha8Rng,
    pub histories: usize,
    pub noise: f64,
}

#[derive(Debug)]
pub struct Histories<'a> {
    /// The greedy one first. Two histories need not be nested in each other.
    pub all: Vec<History<'a>>,
    /// Partitions that were made, before equal ones were found. Those of the greedy one count too.
    pub proposed: u64,
    pub reach: Reach,
}

/// The greedy history and others that start at the same partition. Every history can stop at every
/// step, so an early greedy join can be left out by taking the step of another history.
///
/// Each history goes on until no join is left, and has a step for each one that joined something.
/// The order in which the joins are given does not matter.
///
/// The budget is for all of them together, and the search stops before the step that would go over
/// it. The last history can then be a short one. A budget that is too small for the greedy history
/// is refused. What counts as work: the two blocks of each join for each history, all blocks when
/// two are joined, and each partition once to write it and once to look for an equal one.
pub fn compete<'a>(greedy: &History<'a>, joins: &[Join], proposals: &Proposals, budget: &Budget) -> Result<Histories<'a>> {
    let space = nested(greedy)?;
    let start = &greedy.steps[0];
    if !(proposals.noise.is_finite() && proposals.noise >= 0.0) {
        return Err(malformed("the noise is a number that is not negative".into()));
    }
    let mut joins = joins.to_vec();
    for join in &mut joins {
        join.blocks.sort_unstable();
        if join.blocks[1] >= start.groups() || !join.score.is_finite() {
            return Err(malformed(format!("{join:?} is not about two of {} blocks, or has no finite score", start.groups())));
        }
    }
    joins.sort_by(|a, b| a.blocks.cmp(&b.blocks).then(a.score.total_cmp(&b.score)));

    let mut kept = Kept { budget, seen: HashSet::new(), steps: 0, bytes: 0 };
    for step in &greedy.steps {
        if let Some(limit) = kept.over(step, 0) {
            return Err(malformed(format!("the budget is too small for the greedy history: {limit:?}")));
        }
    }
    let (mut all, mut kind) = (vec![greedy.clone()], Kind::Sampled);
    'histories: for t in 0..proposals.histories {
        let mut random = proposals.random.clone();
        random.set_stream(t as u64 + 1);
        random.set_word_pos(0);
        let mut order: Vec<(f64, [usize; 2])> =
            joins.iter().map(|j| (j.score - proposals.noise * (-random.sample::<f64, _>(Open01).ln()).ln(), j.blocks)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        // Where each block of the first step is now.
        let mut now: Vec<usize> = (0..start.groups()).collect();
        let mut history = History { steps: vec![], stream: Some(t as u64 + 1) };
        let mut work = 2 * order.len();
        for join in std::iter::once(None).chain(order.into_iter().map(|(_, blocks)| Some(blocks))) {
            if let Some([a, b]) = join {
                let (to, from) = (now[a], now[b]);
                if to == from {
                    continue;
                }
                now.iter_mut().filter(|k| **k == from).for_each(|k| *k = to);
                work = now.len();
            }
            let step = Information::by(space, |i| now[start.group()[i]]);
            if let Some(limit) = kept.over(&step, work) {
                kind = Kind::Stopped(limit);
                if !history.steps.is_empty() {
                    all.push(history);
                }
                break 'histories;
            }
            history.steps.push(step);
        }
        all.push(history);
    }
    let proposed = all.iter().map(|h| h.steps.len() as u64).sum();
    Ok(Histories { all, proposed, reach: Reach::new(kind, "all coarsenings of the first step of the greedy history") })
}

/// What [`compete`] has used so far.
struct Kept<'b> {
    budget: &'b Budget,
    seen: HashSet<Vec<usize>>,
    steps: u64,
    bytes: usize,
}

impl Kept<'_> {
    /// Keep one more partition that took so much work, or say which limit it would go over.
    fn over(&mut self, one: &Information, work: usize) -> Option<Limit> {
        let n = one.group().len();
        let new = !self.seen.contains(one.group());
        // a new one is kept in its history and in `seen`
        let (steps, bytes) = (self.steps + (work + 2 * n) as u64, self.bytes + bytes(n) * (1 + usize::from(new)));
        if self.seen.len() + usize::from(new) > self.budget.partitions {
            return Some(Limit::Partitions);
        }
        if steps > self.budget.steps {
            return Some(Limit::Steps);
        }
        if bytes > self.budget.bytes {
            return Some(Limit::Bytes);
        }
        (self.steps, self.bytes) = (steps, bytes);
        if new {
            self.seen.insert(one.group().to_vec());
        }
        None
    }
}

/// All steps of all histories, for `Family::on_histories`, or without repeats for a law on
/// different partitions. Refuses a history that is not nested or is about another space. The steps
/// of the greedy history come first.
pub fn ends<'a>(histories: &Histories<'a>) -> Result<Found<'a>> {
    let mut partitions: Vec<Information> = vec![];
    for history in &histories.all {
        let space = nested(history)?;
        if partitions.first().is_some_and(|first| first.space() != space) {
            return Err(malformed("the histories are not about one space".into()));
        }
        partitions.extend_from_slice(&history.steps);
    }
    Ok(Found { partitions, reach: histories.reach.clone() })
}

/// The space of a history, if all of it is about that and each step only joins blocks of the one
/// before. `Filtration` goes from coarse to fine and knows no names.
fn nested<'a>(history: &History<'a>) -> Result<&'a Space> {
    let steps = &history.steps;
    let Some(space) = steps.first().map(Information::space) else { return Err(malformed("a history has at least one step".into())) };
    if let Some(k) = steps.iter().position(|s| !std::ptr::eq(s.space(), space) && s.space() != space) {
        return Err(malformed(format!("step {k} of a history is about another space")));
    }
    if Filtration::new(&steps.iter().rev().map(|s| s.atoms().atoms().to_vec()).collect::<Vec<_>>())?.increasing() {
        return Ok(space);
    }
    for (k, two) in steps.windows(2).enumerate() {
        if let Some([a, b]) = separated(&two[0], &two[1])? {
            return Err(malformed(format!("step {} of a history has {} and {} apart, which were joined before", k + 1, space.label(a), space.label(b))));
        }
    }
    unreachable!("some step is not nested")
}

/// A join of the greedy history that the chosen partition does not have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undone {
    /// The first step where the two points are together.
    pub step: usize,
    /// The first points of the two parts that were joined and are apart now.
    pub points: [usize; 2],
}

/// Which joins of a history the chosen partition takes back, one for each join and in its order.
/// Give only the steps up to where the greedy history stopped, as the later ones were not taken.
///
/// A join of two parts is taken back if the chosen partition has no point of the one together
/// with a point of the other. If some are together, the join is there, though a part may be torn
/// by a join that was taken back before. So nothing is taken back exactly if the chosen partition
/// is a coarsening of the last step.
pub fn undone(greedy: &History, chosen: &Information) -> Result<Vec<Undone>> {
    let space = nested(greedy)?;
    if let Some([a, b]) = separated(&greedy.steps[0], chosen)? {
        return Err(malformed(format!("{} and {} are together before the first join, so no join is about them", space.label(a), space.label(b))));
    }
    let mut out = vec![];
    for (k, two) in greedy.steps.windows(2).enumerate() {
        // The parts of a new block that the chosen partition still connects.
        let parts = two[0].shared(&two[1].with(chosen)?)?;
        let (mut whole, mut part) = (vec![None; two[1].groups()], vec![false; parts.groups()]);
        for (i, (&w, &p)) in two[1].group().iter().zip(parts.group()).enumerate() {
            let first = *whole[w].get_or_insert(i);
            if !std::mem::replace(&mut part[p], true) && first != i {
                out.push(Undone { step: k + 1, points: [first, i] });
            }
        }
    }
    Ok(out)
}

fn malformed(why: String) -> Error {
    Error::Malformed(why)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::Case;
    use iprob::rat_int;
    use iprob_symmetry::Partition;

    const ALL: Budget = Budget { partitions: 100_000, steps: 10_000_000, bytes: 100 << 20 };

    #[test]
    fn all_partitions_come_once_and_in_order() {
        for (n, count) in [(1, 1), (2, 2), (3, 5), (4, 15), (5, 52), (6, 203), (7, 877)] {
            let space = Space::numbered("p", n).unwrap();
            let found = partitions(&space, &ALL);
            assert_eq!((found.partitions.len(), found.reach.kind), (count, Kind::Exhaustive));
            assert!(found.partitions.windows(2).all(|w| w[0].group() < w[1].group()));
            assert_eq!(found.partitions[0], Information::nothing(&space));
            assert_eq!(found.partitions[count - 1], Information::everything(&space));
        }
    }

    #[test]
    fn it_stops_before_a_limit_and_says_so() {
        let space = Space::numbered("p", 6).unwrap();
        let each = size_of::<Information>() + 6 * size_of::<usize>();
        for (budget, limit) in [
            (Budget { partitions: 10, ..ALL }, Limit::Partitions),
            (Budget { steps: 65, ..ALL }, Limit::Steps),
            (Budget { bytes: 10 * each + 1, ..ALL }, Limit::Bytes),
        ] {
            let found = partitions(&space, &budget);
            assert_eq!(found.partitions.len(), 10);
            assert_eq!(found.reach.kind, Kind::Stopped(limit));
        }
        // the budget for all of them is enough, and one less is not
        let exact = Budget { partitions: 203, steps: 6 * 203, bytes: each * 203 };
        assert_eq!(partitions(&space, &exact).reach.kind, Kind::Exhaustive);
        assert_ne!(partitions(&space, &Budget { partitions: 202, ..exact }).reach.kind, Kind::Exhaustive);
    }

    /// Both ways for every partition of five points. The budget counts what is written for the
    /// points, though only the blocks are listed.
    #[test]
    fn coarsenings_are_what_a_filter_leaves() {
        let space = Space::numbered("p", 5).unwrap();
        let all = partitions(&space, &ALL).partitions;
        for fine in &all {
            let found = coarsenings(fine, &ALL);
            assert_eq!(found.partitions, all.iter().filter(|p| fine.tells(p).unwrap()).cloned().collect::<Vec<_>>());
            assert_eq!(found.reach.kind, Kind::Exhaustive);
            let count = found.partitions.len();
            let exact = Budget { partitions: count, steps: 5 * count as u64, bytes: bytes(5) * count };
            assert_eq!(coarsenings(fine, &exact).partitions, found.partitions);
            for (less, limit) in [
                (Budget { partitions: count - 1, ..exact.clone() }, Limit::Partitions),
                (Budget { steps: exact.steps - 1, ..exact.clone() }, Limit::Steps),
                (Budget { bytes: exact.bytes - 1, ..exact.clone() }, Limit::Bytes),
            ] {
                let found = coarsenings(fine, &less);
                assert_eq!((found.partitions.len(), found.reach.kind), (count - 1, Kind::Stopped(limit)));
            }
        }
    }

    fn by<'a>(space: &'a Space, ids: &[usize]) -> Information<'a> {
        Information::by(space, |i| ids[i])
    }

    #[test]
    fn a_supplied_family_keeps_its_numbers_and_only_what_is_allowed() {
        let space = Space::numbered("p", 4).unwrap();
        let all = partitions(&space, &ALL);
        let masses: Vec<_> = (0..15).map(|k| rat_int(k % 4)).collect();
        let (family, _) = Family::on_partitions("h", all.clone(), &masses).unwrap();
        for fine in &all.partitions {
            let torn = |k: usize| !fine.tells(&all.partitions[k]).unwrap();
            let left: Vec<_> = (0..15).map(|k| if torn(k) { rat_int(0) } else { masses[k].clone() }).collect();
            let got = supplied(&family, fine);
            if left.iter().all(|m| *m == rat_int(0)) {
                assert!(got.is_err());
                continue;
            }
            let got = got.unwrap();
            assert_eq!((got.family.masses(), got.family.partitions()), (&left[..], family.partitions()));
            // what was asked about the family can still be asked
            assert_eq!(got.family.hypotheses(), family.hypotheses());
            assert_eq!(got.refused.iter().map(|r| r.0).collect::<Vec<_>>(), (0..15).filter(|&k| torn(k)).collect::<Vec<_>>());
            for (k, [a, b]) in got.refused {
                assert!(fine.group()[a] == fine.group()[b] && all.partitions[k].group()[a] != all.partitions[k].group()[b]);
            }
            assert_eq!(got.family.reach().best(), "the best of all partitions of p that keep each given block whole");
        }
        // only the one with all together is allowed, and it has mass 0
        assert!(supplied(&family, &all.partitions[0]).is_err());
        assert!(supplied(&family, &Information::nothing(&Space::numbered("q", 4).unwrap())).is_err());
    }

    fn random(id: &str) -> ChaCha8Rng {
        Case::read(id).unwrap().random().unwrap()
    }

    fn joins(g: &mut ChaCha8Rng, blocks: usize) -> Vec<Join> {
        (0..blocks).flat_map(|b| (0..b).map(move |a| [a, b])).map(|blocks| Join { blocks, score: g.random_range(-3.0..3.0) }).collect()
    }

    /// Nine points in six blocks, and a greedy history of its own that joins them in order.
    fn start(space: &Space) -> History<'_> {
        let block = [0, 0, 1, 2, 2, 3, 4, 5, 5];
        History { steps: (0..4).map(|k| Information::by(space, |i| block[i].max(k))).collect(), stream: None }
    }

    #[test]
    fn histories_are_joined_in_the_order_of_their_scores() {
        let space = Space::numbered("p", 9).unwrap();
        let (greedy, g) = (start(&space), &mut random("cost/pair/n6/s900"));
        let joins = joins(g, 6);
        let run = |histories, noise| compete(&greedy, &joins, &Proposals { random: g, histories, noise }, &ALL).unwrap();
        // without noise it is the same as to join the best ones, for every number of them
        let found = run(2, 0.0);
        let mut order = joins.clone();
        order.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut want: Vec<Information> = (0..=order.len())
            .map(|k| Partition::joining(6, order[..k].iter().map(|j| (j.blocks[0], j.blocks[1]))).unwrap())
            .map(|p| Information::by(&space, |i| p.ids()[greedy.steps[0].group()[i]]))
            .collect();
        want.dedup();
        assert_eq!(found.all[0], greedy);
        assert_eq!((&found.all[1].steps, &found.all[2].steps), (&want, &want));
        assert_eq!((found.proposed, found.reach.kind), (4 + 6 + 6, Kind::Sampled));

        // with noise they differ, and each is the same however many there are
        let found = run(30, 0.8);
        assert_eq!(found.all.iter().map(|h| h.stream).collect::<Vec<_>>(), std::iter::once(None).chain((1..=30).map(Some)).collect::<Vec<_>>());
        assert_eq!(run(7, 0.8).all, found.all[..8]);
        let different: HashSet<_> = found.all.iter().map(|h| h.steps.iter().map(|s| s.group().to_vec()).collect::<Vec<_>>()).collect();
        assert!(different.len() > 20, "{}", different.len());
        // whatever was drawn before, and in whatever order the joins are given
        let mut later = g.clone();
        let _: [u64; 5] = later.random();
        let turned: Vec<Join> = joins.iter().rev().map(|j| Join { blocks: [j.blocks[1], j.blocks[0]], ..*j }).collect();
        let again = compete(&greedy, &turned, &Proposals { random: &later, histories: 30, noise: 0.8 }, &ALL).unwrap();
        assert_eq!(again.all, found.all);

        // every step can be the last one, and those of the greedy history come first
        let all = ends(&found).unwrap();
        assert_eq!((all.partitions.len() as u64, &all.partitions[..4]), (found.proposed, &greedy.steps[..]));
        assert!(all.partitions.iter().all(|p| greedy.steps[0].tells(p).unwrap()));
        assert!(all.reach.best().contains("there may be better ones"));
        assert_eq!(run(0, 0.8).all, std::slice::from_ref(&greedy));
    }

    #[test]
    fn joins_that_make_no_sense_are_refused() {
        let space = Space::numbered("p", 9).unwrap();
        let (greedy, g) = (start(&space), &mut random("cost/pair/n6/s900"));
        let run = |blocks, score, noise| compete(&greedy, &[Join { blocks, score }], &Proposals { random: g, histories: 1, noise }, &ALL);
        assert_eq!(run([5, 0], 1.0, 0.8).unwrap().all[1].steps.len(), 2);
        assert_eq!(run([2, 2], 1.0, 0.8).unwrap().all[1].steps.len(), 1);
        assert!(run([0, 6], 1.0, 0.8).is_err());
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(run([0, 1], bad, 0.8).is_err() && run([0, 1], 1.0, bad).is_err());
        }
        assert!(run([0, 1], 1.0, -0.1).is_err());
    }

    /// A smaller budget gives the beginning of what a larger one gives, and never goes over.
    #[test]
    fn competing_histories_stop_before_a_limit() {
        let space = Space::numbered("p", 9).unwrap();
        let (greedy, g) = (start(&space), &mut random("cost/pair/n6/s901"));
        let joins = joins(g, 6);
        let run = |budget: &Budget| compete(&greedy, &joins, &Proposals { random: g, histories: 20, noise: 2.0 }, budget);
        let flat = |found: &Histories| ends(found).unwrap().partitions.iter().map(|p| p.group().to_vec()).collect::<Vec<_>>();
        let whole = flat(&run(&ALL).unwrap());
        // what the first `k` steps use, counted again
        let used = |k: usize| {
            let different = whole[..k].iter().collect::<HashSet<_>>().len();
            let (firsts, others) = (4..k).partition::<Vec<_>, _>(|&i| (i - 4) % 6 == 0);
            (different, 18 * k + 2 * 15 * firsts.len() + 6 * others.len(), bytes(9) * (k + different))
        };
        let last = used(whole.len());
        assert_eq!(run(&Budget { partitions: last.0, steps: last.1 as u64, bytes: last.2 }).unwrap().reach.kind, Kind::Sampled);
        for limit in [Limit::Partitions, Limit::Steps, Limit::Bytes] {
            let of = |u: (usize, usize, usize)| match limit { Limit::Partitions => u.0, Limit::Steps => u.1, Limit::Bytes => u.2 };
            for most in (0..of(last)).step_by(if limit == Limit::Partitions { 1 } else { 37 }) {
                let budget = match limit {
                    Limit::Partitions => Budget { partitions: most, ..ALL },
                    Limit::Steps => Budget { steps: most as u64, ..ALL },
                    Limit::Bytes => Budget { bytes: most, ..ALL },
                };
                let k = (0..=whole.len()).take_while(|&k| of(used(k)) <= most).last().unwrap();
                match run(&budget) {
                    Err(why) => assert!(k < 4 && why.to_string().contains("too small for the greedy history")),
                    Ok(found) => {
                        assert_eq!((flat(&found), found.reach.kind), (whole[..k].to_vec(), Kind::Stopped(limit)));
                        assert_eq!(found.all[0], greedy);
                    }
                }
            }
        }
    }

    #[test]
    fn a_history_has_to_be_nested_and_about_one_space() {
        let (p, q) = (Space::numbered("p", 4).unwrap(), Space::numbered("q", 4).unwrap());
        let found = |steps: Vec<Information<'_>>| -> std::result::Result<usize, String> {
            let all = vec![History { steps, stream: None }];
            ends(&Histories { all, proposed: 0, reach: Reach::new(Kind::Sampled, "a few") }).map(|f| f.partitions.len()).map_err(|why| why.to_string())
        };
        let good = [by(&p, &[0, 1, 2, 3]), by(&p, &[0, 0, 1, 2]), by(&p, &[0, 0, 0, 1])];
        assert_eq!(found(good.to_vec()), Ok(3));
        assert!(found(good.iter().rev().cloned().collect()).unwrap_err().contains("step 1 of a history has 0 and 2 apart"));
        assert!(found(vec![good[1].clone(), by(&p, &[0, 1, 1, 2])]).unwrap_err().contains("step 1 of a history has 0 and 1 apart"));
        assert!(found(vec![good[0].clone(), by(&q, &[0, 0, 1, 2])]).unwrap_err().contains("another space"));
        assert!(found(vec![]).is_err());
        let one = |step| History { steps: vec![step], stream: None };
        let two = Histories { all: vec![one(good[0].clone()), one(Information::nothing(&q))], proposed: 2, reach: Reach::new(Kind::Sampled, "a few") };
        assert!(ends(&two).unwrap_err().to_string().contains("one space"));
        // branches that go apart are two histories, and both are kept
        let two = Histories { all: vec![one(good[1].clone()), one(by(&p, &[0, 1, 1, 2]))], proposed: 2, reach: Reach::new(Kind::Sampled, "a few") };
        assert_eq!(ends(&two).unwrap().partitions.len(), 2);
    }

    /// Every history of four points that joins two blocks at a time, and every partition.
    #[test]
    fn joins_that_are_taken_back() {
        let space = Space::numbered("p", 4).unwrap();
        let all = partitions(&space, &ALL).partitions;
        let mut histories = vec![vec![Information::everything(&space)]];
        for _ in 0..3 {
            let next = |h: &Vec<Information<'_>>| all.iter().filter(|p| p.groups() + 1 == h.last().unwrap().groups() && h.last().unwrap().tells(p).unwrap()).map(|p| p.group().to_vec()).collect::<Vec<_>>();
            histories = histories.iter().flat_map(|h| next(h).into_iter().map(|p| [h.clone(), vec![by(&space, &p)]].concat())).collect();
        }
        assert_eq!(histories.len(), 6 * 3);
        let together = |p: &Information, [a, b]: [usize; 2]| p.group()[a] == p.group()[b];
        for steps in histories.iter().flat_map(|h| (1..=4).map(|k| h[..k].to_vec())) {
            let greedy = History { steps, stream: None };
            for chosen in &all {
                let got = undone(&greedy, chosen).unwrap();
                // what the words mean: no pair of the two parts is together
                let mut want = vec![];
                for (k, two) in greedy.steps.windows(2).enumerate() {
                    let pairs: Vec<_> = (0..4).flat_map(|b| (0..b).map(move |a| [a, b])).filter(|&p| together(&two[1], p) && !together(&two[0], p)).collect();
                    if pairs.iter().all(|&p| !together(chosen, p)) {
                        want.push((k + 1, pairs));
                    }
                }
                assert_eq!(got.iter().map(|u| u.step).collect::<Vec<_>>(), want.iter().map(|w| w.0).collect::<Vec<_>>());
                assert!(got.iter().zip(&want).all(|(u, (_, pairs))| pairs.contains(&u.points)));
                // none exactly for a coarsening, and at least one for each piece that is torn off
                let last = greedy.steps.last().unwrap();
                assert_eq!(got.is_empty(), last.tells(chosen).unwrap());
                assert!(got.len() >= last.with(chosen).unwrap().groups() - last.groups());
            }
        }
        // one step can join more than two blocks: here 0 | 1 | 2 | 3 at once
        let once = History { steps: vec![Information::everything(&space), Information::nothing(&space)], stream: None };
        let back = |ids: &[usize]| undone(&once, &by(&space, ids)).unwrap().into_iter().map(|u| u.points).collect::<Vec<_>>();
        assert_eq!((back(&[0, 1, 0, 2]), back(&[0, 0, 0, 0])), (vec![[0, 1], [0, 3]], vec![]));
        // what was together from the start is not a join
        let later = History { steps: vec![by(&space, &[0, 0, 1, 2]), Information::nothing(&space)], stream: None };
        assert!(undone(&later, &by(&space, &[0, 1, 1, 1])).unwrap_err().to_string().contains("0 and 1 are together before the first join"));
        assert!(undone(&later, &Information::nothing(&Space::numbered("q", 4).unwrap())).is_err());
    }

    /// Four blocks, and the best join is a wrong one. No partition that keeps it is right, so only
    /// a history that leaves it out can get there.
    #[test]
    fn an_early_join_can_be_left_out_by_another_history() {
        let space = Space::numbered("p", 4).unwrap();
        let joins = [([1, 2], 1.0), ([0, 1], 0.9), ([2, 3], 0.9), ([0, 3], -9.0)].map(|(blocks, score)| Join { blocks, score });
        let greedy = History { steps: [[0, 1, 2, 3], [0, 1, 1, 2], [0, 0, 0, 1]].iter().map(|ids| by(&space, ids)).collect(), stream: None };
        let right = by(&space, &[0, 0, 1, 1]);
        assert!(!coarsenings(&greedy.steps[1], &ALL).partitions.contains(&right));
        let g = random("cost/pair/n6/s900");
        let found = compete(&greedy, &joins, &Proposals { random: &g, histories: 20, noise: 1.0 }, &ALL).unwrap();
        assert!(ends(&found).unwrap().partitions.contains(&right));
        assert_eq!(undone(&greedy, &right).unwrap(), [Undone { step: 1, points: [1, 2] }]);
        assert_eq!(undone(&greedy, &by(&space, &[0, 1, 1, 1])).unwrap(), [Undone { step: 2, points: [0, 1] }]);
    }
}
