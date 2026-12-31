//! Split blocks until a step that is repeated cannot tell the points of a block apart any more.
//!
//! **Who tells two points apart.** Each round is kept, so for any two points there is a first map in which they are apart.
//! In the first one it is what was asked, or what somebody proposed. In a later one it is the step, and for that
//! [`crate::local::reduce`] with the map before it gives two points, a block and both chances.
//!
//! **Blocks that somebody proposes** need no function of their own:
//!
//! - Too coarse: start from [`both`] what is proposed and what is asked. The result is right, and splits only where the
//!   question or the step needs it.
//! - Too fine: points that are apart at the start stay apart, though they may be alike. The result is right and has more
//!   blocks than needed. A fresh start from what is asked finds the coarsest. It can be made on the smaller step that the
//!   proposal has led to, instead of the one that was given: the coarsest blocks of the blocks, put after the first map
//!   with `quotient::compose`, are the coarsest blocks of the points.
//!
//! So one more call says if a proposal was the best one, and that call reads only the smaller table.
//!
//! **No index.** Every round reads the whole step again. `splitting_with_an_index` in the tests is the other way: it looks
//! only at what leads into a block that was split. It finds the same blocks, and `how_long_scans_take` compares the times. For
//! four hidden blocks among 64 points, where every row is full, two rounds took 3.3 ms and 2.0 ms with an index. An index is far
//! better where one point is split off in each of many rounds: 5.4 ms and 0.13 ms for a line of 64 points. In chains of
//! 32 and 64 states the whole search took 1 to 4 ms, and carrying out the plan as given 40 to 440 ms, so it is left out.

use crate::local::both;
use crate::plan::Outcome;
use iprob_symmetry::Partition;

/// Start from the maps `start`, one for each wire of the state. `back` says what a step needs of
/// its inputs if its outputs have to tell the given maps apart. Every split keeps the old block as well as
/// the new difference, so blocks only ever get smaller. Gives the maps of every round. The last ones are
/// stable: the coarsest maps, one for each wire, that are at least as fine as `start` and that a step keeps.
///
/// This is about any number of steps. For a fixed number a coarser map can do. If `start` already
/// tells points apart that are alike, they stay apart: then start again from what is asked.
pub fn stable(start: Vec<Partition>, mut back: impl FnMut(&[Partition]) -> Outcome<Vec<Partition>>) -> Outcome<Vec<Vec<Partition>>> {
    let mut rounds = vec![start];
    loop {
        let now = rounds.last().expect("it has a start");
        let next: Vec<Partition> = now.iter().zip(back(now)?).map(|(old, new)| both(old, &new)).collect();
        if next == *now {
            return Ok(rounds);
        }
        rounds.push(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::{is_everything, needs, reduce, tests::partitions, totals};
    use crate::work::{Caps, Work};
    use iprob::{rat_zero, Arrow, Rational, Space};
    use iprob_symmetry::quotient::{compose, factor, lump, Factored};
    use rand::{seq::SliceRandom, Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::collections::BTreeMap;
    use std::time::Instant;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    fn arrow(rows: &[Vec<Rational>]) -> Arrow {
        let state = Space::numbered("s", rows.len()).unwrap();
        Arrow::new(&state, &state, rows).unwrap()
    }

    /// All rounds for one wire and one table.
    fn rounds(step: &Arrow, start: &Partition, work: &mut Work) -> Vec<Partition> {
        let back = |now: &[Partition]| needs(&totals(step, &[&now[0]], work)?, &[step.source().size()], work);
        stable(vec![start.clone()], back).unwrap().into_iter().map(|mut maps| maps.remove(0)).collect()
    }

    fn last(step: &Arrow, start: &Partition) -> Partition {
        rounds(step, start, &mut Work::new(Caps::default())).pop().unwrap()
    }

    /// Every step from one round to the next has two points of one old block that a step tells apart,
    /// and they are apart afterwards.
    fn every_split_has_a_reason(step: &Arrow, rounds: &[Partition]) {
        let mut work = Work::new(Caps::default());
        for pair in rounds.windows(2) {
            let why = reduce(step, &[&pair[0]], &[&pair[0]], &mut work).unwrap().unwrap_err();
            let [x, y] = why.points;
            assert!(pair[0].ids()[x] == pair[0].ids()[y] && pair[1].ids()[x] != pair[1].ids()[y] && why.chances[0] != why.chances[1]);
            assert!(pair[1].refines(&pair[0]).unwrap());
        }
        let end = rounds.last().unwrap();
        assert!(reduce(step, &[end], &[end], &mut work).unwrap().is_ok());
    }

    /// The coarsest of all partitions that are at least as fine as `start` and that a step keeps, by trying all of them.
    fn by_trying(step: &Arrow, start: &Partition) -> Partition {
        let good: Vec<Partition> = partitions(start.points()).into_iter().filter(|p| p.refines(start).unwrap() && matches!(lump(step.kernel().rows(), p).unwrap(), Factored::Exact(_))).collect();
        let best = good.iter().min_by_key(|p| p.blocks()).unwrap().clone();
        assert!(good.iter().all(|p| p.refines(&best).unwrap()), "there is one that all others refine");
        best
    }

    /// A chain over hidden blocks of these sizes. Within a block the rows differ in how a total is spread over the points
    /// of a block, and never in the totals. The points are in any order. Gives the step and the hidden block of each point.
    fn disguised(g: &mut ChaCha8Rng, sizes: &[usize]) -> (Vec<Vec<Rational>>, Vec<usize>) {
        let mut hidden: Vec<usize> = sizes.iter().enumerate().flat_map(|(b, &n)| vec![b; n]).collect();
        hidden.shuffle(g);
        let between: Vec<Vec<i64>> = sizes.iter().map(|_| sizes.iter().map(|_| g.random_range(0..6)).collect()).collect();
        let row = |x: usize, g: &mut ChaCha8Rng| {
            let totals = &between[hidden[x]];
            let all = totals.iter().sum::<i64>() + 1;
            let mut row = vec![rat_zero(); hidden.len()];
            for (b, &total) in totals.iter().enumerate() {
                // one more for the first block, so that no row is empty
                let total = r(total + i64::from(b == 0), all);
                let to: Vec<usize> = (0..hidden.len()).filter(|&y| hidden[y] == b).collect();
                let weights: Vec<i64> = to.iter().map(|_| g.random_range(1..5)).collect();
                to.iter().zip(&weights).for_each(|(&y, &w)| row[y] = &total * r(w, weights.iter().sum()));
            }
            row
        };
        let rows = (0..hidden.len()).map(|x| row(x, g)).collect();
        (rows, hidden)
    }

    /// Blocks of unequal size behind shuffled labels: what is found is what trying all partitions gives, and all rows
    /// really differ. Every other question asks for less than the hidden blocks.
    #[test]
    fn hidden_blocks_are_found_behind_shuffled_labels() {
        let mut g = ChaCha8Rng::seed_from_u64(900);
        let mut seen = BTreeMap::new();
        for round in 0..60 {
            let sizes = [vec![1, 2, 3], vec![4, 2], vec![1, 5], vec![2, 1, 1, 2]][round % 4].clone();
            let (rows, hidden) = disguised(&mut g, &sizes);
            let step = arrow(&rows);
            let asked = Partition::by(6, |x| if round % 8 < 4 { hidden[x] } else { hidden[x].min(1) });
            let found = rounds(&step, &asked, &mut Work::new(Caps::default()));
            every_split_has_a_reason(&step, &found);
            let end = found.last().unwrap();
            assert_eq!(*end, by_trying(&step, &asked), "round {round}");
            assert!(Partition::by(6, |x| hidden[x]).refines(end).unwrap());
            assert_eq!(*end, splitting_with_an_index(&rows, &asked));
            *seen.entry(end.blocks()).or_insert(0) += 1;
        }
        assert!(seen.len() >= 3 && !seen.contains_key(&6), "{seen:?}");
    }

    /// Any chain at all, so that most have no smaller one.
    #[test]
    fn any_step_against_trying_all_partitions() {
        let mut g = ChaCha8Rng::seed_from_u64(901);
        let mut kept = 0;
        for round in 0..300 {
            let points = 2 + round % 5;
            let few = 1 + round as i64 % 3;
            let row = |g: &mut ChaCha8Rng| {
                let mut row: Vec<i64> = (0..points).map(|_| g.random_range(0..=few)).collect();
                row[g.random_range(0..points)] += 1;
                let all = row.iter().sum();
                row.into_iter().map(|n| r(n, all)).collect::<Vec<_>>()
            };
            let rows: Vec<Vec<Rational>> = (0..points).map(|_| row(&mut g)).collect();
            let (step, asked) = (arrow(&rows), Partition::by(points, |x| x % 2));
            let found = rounds(&step, &asked, &mut Work::new(Caps::default()));
            every_split_has_a_reason(&step, &found);
            let end = found.last().unwrap();
            assert_eq!((end, end), (&by_trying(&step, &asked), &splitting_with_an_index(&rows, &asked)));
            kept += usize::from(!is_everything(end));
        }
        assert!(kept > 10, "{kept}");
    }

    /// Two rows with the same places above 0 are apart if the numbers differ, by as little as 1/1000003, and only
    /// if the difference leaves the block.
    #[test]
    fn small_differences_count() {
        let steps = |moved: &Rational, to: usize| {
            let mut rows = vec![vec![r(1, 4), r(1, 4), r(1, 4), r(1, 4)]; 4];
            rows[1][0] -= moved;
            rows[1][to] += moved;
            arrow(&rows)
        };
        let two = Partition::by(4, |x| x / 2);
        let tiny = r(1, 1_000_003);
        assert_eq!(last(&steps(&rat_zero(), 2), &two), two);
        // from 0 to 1, which are in one block
        assert_eq!(last(&steps(&tiny, 1), &two), two);
        // from 0 to 2: row 1 gets a block of its own
        let step = steps(&tiny, 2);
        assert!(step.at(1).iter().all(|p| *p > rat_zero()));
        let found = rounds(&step, &two, &mut Work::new(Caps::default()));
        every_split_has_a_reason(&step, &found);
        assert_eq!(found.last().unwrap(), &Partition::by(4, |x| [0, 1, 2, 2][x]));
        let why = reduce(&step, &[&two], &[&two], &mut Work::new(Caps::default())).unwrap().unwrap_err();
        assert_eq!((why.points, why.block, why.chances), ([0, 1], 0, [r(1, 2), r(1, 2) - tiny]));
        // equal zeros and other fractions
        let rows = [[1, 2, 0], [2, 1, 0], [0, 0, 3]].map(|row| row.map(|n| r(n, 3)).to_vec());
        assert_eq!(last(&arrow(&rows), &Partition::by(3, |x| x)).blocks(), 3);
        assert_eq!(last(&arrow(&rows), &Partition::by(3, |x| x / 2)).blocks(), 2);
    }

    /// A state that nothing leads to counts like any other, so the blocks are right for every start.
    #[test]
    fn a_state_that_is_never_reached_counts() {
        // 0 and 1 stay, 2 goes to 0 and 3 to 1. Nothing goes to 2 or 3
        let rows = [[1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]].map(|row| row.map(|n| r(n, 1)).to_vec());
        assert_eq!(last(&arrow(&rows), &Partition::by(4, |x| x == 1)).ids(), [0, 1, 0, 2]);
    }

    /// The four states of the brief and {a}: who tells which points apart, for a good proposal, one that is too coarse and
    /// one that is too fine.
    #[test]
    fn proposals_are_repaired_or_started_again() {
        let step = arrow(&[[2, 1, 1, 0], [0, 3, 0, 1], [1, 0, 2, 1], [0, 1, 0, 3]].map(|row| row.map(|n| r(n, 4)).to_vec()));
        let mut work = Work::new(Caps::default());
        let asked = Partition::by(4, |x| x != 0);
        let best = last(&step, &asked);
        assert_eq!(best.ids(), [0, 1, 2, 1]);
        // from the start, or in the round that has this number
        let apart = |rounds: &[Partition], x: usize, y: usize| rounds.iter().position(|m| m.ids()[x] != m.ids()[y]);
        let fresh = rounds(&step, &asked, &mut work);
        assert_eq!([(0, 1), (0, 3), (1, 2), (2, 3), (1, 3)].map(|(x, y)| apart(&fresh, x, y)), [Some(0), Some(0), Some(1), Some(1), None]);

        // ab | cd was right for {a, b}. With what is asked it becomes a | b | cd, and the step then splits cd, as only c leads to a
        let coarse = Partition::by(4, |x| x / 2);
        let repaired = rounds(&step, &both(&coarse, &asked), &mut work);
        every_split_has_a_reason(&step, &repaired);
        assert_eq!(repaired.iter().map(|m| m.ids().to_vec()).collect::<Vec<_>>(), [vec![0, 1, 2, 2], vec![0, 1, 2, 3]]);
        // it is right and has a block too many: the proposal told b and d apart, and nobody else does
        assert_eq!((apart(&repaired, 1, 3), apart(&fresh, 1, 3)), (Some(0), None));

        // so start again, on the blocks that are there. This reads the smaller step alone
        let again = |found: &Partition, work: &mut Work| {
            let small = arrow(&reduce(&step, &[found], &[found], work).unwrap().unwrap());
            let Factored::Exact(asked) = factor(&asked.ids().iter().map(|&b| vec![b]).collect::<Vec<_>>(), found).unwrap() else { panic!("it is as fine as what is asked") };
            let coarser = last(&small, &Partition::by(found.blocks(), |b| asked[b][0]));
            (compose(found, &coarser).unwrap(), is_everything(&coarser))
        };
        assert_eq!(again(repaired.last().unwrap(), &mut work), (best.clone(), false));
        // a proposal that is the best one stays, and the second look says so
        assert_eq!(rounds(&step, &best, &mut work), [best.clone()]);
        assert_eq!(again(&best, &mut work), (best, true));
    }

    /// For any proposal: the repaired one is right, and a second look at the smaller step gives the coarsest.
    #[test]
    fn a_second_look_at_the_smaller_step_is_a_fresh_start() {
        let mut g = ChaCha8Rng::seed_from_u64(902);
        let (mut finer, mut same) = (0, 0);
        for _ in 0..40 {
            let (rows, hidden) = disguised(&mut g, &[2, 1, 4, 3]);
            let step = arrow(&rows);
            let asked = Partition::by(10, |x| hidden[x] % 2);
            let proposed = Partition::by(10, |x| if g.random_range(0..4) == 0 { 10 + x } else { hidden[x] });
            let found = last(&step, &both(&proposed, &asked));
            let small = reduce(&step, &[&found], &[&found], &mut Work::new(Caps::default())).unwrap().unwrap();
            let first = |b: usize| found.ids().iter().position(|&i| i == b).unwrap();
            let coarser = last(&arrow(&small), &Partition::by(found.blocks(), |b| asked.ids()[first(b)]));
            let best = compose(&found, &coarser).unwrap();
            assert_eq!(best, last(&step, &asked));
            if best == found { same += 1 } else { finer += 1 }
        }
        assert!(finer > 10 && same > 0, "{finer} {same}");
    }

    /// For a fixed number of steps fewer blocks can do: with no step at all it is what was asked.
    #[test]
    fn a_fixed_number_of_steps_can_need_less() {
        // 0 goes to 1, 1 to 2, and 2 and 3 stay. Asked is 3, which only 3 has any chance of
        let rows = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]].map(|row| row.map(|n| r(n, 1)).to_vec());
        assert_eq!(last(&arrow(&rows), &Partition::by(4, |x| x / 3)).blocks(), 2);
        // asked is 2: 1 gets there in one step, and 0 in two
        let found = rounds(&arrow(&rows), &Partition::by(4, |x| x == 2), &mut Work::new(Caps::default()));
        assert_eq!(found.iter().map(Partition::blocks).collect::<Vec<_>>(), [2, 3, 4]);
    }

    /// Only what leads into a block that was split is looked at again, and of the new blocks the largest is left
    /// out, as its total is the old one less the others. The lists of what leads where are part of the work.
    fn splitting_with_an_index(rows: &[Vec<Rational>], start: &Partition) -> Partition {
        let n = rows.len();
        let mut into: Vec<Vec<(usize, &Rational)>> = vec![vec![]; n];
        for (x, row) in rows.iter().enumerate() {
            row.iter().enumerate().filter(|(_, p)| **p != rat_zero()).for_each(|(y, p)| into[y].push((x, p)));
        }
        let mut block = start.ids().to_vec();
        let mut members = start.members();
        let mut queue: Vec<Vec<usize>> = members.clone();
        while let Some(to) = queue.pop() {
            let mut total: BTreeMap<usize, Rational> = BTreeMap::new();
            for &y in &to {
                into[y].iter().for_each(|&(x, p)| *total.entry(x).or_insert_with(rat_zero) += p);
            }
            let touched: std::collections::BTreeSet<usize> = total.keys().map(|&x| block[x]).collect();
            for b in touched {
                let mut parts: BTreeMap<Option<&Rational>, Vec<usize>> = BTreeMap::new();
                members[b].iter().for_each(|&x| parts.entry(total.get(&x)).or_default().push(x));
                if parts.len() == 1 {
                    continue;
                }
                let mut parts: Vec<Vec<usize>> = parts.into_values().collect();
                parts.sort_by_key(Vec::len);
                members[b] = parts.pop().unwrap();
                // if the old block still waits it is looked at whole, which with all parts but one says the same
                for part in parts {
                    part.iter().for_each(|&x| block[x] = members.len());
                    queue.push(part.clone());
                    members.push(part);
                }
            }
        }
        Partition::by(n, |x| block[x])
    }

    /// Times for both ways, for `--nocapture`. Only that the blocks are equal is checked.
    #[test]
    fn how_long_scans_take() {
        let mut g = ChaCha8Rng::seed_from_u64(903);
        let line = |n: usize| {
            // a walk on a line: the end is asked for, and each round splits one more point off
            let row = |x: usize| (0..n).map(|y| if y == x || y == x + 1 || (x + 1 == n && y == 0) { r(1, 2) } else { rat_zero() }).collect();
            ((0..n).map(row).collect::<Vec<_>>(), Partition::by(n, |x| x + 1 == n))
        };
        let mut cases = vec![];
        for n in [8, 16, 32, 64] {
            let (rows, hidden) = disguised(&mut g, &[n / 2, n / 4, n / 8, n - n / 2 - n / 4 - n / 8]);
            cases.push(("blocks", rows, Partition::by(n, |x| hidden[x] == 0)));
            let (rows, asked) = line(n);
            cases.push(("line", rows, asked));
        }
        for (name, rows, asked) in cases {
            let step = arrow(&rows);
            let time = |f: &mut dyn FnMut() -> Partition| {
                let mut all: Vec<_> = (0..5).map(|_| (Instant::now(), f(), Instant::now())).map(|(a, p, b)| (b - a, p)).collect();
                all.sort_by_key(|t| t.0);
                all.swap_remove(2)
            };
            let mut count = 0;
            let (dense, a) = time(&mut || {
                let mut all = rounds(&step, &asked, &mut Work::new(Caps::default()));
                count = all.len();
                all.pop().unwrap()
            });
            let (index, b) = time(&mut || splitting_with_an_index(&rows, &asked));
            assert_eq!(a, b);
            println!("{name} {} points, {} blocks, {count} rounds: {dense:?} with scans, {index:?} with an index", rows.len(), a.blocks());
        }
    }
}
