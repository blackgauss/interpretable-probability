//! Does it pay to learn which blocks to try first? A small pilot, for one step that is repeated.
//!
//! There are five ways to propose blocks. A proposal is right if the step keeps the blocks, which [`reduce`] checks, and it is
//! of use if there are fewer blocks than points. If none is, the state stays as it is, so what comes out is always exact. A law
//! on the chance that a way is of use is put on a few numbers and reweighed after each try in training. Then the ways are tried
//! by that chance divided by what the way took on average, which is the best order if tries have nothing to do with each other.
//!
//! What is counted: numbers read for proposals and for their checks, also for those that failed, and the products of all steps
//! on the blocks that came out. Every order has the same limit. Splitting until nothing changes would need no check, as its last
//! round is one, but it is checked and counted like the others.
//!
//! The learned order read less than the fixed one and cheapest first on two shapes, and the same on the third, where nothing is
//! of use. On all three it read more than splitting until nothing changes, for the same blocks. That one always ends with blocks
//! that are right, and to check one guess reads about as much as its whole search. So this stops at the pilot, and nothing here
//! is used by the compiler. `measure learn pilot` prints the numbers.
//!
//! | here | callers | nearest operation | what that lacks |
//! |---|---|---|---|
//! | [`learned`] | [`pilot`], the test | [`reweigh`] | one step for each try. It has no arithmetic of its own |
//! | `Try::search` | each order in [`pilot`] | [`crate::refine::stable`] | several ways in an order, and one limit for all of them |

use crate::cases::{Case, FREE};
use crate::expr::What;
use crate::local::{both, needs, reduce, totals};
use crate::plan::Outcome;
use crate::refine::stable;
use crate::work::{Caps, Work};
use iprob::{rat_int, reweigh, Arrow, Quantity, Rational, Space};
use iprob_symmetry::Partition;
use serde_json::{json, Value};

/// The ways, in the fixed order: the blocks that the question asks for; also rows with the same zeros; also equal rows; one round of splitting;
/// and splitting until nothing changes.
const WAYS: [&str; 5] = ["as asked", "same zeros", "equal rows", "one round", "refine"];
/// The numbers that one step can read in one search, as a multiple of its size.
const BUDGET: u64 = 40;

struct Try {
    step: std::sync::Arc<Arrow>,
    asked: Partition,
    times: u64,
}

impl Try {
    fn new(id: &str) -> Outcome<Self> {
        let given = Case::read(id)?.make()?;
        let flat = given.program.expr()?.flat();
        let (mut step, mut asked) = (None, None);
        for node in &flat.nodes {
            match &node.what {
                What::Repeat(body, times) => {
                    if let What::Table(table) = &body.flat().nodes[0].what {
                        step = Some((table.clone(), *times));
                    }
                }
                // the read says `block` first and the state after it
                What::Table(read) if !node.from.is_empty() => {
                    let n = read.source().size();
                    asked = Some(Partition::by(n, |x| read.at(x).iter().position(|p| *p == rat_int(1)).map(|y| y / n)));
                }
                What::Table(_) => {}
            }
        }
        let (step, times) = step.expect("a chain has a step");
        Ok(Self { step, asked: asked.expect("a chain has a read"), times })
    }

    /// What a way proposes, or `None` if that is over the limit.
    fn propose(&self, way: usize, work: &mut Work) -> Outcome<Partition> {
        let n = self.step.source().size();
        let back = |now: &Partition, work: &mut Work| -> Outcome<Partition> { Ok(needs(&totals(&self.step, &[now], work)?, &[n], work)?.remove(0)) };
        Ok(match way {
            0 => self.asked.clone(),
            1 | 2 => {
                work.read(n, n)?;
                let zeros = Partition::by(n, |x| self.step.at(x).iter().map(|p| *p == rat_int(0)).collect::<Vec<_>>());
                let rows = Partition::by(n, |x| self.step.at(x).to_vec());
                both(&self.asked, if way == 1 { &zeros } else { &rows })
            }
            3 => both(&self.asked, &back(&self.asked, work)?),
            _ => stable(vec![self.asked.clone()], |now| Ok(vec![back(&now[0], work)?]))?.pop().expect("it has a start").remove(0),
        })
    }

    /// One try: what it read, and the number of blocks if they are right and of use.
    fn attempt(&self, way: usize, left: u64) -> (u64, Option<usize>) {
        let mut work = Work::new(Caps { numbers: left, ..Caps::default() });
        let good = self.propose(way, &mut work).and_then(|map| Ok(reduce(&self.step, &[&map], &[&map], &mut work)?.is_ok().then(|| map.blocks())));
        (work.numbers(), good.ok().flatten().filter(|&b| b < self.step.source().size()))
    }

    /// Try the ways in this order. Gives what was read, the products of the answer, and how many tries there were.
    fn search(&self, order: &[usize]) -> (u64, u64, u64) {
        let n = self.step.source().size() as u64;
        let (mut read, mut tries) = (0, 0);
        for &way in order {
            let (more, found) = self.attempt(way, (BUDGET * n * n).saturating_sub(read));
            (read, tries) = (read + more, tries + 1);
            if let Some(blocks) = found {
                return (read, self.times * (blocks * blocks) as u64, tries);
            }
        }
        (read, self.times * n * n, tries)
    }
}

/// The law on the chance that a way is of use, after so many tries.
fn learned(tries: &[bool]) -> Outcome<Rational> {
    let chances = Space::numbered("chance", 9)?;
    let chance = |k: usize| Rational::new((k as i64 + 1).into(), 10.into());
    let law = tries.iter().try_fold(Arrow::uniform(&chances)?, |law, &good| reweigh(&law, &Quantity::new(&chances, |k| if good { chance(k) } else { rat_int(1) - chance(k) })))?;
    Ok(Quantity::new(&chances, chance).mean(&law)?)
}

/// Train on one shape and size, and try all orders on others.
pub fn pilot() -> Outcome<Value> {
    let ids = |shapes: &[&str], n: usize, first: u64, seeds: u64| -> Vec<String> { shapes.iter().flat_map(|shape| (0..seeds).map(move |s| format!("chain/{shape}/n{n}/s{}/block", first + s))).collect() };
    let train = ids(&["blocks", "nearly"], 16, FREE + 20, 10);
    let (mut seen, mut cost) = (vec![vec![]; WAYS.len()], [0u64; WAYS.len()]);
    for id in &train {
        let one = Try::new(id)?;
        for way in 0..WAYS.len() {
            let (read, found) = one.attempt(way, u64::MAX);
            seen[way].push(found.is_some());
            cost[way] += read;
        }
    }
    let chances = seen.iter().map(|s| learned(s)).collect::<Outcome<Vec<_>>>()?;
    let mut by_cost: Vec<usize> = (0..WAYS.len()).collect();
    by_cost.sort_by_key(|&w| cost[w]);
    let mut by_law: Vec<usize> = (0..WAYS.len()).collect();
    by_law.sort_by_key(|&w| std::cmp::Reverse(&chances[w] / rat_int(cost[w].max(1) as i64)));
    let orders: [(&str, &[usize]); 4] = [("fixed order", &[0, 1, 2, 3, 4]), ("cheapest first", &by_cost), ("learned", &by_law), ("plain refinement", &[4])];
    let mut results = serde_json::Map::new();
    for (shape, n) in [("support", 32), ("blocks", 64), ("nearly", 32)] {
        let mut out = serde_json::Map::new();
        for (name, order) in orders {
            let all = ids(&[shape], n, FREE + 40, 10).iter().map(|id| Ok(Try::new(id)?.search(order))).collect::<Outcome<Vec<_>>>()?;
            let sum = |f: fn(&(u64, u64, u64)) -> u64| all.iter().map(f).sum::<u64>();
            out.insert(name.into(), json!({ "read": sum(|a| a.0), "products": sum(|a| a.1), "tries": sum(|a| a.2) }));
        }
        results.insert(format!("{shape}/n{n}"), out.into());
    }
    let name = |order: &[usize]| order.iter().map(|&w| WAYS[w]).collect::<Vec<_>>();
    Ok(json!({ "trained_on": train.len(), "read_in_training": cost.iter().sum::<u64>(), "chances": WAYS.iter().zip(&chances).map(|(w, c)| format!("{w}: {c}")).collect::<Vec<_>>(),
        "cheapest_first": name(&by_cost), "learned": name(&by_law), "ten_cases_each": results }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each try in training counts, and whatever the order, the search gives blocks that are right or the state as it is.
    #[test]
    fn the_law_follows_what_was_seen() {
        assert_eq!(learned(&[]).unwrap(), Rational::new(1.into(), 2.into()));
        assert!(learned(&[true; 5]).unwrap() > learned(&[true, false]).unwrap() && learned(&[false; 5]).unwrap() < Rational::new(1.into(), 5.into()));
        let one = Try::new("chain/blocks/n16/s900/block").unwrap();
        for way in 0..WAYS.len() {
            let mut work = Work::new(Caps::default());
            let map = one.propose(way, &mut work).unwrap();
            assert_eq!(one.attempt(way, u64::MAX).1.is_some(), map.blocks() < 16 && reduce(&one.step, &[&map], &[&map], &mut work).unwrap().is_ok());
        }
        assert!(one.attempt(4, u64::MAX).1.is_some());
    }
}
