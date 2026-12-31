//! Questions about a law on partitions, for the compiler of `compile_exactly`, which is used as it is.
//!
//! A law is a state on the hypotheses, and an answer is a function of the hypothesis. Both are
//! ordinary arrows, so the model is a table without inputs, perhaps a step that is done some times, and
//! then a table to the answers. `finite::compile` plans it, `plan::prove` writes a proof and
//! `verify::replay` checks that without the planner.
//!
//! | way | what it is |
//! |---|---|
//! | `arrow` | `Arrow::then`, with a table for the answers |
//! | `listed` | go through what has mass and add up fractions, without a table for the answers |
//! | `indexed` | the same in whole numbers over one total |
//! | `kept` | `indexed`, and an answer that was given before is looked up. For a chain the answers for all starts are worked out at once |
//! | `compiler` | the unchanged compiler on the tables of `arrow` |
//! | `grouped` | first [`reduce`], and then `arrow`. If that says no, `arrow` on what was given |
//! | `grouped, indexed` | the same with `indexed`, so what the smaller space is worth without tables |
//! | `grouped, compiler` | the same with `compiler` |
//! | `merged by hand` | [`merged`]: the blocks of `reduce` in one plain loop, and then `indexed`. Only in `later` |
//! | `one pass` | [`one_pass`]: a table of chances is read once, and the answer is kept. Only in `later` |
//!
//! The law, the step and the block numbers are given to all ways and are in no time. What a way makes
//! from them is in its time.
//!
//! **What a proof does not say.** A proof is about one model. That the smaller model has the same
//! answers as the one that was given is not in it, and there is no rule for it. [`bridge`] checks that
//! apart, from what was given:
//!
//! 1. the smaller law is the given one, added up over the blocks,
//! 2. from all states of a block, the step has the same total for each block, and the smaller step has it,
//! 3. from all states of a block, the answers have the same chances, and the smaller table has them.
//!
//! With `q` for the map to the blocks: `law'` is `law; q`, `step; q` is `q; step'`, and `end` is
//! `q; end'`. So `law; step; end` is `law'; step'; end'`. A rule of the compiler would need a premise
//! that names `q` and a checker that works out these three. This file only says when they hold.
//!
//! Every mass is kept. That a score prefers some partitions is no reason to leave out others: a law on
//! fewer partitions is another question, as in `sparse`, where the restriction is part of what is asked.

use crate::family::{Budget, Family, Found, Kind, Quotient, Reach};
use crate::plan::{prove, refuse, Answer, Code, Counts, Limits, Model, Outcome, Question, Rules};
use crate::record::{Case, Record};
use crate::runner::sha256;
use crate::search;
use crate::verify::{replay, Verdict};
use crate::{expr::Expr, finite};
use iprob::{pushforward, rat_int, reweigh, Arrow, Information, Quantity, Rational, Space};
use iprob_symmetry::quotient::{factor, lump, Factored, Witness};
use iprob_symmetry::Partition;
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use rand::{seq::SliceRandom, Rng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hint::black_box;
use std::ops::{AddAssign, Mul};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

// ------------------------------------------------------------------ what is given

/// Which of these pairs are together, and, if `count`, the number that goes with the state. All of it
/// is one answer, so this is a question about them together.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ask {
    pairs: Vec<[usize; 2]>,
    count: bool,
}

impl Ask {
    /// The number of the answer for a state with these labels. The first pair counts most, and the
    /// number of groups least.
    fn of(&self, labels: &[usize], number: usize) -> usize {
        let pairs = self.pairs.iter().fold(0, |k, &[a, b]| 2 * k + usize::from(labels[a] == labels[b]));
        if self.count { pairs * (labels.len() + 1) + number } else { pairs }
    }

    fn outcomes(&self, points: usize) -> usize {
        (1 << self.pairs.len()) * if self.count { points + 1 } else { 1 }
    }

    /// Whether the answers to `all` settle this one, whatever the state is.
    fn follows_from(&self, all: &Ask) -> bool {
        self.pairs.iter().all(|p| all.pairs.contains(p)) && (all.count || !self.count)
    }
}

/// The last table: a function of the state, or chances.
#[derive(Clone)]
enum End {
    Answers(Ask),
    Chances(Arc<Arrow>),
}

/// One law and all questions about it. The states are partitions, or for a chain two labels.
#[derive(Clone)]
struct Given {
    states: Space,
    points: usize,
    /// The label of each point, one state after the other.
    labels: Vec<usize>,
    /// The number of groups of each state, or how many points have the label 1.
    number: Vec<usize>,
    masses: Vec<Rational>,
    law: Arc<Arrow>,
    step: Option<(Arc<Arrow>, u64)>,
    /// If there are some, question `q` starts at the state `from[q]`, and not from the law.
    from: Vec<usize>,
    /// One for each question, or one for all.
    ends: Vec<End>,
    /// What is kept of a state by [`reduce`]: the answers to this.
    keep: Ask,
}

const POSSIBLE: Budget = Budget { partitions: 25_000, steps: 10_000_000, bytes: 64 << 20 };
const STEPS: u64 = 8;

/// All partitions of these points, or a refusal if they are too many.
fn all(points: &Space) -> Outcome<Vec<Information<'_>>> {
    let found = search::partitions(points, &POSSIBLE);
    match found.reach.kind {
        Kind::Exhaustive => Ok(found.partitions),
        _ => refuse(Code::TooLarge, format!("{} points have more than {} partitions", points.size(), POSSIBLE.partitions)),
    }
}

impl Given {
    /// The case of every shape but `sparse`. Only `case.random()` makes it.
    fn make(case: &Case) -> Outcome<Self> {
        let random = &mut case.random()?;
        let n = case.size;
        if n < 4 {
            return refuse(Code::Malformed, "these cases need four points");
        }
        let mut some: Vec<usize> = (0..n).collect();
        some.shuffle(random);
        some.truncate(4);
        some.sort_unstable();
        let pairs = |k: usize| (0..k).flat_map(|b| (0..b).map(move |a| (a, b))).map(|(a, b)| [some[a], some[b]]).collect::<Vec<_>>();
        if case.shape == "chain" {
            // One of the points is drawn, all with equal chances, and gets the label 1 with chance `one`.
            if n > 9 {
                return refuse(Code::TooLarge, format!("a table with 4^{n} numbers is over the limit of the library"));
            }
            let one = Rational::new(random.random_range(1..10).into(), 10.into());
            let from = (0..100).map(|_| random.random_range(0..1 << n)).collect();
            return Self::chain(&vec![rat_int(1); n], &one, from);
        }
        let points = Space::numbered("point", n)?;
        let partitions = all(&points)?;
        let count = partitions.len();
        let masses: Vec<Rational> = if ["observed", "same-support"].contains(&case.shape) {
            // Every pair was asked about once, and one answer in ten is wrong. That is a posterior.
            let truth = partitions[random.random_range(0..count)].group();
            let told: Vec<_> = (0..n).flat_map(|b| (0..b).map(move |a| (a, b))).map(|(a, b)| (a, b, (truth[a] == truth[b]) != (random.random_range(0..10) == 0))).collect();
            let agree = |p: &Information| told.iter().filter(|&&(a, b, yes)| (p.group()[a] == p.group()[b]) == yes).count();
            partitions.iter().map(|p| BigInt::from(9).pow(agree(p) as u32).into()).collect()
        } else {
            (0..count).map(|_| rat_int(random.random_range(0..10))).collect()
        };
        let (family, _) = Family::on_partitions("partition", Found { partitions, reach: Reach::new(Kind::Exhaustive, "all partitions") }, &masses)?;
        let ask = |pairs: &[[usize; 2]], count| Ask { pairs: pairs.to_vec(), count };
        let of = |p: &Information, a: &Ask| a.of(p.group(), p.groups());
        let (keep, ends) = match case.shape {
            "pair" => (ask(&pairs(2), false), vec![End::Answers(ask(&pairs(2), false))]),
            "groups" => (ask(&[], true), vec![End::Answers(ask(&[], true))]),
            "repeated" => {
                // one or two pairs of four points, or none, with or without the number of groups
                let six = pairs(4);
                let mut some: Vec<Vec<[usize; 2]>> = vec![vec![]];
                some.extend(six.iter().map(|&p| vec![p]));
                some.extend((0..6).flat_map(|b| (0..b).map(move |a| (a, b))).map(|(a, b)| vec![six[a], six[b]]));
                let mut asks: Vec<Ask> = some.iter().flat_map(|p| [ask(p, false), ask(p, true)]).skip(1).collect();
                asks.shuffle(random);
                (ask(&six, true), asks.into_iter().map(End::Answers).collect())
            }
            "observed" | "same-support" => {
                // Three more answers. For `same-support` they are worse if the number of groups is odd.
                let three = ask(&pairs(3), false);
                let seen = Space::numbered("y", three.outcomes(n))?;
                let row = |p: &Information| {
                    let wrong = Rational::new(1.into(), if case.shape == "observed" || p.groups() % 2 == 0 { 10 } else { 5 }.into());
                    let right = of(p, &three);
                    (0..seen.size()).map(|y| (0..3).map(|k| if (right ^ y) >> k & 1 == 0 { rat_int(1) - &wrong } else { wrong.clone() }).product()).collect()
                };
                let rows: Vec<Vec<Rational>> = family.partitions().iter().map(row).collect();
                (three, vec![End::Chances(Arc::new(Arrow::new(family.hypotheses(), &seen, &rows)?))])
            }
            shape => return refuse(Code::Malformed, format!("`{shape}` is made somewhere else")),
        };
        Ok(Self {
            states: family.hypotheses().clone(),
            points: n,
            labels: family.partitions().iter().flat_map(|p| p.group().to_vec()).collect(),
            number: family.partitions().iter().map(Information::groups).collect(),
            masses: family.masses().to_vec(),
            law: Arc::new(family.law().clone()),
            step: None,
            from: vec![],
            ends,
            keep,
        })
    }

    /// Every point has the label 0 or 1. In a step one point is drawn, with these weights, and gets a
    /// new label. How many are 1 is a smaller chain exactly if the weights are equal.
    fn chain(weights: &[Rational], one: &Rational, from: Vec<usize>) -> Outcome<Self> {
        let n = weights.len();
        let states = Space::numbered("labels", 1 << n)?;
        let total: Rational = weights.iter().sum();
        let mut rows = vec![vec![Rational::default(); 1 << n]; 1 << n];
        for (x, row) in rows.iter_mut().enumerate() {
            for (i, w) in weights.iter().enumerate() {
                row[x | 1 << i] += w / &total * one;
                row[x & !(1 << i)] += w / &total * (rat_int(1) - one);
            }
        }
        let step = Arrow::new(&states, &states, &rows)?;
        let count = Ask { pairs: vec![], count: true };
        Ok(Self {
            points: n,
            labels: (0..1 << n).flat_map(|x| (0..n).map(move |i| x >> i & 1)).collect(),
            number: (0..1usize << n).map(|x| x.count_ones() as usize).collect(),
            masses: vec![rat_int(1); 1 << n],
            law: Arc::new(Arrow::uniform(&states)?),
            states,
            step: Some((Arc::new(step), STEPS)),
            from,
            ends: vec![End::Answers(count.clone())],
            keep: count,
        })
    }

    fn questions(&self) -> usize {
        self.from.len().max(self.ends.len())
    }

    /// All questions that share one last table have the same number here.
    fn end(&self, q: usize) -> usize {
        q % self.ends.len()
    }

    fn answer(&self, ask: &Ask, x: usize) -> usize {
        ask.of(&self.labels[x * self.points..(x + 1) * self.points], self.number[x])
    }

    fn outcomes(&self, q: usize) -> usize {
        match &self.ends[self.end(q)] {
            End::Answers(ask) => ask.outcomes(self.points),
            End::Chances(rows) => rows.target().size(),
        }
    }

    fn law(&self, q: usize) -> Outcome<Arc<Arrow>> {
        let Some(&x) = self.from.get(q) else { return Ok(self.law.clone()) };
        Ok(Arc::new(Arrow::function(&Space::unit(), &self.states, |_| x)?))
    }

    /// The last table. It has a number for every state and every answer.
    fn table(&self, q: usize) -> Outcome<Arc<Arrow>> {
        match &self.ends[self.end(q)] {
            End::Answers(ask) => Ok(Arc::new(Arrow::function(&self.states, &Space::numbered("y", self.outcomes(q))?, |x| self.answer(ask, x))?)),
            End::Chances(rows) => Ok(rows.clone()),
        }
    }

    /// The question for the compiler.
    fn model(&self, q: usize) -> Outcome<Expr> {
        let (law, table) = (self.law(q)?, self.table(q)?);
        let (h, y) = (std::slice::from_ref(&self.states), std::slice::from_ref(table.target()));
        let mut steps = vec![Expr::arrow(&[], h, law)?];
        if let Some((step, times)) = &self.step {
            steps.push(Expr::repeat(Expr::arrow(h, h, step.clone())?, *times)?);
        }
        steps.push(Expr::arrow(h, y, table.clone())?);
        Expr::then(steps)
    }

    /// Everything as JSON, for a sum of what was given and for a check from outside. In a question,
    /// `pairs` and `count` are as in [`Ask`]; `null` is for the table `chances`.
    fn text(&self) -> Value {
        let ends: Vec<Value> = self.ends.iter().map(|end| if let End::Answers(ask) = end { json!({ "pairs": ask.pairs, "count": ask.count }) } else { Value::Null }).collect();
        let chances = self.ends.iter().find_map(|end| if let End::Chances(rows) = end { Some(written(rows.kernel().rows())) } else { None });
        json!({
            "states": self.labels.chunks(self.points).collect::<Vec<_>>(), "number": self.number, "masses": written(std::slice::from_ref(&self.masses))[0],
            "from": self.from, "step": self.step.as_ref().map(|s| written(s.0.kernel().rows())), "times": self.step.as_ref().map_or(0, |s| s.1),
            "questions": ends, "chances": chances,
        })
    }
}

fn written(rows: &[Vec<Rational>]) -> Vec<Vec<String>> {
    rows.iter().map(|row| row.iter().map(Rational::to_string).collect()).collect()
}

// ------------------------------------------------------------------ fewer states

/// The same questions about blocks of states.
struct Reduced {
    given: Given,
    /// The block of each state.
    blocks: Vec<usize>,
}

/// Put all states together that have the same answers to `given.keep`, and check that nothing which
/// is asked can tell two states of a block apart. If something can, the refusal says which two and
/// where, and then the questions have to be answered on all states.
///
/// The law is only added up, so another law needs another call, and so does another question that does
/// not follow from `keep`. What came out holds for nothing else.
fn reduce(given: &Given) -> Outcome<Reduced> {
    let known = Information::by(&given.states, |x| given.answer(&given.keep, x));
    let blocks = Partition::by(known.group().len(), |x| known.group()[x]);
    let states = Space::numbered(&format!("blocks of {}", given.states.name()), known.groups())?;
    let mut first = vec![usize::MAX; known.groups()];
    known.group().iter().enumerate().for_each(|(x, &b)| first[b] = first[b].min(x));
    let differ = |what: &str, w: Witness| refuse(Code::Unsupported, format!("{what}: the states {} and {} are in one block and differ at {}", w.points[0], w.points[1], w.output));

    // each answer that is kept, and each question that does not follow from them
    let base: Vec<Ask> = given.keep.pairs.iter().map(|&p| Ask { pairs: vec![p], count: false }).chain(given.keep.count.then(|| Ask { pairs: vec![], count: true })).collect();
    let more = given.ends.iter().filter_map(|end| if let End::Answers(ask) = end { Some(ask) } else { None }).filter(|ask| !ask.follows_from(&given.keep));
    let asks: Vec<&Ask> = base.iter().chain(more).collect();
    let rows: Vec<Vec<usize>> = (0..known.group().len()).map(|x| asks.iter().map(|ask| given.answer(ask, x)).collect()).collect();
    if let Factored::Differs(w) = factor(&rows, &blocks)? {
        return differ("a question can tell them apart", w);
    }
    let mut ends = vec![];
    for end in &given.ends {
        ends.push(match end {
            End::Answers(ask) => End::Answers(ask.clone()),
            End::Chances(rows) => match factor(rows.kernel().rows(), &blocks)? {
                Factored::Exact(small) => End::Chances(Arc::new(Arrow::new(&states, rows.target(), &small)?)),
                Factored::Differs(w) => return differ("the last table", w),
            },
        });
    }
    let step = match &given.step {
        None => None,
        Some((step, times)) => match lump(step.kernel().rows(), &blocks)? {
            Factored::Exact(small) => Some((Arc::new(Arrow::new(&states, &states, &small)?), *times)),
            Factored::Differs(w) => return differ("the totals of a step for each block", w),
        },
    };
    let masses = Numbers::of(&given.masses).added_up(blocks.ids(), blocks.blocks());
    let law = reweigh(&Arrow::uniform(&states)?, &masses)?;
    let small = Given {
        points: given.points,
        labels: first.iter().flat_map(|&x| given.labels[x * given.points..(x + 1) * given.points].to_vec()).collect(),
        number: first.iter().map(|&x| given.number[x]).collect(),
        masses,
        law: Arc::new(law),
        step,
        from: given.from.iter().map(|&x| blocks.ids()[x]).collect(),
        ends,
        keep: given.keep.clone(),
        states,
    };
    Ok(Reduced { given: small, blocks: blocks.ids().to_vec() })
}

/// The same states put together in one loop, without `factor` or an [`Information`]: the masses are added
/// up by the answer to `keep`, and each row of chances is held against the first one with that answer.
fn merged(given: &Given) -> Outcome<Given> {
    if given.step.is_some() || given.ends.iter().any(|end| matches!(end, End::Answers(ask) if !ask.follows_from(&given.keep))) {
        return refuse(Code::Unsupported, "a loop for one law and answers that follow from `keep`");
    }
    let (mut place, mut first, mut blocks) = (vec![usize::MAX; given.keep.outcomes(given.points)], vec![], vec![]);
    for x in 0..given.masses.len() {
        let at = &mut place[given.answer(&given.keep, x)];
        if *at == usize::MAX {
            *at = first.len();
            first.push(x);
        }
        blocks.push(*at);
    }
    let states = Space::numbered("merged", first.len())?;
    let end = |end: &End| {
        let End::Chances(rows) = end else { return Ok(end.clone()) };
        if let Some(x) = (0..blocks.len()).find(|&x| rows.at(x) != rows.at(first[blocks[x]])) {
            return refuse(Code::Unsupported, format!("the states {} and {x} have other chances", first[blocks[x]]));
        }
        let small: Vec<Vec<Rational>> = first.iter().map(|&x| rows.at(x).to_vec()).collect();
        Ok(End::Chances(Arc::new(Arrow::new(&states, rows.target(), &small)?)))
    };
    Ok(Given {
        points: given.points,
        labels: first.iter().flat_map(|&x| given.labels[x * given.points..(x + 1) * given.points].to_vec()).collect(),
        number: first.iter().map(|&x| given.number[x]).collect(),
        masses: Numbers::of(&given.masses).added_up(&blocks, first.len()),
        // only the masses are used from here on
        law: Arc::new(Arrow::uniform(&states)?),
        step: None,
        from: vec![],
        ends: given.ends.iter().map(end).collect::<Outcome<_>>()?,
        keep: given.keep.clone(),
        states,
    })
}

/// The law of the answer from a table of chances, in one pass: mass times chance for each entry, in
/// whole numbers of 128 bits over one denominator. It starts again if that has to be larger. `None` if
/// there is no such table or a number gets too long.
fn one_pass(given: &Given) -> Option<Vec<Rational>> {
    let rows = chances(given)?.kernel().rows();
    let common = under(&given.masses);
    let masses: Vec<u128> = given.masses.iter().map(times(&common)).map(|m| u128::try_from(m).ok()).collect::<Option<_>>()?;
    let mut all = 1u64;
    let sums = 'again: loop {
        let (mut last, mut by, mut sums) = (None, 0, vec![0u128; rows[0].len()]);
        for (mass, row) in masses.iter().zip(rows).filter(|(m, _)| **m > 0) {
            for (sum, p) in sums.iter_mut().zip(row) {
                if last != Some(p.denom()) {
                    let under = u64::try_from(p.denom()).ok()?;
                    if all % under != 0 {
                        all = (all / all.gcd(&under)).checked_mul(under)?;
                        continue 'again;
                    }
                    (last, by) = (Some(p.denom()), u128::from(all / under));
                }
                *sum = sum.checked_add(mass.checked_mul(by * u128::from(u64::try_from(p.numer()).ok()?))?)?;
            }
        }
        break sums;
    };
    let total = sums.iter().try_fold(0u128, |total, n| total.checked_add(*n))?;
    Some(sums.into_iter().map(|n| Rational::new(n.into(), total.into())).collect())
}

/// Whether a proof about blocks answers question `q` of what was given. The proof itself is for
/// `replay`. This reads the smaller model from it, and works out from what was given what has to be
/// there. Neither the planner nor [`reduce`], `factor` or `lump` has a part in it.
fn bridge(given: &Given, q: usize, proof: &Value, blocks: &[usize]) -> Outcome<()> {
    let no = |why: String| refuse(Code::Malformed, format!("the smaller model is another one: {why}"));
    let Some(parts) = proof.pointer("/model/finite/then").and_then(Value::as_array) else { return no("it has another form".into()) };
    let (step, times) = given.step.as_ref().map_or((None, 0), |(step, times)| (Some(step), *times));
    let (Some(first), Some(last)) = (parts.first(), parts.last()) else { return no("it has no tables".into()) };
    if parts.len() != 2 + usize::from(step.is_some()) || proof["question"] != json!(Question::about(&["y"])) {
        return no("it has other tables or another question".into());
    }
    let rows = |table: &Value| -> Outcome<Vec<Vec<Rational>>> { Ok(crate::plan::plain(&serde_json::from_value::<Vec<Vec<crate::plan::Q>>>(table["table"]["rows"].clone())?)) };
    let (law, end) = (rows(first)?, rows(last)?);
    let (states, size, zero) = (given.states.size(), end.len(), Rational::default());
    let onto = (0..size).all(|b| blocks.contains(&b)) && blocks.iter().all(|&b| b < size);
    if blocks.len() != states || !onto {
        return no(format!("the map does not send {states} states onto {size} blocks"));
    }
    // 0. The domain: the wires are the blocks of these states, and the answers have their names.
    let wire = |name: &str, n: usize| json!([{ "name": name, "labels": (0..n).map(|k| k.to_string()).collect::<Vec<_>>() }]);
    let small = wire(&format!("blocks of {}", given.states.name()), size);
    let (from, to) = (|t: &Value| t["table"]["from"].clone(), |t: &Value| t["table"]["to"].clone());
    if from(first) != json!([]) || to(first) != small || from(last) != small || to(last) != wire("y", given.outcomes(q)) {
        return no("it is about another space".into());
    }
    // 1. The law.
    let mut sums = vec![zero.clone(); size];
    match given.from.get(q) {
        Some(&x) => sums[blocks[x]] += rat_int(1),
        None => {
            let total: Rational = given.masses.iter().sum();
            given.masses.iter().zip(blocks).for_each(|(m, &b)| sums[b] += m);
            sums.iter_mut().for_each(|s| *s /= &total);
        }
    }
    if law.len() != 1 || law[0] != sums {
        return no("the law is not the given one, added up".into());
    }
    // 2. The step.
    if let Some(step) = step {
        let body = &parts[1]["repeat"]["body"];
        let small_step = rows(body)?;
        if parts[1]["repeat"]["times"] != json!(times) || from(body) != small || to(body) != small {
            return no("the step is about another space, or done another number of times".into());
        }
        for (x, row) in step.kernel().rows().iter().enumerate() {
            let mut sums = vec![zero.clone(); size];
            row.iter().zip(blocks).filter(|(p, _)| **p != zero).for_each(|(p, &b)| sums[b] += p);
            if small_step[blocks[x]] != sums {
                return no(format!("the step from state {x} has other totals"));
            }
        }
    }
    // 3. The answers.
    for (x, &b) in blocks.iter().enumerate() {
        let same = match &given.ends[given.end(q)] {
            End::Chances(rows) => rows.at(x) == end[b],
            End::Answers(ask) => {
                let right = given.answer(ask, x);
                end[b].iter().enumerate().all(|(y, p)| if y == right { *p == rat_int(1) } else { *p == zero })
            }
        };
        if !same {
            return no(format!("state {x} has other answers than its block"));
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ sums without tables

/// Numbers in the same proportions, as machine numbers if their total fits, and long ones if not.
enum Numbers {
    Short(Vec<u64>),
    Long(Vec<BigInt>),
}

/// The smallest number that makes all of these whole. Equal denominators often come one after the
/// other, and a comparison is much faster than a division.
fn under<'a>(numbers: impl IntoIterator<Item = &'a Rational>) -> BigInt {
    let one = BigInt::from(1);
    let (mut common, mut last) = (one.clone(), &one);
    for p in numbers.into_iter().filter(|p| p.numer().sign() != Sign::NoSign) {
        if p.denom() != last && !common.is_multiple_of(p.denom()) {
            common = common.lcm(p.denom());
        }
        last = p.denom();
    }
    common
}

/// Numbers times `under`, which makes them whole.
fn times<'a>(under: &'a BigInt) -> impl FnMut(&'a Rational) -> BigInt {
    let one = BigInt::from(1);
    let mut last: Option<(&BigInt, BigInt)> = None;
    move |p| {
        if last.as_ref().is_none_or(|l| l.0 != p.denom()) {
            last = Some((p.denom(), under / p.denom()));
        }
        let by = &last.as_ref().expect("it was just made").1;
        if *by == one { p.numer().clone() } else { p.numer() * by }
    }
}

fn short(n: BigInt) -> u64 {
    u64::try_from(n).expect("the total fits, and no part is above it")
}

impl Numbers {
    fn of(masses: &[Rational]) -> Self {
        let common = under(masses);
        let long: Vec<BigInt> = masses.iter().map(times(&common)).collect();
        if u64::try_from(long.iter().sum::<BigInt>()).is_err() {
            return Self::Long(long);
        }
        Self::Short(long.into_iter().map(short).collect())
    }

    fn added_up(&self, places: &[usize], size: usize) -> Vec<Rational> {
        fn sums<N: Clone + Default + for<'n> AddAssign<&'n N>>(all: &[N], places: &[usize], size: usize) -> Vec<N> {
            let mut out = vec![N::default(); size];
            all.iter().zip(places).for_each(|(m, &b)| out[b] += m);
            out
        }
        match self {
            Self::Short(all) => sums(all, places, size).into_iter().map(|n| Rational::from_integer(n.into())).collect(),
            Self::Long(all) => sums(all, places, size).into_iter().map(Rational::from_integer).collect(),
        }
    }
}

/// What one use did.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    /// Partitions or states that were looked at, those whose mass was read, and those that counted.
    proposed: u64,
    scored: u64,
    retained: u64,
    /// Products and sums of two numbers above 0. `Arrow::then` does a few more to get to whole numbers.
    multiplications: u64,
    additions: u64,
}

type Use<'a> = Box<dyn Fn(usize, &mut Work) -> Outcome<Option<Vec<Rational>>> + 'a>;

/// Lists of the numbers above 0.
type Lists<N> = Vec<Vec<(usize, N)>>;

struct Sums<N> {
    given: Rc<Given>,
    start: Vec<N>,
    step: Lists<N>,
    chances: Lists<N>,
}

/// The same loops for fractions, machine numbers and long ones.
impl<N> Sums<N>
where
    N: Clone + Default + PartialEq + for<'n> AddAssign<&'n N>,
    for<'n> &'n N: Mul<&'n N, Output = N>,
{
    /// Each of `to` changes the numbers of one table: the masses, the step and the chances.
    fn new<'g, F: FnMut(&'g Rational) -> N>(shared: &Rc<Given>, given: &'g Given, [start, step, last]: [F; 3]) -> Self {
        let lists = |table: Option<&'g Arc<Arrow>>, mut to: F| {
            let rows = table.map_or(&[][..], |t| t.kernel().rows());
            rows.iter().map(|row| row.iter().enumerate().filter(|(_, p)| p.numer().sign() != Sign::NoSign).map(|(z, p)| (z, to(p))).collect()).collect()
        };
        Self { start: given.masses.iter().map(start).collect(), step: lists(given.step.as_ref().map(|s| &s.0), step), chances: lists(chances(given), last), given: shared.clone() }
    }

    /// The masses of the answers. `one` is what a start at a single state has.
    fn answers(&self, q: usize, one: &N, work: &mut Work) -> Vec<N> {
        let (given, zero) = (&self.given, N::default());
        let single = given.from.get(q).map(|&x| {
            let mut at = vec![zero.clone(); self.start.len()];
            at[x] = one.clone();
            at
        });
        let mut moved = single;
        for _ in 0..given.step.as_ref().map_or(0, |s| s.1) {
            let mut next = vec![zero.clone(); self.start.len()];
            for (p, row) in moved.as_deref().unwrap_or(&self.start).iter().zip(&self.step).filter(|(p, _)| **p != zero) {
                row.iter().for_each(|(z, w)| next[*z] += &(p * w));
                work.multiplications += row.len() as u64;
            }
            moved = Some(next);
        }
        let at = moved.as_deref().unwrap_or(&self.start);
        let mut out = vec![zero.clone(); given.outcomes(q)];
        let some = at.iter().enumerate().filter(|(_, p)| **p != zero);
        match &given.ends[given.end(q)] {
            End::Answers(ask) => some.for_each(|(x, p)| {
                out[given.answer(ask, x)] += p;
                work.additions += 1;
            }),
            End::Chances(_) => some.for_each(|(x, p)| {
                self.chances[x].iter().for_each(|(y, w)| out[*y] += &(p * w));
                work.multiplications += self.chances[x].len() as u64;
            }),
        }
        work.additions += work.multiplications;
        (work.proposed, work.scored, work.retained) = (at.len() as u64, at.len() as u64, at.len() as u64);
        out
    }

    /// The masses of the answers from every state, by going back from the answers. It takes as many
    /// numbers as `Given::table` has, but only the largest of them at a time.
    fn from_all(&self, one: &N) -> Vec<Vec<N>> {
        let (given, zero) = (&self.given, N::default());
        let End::Answers(ask) = &given.ends[0] else { unreachable!("a chain ends with a count") };
        let unit = |x: usize| (0..given.outcomes(0)).map(|y| if y == given.answer(ask, x) { one.clone() } else { zero.clone() }).collect();
        let mut at: Vec<Vec<N>> = (0..self.start.len()).map(unit).collect();
        for _ in 0..given.step.as_ref().map_or(0, |s| s.1) {
            let back = |row: &Vec<(usize, N)>| {
                let mut out = vec![zero.clone(); at[0].len()];
                row.iter().for_each(|(z, w)| out.iter_mut().zip(&at[*z]).filter(|(_, v)| **v != zero).for_each(|(o, v)| *o += &(w * v)));
                out
            };
            at = self.step.iter().map(back).collect();
        }
        at
    }
}

fn chances(given: &Given) -> Option<&Arc<Arrow>> {
    given.ends.iter().find_map(|end| if let End::Chances(rows) = end { Some(rows) } else { None })
}

/// `listed`, `indexed` or `kept`, for one kind of number.
fn direct<N>(sums: Sums<N>, one: N, keep: bool, whole: impl Fn(&N) -> Rational + 'static) -> Use<'static>
where
    N: Clone + Default + PartialEq + for<'n> AddAssign<&'n N> + 'static,
    for<'n> &'n N: Mul<&'n N, Output = N>,
{
    // Every table has rows with equal totals, so the answers only have to be divided by theirs.
    let divided = move |out: &[N]| {
        let mut total = N::default();
        out.iter().for_each(|n| total += n);
        let total = whole(&total);
        out.iter().map(|n| whole(n) / &total).collect::<Vec<_>>()
    };
    if keep && sums.given.step.is_some() {
        let all = sums.from_all(&one);
        return Box::new(move |q, _| Ok(Some(divided(&all[sums.given.from[q]]))));
    }
    let kept = RefCell::new(vec![None; if keep { sums.given.questions() } else { 0 }]);
    Box::new(move |q, work| {
        if !keep {
            return Ok(Some(divided(&sums.answers(q, &one, work))));
        }
        Ok(kept.borrow_mut()[q].get_or_insert_with(|| Some(divided(&sums.answers(q, &one, work)))).clone())
    })
}

// ------------------------------------------------------------------ all ways

/// One way of answering, on what was given or on fewer states.
fn ready(way: &str, given: &Rc<Given>) -> Outcome<Use<'static>> {
    let whole = |keep| {
        let rows = |table: Option<&Arc<Arrow>>| table.map_or(BigInt::from(1), |t| under(t.kernel().rows().iter().flatten()));
        let unders = [under(&given.masses), rows(given.step.as_ref().map(|s| &s.0)), rows(chances(given))];
        // no sum gets above this
        let start = if given.from.is_empty() { given.masses.iter().map(times(&unders[0])).sum() } else { BigInt::from(1) };
        let most = start * unders[1].pow(given.step.as_ref().map_or(0, |s| s.1) as u32) * &unders[2];
        if u64::try_from(most).is_ok() {
            let to = |under| {
                let mut long = times(under);
                move |p| short(long(p))
            };
            return direct(Sums::new(given, given, unders.each_ref().map(to)), 1, keep, |&n| Rational::from_integer(n.into()));
        }
        direct(Sums::new(given, given, unders.each_ref().map(times)), BigInt::from(1), keep, |n| Rational::from_integer(n.clone()))
    };
    let given = given.clone();
    Ok(match way {
        "listed" => direct(Sums::new(&given, &given, [Rational::clone; 3]), rat_int(1), false, Rational::clone),
        "indexed" => whole(false),
        "kept" => whole(true),
        "merged by hand" => return ready("indexed", &Rc::new(merged(&given)?)),
        "one pass" => {
            let Some(answer) = one_pass(&given).filter(|_| given.step.is_none() && given.questions() == 1) else { return refuse(Code::Unsupported, "one pass is for one table of chances and short numbers") };
            let n = given.states.size() as u64;
            Box::new(move |_, work| {
                *work = Work { proposed: n, scored: n, retained: n, ..Work::default() };
                Ok(Some(answer.clone()))
            })
        }
        "arrow" => {
            // the last table is made again if a question needs another one
            let table = RefCell::new((given.end(0), given.table(0)?));
            Box::new(move |q, work| {
                if table.borrow().0 != given.end(q) {
                    *table.borrow_mut() = (given.end(q), given.table(q)?);
                }
                let mut at = given.law(q)?;
                let table = table.borrow().1.clone();
                let steps = given.step.iter().flat_map(|(step, times)| std::iter::repeat_n(step, *times as usize));
                for next in steps.chain([&table]) {
                    at = Arc::new(at.then(next)?);
                }
                let n = given.states.size() as u64;
                (work.proposed, work.scored, work.retained) = (n, n, n);
                Ok(Some(at.at(0).to_vec()))
            })
        }
        "compiler" => {
            // a plan belongs to one model, so another question or another start needs another plan
            let plan = RefCell::new((0, compiled(&given, 0)?));
            Box::new(move |q, work| {
                if plan.borrow().0 != q {
                    *plan.borrow_mut() = (q, compiled(&given, q)?);
                }
                let mut counts = Counts::default();
                let Answer::Table { mut rows, .. } = plan.borrow().1.run(&mut counts)? else { unreachable!("a finite plan gives a table") };
                let n = given.states.size() as u64;
                *work = Work { proposed: n, scored: n, retained: n, multiplications: counts.multiplications, additions: counts.additions };
                Ok(Some(rows.remove(0).into_iter().map(|p| p.0).collect()))
            })
        }
        _ => return refuse(Code::Malformed, format!("there is no way `{way}`")),
    })
}

fn compiled(given: &Given, q: usize) -> Outcome<finite::Ready> {
    Ok(finite::compile(&given.model(q)?, &Question::about(&["y"]), &Rules::all(), &Limits::default())?.1)
}

/// A way that is ready, how long that took, and what it works on.
struct Made<'a> {
    answer: Use<'a>,
    prepare: u64,
    /// Only for the compiler.
    plan: Option<u64>,
    /// The blocks, if there are fewer states.
    blocks: Option<Vec<usize>>,
    /// Why there are not, although the way wanted that.
    fell: Option<String>,
    /// What the compiler was asked about.
    asked: Option<Rc<Given>>,
}

fn nanoseconds<T>(work: impl FnOnce() -> T) -> (u64, T) {
    let start = Instant::now();
    let done = black_box(work());
    (start.elapsed().as_nanos() as u64, done)
}

fn make(way: &str, given: &Rc<Given>) -> Outcome<Made<'static>> {
    let (small, engine) = match way.strip_prefix("grouped") {
        Some("") => (true, "arrow"),
        Some(rest) => (true, rest.trim_start_matches(", ")),
        None => (false, way),
    };
    let (mut prepare, reduced) = nanoseconds(|| small.then(|| reduce(given)));
    let (asked, blocks, fell) = match reduced {
        Some(Ok(reduced)) => (Rc::new(reduced.given), Some(reduced.blocks), None),
        Some(Err(why)) if why.code == Code::Unsupported => (given.clone(), None, Some(why.why)),
        Some(Err(why)) => return Err(why),
        None => (given.clone(), None, None),
    };
    let (time, answer) = nanoseconds(|| ready(engine, &asked));
    let compiler = engine == "compiler";
    prepare += if compiler { 0 } else { time };
    Ok(Made { answer: answer?, prepare, plan: compiler.then_some(time), blocks, fell, asked: compiler.then_some(asked) })
}

/// A proof for question `q`, and the check of it. With fewer states the bridge is part of the check.
fn proof(asked: &Given, q: usize) -> Outcome<Value> {
    prove(&Model::Finite(asked.model(q)?), &Question::about(&["y"]), &Rules::all(), &Limits::default(), &[])
}

fn checked(given: &Given, q: usize, proof: &Value, blocks: Option<&Vec<usize>>) -> String {
    match replay(proof) {
        Verdict::Rejected(why) => format!("rejected: {why}"),
        Verdict::Unsupported(why) => format!("not checked: {why}"),
        Verdict::Accepted(_) => match blocks.map_or(Ok(()), |blocks| bridge(given, q, proof, blocks)) {
            Ok(()) => ACCEPTED.into(),
            Err(why) => format!("rejected: {}", why.why),
        },
    }
}

const ACCEPTED: &str = "accepted";

// ------------------------------------------------------------------ filter or generate

/// A family with only some partitions, and for each question a partition whose blocks have to stay whole.
/// What is asked is the number of groups. The restriction is part of the question.
struct Sparse<'a> {
    family: Family<'a>,
    fine: Vec<Information<'a>>,
}

impl<'a> Sparse<'a> {
    fn make(case: &Case, points: &'a Space) -> Outcome<Self> {
        let random = &mut case.random()?;
        let mut some = all(points)?;
        // each partition is in the family with chance 1/3
        some.retain(|_| random.random_range(0..3) == 0);
        if some.is_empty() {
            return refuse(Code::Malformed, "no partition was drawn");
        }
        let masses: Vec<Rational> = some.iter().map(|_| rat_int(random.random_range(1..10))).collect();
        let (family, _) = Family::on_partitions("partition", Found { partitions: some, reach: Reach::new(Kind::Sampled, "all partitions") }, &masses)?;
        // half as many blocks as points, and every block has a point
        let blocks = case.size.div_ceil(2);
        let fine = (0..100).map(|_| {
            let mut ids: Vec<usize> = (0..case.size).map(|i| if i < blocks { i } else { random.random_range(0..blocks) }).collect();
            ids.shuffle(random);
            Information::by(points, |i| ids[i])
        });
        Ok(Self { fine: fine.collect(), family })
    }

    /// | way | what it is |
    /// |---|---|
    /// | `listed` | `tells` for each partition of the family, and `reweigh` |
    /// | `indexed` | the same on block numbers next to each other, in whole numbers |
    /// | `generated` | all ways to join whole blocks, and look up which of them the family has, with their masses |
    /// | `generated, indexed` | the same on block numbers alone. The ways to join so many blocks are listed once |
    /// | `pairs as bits` | `indexed`, with a bit for each pair that a partition has together, so to allow it takes one `and`. Only in `later` |
    fn ready(&self, way: &str) -> Outcome<Use<'_>> {
        let (law, p) = (self.family.law(), self.family.partitions());
        let n = self.family.space().size();
        let groups: Vec<usize> = p.iter().map(Information::groups).collect();
        if way == "listed" {
            return Ok(Box::new(move |q, work| {
                let keep = p.iter().map(|p| self.fine[q].tells(p)).collect::<iprob::Result<Vec<_>>>()?;
                let kept = keep.iter().filter(|k| **k).count() as u64;
                *work = Work { proposed: p.len() as u64, scored: p.len() as u64, retained: kept, multiplications: p.len() as u64, additions: kept };
                if kept == 0 {
                    return Ok(None);
                }
                let mut out = pushforward(&reweigh(law, &Quantity::event(self.family.hypotheses(), |k| keep[k]))?.measure()?, &groups);
                out.resize(n + 1, Rational::default());
                Ok(Some(out))
            }));
        }
        let Numbers::Short(masses) = Numbers::of(self.family.masses()) else { return refuse(Code::Unsupported, "these masses need long numbers") };
        let divided = |sums: Vec<u64>| {
            let total: u64 = sums.iter().sum();
            (total > 0).then(|| sums.into_iter().map(|s| Rational::new(s.into(), total.into())).collect())
        };
        Ok(match way {
            "indexed" => {
                let flat: Vec<usize> = p.iter().flat_map(|p| p.group().to_vec()).collect();
                Box::new(move |q, work| {
                    // each point with the first one of its block, if that is another one
                    let fine = self.fine[q].group();
                    let pairs: Vec<[usize; 2]> = (0..n).map(|i| [fine.iter().position(|b| *b == fine[i]).expect("it is there"), i]).filter(|[a, b]| a != b).collect();
                    let (mut sums, mut kept) = (vec![0; n + 1], 0);
                    for ((ids, mass), &groups) in flat.chunks_exact(n).zip(&masses).zip(&groups) {
                        if pairs.iter().all(|&[a, b]| ids[a] == ids[b]) {
                            sums[groups] += mass;
                            kept += 1;
                        }
                    }
                    *work = Work { proposed: p.len() as u64, scored: kept, retained: kept, multiplications: 0, additions: kept };
                    Ok(divided(sums))
                })
            }
            "pairs as bits" => {
                let bits = move |p: &Information| (0..n).flat_map(|b| (0..b).map(move |a| (a, b))).fold(0u64, |bits, (a, b)| 2 * bits + u64::from(p.group()[a] == p.group()[b]));
                let flat: Vec<(u64, u64, usize)> = p.iter().zip(&masses).zip(&groups).map(|((p, &mass), &groups)| (bits(p), mass, groups)).collect();
                Box::new(move |q, work| {
                    let (fine, mut sums, mut kept) = (bits(&self.fine[q]), vec![0; n + 1], 0);
                    for &(_, mass, groups) in flat.iter().filter(|one| one.0 & fine == fine) {
                        sums[groups] += mass;
                        kept += 1;
                    }
                    *work = Work { proposed: p.len() as u64, scored: kept, retained: kept, multiplications: 0, additions: kept };
                    Ok(divided(sums))
                })
            }
            "generated" => {
                let place: HashMap<&[usize], usize> = p.iter().enumerate().map(|(k, p)| (p.group(), k)).collect();
                Box::new(move |q, work| {
                    let quotient = Quotient::new(self.fine[q].clone())?;
                    let (mut sums, mut kept, coarse) = (vec![0; n + 1], 0, all(quotient.blocks())?);
                    for one in &coarse {
                        if let Some(&k) = place.get(quotient.lift(one)?.group()) {
                            sums[groups[k]] += masses[k];
                            kept += 1;
                        }
                    }
                    *work = Work { proposed: coarse.len() as u64, scored: coarse.len() as u64, retained: kept, multiplications: 0, additions: kept };
                    Ok(divided(sums))
                })
            }
            "generated, indexed" => {
                let place: HashMap<&[usize], usize> = p.iter().enumerate().map(|(k, p)| (p.group(), k)).collect();
                let lists = RefCell::new(HashMap::<usize, Vec<Vec<usize>>>::new());
                Box::new(move |q, work| {
                    // blocks of blocks are numbered as they first appear if both were
                    let (fine, mut lists) = (&self.fine[q], lists.borrow_mut());
                    if !lists.contains_key(&fine.groups()) {
                        let blocks = Space::numbered("block", fine.groups())?;
                        let found = all(&blocks)?.iter().map(|p| p.group().to_vec()).collect();
                        lists.insert(fine.groups(), found);
                    }
                    let coarse = &lists[&fine.groups()];
                    let (mut sums, mut kept, mut ids) = (vec![0; n + 1], 0, vec![0; n]);
                    for one in coarse {
                        ids.iter_mut().zip(fine.group()).for_each(|(id, &b)| *id = one[b]);
                        if let Some(&k) = place.get(&ids[..]) {
                            sums[groups[k]] += masses[k];
                            kept += 1;
                        }
                    }
                    *work = Work { proposed: coarse.len() as u64, scored: coarse.len() as u64, retained: kept, multiplications: 0, additions: kept };
                    Ok(divided(sums))
                })
            }
            _ => return refuse(Code::Malformed, format!("there is no way `{way}`")),
        })
    }

    fn text(&self) -> Value {
        json!({
            "states": self.family.partitions().iter().map(Information::group).collect::<Vec<_>>(),
            "masses": written(&[self.family.masses().to_vec()])[0],
            "fine": self.fine.iter().map(Information::group).collect::<Vec<_>>(),
        })
    }
}

// ------------------------------------------------------------------ measuring

const CALLS: usize = 100;
const SAID: &str = "at least one round was stopped there";
/// 100 uses, or the proofs for them, are given up after this time.
const ENOUGH: Duration = Duration::from_secs(5);
/// A first use that took longer than this is the sample. A shorter one only warms up.
const LONG: Duration = Duration::from_secs(1);
/// A proof that is longer than this is made again when it is wanted, and not written down.
const KEPT: usize = 2 << 20;

/// What was given, as JSON, for a sum of it and for a separate check.
pub fn inputs(case: &Case) -> Outcome<Value> {
    if case.shape == "sparse" {
        return Ok(Sparse::make(case, &Space::numbered("point", case.size)?)?.text());
    }
    Ok(Given::make(case)?.text())
}

/// One case in one way of `manifest["ways"]`. With `counted` it takes the memory, the counts, the answers
/// to all questions and the checks of all proofs, and gives a proof to be written down if there is one.
/// Otherwise it takes the times.
pub fn run(case: &Case, way: &str, counted: bool, record: &mut Record) -> Outcome<Option<Kept>> {
    if case.shape == "sparse" {
        let points = Space::numbered("point", case.size)?;
        let sparse = Sparse::make(case, &points)?;
        let made = || {
            let (prepare, answer) = nanoseconds(|| sparse.ready(way));
            Ok(Made { answer: answer?, prepare, plan: None, blocks: None, fell: None, asked: None })
        };
        return if counted { count(sparse.fine.len(), made, sparse.family.masses(), None, record) } else { time(sparse.fine.len(), made, None, record).map(|()| None) };
    }
    let given = Rc::new(Given::make(case)?);
    let made = || make(way, &given);
    if counted { count(given.questions(), made, given.law.at(0), Some(&given), record) } else { time(given.questions(), made, Some(&given), record).map(|()| None) }
}

fn time<'a>(questions: usize, make: impl Fn() -> Outcome<Made<'a>>, given: Option<&Given>, record: &mut Record) -> Outcome<()> {
    let first = |made: &Made| nanoseconds(|| (made.answer)(0, &mut Work::default()).map(drop));
    let mut made = make()?;
    let (mut one, done) = first(&made);
    done?;
    if one < LONG.as_nanos() as u64 {
        drop(made);
        made = make()?;
        one = first(&made).0;
    }
    let mut put = |name: &str, time: u64| record.times.entry(name.into()).or_default().push(time);
    put("prepare", made.prepare);
    made.plan.into_iter().for_each(|t| put("plan", t));
    put("one", one);
    // The first of the 100 uses is `one`, so that a way which keeps its answers gets no head start.
    let start = Instant::now();
    let mut done = 1;
    while done < CALLS && start.elapsed() < ENOUGH {
        black_box((made.answer)(done % questions, &mut Work::default())?);
        done += 1;
    }
    if done == CALLS {
        put("hundred", one + start.elapsed().as_nanos() as u64);
    } else {
        record.left_out.insert(format!("hundred: it takes more than {} s; {SAID}", ENOUGH.as_secs()));
    }
    let (Some(asked), Some(given)) = (&made.asked, given) else { return Ok(()) };
    let mut put = |name: &str, time: u64| record.times.entry(name.into()).or_default().push(time);
    let start = Instant::now();
    for q in 0..questions.min(CALLS) {
        let (written, text) = nanoseconds(|| proof(asked, q));
        let text = text?;
        let (read, verdict) = nanoseconds(|| checked(given, q, &text, made.blocks.as_ref()));
        if verdict != ACCEPTED {
            // to say no early takes little time, and that is not the time of a check
            record.left_out.insert(format!("check: {verdict}"));
            return Ok(());
        }
        if q == 0 {
            put("prove", written);
            put("check", read);
        }
        if start.elapsed() > ENOUGH && q + 1 < questions {
            record.left_out.insert(format!("proofs: those for all questions take more than {} s; {SAID}", ENOUGH.as_secs()));
            return Ok(());
        }
    }
    put("proofs", start.elapsed().as_nanos() as u64);
    Ok(())
}

fn count<'a>(questions: usize, make: impl Fn() -> Outcome<Made<'a>>, masses: &[Rational], given: Option<&Given>, record: &mut Record) -> Outcome<Option<Kept>> {
    record.start_kib = crate::bench::peak();
    let made = make()?;
    let mut work = Work::default();
    let mut laws = vec![(made.answer)(0, &mut work)?];
    record.peak_kib = crate::bench::peak();
    for q in 1..questions {
        laws.push((made.answer)(q, &mut Work::default())?);
    }
    let bits = |p: &Rational| p.numer().bits().max(p.denom().bits());
    let longest = masses.iter().chain(laws.iter().flatten().flatten()).map(bits).max().unwrap_or(0);
    let states = made.blocks.as_ref().map_or(work.retained, |blocks| 1 + *blocks.iter().max().expect("a space has a point") as u64);
    let counts = [
        ("proposed", made.blocks.as_ref().map_or(work.proposed, |b| b.len() as u64)),
        ("unique", made.blocks.as_ref().map_or(work.proposed, |b| b.len() as u64)),
        ("scored", work.scored),
        ("retained", states),
        ("multiplications", work.multiplications),
        ("additions", work.additions),
        ("answers", questions as u64),
        ("output", laws.iter().flatten().map(Vec::len).sum::<usize>() as u64),
        ("longest_bits", longest),
    ];
    // `Arrow::then` does not say what it did, and a number that is not known is not there
    let known = |name: &str, n: u64| !["multiplications", "additions"].contains(&name) || work.multiplications + work.additions > 0 && n < u64::MAX;
    record.counts.extend(counts.iter().filter(|(name, n)| known(name, *n)).map(|(name, n)| (name.to_string(), *n)));
    let answer = json!(laws.iter().map(|law| law.as_ref().map(|l| l.iter().map(Rational::to_string).collect::<Vec<_>>())).collect::<Vec<_>>());
    record.answer_sum = Some(sha256(&answer.to_string())?);
    record.answer = Some(answer);
    if let Some(why) = made.fell {
        record.left_out.insert(format!("blocks: {why}; all states were used"));
    }
    let (Some(asked), Some(given)) = (&made.asked, given) else { return Ok(None) };
    let (start, mut kept) = (Instant::now(), None);
    for q in 0..questions {
        let text = proof(asked, q)?;
        let mut verdict = checked(given, q, &text, made.blocks.as_ref());
        let said = text.pointer("/answer/table/rows/0").and_then(Value::as_array).map(|row| row.iter().filter_map(Value::as_str).map(String::from).collect::<Vec<_>>());
        if verdict == ACCEPTED && said != laws[q].as_ref().map(|l| l.iter().map(Rational::to_string).collect()) {
            verdict = "rejected: the proof is about another answer".into();
        }
        if q == 0 {
            kept = Some(Kept { proof: text, blocks: made.blocks.clone() });
        }
        if verdict != ACCEPTED {
            // a proof that the checker cannot do is not known to be wrong
            if verdict.starts_with("rejected") {
                record.checked = Some(format!("question {q}: {verdict}"));
            } else {
                record.left_out.insert(format!("check: {verdict}"));
            }
            break;
        }
        record.checked = Some(ACCEPTED.into());
        if start.elapsed() > ENOUGH && q + 1 < questions {
            record.left_out.insert(format!("check: the proofs of all {questions} questions take more than {} s, so only the first ones were checked", ENOUGH.as_secs()));
            break;
        }
    }
    if kept.as_ref().is_some_and(|k| k.proof.to_string().len() > KEPT) {
        record.left_out.insert(format!("proof: it is longer than {KEPT} bytes and was not written down; `verify` makes it again"));
        kept = None;
    }
    Ok(kept)
}

/// The proof of the first question, and the block of each state if there are fewer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Kept {
    pub proof: Value,
    pub blocks: Option<Vec<usize>>,
}

/// Check a proof that was written down, against the case made again. `false` if it takes more than the
/// checker does, and then nothing is known about it.
pub fn recheck(case: &Case, way: &str, kept: &Kept) -> Outcome<bool> {
    let given = Given::make(case)?;
    if kept.blocks.is_none() && (way != "compiler" && reduce(&given).is_ok() || kept.proof["model"] != Model::Finite(given.model(0)?).to_json()) {
        return refuse(Code::Malformed, "the proof is about another model");
    }
    match checked(&given, 0, &kept.proof, kept.blocks.as_ref()) {
        verdict if verdict == ACCEPTED => Ok(true),
        verdict if verdict.starts_with("not checked") => Ok(false),
        verdict => refuse(Code::Malformed, verdict),
    }
}

// ------------------------------------------------------------------ checks

const WAYS: [&str; 8] = ["arrow", "listed", "indexed", "kept", "compiler", "grouped", "grouped, indexed", "grouped, compiler"];

fn require(holds: bool, what: impl FnOnce() -> String) -> Outcome<()> {
    if holds { Ok(()) } else { refuse(Code::Malformed, format!("a check failed: {}", what())) }
}

/// All ways on small cases, and wrong certificates that have to be refused.
pub fn check() -> Outcome<String> {
    let (mut answers, mut proofs, mut fell) = (0, 0, 0);
    for shape in ["pair", "groups", "repeated", "observed", "chain", "same-support"] {
        for (n, seed) in [(4, 910), (5, 910), (5, 911)] {
            let id = format!("cost/{shape}/n{n}/s{seed}");
            let given = Rc::new(Given::make(&Case::read(&id)?)?);
            let right = by_hand(&given);
            // the last two are not for every question
            for way in WAYS.into_iter().chain(["merged by hand", "one pass"]) {
                let made = match make(way, &given) {
                    Err(why) if why.code == Code::Unsupported && !WAYS.contains(&way) => continue,
                    made => made?,
                };
                // twice and in turns, so that nothing which is kept is given for another question
                for q in (0..given.questions()).chain((0..given.questions()).rev()) {
                    require((made.answer)(q, &mut Work::default())?.as_ref() == Some(&right[q]), || format!("{id}: `{way}` has another answer to question {q}"))?;
                    answers += 1;
                }
                require(made.fell.is_some() == (shape == "same-support" && way.starts_with("grouped")), || format!("{id}: `{way}` says {:?}", made.fell))?;
                fell += usize::from(made.fell.is_some());
                let Some(asked) = &made.asked else { continue };
                for q in 0..given.questions().min(5) {
                    let verdict = checked(&given, q, &proof(asked, q)?, made.blocks.as_ref());
                    require(verdict == ACCEPTED, || format!("{id}: `{way}`: {verdict}"))?;
                    proofs += 1;
                }
            }
        }
    }
    for (n, seed) in [(4, 910), (5, 910), (6, 910)] {
        let (case, points) = (Case::read(&format!("cost/sparse/n{n}/s{seed}"))?, Space::numbered("point", n)?);
        let sparse = Sparse::make(&case, &points)?;
        for q in 0..sparse.fine.len() {
            let found = ["listed", "indexed", "generated", "generated, indexed", "pairs as bits"].map(|way| sparse.ready(way).and_then(|answer| answer(q, &mut Work::default())));
            let [Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)] = &found else { return refuse(Code::Malformed, format!("a check failed: {}: {found:?}", case.id)) };
            require([b, c, d, e].iter().all(|other| *other == a), || format!("{}: filtering and generating differ for question {q}", case.id))?;
            answers += found.len();
        }
    }
    Ok(format!("{answers} answers are right, {proofs} proofs were accepted, {fell} times blocks were refused and all states used, and {} wrong certificates were refused", wrong()?))
}

/// The answers from what the words mean: every path of the chain step by step, and every state.
fn by_hand(given: &Given) -> Vec<Vec<Rational>> {
    let total: Rational = given.masses.iter().sum();
    let one = |q: usize| {
        let mut at: Vec<Rational> = match given.from.get(q) {
            Some(&from) => (0..given.states.size()).map(|x| rat_int((x == from).into())).collect(),
            None => given.masses.iter().map(|m| m / &total).collect(),
        };
        if let Some((step, times)) = &given.step {
            for _ in 0..*times {
                at = (0..at.len()).map(|z| at.iter().enumerate().map(|(x, p)| p * &step.at(x)[z]).sum()).collect();
            }
        }
        let chance = |x: usize, y: usize| match &given.ends[given.end(q)] {
            End::Chances(rows) => rows.at(x)[y].clone(),
            End::Answers(ask) => rat_int((given.answer(ask, x) == y).into()),
        };
        (0..given.outcomes(q)).map(|y| at.iter().enumerate().map(|(x, p)| p * chance(x, y)).sum()).collect()
    };
    (0..given.questions()).map(one).collect()
}

/// One block, weight, output or space is changed, and the answer of the smaller model is made to fit. So
/// `replay` accepts the proof, and only the bridge can refuse it. Gives how many were refused.
fn wrong() -> Outcome<usize> {
    let mut refused = 0;
    for shape in ["pair", "repeated", "observed", "chain"] {
        let given = Given::make(&Case::read(&format!("cost/{shape}/n4/s910"))?)?;
        let good = reduce(&given)?;
        let mut no = |what: &str, given: &Given, small: &Given, blocks: &[usize]| {
            let text = proof(small, 0)?;
            require(matches!(replay(&text), Verdict::Accepted(_)), || format!("{shape}: {what}: the smaller proof should be right by itself"))?;
            let why = bridge(given, 0, &text, blocks);
            refused += 1;
            require(why.is_err(), || format!("{shape}: {what} was accepted"))
        };
        bridge(&given, 0, &proof(&good.given, 0)?, &good.blocks)?;
        let (small, blocks, size) = (&good.given, &good.blocks, good.given.states.size());
        let mut moved = blocks.clone();
        moved[0] = (moved[0] + 1) % size;
        no("a state in another block", &given, small, &moved)?;
        no("a block too many", &given, small, &blocks.iter().map(|b| b + 1).collect::<Vec<_>>())?;
        no("a map for fewer states", &given, small, &blocks[1..])?;
        let mut other = small.clone();
        if other.from.is_empty() {
            other.masses[0] += rat_int(1);
            other.law = Arc::new(reweigh(&Arrow::uniform(&other.states)?, &other.masses)?);
        } else {
            other.from[0] = (other.from[0] + 1) % size;
        }
        no("another weight", &given, &other, blocks)?;
        let mut other = small.clone();
        let table = small.table(0)?;
        let mut rows = table.kernel().rows().to_vec();
        rows[0].rotate_right(1);
        other.ends[0] = End::Chances(Arc::new(Arrow::new(table.source(), table.target(), &rows)?));
        no("another output", &given, &other, blocks)?;
        let named = Space::numbered("z", table.target().size())?;
        other.ends[0] = End::Chances(Arc::new(Arrow::new(table.source(), &named, table.kernel().rows())?));
        require(proof(&other, 0).is_err(), || format!("{shape}: an output with another name was found"))?;
        let mut renamed = given.clone();
        renamed.states = Space::numbered("others", given.states.size())?;
        no("another space", &renamed, small, blocks)?;
        if let Some((step, times)) = &small.step {
            let mut rows = step.kernel().rows().to_vec();
            rows[0].rotate_right(1);
            let mut other = small.clone();
            other.step = Some((Arc::new(Arrow::new(&small.states, &small.states, &rows)?), *times));
            no("another step", &given, &other, blocks)?;
            other.step = Some((step.clone(), times + 1));
            no("one more step", &given, &other, blocks)?;
        }
    }
    Ok(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn given(id: &str) -> Given {
        Given::make(&Case::read(id).unwrap()).unwrap()
    }

    #[test]
    fn all_ways_agree_and_wrong_certificates_are_refused() {
        println!("{}", check().unwrap());
    }

    /// The checker stops at too many products. That is not a proof which was refused.
    #[test]
    fn a_proof_that_is_too_long_is_unknown_and_not_wrong() {
        let case = Case::read("cost/chain/n7/s910").unwrap();
        for (way, done) in [("compiler", false), ("grouped, compiler", true)] {
            let mut record = Record::new(&case.id, way);
            let mut kept = run(&case, way, true, &mut record).unwrap().unwrap();
            assert_eq!((recheck(&case, way, &kept).unwrap(), record.checked.is_some()), (done, done), "{way}");
            kept.proof["answer"]["table"]["rows"][0][0] = json!("2");
            assert!(!done || recheck(&case, way, &kept).is_err());
        }
    }

    /// The answers of a block hold for one law and for what follows from `keep`. Something else has to
    /// be reduced again.
    #[test]
    fn another_question_law_or_domain_is_not_taken_from_old_blocks() {
        let old = given("cost/pair/n5/s910");
        let reduced = reduce(&old).unwrap();
        // another pair can tell two states of a block apart
        let pair = old.keep.pairs[0];
        let other = (0..5).flat_map(|b| (0..b).map(move |a| [a, b])).find(|p| *p != pair).unwrap();
        let ask = Ask { pairs: vec![other], count: false };
        assert!(!ask.follows_from(&old.keep));
        let asked = Given { ends: vec![End::Answers(ask.clone())], ..old.clone() };
        let why = reduce(&asked).err().unwrap();
        assert!(why.why.contains("are in one block and differ"), "{why}");
        // the old proof does not answer it, and with new blocks there is one that does
        let text = proof(&reduced.given, 0).unwrap();
        assert!(bridge(&asked, 0, &text, &reduced.blocks).is_err());
        let again = reduce(&Given { keep: ask, ..asked.clone() }).unwrap();
        bridge(&asked, 0, &proof(&again.given, 0).unwrap(), &again.blocks).unwrap();
        // evidence that changes the masses
        let mut seen = old.clone();
        seen.masses[3] += rat_int(5);
        assert!(bridge(&seen, 0, &text, &reduced.blocks).is_err());
        let again = reduce(&seen).unwrap();
        assert_eq!(again.blocks, reduced.blocks);
        bridge(&seen, 0, &proof(&again.given, 0).unwrap(), &again.blocks).unwrap();
        // more states
        assert!(bridge(&given("cost/pair/n6/s910"), 0, &text, &reduced.blocks).is_err());
        // no way uses blocks for a question that they do not settle
        for way in WAYS.iter().filter(|w| w.starts_with("grouped")) {
            let made = make(way, &Rc::new(asked.clone())).unwrap();
            assert!(made.fell.is_some() && made.blocks.is_none());
            assert_eq!((made.answer)(0, &mut Work::default()).unwrap().unwrap(), by_hand(&asked)[0]);
        }
    }

    /// The same places above 0 and other chances. Only the numbers tell the two states apart.
    #[test]
    fn equal_supports_are_not_equal_rows() {
        let given = given("cost/same-support/n5/s910");
        let rows = chances(&given).unwrap().kernel().rows();
        assert!(rows.iter().flatten().all(|p| *p > Rational::default()));
        let why = reduce(&given).err().unwrap().why;
        assert!(why.starts_with("the last table: the states"), "{why}");
    }

    /// Where the two plain ways say no, and where they do not.
    #[test]
    fn plain_loops_are_only_for_what_they_can_do() {
        let can = |shape: &str, way: &str| make(way, &Rc::new(given(&format!("cost/{shape}/n5/s910")))).map(drop).map_err(|why| why.code);
        for (shape, merge, pass) in [("pair", true, false), ("groups", true, false), ("repeated", true, false), ("observed", true, true), ("same-support", false, true), ("chain", false, false)] {
            assert_eq!((can(shape, "merged by hand"), can(shape, "one pass")), (merge.then_some(()).ok_or(Code::Unsupported), pass.then_some(()).ok_or(Code::Unsupported)), "{shape}");
        }
        // fractions as masses, and one that is too long for 128 bits
        let mut given = given("cost/observed/n4/s910");
        given.masses.iter_mut().enumerate().for_each(|(k, m)| *m = Rational::new((k + 2).into(), (k % 3 + 1).into()));
        given.law = Arc::new(reweigh(&Arrow::uniform(&given.states).unwrap(), &given.masses).unwrap());
        assert_eq!(one_pass(&given).as_ref(), Some(&by_hand(&given)[0]));
        given.masses[0] = BigInt::from(2).pow(127).into();
        assert_eq!(one_pass(&given), None);
    }

    /// If some points are drawn more often, how many are 1 is not a chain by itself.
    #[test]
    fn a_chain_that_does_not_lump_is_done_on_all_states() {
        let one = Rational::new(3.into(), 10.into());
        let given = Rc::new(Given::chain(&[1, 1, 1, 2].map(rat_int), &one, vec![1, 8]).unwrap());
        assert!(reduce(&given).err().unwrap().why.starts_with("the totals of a step for each block: the states 1 and 8"));
        let right = by_hand(&given);
        for way in WAYS {
            let made = make(way, &given).unwrap();
            assert_eq!([0, 1].map(|q| (made.answer)(q, &mut Work::default()).unwrap().unwrap()), [right[0].clone(), right[1].clone()], "{way}");
        }
        assert_ne!(right[0], right[1]);
    }

    /// Masses whose total is above 2^64, and masses that are fractions.
    #[test]
    fn long_numbers_give_the_same_answers() {
        let mut given = given("cost/repeated/n4/s910");
        given.masses.iter_mut().enumerate().for_each(|(k, m)| *m = Rational::new(BigInt::from(7).pow(40) + k, (k + 1).into()));
        given.law = Arc::new(reweigh(&Arrow::uniform(&given.states).unwrap(), &given.masses).unwrap());
        assert!(matches!(Numbers::of(&given.masses), Numbers::Long(_)));
        let (given, right) = (Rc::new(given.clone()), by_hand(&given));
        for way in WAYS {
            let made = make(way, &given).unwrap();
            assert_eq!((0..5).map(|q| (made.answer)(q, &mut Work::default()).unwrap().unwrap()).collect::<Vec<_>>(), right[..5], "{way}");
        }
    }

    #[test]
    fn what_is_too_large_is_refused_before_it_is_made() {
        for id in ["cost/pair/n10/s910", "cost/chain/n10/s910", "cost/sparse/n10/s910"] {
            assert_eq!(inputs(&Case::read(id).unwrap()).unwrap_err().code, Code::TooLarge, "{id}");
        }
        assert!(inputs(&Case::read("cost/pair/n3/s910").unwrap()).is_err());
    }
}
