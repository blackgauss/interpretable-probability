//! The second client: a hidden partition with a rational prior, seen through noisy answers.
//!
//! Somebody sorted a few things into groups. We may ask about pairs, "are these two together?",
//! and each answer is wrong with a known chance. What is the partition, how sure is that, and which
//! pair is worth asking about next?
//!
//! | step | what does it |
//! |---|---|
//! | all partitions, with the chance of each before any answer | [`prior`], a [`Family`] |
//! | what is right for each pair, and then the noise | [`answers`], one function `then` a noisy arrow |
//! | from the answers back to the partitions | `Arrow::invert`, or [`posterior`] for one list of answers |
//! | the number of groups, and the partition with the least expected loss | `inference::decide` |
//! | what one more question is worth | how much less `decide` expects to lose after it, on average |
//!
//! It shares nothing with the clouds. The prior is a real one here, so what comes out is a
//! posterior. A list of answers that cannot happen is in `Inverse::impossible`. The row of the
//! inverse there is only the prior again and means nothing, so it is never shown.

use crate::family::{Budget, Family, Kind, Reach};
use crate::inference::decide;
use crate::plan::{refuse, Code, Outcome, Q};
use crate::record::{Case, Record};
use crate::search;
use iprob::{pushforward, rat_f64, rat_int, Arrow, Information, Measure, Quantity, Rational, Space};
use rand::seq::SliceRandom;
use rand::Rng;
use serde_json::{json, Value};

/// More than all partitions of nine things.
const ALL: Budget = Budget { partitions: 25_000, steps: 1_000_000, bytes: 64 << 20 };

/// Every partition of the things. The first thing starts a group. Each other one joins a group of
/// `s` with weight `s`, or starts one with weight `new`. The order of the things does not matter:
/// a partition has the mass `new` to the number of its groups, times `(s - 1)!` for each group.
pub fn prior<'a>(things: &'a Space, new: &Rational) -> Outcome<Family<'a>> {
    let found = search::partitions(things, &ALL);
    if found.reach.kind != Kind::Exhaustive {
        return refuse(Code::TooLarge, format!("too many partitions of {} things", things.size()));
    }
    let mass = |p: &Information| {
        let mut sizes = vec![0; p.groups()];
        p.group().iter().fold(Rational::from_integer(1.into()), |mass, &block| {
            sizes[block] += 1;
            mass * if sizes[block] == 1 { new.clone() } else { rat_int(sizes[block] - 1) }
        })
    };
    let masses: Vec<Rational> = found.partitions.iter().map(mass).collect();
    Ok(Family::on_partitions(&format!("partition of {}", things.name()), found, &masses)?.0)
}

/// Answers to "are these two together?", one for each pair, each wrong with chance `wrong` on its
/// own. One row for each hypothesis, and one column for each list of answers.
///
/// First the right answers, which are a function of the partition, and then the noise, which knows
/// nothing of partitions. So two partitions with equal right answers have equal rows.
pub fn answers(family: &Family, pairs: &[[usize; 2]], wrong: &Rational) -> Outcome<Arrow> {
    let things = family.space();
    if let Some(bad) = pairs.iter().flatten().find(|&&i| i >= things.size()) {
        return refuse(Code::Malformed, format!("there is no thing number {bad}"));
    }
    let right = rat_int(1) - wrong;
    let mut noise = Arrow::identity(&Space::unit())?;
    for [a, b] in pairs {
        let one = Space::new(&format!("{} ~ {}", things.label(*a), things.label(*b)), &["yes", "no"])?;
        noise = noise.beside(&Arrow::new(&one, &one, &[vec![right.clone(), wrong.clone()], vec![wrong.clone(), right.clone()]])?)?;
    }
    let truth = |k: usize| {
        let group = family.partitions()[k].group();
        pairs.iter().fold(0, |code, &[a, b]| 2 * code + usize::from(group[a] != group[b]))
    };
    Ok(Arrow::function(family.hypotheses(), noise.source(), truth)?.then(&noise)?)
}

/// The family after `seen` was shown, or `None` if it never is.
pub fn posterior<'a>(family: &Family<'a>, model: &Arrow, seen: usize) -> Outcome<Option<Family<'a>>> {
    if model.source() != family.hypotheses() || seen >= model.target().size() {
        return refuse(Code::Malformed, "the answers are not about these partitions, or there is no such answer");
    }
    let chance = Quantity::new(family.hypotheses(), |k| model.at(k)[seen].clone());
    if chance.mean(family.law())? == Rational::default() {
        return Ok(None);
    }
    Ok(Some(family.reweighed(&chance)?))
}

/// Everything about a case but the partitions: what is hidden, what was asked and what was said.
struct Asked {
    things: Space,
    new: Rational,
    wrong: Rational,
    pairs: Vec<[usize; 2]>,
    hidden: Vec<usize>,
    /// The number of the list of answers. The first pair counts most, and "no" is 1.
    seen: usize,
}

fn pairs(n: usize) -> Vec<[usize; 2]> {
    (0..n).flat_map(|a| (a + 1..n).map(move |b| [a, b])).collect()
}

/// The hidden partition comes from the prior, by whole numbers, and the answers from the hidden
/// partition. Five seeds in a row have five chances of a wrong answer, and one of them is 0.
fn draw(case: &Case) -> Outcome<Asked> {
    let mut random = case.random()?;
    let n = case.size;
    let (up, down) = (random.random_range(1..=4u64), random.random_range(1..=3u64));
    let mut hidden = vec![0];
    for i in 1..n {
        let ticket = random.random_range(0..i as u64 * down + up);
        let next = hidden.iter().max().expect("the first is there") + 1;
        hidden.push(if ticket < i as u64 * down { hidden[(ticket / down) as usize] } else { next });
    }
    let mut asked = pairs(n);
    asked.shuffle(&mut random);
    asked.truncate(n.min(6));
    let (bad, of) = [(0, 1), (1, 10), (1, 5), (1, 4), (1, 3)][case.seed as usize % 5];
    let seen = asked.iter().fold(0, |code, &[a, b]| 2 * code + (usize::from(hidden[a] != hidden[b]) ^ usize::from(random.random_range(0..of) < bad)));
    let ratio = |a: u64, b: u64| Rational::new(a.into(), b.into());
    Ok(Asked { things: Space::numbered("thing", n)?, new: ratio(up, down), wrong: ratio(bad, of), pairs: asked, hidden, seen })
}

/// What both ways have to say, with equal text.
struct Says {
    /// The chance of each list of answers.
    chances: Vec<Rational>,
    /// For each list the chance of each partition, or nothing if the list is impossible.
    after: Vec<Option<Vec<Rational>>>,
    /// For each list the chance of each number of groups, from 0 on.
    groups: Vec<Option<Vec<Rational>>>,
    /// After what was seen: the most probable partitions, the ones with the least expected loss, and that loss.
    probable: Vec<Vec<usize>>,
    chosen: Vec<Vec<usize>>,
    loss: Rational,
    /// How much less the expected loss will be after one more answer, for each pair.
    next: Vec<Rational>,
}

impl Says {
    fn json(&self, asked: &Asked) -> Value {
        let list = |row: &[Rational]| row.iter().cloned().map(Q).collect::<Vec<_>>();
        let lists = |rows: &[Option<Vec<Rational>>]| rows.iter().map(|row| row.as_deref().map(list)).collect::<Vec<_>>();
        json!({
            "asked": asked.pairs, "seen": asked.seen, "new": Q(asked.new.clone()), "wrong": Q(asked.wrong.clone()),
            "chances": list(&self.chances), "after": self.after[asked.seen].as_deref().map(list), "groups": lists(&self.groups),
            "most_probable": self.probable, "least_loss": self.chosen, "expected_loss": Q(self.loss.clone()),
            "worth_of_next": list(&self.next),
        })
    }
}

/// The least expected loss after the answer about one more pair, on average over the answers.
///
/// `iprob::value` says the same from a table with the loss of each choice for each partition, and a
/// test compares the two. For six things that took 20 times as long as going through everything,
/// as it goes through all partitions again for each choice.
fn after_one_more(now: &Family, pair: [usize; 2], wrong: &Rational) -> Outcome<Rational> {
    let (model, ones) = (answers(now, &[pair], wrong)?, vec![1; now.space().size()]);
    let chances = now.law().then(&model)?;
    let mut out = Rational::default();
    for (y, chance) in chances.at(0).iter().enumerate() {
        if let Some(then) = posterior(now, &model, y)? {
            let decision = decide(&then, now.partitions(), &ones)?;
            out += chance * &decision.losses[decision.actions[0]];
        }
    }
    Ok(out)
}

/// By the library: one inverse for all lists of answers, and `decide` for the one that was seen.
fn by_library(asked: &Asked) -> Outcome<(Says, u64)> {
    let family = prior(&asked.things, &asked.new)?;
    let model = answers(&family, &asked.pairs, &asked.wrong)?;
    let back = model.invert(family.law())?;
    let p = family.partitions();
    let count: Vec<usize> = p.iter().map(Information::groups).collect();
    let mut after = vec![];
    let mut groups = vec![];
    for y in 0..model.target().size() {
        let row = (!back.impossible.contains(&y)).then(|| back.arrow.at(y).to_vec());
        groups.push(match &row { Some(row) => Some(pushforward(&Measure::new(row)?, &count)), None => None });
        after.push(row);
    }
    let Some(now) = posterior(&family, &model, asked.seen)? else { return refuse(Code::Malformed, "a check failed: what was seen is impossible") };
    let ones = vec![1; asked.things.size()];
    let decision = decide(&now, p, &ones)?;
    let loss = decision.losses[decision.actions[0]].clone();
    let next = pairs(asked.things.size()).into_iter().map(|pair| Ok(&loss - after_one_more(&now, pair, &asked.wrong)?)).collect::<Outcome<_>>()?;
    let written = |some: &[usize]| some.iter().map(|&k| p[k].group().to_vec()).collect();
    let says = Says {
        chances: family.law().then(&model)?.at(0).to_vec(),
        after,
        groups,
        probable: written(&decision.partitions),
        chosen: written(&decision.actions),
        loss,
        next,
    };
    Ok((says, p.len() as u64))
}

/// By going through everything, without a `Family`, an `Arrow` or a list of the library.
///
/// Partitions are all ways to write a group number on each thing, less those where a number comes
/// before a smaller one was used. The loss of a choice is added up over pairs, so it needs only the
/// chance that each pair is together.
fn by_enumeration(asked: &Asked) -> (Says, u64) {
    let n = asked.things.size();
    let zero = Rational::default;
    let written = |mut code: usize| -> Vec<usize> {
        let mut ids = vec![0; n];
        for id in ids.iter_mut().rev() {
            *id = code % n;
            code /= n;
        }
        ids
    };
    let all: Vec<Vec<usize>> = (0..n.pow(n as u32)).map(written).filter(|ids| ids.iter().enumerate().all(|(i, &id)| id <= ids[..i].iter().map(|&k| k + 1).max().unwrap_or(0))).collect();
    let before = |ids: &Vec<usize>| {
        let each = |g: usize| (1..ids.iter().filter(|&&id| id == g).count()).fold(asked.new.clone(), |mass, s| mass * rat_int(s as i64));
        (0..=*ids.iter().max().expect("there is a thing")).map(each).product::<Rational>()
    };
    let masses: Vec<Rational> = all.iter().map(before).collect();
    let total: Rational = masses.iter().sum();
    let said = |ids: &[usize], [a, b]: [usize; 2], no: bool| if (ids[a] != ids[b]) == no { rat_int(1) - &asked.wrong } else { asked.wrong.clone() };
    let m = asked.pairs.len();
    // the part of each partition in each list of answers, and not divided by anything but the total
    let part = |y: usize| -> Vec<Rational> {
        let each = |(ids, mass): (&Vec<usize>, &Rational)| asked.pairs.iter().enumerate().fold(mass / &total, |p, (q, &pair)| p * said(ids, pair, y >> (m - 1 - q) & 1 == 1));
        all.iter().zip(&masses).map(each).collect()
    };
    let parts: Vec<Vec<Rational>> = (0..1usize << m).map(part).collect();
    let chances: Vec<Rational> = parts.iter().map(|row| row.iter().sum()).collect();
    let after: Vec<Option<Vec<Rational>>> = parts.iter().zip(&chances).map(|(row, c)| (*c != zero()).then(|| row.iter().map(|p| p / c).collect())).collect();
    let groups = after.iter().map(|row| {
        row.as_ref().map(|row| {
            let mut out = vec![zero(); n + 1];
            all.iter().zip(row).for_each(|(ids, p)| out[ids.iter().max().unwrap() + 1] += p);
            out
        })
    });
    let some = pairs(n);
    // The loss of each partition under some masses. They need not add to 1.
    let losses = |row: &[Rational]| -> Vec<Rational> {
        let whole: Rational = row.iter().sum();
        let together: Vec<Rational> = some.iter().map(|&[a, b]| all.iter().zip(row).filter(|(ids, _)| ids[a] == ids[b]).map(|(_, p)| p).sum()).collect();
        all.iter().map(|ids| some.iter().zip(&together).map(|(&[a, b], t)| if ids[a] == ids[b] { &whole - t } else { t.clone() }).sum()).collect()
    };
    let now = after[asked.seen].clone().expect("it was seen");
    let expected = losses(&now);
    let least = expected.iter().min().expect("there is one").clone();
    let pick = |keep: &dyn Fn(usize) -> bool| (0..all.len()).filter(|&k| keep(k)).map(|k| all[k].clone()).collect::<Vec<_>>();
    let most = now.iter().max().expect("there is one");
    let one = |&pair: &[usize; 2]| {
        let best = |no| losses(&all.iter().zip(&now).map(|(ids, p)| p * said(ids, pair, no)).collect::<Vec<_>>()).into_iter().min().expect("there is one");
        &least - (best(false) + best(true))
    };
    let next = some.iter().map(one).collect();
    let says = Says { groups: groups.collect(), probable: pick(&|k| now[k] == *most), chosen: pick(&|k| expected[k] == least), loss: least, next, chances, after };
    (says, all.len() as u64)
}

/// One case in one way of `manifest["ways"]["observed"]`. The answers of the two ways have to be equal.
pub fn run(case: &Case, way: &str, record: &mut Record) -> Outcome<()> {
    let asked = draw(case)?;
    if case.size > 7 {
        return refuse(Code::TooLarge, "going through all partitions one by one is only done for up to seven things");
    }
    let (says, unique) = if way == "library" { by_library(&asked)? } else { by_enumeration(&asked) };
    let chosen = &says.chosen[0];
    let torn = pairs(case.size).into_iter().filter(|&[a, b]| (chosen[a] == chosen[b]) != (asked.hidden[a] == asked.hidden[b])).count();
    let blocks = |ids: &[usize]| ids.iter().max().map_or(0, |k| k + 1) as u64;
    let after = says.after[asked.seen].as_deref().unwrap_or_default();
    let long = after.iter().map(|p| p.numer().bits().max(p.denom().bits())).max().unwrap_or(0);
    let counts = [("unique", unique), ("answers", says.chances.len() as u64), ("groups", blocks(chosen)), ("true_groups", blocks(&asked.hidden)), ("longest_bits", long)];
    record.counts.extend(counts.map(|(name, n)| (name.to_string(), n)));
    record.metrics.extend([("expected_loss", rat_f64(&says.loss)), ("loss", torn as f64), ("count_error", blocks(chosen) as f64 - blocks(&asked.hidden) as f64)].map(|(name, x)| (name.to_string(), x)));
    record.weights = Some("posterior".into());
    record.reach = Some(Reach::new(Kind::Exhaustive, "all partitions of the things"));
    record.compared_with = Some(if way == "library" { "enumerated" } else { "library" }.into());
    record.answer = Some(says.json(&asked));
    Ok(())
}

/// Both ways on small cases, every posterior entry by entry, and what cannot happen.
pub fn check() -> Outcome<String> {
    let (mut lists, mut entries, mut impossible) = (0, 0, 0);
    for size in 1..=5 {
        for seed in 900..905 {
            let asked = draw(&Case::read(&format!("observed/pairs/n{size}/s{seed}"))?)?;
            let ((library, _), (slow, _)) = (by_library(&asked)?, by_enumeration(&asked));
            crate::require(library.json(&asked) == slow.json(&asked), &format!("both ways agree for {size} things and seed {seed}"))?;
            crate::require(library.after == slow.after, &format!("every posterior agrees for {size} things and seed {seed}"))?;
            // one list of answers at a time gives the same as the inverse of the whole model
            let family = prior(&asked.things, &asked.new)?;
            let model = answers(&family, &asked.pairs, &asked.wrong)?;
            for (y, row) in slow.after.iter().enumerate() {
                let one = posterior(&family, &model, y)?;
                crate::require(one.map(|f| f.law().at(0).to_vec()) == *row, &format!("list {y} alone, for {size} things and seed {seed}"))?;
                lists += 1;
                entries += row.as_ref().map_or(0, Vec::len);
                impossible += usize::from(row.is_none());
            }
        }
    }
    crate::require(impossible > 0, "some lists of answers are impossible")?;
    Ok(format!("{lists} lists of answers about up to 5 things have the right posterior, {entries} chances in all, and {impossible} of the lists are impossible both ways"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::disagreements;
    use iprob::value;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    #[test]
    fn both_ways_agree() {
        println!("{}", check().unwrap());
    }

    /// Three things and `new` = 1: all together has mass 2, each pair with one apart 1, and all
    /// apart 1. That is 6. One "yes" about 0 and 1 that is right 3 times out of 4 leaves
    /// 3 * 2 + 3 * 1 with the two together and 1 + 1 + 1 without. That is 12.
    #[test]
    fn three_things_by_hand() {
        let things = Space::new("thing", &["a", "b", "c"]).unwrap();
        let family = prior(&things, &r(1, 1)).unwrap();
        // abc, ab/c, ac/b, a/bc, a/b/c
        assert_eq!(family.masses(), [2, 1, 1, 1, 1].map(|m| r(m, 1)));
        let model = answers(&family, &[[0, 1]], &r(1, 4)).unwrap();
        let after = posterior(&family, &model, 0).unwrap().unwrap();
        assert_eq!(after.law().at(0), [6, 3, 1, 1, 1].map(|m| r(m, 12)));
        // the reach is that of the prior, and the numbers of the partitions are too
        assert_eq!((after.reach(), after.partitions()), (family.reach(), family.partitions()));
    }

    /// Being together goes on from pair to pair, so without mistakes "yes, yes, no" about a triangle
    /// never happens. The inverse still has a row there: it is the prior.
    #[test]
    fn answers_that_contradict_each_other_are_impossible_only_without_noise() {
        let things = Space::numbered("thing", 3).unwrap();
        let family = prior(&things, &r(2, 1)).unwrap();
        let triangle = [[0, 1], [1, 2], [0, 2]];
        let model = answers(&family, &triangle, &r(0, 1)).unwrap();
        let back = model.invert(family.law()).unwrap();
        assert_eq!(back.impossible, [1, 2, 4]);
        assert_eq!(back.arrow.at(1), family.law().at(0));
        for y in 0..8 {
            assert_eq!(posterior(&family, &model, y).unwrap().is_none(), back.impossible.contains(&y), "{y}");
        }
        let noisy = answers(&family, &triangle, &r(1, 10)).unwrap();
        assert!(noisy.invert(family.law()).unwrap().impossible.is_empty());
        // and evidence that was impossible once stays so
        let never = Quantity::event(family.hypotheses(), |k| k == 0);
        let sure = family.reweighed(&never).unwrap();
        assert!(posterior(&sure, &model, 7).unwrap().is_none());
    }

    /// Answers that are right half of the time say nothing, and ones that are always wrong say as
    /// much as ones that are always right.
    #[test]
    fn noise_of_one_half_changes_nothing_and_of_one_everything() {
        let things = Space::numbered("thing", 4).unwrap();
        let family = prior(&things, &r(3, 2)).unwrap();
        let some = [[0, 1], [2, 3]];
        let blind = answers(&family, &some, &r(1, 2)).unwrap();
        let (right, wrong) = (answers(&family, &some, &r(0, 1)).unwrap(), answers(&family, &some, &r(1, 1)).unwrap());
        for y in 0..4 {
            assert_eq!(posterior(&family, &blind, y).unwrap().unwrap().law(), family.law());
            let laws = [posterior(&family, &right, y), posterior(&family, &wrong, 3 - y)].map(|f| f.unwrap().map(|f| f.law().clone()));
            assert_eq!(laws[0], laws[1]);
        }
        assert!(answers(&family, &some, &r(3, 2)).is_err() && answers(&family, &some, &r(-1, 2)).is_err());
        assert!(answers(&family, &[[0, 4]], &r(1, 2)).is_err());
        // a model about another prior does not fit, even with as many partitions
        let others = Space::numbered("other thing", 4).unwrap();
        assert!(posterior(&prior(&others, &r(1, 1)).unwrap(), &blind, 0).is_err() && posterior(&family, &blind, 4).is_err());
    }

    /// No question at all leaves the prior, and one more answer never makes the expected loss worse.
    #[test]
    fn one_more_question_is_never_worth_less_than_nothing() {
        for seed in 900..905 {
            let asked = draw(&Case::read(&format!("observed/pairs/n4/s{seed}")).unwrap()).unwrap();
            let next = by_library(&asked).unwrap().0.next;
            assert!(next.len() == 6 && next.iter().all(|w| *w >= Rational::default()));
            // the same by the value of an experiment, with the loss of each choice for each partition
            let family = prior(&asked.things, &asked.new).unwrap();
            let p = family.partitions();
            let table: Vec<Vec<Rational>> = p.iter().map(|one| p.iter().map(|other| -rat_int(disagreements(one, other, &[1; 4]).unwrap() as i64)).collect()).collect();
            let model = answers(&family, &[[1, 3]], &asked.wrong).unwrap();
            assert_eq!(value(&model, family.law(), &table).unwrap(), -after_one_more(&family, [1, 3], &asked.wrong).unwrap());
        }
        let things = Space::numbered("thing", 3).unwrap();
        let family = prior(&things, &r(1, 1)).unwrap();
        let none = answers(&family, &[], &r(1, 5)).unwrap();
        assert_eq!(none.target().size(), 1);
        assert_eq!(posterior(&family, &none, 0).unwrap().unwrap().law(), family.law());
    }
}
