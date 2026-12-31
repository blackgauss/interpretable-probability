//! Partitions of one space, each with a mass.
//!
//! Three spaces are easy to mix up, so each has its own place here:
//!
//! | space | its points | where it is |
//! |---|---|---|
//! | what was observed | the things to be grouped | `information.space()` |
//! | a quotient of it | the blocks of one partition of them | [`Quotient::blocks`] |
//! | the hypotheses | whole partitions, numbered from 0 | [`Family::hypotheses`] |
//!
//! A partition is an [`Information`]: one block number for each point, and the space it is about.
//! Blocks are numbered as they first appear, so equal partitions have equal numbers. The numbers
//! are kept once, and nothing here keeps a second form of them.
//!
//! **Order and ties.** The partitions of a [`Family`] are in the order of their block numbers, read
//! as lists: the single block is first and all points apart come last. The order in which they were
//! found does not matter. Wherever several are equally good, [`largest`] gives all of them in this
//! order, and the first one is taken. With other names for the points another one can be first, but
//! the set of those that tie is the same.
//!
//! This file knows nothing of where partitions and masses come from. A mass is any number that is
//! not negative. It is a posterior only if somebody made it as a prior times a likelihood.

use iprob::{pushforward, reweigh, Arrow, Error, Information, Measure, Rational, Result, Space, Values};
use iprob_symmetry::quotient::{compose, factor, Factored};
use iprob_symmetry::Partition;
use serde::{Deserialize, Serialize};

/// What a search may use. It stops before it goes over one of these.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    /// Different partitions that are kept.
    pub partitions: usize,
    /// Block numbers that are written or compared.
    pub steps: u64,
    /// Memory for the partitions that are kept.
    pub bytes: usize,
}

/// Which part of a [`Budget`] ended a search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Limit {
    Partitions,
    Steps,
    Bytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Every partition of the domain is there. Only what lists the domain itself may say this.
    Exhaustive,
    /// They were drawn or proposed. There may be others.
    Sampled,
    /// The search ended at a limit. There may be others.
    Stopped(Limit),
}

/// How much of what was looked at.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reach {
    pub kind: Kind,
    /// What was to be looked at, in a few words that can follow "of", such as `all coarsenings of
    /// the greedy partition`. A smaller domain is another question.
    pub domain: String,
}

impl Reach {
    pub fn new(kind: Kind, domain: &str) -> Self {
        Self { kind, domain: domain.into() }
    }

    /// What may be said about the best one that was found.
    pub fn best(&self) -> String {
        match self.kind {
            Kind::Exhaustive => format!("the best of {}", self.domain),
            Kind::Sampled => format!("the best that was proposed, out of {}; there may be better ones", self.domain),
            Kind::Stopped(limit) => format!("the best before the search stopped at its limit of {}, out of {}; there may be better ones", match limit {
                Limit::Partitions => "partitions",
                Limit::Steps => "steps",
                Limit::Bytes => "memory",
            }, self.domain),
        }
    }
}

/// Partitions of one space without any mass yet, and how much was looked at to find them.
#[derive(Clone, Debug)]
pub struct Found<'a> {
    pub partitions: Vec<Information<'a>>,
    pub reach: Reach,
}

/// The blocks of a partition as a space of their own.
///
/// This is not `Information::shows`. That one names a block by three of its points and a count, so
/// two different partitions can give equal spaces. Here every point is named, so if the spaces are
/// equal, the blocks are. The space can be that of the blocks of another quotient, so what was
/// joined can be joined again.
#[derive(Clone, Debug)]
pub struct Quotient<'a> {
    fine: Information<'a>,
    blocks: Space,
}

impl<'a> Quotient<'a> {
    pub fn new(fine: Information<'a>) -> Result<Self> {
        let space = fine.space();
        let mut labels = vec![String::new(); fine.groups()];
        for (i, &block) in fine.group().iter().enumerate() {
            // Quoted if it could be taken for more than one point, as the blocks of blocks could.
            let label = space.label(i);
            let label = if label.contains(['|', '"']) { format!("{label:?}") } else { label };
            if !labels[block].is_empty() {
                labels[block] += " | ";
            }
            labels[block] += &label;
        }
        let blocks = Space::new(&format!("blocks of {}", space.name()), &labels.iter().map(String::as_str).collect::<Vec<_>>())?;
        Ok(Self { fine, blocks })
    }

    pub fn fine(&self) -> &Information<'a> {
        &self.fine
    }

    pub fn blocks(&self) -> &Space {
        &self.blocks
    }

    /// How many points of the space of [`Quotient::fine`] each block has.
    pub fn sizes(&self) -> Vec<u64> {
        let mut sizes = vec![0; self.fine.groups()];
        self.fine.group().iter().for_each(|&block| sizes[block] += 1);
        sizes
    }

    /// A partition of the blocks as one of the points. `compose` puts numbers on numbers and only
    /// looks at how many there are, so the space is compared first.
    pub fn lift(&self, coarse: &Information) -> Result<Information<'a>> {
        same_space(coarse.space(), &self.blocks, "the partition is not one of these blocks")?;
        let both = compose(&blocks(&self.fine), &blocks(coarse)).map_err(|why| Error::Malformed(why.to_string()))?;
        Ok(Information::by(self.fine.space(), |i| both.ids()[i]))
    }
}

/// The same partition for the functions of `iprob_symmetry`, which know no names.
fn blocks(known: &Information) -> Partition {
    Partition::by(known.group().len(), |i| known.group()[i])
}

fn same_space(got: &Space, want: &Space, what: &str) -> Result<()> {
    if std::ptr::eq(got, want) || got == want {
        return Ok(());
    }
    Err(Error::Malformed(format!("{what}: `{}` is not the space `{}` with the same points in the same order", got.name(), want.name())))
}

/// Two points that `fine` has together and `coarse` has not, or nothing if `coarse` only joins
/// blocks of `fine`. The first point is the first one of its block, and the second is the first
/// point of the space that is apart from it.
pub fn separated(fine: &Information, coarse: &Information) -> Result<Option<[usize; 2]>> {
    if fine.tells(coarse)? {
        return Ok(None);
    }
    let rows: Vec<Vec<usize>> = coarse.group().iter().map(|&block| vec![block]).collect();
    match factor(&rows, &blocks(fine)) {
        Ok(Factored::Differs(witness)) => Ok(Some(witness.points)),
        _ => unreachable!("`tells` said that there is such a pair"),
    }
}

/// The places of the largest value, in order. The first one is the answer, and the others tie with
/// it. For the smallest value give each one as a `std::cmp::Reverse`.
pub fn largest<T: Ord>(values: &[T]) -> Vec<usize> {
    let most = values.iter().max();
    (0..values.len()).filter(|&k| Some(&values[k]) == most).collect()
}

/// Different partitions of one space, in the order above, each with a mass. Mass is always on
/// partitions here. Mass on the ways to get to them has to be added up first, by
/// [`Family::on_histories`].
#[derive(Clone, Debug)]
pub struct Family<'a> {
    hypotheses: Space,
    partitions: Vec<Information<'a>>,
    masses: Vec<Rational>,
    law: Arrow,
    reach: Reach,
}

impl<'a> Family<'a> {
    /// A mass for each of some different partitions. One that is there twice is refused: then the
    /// masses may belong to histories, or a uniform law would count it twice. Also gives the
    /// number that each partition got.
    pub fn on_partitions(name: &str, found: Found<'a>, masses: &[Rational]) -> Result<(Self, Vec<usize>)> {
        let given = found.partitions.len();
        let (family, numbers) = Self::on_histories(name, found, masses)?;
        if family.partitions.len() < given {
            let twice = (0..given).find(|&k| numbers[..k].contains(&numbers[k])).expect("two of them are one");
            return Err(Error::Malformed(format!("partition {twice} is there already; mass on histories has to be added up")));
        }
        Ok((family, numbers))
    }

    /// A mass for each history, which goes to the partition where it ends. Histories that end at
    /// the same one are added up. Also gives the number of the partition of each history.
    ///
    /// For a uniform law on what was found, first bring it down to different partitions, and then
    /// give each the mass 1 by [`Family::on_partitions`]. Here each would count as often as it was
    /// found.
    ///
    /// `name` is that of the space of hypotheses. They are only numbered, so give two families
    /// that are used together two names. Otherwise a quantity about the one fits the other.
    pub fn on_histories(name: &str, ends: Found<'a>, masses: &[Rational]) -> Result<(Self, Vec<usize>)> {
        let Found { partitions, reach } = ends;
        if masses.len() != partitions.len() {
            return Err(Error::SizeMismatch { got: masses.len(), want: partitions.len() });
        }
        // before adding up, as a sum can hide it
        if masses.iter().any(|m| *m < Rational::default()) {
            return Err(Error::NegativeWeight);
        }
        for one in &partitions {
            same_space(one.space(), partitions[0].space(), "the partitions are not of one space")?;
        }
        let mut order: Vec<usize> = (0..partitions.len()).collect();
        order.sort_by_key(|&k| partitions[k].group());
        let (mut numbers, mut firsts) = (vec![0; order.len()], Vec::<usize>::new());
        for k in order {
            if firsts.last().is_none_or(|&first| partitions[first].group() != partitions[k].group()) {
                firsts.push(k);
            }
            numbers[k] = firsts.len() - 1;
        }
        let mut partitions: Vec<Option<Information>> = partitions.into_iter().map(Some).collect();
        let distinct: Vec<Information> = firsts.iter().map(|&k| partitions[k].take().expect("each is taken once")).collect();
        let hypotheses = Space::numbered(name, distinct.len())?;
        let masses = pushforward(&Measure::from_weights_unchecked(masses.to_vec()), &numbers);
        let law = reweigh(&Arrow::uniform(&hypotheses)?, &masses)?;
        Ok((Self { hypotheses, partitions: distinct, masses, law, reach }, numbers))
    }

    /// The same partitions with their masses multiplied by these weights, such as a likelihood, or
    /// an event for what is allowed. Nothing is renumbered, so what is excluded stays there with
    /// mass 0. Refused if no mass is left: nothing follows from what cannot happen.
    pub fn reweighed(&self, weights: &(impl Values + ?Sized)) -> Result<Self> {
        let law = reweigh(&self.law, weights)?;
        let masses = self.masses.iter().zip(weights.on(&self.hypotheses)?).map(|(m, w)| m * w).collect();
        Ok(Self { masses, law, ..self.clone() })
    }

    /// The space that is partitioned.
    pub fn space(&self) -> &'a Space {
        self.partitions[0].space()
    }

    /// The numbers of the partitions as a space, for a `Quantity` or an `Information` about them.
    pub fn hypotheses(&self) -> &Space {
        &self.hypotheses
    }

    pub fn partitions(&self) -> &[Information<'a>] {
        &self.partitions
    }

    /// What was given, added up and not divided by the total.
    pub fn masses(&self) -> &[Rational] {
        &self.masses
    }

    /// The masses divided by their total.
    pub fn law(&self) -> &Arrow {
        &self.law
    }

    pub fn reach(&self) -> &Reach {
        &self.reach
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::partitions;
    use iprob::{rat_int, Quantity};

    const ALL: Budget = Budget { partitions: 1000, steps: 100_000, bytes: 1 << 20 };

    fn of<'a>(space: &'a Space, ids: &[&[usize]]) -> Found<'a> {
        Found { partitions: ids.iter().map(|ids| Information::by(space, |i| ids[i])).collect(), reach: Reach::new(Kind::Sampled, "a few") }
    }

    fn whole(masses: &[i64]) -> Vec<Rational> {
        masses.iter().map(|&m| rat_int(m)).collect()
    }

    /// Twelve points in two blocks. The first three points and the sizes of the blocks are the
    /// same in both partitions, and `shows` has nothing else.
    #[test]
    fn a_quotient_names_every_point() {
        let space = Space::numbered("p", 12).unwrap();
        let one = Information::by(&space, |i| [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1][i]);
        let other = Information::by(&space, |i| [0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0][i]);
        assert_ne!(one, other);
        assert_eq!(one.shows(), other.shows());
        let [one, other] = [one, other].map(|p| Quotient::new(p).unwrap());
        assert_ne!(one.blocks(), other.blocks());
        let joined = Information::nothing(one.blocks());
        assert_eq!(one.lift(&joined).unwrap(), Information::nothing(&space));
        assert!(other.lift(&joined).is_err());
        assert_eq!(one.sizes(), [6, 6]);
        assert_eq!(one.fine().groups(), 2);
        // points whose names together look like those of others
        let odd = Space::new("odd", &["a", "b | c", "a | b", "c", "d |", "e", "d", "| e"]).unwrap();
        let names = |ids: [usize; 8]| Quotient::new(Information::by(&odd, |i| ids[i])).unwrap().blocks().clone();
        let four = names([0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!([0, 1, 2, 3].map(|k| four.label(k)), ["a | \"b | c\"", "\"a | b\" | c", "\"d |\" | e", "d | \"| e\""]);
    }

    #[test]
    fn blocks_can_be_joined_again() {
        let space = Space::numbered("p", 6).unwrap();
        let first = Quotient::new(Information::by(&space, |i| i / 2)).unwrap();
        let second = Quotient::new(Information::by(first.blocks(), |i| i / 2)).unwrap();
        assert_eq!((second.sizes(), second.blocks().label(0)), (vec![2, 1], "\"0 | 1\" | \"2 | 3\"".into()));
        let one = Information::nothing(second.blocks());
        assert_eq!(first.lift(&second.lift(&one).unwrap()).unwrap(), Information::nothing(&space));
        assert_eq!(first.lift(second.fine()).unwrap(), Information::by(&space, |i| i / 4));
        assert!(first.lift(&one).is_err());
    }

    /// For every partition of five points and all partitions of its blocks.
    #[test]
    fn lifting_gives_what_filtering_finds_in_the_same_order() {
        let space = Space::numbered("p", 5).unwrap();
        let all = partitions(&space, &ALL).partitions;
        for fine in &all {
            let quotient = Quotient::new(fine.clone()).unwrap();
            let coarse = partitions(quotient.blocks(), &ALL).partitions;
            let lifted: Vec<_> = coarse.iter().map(|p| quotient.lift(p).unwrap()).collect();
            assert_eq!(lifted, all.iter().filter(|p| fine.tells(p).unwrap()).cloned().collect::<Vec<_>>());
            // the same by two functions one after the other, which know their names
            let first = Arrow::function(&space, quotient.blocks(), |i| fine.group()[i]).unwrap();
            for (p, lifted) in coarse.iter().zip(&lifted) {
                assert_eq!(Information::after(&first.then(&p.arrow().unwrap()).unwrap()).unwrap(), *lifted);
            }
        }
    }

    #[test]
    fn a_refusal_shows_the_first_pair_that_is_torn_apart() {
        let space = Space::numbered("p", 5).unwrap();
        let all = partitions(&space, &ALL).partitions;
        let mut refused = 0;
        for fine in &all {
            for coarse in &all {
                let together = |p: &Information, a: usize, b: usize| p.group()[a] == p.group()[b];
                let torn = (0..5).flat_map(|b| (0..b).map(move |a| [a, b])).find(|&[a, b]| together(fine, a, b) && !together(coarse, a, b));
                let found = separated(fine, coarse).unwrap();
                assert_eq!(found.map(|p| p[1]), torn.map(|p| p[1]));
                assert!(found.is_none_or(|[a, b]| a < b && together(fine, a, b) && !together(coarse, a, b)));
                refused += usize::from(found.is_some());
            }
        }
        assert!(refused > 1000, "only {refused} were refused");
        let other = Space::numbered("q", 5).unwrap();
        assert!(separated(&all[0], &Information::nothing(&other)).is_err());
    }

    #[test]
    fn mass_on_histories_is_added_up_and_mass_on_partitions_is_not() {
        let space = Space::numbered("p", 3).unwrap();
        let ids: [&[usize]; 4] = [&[0, 1, 2], &[0, 0, 1], &[0, 1, 2], &[0, 0, 0]];
        let (family, numbers) = Family::on_histories("h", of(&space, &ids), &whole(&[1, 2, 3, 4])).unwrap();
        assert_eq!(numbers, [2, 1, 2, 0]);
        assert_eq!(family.masses(), whole(&[4, 2, 4]));
        assert_eq!(family.law().at(0), [4, 2, 4].map(|n| rat_int(n) / rat_int(10)));
        assert_eq!(largest(family.law().at(0)), [0, 2]);
        let why = Family::on_partitions("h", of(&space, &ids), &whole(&[1, 2, 3, 4])).unwrap_err().to_string();
        assert!(why.contains("partition 2 is there already"), "{why}");
        // one mass for each partition, and not for each way to it
        let distinct = Found { partitions: family.partitions().to_vec(), reach: family.reach().clone() };
        let (uniform, _) = Family::on_partitions("h", distinct, &whole(&[1, 1, 1])).unwrap();
        assert_eq!(uniform.law(), &Arrow::uniform(uniform.hypotheses()).unwrap());
        let (often, _) = Family::on_histories("h", of(&space, &ids), &whole(&[1; 4])).unwrap();
        assert_ne!(often.law(), uniform.law());
    }

    #[test]
    fn masses_that_make_no_law_are_refused() {
        let space = Space::numbered("p", 3).unwrap();
        let two: [&[usize]; 2] = [&[0, 0, 0], &[0, 0, 1]];
        let on = |ids: &[&[usize]], masses: &[i64]| Family::on_histories("h", of(&space, ids), &whole(masses)).map(|f| f.0);
        assert_eq!(on(&two, &[1, -1]).unwrap_err(), Error::NegativeWeight);
        assert!(on(&two, &[0, 0]).is_err());
        assert_eq!(on(&two, &[1]).unwrap_err(), Error::SizeMismatch { got: 1, want: 2 });
        assert!(on(&[], &[]).is_err());
        // the sum would hide it
        assert_eq!(on(&[two[0], two[0]], &[3, -1]).unwrap_err(), Error::NegativeWeight);
        // the same numbers on another space are another partition
        let other = Space::numbered("q", 3).unwrap();
        let mut mixed = of(&space, &two[..1]);
        mixed.partitions.push(Information::nothing(&other));
        assert!(Family::on_histories("h", mixed, &whole(&[1, 1])).is_err());

        let family = on(&two, &[1, 2]).unwrap();
        let only = family.reweighed(&whole(&[0, 5])).unwrap();
        assert_eq!((only.masses(), only.law().at(0)), (&whole(&[0, 10])[..], &whole(&[0, 1])[..]));
        assert_eq!(only.partitions(), family.partitions());
        assert!(family.reweighed(&whole(&[0, 0])).is_err() && family.reweighed(&whole(&[1, -1])).is_err());
        let elsewhere = Space::numbered("g", 2).unwrap();
        assert!(family.reweighed(&Quantity::event(&elsewhere, |_| true)).is_err());
        assert!(family.reweighed(&Quantity::event(family.hypotheses(), |_| true)).unwrap().law() == family.law());
    }

    /// The order of what is given never matters. Other names for the points can change which one is
    /// first, and never which ones tie.
    #[test]
    fn ties_are_the_same_set_under_other_names() {
        let space = Space::numbered("p", 4).unwrap();
        let all = partitions(&space, &ALL);
        let mass = |p: &Information| rat_int([0, 1, 3, 3, 2][p.groups()]);
        let masses: Vec<_> = all.partitions.iter().map(mass).collect();
        let (family, _) = Family::on_partitions("h", all.clone(), &masses).unwrap();
        let best = |f: &Family| largest(f.masses()).into_iter().map(|k| f.partitions()[k].group().to_vec()).collect::<Vec<_>>();
        let mut turned = all.clone();
        turned.partitions.reverse();
        let (again, numbers) = Family::on_partitions("h", turned, &masses.iter().rev().cloned().collect::<Vec<_>>()).unwrap();
        assert_eq!((again.partitions(), again.law()), (family.partitions(), family.law()));
        assert_eq!(numbers, (0..15).rev().collect::<Vec<_>>());
        assert_eq!(best(&family).len(), 7 + 6);

        // masses that do depend on the points
        let odd = |p: &Information| rat_int(if p.group() == [0, 0, 1, 2] || p.group() == [0, 1, 1, 2] { 2 } else { 1 });
        let masses: Vec<_> = all.partitions.iter().map(odd).collect();
        let (family, _) = Family::on_partitions("h", all.clone(), &masses).unwrap();
        let to = [1, 3, 0, 2];
        let moved = |p: &[usize]| Information::by(&space, |i| p[to.iter().position(|&t| t == i).unwrap()]);
        let other = Found { partitions: all.partitions.iter().map(|p| moved(p.group())).collect(), reach: all.reach };
        let (other, _) = Family::on_partitions("h", other, &masses).unwrap();
        let mut there: Vec<_> = best(&family).iter().map(|p| moved(p).group().to_vec()).collect();
        assert_ne!(there, best(&other)); // the other one is first now
        there.sort();
        assert_eq!(there, best(&other));
    }

    #[test]
    fn a_part_is_never_called_the_whole() {
        let says = |kind| Reach::new(kind, "all partitions of p").best();
        assert_eq!(says(Kind::Exhaustive), "the best of all partitions of p");
        for kind in [Kind::Sampled, Kind::Stopped(Limit::Partitions), Kind::Stopped(Limit::Steps), Kind::Stopped(Limit::Bytes)] {
            assert!(says(kind).contains("there may be better ones"));
        }
    }

    #[test]
    fn all_of_the_largest_are_there_and_in_order() {
        assert_eq!(largest(&[1, 3, 2, 3]), [1, 3]);
        assert_eq!(largest(&[5, 1, 1].map(std::cmp::Reverse)), [1, 2]);
        assert!(largest::<u8>(&[]).is_empty());
    }
}
