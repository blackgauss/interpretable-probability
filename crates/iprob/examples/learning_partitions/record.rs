//! What a case is called, who may run it, and how results and problems are written down.
//!
//! A case is known by its name alone. `demo/six` is fixed. All others are
//! `FAMILY/SHAPE/nSIZE/sSEED`, such as `cloud/arms3/n500/s900`. One case in one way gives one line
//! of `records.jsonl`, a [`Record`].
//!
//! **Seeds.** Seeds from [`FREE`] on are for tests, training and pilots. The seeds of the full run
//! are in `manifest.json`, and [`Case::allowed`] refuses them until that says `"frozen": true`. Those
//! from [`LATER`] on are for what was compared after the full run, in `later.json`.
//! [`Case::random`] is the only place in this experiment that makes random numbers from a seed, so
//! nobody can get around it by accident.
//!
//! **Numbers.** Exact ones are fractions as text. Floats are only in `metrics`. Nothing here uses
//! `flatten`, `untagged` or `tag`, as numbers inside those cannot be read back.

use crate::family::{Family, Found, Reach};
use crate::plan::{refuse, Code, Named, Outcome, Refusal, Q};
use crate::runner::Status;
use crate::search::{supplied, Supplied};
use iprob::{reweigh, Information, Quantity, Rational, Space};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const FORMAT: &str = "learning_partitions/1";

/// Seeds from here on can be used by everybody at any time.
pub const FREE: u64 = 900;

/// Seeds from here on belong to `later.json`.
pub const LATER: u64 = 3000;

/// What is fixed before the full run. It is built into the program.
pub fn manifest() -> Outcome<Value> {
    Ok(serde_json::from_str(include_str!("manifest.json"))?)
}

/// What was compared after the full run, with ways and cases of its own. It decides no gate.
pub fn later() -> Outcome<Value> {
    Ok(serde_json::from_str(include_str!("later.json"))?)
}

// ------------------------------------------------------------------ cases

/// All families and their shapes. The place in this list is part of what makes the random numbers,
/// so add new ones at the end.
pub const SHAPES: [(&str, &str); 24] = [
    ("demo", "six"),
    // three points: one pair and one point, and all together or all apart
    ("demo", "one-pair"),
    ("demo", "all-or-none"),
    // clouds of points in the plane: spirals with this many arms, and other things
    ("cloud", "arms1"),
    ("cloud", "arms2"),
    ("cloud", "arms3"),
    ("cloud", "arms4"),
    ("cloud", "arms5"),
    ("cloud", "arms2-noisy"),
    ("cloud", "arms3-noisy"),
    ("cloud", "arms2-gap"),
    ("cloud", "arms3-gap"),
    ("cloud", "rings"),
    ("cloud", "rings3"),
    ("cloud", "moons"),
    ("cloud", "disk"),
    // a hidden partition with a rational prior, and noisy answers about pairs
    ("observed", "pairs"),
    // questions for the compiler
    ("cost", "pair"),
    ("cost", "groups"),
    ("cost", "repeated"),
    ("cost", "sparse"),
    ("cost", "observed"),
    ("cost", "chain"),
    ("cost", "same-support"),
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub id: String,
    pub family: &'static str,
    pub shape: &'static str,
    /// How many points are partitioned.
    pub size: usize,
    /// 0 for the demo, which has none.
    pub seed: u64,
}

impl Case {
    pub fn read(id: &str) -> Outcome<Self> {
        let number = |text: &str, sign: char| text.strip_prefix(sign).and_then(|n| n.parse::<u64>().ok());
        let known = |family: &str, shape: &str| SHAPES.iter().find(|s| **s == (family, shape));
        let case = match id.split('/').collect::<Vec<_>>()[..] {
            ["demo", shape] => known("demo", shape).map(|&(family, shape)| Self { id: id.into(), family, shape, size: if shape == "six" { 6 } else { 3 }, seed: 0 }),
            [family, shape, size, seed] if family != "demo" => match (known(family, shape), number(size, 'n'), number(seed, 's')) {
                (Some(&(family, shape)), Some(size @ 1..), Some(seed)) => Some(Self { id: format!("{family}/{shape}/n{size}/s{seed}"), family, shape, size: size as usize, seed }),
                _ => None,
            },
            _ => None,
        };
        match case {
            // one name for one case
            Some(case) if case.id == id => Ok(case),
            _ => refuse(Code::Malformed, format!("there is no case `{id}`")),
        }
    }

    /// No error if the case may be made now.
    pub fn allowed(&self) -> Outcome<()> {
        if self.family == "demo" || self.seed >= FREE {
            return Ok(());
        }
        if manifest()?["frozen"] == json!(true) && cases("confirm")?.contains(&self.id) {
            return Ok(());
        }
        refuse(Code::Unsupported, format!("`{}` is kept back: the manifest is not frozen, or does not have it", self.id))
    }

    /// The random numbers of this case, or an error if it is kept back. Two shapes with one seed
    /// have nothing in common. Draw the case itself from this, always in the same order. The
    /// proposals of `search` take the streams from 1 on.
    pub fn random(&self) -> Outcome<ChaCha8Rng> {
        self.allowed()?;
        let place = SHAPES.iter().position(|s| *s == (self.family, self.shape)).expect("it was read") as u64;
        Ok(ChaCha8Rng::seed_from_u64(self.seed * SHAPES_AT_MOST + place))
    }
}

const SHAPES_AT_MOST: u64 = 1000;

/// The names of all cases of a part of the manifest: `pilot`, `train` or `confirm`. Or of `later`, or
/// those that something there is `taught on`. Naming a case does not make it.
pub fn cases(part: &str) -> Outcome<Vec<String>> {
    let all = match part {
        "pilot" | "train" | "confirm" => manifest()?[part].clone(),
        "later" => later()?["cases"].clone(),
        _ => later()?["taught on"][part].clone(),
    };
    let Some(families) = all.as_object() else {
        return refuse(Code::Malformed, format!("there are no cases `{part}`"));
    };
    let mut out = vec![];
    for (family, some) in families {
        let all = |field: &str| some[field].as_array().cloned().unwrap_or_default();
        let (from, count) = (some["seeds"]["from"].as_u64(), some["seeds"]["count"].as_u64());
        let (Some(from), Some(count)) = (from, count) else {
            return refuse(Code::Malformed, format!("`{part}/{family}` has no seeds"));
        };
        for shape in all("shapes") {
            for size in all("sizes") {
                out.extend((from..from + count).map(|seed| format!("{family}/{}/n{size}/s{seed}", shape.as_str().unwrap_or("?"))));
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ results

/// One line of `records.jsonl`: one case in one way. Everything but `times`, `start_kib`,
/// `peak_kib`, `load` and `left_out` comes out the same when it is done again.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub format: String,
    pub id: String,
    pub way: String,
    pub status: Status,
    /// Always there if the status is not `ok`.
    pub refusal: Option<Refusal>,
    /// How much of what was looked at. Always there if partitions were searched.
    pub reach: Option<Reach>,
    /// `posterior`, `score` or `uniform`. A score is never called a posterior, also not after it
    /// was divided by its total.
    pub weights: Option<String>,
    /// The answer. For a partition its block numbers.
    pub answer: Option<Value>,
    /// The `sha256` of the answer as JSON without spaces.
    pub answer_sum: Option<String>,
    /// The way whose answer this one was compared with, if the two have to be equal.
    pub compared_with: Option<String>,
    /// What the separate check says: `accepted`, or why not.
    pub checked: Option<String>,
    /// Whole numbers, with the names in `counts` of the manifest.
    pub counts: BTreeMap<String, u64>,
    /// Floats, with the names in `metrics` of the manifest. One that is not defined is left out.
    pub metrics: BTreeMap<String, f64>,
    /// Nanoseconds, one for each sample, with the names in `times` of the manifest.
    pub times: BTreeMap<String, Vec<u64>>,
    /// Times that were not taken, and why.
    pub left_out: BTreeSet<String>,
    /// `VmHWM` with the case made, and after one use.
    pub start_kib: Option<u64>,
    pub peak_kib: Option<u64>,
    /// Processes that were running or waiting, over the last minute, at the end.
    pub load: Option<f64>,
}

impl Record {
    pub fn new(id: &str, way: &str) -> Self {
        Self { format: FORMAT.into(), id: id.into(), way: way.into(), status: Status::Ok, ..Self::default() }
    }

    /// The record of a case that has no result.
    pub fn without(id: &str, way: &str, status: Status, why: Refusal) -> Self {
        Self { status, refusal: Some(why), ..Self::new(id, way) }
    }

    /// Whether every name is in the manifest, and what must be there is there.
    pub fn check(&self) -> Outcome<()> {
        let manifest = manifest()?;
        let mut names = self.counts.keys().map(|k| ("counts", k)).chain(self.metrics.keys().map(|k| ("metrics", k))).chain(self.times.keys().map(|k| ("times", k)));
        if let Some((kind, name)) = names.find(|(kind, name)| !manifest[*kind].as_array().is_some_and(|all| all.contains(&json!(name)))) {
            return refuse(Code::Malformed, format!("`{name}` is not among the {kind} of the manifest"));
        }
        if self.weights.as_ref().is_some_and(|w| !["posterior", "score", "uniform"].contains(&w.as_str())) {
            return refuse(Code::Malformed, "the weights are a posterior, a score or uniform");
        }
        if self.format != FORMAT || (self.status == Status::Ok) != self.refusal.is_none() {
            return refuse(Code::Malformed, "another format, or a status without its reason");
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ a problem on its own

/// What the masses of a [`Problem`] are on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MassOn {
    /// Each partition is there once.
    Partitions,
    /// Each entry is where a history ends. Equal ones are added up.
    Histories,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ask {
    /// The chance that two points are together.
    Together([String; 2]),
    /// The chance of so many groups.
    Groups(usize),
    /// The chance that two points are together if there are so many groups.
    TogetherIfGroups([String; 2], usize),
}

/// A small problem with its answers, as one JSON object that can be done again without anything
/// else: `replay FILE`. A partition is the block number of each point, in the order of `points`
/// and numbered as they first appear. Any other numbering is refused.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub format: String,
    pub points: Named,
    pub mass_on: MassOn,
    pub partitions: Vec<Vec<usize>>,
    /// Not negative, and not all 0. They need not add to 1.
    pub masses: Vec<Q>,
    pub reach: Reach,
    /// If there is one, only partitions that join whole blocks of it count.
    pub fine: Option<Vec<usize>>,
    /// For each partition two points of one block of `fine` that it has apart, or `null` if it is
    /// allowed. Empty without `fine`.
    pub separated: Vec<Option<[String; 2]>>,
    pub ask: Vec<Ask>,
    /// One for each question. `null` if it is about something that cannot happen.
    pub answers: Vec<Option<Q>>,
}

impl Problem {
    /// The same problem with `separated` and `answers` worked out again.
    pub fn solved(&self) -> Outcome<Self> {
        if self.format != FORMAT {
            return refuse(Code::Malformed, format!("the format is not `{FORMAT}`"));
        }
        let points = Space::new(&self.points.name, &self.points.labels.iter().map(String::as_str).collect::<Vec<_>>())?;
        let read = |ids: &Vec<usize>| {
            if ids.len() != points.size() {
                return refuse(Code::Malformed, format!("{} block numbers for {} points", ids.len(), points.size()));
            }
            let one = Information::by(&points, |i| ids[i]);
            if one.group() == ids { Ok(one) } else { refuse(Code::Malformed, format!("the blocks in {ids:?} are not numbered as they first appear")) }
        };
        let partitions = self.partitions.iter().map(read).collect::<Outcome<Vec<_>>>()?;
        let masses: Vec<Rational> = self.masses.iter().map(|m| m.0.clone()).collect();
        let found = Found { partitions, reach: self.reach.clone() };
        let (mut family, numbers) = match self.mass_on {
            MassOn::Partitions => Family::on_partitions("partition", found, &masses)?,
            MassOn::Histories => Family::on_histories("partition", found, &masses)?,
        };
        let mut apart = vec![];
        if let Some(fine) = self.fine.as_ref().map(read).transpose()? {
            let Supplied { family: left, refused } = supplied(&family, &fine)?;
            let refused: BTreeMap<usize, [usize; 2]> = refused.into_iter().collect();
            apart = numbers.iter().map(|k| refused.get(k).map(|pair| pair.map(|i| points.label(i)))).collect();
            family = left;
        }
        let (all, p) = (family.hypotheses(), family.partitions());
        let pair = |names: &[String; 2]| -> Outcome<Quantity> {
            let (a, b) = (points.point(&names[0])?, points.point(&names[1])?);
            Ok(Quantity::event(all, |k| p[k].group()[a] == p[k].group()[b]))
        };
        let groups = |n: usize| Quantity::event(all, |k| p[k].groups() == n);
        let answer = |ask: &Ask| -> Outcome<Option<Q>> {
            let chance = match ask {
                Ask::Together(names) => pair(names)?.mean(family.law())?,
                Ask::Groups(n) => groups(*n).mean(family.law())?,
                Ask::TogetherIfGroups(names, n) => {
                    let (pair, groups) = (pair(names)?, groups(*n));
                    if groups.mean(family.law())? == Rational::default() {
                        return Ok(None);
                    }
                    pair.mean(&reweigh(family.law(), &groups)?)?
                }
            };
            Ok(Some(Q(chance)))
        };
        let answers = self.ask.iter().map(answer).collect::<Outcome<_>>()?;
        Ok(Self { separated: apart, answers, ..self.clone() })
    }

    /// Read a problem and hold its answers against ones that are worked out again.
    pub fn replay(text: &str) -> Outcome<Self> {
        let given: Self = serde_json::from_str(text)?;
        let right = given.solved()?;
        if given.separated != right.separated {
            return refuse(Code::Malformed, format!("the points that are torn apart are {}, not {}", json!(right.separated), json!(given.separated)));
        }
        if given.answers != right.answers {
            return refuse(Code::Malformed, format!("the answers are {}, not {}", json!(right.answers), json!(given.answers)));
        }
        Ok(right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_has_one_name() {
        for id in ["demo/six", "cloud/arms3/n500/s900", "cost/same-support/n6/s901", "observed/pairs/n4/s900"] {
            assert_eq!(Case::read(id).unwrap().id, id);
        }
        for id in ["", "demo", "demo/six/n6/s900", "cloud/arms3", "cloud/arms3/n0500/s900", "cloud/arms3/n0/s900", "cloud/pair/n6/s900", "cloud/arms3/n500/s900/x", "cloud/arms3/500/900"] {
            assert!(Case::read(id).is_err(), "{id}");
        }
    }

    #[test]
    fn what_is_kept_back_cannot_be_made() {
        let kept: BTreeSet<String> = cases("confirm").unwrap().into_iter().collect();
        assert!(!kept.is_empty());
        for part in ["pilot", "train", "later", "four and five arms", "one group too"] {
            for id in cases(part).unwrap() {
                let case = Case::read(&id).unwrap();
                assert!(case.seed >= FREE && case.allowed().is_ok() && !kept.contains(&id), "{id}");
            }
        }
        let frozen = manifest().unwrap()["frozen"] == json!(true);
        for id in &kept {
            let case = Case::read(id).unwrap();
            assert!(case.seed < FREE, "{id}");
            assert_eq!((case.allowed().is_ok(), case.random().is_ok()), (frozen, frozen), "{id}");
        }
        assert!(Case::read("cloud/arms2/n500/s899").unwrap().allowed().is_err());
        assert!(cases("spare").is_err());
    }

    #[test]
    fn shapes_and_seeds_have_their_own_numbers() {
        use rand::Rng;
        let ids = ["cloud/arms2/n500/s900", "cloud/arms3/n500/s900", "cloud/arms2/n500/s901", "cost/pair/n6/s900"];
        let draws: BTreeSet<u64> = ids.iter().map(|id| Case::read(id).unwrap().random().unwrap().random()).collect();
        assert_eq!(draws.len(), ids.len());
        assert!(SHAPES.len() < SHAPES_AT_MOST as usize);
    }

    #[test]
    fn a_record_has_only_names_of_the_manifest() {
        let good = Record { counts: [("unique".into(), 3)].into(), metrics: [("ari".into(), 0.5)].into(), weights: Some("score".into()), ..Record::new("demo/six", "generated") };
        good.check().unwrap();
        assert_eq!(serde_json::from_str::<Record>(&json!(good).to_string()).unwrap(), good);
        assert!(Record { counts: [("speed".into(), 3)].into(), ..good.clone() }.check().is_err());
        assert!(Record { metrics: [("unique".into(), 0.5)].into(), ..good.clone() }.check().is_err());
        assert!(Record { weights: Some("belief".into()), ..good.clone() }.check().is_err());
        assert!(Record { status: Status::TimedOut, ..good }.check().is_err());
    }

    fn small() -> Problem {
        Problem {
            format: FORMAT.into(),
            points: Named { name: "point".into(), labels: ["a", "b", "c"].map(String::from).into() },
            mass_on: MassOn::Partitions,
            partitions: vec![vec![0, 0, 0], vec![0, 0, 1], vec![0, 1, 1]],
            masses: [2, 3, 5].map(|n| Q(iprob::rat_int(n))).into(),
            reach: Reach::new(crate::family::Kind::Sampled, "all partitions of three points"),
            fine: Some(vec![0, 0, 1]),
            separated: vec![],
            ask: vec![Ask::Together(["a".into(), "c".into()]), Ask::Groups(2), Ask::TogetherIfGroups(["a".into(), "c".into()], 3)],
            answers: vec![],
        }
    }

    #[test]
    fn a_problem_is_done_again_and_every_change_is_found() {
        let solved = small().solved().unwrap();
        let q = |a: i64, b: i64| Some(Q(Rational::new(a.into(), b.into())));
        // only 2 and 3 are allowed, and three groups cannot happen
        assert_eq!(solved.answers, [q(2, 5), q(3, 5), None]);
        assert_eq!(solved.separated, [None, None, Some(["a".into(), "b".into()])]);
        let good = json!(solved);
        assert_eq!(Problem::replay(&good.to_string()).unwrap(), solved);
        let changes = [
            ("/partitions/1/2", json!(0)),
            ("/partitions/1", json!([1, 1, 0])),
            ("/masses/0", json!("3")),
            ("/masses/0", json!("-2")),
            ("/answers/0", json!("1/5")),
            ("/answers/2", json!("0")),
            ("/separated/2", Value::Null),
            ("/fine/1", json!(1)),
            ("/fine", Value::Null),
            ("/points/labels/2", json!("d")),
            ("/points/labels", json!(["a", "b"])),
            ("/ask/1", json!({ "groups": 1 })),
            ("/format", json!("learning_partitions/0")),
        ];
        for (place, value) in changes {
            let mut bad = good.clone();
            *bad.pointer_mut(place).unwrap() = value.clone();
            assert!(Problem::replay(&bad.to_string()).is_err(), "{place} = {value}");
        }
        // what may be there twice depends on what the mass is on
        let twice = |mass_on| {
            let mut p = Problem { mass_on, ..small() };
            p.partitions[2] = vec![0, 0, 1];
            p.solved()
        };
        assert!(twice(MassOn::Partitions).is_err());
        assert_eq!(twice(MassOn::Histories).unwrap().answers, [q(1, 5), q(4, 5), None]);
    }
}
