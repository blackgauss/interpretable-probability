//! Which points belong together, how sure is that, and what can be worked out without looking at
//! every partition?
//!
//! ```bash
//! cargo build --release -p iprob --example compile_exactly                       # some checks ask it
//! cargo run --release -p iprob --example learning_partitions -- demo             # six points, five partitions
//! cargo run --release -p iprob --example learning_partitions -- check            # every part against slower ways
//! cargo run --release -p iprob --example learning_partitions -- pilot DIR        # small, into a new directory
//! cargo run --release -p iprob --example learning_partitions -- run DIR          # everything, into a new directory
//! cargo run --release -p iprob --example learning_partitions -- verify DIR       # check a run
//! cargo run --release -p iprob --example learning_partitions -- cases PART       # the cases of `pilot`, `train` or `confirm`
//! cargo run --release -p iprob --example learning_partitions -- one CASE WAY     # one case again, as JSON
//! cargo run --release -p iprob --example learning_partitions -- replay FILE      # a problem with its answers
//! ```
//!
//! The files are in four layers, and a test reads their source to see that they stay apart:
//!
//! | layer | files | may use |
//! |---|---|---|
//! | primitives | `iprob` and `iprob_symmetry`, as they are | |
//! | inference over partitions | `family.rs`, `inference.rs`, `search.rs` | the primitives and each other |
//! | clients | `fragments.rs`, `observations.rs` | all above |
//! | compiler | `compiler.rs` and the files of `compile_exactly` | all above, but no client |
//!
//! `record.rs` has the names of cases and the formats, `bench.rs` runs them and `oracle.rs` checks.

// Not all of these are built yet. The owner of a file takes its `allow` away once it is, so that
// what nobody uses is found.
#[allow(dead_code)]
mod bench;
#[allow(dead_code)]
mod compiler;
#[allow(dead_code)]
mod family;
#[allow(dead_code)]
mod fragments;
#[allow(dead_code)]
mod inference;
#[allow(dead_code)]
mod observations;
#[allow(dead_code)]
mod oracle;
#[allow(dead_code)]
mod record;
#[allow(dead_code)]
mod search;

// The files of the compiler, as they are. They call each other `crate::plan` and so on, so they
// have to keep these names here. Only its `bench` has another one.
#[allow(dead_code)]
#[path = "../compile_exactly/expr.rs"]
mod expr;
#[allow(dead_code)]
#[path = "../compile_exactly/finite.rs"]
mod finite;
#[allow(dead_code)]
#[path = "../compile_exactly/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
#[path = "../compile_exactly/neural.rs"]
mod neural;
#[allow(dead_code)]
#[path = "../compile_exactly/plan.rs"]
mod plan;
#[allow(dead_code)]
#[path = "../compile_exactly/repeat.rs"]
mod repeat;
#[allow(dead_code)]
#[path = "../compile_exactly/bench.rs"]
mod runner;
#[allow(dead_code)]
#[path = "../compile_exactly/verify.rs"]
mod verify;

use family::{largest, separated, Budget, Family, Found, Kind, Quotient, Reach};
use iprob::{pushforward, reweigh, Information, Quantity, Rational, Space};
use plan::{refuse, Code, Named, Outcome, Refusal, Q};
use record::{Ask, Case, MassOn, Problem, Record, FORMAT};
use serde_json::json;
use std::path::Path;

const USAGE: &str = "say `demo`, `check`, `pilot DIR`, `run DIR`, `verify DIR`, `cases PART`, `one CASE WAY` or `replay FILE`";

fn main() -> Outcome<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["demo"] => demo(),
        ["check"] => check(),
        ["pilot", directory] => bench::run(Path::new(directory), true),
        ["run", directory] => bench::run(Path::new(directory), false),
        ["verify", directory] => oracle::verify(Path::new(directory)),
        ["cases", part] => {
            record::cases(part)?.iter().for_each(|id| println!("{id}"));
            Ok(())
        }
        ["one", id, way] => bench::one(id, way),
        ["replay", file] => replay(Path::new(file)),
        // What a run starts for each of its measurements.
        ["measure", id, way] => bench::measure(id, way),
        _ => refuse(Code::Malformed, USAGE),
    }
}

/// The errors of the symmetry package, for `?`.
impl From<iprob_symmetry::Error> for Refusal {
    fn from(why: iprob_symmetry::Error) -> Self {
        Self { code: Code::Malformed, why: why.to_string() }
    }
}

/// An error unless `holds`. For checks that have to pass.
fn require(holds: bool, what: &str) -> Outcome<()> {
    if holds { Ok(()) } else { refuse(Code::Malformed, format!("a check failed: {what}")) }
}

/// Check every part. One that fails or is not there does not stop the others.
fn check() -> Outcome<()> {
    let parts = [
        ("demo", demo_check as fn() -> Outcome<String>),
        ("oracle", oracle::check),
        ("observations", observations::check),
        ("fragments", fragments::check),
        ("compiler", compiler::check),
    ];
    let mut bad = vec![];
    for (name, check) in parts {
        match check() {
            Ok(what) => println!("{name}: {what}"),
            Err(why) => {
                println!("{name}: NOT PASSED: {why}");
                bad.push(name);
            }
        }
    }
    if bad.is_empty() { Ok(()) } else { refuse(Code::Unsupported, format!("not passed: {}", bad.join(", "))) }
}

/// Solve a problem again, by the library and then by the separate check.
fn replay(file: &Path) -> Outcome<()> {
    let problem = Problem::replay(&std::fs::read_to_string(file)?)?;
    println!("{}", json!(problem.answers));
    oracle::agrees(&problem)
}

// ------------------------------------------------------------------ the demo

/// More than enough for all partitions of nine points.
const ENOUGH: Budget = Budget { partitions: 25_000, steps: 10_000_000, bytes: 64 << 20 };

/// Six things in three fragments, `ab | cd | ef`.
fn six() -> Outcome<(Space, Vec<usize>)> {
    Ok((Space::new("point", &["a", "b", "c", "d", "e", "f"])?, vec![0, 0, 1, 1, 2, 2]))
}

/// The masses of the demo in the order of a family: abcdef, abcd/ef, abef/cd, ab/cdef, ab/cd/ef.
const MASSES: [i64; 5] = [5, 2, 3, 4, 1];

/// All partitions that join whole fragments, by listing those of the three fragments.
fn generated<'a>(quotient: &Quotient<'a>) -> Outcome<Found<'a>> {
    let found = search::partitions(quotient.blocks(), &ENOUGH);
    let partitions = found.partitions.iter().map(|p| quotient.lift(p)).collect::<iprob::Result<_>>()?;
    Ok(Found { partitions, reach: Reach::new(found.reach.kind, "all ways to join whole fragments") })
}

/// The same from all partitions of the points, and how many were refused.
fn filtered<'a>(greedy: &Information<'a>) -> Outcome<(Found<'a>, usize)> {
    let mut found = search::partitions(greedy.space(), &ENOUGH);
    let all = found.partitions.len();
    let mut kept = vec![];
    for candidate in found.partitions {
        if greedy.tells(&candidate)? {
            kept.push(candidate);
        }
    }
    found.partitions = kept;
    let refused = all - found.partitions.len();
    Ok((found, refused))
}

/// A partition as text, such as `ab / cd / ef`.
fn text(p: &Information) -> String {
    let mut out = vec![String::new(); p.groups()];
    p.group().iter().enumerate().for_each(|(i, &block)| out[block] += &p.space().label(i));
    out.join(" / ")
}

fn whole(masses: &[i64]) -> Vec<Rational> {
    masses.iter().map(|&m| iprob::rat_int(m)).collect()
}

fn demo() -> Outcome<()> {
    let (points, fragments) = six()?;
    let greedy = Information::by(&points, |i| fragments[i]);
    let quotient = Quotient::new(greedy.clone())?;
    println!("Six points in three fragments: {}. Which fragments belong together?\n", text(&greedy));

    let found = generated(&quotient)?;
    let (other, refused) = filtered(&greedy)?;
    require(found.partitions == other.partitions, "both ways find the same partitions in the same order")?;
    println!(
        "Joining whole fragments gives {} partitions. Trying all {} partitions of the points gives the same {}.",
        found.partitions.len(), other.partitions.len() + refused, other.partitions.len()
    );
    let torn = Information::by(&points, |i| [0, 1, 0, 1, 1, 1][i]);
    let Some([x, y]) = separated(&greedy, &torn)? else { return refuse(Code::Malformed, "a check failed: this one is refused") };
    println!("{} is refused: it has {} and {} apart, which are in one fragment.\n", text(&torn), points.label(x), points.label(y));

    let (family, _) = Family::on_partitions("partition", found, &whole(&MASSES))?;
    let (all, law, p) = (family.hypotheses(), family.law(), family.partitions());
    println!("{:<14} {:>4}  {:>6}  groups", "partition", "mass", "chance");
    for (k, one) in p.iter().enumerate() {
        println!("{:<14} {:>4}  {:>6}  {}", text(one), family.masses()[k], law.at(0)[k].to_string(), one.groups());
    }

    let place = |label: &str| points.point(label);
    let together = |a: &str, b: &str| -> Outcome<Quantity> {
        let (a, b) = (place(a)?, place(b)?);
        Ok(Quantity::event(all, |k| p[k].group()[a] == p[k].group()[b]))
    };
    let two = Quantity::event(all, |k| p[k].groups() == 2);
    println!("\nP(a ~ c) = {}", together("a", "c")?.mean(law)?);
    println!("P(a ~ b) = {}", together("a", "b")?.mean(law)?);
    println!("P(two groups) = {}", two.mean(law)?);
    println!("P(a ~ c given two groups) = {}", together("a", "c")?.mean(&reweigh(law, &two)?)?);

    let groups = counts(&family)?;
    let (first, count) = (largest(law.at(0))[0], largest(&groups)[0]);
    println!("\nThe most probable partition is {}, with {} group and chance {}: {}.", text(&p[first]), p[first].groups(), law.at(0)[first], family.reach().best());
    println!("The most probable number of groups is {count}, with chance {}. These are two questions.\n", groups[count]);

    let three = Space::new("point", &["x", "y", "z"])?;
    println!("Three points and two laws on their partitions:");
    let (one, other) = three_points(&three)?;
    for family in [&one, &other] {
        let (all, p) = (family.hypotheses(), family.partitions());
        let law = p.iter().zip(family.law().at(0)).map(|(p, m)| format!("{} has {m}", text(p))).collect::<Vec<_>>().join(", ");
        let pairs = [[0, 1], [0, 2], [1, 2]].map(|[a, b]| Quantity::event(all, |k| p[k].group()[a] == p[k].group()[b]).mean(family.law()));
        let pairs = pairs.into_iter().collect::<iprob::Result<Vec<_>>>()?;
        println!("  {law}\n    chance of each pair: {}, {}, {}; of 1, 2 and 3 groups: {}", pairs[0], pairs[1], pairs[2], counts(family)?[1..].iter().map(Rational::to_string).collect::<Vec<_>>().join(", "));
    }
    println!("Every pair has the same chance in both, and the numbers of groups do not. Pairs alone are not enough.");
    Ok(())
}

/// The chance of each number of groups, from 0 to one for each point.
fn counts(family: &Family) -> Outcome<Vec<Rational>> {
    let groups: Vec<usize> = family.partitions().iter().map(Information::groups).collect();
    let mut out = pushforward(&family.law().measure()?, &groups);
    out.resize(family.space().size() + 1, Rational::default());
    Ok(out)
}

/// One pair and one point on its own, in all three ways. And all together or all apart.
fn three_points(points: &Space) -> Outcome<(Family<'_>, Family<'_>)> {
    let some = |ids: &[[usize; 3]]| Found {
        partitions: ids.iter().map(|ids| Information::by(points, |i| ids[i])).collect(),
        reach: Reach::new(Kind::Exhaustive, "the partitions that were given"),
    };
    let (pairs, _) = Family::on_partitions("one pair", some(&[[0, 0, 1], [0, 1, 0], [0, 1, 1]]), &whole(&[1, 1, 1]))?;
    let (ends, _) = Family::on_partitions("all or none", some(&[[0, 0, 0], [0, 1, 2]]), &whole(&[1, 2]))?;
    Ok((pairs, ends))
}

/// The demo as a problem that can be done again by itself. `generated` has the partitions of the
/// demo. `filtered` has all partitions of the points: those that are not in the demo are refused by
/// the fragments if there are any, and otherwise they have mass 0.
fn problem(shape: &str, way: &str) -> Outcome<Problem> {
    let (six, fragments) = six()?;
    let greedy = Information::by(&six, |i| fragments[i]);
    let quotient = Quotient::new(greedy)?;
    let three = Space::new("point", &["x", "y", "z"])?;
    let (one_pair, all_or_none) = three_points(&three)?;
    let family = match shape {
        "six" => Family::on_partitions("partition", generated(&quotient)?, &whole(&MASSES))?.0,
        "one-pair" => one_pair,
        _ => all_or_none,
    };
    let (points, fine) = (family.space(), (shape == "six").then_some(fragments));
    let pair = |a: &str, b: &str| [a.to_string(), b.to_string()];
    let ask = if fine.is_some() {
        vec![Ask::Together(pair("a", "c")), Ask::Together(pair("a", "b")), Ask::Groups(2), Ask::TogetherIfGroups(pair("a", "c"), 2), Ask::TogetherIfGroups(pair("a", "c"), 4)]
    } else {
        vec![Ask::Together(pair("x", "y")), Ask::Together(pair("x", "z")), Ask::Together(pair("y", "z")), Ask::Groups(1), Ask::Groups(2), Ask::Groups(3)]
    };
    let mut problem = Problem {
        format: FORMAT.into(),
        points: Named { name: points.name(), labels: (0..points.size()).map(|i| points.label(i)).collect() },
        mass_on: MassOn::Partitions,
        partitions: family.partitions().iter().map(|p| p.group().to_vec()).collect(),
        masses: family.masses().iter().cloned().map(Q).collect(),
        reach: family.reach().clone(),
        fine,
        separated: vec![],
        ask,
        answers: vec![],
    };
    if way == "filtered" {
        let found = search::partitions(points, &ENOUGH);
        let other = iprob::rat_int(problem.fine.is_some().into());
        let mass = |p: &Information| family.partitions().iter().position(|own| own == p).map_or(&other, |k| &family.masses()[k]).clone();
        problem.masses = found.partitions.iter().map(|p| Q(mass(p))).collect();
        problem.partitions = found.partitions.iter().map(|p| p.group().to_vec()).collect();
        problem.reach = found.reach;
    }
    problem.solved()
}

/// A case of the demo for a record. The answer is the whole problem.
fn replayed(case: &Case, way: &str, record: &mut Record) -> Outcome<()> {
    let found = problem(case.shape, way)?;
    record.reach = Some(found.reach.clone());
    record.answer = Some(json!(found));
    Ok(())
}

/// Both ways of each case of the demo, and its numbers.
fn demo_check() -> Outcome<String> {
    let right: [(&str, &[&str]); 3] = [
        ("six", &["7/15", "1", "3/5", "2/9", "impossible"]),
        ("one-pair", &["1/3", "1/3", "1/3", "0", "1", "0"]),
        ("all-or-none", &["1/3", "1/3", "1/3", "1/3", "0", "2/3"]),
    ];
    for (shape, right) in right {
        for way in ["generated", "filtered"] {
            let found = problem(shape, way)?;
            let numbers: Vec<String> = found.answers.iter().map(|a| a.as_ref().map_or("impossible".into(), |a| a.0.to_string())).collect();
            require(numbers == right, &format!("the numbers of demo/{shape}, {way}, are {numbers:?}"))?;
            Problem::replay(&json!(found).to_string())?;
        }
    }
    Ok("5 partitions were listed and found again among 203, and 17 questions have the right answers both ways".into())
}

/// The demo by hand, what the parts that are used here can do, and whether the layers stay apart.
#[cfg(test)]
mod tests {
    use super::*;
    use iprob::{given, rat_int, value, Arrow, Candidates, Counts, Error, Filtration, Measure};
    use iprob_symmetry::quotient::{compose, factor, lump, Factored};
    use iprob_symmetry::Partition;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    #[test]
    fn the_demo_and_its_checks_run() {
        demo().unwrap();
        println!("{}", demo_check().unwrap());
    }

    /// The five partitions written out, with whole numbers only and none of the code above.
    ///
    /// The masses add to 1 + 2 + 3 + 4 + 5 = 15. `a` and `c` are together in abcd/ef and abcdef,
    /// so 2 + 5 = 7. Two groups are 2 + 3 + 4 = 9, and in those only abcd/ef has `a` with `c`: 2.
    #[test]
    fn the_numbers_of_the_demo_are_right_by_hand() {
        let written = [("ab cd ef", 1), ("abcd ef", 2), ("abef cd", 3), ("ab cdef", 4), ("abcdef", 5)];
        let sum = |keep: &dyn Fn(&str) -> bool| written.iter().filter(|w| keep(w.0)).map(|w| w.1).sum::<i64>();
        let with = |p: &str, a: char, b: char| p.split(' ').any(|block| block.contains(a) && block.contains(b));
        let two = |p: &str| p.split(' ').count() == 2;
        let by_hand = [sum(&|_| true), sum(&|p| with(p, 'a', 'c')), sum(&|p| with(p, 'a', 'b')), sum(&two), sum(&|p| two(p) && with(p, 'a', 'c'))];
        assert_eq!(by_hand, [15, 7, 15, 9, 2]);
        for way in ["generated", "filtered"] {
            let found = problem("six", way).unwrap().answers.into_iter().map(|a| a.map(|a| a.0)).collect::<Vec<_>>();
            assert_eq!(found, [Some(r(7, 15)), Some(r(1, 1)), Some(r(3, 5)), Some(r(2, 9)), None]);
        }

        let (points, fragments) = six().unwrap();
        let quotient = Quotient::new(Information::by(&points, |i| fragments[i])).unwrap();
        let (family, _) = Family::on_partitions("partition", generated(&quotient).unwrap(), &whole(&MASSES)).unwrap();
        // each mass is at the partition that it was meant for
        for (p, m) in family.partitions().iter().zip(family.masses()) {
            let name = text(p).replace(" / ", " ");
            assert_eq!(*m, rat_int(written.iter().find(|w| w.0 == name).unwrap().1), "{name}");
        }
        // the one with mass 5 has one group, but the masses for 1, 2 and 3 groups are 5, 9 and 1
        assert_eq!(largest(family.law().at(0)), [0]);
        assert_eq!(family.partitions()[0].groups(), 1);
        assert_eq!(counts(&family).unwrap(), [0, 5, 9, 1, 0, 0, 0].map(|n| r(n, 15)));
        assert_eq!(largest(&counts(&family).unwrap()), [2]);
    }

    /// Each pair is together in one of three partitions with mass 1/3, or in the one block with
    /// mass 1/3. The first law always has two groups and the second one never.
    #[test]
    fn equal_pairs_do_not_make_equal_laws() {
        let points = Space::new("point", &["x", "y", "z"]).unwrap();
        let (one, other) = three_points(&points).unwrap();
        let pair = |f: &Family, a: usize, b: usize| Quantity::event(f.hypotheses(), |k| f.partitions()[k].group()[a] == f.partitions()[k].group()[b]).mean(f.law()).unwrap();
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            assert_eq!([pair(&one, a, b), pair(&other, a, b)], [r(1, 3), r(1, 3)]);
        }
        assert_eq!(counts(&one).unwrap(), [0, 0, 3, 0].map(|n| r(n, 3)));
        assert_eq!(counts(&other).unwrap(), [0, 1, 0, 2].map(|n| r(n, 3)));
    }

    // -------------------------------------------------------------- what is there already

    /// A state wants chances. `Measure::normalized` divides, but takes a negative number, and
    /// `reweigh` refuses that and a total of 0.
    #[test]
    fn masses_become_a_law_by_reweighing_the_uniform_one() {
        let h = Space::numbered("h", 3).unwrap();
        let uniform = Arrow::uniform(&h).unwrap();
        assert_eq!(Arrow::state(&h, &whole(&[1, 2, 3])).unwrap_err(), Error::MassNotOne(rat_int(6)));
        assert!(Measure::normalized(&whole(&[-1, 2, 3])).is_ok());
        assert!(reweigh(&uniform, &whole(&[-1, 2, 3])).is_err() && reweigh(&uniform, &whole(&[0, 0, 0])).is_err());
        assert_eq!(reweigh(&uniform, &whole(&[1, 2, 3])).unwrap(), Arrow::state(&h, &[r(1, 6), r(1, 3), r(1, 2)]).unwrap());
    }

    /// The chance of an event, of an event if another one happens, and the law of an answer.
    #[test]
    fn questions_about_a_law_are_one_expression_each() {
        let h = Space::numbered("h", 4).unwrap();
        let law = reweigh(&Arrow::uniform(&h).unwrap(), &whole(&[1, 2, 3, 4])).unwrap();
        let (a, b) = (Quantity::event(&h, |k| k % 2 == 0), Quantity::event(&h, |k| k < 3));
        assert_eq!((a.mean(&law).unwrap(), a.and(&b).unwrap().mean(&law).unwrap()), (r(4, 10), r(4, 10)));
        let seen = given(&law, &Information::value(&h, &b).unwrap(), &a).unwrap();
        assert_eq!(seen.at(0), Some(&r(4, 6)));
        assert_eq!(a.mean(&reweigh(&law, &b).unwrap()).unwrap(), r(4, 6));
        // what cannot happen has no answer, and is not 0
        let never = reweigh(&law, &Quantity::event(&h, |k| k == 3)).unwrap();
        assert_eq!(given(&never, &Information::value(&h, &b).unwrap(), &a).unwrap().at(0), None);
        assert!(reweigh(&never, &b).is_err());
        // the law of a number, as a list and as an arrow
        let answer = [2, 0, 2, 1];
        let listed = pushforward(&law.measure().unwrap(), &answer);
        let map = Arrow::function(&h, &Space::numbered("y", 3).unwrap(), |k| answer[k]).unwrap();
        assert_eq!(listed, law.then(&map).unwrap().at(0));
    }

    /// `value` says how much the best action is worth and not which one it is.
    #[test]
    fn the_worth_of_a_decision_is_there_and_the_action_is_not() {
        let h = Space::numbered("h", 2).unwrap();
        let law = Arrow::state(&h, &[r(1, 3), r(2, 3)]).unwrap();
        let loss = [[0, 4, 1], [3, 0, 1]].map(|row| whole(&row.map(|n: i64| -n)));
        let blind = value(&Arrow::discard(&h).unwrap(), &law, &loss).unwrap();
        let each: Vec<Rational> = (0..3).map(|a| Quantity::new(&h, |k| loss[k][a].clone()).mean(&law).unwrap()).collect();
        assert_eq!(each, [r(-2, 1), r(-4, 3), r(-1, 1)]);
        assert_eq!((&each[largest(&each)[0]], largest(&each)), (&blind, vec![2]));
    }

    /// `with` is the common refinement and `shared` the common coarsening. All of them compare spaces.
    #[test]
    fn information_has_all_operations_on_two_partitions() {
        let p = Space::numbered("p", 4).unwrap();
        let by = |ids: [usize; 4]| Information::by(&p, |i| ids[i]);
        let (a, b) = (by([0, 0, 1, 2]), by([0, 1, 1, 2]));
        assert_eq!(a.with(&b).unwrap(), Information::everything(&p));
        assert_eq!(a.shared(&b).unwrap(), by([0, 0, 0, 1]));
        assert!(a.tells(&a.shared(&b).unwrap()).unwrap() && !a.tells(&b).unwrap() && !b.tells(&a).unwrap());
        assert_eq!((a.group(), a.groups(), a.shows().size()), (&[0, 0, 1, 2][..], 3, 3));
        assert!(a.arrow().unwrap().is_function());
        assert_eq!(a.atoms().atoms(), [vec![0, 1], vec![2], vec![3]]);
        let q = Space::numbered("q", 4).unwrap();
        assert!(a.tells(&Information::nothing(&q)).is_err());
    }

    /// Merges tell less and less, so they have to be turned around. `new` does not ask for that.
    #[test]
    fn a_history_is_a_filtration_read_backwards() {
        let p = Space::numbered("p", 4).unwrap();
        let by = |ids: [usize; 4]| Information::by(&p, |i| ids[i]);
        let filtration = |steps: &[Information]| Filtration::new(&steps.iter().map(|s| s.atoms().atoms().to_vec()).collect::<Vec<_>>()).unwrap();
        let mut merges = vec![by([0, 1, 2, 3]), by([0, 0, 1, 2]), by([0, 0, 0, 1])];
        assert!(merges.windows(2).all(|w| w[0].tells(&w[1]).unwrap()));
        assert!(!filtration(&merges).increasing());
        merges.reverse();
        assert!(filtration(&merges).increasing());
        // two histories that go apart are not one
        let crossing = [by([0, 0, 1, 2]), by([0, 1, 1, 2])];
        assert!(!filtration(&crossing).increasing() && !crossing[0].tells(&crossing[1]).unwrap());
        // it knows no names, so it takes steps about different things
        let q = Space::numbered("q", 4).unwrap();
        assert!(filtration(&[Information::nothing(&q), by([0, 0, 1, 2])]).increasing());
    }

    /// `compose` and `factor` go by place. `factor` compares numbers one by one, and `lump` totals.
    #[test]
    fn maps_of_blocks_know_no_names() {
        assert_eq!(Partition::joining(4, [(0, 2), (2, 3)]).unwrap().ids(), [0, 1, 0, 0]);
        let first = Partition::by(4, |i| i / 2);
        assert_eq!(compose(&first, &Partition::by(2, |_| 0)).unwrap().blocks(), 1);
        assert!(compose(&first, &Partition::by(3, |_| 0)).is_err());
        // the refused pair of a candidate is a witness of `factor` on its block numbers
        let candidate: Vec<Vec<usize>> = [0, 0, 1, 2].iter().map(|&b| vec![b]).collect();
        assert!(matches!(factor(&candidate, &first).unwrap(), Factored::Differs(w) if w.points == [2, 3]));
        // the same places above 0 and other chances, and the same totals of each block
        let rows = [[1, 3, 0, 0], [3, 1, 0, 0], [0, 0, 2, 2], [0, 0, 2, 2]].map(|row| row.map(|n| r(n, 4)).to_vec());
        assert!(matches!(factor(&rows, &first).unwrap(), Factored::Differs(w) if w.points == [0, 1] && w.output == 0));
        assert!(matches!(lump(&rows, &first).unwrap(), Factored::Exact(_)));
    }

    /// Bayes' rule gives a row for every outcome, also for one that is never seen. There it is the
    /// prior, and only `impossible` says so.
    #[test]
    fn an_inverse_says_which_outcomes_are_impossible() {
        let (h, y) = (Space::numbered("h", 2).unwrap(), Space::numbered("y", 3).unwrap());
        let prior = Arrow::state(&h, &[r(1, 3), r(2, 3)]).unwrap();
        let model = Arrow::new(&h, &y, &[vec![r(1, 2), r(1, 2), r(0, 1)], vec![r(1, 4), r(3, 4), r(0, 1)]]).unwrap();
        let back = model.invert(&prior).unwrap();
        assert_eq!((back.impossible.as_slice(), back.arrow.at(2)), (&[2][..], prior.at(0)));
        let seen = Quantity::new(&h, |k| model.at(k)[0].clone());
        assert_eq!(reweigh(&prior, &seen).unwrap().at(0), back.arrow.at(0));
        assert!(reweigh(&prior, &Quantity::new(&h, |k| model.at(k)[2].clone())).is_err());
    }

    /// `Candidates` is about which causes act together in a table, and has nothing to do with this.
    #[test]
    fn candidates_are_shapes_of_tables() {
        let causes = Space::new("a", &["0", "1"]).unwrap().times(&Space::new("b", &["0", "1"]).unwrap());
        let seen = Counts::new(&causes, &Space::new("y", &["yes", "no"]).unwrap(), &[vec![5, 5], vec![5, 5], vec![5, 5], vec![5, 5]]).unwrap();
        assert!(Candidates::of_counts(&seen, &r(1, 20)).unwrap().simplest()[0].groups().iter().flatten().all(|name| ["a", "b"].contains(&name.as_str())));
    }

    // -------------------------------------------------------------- the rules of this experiment

    /// What is before the tests of a file.
    fn code(name: &str) -> &'static str {
        let text = bench::SOURCES.iter().find(|s| s.0 == name).unwrap().1;
        text.split("#[cfg(test)]\nmod tests").next().unwrap()
    }

    /// Which files of this program a file uses.
    fn uses(name: &str) -> Vec<&'static str> {
        code(name).split("crate::").skip(1).map(|rest| rest.split(|c: char| !c.is_alphanumeric() && c != '_').next().unwrap()).collect()
    }

    #[test]
    fn the_layers_stay_apart() {
        for name in ["family.rs", "inference.rs", "search.rs"] {
            assert!(uses(name).iter().all(|used| ["family", "inference", "search"].contains(used)), "{name}: {:?}", uses(name));
            assert!(!code(name).contains("super::") && !code(name).contains("serde_json") && !code(name).contains("std::fs"), "{name}");
        }
        assert!(uses("compiler.rs").iter().all(|used| !["fragments", "observations"].contains(used)));
        for name in ["fragments.rs", "observations.rs"] {
            assert!(uses(name).iter().all(|used| !["compiler", "expr", "finite", "verify"].contains(used)), "{name}: {:?}", uses(name));
        }
    }

    /// Only [`Case::random`] makes random numbers from a seed, also in tests, so no seed that is
    /// kept back can be used by accident.
    #[test]
    fn seeds_are_used_in_one_place() {
        let call = ["seed_from", "_u64("].concat();
        for (name, text) in bench::SOURCES {
            assert_eq!(text.matches(&call).count(), usize::from(name == "record.rs"), "{name}");
        }
    }

    #[test]
    fn a_part_that_is_not_there_does_not_say_that_it_worked() {
        let nowhere = Path::new("/nowhere/at/all");
        assert!(bench::run(nowhere, false).is_err() || manifest_is_frozen());
        assert!(oracle::verify(nowhere).is_err());
        assert!(bench::measure("demo/six", "no such way").is_err() && bench::one("cloud/arms2/n500/s600", "greedy").is_err() || manifest_is_frozen());
        bench::one("demo/six", "generated").unwrap();
    }

    fn manifest_is_frozen() -> bool {
        record::manifest().unwrap()["frozen"] == json!(true)
    }
}
