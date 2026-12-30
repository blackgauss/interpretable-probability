//! Can we tell what is possible before we work out how likely it is, and does that save work?
//!
//! ```bash
//! cargo build --release -p iprob --example compile_exactly          # `check` and `verify` ask it
//! cargo run --release -p iprob --example relations -- demo          # three small tables
//! cargo run --release -p iprob --example relations -- check         # every part against slower ways
//! cargo run --release -p iprob --example relations -- pilot DIR     # only size 8, into a new directory
//! cargo run --release -p iprob --example relations -- run DIR       # everything, into a new directory
//! cargo run --release -p iprob --example relations -- verify DIR    # check a run
//! cargo run --release -p iprob --example relations -- cases         # the names of all cases
//! cargo run --release -p iprob --example relations -- one CASE WAY  # one case again, as JSON
//! ```

mod bench;
mod compiler;
mod components;
mod oracle;
mod support;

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

use iprob::{Arrow, Rational, Space};
use iprob_symmetry::quotient::{factor, Factored};
use iprob_symmetry::Partition;
use plan::{refuse, Code, Outcome, Refusal};
use std::path::Path;
use support::{between, composed, positive};

const USAGE: &str = "say `demo`, `check`, `pilot DIR`, `run DIR`, `verify DIR`, `cases` or `one CASE WAY`";

fn main() -> Outcome<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    match words.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["demo"] => demo(),
        ["check"] => check(),
        ["pilot", directory] => bench::run(Path::new(directory), true),
        ["run", directory] => bench::run(Path::new(directory), false),
        ["verify", directory] => oracle::verify(Path::new(directory)),
        ["cases"] => {
            for id in bench::cases(false)? {
                println!("{id}: {}", bench::ways(bench::Case::read(&id)?.family).join("; "));
            }
            Ok(())
        }
        ["one", id, way] => bench::one(id, way),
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
    let mut bad = vec![];
    for (name, check) in [("oracle", oracle::check as fn() -> Outcome<String>), ("components", components::check), ("compiler", compiler::check)] {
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

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

/// The two tables of the demo. `last` is the row of `h2` in the second one.
fn tables(last: [Rational; 2]) -> Outcome<[Arrow; 2]> {
    let (x, h, y) = (Space::new("X", &["x0", "x1"])?, Space::new("H", &["h0", "h1", "h2"])?, Space::new("Y", &["y0", "y1"])?);
    let first = Arrow::new(&x, &h, &[vec![r(1, 2), r(1, 2), r(0, 1)], vec![r(0, 1), r(0, 1), r(1, 1)]])?;
    let next = Arrow::new(&h, &y, &[vec![r(1, 1), r(0, 1)], vec![r(1, 1), r(0, 1)], last.into()])?;
    Ok([first, next])
}

fn names(space: &Space, points: impl IntoIterator<Item = usize>) -> String {
    let all: Vec<String> = points.into_iter().map(|k| space.label(k)).collect();
    if all.is_empty() { "nothing".into() } else { all.join(", ") }
}

fn demo() -> Outcome<()> {
    let [first, next] = tables([r(1, 3), r(2, 3)])?;
    println!("{}\n{}", first.describe(), next.describe());
    let (x, h, y) = (first.source(), first.target(), next.target());

    println!("Which outputs can follow each input? Only the places above 0 are used.");
    let found = composed(&first, &next)?;
    for (k, outputs) in found.iter().enumerate() {
        println!("  {} leads to {}", x.label(k), names(y, outputs.iter().copied()));
    }
    println!("By which way?");
    for (a, outputs) in found.iter().enumerate() {
        for b in 0..y.size() {
            let ways = between(&first, &next, a, b)?;
            require(ways.is_empty() != outputs.contains(&b), "a pair is possible if there is a way")?;
            let pair = format!("{} to {}", x.label(a), y.label(b));
            let Some(&way) = ways.first() else {
                println!("  {pair}: impossible. {} leads only to these, and none of them to {}:", x.label(a), y.label(b));
                for k in positive(first.at(a)) {
                    println!("    {} leads to {}", h.label(k), names(y, positive(next.at(k))));
                }
                continue;
            };
            let more = if ways.len() > 1 { format!(". Any of {} will do, and it is still one possible pair", names(h, ways.iter().copied())) } else { String::new() };
            println!("  {pair}: possible, by {} -> {} -> {}{more}", x.label(a), h.label(way), y.label(b));
        }
    }

    let both = first.then(&next)?;
    println!("\nThe exact chances, by `Arrow::then`:\n{}", both.describe());
    let above = |table: &Arrow| (0..x.size()).map(|k| positive(table.at(k)).collect()).collect::<Vec<_>>();
    require(found == above(&both), "the possible pairs are those with a chance above 0")?;
    println!("The places above 0 are the possible pairs. x0 reaches y0 in two ways, and its chance is {}, not 2.", both.at(0)[0]);

    let [_, other] = tables([r(1, 2), r(1, 2)])?;
    let changed = first.then(&other)?;
    require(composed(&first, &other)? == found && changed != both, "the same pairs are possible, with other chances")?;
    println!("\nWith {}, {} as the last row the same pairs are possible, but the chances change:\n{}", other.at(2)[0], other.at(2)[1], changed.describe());

    let inputs = Space::new("I", &["i0", "i1"])?;
    let table = Arrow::new(&inputs, y, &[vec![r(1, 3), r(2, 3)], vec![r(2, 3), r(1, 3)]])?;
    println!("Two inputs that can lead to the same outputs:\n{}", table.describe());
    let same = Partition::by(inputs.size(), |k| positive(table.at(k)).collect::<Vec<_>>());
    require(same.blocks() == 1, "both inputs can lead to the same outputs")?;
    let bits: Vec<Vec<bool>> = table.kernel().rows().iter().map(|row| (0..y.size()).map(|k| positive(row).any(|p| p == k)).collect()).collect();
    require(matches!(factor(&bits, &same)?, Factored::Exact(_)), "what is possible does not tell them apart")?;
    let Factored::Differs(witness) = factor(table.kernel().rows(), &same)? else {
        return refuse(Code::Malformed, "two different rows were taken for one");
    };
    let [a, b] = witness.points;
    println!(
        "For what is possible they are one input. For chances `factor` refuses that: for {} it is {} from {} and {} from {}.",
        y.label(witness.output), table.at(a)[witness.output], inputs.label(a), table.at(b)[witness.output], inputs.label(b)
    );
    Ok(())
}

/// What the parts that are used here can do, and where they stop.
#[cfg(test)]
mod tests {
    use super::*;
    use expr::Expr;
    use iprob::{rat_int, rat_one, rat_zero, Diagram, Error, Filtration, Information, Quantity};
    use iprob_symmetry::quotient::lump;
    use iprob_symmetry::{Axis, Moves, Relation};
    use plan::{Answer, Counts, Limits, Question, Rules, Size};
    use support::reached;

    #[test]
    fn the_demo_and_its_checks_run() {
        demo().unwrap();
    }

    #[test]
    fn spaces_fit_by_name_and_by_the_order_of_their_labels() {
        let space = |name, labels: [&str; 2]| Space::new(name, &labels).unwrap();
        let (a, h) = (space("a", ["0", "1"]), space("h", ["no", "yes"]));
        let first = Arrow::uniform(&h).unwrap();
        let from = |s: &Space| Arrow::new(s, &a, &[vec![r(1, 1), r(0, 1)], vec![r(0, 1), r(1, 1)]]).unwrap();
        assert!(first.then(&from(&h)).is_ok() && composed(&first, &from(&h)).is_ok());
        for other in [space("g", ["no", "yes"]), space("h", ["yes", "no"]), space("h", ["no", "y"])] {
            assert!(first.then(&from(&other)).is_err() && composed(&first, &from(&other)).is_err());
        }
        assert_eq!(from(&h).beside(&from(&a)).unwrap().source(), &h.times(&a));
    }

    /// An event on a product says which pairs are possible, but it has a number for every pair.
    #[test]
    fn an_event_on_pairs_is_a_full_table() {
        let [first, _] = tables([r(1, 3), r(2, 3)]).unwrap();
        let pairs = first.source().times(first.target());
        let possible = Quantity::event(&pairs, |k| first.at(k / 3)[k % 3] > rat_zero());
        assert_eq!(possible.values(), [1, 1, 0, 0, 0, 1].map(rat_int));
        // Its mean is a chance and not how many pairs there are.
        assert_eq!(possible.mean(&Arrow::uniform(&pairs).unwrap()).unwrap(), r(1, 2));
    }

    /// Rows are the points 0 and 1, and the columns come after them, with another color.
    #[test]
    fn a_relation_has_edges_and_names_for_their_values() {
        let [first, _] = tables([r(1, 3), r(2, 3)]).unwrap();
        let edges = |t: &Arrow| (0..2).flat_map(|x| positive(t.at(x)).map(|h| (x, 2 + h, t.at(x)[h].clone())).collect::<Vec<_>>()).collect::<Vec<_>>();
        // By reference: on a `Relation` itself, `graph.into(j)` is the `into` of the standard library.
        let graph = &Relation::new(&[0, 0, 1, 1, 1], edges(&first)).unwrap();
        let ends = |list: &[(usize, u32)]| list.iter().map(|e| e.0).collect::<Vec<_>>();
        assert_eq!([ends(graph.from(0)), ends(graph.from(1)), ends(graph.into(4))], [vec![2, 3], vec![4], vec![1]]);
        assert!(ends(graph.into(0)).is_empty() && graph.color(0, 4).is_none());
        // The color of 1/2 is 0, and that is an edge. Colors only say which values are equal.
        assert_eq!((graph.color(0, 2), graph.color(1, 4)), (Some(0), Some(1)));
        let other = Relation::new(&[0, 0, 1, 1, 1], edges(&first).into_iter().map(|(x, h, p)| (x, h, p * r(1, 7)))).unwrap();
        assert_eq!(other.from(0), graph.from(0));
        // A table has an edge for every number, also for 0. An edge can only be there once.
        let free = Moves::Separate { rows: Axis::Free, columns: Axis::Free };
        assert_eq!(Relation::table(first.kernel().rows(), &free).unwrap().from(0).len(), 3);
        assert!(Relation::new(&[0, 1], [(0, 1, 0), (0, 1, 1)]).is_err());
    }

    /// One place leads to two others. All three are joined, but the two do not lead to each other.
    #[test]
    fn joined_is_not_the_same_as_reached() {
        let fork = [(0, 1), (0, 2)];
        let space = Space::numbered("s", 3).unwrap();
        let blocks = Partition::joining(3, fork).unwrap();
        assert_eq!(blocks, Partition::joining(3, fork.map(|(a, b)| (b, a))).unwrap());
        let known = Information::by(&space, |k| blocks.ids()[k]);
        assert_eq!((known.groups(), known.shows().size()), (1, 1));
        assert!(known.arrow().unwrap().is_function());
        let graph = Relation::new(&[(); 3], fork.map(|(a, b)| (a, b, ()))).unwrap();
        let step = |k: usize| graph.from(k).iter().map(|e| e.0);
        assert_eq!(reached([0], step).into_iter().collect::<Vec<_>>(), [1, 2]);
        assert!(reached([1], step).is_empty());
    }

    /// The same places above 0, and then the same numbers, and then only the same totals.
    #[test]
    fn a_quotient_needs_more_than_what_is_possible() {
        let one = Partition::by(3, |k| k / 2);
        let rows = [[1, 2, 3], [2, 1, 3], [3, 0, 3]].map(|row| row.map(|n| r(n, 6)).to_vec());
        let support = |k: usize| positive(&rows[k]).collect::<Vec<_>>();
        assert_eq!(support(0), support(1));
        assert!(matches!(factor(&rows, &one).unwrap(), Factored::Differs(w) if w.points == [0, 1] && w.output == 0));
        assert!(matches!(lump(&rows, &one).unwrap(), Factored::Exact(_)));
    }

    #[test]
    fn a_filtration_takes_partitions_and_has_to_be_asked_about_their_order() {
        let space = Space::numbered("p", 4).unwrap();
        let joined = |pairs: &[(usize, usize)]| {
            let blocks = Partition::joining(4, pairs.iter().copied()).unwrap();
            Information::by(&space, |k| blocks.ids()[k])
        };
        let (a, b, both) = (joined(&[(0, 1)]), joined(&[(1, 2)]), joined(&[(0, 1), (1, 2)]));
        assert_eq!(a.shared(&b).unwrap(), both);
        assert!(a.tells(&both).unwrap() && !both.tells(&a).unwrap());
        let steps = [&a, &both].map(|k| k.atoms().atoms().to_vec());
        assert!(!Filtration::new(&steps).unwrap().increasing());
        let [fine, coarse] = steps;
        assert!(Filtration::new(&[coarse, fine]).unwrap().increasing());
        assert!(a.shared(&Information::nothing(&Space::numbered("q", 4).unwrap())).is_err());
    }

    /// Things that have to be different two by two, and a coin that has nothing to do with them.
    fn all_different(things: usize, values: usize) -> iprob::Result<Arrow> {
        let bit = |name: &str| Space::numbered(name, 2);
        let mut diagram = Diagram::new().with(&bit("coin")?, &[], &[vec![r(1, 3), r(2, 3)]])?;
        for k in 0..things {
            diagram = diagram.with(&Space::numbered(&format!("t{k}"), values)?, &[], &[vec![r(1, values as i64); values]])?;
        }
        let mut names = vec![];
        for (i, j) in (0..things).flat_map(|j| (0..j).map(move |i| (i, j))) {
            let rows: Vec<_> = (0..values * values).map(|k| if k / values == k % values { vec![rat_one(), rat_zero()] } else { vec![rat_zero(), rat_one()] }).collect();
            names.push(format!("{i} is not {j}"));
            diagram = diagram.with(&bit(&names[names.len() - 1])?, &[&format!("t{i}"), &format!("t{j}")], &rows)?;
        }
        let seen: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "1")).collect();
        // Any one of these can be seen on its own.
        assert!(seen.iter().all(|one| diagram.given(&[*one], &["coin"]).is_ok()));
        diagram.given(&seen, &["coin"])
    }

    /// `eliminate::possible` is private. From outside only what follows from it can be seen: a
    /// search that ends without a result leaves the tables in, and says nothing.
    #[test]
    fn a_search_that_gives_up_does_not_say_impossible() {
        assert_eq!(all_different(3, 3).unwrap().at(0), [r(1, 3), r(2, 3)]);
        // Three things and two values: every pair is fine, and all together are not.
        assert!(all_different(3, 2).unwrap_err().to_string().contains("impossible"));
        // Nine things and eight values are impossible too, but that takes too long to see.
        let Error::Malformed(why) = all_different(9, 8).unwrap_err() else { panic!("another error than expected") };
        assert!(why.contains("the limit is") && !why.contains("impossible"), "{why}");
    }

    fn model(tables: &[Arrow; 2]) -> Expr {
        let one = |t: &Arrow| Expr::arrow(&[t.source().clone()], &[t.target().clone()], std::sync::Arc::new(t.clone())).unwrap();
        Expr::then(tables.iter().map(one).collect()).unwrap()
    }

    fn rows(answer: Answer) -> Vec<Vec<Rational>> {
        let Answer::Table { rows, .. } = answer else { panic!("a finite model gives a table") };
        plan::plain(&rows)
    }

    /// The compiler multiplies only where no factor is 0. Its estimate does not know that.
    #[test]
    fn the_compiler_skips_zeros_already() {
        let two = tables([r(1, 3), r(2, 3)]).unwrap();
        let (plan, ready) = finite::compile(&model(&two), &Question::about(&["Y"]), &Rules::all(), &Limits::default()).unwrap();
        let mut counts = Counts::default();
        assert_eq!(rows(ready.run(&mut counts).unwrap()), two[0].then(&two[1]).unwrap().kernel().rows());
        assert_eq!((counts.multiplications, counts.additions), (4, 1));
        assert_eq!((plan.estimate.multiplications, plan.estimate.additions), (Size::of(12), Size::of(8)));
    }

    /// A plan fits every model of the same shape, whatever its zeros are. But its limit for the
    /// length of the fractions is that of the tables it was made for.
    #[test]
    fn a_plan_is_used_again_with_other_zeros() {
        let (question, limits) = (Question::about(&["Y"]), Limits::default());
        let [first, next] = tables([r(1, 3), r(2, 3)]).unwrap();
        let (plan, _) = finite::compile(&model(&[first.clone(), next.clone()]), &question, &Rules::all(), &limits).unwrap();
        let moved = vec![vec![r(0, 1), r(1, 1), r(0, 1)], vec![r(1, 1009), r(0, 1), r(1008, 1009)]];
        let other = [Arrow::new(first.source(), first.target(), &moved).unwrap(), next];
        let again = finite::ready(&model(&other), &plan, &limits).unwrap();
        assert_eq!(rows(again.run(&mut ()).unwrap()), other[0].then(&other[1]).unwrap().kernel().rows());
        let own = finite::compile(&model(&other), &question, &Rules::all(), &limits).unwrap().0;
        assert_eq!(own.body, plan.body);
        assert!(own.estimate.bits > plan.estimate.bits);
    }

    /// The program of the other example gives the same, if it is built.
    #[test]
    fn the_compiler_can_be_asked_as_it_is() {
        let two = tables([r(1, 3), r(2, 3)]).unwrap();
        match oracle::compiler(&plan::Model::Finite(model(&two)).to_json(), &["Y"]) {
            Err(why) if why.why.starts_with("first do") => eprintln!("not compared: {why}"),
            proof => {
                let answer: Answer = serde_json::from_value(proof.unwrap()["answer"].clone()).unwrap();
                assert_eq!(rows(answer), two[0].then(&two[1]).unwrap().kernel().rows());
            }
        }
    }
}
