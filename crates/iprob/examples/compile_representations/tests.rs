//! What the brief says about the code, held against the code, and the numbers of the four states.

use crate::cases::{four, Case};
use crate::compile::{asking, candidate, compile, reuse, Certificate, Mode, Reused};
use crate::expr::{bit, wire, Expr, Op};
use crate::hierarchy::{discover, Maps};
use crate::plan::{prove, Answer, Code, Limits, Model, Question, Rules};
use crate::recheck;
use crate::record::{Program, Record};
use crate::verify::{replay, Verdict};
use crate::work::{Caps, Work};
use crate::{oracle, END, START};
use iprob::{given, pushforward, rat_int, Arrow, Filtration, Information, Quantity, Rational, Space};
use iprob_symmetry::quotient::{compose, factor, lump, sum_rows, Factored};
use iprob_symmetry::Partition;
use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn work() -> Work {
    Work::new(Caps::default())
}

fn maps(expr: &Expr, ask: &str) -> Maps {
    candidate(expr, &Question::about(&[ask]), &mut work()).unwrap().maps
}

fn row(answer: &Answer) -> Vec<Rational> {
    let Answer::Table { rows, .. } = answer else { panic!("a finite model") };
    rows[0].iter().map(|p| p.0.clone()).collect()
}

const STEP: [[i64; 4]; 4] = [[2, 1, 1, 0], [0, 3, 0, 1], [1, 0, 2, 1], [0, 1, 0, 3]];

fn step(rows: [[i64; 4]; 4]) -> (Space, Arrow) {
    let state = Space::new("state", &["a", "b", "c", "d"]).unwrap();
    let arrow = Arrow::new(&state, &state, &rows.map(|row| row.map(|n| r(n, 4)).to_vec())).unwrap();
    (state, arrow)
}

/// The three identities of the brief are each one expression over what is there.
#[test]
fn the_library_has_all_parts() {
    let (state, step) = step(STEP);
    let prior = Arrow::state(&state, &[r(1, 2), r(1, 4), r(1, 8), r(1, 8)]).unwrap();
    let ab = Information::by(&state, |x| x / 2);
    let q = ab.arrow().unwrap();
    // q_* p, in two ways
    assert_eq!(prior.then(&q).unwrap().at(0), [r(3, 4), r(1, 4)]);
    assert_eq!(pushforward(&prior.measure().unwrap(), ab.group()), [r(3, 4), r(1, 4)]);
    // K; q = q; K'
    let two = Partition::by(4, |x| ab.group()[x]);
    let Factored::Exact(small) = lump(step.kernel().rows(), &two).unwrap() else { panic!("ab | cd is kept") };
    assert_eq!(small, [[r(3, 4), r(1, 4)], [r(1, 4), r(3, 4)]]);
    let small = Arrow::new(q.target(), q.target(), &small).unwrap();
    assert_eq!(step.then(&q).unwrap(), q.then(&small).unwrap());
    // totals of columns are `Arrow::then` with a function. `sum_rows` adds up rows, so it needs the table turned
    let turned: Vec<Vec<Rational>> = (0..4).map(|y| (0..4).map(|x| step.at(x)[y].clone()).collect()).collect();
    let sums = sum_rows(&turned, &two).unwrap();
    assert!((0..4).all(|x| (0..2).all(|b| sums[b][x] == step.then(&q).unwrap().at(x)[b])));
    // H = q; H', for the event {a, b}: it is settled by the blocks, and {a} is not
    let event = |most: usize| Quantity::event(&state, move |x| x < most);
    assert!(ab.settles(&event(2)).unwrap() && !ab.settles(&event(1)).unwrap());
    let after = prior.then(&step).unwrap().then(&step).unwrap();
    assert_eq!((event(2).mean(&after).unwrap(), event(1).mean(&after).unwrap()), (r(9, 16), r(3, 16)));
    assert_eq!(given(&after, &ab, &event(1)).unwrap().at(0), Some(&(r(3, 16) / r(9, 16))));
    // finer information, with an order: `with` and `tells`, and a list of them is a filtration
    let a = Information::by(&state, |x| x != 0);
    let both = a.with(&ab).unwrap();
    assert!(both.tells(&a).unwrap() && !a.tells(&both).unwrap());
    let lists = [&a, &both].map(|i| i.atoms().atoms().to_vec());
    assert!(Filtration::new(&lists).unwrap().increasing());
    // maps one after the other
    assert_eq!(compose(&Partition::by(4, |x| both.group()[x]), &Partition::by(3, |b| b < 2)).unwrap(), two);
    // a key alone proves nothing: ad | bc is not kept, and ac | bd is, although no question here needs it
    assert!(matches!(lump(step.kernel().rows(), &Partition::by(4, |x| x == 0 || x == 3)).unwrap(), Factored::Differs(_)));
    assert!(matches!(lump(step.kernel().rows(), &Partition::by(4, |x| x % 2)).unwrap(), Factored::Exact(_)));
    assert!(matches!(factor(step.kernel().rows(), &two).unwrap(), Factored::Differs(_)));
}

/// Everything by hand: the law after each step, and what each question sums up.
#[test]
fn the_four_states_by_hand() {
    let first: Vec<i64> = vec![4, 2, 1, 1]; // over 8
    let after = |law: &[i64]| (0..4).map(|y| (0..4).map(|x| law[x] * STEP[x][y]).sum()).collect::<Vec<i64>>();
    let last = after(&after(&first)); // over 128
    assert_eq!(last, [24, 48, 21, 35]);
    let expr = four(false).unwrap();
    let whole = expr.eager(&Limits::default()).unwrap();
    for (ask, want) in [("in_ab", vec![r(7, 16), r(9, 16)]), ("in_a", vec![r(13, 16), r(3, 16)]), ("which", vec![r(3, 16), r(3, 8), r(21, 128), r(35, 128)])] {
        let question = Question::about(&[ask]);
        assert_eq!(row(&expr.eager_answer(&whole, &question).unwrap()), want);
        for mode in [Mode::On, Mode::Off, Mode::Auto { uses: 1 }] {
            assert_eq!(row(&compile(&Program::Expr(expr.clone()), &question, mode, &mut work()).unwrap().answer), want);
        }
    }
}

/// ab | cd for {a, b}, and a | bcd splits once and becomes a | bd | c for {a}. The maps are the coarsest of
/// all 15 that keep the answer and that a step keeps.
#[test]
fn the_blocks_of_the_four_states() {
    let expr = four(false).unwrap();
    let ids = |ask: &str| maps(&expr, ask).of[START].ids().to_vec();
    assert_eq!((ids("in_ab"), ids("in_a"), ids("which")), (vec![0, 0, 1, 1], vec![0, 1, 2, 1], vec![0, 1, 2, 3]));
    let rounds: Vec<Vec<usize>> = maps(&expr, "in_a").splits.iter().filter(|s| s.0 == END).map(|s| s.2.ids().to_vec()).collect();
    assert_eq!(rounds, [vec![0, 1, 1, 1], vec![0, 1, 2, 1]]);
    let (_, step) = step(STEP);
    let mut all: Vec<Partition> = (0..256).map(|c| Partition::by(4, |x| c >> (2 * x) & 3)).collect();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), 15);
    for (ask, start) in [("in_ab", Partition::by(4, |x| x < 2)), ("in_a", Partition::by(4, |x| x < 1))] {
        let good = |p: &&Partition| p.refines(&start).unwrap() && matches!(lump(step.kernel().rows(), p).unwrap(), Factored::Exact(_));
        let found = &maps(&expr, ask).of[START];
        assert!(all.iter().filter(good).all(|p| p.refines(found).unwrap()) && good(&found));
    }
}

#[test]
fn wrong_blocks_are_found_with_a_witness() {
    let expr = four(false).unwrap();
    let question = Question::about(&["in_a"]);
    let two = asking(&maps(&expr, "in_ab"), &expr, &question).unwrap();
    assert_eq!(two.of[START].ids(), [0, 0, 1, 1]);
    let Reused::Differs(w) = reuse(&two, &Program::Expr(expr.clone()), &question, &mut work()).unwrap() else { panic!() };
    assert_eq!((w.node, w.points[0][0].1.as_str(), w.points[1][0].1.as_str(), &w.chances[0].0, &w.chances[1].0), (2, "a", "b", &r(0, 1), &r(1, 1)));
    // the changed row: a goes to ab with 3/4, and b now with 1/2
    let moved = Program::Expr(four(true).unwrap());
    let question = Question::about(&["in_ab"]);
    let Reused::Differs(w) = reuse(&maps(&expr, "in_ab"), &moved, &question, &mut work()).unwrap() else { panic!() };
    assert_eq!((w.within.as_slice(), w.node, &w.chances[0].0, &w.chances[1].0), (&[1][..], 0, &r(3, 4), &r(1, 2)));
    assert_eq!(w.block, [("state".to_string(), vec!["a".to_string(), "b".to_string()])]);
    let again = compile(&moved, &question, Mode::On, &mut work()).unwrap();
    assert_eq!(row(&again.answer)[1], r(59, 128));
    assert_eq!(again.candidate.unwrap().unwrap().maps.of[START].blocks(), 4);
    // maps for one question do not answer another
    assert_eq!(reuse(&maps(&expr, "in_ab"), &Program::Expr(expr), &Question::about(&["in_a"]), &mut work()).unwrap_err().code, Code::Unsupported);
}

fn record(ask: &str) -> Record {
    let done = compile(&Program::Expr(four(false).unwrap()), &Question::about(&[ask]), Mode::On, &mut work()).unwrap();
    let Certificate::Reduced(record) = done.certificate else { panic!("maps are switched on") };
    record
}

#[test]
fn a_record_is_bound_to_everything_in_it() {
    let good = record("in_ab");
    let text = good.text(&mut work()).unwrap();
    assert_eq!(Record::read(&text, &mut work()).unwrap(), good);
    assert!(matches!(recheck::replay(&text), Verdict::Accepted(_)), "{:?}", recheck::replay(&text));
    let mut wrong = vec![];
    let mut put = |name: &'static str, change: &dyn Fn(&mut Record)| {
        let mut other = good.clone();
        change(&mut other);
        assert_ne!(other, good, "{name}");
        wrong.push((name, other.text(&mut work()).unwrap()));
    };
    let moved = Program::Expr(four(true).unwrap()).text();
    put("another model", &|r| r.program = moved.clone());
    put("another start", &|r| r.program = r.program.replacen(r#""1/2","1/4","1/8","1/8""#, r#""1/4","1/4","1/4","1/4""#, 1));
    put("another number of steps", &|r| r.program = r.program.replace(r#""times":2"#, r#""times":3"#));
    put("other labels of an output", &|r| r.program = r.program.replacen(r#"["no","yes"]"#, r#"["yes","no"]"#, 1));
    put("other labels of one state", &|r| r.program = r.program.replacen(r#"["a","b","c","d"]"#, r#"["b","a","c","d"]"#, 1));
    put("another question", &|r| r.question = Question::about(&["in_a"]));
    put("another map", &|r| r.maps.iter_mut().filter(|m| **m == [0, 0, 1, 1]).for_each(|m| *m = vec![0, 1, 1, 0]));
    put("a proof about another question", &|r| r.proofs = record("in_a").proofs);
    put("no proof", &|r| r.proofs.clear());
    put("no parts", &|r| r.parts.clear());
    put("another answer", &|r| {
        let Answer::Table { rows, .. } = &mut r.answer else { panic!() };
        rows[0].swap(0, 1);
    });
    for (name, text) in wrong {
        assert!(matches!(recheck::replay(&text), Verdict::Rejected(_) | Verdict::Unsupported(_)), "{name}");
        if name != "no proof" && name != "no parts" {
            assert!(matches!(recheck::replay(&text), Verdict::Rejected(_)), "{name}: {:?}", recheck::replay(&text));
        }
    }
}

/// If a and b change names everywhere, that is another model, and the record is right about it too. So who has
/// a model has to ask if the record is about that one.
#[test]
fn a_record_can_be_right_about_another_model() {
    let (mut other, own) = (record("in_ab"), Program::Expr(four(false).unwrap()).text());
    let asked = |outputs: &[&str]| json!(Question::about(outputs));
    let about = |r: &Record, question: &Value| recheck::about(&r.text(&mut work()).unwrap(), &own, question);
    assert!(matches!(about(&other, &asked(&["in_ab"])), Verdict::Accepted(_)));
    assert!(matches!(about(&other, &asked(&["in_a"])), Verdict::Rejected(_)));
    other.program = other.program.replace(r#"["a","b","c","d"]"#, r#"["b","a","c","d"]"#);
    assert!(matches!(recheck::replay(&other.text(&mut work()).unwrap()), Verdict::Accepted(_)));
    assert!(matches!(about(&other, &asked(&["in_ab"])), Verdict::Rejected(_)));
}

/// The proof inside is letter by letter what the old planner writes, and it says nothing about the model
/// as given: the old checker accepts it whatever that was.
#[test]
fn an_inner_proof_says_nothing_about_the_model_as_given() {
    let expr = four(false).unwrap();
    let question = Question::about(&["in_ab"]);
    let small = candidate(&expr, &question, &mut work()).unwrap().reduced;
    let proof = prove(&Model::Finite(small), &question, &Rules::all(), &Limits::default(), &[]).unwrap();
    let mut other = record("in_ab");
    assert_eq!(other.proofs, [proof.to_string()]);
    other.program = Program::Expr(four(true).unwrap()).text();
    assert!(matches!(replay(&serde_json::from_str::<Value>(&other.proofs[0]).unwrap()), Verdict::Accepted(_)));
    assert!(matches!(recheck::replay(&other.text(&mut work()).unwrap()), Verdict::Rejected(_)));
}

/// Trees: widths 2, 4 and 8 from the tables and the question alone, and the answer of `Arrow` for four
/// leaves, which has 4,096 points.
#[test]
fn a_tree_has_the_width_of_its_question() {
    for seed in [900, 901] {
        for (ask, width) in [("parity", 2), ("mod4", 4), ("mod8", 8)] {
            let given = Case::read(&format!("tree/mod8/n4/s{seed}/{ask}")).unwrap().make().unwrap();
            let expr = given.program.expr().unwrap();
            let done = compile(&given.program, &given.question, Mode::On, &mut work()).unwrap();
            let maps = done.candidate.unwrap().unwrap().maps;
            assert!(maps.of[..maps.of.len() - 3].iter().all(|m| (m.points(), m.blocks()) == (8, width)), "{ask}");
            let right = oracle(expr, &given.question, &mut Work::new(Caps::tiny())).unwrap();
            assert_eq!(done.answer.differs(&right), None);
            let Certificate::Reduced(record) = done.certificate else { panic!() };
            assert!(matches!(recheck::replay(&record.text(&mut work()).unwrap()), Verdict::Accepted(_)));
        }
    }
}

/// With 64 leaves no table over all of them can be made, and the oracle says no before it starts. The compiler
/// never asks for one, and both ways have the same answer.
#[test]
fn a_tree_is_never_looked_at_as_a_whole() {
    let given = Case::read("tree/mod8/n64/s900/mod4").unwrap().make().unwrap();
    let mut answers = vec![];
    for mode in [Mode::On, Mode::Off] {
        let mut work = work();
        answers.push(compile(&given.program, &given.question, mode, &mut work).unwrap().answer);
        assert_eq!(work.visited(), 0);
        assert!(work.stages.values().all(|c| c.largest_table <= Some(512)));
    }
    assert_eq!(answers[0], answers[1]);
    let expr = given.program.expr().unwrap();
    for caps in [Caps::default(), Caps::tiny()] {
        assert_eq!(oracle(expr, &given.question, &mut Work::new(caps)).unwrap_err().code, Code::TooLong);
    }
}

/// The text of a program is that of `Expr::to_json`, and is read back without it.
#[test]
fn a_program_is_written_and_read_a_table_at_a_time() {
    let tree = Case::read("tree/mod8/n8/s900/parity").unwrap().make().unwrap().program;
    for program in [Program::Expr(four(false).unwrap()), tree] {
        let text = program.text();
        // the fields of an object can come in another order
        assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), json!({ "expr": program.expr().unwrap().to_json() }));
        assert_eq!(Program::read(&text).unwrap(), program);
    }
}

/// One draw that is read twice needs what both readers need, and is still one draw.
#[test]
fn a_draw_that_is_read_twice() {
    let three = wire("x", &["0", "1", "2"]).unwrap();
    let names = [wire("l", &["0", "1", "2"]).unwrap(), wire("r", &["0", "1", "2"]).unwrap()];
    let is = |from: &_, to: &str, k: usize| Expr::table(std::slice::from_ref(from), &[bit(to)], &(0..3).map(|x| vec![rat_int((x != k) as i64), rat_int((x == k) as i64)]).collect::<Vec<_>>()).unwrap();
    let expr = Expr::then(vec![
        Expr::state(&three, &[r(1, 2), r(1, 3), r(1, 6)]).unwrap(),
        Expr::pick(&[three], &[("l", "x"), ("r", "x")]).unwrap(),
        Expr::beside(vec![is(&names[0], "u", 0), is(&names[1], "v", 1)]).unwrap(),
    ])
    .unwrap();
    for (outputs, blocks) in [(vec!["u"], 2), (vec!["v"], 2), (vec!["u", "v"], 3)] {
        let question = Question::about(&outputs);
        let done = compile(&Program::Expr(expr.clone()), &question, Mode::On, &mut work()).unwrap();
        assert_eq!(done.candidate.as_ref().unwrap().as_ref().unwrap().maps.of[0].blocks(), blocks);
        let right = expr.eager_answer(&expr.eager(&Limits::default()).unwrap(), &question).unwrap();
        assert_eq!(done.answer.differs(&right), None);
        let Certificate::Reduced(record) = done.certificate else { panic!() };
        assert!(matches!(recheck::replay(&record.text(&mut work()).unwrap()), Verdict::Accepted(_)));
    }
}

/// How far an `Expr` gets with a running count, from the shapes alone: the largest table is over the
/// limit of the library with 707 draws in a chain and with 158 in a balanced tree.
#[test]
fn a_count_does_not_fit_into_an_expression() {
    let most = iprob::arrow::MAX_ENTRIES;
    let chain = |n: usize| n * 2 * (n + 1);
    let tree = |n: usize| (n / 2 + 1) * (n.div_ceil(2) + 1) * (n + 1);
    assert_eq!([chain(706), chain(707), tree(157), tree(158)].map(|n| n > most), [false, true, false, true]);
}

/// Nothing in the compiler or in the check calls what makes a table of the whole model.
#[test]
fn no_file_calls_what_makes_the_whole_table() {
    let files = [
        include_str!("local.rs"),
        include_str!("refine.rs"),
        include_str!("hierarchy.rs"),
        include_str!("structural.rs"),
        include_str!("record.rs"),
        include_str!("compile.rs"),
        include_str!("verify.rs"),
    ];
    for file in files {
        let code = file.split("#[cfg(test)]").next().unwrap();
        for name in [".eager(", ".eager_answer(", ".interpret(", ".diagram(", ".graph(", ".joint(", "Arrow::copy("] {
            assert!(!code.contains(name), "{name}");
        }
    }
    let flat = four(false).unwrap().flat();
    assert!(discover(&flat, &[flat.outputs[0]], &mut work()).is_ok());
}

/// Before the freeze no seed that is kept back makes a model and there is no full run. After it the list of what is open is empty, and
/// only the cases in the manifest can be made. No test makes one.
#[test]
fn seeds_that_are_kept_back_are_refused() {
    let manifest = crate::cases::manifest().unwrap();
    let frozen = manifest["frozen"] == json!(true);
    assert_eq!(frozen, manifest["open"] == json!([]));
    for id in crate::cases::listed(&manifest["confirm"]).unwrap() {
        assert_eq!(Case::read(&id).unwrap().allowed().is_ok(), frozen, "{id}");
    }
    let pilot = crate::cases::listed(&manifest["pilot"]).unwrap();
    assert!(pilot.iter().all(|id| Case::read(id).unwrap().allowed().is_ok()));
    for id in ["tree/mod8/n8/s601/parity", "tree/mod8/n4/s606/parity", "tree/mod8/n4/s1/parity"] {
        assert_eq!(Case::read(id).unwrap().make().unwrap_err().code, Code::Unsupported, "{id}");
    }
    if !frozen {
        assert_eq!(crate::bench::run(std::path::Path::new("nowhere"), false).unwrap_err().code, Code::Unsupported);
    }
}

/// The limits in the manifest are those of the program.
#[test]
fn the_limits_are_those_of_the_manifest() {
    let (limits, caps) = (&crate::cases::manifest().unwrap()["limits"], Caps::default());
    let have = json!({ "cells": caps.cells, "numbers": caps.numbers, "record_bytes": caps.record, "assignments": caps.assignments });
    for (name, value) in have.as_object().unwrap() {
        assert_eq!(limits[name], *value, "{name}");
    }
}

/// The same model with other names for all wires and labels and with the labels of each wire in another order. A wire has one new name and
/// one new order wherever it comes up.
fn disguised(expr: &Expr, new: &mut dyn FnMut(&Space) -> (Space, Vec<usize>)) -> Expr {
    let mut wires = |all: &[Space]| all.iter().map(&mut *new).unzip::<_, _, Vec<Space>, Vec<Vec<usize>>>();
    // `order[k]` is the old place of the new label `k`
    let place = |x: usize, orders: &[Vec<usize>]| {
        let sizes: Vec<usize> = orders.iter().map(Vec::len).collect();
        crate::plan::digits(x, &sizes).iter().zip(orders).fold(0, |all, (&v, order)| all * order.len() + order[v])
    };
    match expr.op() {
        Op::Then(parts) => Expr::then(parts.iter().map(|p| disguised(p, new)).collect()).unwrap(),
        Op::Beside(parts) => Expr::beside(parts.iter().map(|p| disguised(p, new)).collect()).unwrap(),
        Op::Repeat(body, times) => Expr::repeat(disguised(body, new), *times).unwrap(),
        Op::Pick(_) => panic!("no case has one"),
        Op::Table(table) => {
            let ((from, high), (to, wide)) = (wires(expr.from()), wires(expr.to()));
            let row = |x: usize| (0..table.target().size()).map(|y| table.at(place(x, &high))[place(y, &wide)].clone()).collect();
            Expr::table(&from, &to, &(0..table.source().size()).map(row).collect::<Vec<_>>()).unwrap()
        }
    }
}

/// Names of wires, labels and their order give nothing away: with all of them changed at random the blocks that are found are the
/// same points, the choice of `auto` is the same, and so is the answer.
#[test]
fn names_and_the_order_of_labels_tell_the_compiler_nothing() {
    let mut g = ChaCha8Rng::seed_from_u64(900);
    let cases = ["four/plain/n4/s0/in_ab", "four/plain/n4/s0/in_a", "tree/mod8/n8/s900/parity", "tree/mod8/n16/s900/mod4", "tree/mod8/n16/s900/mod8", "tree/even/n16/s900/parity", "tree/planted/n16/s900/block", "tree/noisy/n8/s900/block", "tree/random/n16/s900/parity", "chain/blocks/n16/s900/block", "chain/nearly/n16/s900/block"];
    for id in cases {
        let given = Case::read(id).unwrap().make().unwrap();
        let expr = given.program.expr().unwrap();
        let mut known = std::collections::BTreeMap::new();
        let mut new = |old: &Space| {
            let count = known.len();
            known.entry(old.name()).or_insert_with(|| {
                let mut order: Vec<usize> = (0..old.size()).collect();
                order.shuffle(&mut g);
                let labels: Vec<String> = (0..old.size()).map(|k| format!("{:x}", (k * 7_919 + count * 104_729 + 12_345) % 1_000_003)).collect();
                (wire(&format!("x{}", (count * 37 + 11) % 101), &labels.iter().map(String::as_str).collect::<Vec<_>>()).unwrap(), order)
            }).clone()
        };
        let other = disguised(expr, &mut new);
        let asked = &expr.to()[expr.places(&given.question).unwrap()[0]];
        let (output, order) = new(asked);
        let question = Question::about(&[&output.name()]);
        let [(a, old), (b, there)] = [(expr, &given.question), (&other, &question)].map(|(e, q)| (candidate(e, q, &mut work()).unwrap().maps, e.flat()));
        for w in 0..old.wires.len() {
            let order = new(&old.wires[w]).1;
            assert_eq!(there.wires[w].size(), order.len());
            assert_eq!(b.of[w], Partition::by(order.len(), |k| a.of[w].ids()[order[k]]), "{id}: wire {w}");
        }
        let done = [(expr.clone(), &given.question), (other, &question)].map(|(e, q)| compile(&Program::Expr(e), q, Mode::Auto { uses: 1 }, &mut work()).unwrap());
        assert_eq!(done[0].choice.take_reduced, done[1].choice.take_reduced, "{id}");
        let [a, b] = done.map(|d| row(&d.answer));
        assert_eq!(b, order.iter().map(|&k| a[k].clone()).collect::<Vec<_>>(), "{id}");
    }
}

/// The checker reads the wiring itself, so a program that is no expression at all is rejected, although every
/// table in it is right.
#[test]
fn a_program_that_does_not_fit_together_is_rejected() {
    let good = record("in_ab");
    let named = |a: &str| format!(r#""name":"{a}""#);
    let state = r#"["a","b","c","d"]"#;
    let nth = |text: &str, k: usize, a: &str, b: &str| {
        let at = text.match_indices(a).nth(k).expect("it is there").0;
        format!("{}{b}{}", &text[..at], &text[at + a.len()..])
    };
    // the wire `state` is written four times: once made, twice in the step and once read
    for k in 0..4 {
        for (a, b) in [(named("state"), named("other")), (state.into(), r#"["a","b","d","c"]"#.into()), (state.into(), r#"["a","a","c","d"]"#.into())] {
            let mut other = good.clone();
            other.program = nth(&good.program, k, &a, &b);
            assert!(Program::read(&other.program).is_err(), "{k} {b}");
            assert!(matches!(recheck::replay(&other.text(&mut work()).unwrap()), Verdict::Rejected(_)), "{k} {b}");
        }
    }
    let mut other = good.clone();
    other.program = nth(&good.program, 0, &named("in_a"), &named("in_ab"));
    assert!(matches!(recheck::replay(&other.text(&mut work()).unwrap()), Verdict::Rejected(_)));
}
