//! Slow and separate checks.
//!
//! What is right is worked out here from what the words mean: an output can follow if there is any
//! place in between, and a chance is a sum over all of them. It is done in whole numbers, by loops
//! that look at everything. No function that is checked is used for that. What is shared is the
//! generator of the cases, the type for a fraction, and `Arrow` as what holds the tables.
//!
//! A way that refuses gives no answer. That is counted apart, and never read as "impossible".

use crate::bench::{self, Case};
use crate::plan::{refuse, Code, Limits, Outcome, Question, Rules};
use crate::runner::sha256;
use crate::support::{between, composed, reached};
use crate::{compiler, components, expr::Expr, finite, require};
use iprob::{rat_f64, rat_one, rat_zero, Arrow, Diagram, Filtration, Information, Rational, Space};
use iprob_symmetry::{Partition, Relation};
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

// ------------------------------------------------------------------ what is right

/// Which outputs can follow each input: those for which there is any place in between.
fn exists(first: &[Vec<bool>], next: &[Vec<bool>], outputs: usize) -> Vec<Vec<bool>> {
    first.iter().map(|row| (0..outputs).map(|y| (0..next.len()).any(|h| row[h] && next[h][y])).collect()).collect()
}

/// The chance of each output after each input, as text. All in whole numbers: the first table over
/// one total for each row, and the second one over one for everything.
fn chances(first: &[Vec<Rational>], next: &[Vec<Rational>]) -> Vec<Vec<String>> {
    let total = |numbers: &mut dyn Iterator<Item = &Rational>| numbers.fold(BigInt::from(1), |n, p| n.lcm(p.denom()));
    let whole = |row: &[Rational], under: &BigInt| row.iter().map(|p| p.numer() * (under / p.denom())).collect::<Vec<_>>();
    let under = total(&mut next.iter().flatten());
    let next: Vec<_> = next.iter().map(|row| whole(row, &under)).collect();
    let row = |row: &Vec<Rational>| {
        let own = total(&mut row.iter());
        let (row, all) = (whole(row, &own), &own * &under);
        let sum = |y: usize| row.iter().zip(&next).fold(BigInt::ZERO, |sum, (a, to)| sum + a * &to[y]);
        (0..next[0].len()).map(|y| text(&sum(y), &all)).collect()
    };
    first.iter().map(row).collect()
}

/// A fraction as text, in its lowest terms.
fn text(above: &BigInt, below: &BigInt) -> String {
    let both = above.gcd(below);
    let [above, below] = [above, below].map(|n| n / &both);
    if below == BigInt::from(1) { above.to_string() } else { format!("{above}/{below}") }
}

fn written(rows: &[Vec<Rational>]) -> Vec<Vec<String>> {
    rows.iter().map(|row| row.iter().map(|p| text(p.numer(), p.denom())).collect()).collect()
}

fn above(rows: &[Vec<Rational>]) -> Vec<Vec<bool>> {
    rows.iter().map(|row| row.iter().map(|p| p.numer().sign() == Sign::Plus).collect()).collect()
}

/// The group of each point, by giving each point the smallest number near it until nothing
/// changes, or on a large graph by walking. Groups are numbered as they first appear.
fn groups(points: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut near = vec![vec![]; points];
    for &(a, b) in edges {
        near[a].push(b);
        near[b].push(a);
    }
    let (mut group, mut found) = (vec![usize::MAX; points], 0);
    for start in 0..points {
        if group[start] != usize::MAX {
            continue;
        }
        group[start] = found;
        let mut open = vec![start];
        while let Some(at) = open.pop() {
            for &to in &near[at] {
                if group[to] == usize::MAX {
                    group[to] = found;
                    open.push(to);
                }
            }
        }
        found += 1;
    }
    group
}

// ------------------------------------------------------------------ the compiler as a program

/// Ask the program `compile_exactly`, which has to be built already, and give back its whole
/// proof. The answer is at `answer`, with all names and labels. It runs as a process of its own.
/// `RELATIONS_COMPILER` in the environment can name another build of it.
pub fn compiler(model: &Value, outputs: &[&str]) -> Outcome<Value> {
    // next to this program, or for a test in `examples` of a directory further up
    let here = std::env::current_exe()?;
    let near = here.ancestors().skip(1).flat_map(|up| [up.join("compile_exactly"), up.join("examples/compile_exactly")]);
    let Some(program) = std::env::var_os("RELATIONS_COMPILER").map(Into::into).into_iter().chain(near).find(|path| path.is_file()) else {
        return refuse(Code::Unsupported, "first do `cargo build --release -p iprob --example compile_exactly`");
    };
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let k = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = std::env::temp_dir().join(format!("iprob-relations-{}-{k}.json", std::process::id()));
    std::fs::write(&file, json!({ "model": model, "question": { "outputs": outputs, "domain": "all" } }).to_string())?;
    let done = Command::new(program).arg("plan").arg(&file).output();
    std::fs::remove_file(&file)?;
    let done = done?;
    if !done.status.success() {
        return refuse(Code::Unsupported, String::from_utf8_lossy(&done.stderr).trim());
    }
    Ok(serde_json::from_slice(&done.stdout)?)
}

fn labels(space: &Space) -> Vec<String> {
    (0..space.size()).map(|k| space.label(k)).collect()
}

/// Two tables as the text that the program reads.
fn model(tables: &[Arrow; 2]) -> Value {
    let wire = |s: &Space| json!([{ "name": s.name(), "labels": labels(s) }]);
    let table = |t: &Arrow| json!({ "table": { "from": wire(t.source()), "to": wire(t.target()), "rows": written(t.kernel().rows()) } });
    json!({ "finite": { "then": tables.each_ref().map(table) } })
}

/// Chances by the labels of input and output, whatever their places are.
type Named = BTreeMap<(String, String), String>;

fn named(from: &[String], to: &[String], rows: &[Vec<String>]) -> Outcome<Named> {
    require(rows.len() == from.len() && rows.iter().all(|row| row.len() == to.len()), "there is one chance for each pair of labels")?;
    Ok(from.iter().zip(rows).flat_map(|(a, row)| to.iter().zip(row).map(move |(b, p)| ((a.clone(), b.clone()), p.clone()))).collect())
}

/// What the program answers, by labels.
fn asked(tables: &[Arrow; 2]) -> Outcome<Named> {
    let table = compiler(&model(tables), &[&tables[1].target().name()])?["answer"]["table"].clone();
    let wire = |what: &str, space: &Space| {
        let ok = table[what].as_array().is_some_and(|all| all.len() == 1) && table[what][0]["name"] == json!(space.name());
        require(ok, "the program answers about the right wires")?;
        Outcome::Ok(serde_json::from_value::<Vec<String>>(table[what][0]["labels"].clone())?)
    };
    named(&wire("inputs", tables[0].source())?, &wire("outputs", tables[1].target())?, &serde_json::from_value::<Vec<Vec<String>>>(table["rows"].clone())?)
}

// ------------------------------------------------------------------ checks

/// How often each way answered, and how often it refused.
type Tally = BTreeMap<&'static str, [usize; 2]>;

/// What `work` gives, or nothing if it refuses. An error of any other kind stays one.
fn allowed<T>(work: Outcome<T>) -> Outcome<Option<T>> {
    match work {
        Err(why) if matches!(why.code, Code::Unsupported | Code::TooLarge | Code::TooLong) => Ok(None),
        other => other.map(Some),
    }
}

fn count<T>(tally: &mut Tally, way: &'static str, found: &Option<T>) {
    tally.entry(way).or_default()[usize::from(found.is_none())] += 1;
}

/// Every way must give the chances that are worked out here, and so the right places above 0.
fn products(tables: &[Arrow; 2], tally: &mut Tally) -> Outcome<Vec<Vec<String>>> {
    let [first, next] = tables;
    let want = chances(first.kernel().rows(), next.kernel().rows());
    for way in compiler::WAYS {
        let found = allowed(compiler::prepare(way, first, next, &Limits::default(), &mut Default::default()).and_then(|ready| ready(&mut Default::default())))?;
        count(tally, way, &found);
        require(found.is_none_or(|rows| written(&rows) == want), &format!("`{way}` gives the right chances"))?;
    }
    let can = exists(&above(first.kernel().rows()), &above(next.kernel().rows()), next.target().size());
    let pairs = |rows: &[Vec<bool>]| rows.iter().map(|row| (0..row.len()).filter(|&y| row[y]).collect()).collect::<Vec<BTreeSet<_>>>();
    require(composed(first, next)? == pairs(&can), "`composed` finds what can follow")?;
    require(want.iter().zip(&can).all(|(row, can)| row.iter().zip(can).all(|(p, can)| (p != "0") == *can)), "a chance is above 0 exactly if there is a place in between")?;
    Ok(want)
}

/// All 64 relations from 2 to 3 points with all 64 from 3 to 2, empty rows too. Those without
/// empty rows are also done as tables of chances, in every way.
fn small(tally: &mut Tally) -> Outcome<String> {
    let relation = |bits: usize, rows: usize, columns: usize| -> Vec<Vec<bool>> {
        (0..rows).map(|i| (0..columns).map(|j| bits >> (i * columns + j) & 1 == 1).collect()).collect()
    };
    let list = |row: &[bool]| (0..row.len()).filter(|&k| row[k]).collect::<Vec<_>>();
    let [x, h, y] = [("x", 2), ("h", 3), ("y", 2)].map(|(name, n)| Space::numbered(name, n));
    let (x, h, y) = (x?, h?, y?);
    let (mut full, mut lost, mut kept) = (0, 0, 0);
    for (a, b) in (0..64).flat_map(|a| (0..64).map(move |b| (a, b))) {
        let (first, next) = (relation(a, 2, 3), relation(b, 3, 2));
        let can = exists(&first, &next, 2);
        // the same as one graph: 0 and 1 are inputs, 2 to 4 in between, and 5 and 6 are outputs
        let edges = |rows: &[Vec<bool>], from: usize, to: usize| rows.iter().enumerate().flat_map(|(i, row)| list(row).into_iter().map(move |j| (from + i, to + j, ()))).collect::<Vec<_>>();
        let graph = &Relation::new(&[0, 0, 1, 1, 1, 2, 2], [edges(&first, 0, 2), edges(&next, 2, 5)].concat())?;
        let (from, into) = (|k: usize| graph.from(k).iter().map(|e| e.0), |k: usize| graph.into(k).iter().map(|e| e.0));
        for k in 0..2 {
            let ahead: Vec<usize> = reached(reached([k], |k| list(&first[k])), |k| list(&next[k])).into_iter().collect();
            require(ahead == list(&can[k]), "`reached` goes forwards")?;
            let there: Vec<usize> = reached(reached([k], from), from).into_iter().map(|y| y - 5).collect();
            require(there == ahead, "a graph gives the same places")?;
            let want: Vec<usize> = (0..2).filter(|&x| can[x][k]).collect();
            require(reached(reached([5 + k], into), into).into_iter().collect::<Vec<_>>() == want, "`reached` goes backwards")?;
        }
        // One edge less. The answer changes exactly if that edge was the only way to some output.
        for (i, j) in (0..2).flat_map(|i| (0..3).map(move |j| (i, j))).filter(|&(i, j)| first[i][j]) {
            let mut less = first.clone();
            less[i][j] = false;
            let only = (0..2).any(|y| next[j][y] && (0..3).filter(|&h| first[i][h] && next[h][y]).count() == 1);
            require((exists(&less, &next, 2) != can) == only, "an edge matters if there is no other way")?;
            *if only { &mut lost } else { &mut kept } += 1;
        }
        if [&first, &next].iter().any(|rows| rows.iter().any(|row| !row.contains(&true))) {
            continue;
        }
        full += 1;
        let chance = |row: &Vec<bool>| {
            let total: i64 = list(row).iter().map(|&k| k as i64 + 1).sum();
            row.iter().enumerate().map(|(k, on)| Rational::new((i64::from(*on) * (k as i64 + 1)).into(), total.into())).collect()
        };
        let [one, two] = [&first, &next].map(|rows| rows.iter().map(chance).collect::<Vec<Vec<_>>>());
        let tables = [Arrow::new(&x, &h, &one)?, Arrow::new(&h, &y, &two)?];
        products(&tables, tally)?;
        for (i, k) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let by: Vec<usize> = (0..3).filter(|&h| first[i][h] && next[h][k]).collect();
            require(between(&tables[0], &tables[1], i, k)? == by, "`between` finds every place in between")?;
        }
    }
    Ok(format!("all 4096 pairs of small relations, {full} of them as chances. One edge less changed the answer {lost} times and did not {kept} times"))
}

/// The cases of the pilot, by label and fraction, against `Arrow` and the program.
fn pilots(tally: &mut Tally) -> Outcome<String> {
    let mut done = [0, 0];
    for id in bench::cases(true)? {
        let case = Case::read(&id)?;
        if case.family == "parts" {
            let edges = case.edges()?;
            parts(case.size, &edges, tally)?;
            done[1] += 1;
            continue;
        }
        let tables = case.tables()?;
        let want = products(&tables, tally)?;
        let arrow = tables[0].then(&tables[1])?;
        let [from, to] = [arrow.source(), arrow.target()].map(labels);
        let right = named(&from, &to, &written(arrow.kernel().rows()))?;
        require(named(&labels(tables[0].source()), &labels(tables[1].target()), &want)? == right, "`Arrow` gives the same for every label")?;
        require(asked(&tables)? == right, "the program gives the same for every label")?;
        done[0] += 1;
    }
    Ok(format!("{} products of size 8 by label and fraction, also with `Arrow` and the program, and {} graphs", done[0], done[1]))
}

fn parts(points: usize, edges: &[(usize, usize)], tally: &mut Tally) -> Outcome<Vec<usize>> {
    let want = groups(points, edges);
    for way in components::WAYS {
        let found = allowed(components::prepare(way, points, edges).and_then(|ready| ready(&mut Default::default())))?;
        count(tally, way, &found);
        require(found.is_none_or(|found| found == want), &format!("`{way}` gives the right groups"))?;
    }
    Ok(want)
}

/// All graphs on four points. With one edge more the groups can only get larger.
fn graphs(tally: &mut Tally) -> Outcome<String> {
    let pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let space = Space::numbered("p", 4)?;
    let mut steps = 0;
    for bits in 0..64 {
        let some = |bits: usize| (0..6).filter(|k| bits >> k & 1 == 1).map(|k| pairs[k]).collect::<Vec<_>>();
        let fine = parts(4, &some(bits), tally)?;
        for k in (0..6).filter(|k| bits >> k & 1 == 0) {
            let coarse = parts(4, &some(bits | 1 << k), tally)?;
            let within = |a: &[usize], b: &[usize]| pairs.iter().all(|&(i, j)| a[i] != a[j] || b[i] == b[j]);
            require(within(&fine, &coarse), "joining more never separates")?;
            let level = |group: &[usize]| Information::by(&space, |k| group[k]).atoms().atoms().to_vec();
            for (one, two) in [(&coarse, &fine), (&fine, &coarse)] {
                require(Filtration::new(&[level(one), level(two)])?.increasing() == within(two, one), "`increasing` says when the levels are in order")?;
            }
            steps += 1;
        }
    }
    Ok(format!("all 64 graphs on 4 points, and {steps} pairs of levels in both orders"))
}

/// All directed graphs on three points. Turning an edge around is seen by what can be reached, and
/// never by what is joined.
fn directions() -> Outcome<String> {
    let pairs = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];
    // what can be reached in any number of steps, 0 too, by adding pairs until nothing is new
    let closed = |edges: &[(usize, usize)]| {
        let mut all: BTreeSet<(usize, usize)> = edges.iter().copied().chain((0..3).map(|k| (k, k))).collect();
        loop {
            let more: Vec<_> = all.iter().flat_map(|a| all.iter().filter(|b| a.1 == b.0).map(|b| (a.0, b.1))).filter(|p| !all.contains(p)).collect();
            if more.is_empty() {
                return all;
            }
            all.extend(more);
        }
    };
    let (mut seen, mut missed, mut joined) = (0, 0, 0);
    for bits in 0..64 {
        let edges: Vec<_> = (0..6).filter(|k| bits >> k & 1 == 1).map(|k| pairs[k]).collect();
        let all = closed(&edges);
        let walked: BTreeSet<_> = (0..3)
            .flat_map(|k| {
                let step = |k: usize| edges.iter().filter(|e| e.0 == k).map(|e| e.1).collect::<Vec<_>>();
                let mut now = BTreeSet::from([k]);
                (0..2).for_each(|_| now.extend(reached(now.clone(), step)));
                now.into_iter().map(move |to| (k, to))
            })
            .collect();
        require(walked == all, "steps of `reached` find everything that can be reached")?;
        let group = groups(3, &edges);
        require(Partition::joining(3, edges.iter().copied())?.ids() == group, "`joining` finds the groups")?;
        require(all.iter().all(|&(a, b)| group[a] == group[b]), "what is reached is joined")?;
        joined += pairs.iter().filter(|p| group[p.0] == group[p.1] && !all.contains(p)).count();
        for (k, &(a, b)) in edges.iter().enumerate().filter(|(_, e)| !edges.contains(&(e.1, e.0))) {
            let mut turned = edges.clone();
            turned[k] = (b, a);
            require(groups(3, &turned) == group, "joining does not see a direction")?;
            *if closed(&turned) != all { &mut seen } else { &mut missed } += 1;
        }
    }
    require(joined > 0 && seen > 0, "a direction can matter")?;
    Ok(format!("all 64 directed graphs on 3 points. An edge that was turned around changed what is reached {seen} times and did not {missed} times. {joined} pairs are joined and not reached"))
}

/// Inputs that are wrong on purpose, or that look like others and are not.
fn mutations(tally: &mut Tally) -> Outcome<String> {
    let case = |shape: &str| Case::read(&format!("product/{shape}/n8/s900"))?.tables();
    let tables = case("one")?;
    let [first, next] = &tables;
    let (h, y) = (first.target(), next.target());
    let want = products(&tables, tally)?;

    // One number becomes 0, and what it was goes to another place.
    let mut rows = first.kernel().rows().to_vec();
    let from = rows[0].iter().position(|p| *p != rat_zero()).expect("a row adds to 1");
    let to = (0..8).find(|&k| written(&[next.at(k).to_vec()]) != written(&[next.at(from).to_vec()]) && k != from).expect("not all rows are the same");
    rows[0].swap(from, to);
    let moved = [Arrow::new(first.source(), h, &rows)?, next.clone()];
    require(products(&moved, tally)? != want, "a moved 0 changes the chances")?;
    require(composed(&moved[0], next)? != composed(first, next)?, "a moved 0 changes what can follow")?;

    // The same plan and the same shapes, and other zeros. A way that is ready keeps its own tables.
    let other = case("two")?;
    let others = products(&other, tally)?;
    require(others != want, "the two cases differ")?;
    for way in compiler::WAYS {
        let ready = |t: &'static str, tables: &'_ [Arrow; 2]| compiler::prepare(t, &tables[0], &tables[1], &Limits::default(), &mut Default::default()).map(drop);
        if allowed(ready(way, &tables))?.is_none() || allowed(ready(way, &other))?.is_none() {
            continue;
        }
        let [a, b] = [&tables, &other].map(|t| compiler::prepare(way, &t[0], &t[1], &Limits::default(), &mut Default::default()));
        let (a, b) = (a?, b?);
        for (ready, want) in [(&a, &want), (&b, &others), (&a, &want)] {
            if let Some(found) = allowed(ready(&mut Default::default()))? {
                require(written(&found) == *want, &format!("`{way}` does not mix up two cases of one shape"))?;
            }
        }
    }
    let one = |t: &Arrow| Expr::arrow(&[t.source().clone()], &[t.target().clone()], Arc::new(t.clone()));
    let expr = |t: &[Arrow; 2]| Expr::then(t.iter().map(one).collect::<Outcome<_>>()?);
    let (plan, _) = finite::compile(&expr(&tables)?, &Question::about(&["y"]), &Rules::all(), &Limits::default())?;
    let answer = json!(finite::ready(&expr(&other)?, &plan, &Limits::default())?.run(&mut ())?);
    require(answer["table"]["rows"] == json!(others), "a plan that is used again gives the chances of the new tables")?;

    // As many points, with the same labels in another order or with another name.
    let back: Vec<String> = labels(h).into_iter().rev().collect();
    let back: Vec<&str> = back.iter().map(String::as_str).collect();
    for space in [Space::new("h", &back)?, Space::numbered("g", 8)?] {
        let wrong = [first.clone(), Arrow::new(&space, y, next.kernel().rows())?];
        for way in compiler::WAYS {
            let found = compiler::prepare(way, &wrong[0], &wrong[1], &Limits::default(), &mut Default::default());
            require(found.is_err_and(|why| why.code == Code::Malformed), &format!("`{way}` refuses other labels in between"))?;
        }
        require(composed(&wrong[0], &wrong[1]).is_err() && between(&wrong[0], &wrong[1], 0, 0).is_err(), "other labels in between are refused")?;
        require(first.then(&wrong[1]).is_err(), "`Arrow` refuses them too")?;
        // `asked` is an error also if the program is not there, so that was looked at before.
        require(asked(&tables).is_ok() && asked(&wrong).is_err(), "the program refuses them too")?;
    }
    // The labels of the outputs in another order. By place nothing is different.
    let turned: Vec<String> = labels(y).into_iter().rev().collect();
    let [x, y] = [first.source(), y].map(labels);
    require(named(&x, &y, &want)? != named(&x, &turned, &want)?, "outputs with their labels changed are found by label")?;

    // A chance that is 0 as a float.
    let tiny = Rational::new(1.into(), BigInt::from(10).pow(400));
    let [x, h, y] = [("x", 1), ("h", 2), ("y", 2)].map(|(name, n)| Space::numbered(name, n));
    let (x, h, y) = (x?, h?, y?);
    let small = [Arrow::new(&x, &h, &[vec![rat_one() - &tiny, tiny.clone()]])?, Arrow::new(&h, &y, &[vec![rat_one(), rat_zero()], vec![rat_zero(), rat_one()]])?];
    let chance = &products(&small, tally)?[0][1];
    require(rat_f64(&tiny) == 0.0 && *chance == format!("1/1{}", "0".repeat(400)) && between(&small[0], &small[1], 0, 1)? == [1], "a tiny chance is not 0")?;
    require(asked(&small)?.values().any(|p| p == chance), "the program keeps a tiny chance")?;
    Ok("a moved 0, other labels, another name, one plan for other zeros, and a chance of 10^-400".into())
}

/// Things that have to be different two by two, and a coin that has nothing to do with them.
fn different(things: usize, values: usize) -> iprob::Result<Arrow> {
    let half = Rational::new(1.into(), values.into());
    let mut diagram = Diagram::new().with(&Space::numbered("coin", 2)?, &[], &[third()])?;
    for k in 0..things {
        diagram = diagram.with(&Space::numbered(&format!("t{k}"), values)?, &[], &[vec![half.clone(); values]])?;
    }
    let mut seen = vec![];
    for (i, j) in (0..things).flat_map(|j| (0..j).map(move |i| (i, j))) {
        let rows: Vec<_> = (0..values * values).map(|k| yes(k / values != k % values)).collect();
        seen.push(format!("{i} is not {j}"));
        diagram = diagram.with(&Space::numbered(&seen[seen.len() - 1], 2)?, &[&format!("t{i}"), &format!("t{j}")], &rows)?;
    }
    diagram.given(&seen.iter().map(|name| (name.as_str(), "1")).collect::<Vec<_>>(), &["coin"])
}

fn third() -> Vec<Rational> {
    vec![Rational::new(1.into(), 3.into()), Rational::new(2.into(), 3.into())]
}

fn yes(is: bool) -> Vec<Rational> {
    if is { vec![rat_zero(), rat_one()] } else { vec![rat_one(), rat_zero()] }
}

/// What is possible for every pair can be impossible for all together. And a search that gives up
/// has not found out anything.
fn unknown() -> Outcome<String> {
    let fits = |at: [usize; 3], pairs: &[(usize, usize)]| pairs.iter().all(|&(i, j)| at[i] != at[j]);
    let count = |values: usize, pairs: &[(usize, usize)]| (0..values.pow(3)).filter(|k| fits([k / values / values, k / values % values, k % values], pairs)).count();
    let pairs = [(0, 1), (0, 2), (1, 2)];
    require(pairs.iter().all(|&pair| count(2, &[pair]) == 4), "each pair of bits can be different")?;
    require(count(2, &pairs[..2]) == 2 && count(2, &pairs) == 0 && count(3, &pairs) == 6, "three bits cannot all be different, and three values can")?;
    // As steps: two that change a bit lead back to it, and one that changes it leads away.
    let change = [vec![false, true], vec![true, false]];
    let twice = exists(&change, &change, 2);
    require((0..2).all(|x| (0..2).all(|y| !(twice[x][y] && change[x][y]))), "two changes are never one")?;
    let says = |found: iprob::Result<Arrow>| found.map_or_else(|why| why.to_string(), |a| if a.at(0) == third() { "right".into() } else { "wrong".into() });
    require(says(different(3, 3)) == "right", "three things and three values are possible")?;
    require(says(different(3, 2)).contains("impossible"), "three things and two values are impossible")?;
    // Nine things and eight values are impossible too. The search stops before it knows.
    let why = says(different(9, 8));
    require(why.contains("the limit is") && !why.contains("impossible"), "a search that gives up does not say impossible")?;
    // Here only the very last of 262,144 combinations is possible, and the search stops after
    // 100,000 steps. The answer must still be right.
    let last = |things: usize| {
        let mut diagram = Diagram::new().with(&Space::numbered("coin", 2)?, &[], &[third()])?;
        for k in 0..things {
            diagram = diagram.with(&Space::numbered(&format!("t{k}"), 8)?, &[], &[vec![Rational::new(1.into(), 8.into()); 8]])?;
        }
        diagram = diagram.with(&Space::numbered("all0", 2)?, &["t0"], &(0..8).map(|k| yes(k == 7)).collect::<Vec<_>>())?;
        for k in 1..things {
            let causes = [format!("all{}", k - 1), format!("t{k}")];
            diagram = diagram.with(&Space::numbered(&format!("all{k}"), 2)?, &[&causes[0], &causes[1]], &(0..16).map(|k| yes(k == 15)).collect::<Vec<_>>())?;
        }
        diagram.given(&[(&format!("all{}", things - 1), "1")], &["coin"])
    };
    require(says(last(6)) == "right", "what is possible stays possible, also if it is not found")?;
    Ok("three bits that all differ are impossible though every pair is possible, and a search that gives up never says so".into())
}

/// Check everything against slower ways on small cases, and say in a few words what was compared.
pub fn check() -> Outcome<String> {
    let mut tally = Tally::new();
    let said = [small(&mut tally)?, graphs(&mut tally)?, directions()?, unknown()?, pilots(&mut tally)?, mutations(&mut tally)?];
    let refused: Vec<String> = tally.iter().filter(|(_, n)| n[1] > 0).map(|(way, n)| format!("`{way}` refused {} of {}", n[1], n[0] + n[1])).collect();
    let never: Vec<&str> = tally.iter().filter(|(_, n)| n[0] == 0).map(|(way, _)| *way).collect();
    if !never.is_empty() {
        return refuse(Code::Unsupported, format!("nothing is wrong, but these ways never gave an answer: {}", never.join("; ")));
    }
    Ok(format!("right for {}. Refusals: {}", said.join("; "), if refused.is_empty() { "none".into() } else { refused.join("; ") }))
}

// ------------------------------------------------------------------ a run

/// Check the files of a run again. Every answer is worked out once more by the loops above, and
/// must have the same sum. Times and memory cannot be checked, only that they are all there.
pub fn verify(directory: &Path) -> Outcome<()> {
    let (bad, said) = examine(directory)?;
    bad.iter().for_each(|why| println!("WRONG: {why}"));
    println!("{said}");
    if bad.is_empty() { Ok(()) } else { refuse(Code::Malformed, format!("{} things are wrong", bad.len())) }
}

/// Everything that is wrong with a run, and a summary of the rest.
fn examine(directory: &Path) -> Outcome<(Vec<String>, String)> {
    let read = |name: &str| Outcome::Ok(std::fs::read_to_string(directory.join(name))?);
    let (machine, manifest): (Value, Value) = (serde_json::from_str(&read("machine.json")?)?, serde_json::from_str(&read("manifest.json")?)?);
    let mut bad = vec![];
    // the sums, as anyone can check them
    let files = ["machine.json", "manifest.json", "records.jsonl"];
    let sums = files.iter().map(|name| Ok(format!("{}  {name}\n", sha256(&read(name)?)?))).collect::<Outcome<String>>()?;
    if read("hashes.txt").ok() != Some(sums) {
        bad.push("`hashes.txt` is missing, or does not fit the files".into());
    }
    if manifest != bench::manifest()? {
        bad.push("the manifest is not that of this program".into());
    }
    let pilot = machine["pilot"] != json!(false);
    if !pilot && manifest["frozen"] != json!(true) {
        bad.push("a full run needs a frozen manifest".into());
    }
    if machine["release_build"] != json!(true) && !cfg!(test) {
        bad.push("this was not a release build".into());
    }
    let mut records: BTreeMap<(String, String), Value> = BTreeMap::new();
    for (k, line) in read("records.jsonl")?.lines().enumerate() {
        let Ok(record) = serde_json::from_str::<Value>(line) else {
            bad.push(format!("line {} is not JSON", k + 1));
            continue;
        };
        let name = |field: &str| record[field].as_str().unwrap_or_default().to_string();
        let key = (name("id"), name("way"));
        if records.insert(key.clone(), record).is_some() {
            bad.push(format!("{}: {}: there twice", key.0, key.1));
        }
    }
    let (mut right, mut ends) = (0, BTreeMap::<String, usize>::new());
    for id in bench::cases(pilot)? {
        let case = Case::read(&id)?;
        let (answer, least) = if case.family == "parts" {
            let edges = case.edges()?;
            (json!(groups(case.size, &edges)), None)
        } else {
            let [first, next] = case.tables()?;
            let [a, b] = [&first, &next].map(|t| above(t.kernel().rows()));
            // each way through a place in between needs one multiplication of its own
            let ways: u64 = (0..b.len()).map(|h| (a.iter().filter(|row| row[h]).count() * b[h].iter().filter(|on| **on).count()) as u64).sum();
            (json!(chances(first.kernel().rows(), next.kernel().rows())), Some(ways))
        };
        let sum = sha256(&answer.to_string())?;
        let output = if case.family == "parts" { case.size } else { case.size * case.size };
        for way in bench::ways(case.family) {
            let Some(record) = records.remove(&(id.clone(), way.to_string())) else {
                bad.push(format!("{id}: {way}: missing"));
                continue;
            };
            let status = record["status"].as_str().unwrap_or_default();
            *ends.entry(status.into()).or_default() += 1;
            let mut wrong = |why: &str| bad.push(format!("{id}: {way}: {why}"));
            // any answer has to be right, also if a later round was stopped
            if !record["answer_sum"].is_null() || status == "ok" {
                if record["answer_sum"] == json!(sum) && record["output"] == json!(output) { right += 1 } else { wrong("the answer is not the right one") }
                if record["use_work"]["multiplications"].as_u64() < least {
                    wrong("this answer cannot be had with so few multiplications");
                }
            }
            if !["ok", "refused", "timed_out"].contains(&status) {
                wrong(&format!("it ended as `{status}`: {}", record["refusal"]["why"]));
            }
            if (status == "ok") != record["refusal"].is_null() {
                wrong("the status does not fit the refusal");
            }
            if record["checked"].as_str().is_some_and(|c| c.starts_with("rejected")) {
                wrong("the plan was rejected");
            }
            let taken = |name: &str| record["times"][name].as_array().map_or(0, Vec::len);
            let left = |name: &str| record["left_out"].as_array().is_some_and(|all| all.iter().any(|l| l.as_str().is_some_and(|l| l.starts_with(name))));
            if status == "ok" {
                let (some, none) = if way.starts_with("compiler") { ("plan", "index") } else { ("index", "plan") };
                if [taken("one"), taken(some), record["places"].as_array().map_or(0, Vec::len)] != [7; 3] || taken(none) != 0 {
                    wrong("there are not seven samples");
                }
                if (taken("hundred") != 7 && !left("hundred")) || (*way == "compiler" && taken("check") != 7 && !left("check")) {
                    wrong("times are missing without a reason");
                }
                if record["peak_kib"].as_u64().is_none_or(|kib| kib > crate::runner::MEMORY) {
                    wrong("the memory is not there, or is over the limit");
                }
            }
        }
    }
    bad.extend(records.keys().map(|(id, way)| format!("{id}: {way}: this was not to be done")));
    let same = if machine["sources"] == bench::sources()? { "this version" } else { "ANOTHER VERSION" };
    let kind = if pilot { "A pilot" } else { "The full run" };
    let ends = ends.iter().map(|(name, n)| format!("{n} {name}")).collect::<Vec<_>>().join(", ");
    Ok((bad, format!("{kind} of {same} of the program: {ends}. {right} answers were worked out again and are the same")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_small_is_right() {
        match check() {
            Err(why) if why.why.starts_with("first do") => eprintln!("only partly checked: {why}"),
            Err(why) if why.why.starts_with("nothing is wrong") => eprintln!("{why}"),
            said => println!("{}", said.unwrap()),
        }
    }

    #[test]
    fn what_is_right_by_hand() {
        let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
        let first = [vec![r(1, 2), r(1, 2), r(0, 1)], vec![r(0, 1), r(0, 1), r(1, 1)]];
        let next = [vec![r(1, 1), r(0, 1)], vec![r(1, 1), r(0, 1)], vec![r(1, 3), r(2, 3)]];
        assert_eq!(chances(&first, &next), [["1", "0"], ["1/3", "2/3"]]);
        assert_eq!(exists(&above(&first), &above(&next), 2), [[true, false], [true, true]]);
        assert_eq!(exists(&[vec![false, false]], &[vec![true], vec![true]], 1), [[false]]);
        assert_eq!(groups(5, &[(3, 1), (4, 0)]), [0, 1, 2, 1, 0]);
    }

    /// A whole pilot is right, and each change to its files is found, with new sums and without.
    #[test]
    fn a_changed_run_is_found() {
        let directory = std::env::temp_dir().join(format!("iprob-relations-run-{}", std::process::id()));
        bench::pilot_here(&directory).unwrap();
        assert!(bench::pilot_here(&directory).unwrap_err().why.contains("finished"));
        let read = |name: &str| std::fs::read_to_string(directory.join(name)).unwrap();
        let (records, machine, sums) = (read("records.jsonl"), read("machine.json"), read("hashes.txt"));
        assert_eq!(examine(&directory).unwrap().0, [""; 0]);
        let write = |name: &str, text: &str| std::fs::write(directory.join(name), text).unwrap();
        let first = records.lines().next().unwrap();
        let change = |edit: &dyn Fn(&mut Value)| {
            let mut value: Value = serde_json::from_str(first).unwrap();
            edit(&mut value);
            records.replacen(first, &value.to_string(), 1)
        };
        let cases = [
            ("missing", records.lines().skip(1).map(|l| format!("{l}\n")).collect()),
            ("there twice", format!("{records}{first}\n")),
            ("not to be done", format!("{records}{}\n", first.replacen("s900", "s11", 1))),
            ("not JSON", format!("{records}{{\n")),
            ("not the right one", change(&|r| r["answer_sum"] = json!("0"))),
            ("not the right one", change(&|r| r["output"] = json!(63))),
            ("so few", change(&|r| r["use_work"]["multiplications"] = json!(7))),
            ("seven samples", change(&|r| drop(r["times"]["one"].as_array_mut().unwrap().pop()))),
            ("without a reason", change(&|r| r["times"]["hundred"] = json!([]))),
            ("ended as", change(&|r| (r["status"], r["refusal"]) = (json!("failed"), json!({ "why": "it broke" })))),
            ("does not fit", change(&|r| r["status"] = json!("refused"))),
            ("over the limit", change(&|r| r["peak_kib"] = json!(600_000))),
            ("rejected", change(&|r| r["checked"] = json!("rejected: no"))),
        ];
        for (why, text) in cases {
            write("records.jsonl", &text);
            write("hashes.txt", &sums);
            assert!(examine(&directory).unwrap().0.iter().any(|b| b.contains("hashes.txt")), "{why}");
            let new = ["machine.json", "manifest.json", "records.jsonl"].map(|name| format!("{}  {name}\n", sha256(&read(name)).unwrap()));
            write("hashes.txt", &new.concat());
            let bad = examine(&directory).unwrap().0;
            assert!(!bad.is_empty() && bad.iter().all(|b| b.contains(why)), "{why}: {bad:?}");
        }
        // a pilot that says it is the full run
        write("records.jsonl", &records);
        write("machine.json", &machine.replacen("\"pilot\": true", "\"pilot\": false", 1));
        let wrong = examine(&directory);
        assert!(wrong.is_err() || !wrong.unwrap().0.is_empty());
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
