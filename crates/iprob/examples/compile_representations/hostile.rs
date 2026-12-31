//! Records with something wrong, which [`crate::recheck`] has to reject, and answers that are worked out without any
//! proof.
//!
//! The strongest liar has the whole planner. So most records here are made by [`forged`]: it takes any maps, right or
//! wrong, lets the first point of each block speak for all of it, and has the old planner prove what comes out. Each inner
//! proof is then right about its own model, and only the bridge to the model as given can be wrong.
//!
//! What is right is told by [`truth`]: `Arrow` puts the whole table of a small expression together, and for a sum every
//! way in which the draws can come out is gone through one by one. Neither looks at a record.

use crate::cases::{four, Case};
use crate::compile::{compile, Certificate, Kept, Law, Mode};
use crate::expr::{bit, wire, Expr, Op, What, Wire};
use crate::hierarchy::{discover, rebuild, Maps, Rebuilt};
use crate::plan::{prove, refuse, Answer, Code, Limits, Model, Named, Outcome, Question, Rules, Size, Q};
use crate::recheck::{about, replay};
use crate::record::{How, Order, Part, Places, Program, Record};
use crate::structural::{ReadOut, Sum};
use crate::verify::Verdict::{self, Accepted, Rejected};
use crate::work::{Caps, Stage, Work};
use crate::{oracle, require};
use iprob::{rat_int, rat_zero, Rational};
use iprob_symmetry::Partition;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

pub fn check() -> Outcome<String> {
    let all = [each_lie()?, every_change()?, random_maps(1_500)?, all_classes()?, random_sums(1_500)?, new_laws(500)?];
    Ok(all.join("; "))
}

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn work() -> Work {
    Work::new(Caps::default())
}

fn text(record: &Record) -> Outcome<String> {
    record.text(&mut work())
}

// ------------------------------------------------------------------ what is right

/// The answer without any proof. Only for small models.
fn truth(program: &Program, question: &Question) -> Outcome<Answer> {
    let work = &mut Work::new(Caps::tiny());
    match program {
        Program::Expr(expr) => oracle(expr, question, work),
        Program::Sum(sum) => work.stage(Stage::Oracle, |work| {
            work.joint(&Size::product(sum.draws.iter().map(Vec::len)))?;
            let read = sum.reads.iter().find(|r| question.outputs == [r.wire.name.clone()]);
            let Some(read) = read else { return refuse(Code::UnknownOutput, "there is no such read") };
            let mut law = vec![rat_zero(); read.wire.labels.len()];
            // one number for each draw, also if it is added twice or not at all
            let mut at = vec![0; sum.draws.len()];
            loop {
                let count: usize = sum.uses.iter().map(|&u| at[u]).sum();
                law[read.of[count]] += at.iter().zip(&sum.draws).map(|(&n, law)| law[n].0.clone()).product::<Rational>();
                let Some(k) = (0..at.len()).find(|&k| at[k] + 1 < sum.draws[k].len()) else { break };
                at[k] += 1;
                at[..k].fill(0);
            }
            Ok(Answer::Table { inputs: vec![], outputs: vec![read.wire.clone()], rows: vec![law.into_iter().map(Q).collect()] })
        }),
    }
}

// ------------------------------------------------------------------ a liar who can prove

/// The expression on the blocks of any maps. Of each block of inputs the first point speaks for all.
struct Squash<'a> {
    maps: &'a [Vec<usize>],
    places: &'a Places,
    wires: usize,
    nodes: usize,
}

fn blocks(map: &[usize]) -> usize {
    map.iter().max().map_or(0, |b| b + 1)
}

impl Squash<'_> {
    fn whole(expr: &Expr, maps: &[Vec<usize>], places: &Places) -> Outcome<Expr> {
        let inputs = expr.from().len();
        Ok(Squash { maps, places, wires: inputs, nodes: 0 }.go(expr, (0..inputs).collect())?.0)
    }

    fn map(&self, w: usize) -> &[usize] {
        &self.maps[self.places.of[w]]
    }

    fn small(&self, wires: &[Wire], at: &[usize]) -> Outcome<Vec<Wire>> {
        let one = |(wire, &w): (&Wire, &usize)| match blocks(self.map(w)) {
            n if n == wire.size() => Ok(wire.clone()),
            n => numbered(&wire.name(), n),
        };
        wires.iter().zip(at).map(one).collect()
    }

    fn next(&mut self, expr: &Expr) -> Vec<usize> {
        self.nodes += 1;
        self.wires += expr.to().len();
        (self.wires - expr.to().len()..self.wires).collect()
    }

    fn go(&mut self, expr: &Expr, mut at: Vec<usize>) -> Outcome<(Expr, Vec<usize>)> {
        let from = self.small(expr.from(), &at)?;
        Ok(match expr.op() {
            Op::Then(steps) => {
                let mut out = vec![];
                for step in steps {
                    let (step, next) = self.go(step, at)?;
                    out.push(step);
                    at = next;
                }
                (Expr::then(out)?, at)
            }
            Op::Beside(all) => {
                let (mut out, mut ends) = (vec![], vec![]);
                for one in all {
                    let rest = at.split_off(one.from().len());
                    let (one, end) = self.go(one, at)?;
                    out.push(one);
                    ends.extend(end);
                    at = rest;
                }
                (Expr::beside(out)?, ends)
            }
            Op::Pick(picks) => {
                let names: Vec<(String, String)> = expr.to().iter().zip(picks).map(|(new, &k)| (new.name(), from[k].name())).collect();
                let names: Vec<(&str, &str)> = names.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
                (Expr::pick(&from, &names)?, picks.iter().map(|&k| at[k]).collect())
            }
            Op::Table(table) => {
                let ends = self.next(expr);
                let to = self.small(expr.to(), &ends)?;
                let block = |wires: &[usize], x: usize| {
                    let sizes: Vec<usize> = wires.iter().map(|&w| self.map(w).len()).collect();
                    crate::plan::digits(x, &sizes).iter().zip(wires).fold(0, |b, (&v, &w)| b * blocks(self.map(w)) + self.map(w)[v])
                };
                let mut rows = BTreeMap::new();
                for (x, row) in table.kernel().rows().iter().enumerate() {
                    rows.entry(block(&at, x)).or_insert_with(|| {
                        let mut totals = vec![rat_zero(); to.iter().map(|w| w.size()).product()];
                        row.iter().enumerate().for_each(|(y, p)| totals[block(&ends, y)] += p);
                        totals
                    });
                }
                (Expr::table(&from, &to, &rows.into_values().collect::<Vec<_>>())?, ends)
            }
            Op::Repeat(body, times) => {
                let ends = self.next(expr);
                let inside = self.places.inside.iter().find(|p| p.0 == self.nodes - 1).expect("there are maps for it");
                (Expr::repeat(Self::whole(body, self.maps, &inside.1)?, *times)?, ends)
            }
        })
    }
}

fn numbered(name: &str, n: usize) -> Outcome<Wire> {
    let labels: Vec<String> = (0..n).map(|k| k.to_string()).collect();
    wire(name, &labels.iter().map(String::as_str).collect::<Vec<_>>())
}

/// The expression of a sum on any classes, by the rule in `structural.rs`. The smallest count speaks for its class. Each
/// use is a new draw, whatever the sum says.
fn folded(sum: &Sum, class: &[usize], order: Order, ask: &str) -> Outcome<Expr> {
    struct Make<'a>(&'a Sum, &'a [usize], Order);
    impl Make<'_> {
        fn end(&self, name: &str, uses: &[usize]) -> Outcome<Wire> {
            numbered(name, blocks(&self.1[..=uses.iter().map(|&u| self.0.draws[u].len() - 1).sum()]))
        }
        fn least(&self, c: usize) -> usize {
            self.1.iter().position(|&d| d == c).expect("the class is there")
        }
        fn under(&self, uses: &[usize], name: &str) -> Outcome<Expr> {
            let end = self.end(name, uses)?;
            if let [one] = uses {
                let mut law = vec![rat_zero(); end.size()];
                self.0.draws[*one].iter().zip(self.1).for_each(|(p, &c)| law[c] += &p.0);
                return Expr::state(&end, &law);
            }
            let (a, b) = uses.split_at(if self.2 == Order::Left { uses.len() - 1 } else { uses.len().div_ceil(2) });
            let two = [self.end("a", a)?, self.end("b", b)?];
            let wide = two[1].size();
            let adds = table(&two, &end, |x| self.1[self.least(x / wide) + self.least(x % wide)])?;
            Expr::then(vec![Expr::beside(vec![self.under(a, "a")?, self.under(b, "b")?])?, adds])
        }
    }
    let make = Make(sum, class, order);
    let Some(read) = sum.reads.iter().find(|r| r.wire.name == ask) else { return refuse(Code::UnknownOutput, "there is no such read") };
    let all = make.under(&sum.uses, "sum")?;
    let to = wire(ask, &read.wire.labels.iter().map(String::as_str).collect::<Vec<_>>())?;
    let last = table(all.to(), &to, |c| read.of[make.least(c)])?;
    Expr::then(vec![all, last])
}

/// A table without chance.
fn table(from: &[Wire], to: &Wire, f: impl Fn(usize) -> usize) -> Outcome<Expr> {
    let row = |x| (0..to.size()).map(|y| rat_int((f(x) == y) as i64)).collect();
    Expr::table(from, std::slice::from_ref(to), &(0..from.iter().map(|w| w.size()).product()).map(row).collect::<Vec<_>>())
}

/// Every place where an expression can be cut, those inside first: a part without inputs and with one output.
fn places(expr: &Expr, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if let Op::Then(all) | Op::Beside(all) = expr.op() {
        for (k, one) in all.iter().enumerate() {
            path.push(k);
            places(one, path, out);
            path.pop();
        }
    }
    if expr.from().is_empty() && expr.to().len() == 1 && !path.is_empty() {
        out.push(path.clone());
    }
}

/// `expr` with a table in place of each part that is in `done`.
fn carved(expr: &Expr, path: &mut Vec<usize>, done: &[(Vec<usize>, Answer)]) -> Outcome<Expr> {
    if let Some((_, Answer::Table { outputs, rows, .. })) = done.iter().find(|d| d.0 == *path) {
        let to = wire(&outputs[0].name, &outputs[0].labels.iter().map(String::as_str).collect::<Vec<_>>())?;
        return Expr::table(&[], &[to], &crate::plan::plain(rows));
    }
    let (Op::Then(all) | Op::Beside(all)) = expr.op() else { return Ok(expr.clone()) };
    let mut out = vec![];
    for (k, one) in all.iter().enumerate() {
        path.push(k);
        out.push(carved(one, path, done)?);
        path.pop();
    }
    if matches!(expr.op(), Op::Then(_)) { Expr::then(out) } else { Expr::beside(out) }
}

/// A record in which `small` is proved, right or wrong, and is cut at these places, those inside first.
fn forged(program: &str, question: &Question, maps: Vec<Vec<usize>>, how: How, small: &Expr, cuts: &[Vec<usize>]) -> Outcome<Record> {
    let (mut proofs, mut parts, mut done): (Vec<String>, Vec<Part>, Vec<(Vec<usize>, Answer)>) = (vec![], vec![], vec![]);
    let mut free: Vec<usize> = vec![];
    for (k, at) in cuts.iter().chain([&vec![]]).enumerate() {
        let part = at.iter().fold(small, |expr, &k| match expr.op() {
            Op::Then(all) | Op::Beside(all) => &all[k],
            _ => unreachable!("a cut is not inside of a table"),
        });
        let asked = if k == cuts.len() { question.clone() } else { Question::about(&[&part.to()[0].name()]) };
        let (mut uses, rest): (Vec<usize>, Vec<usize>) = free.into_iter().partition(|&u| parts[u].at.starts_with(at));
        uses.sort_by_key(|&u| &parts[u].at);
        let model = Model::Finite(carved(part, &mut at.clone(), &done)?);
        let proof = prove(&model, &asked, &Rules::all(), &Limits::default(), &[])?;
        done.push((at.clone(), serde_json::from_value(proof["answer"].clone())?));
        let proof = proof.to_string();
        let number = proofs.iter().position(|p| *p == proof).unwrap_or(proofs.len());
        if number == proofs.len() {
            proofs.push(proof);
        }
        parts.push(Part { at: at.clone(), uses, proof: number });
        free = [rest, vec![k]].concat();
    }
    Ok(Record { question: question.clone(), program: program.into(), maps, how, proofs, parts, answer: done.pop().expect("there is the whole").1 })
}

/// The same for an expression and any maps for it.
fn squashed(expr: &Expr, question: &Question, maps: &[Vec<usize>], places: &Places, cuts: &[Vec<usize>]) -> Outcome<Record> {
    let small = Squash::whole(expr, maps, places)?;
    forged(&Program::Expr(expr.clone()).text(), question, maps.to_vec(), How::Maps(places.clone()), &small, cuts)
}

/// The same for a sum and any classes.
fn summed(sum: &Sum, question: &Question, class: &[usize], order: Order, cuts: impl Fn(&Expr) -> Vec<Vec<usize>>) -> Outcome<Record> {
    let small = folded(sum, class, order, &question.outputs[0])?;
    forged(&Program::Sum(sum.clone()).text(), question, vec![class.to_vec()], How::Classes { map: 0, order }, &small, &cuts(&small))
}

fn all_cuts(expr: &Expr) -> Vec<Vec<usize>> {
    let mut out = vec![];
    places(expr, &mut vec![], &mut out);
    out
}

// ------------------------------------------------------------------ small models

/// Coins with these chances of 1, and three questions about how many there are.
fn coins(chances: &[Rational]) -> Sum {
    let n = chances.len();
    let read = |name: &str, size: usize, of: &dyn Fn(usize) -> usize| ReadOut {
        wire: Named { name: name.into(), labels: (0..size).map(|k| k.to_string()).collect() },
        of: (0..=n).map(of).collect(),
    };
    Sum {
        draws: chances.iter().map(|p| vec![Q(rat_int(1) - p), Q(p.clone())]).collect(),
        uses: (0..n).collect(),
        reads: vec![read("parity", 2, &|c| c % 2), read("two", 3, &|c| c.min(2)), read("count", n + 1, &|c| c)],
    }
}

/// A draw of three, read by two tables under two names.
fn twice() -> Outcome<Expr> {
    let three = ["0", "1", "2"];
    let (x, l, r_) = (wire("x", &three)?, wire("l", &three)?, wire("r", &three)?);
    Expr::then(vec![
        Expr::state(&x, &[r(1, 2), r(1, 3), r(1, 6)])?,
        Expr::pick(&[x], &[("l", "x"), ("r", "x")])?,
        Expr::beside(vec![table(&[l], &bit("u"), |x| usize::from(x == 0))?, table(&[r_], &bit("v"), |x| usize::from(x == 1))?])?,
    ])
}

fn compiled(program: &Program, ask: &[&str]) -> Outcome<Record> {
    match compile(program, &Question::about(ask), Mode::On, &mut work())?.certificate {
        Certificate::Reduced(record) => Ok(record),
        Certificate::Plain(_) => refuse(Code::Malformed, "there is no record"),
    }
}

// ------------------------------------------------------------------ one lie at a time

/// A wrong certificate, and a part of the reason it has to be rejected for.
type Lie = (&'static str, String, &'static str);

/// Change the program, and nothing else.
fn edit(program: &str, place: &str, to: Value) -> Outcome<String> {
    let mut v: Value = serde_json::from_str(program)?;
    *v.pointer_mut(place).unwrap_or_else(|| panic!("{place} is there")) = to;
    Ok(v.to_string())
}

fn lies() -> Outcome<Vec<Lie>> {
    let mut out: Vec<Lie> = vec![];
    let (plain, moved) = (four(false)?, four(true)?);
    let ask = |name: &str| Question::about(&[name]);
    let good = compiled(&Program::Expr(plain.clone()), &["in_ab"])?;
    let change = |f: &dyn Fn(&mut Record)| {
        let mut other = good.clone();
        f(&mut other);
        text(&other)
    };
    let small = |record: &Record| -> Outcome<Expr> { Expr::from_json(&serde_json::from_str::<Value>(&record.proofs[record.proofs.len() - 1])?["model"]["finite"]) };
    let edited = |place: &str, to: Value| -> Outcome<Expr> { Expr::from_json(&serde_json::from_str(&edit(&small(&good)?.to_json().to_string(), place, to)?)?) };
    let lie = |small: &Expr| -> Outcome<String> { text(&forged(&good.program, &good.question, good.maps.clone(), good.how.clone(), small, &[])?) };

    // names, labels and masses
    out.push(("the wire has another name", change(&|r| r.program = r.program.replace(r#""name":"state""#, r#""name":"place""#))?, "about another model"));
    out.push(("another order of labels in one table", change(&|r| r.program = r.program.replacen(r#"["a","b","c","d"]"#, r#"["b","a","c","d"]"#, 1))?, "starts from other wires"));
    out.push(("the answer has its labels in another order", change(&|r| {
        let Answer::Table { outputs, rows, .. } = &mut r.answer else { return };
        outputs[0].labels.reverse();
        rows[0].reverse();
    })?, "another answer"));
    out.push(("the same wrong answer in the proof and in the record", change(&|r| {
        let old = json!(r.answer).to_string();
        let Answer::Table { rows, .. } = &mut r.answer else { return };
        rows[0].reverse();
        r.proofs[0] = r.proofs[0].replacen(&old, &json!(r.answer).to_string(), 1);
    })?, "an inner proof: the answer has"));
    out.push(("mass is missing", change(&|r| r.program = edit(&r.program, "/expr/then/0/table/rows/0/1", json!("1/8")).expect("it is there"))?, "does not add to 1"));
    out.push(("a row of zeros", change(&|r| r.program = edit(&r.program, "/expr/then/1/repeat/body/table/rows/3", json!(["0", "0", "0", "0"])).expect("it is there"))?, "does not add to 1"));
    out.push(("a chance below 0", change(&|r| r.program = edit(&r.program, "/expr/then/1/repeat/body/table/rows/0", json!(["3/2", "-1/2", "0", "0"])).expect("it is there"))?, "is no chance"));
    out.push(("a fraction that is not in its shortest form", change(&|r| r.program = edit(&r.program, "/expr/then/0/table/rows/0/0", json!("2/4")).expect("it is there"))?, "shortest form"));
    // b goes to a and b with 3/4 together. Whoever counts one of them loses mass, and puts it somewhere else
    out.push(("two points of a block are counted once", lie(&edited("/then/0/table/rows/0", json!(["1/2", "1/2"]))?)?, "about another model"));
    out.push(("a point counts twice", lie(&edited("/then/1/repeat/body/table/rows/0", json!(["1", "0"]))?)?, "about another model"));

    // the question and the maps
    out.push(("another question", change(&|r| r.question = ask("in_a"))?, "its map merges labels"));
    let How::Maps(places) = &good.how else { return refuse(Code::Malformed, "an expression has maps") };
    let with = |two: Vec<usize>| good.maps.iter().map(|m| if *m == [0, 0, 1, 1] { two.clone() } else { m.clone() }).collect::<Vec<_>>();
    out.push(("a made up split", text(&squashed(&plain, &good.question, &with(vec![0, 1, 0, 1]), places, &[])?)?, "are in one block"));
    out.push(("a map with a block that has no point", change(&|r| r.maps = with(vec![0, 0, 2, 2]))?, "not numbered as they first appear"));
    out.push(("a map for fewer labels", change(&|r| r.maps = with(vec![0, 0, 1]))?, "no map for its labels"));
    out.push(("the maps of another question", text(&squashed(&plain, &ask("in_a"), &with(vec![0, 0, 1, 1]), &compiled(&Program::Expr(plain.clone()), &["in_ab"])?.how.places()?, &[])?)?, "its map merges labels"));
    out.push(("maps for a wire that does not exist", change(&|r| if let How::Maps(p) = &mut r.how { p.of.push(0) })?, "wires that do not exist"));
    out.push(("no maps inside of the `repeat`", change(&|r| if let How::Maps(p) = &mut r.how { p.inside.clear() })?, "no maps for the inside"));
    out.push(("maps inside of a table", change(&|r| if let How::Maps(p) = &mut r.how { p.inside.push((0, p.inside[0].1.clone())) })?, "is no `repeat`"));

    // ac | bd is kept by the step too, and has two blocks as well. So all names and labels fit if it is used before the first step
    let mut before = places.clone();
    before.of[0] = good.maps.len();
    let crossed = [&good.maps[..], &[vec![0, 1, 0, 1]]].concat();
    out.push(("other blocks before the first step than between two", text(&squashed(&plain, &good.question, &crossed, &before, &[])?)?, "same blocks all the time"));
    out.push(("a wire without a name", change(&|r| r.program = r.program.replace(r#""name":"state""#, r#""name":"""#))?, "no name"));

    // what was right before something changed: a table, the start, the number of steps
    let old = |program: String| text(&Record { program, ..good.clone() });
    let stale = squashed(&moved, &good.question, &good.maps, places, &[])?;
    out.push(("old blocks for a step that has changed", text(&stale)?, "are in one block"));
    out.push(("an old proof for a step that has changed", old(Program::Expr(moved.clone()).text())?, "are in one block"));
    out.push(("an old proof for another start", old(edit(&good.program, "/expr/then/0/table/rows/0", json!(["1/4", "1/4", "1/4", "1/4"]))?)?, "about another model"));
    out.push(("an old proof for more steps", old(edit(&good.program, "/expr/then/1/repeat/times", json!(3))?)?, "about another model"));

    // parts
    let tree = Case::read("tree/mod8/n4/s900/parity")?.make()?;
    let whole = compiled(&tree.program, &["parity"])?;
    let halves = [vec![0, 0, 0], vec![0, 0, 1]];
    let How::Maps(tree_places) = &whole.how else { return refuse(Code::Malformed, "an expression has maps") };
    let cut = squashed(tree.program.expr()?, &tree.question, &whole.maps, tree_places, &halves)?;
    require(matches!(replay(&text(&cut)?), Accepted(_)) && cut.answer == whole.answer, "a record in three parts is accepted")?;
    let parts = |f: &dyn Fn(&mut Record)| {
        let mut other = cut.clone();
        f(&mut other);
        text(&other)
    };
    out.push(("a part is missing", parts(&|r| drop(r.parts.remove(0)))?, "does not come before it"));
    out.push(("a part that is not used", parts(&|r| r.parts[2].uses.truncate(1))?, "not used exactly once"));
    out.push(("a part that is used twice", parts(&|r| r.parts[2].uses = vec![0, 0])?, "next to each other"));
    out.push(("a circle", parts(&|r| r.parts[0].uses = vec![2])?, "does not come before it"));
    out.push(("a part that uses itself", parts(&|r| r.parts[0].uses = vec![0])?, "does not come before it"));
    out.push(("two parts swapped", parts(&|r| r.parts[2].uses.reverse())?, "from left to right"));
    out.push(("the proofs in another order", parts(&|r| r.proofs.swap(0, 1))?, "about another"));
    out.push(("two parts with one proof", parts(&|r| { r.parts[1].proof = 0; r.proofs.remove(1); r.parts[2].proof = 1 })?, "about another"));
    out.push(("a proof that no part has", parts(&|r| r.proofs.push(good.proofs[0].clone()))?, "a proof that no part has"));
    out.push(("a proof that is missing", parts(&|r| drop(r.proofs.pop()))?, "a proof that is not there"));
    out.push(("a part with inputs", parts(&|r| r.parts[0].at = vec![0, 1])?, "next to each other"));
    out.push(("a part at no place", parts(&|r| r.parts[0].at = vec![0, 0, 0, 7])?, "does not exist"));
    out.push(("a part inside of another that does not use it", parts(&|r| r.parts[1].at = vec![0, 0, 0, 0])?, "next to each other"));
    out.push(("a part that uses one outside of it", parts(&|r| (r.parts[1].uses, r.parts[2].uses) = (vec![0], vec![1]))?, "is not inside of part"));
    let only = |at: &[usize]| parts(&|r| r.parts = vec![Part { at: at.to_vec(), uses: vec![], proof: 0 }, Part { at: vec![], uses: vec![0], proof: 1 }]).map(|t| t.replacen(cut.proofs[2].as_str(), "", 1).replacen("{\"proof\":}\n", "", 1));
    out.push(("a gate as a part", only(&[0, 1])?, "it is no draw of its own"));
    out.push(("two wires as one part", only(&[0, 0])?, "it is no draw of its own"));
    // the parts are proved, and the whole is proved for another law of the first one
    let half = Squash::whole(tree.program.expr()?, &whole.maps, tree_places)?;
    let law = |k: usize, turn: bool| -> Outcome<(Vec<usize>, Answer)> {
        let mut law: Answer = serde_json::from_value(serde_json::from_str::<Value>(&cut.proofs[k])?["answer"].clone())?;
        if let (true, Answer::Table { rows, .. }) = (turn, &mut law) {
            rows[0].reverse();
        }
        Ok((halves[k].clone(), law))
    };
    let proof = prove(&Model::Finite(carved(&half, &mut vec![], &[law(0, true)?, law(1, false)?])?), &tree.question, &Rules::all(), &Limits::default(), &[])?;
    let answer = serde_json::from_value(proof["answer"].clone())?;
    out.push(("a part with another law than was proved", parts(&|r| (r.proofs[2], r.answer) = (proof.to_string(), Answer::clone(&answer)))?, "does not have the law that was proved"));
    // two children change places: the gates are not symmetric, as each wire has its own order of labels
    let mut other: Value = serde_json::from_str(&whole.program)?;
    let two = other.pointer_mut("/expr/then/0/then/0/beside").and_then(Value::as_array_mut).expect("it has two halves");
    let (a, b) = (two[0]["then"][0]["beside"].take(), two[1]["then"][0]["beside"].take());
    (two[0]["then"][0]["beside"], two[1]["then"][0]["beside"]) = (b, a);
    out.push(("two branches swapped", text(&Record { program: other.to_string(), ..whole.clone() })?, "about another model"));
    // a gate that is a right table, and that of another place
    let mut other: Value = serde_json::from_str(&whole.program)?;
    let gate = |k: usize| format!("/expr/then/0/then/0/beside/{k}/then/1/table/rows");
    let rows = other.pointer(&gate(0)).expect("it is there").clone();
    *other.pointer_mut(&gate(1)).expect("it is there") = rows;
    out.push(("the table of another place", text(&Record { program: other.to_string(), ..whole.clone() })?, "node"));

    // one draw or two
    let shared = twice()?;
    let both = compiled(&Program::Expr(shared.clone()), &["u", "v"])?;
    let fresh = |name: &str, one: usize| -> Outcome<Expr> {
        let w = wire(name, &["0", "1", "2"])?;
        Expr::then(vec![Expr::state(&w, &[r(1, 2), r(1, 3), r(1, 6)])?, table(&[w], &bit(if one == 0 { "u" } else { "v" }), |x| usize::from(x == one))?])
    };
    let two = Expr::beside(vec![fresh("l", 0)?, fresh("r", 1)?])?;
    out.push(("one draw taken for two", text(&forged(&both.program, &both.question, both.maps.clone(), both.how.clone(), &two, &[])?)?, "about another model"));
    let mut sum = coins(&[r(1, 3), r(1, 4), r(1, 5)]);
    sum.uses = vec![0, 1, 1];
    out.push(("one draw of a sum taken for two", text(&summed(&sum, &ask("parity"), &[0, 1, 0, 1], Order::Balanced, |_| vec![])?)?, "one draw, and here it would be two"));

    out.push(("a wire that goes nowhere", {
        let mut v: Value = serde_json::from_str(&both.program)?;
        v.pointer_mut("/expr/then/2/beside").and_then(Value::as_array_mut).expect("it is there").pop();
        text(&Record { program: v.to_string(), ..both.clone() })?
    }, "not used by the next step"));

    // a broken table that no question needs, and one that claims to have 2^64 rows. The proof is about 64 wires with one label each
    let unused = |rows: Value| edit(&both.program, "/expr/then/2/beside/1/table/rows", rows);
    let left = compiled(&Program::Expr(shared), &["u"])?;
    out.push(("a broken table that is not needed", text(&Record { program: unused(json!([["1", "0"], ["1/2", "1/3"], ["1", "0"]]))?, ..left.clone() })?, "does not add to 1"));
    let named = |k: usize| format!("c{k}");
    let many: Vec<Value> = (0..64).map(|k| json!({ "name": named(k), "labels": ["0", "1"] })).collect();
    let draws: Vec<Value> = many.iter().map(|w| json!({ "table": { "from": [], "to": [w], "rows": [["1/2", "1/2"]] } })).collect();
    let yes = json!({ "name": "yes", "labels": ["0", "1"] });
    let huge = json!({ "expr": { "then": [{ "beside": draws }, { "table": { "from": many, "to": [yes], "rows": [] } }] } });
    let point: Vec<Wire> = (0..64).map(|k| numbered(&named(k), 1)).collect::<Outcome<_>>()?;
    let states = point.iter().map(|w| Expr::state(w, &[rat_int(1)])).collect::<Outcome<_>>()?;
    let sure = Expr::then(vec![Expr::beside(states)?, table(&point, &bit("yes"), |_| 1)?])?;
    let of = [vec![0; 64], vec![1]].concat();
    let how = How::Maps(Places { of, inside: vec![] });
    out.push(("a table with more rows than there are numbers", text(&forged(&huge.to_string(), &ask("yes"), vec![vec![0, 0], vec![0, 1]], how, &sure, &[])?)?, "wrong size"));

    // sums
    let sum = coins(&[r(1, 3), r(1, 4), r(1, 5), r(2, 7)]);
    let wrong = |ask: &str, class: &[usize]| text(&summed(&sum, &Question::about(&[ask]), class, Order::Balanced, |_| vec![])?);
    out.push(("counts are cut off too early", wrong("two", &[0, 1, 1, 1, 1])?, "tells them apart"));
    out.push(("counts are cut off for a question about parity", wrong("parity", &[0, 1, 2, 1, 2])?.replace("[[0,1,2,1,2]]", "[[0,1,2,2,2]]"), "tells them apart"));
    out.push(("classes that adding does not keep", wrong("two", &[0, 1, 2, 2, 3])?, "with 1 more they are not"));
    out.push(("classes for fewer counts", wrong("two", &[0, 1, 2, 2, 2])?.replace("[[0,1,2,2,2]]", "[[0,1,2,2]]"), "not for the counts"));
    let good = summed(&sum, &ask("two"), &[0, 1, 2, 2, 2], Order::Balanced, all_cuts)?;
    let change = |f: &dyn Fn(&mut Record)| {
        let mut other = good.clone();
        f(&mut other);
        text(&other)
    };
    out.push(("no draws", change(&|r| r.program = r.program.replace("[0,1,2,3]", "[]"))?, "a sum needs a draw"));
    let mut wrong: Value = folded(&sum, &[0, 1, 2, 2, 2], Order::Balanced, "two")?.to_json();
    // 1 and 1 make 1
    wrong["then"][0]["then"][1]["table"]["rows"][4] = json!(["0", "1", "0"]);
    let how = How::Classes { map: 0, order: Order::Balanced };
    out.push(("a table that adds wrongly", text(&forged(&good.program, &good.question, good.maps.clone(), how, &Expr::from_json(&wrong)?, &[])?)?, "the table that adds the uses"));
    out.push(("draws added in another order than said", change(&|r| r.how = How::Classes { map: 0, order: Order::Left })?, "another"));
    out.push(("another draw", change(&|r| r.program = r.program.replace("1/5", "1/6").replace("4/5", "5/6"))?, "about another model"));
    out.push(("a draw left out", change(&|r| r.program = r.program.replace("[0,1,2,3]", "[0,1,2]"))?, "not for the counts"));
    out.push(("a draw with too little mass that is not added", change(&|r| r.program = r.program.replace(r#"[["2/3","1/3"]"#, r#"[["1/3","1/3"],["2/3","1/3"]"#).replace("[0,1,2,3]", "[1,2,3,4]"))?, "do not add to 1"));
    out.push(("maps for a sum", change(&|r| r.how = How::Maps(Places::default()))?, "not the way"));

    // the text itself
    let proof = &whole.proofs[0];
    let answer = |record: &Record| json!(record.answer).to_string();
    out.push(("a proof with two questions", text(&Record { proofs: vec![proof.replacen('{', r#"{"question":null,"#, 1)], ..whole.clone() })?, "a field twice"));
    out.push(("a record with two answers", text(&whole)?.replacen(r#"{"answer":"#, &format!(r#"{{"answer":{},"answer":"#, answer(&left)), 1), "right form"));
    // the same inside of a line: whoever keeps the first of two equal fields reads something else than was checked
    let (line, field) = (answer(&whole), r#""rows":"#);
    out.push(("an answer with two tables of chances", text(&whole)?.replacen(&line, &line.replacen(field, r#""rows":[["1","0"]],"rows":"#, 1), 1), "a field twice"));
    // the last line only, as the proof has the same answer
    let (rest, end) = text(&whole)?.rsplit_once(&line).map(|(a, b)| (a.to_string(), b.to_string())).expect("the answer is there");
    out.push(("two tables of chances in the answer of the record alone", rest + &line.replacen(field, r#""rows":[["1","0"]],"rows":"#, 1) + &end, "a field twice"));
    out.push(("a question with two lists of outputs", text(&whole)?.replacen(r#""outputs":["parity"]"#, r#""outputs":["mod8"],"outputs":["parity"]"#, 1), "a field twice"));
    out.push(("another version of the rule", text(&whole)?.replacen("local_maps/1", "local_maps/2", 1), "another version"));
    out.push(("a line too many", text(&whole)? + "{}\n", "a line too many"));
    Ok(out)
}

impl How {
    fn places(self) -> Outcome<Places> {
        match self {
            How::Maps(places) => Ok(places),
            How::Classes { .. } => refuse(Code::Malformed, "these are classes"),
        }
    }
}

fn each_lie() -> Outcome<String> {
    let all = lies()?;
    for (name, text, reason) in &all {
        match replay(text) {
            Rejected(why) if why.contains(reason) => {}
            other => return refuse(Code::Malformed, format!("{name}: it should be rejected because of `{reason}`: {other:?}")),
        }
    }
    // a certificate that is right, and about something else than what was asked
    let (plain, moved) = (Program::Expr(four(false)?), Program::Expr(four(true)?));
    let mut bound = 0;
    // a proof about the changed model, in which the model as given is written too, but before the other one
    let proof = |program: &Program| match compile(program, &Question::about(&["in_ab"]), Mode::Off, &mut work())?.certificate {
        Certificate::Plain(text) => Ok(text),
        Certificate::Reduced(_) => refuse(Code::Malformed, "maps are switched off"),
    };
    let own = plain.text().replacen("expr", "finite", 1);
    let two = proof(&moved)?.replacen('{', &format!(r#"{{"model":{own},"#), 1);
    let said = about(&two, &plain.text(), &json!(Question::about(&["in_ab"])));
    require(matches!(&said, Rejected(why) if why.contains("a field twice")), "a proof with two models is rejected")?;
    for mode in [Mode::On, Mode::Off] {
        let done = compile(&plain, &Question::about(&["in_ab"]), mode, &mut work())?;
        let certificate = match done.certificate {
            Certificate::Plain(text) => text,
            Certificate::Reduced(record) => text(&record)?,
        };
        let ask = |program: &Program, output: &str| about(&certificate, &program.text(), &json!(Question::about(&[output])));
        require(matches!(ask(&plain, "in_ab"), Accepted(_)), "a certificate is accepted for what it is about")?;
        for (program, output) in [(&plain, "in_a"), (&moved, "in_ab")] {
            require(matches!(ask(program, output), Rejected(_)), "a certificate about something else is rejected")?;
            bound += 1;
        }
    }
    Ok(format!("{} wrong records and {bound} right ones about something else were rejected, each for its reason", all.len()))
}

// ------------------------------------------------------------------ every single change

/// Every way to change one thing in `v`, one after the other, as all of them at once can take 500 MiB.
fn changes(v: &Value, out: &mut dyn FnMut(Value)) {
    match v {
        Value::Number(n) => {
            let n = n.as_u64().unwrap_or(0);
            [json!(n + 1), json!(n.saturating_sub(1)), Value::Null].into_iter().filter(|w| w != v).for_each(out);
        }
        Value::String(text) => {
            out(json!(format!("{text}0")));
            if let Ok(x) = text.parse::<Rational>() {
                [&x + r(1, 1_000), &x + rat_int(1), -x].iter().map(|x| json!(x.to_string())).filter(|w| w != v).for_each(out);
            }
        }
        Value::Array(all) => {
            for k in 0..all.len() {
                let edit = |f: &dyn Fn(&mut Vec<Value>)| {
                    let mut all = all.clone();
                    f(&mut all);
                    Value::Array(all)
                };
                out(edit(&|l| drop(l.remove(k))));
                out(edit(&|l| l.push(l[k].clone())));
                if let Some(other) = (k > 0).then(|| edit(&|l| l.swap(k - 1, k))).filter(|w| w != v) {
                    out(other);
                }
                changes(&all[k], &mut |w| out(edit(&|l| l[k] = w.clone())));
            }
        }
        Value::Object(all) => {
            for (name, inner) in all {
                let mut less = all.clone();
                less.remove(name);
                out(Value::Object(less));
                changes(inner, &mut |w| {
                    let mut all = all.clone();
                    all.insert(name.clone(), w);
                    out(Value::Object(all));
                });
            }
        }
        _ => out(json!(0)),
    }
}

/// What an accepted record says has to be so.
fn is_true(text: &str) -> Outcome<()> {
    let record = Record::read(text, &mut work())?;
    let right = truth(&Program::read(&record.program)?, &record.question)?;
    match record.answer.differs(&right) {
        None => Ok(()),
        Some(why) => refuse(Code::Malformed, format!("a wrong record was accepted: {why}: {text}")),
    }
}

fn every_change() -> Outcome<String> {
    let tree = Case::read("tree/mod8/n2/s900/parity")?.make()?;
    let whole = compiled(&tree.program, &["parity"])?;
    let small = Squash::whole(tree.program.expr()?, &whole.maps, &whole.how.clone().places()?)?;
    let sum = coins(&[r(1, 3), r(1, 4), r(1, 5)]);
    let good = [
        compiled(&Program::Expr(four(false)?), &["in_ab"])?,
        compiled(&Program::Expr(twice()?), &["v", "u"])?,
        squashed(tree.program.expr()?, &tree.question, &whole.maps, &whole.how.places()?, &all_cuts(&small))?,
        summed(&sum, &Question::about(&["two"]), &[0, 1, 2, 2], Order::Left, all_cuts)?,
        summed(&sum, &Question::about(&["parity"]), &[0, 1, 0, 1], Order::Balanced, |_| vec![])?,
    ];
    let (mut tried, mut kept) = (0, 0);
    for record in &good {
        let text = text(record)?;
        require(matches!(replay(&text), Accepted(_)), "a good record is accepted")?;
        is_true(&text)?;
        let lines: Vec<&str> = text.lines().collect();
        for (k, line) in lines.iter().enumerate() {
            let mut one = |other: Value| {
                let other = other.to_string();
                let text = [&lines[..k], &[&other], &lines[k + 1..]].concat().join("\n");
                tried += 1;
                match replay(&text) {
                    Rejected(_) => Ok(()),
                    Accepted(_) => {
                        kept += 1;
                        is_true(&text)
                    }
                    Verdict::Unsupported(why) => refuse(Code::Malformed, format!("a small record was not checked: {why}: {other}")),
                }
            };
            let mut all = Ok(());
            changes(&serde_json::from_str(line)?, &mut |other| {
                if all.is_ok() {
                    all = one(other);
                }
            });
            all?;
        }
    }
    Ok(format!("{tried} single changes, of which {kept} were accepted and are true"))
}

// ------------------------------------------------------------------ models and maps made up at random

/// A model with hidden pairs of blocks: a label belongs to block `v % 2`, and a table looks at the blocks only, but
/// shares the mass inside of a block in another way in every row. Wires are copied, forgotten and read twice.
fn some_model(rng: &mut ChaCha8Rng) -> Outcome<Expr> {
    fn some_table(rng: &mut ChaCha8Rng, from: &[Wire], to: &[Wire]) -> Outcome<Expr> {
        let sizes = |wires: &[Wire]| wires.iter().map(|w| w.size()).collect::<Vec<_>>();
        let block = |x: usize, wires: &[Wire]| crate::plan::digits(x, &sizes(wires)).iter().fold(0, |b, v| 2 * b + v % 2);
        let points = sizes(to).iter().product::<usize>();
        let laws: Vec<Vec<i64>> = (0..1 << from.len()).map(|_| (0..1 << to.len()).map(|_| rng.random_range(0..4)).collect()).collect();
        let mut rows = vec![];
        for x in 0..sizes(from).iter().product() {
            let law = &laws[block(x, from)];
            let all: i64 = law.iter().sum();
            let shares: Vec<i64> = (0..points).map(|_| rng.random_range(1..4)).collect();
            let share = |y: usize| r(shares[y], (0..points).filter(|&z| block(z, to) == block(y, to)).map(|z| shares[z]).sum());
            rows.push((0..points).map(|y| if all == 0 { rat_int((y == 0) as i64) } else { r(law[block(y, to)], all) * share(y) }).collect());
        }
        Expr::table(from, to, &rows)
    }
    let mut count = 0;
    let mut new = |rng: &mut ChaCha8Rng| {
        count += 1;
        numbered(&format!("w{count}"), rng.random_range(2..=4))
    };
    let mut now: Vec<Wire> = if rng.random_bool(0.2) { vec![new(rng)?] } else { vec![] };
    let mut steps = vec![Expr::identity(&now)?];
    for _ in 0..rng.random_range(2..=5) {
        let k = rng.random_range(0..now.len().max(1));
        let wide = rng.random_range(1..=2).min(now.len().saturating_sub(k));
        let mine = now[k.min(now.len())..k + wide].to_vec();
        let step = match rng.random_range(0..5) {
            0 if now.len() < 3 => {
                let fresh = new(rng)?;
                Expr::beside(vec![some_table(rng, &[], &[fresh])?, Expr::identity(&mine)?])?
            }
            _ if now.is_empty() => {
                let fresh = new(rng)?;
                some_table(rng, &[], &[fresh])?
            }
            1 if now.len() < 3 => {
                let copies = (0..=wide).map(|i| Ok((new(rng)?.name(), mine[i % wide].name()))).collect::<Outcome<Vec<_>>>()?;
                Expr::pick(&mine, &copies.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect::<Vec<_>>())?
            }
            2 => Expr::repeat(some_table(rng, &mine, &mine)?, rng.random_range(0..4))?,
            _ => {
                let to = (0..rng.random_range(1..=wide)).map(|_| new(rng)).collect::<Outcome<Vec<_>>>()?;
                some_table(rng, &mine, &to)?
            }
        };
        let (before, after) = (now[..k.min(now.len())].to_vec(), now[(k + wide).min(now.len())..].to_vec());
        now = [&before, step.to(), &after].concat();
        steps.push(Expr::beside(vec![Expr::identity(&before)?, step, Expr::identity(&after)?])?);
    }
    let reads = now.iter().enumerate().map(|(k, w)| table(std::slice::from_ref(w), &bit(&format!("r{k}")), |v| v % 2)).collect::<Outcome<_>>()?;
    steps.push(Expr::beside(reads)?);
    Expr::then(steps)
}

/// Give a wire another map, and every state that it is a part of the same all the time.
fn tampered(expr: &Expr, maps: &Maps, rng: &mut ChaCha8Rng) -> Maps {
    let (flat, mut maps) = (expr.flat(), maps.clone());
    let w = rng.random_range(0..maps.of.len());
    let n = maps.of[w].points();
    let new = match rng.random_range(0..2) {
        0 => {
            let (a, b) = (rng.random_range(0..n), rng.random_range(0..n));
            let old = maps.of[w].ids().to_vec();
            Partition::by(n, |x| if old[x] == old[a] { old[b] } else { old[x] })
        }
        _ => {
            let to: Vec<usize> = (0..n).map(|_| rng.random_range(0..n)).collect();
            Partition::by(n, |x| to[x])
        }
    };
    maps.of[w] = new.clone();
    let mut met = vec![w];
    while let Some(w) = met.pop() {
        for (k, node) in flat.nodes.iter().enumerate() {
            let What::Repeat(body, _) = &node.what else { continue };
            for i in (0..node.to.len()).filter(|&i| node.from[i] == w || node.to[i] == w) {
                for other in [node.from[i], node.to[i]] {
                    if maps.of[other] != new {
                        maps.of[other] = new.clone();
                        met.push(other);
                    }
                }
                let inside = maps.inside.get_mut(&k).expect("a `repeat` has maps");
                (inside.of[i], inside.of[body.flat().outputs[i]]) = (new.clone(), new.clone());
            }
        }
    }
    maps
}

fn random_maps(turns: usize) -> Outcome<String> {
    let rng = &mut ChaCha8Rng::seed_from_u64(907);
    let (mut accepted, mut rejected, mut wrong, mut cut, mut merged, mut none) = (0, 0, 0, 0, 0, 0);
    for turn in 0..turns {
        let expr = some_model(rng)?;
        let mut names: Vec<String> = expr.to().iter().map(|w| w.name()).collect();
        while names.len() > 1 && rng.random_bool(0.5) {
            names.remove(rng.random_range(0..names.len()));
        }
        names.reverse();
        let question = Question::about(&names.iter().map(String::as_str).collect::<Vec<_>>());
        let flat = expr.flat();
        let asked: Vec<usize> = expr.places(&question)?.iter().map(|&k| flat.outputs[k]).collect();
        let mut maps = discover(&flat, &asked, &mut work())?;
        let honest = turn % 3 == 0;
        if !honest {
            maps = tampered(&expr, &maps, rng);
        }
        // the same maps by the other way that is there
        let fine = asked.iter().chain(&(0..flat.inputs).collect::<Vec<_>>()).all(|&w| maps.of[w].blocks() == maps.of[w].points());
        let right = fine && matches!(rebuild(&expr, &maps, &mut work()), Ok(Rebuilt::Exact(_)));
        let mut lists = vec![];
        let places = maps.places(&mut lists, &mut HashMap::new());
        let Ok(small) = Squash::whole(&expr, &lists, &places) else {
            // the state of a `repeat` does not have the same blocks everywhere, so there is no smaller expression
            require(!right, "right maps lead to an expression")?;
            none += 1;
            continue;
        };
        let cuts: Vec<Vec<usize>> = all_cuts(&small).into_iter().filter(|_| rng.random_bool(0.5)).collect();
        let record = squashed(&expr, &question, &lists, &places, &cuts)?;
        let text = text(&record)?;
        match replay(&text) {
            Accepted(_) if right => {
                is_true(&text)?;
                accepted += 1;
                cut += usize::from(record.parts.len() > 1);
                merged += usize::from(maps.of.iter().any(|m| m.blocks() > 1 && m.blocks() < m.points()));
            }
            Rejected(_) if !right && !honest => {
                rejected += 1;
                wrong += usize::from(record.answer.differs(&truth(&Program::Expr(expr), &question)?).is_some());
            }
            other => return refuse(Code::Malformed, format!("turn {turn}: the maps are {}, and the check says {other:?}: {text}", if right { "right" } else { "wrong" })),
        }
    }
    Ok(format!("{turns} models with random maps: {accepted} accepted, {cut} of them in parts and {merged} with real blocks, all true; {rejected} rejected, {wrong} of them with a wrong answer; {none} fit no expression"))
}

// ------------------------------------------------------------------ sums

/// Whether classes are good, by all pairs of counts and with no other argument.
fn good_classes(class: &[usize], of: &[usize]) -> bool {
    let n = class.len();
    let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (0..n - a).map(move |b| (a, b))).collect();
    let mut sums = HashMap::new();
    (0..n).all(|c| (0..n).all(|d| class[c] != class[d] || of[c] == of[d])) && pairs.iter().all(|&(a, b)| *sums.entry((class[a], class[b])).or_insert(class[a + b]) == class[a + b])
}

/// All maps from the counts 0 to `most` to classes.
fn all_maps(most: usize) -> Vec<Vec<usize>> {
    (0..most).fold(vec![vec![0]], |all, _| all.iter().flat_map(|m| (0..=blocks(m)).map(|b| [&m[..], &[b]].concat())).collect())
}

/// Every map from the counts of 1 to 5 coins to classes, for all three questions.
fn all_classes() -> Outcome<String> {
    let chances = [r(1, 3), r(1, 4), r(1, 5), r(2, 7), r(3, 5)];
    let (mut tried, mut accepted) = (0, 0);
    for n in 1..=5 {
        let sum = coins(&chances[..n]);
        for class in all_maps(n) {
            for read in &sum.reads {
                let question = Question::about(&[&read.wire.name]);
                let order = if tried % 2 == 0 { Order::Left } else { Order::Balanced };
                accepted += usize::from(one_sum(&sum, &question, &class, order, tried % 3 == 0)?);
                tried += 1;
            }
        }
    }
    Ok(format!("all {tried} ways to put the counts of up to 5 coins into classes, for 3 questions: {accepted} accepted, all true, and just those that all pairs of counts allow"))
}

fn one_sum(sum: &Sum, question: &Question, class: &[usize], order: Order, cut: bool) -> Outcome<bool> {
    let read = sum.reads.iter().find(|r| question.outputs == [r.wire.name.clone()]).expect("it is asked for");
    let mut once = sum.uses.clone();
    once.sort_unstable();
    once.dedup();
    let right = once.len() == sum.uses.len() && good_classes(class, &read.of);
    let text = text(&summed(sum, question, class, order, |e| if cut { all_cuts(e) } else { vec![] })?)?;
    match replay(&text) {
        Accepted(_) if right => is_true(&text).map(|()| true),
        Rejected(_) if !right => Ok(false),
        other => refuse(Code::Malformed, format!("the classes are {}, and the check says {other:?}: {text}", if right { "right" } else { "wrong" })),
    }
}

/// Draws of up to four values, some not added and some added twice, and classes that are often good.
fn random_sums(turns: usize) -> Outcome<String> {
    let rng = &mut ChaCha8Rng::seed_from_u64(908);
    let mut accepted = 0;
    for _ in 0..turns {
        let draws: Vec<Vec<Q>> = (0..rng.random_range(1..=5)).map(|_| {
            let weights: Vec<i64> = (0..rng.random_range(1..=4)).map(|_| rng.random_range(1..9)).collect();
            weights.iter().map(|&w| Q(r(w, weights.iter().sum()))).collect()
        }).collect();
        let mut uses: Vec<usize> = (0..draws.len()).filter(|_| rng.random_bool(0.8)).collect();
        if uses.is_empty() || rng.random_bool(0.1) {
            uses.push(rng.random_range(0..draws.len()));
        }
        let most: usize = uses.iter().map(|&u| draws[u].len() - 1).sum();
        // counts that go round after a while: this has modular and cut off counts in it
        let (start, round) = (rng.random_range(0..4), rng.random_range(1..4));
        let mut class: Vec<usize> = (0..=most).map(|c| if c < start { c } else { start + (c - start) % round }).collect();
        let says: Vec<usize> = (0..=most).map(|_| rng.random_range(0..2)).collect();
        let of = class.iter().map(|&c| says[c]).collect();
        if rng.random_bool(0.3) {
            let k = rng.random_range(0..=most);
            class[k] = rng.random_range(0..=most);
            class = Partition::by(most + 1, |x| class[x]).ids().to_vec();
        }
        let sum = Sum { draws, uses, reads: vec![ReadOut { wire: Named { name: "sum".into(), labels: vec!["no".into(), "yes".into()] }, of }] };
        let order = if rng.random_bool(0.5) { Order::Left } else { Order::Balanced };
        accepted += usize::from(one_sum(&sum, &Question::about(&["sum"]), &class, order, rng.random_bool(0.5))?);
    }
    Ok(format!("{turns} random sums: {accepted} accepted, all true"))
}

// ------------------------------------------------------------------ the same maps with other laws

/// What was compiled once is used for new laws of the draws, some of them with zeros. Every answer has to be that of the
/// model with these laws, and every certificate has to be about it.
fn new_laws(turns: usize) -> Outcome<String> {
    let rng = &mut ChaCha8Rng::seed_from_u64(909);
    let mut answers = 0;
    for turn in 0..turns {
        let (program, question) = if turn % 4 == 0 {
            let sum = coins(&(0..rng.random_range(1..=6)).map(|_| r(rng.random_range(0..=7), 7)).collect::<Vec<_>>());
            (Program::Sum(sum), Question::about(&[["parity", "two", "count"][turn / 4 % 3]]))
        } else {
            let expr = some_model(rng)?;
            let name = expr.to()[rng.random_range(0..expr.to().len())].name();
            (Program::Expr(expr), Question::about(&[&name]))
        };
        let mode = if turn % 5 == 0 { Mode::Off } else { Mode::On };
        let kept = Kept::new(&program, &question, &compile(&program, &question, mode, &mut work())?)?;
        let mut laws: Vec<Law> = vec![];
        for (k, n) in kept.draws() {
            if rng.random_bool(0.7) {
                let mut weights: Vec<i64> = (0..n).map(|_| rng.random_range(0..4)).collect();
                weights[rng.random_range(0..n)] += 1;
                laws.push((k, weights.iter().map(|&w| r(w, weights.iter().sum())).collect()));
            }
        }
        let other = kept.given(&laws)?;
        let right = truth(&other, &question)?;
        let (certificate, said) = kept.certify(&laws, &mut work())?;
        let certificate = match certificate {
            Certificate::Plain(text) => text,
            Certificate::Reduced(record) => text(&record)?,
        };
        for answer in [said, kept.answer(&laws, &mut work())?.0] {
            require(answer.differs(&right).is_none(), &format!("turn {turn}: the answer for new laws is right: {}", other.text()))?;
        }
        let ask = |program: &Program| about(&certificate, &program.text(), &json!(question));
        require(matches!(ask(&other), Accepted(_)), "the certificate for new laws is accepted")?;
        require(other == program || matches!(ask(&program), Rejected(_)), "and not for the old ones")?;
        answers += 1;
    }
    Ok(format!("{answers} answers for new laws from what was kept, all true and with a certificate"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_records_are_rejected_for_their_reason() {
        println!("{}", each_lie().unwrap());
    }

    /// Print one wrong record and what the check says: `LIE='a circle' cargo test .. one_wrong_record -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn one_wrong_record() {
        let want = std::env::var("LIE").unwrap_or_default();
        for (name, text, _) in lies().unwrap().iter().filter(|l| l.0 == want) {
            println!("{text}{name}: {:?}", replay(text));
        }
    }

    #[test]
    fn a_single_change_is_rejected_or_is_true() {
        println!("{}", every_change().unwrap());
    }

    #[test]
    fn random_maps_are_accepted_only_if_they_are_right() {
        println!("{}", random_maps(3_000).unwrap());
    }

    #[test]
    fn classes_are_accepted_only_if_all_pairs_agree() {
        println!("{}", all_classes().unwrap());
        println!("{}", random_sums(3_000).unwrap());
    }

    #[test]
    fn what_is_kept_is_right_for_new_laws() {
        println!("{}", new_laws(1_000).unwrap());
    }

    /// What is too deep, too long or too large is not read, and that is no `Rejected`. Nor is there a crash for any text.
    #[test]
    fn what_is_too_much_is_not_read() {
        let good = text(&compiled(&Program::Expr(four(false).unwrap()), &["in_ab"]).unwrap()).unwrap();
        let nested = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
        let long = format!("1/{}", "7".repeat(200_000));
        let wide = format!("[{}0]", "0,".repeat(3_000_000));
        for text in [good.replacen("[0,0,1,1]", &nested, 1), good.replace("1/2", &long), good.replacen(r#""declined":["#, &format!(r#""declined":[{wide},"#), 1), " ".repeat((64 << 20) + 1)] {
            assert!(text != good);
            let said = replay(&text);
            assert!(matches!(said, Verdict::Unsupported(_)), "{said:?}");
        }
        let rng = &mut ChaCha8Rng::seed_from_u64(906);
        for _ in 0..20_000 {
            let mut bytes = good.clone().into_bytes();
            for _ in 0..rng.random_range(1..4) {
                let (a, b) = (rng.random_range(0..bytes.len()), rng.random_range(0..bytes.len()));
                match rng.random_range(0..4) {
                    0 => bytes[a] = bytes[b],
                    1 => drop(bytes.drain(a..(a + rng.random_range(1..30)).min(good.len() / 2).max(a))),
                    2 => (0..rng.random_range(1..30)).for_each(|k| bytes.insert(a, good.as_bytes()[(b + k) % good.len()])),
                    _ => bytes.swap(a, b),
                }
            }
            let text = String::from_utf8(bytes).unwrap();
            if let Accepted(_) = replay(&text) {
                is_true(&text).unwrap();
            }
        }
    }

    /// `min(k, a + b) = min(k, min(k, a) + min(k, b))` for counts, and not for numbers below 0.
    #[test]
    fn cutting_counts_off_is_right_for_counts() {
        let same = |k: i64, a: i64, b: i64| k.min(a + b) == k.min(k.min(a) + k.min(b));
        assert!((0..12).all(|k| (0..24).all(|a| (0..24).all(|b| same(k, a, b)))));
        assert!(!same(1, 2, -1));
    }
}
