//! Between the symmetry package and `iprob`, and from a fitted program to the compiler of the
//! `compile_exactly` example.
//!
//! The package knows blocks of numbered points. `iprob` knows the same as [`Information`], with
//! names, and has [`Arrow`] for tables of chances and [`Counts`] for what was seen. The functions
//! here only translate, and check what comes out in the other form.
//!
//! The compiler is a separate program and is used as it is. It gets one gate for each node as a
//! small table, and the two fitted rates as a last table with chance in it. It never gets a table
//! over all inputs of a wide program: there one row is given as fixed values.
//!
//! ```bash
//! cargo build --release -p iprob --example compile_exactly   # needed by the `compile` cases
//! ```

use crate::data::{self, random, Config, Stream, Task, Wiring};
use crate::demo::{self, Way};
use crate::models;
use crate::record::{refuse, require, structure, Certificate, Code, Origin, Outcome, Record, Stage, Written};
use iprob::{rat_int, Arrow, Counts, Error, Information, Rational, Space};
use iprob_symmetry::quotient::{compose, factor, lump, sum_rows, Factored};
use iprob_symmetry::Partition;
use rand::Rng;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

// ------------------------------------------------------------------ blocks and tables

/// The blocks of a partition as what can be told apart. Both number their groups as they first
/// appear, so the numbers are the same.
pub fn information<'a>(space: &'a Space, blocks: &Partition) -> Outcome<Information<'a>> {
    if blocks.points() != space.size() {
        return Err(Error::SizeMismatch { got: blocks.points(), want: space.size() }.into());
    }
    Ok(Information::by(space, |i| blocks.ids()[i]))
}

/// The way back.
pub fn partition(known: &Information) -> Partition {
    Partition::by(known.group().len(), |i| known.group()[i])
}

/// The counts of each block of the source, added up. The blocks are named after their points.
pub fn counts(seen: &Counts, blocks: &Partition) -> Outcome<Counts> {
    let source = information(seen.source(), blocks)?.shows();
    Ok(Counts::new(&source, seen.target(), &sum_rows(seen.rows(), blocks)?)?)
}

/// A table that goes through the blocks, or two points and an output that show that it does not.
#[derive(Debug)]
pub enum Through {
    /// First the block, then this.
    Blocks(Arrow),
    Not { points: [usize; 2], output: usize },
}

/// Whether the table depends on the block of its input alone. If so, going to the block and then
/// through the smaller table was checked to give the whole table again.
pub fn through(table: &Arrow, blocks: &Partition) -> Outcome<Through> {
    let known = information(table.source(), blocks)?;
    match factor(table.kernel().rows(), blocks)? {
        Factored::Differs(w) => {
            let [a, b] = w.points;
            require(blocks.ids()[a] == blocks.ids()[b] && table.at(a)[w.output] != table.at(b)[w.output], "the two points do not show a difference")?;
            Ok(Through::Not { points: w.points, output: w.output })
        }
        Factored::Exact(rows) => {
            let small = Arrow::new(&known.shows(), table.target(), &rows)?;
            require(known.arrow()?.then(&small)? == *table, "the smaller table does not give the whole one")?;
            Ok(Through::Blocks(small))
        }
    }
}

/// The chain on the blocks, if the chance to go to each block depends on the block alone. Then
/// going one step and looking at the block is the same as looking first, checked exactly.
pub fn chain(step: &Arrow, blocks: &Partition) -> Outcome<Through> {
    if step.source() != step.target() {
        return refuse(Code::Malformed, "a chain has to end where it starts");
    }
    let known = information(step.source(), blocks)?;
    match lump(step.kernel().rows(), blocks)? {
        Factored::Differs(w) => Ok(Through::Not { points: w.points, output: w.output }),
        Factored::Exact(rows) => {
            let (look, blocks) = (known.arrow()?, known.shows());
            let small = Arrow::new(&blocks, &blocks, &rows)?;
            require(step.then(&look)? == look.then(&small)?, "the smaller chain does not follow the whole one")?;
            Ok(Through::Blocks(small))
        }
    }
}

fn texts(rows: &[Vec<Rational>]) -> Vec<Vec<String>> {
    rows.iter().map(|row| row.iter().map(Rational::to_string).collect()).collect()
}

fn ratio(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn four_bits() -> Outcome<Space> {
    let mut all = Space::unit();
    for name in ["A", "B", "C", "D"] {
        all = all.times(&Space::new(name, &["0", "1"])?);
    }
    Ok(all)
}

fn answers() -> Outcome<Space> {
    Ok(Space::new("answer", &["no", "yes"])?)
}

/// All 15 groupings of four inputs, two by two: what `iprob` says about them is what the package
/// says, and both are what a look at every pair of rows says.
fn groups(id: &str) -> Outcome<Record> {
    let space = four_bits()?;
    let blocks: Vec<_> = models::groupings().iter().map(models::counted).collect();
    let (mut through, mut chances) = (0, 0);
    for one in &blocks {
        let a = information(&space, one)?;
        require(partition(&a) == *one, "a partition changed on the way there and back")?;
        let look = a.arrow()?;
        require(look.is_function() && (0..16).all(|x| look.at(x)[one.ids()[x]] == rat_int(1)), "the arrow does not send a point to its block")?;
        for other in &blocks {
            let b = information(&space, other)?;
            require(a.tells(&b)? == one.refines(other)?, "`tells` and `refines` differ")?;
            let both = partition(&a.with(&b)?);
            require((0..256).all(|k| {
                let same = |p: &Partition| p.ids()[k / 16] == p.ids()[k % 16];
                same(&both) == (same(one) && same(other))
            }), "`with` is not both together")?;
            // Points are together in what is shared if a chain of pairs leads from one to the other.
            let pairs: Vec<_> = (0..256).map(|k| (k / 16, k % 16)).filter(|&(x, y)| [one, other].iter().any(|p| p.ids()[x] == p.ids()[y])).collect();
            let shared = a.shared(&b)?;
            require(partition(&shared) == Partition::joining(16, pairs)?, "`shared` is not what both tell")?;
            // One after the other: the blocks of what is shared are made of blocks of `one`.
            let next = Partition::by(one.blocks(), |b| shared.group()[one.members()[b][0]]);
            require(compose(one, &next)? == partition(&shared), "two maps one after the other are not the one map")?;
            let arrows = look.then(&information(&a.shows(), &next)?.arrow()?)?;
            require((0..16).all(|x| arrows.at(x)[shared.group()[x]] == rat_int(1)), "two arrows one after the other are not the one arrow")?;
            through += 1;
            chances += usize::from(a.tells(&b)?);
        }
    }
    let mut record = Record::new(id, json!({ "partitions": "the 15 groupings of four inputs, by their counts" }));
    record.structure = vec![structure("agreement", Origin::Proved, "every pair of the 16 rows was compared, for every pair of partitions")];
    record.result = json!({ "partitions": blocks.len(), "pairs_compared": through, "pairs_where_one_tells_the_other": chances });
    Ok(record)
}

/// Counts for each row of inputs, added up in one step and in two.
fn added(id: &str) -> Outcome<Record> {
    let (space, answer) = (four_bits()?, answers()?);
    let seen = demo::counts("first").expect("it is there");
    let rows: Vec<Vec<u64>> = seen.iter().map(|row| row.iter().map(|n| u64::from(*n)).collect()).collect();
    let whole = Counts::new(&space, &answer, &rows)?;
    let groupings = models::groupings();
    // AB|CD, and then the count of all.
    let (fine, coarse) = (models::counted(&groupings[3]), models::counted(&groupings[0]));
    require(fine.blocks() == 9 && coarse.blocks() == 5, "these are other groupings than expected")?;
    let between = Partition::by(fine.blocks(), |b| coarse.ids()[fine.members()[b][0]]);
    let first = counts(&whole, &fine)?;
    let (two, one) = (counts(&first, &between)?, counts(&whole, &coarse)?);
    require(two.rows() == one.rows(), "adding up in two steps gives something else")?;
    for (blocks, sums) in [(&fine, &first), (&coarse, &one)] {
        // By hand, answer by answer.
        let by_hand = |b: usize, y: usize| (0..16).filter(|&x| blocks.ids()[x] == b).map(|x| u64::from(seen[x][y])).sum::<u64>();
        require((0..blocks.blocks()).all(|b| (0..2).all(|y| sums.rows()[b][y] == by_hand(b, y))), "the sums are wrong")?;
    }
    let mut record = Record::new(id, json!({ "counts": seen.as_slice() }));
    record.structure = vec![
        structure("blocks", Origin::Supplied, "the counts of ones in AB and in CD, and then in all four"),
        structure("nothing is lost", Origin::Assumed, "only if the chance of yes is the same within a block, which counts cannot prove"),
    ];
    record.result = json!({ "AB|CD": first.rows(), "ABCD": one.rows(), "two_steps_are_one": true, "shares_in_ABCD": texts(one.frequencies()?.kernel().rows()) });
    Ok(record)
}

/// The best program of four bits as one table. It goes through the two values of its root, and
/// through the counts of AB and of CD. It does not go through the count of all four.
fn factored(id: &str) -> Outcome<Record> {
    let (space, answer) = (four_bits()?, answers()?);
    let found = demo::search(Way::Children, &demo::counts("first").expect("it is there"));
    let rows: Vec<_> = found.predictions.iter().map(|p| vec![rat_int(1) - p, p.clone()]).collect();
    let table = Arrow::new(&space, &answer, &rows)?;
    let root = Partition::by(16, |x| found.chosen.value(x));
    let [count, pairs] = [0, 3].map(|k| models::counted(&models::groupings()[k]));
    let mut record = Record::new(id, json!({ "program": "the best one for `first`" }));
    let Through::Blocks(small) = through(&table, &root)? else { return refuse(Code::Broken, "a program should go through its root") };
    let Through::Blocks(by_pairs) = through(&table, &pairs)? else { return refuse(Code::Broken, "this program should go through the counts of the pairs") };
    let Through::Not { points, output } = through(&table, &count)? else { return refuse(Code::Broken, "this program should not go through the count") };
    record.structure = vec![
        structure("goes through the root", Origin::Proved, "the two tables one after the other are the whole table"),
        structure("goes through the counts of AB and CD", Origin::Proved, "the same; this is about the fitted program and not about what made the data"),
        structure("does not go through the count", Origin::Proved, "two rows with the same count and another chance"),
    ];
    record.result = json!({
        "rows": 16, "rows_after_root": small.source().size(), "rows_after_counts_of_AB_and_CD": by_pairs.source().size(),
        "witness": points.map(|x| format!("{x:04b}")), "their_chances": points.map(|x| table.at(x)[output].to_string()),
    });
    record.certificates = vec![
        Certificate::Factor { rows: texts(&rows), blocks: root.ids().to_vec(), reduced: texts(small.kernel().rows()) },
        Certificate::Factor { rows: texts(&rows), blocks: pairs.ids().to_vec(), reduced: texts(by_pairs.kernel().rows()) },
        Certificate::NotAFactor { rows: texts(&rows), blocks: count.ids().to_vec(), points, output },
    ];
    Ok(record)
}

/// Chains of four states in two blocks. In the first the single chances differ within a block
/// but their totals do not. The second differs from it in one row.
fn chains(id: &str) -> Outcome<Record> {
    let state = Space::numbered("state", 4)?;
    let blocks = Partition::by(4, |s| s / 2);
    let table = |rows: [[i64; 4]; 4]| rows.map(|row| row.map(|n| ratio(n, 12)).to_vec()).to_vec();
    let good = table([[1, 5, 2, 4], [6, 0, 3, 3], [4, 4, 1, 3], [1, 7, 4, 0]]);
    let bad = table([[1, 5, 2, 4], [6, 1, 3, 2], [4, 4, 1, 3], [1, 7, 4, 0]]);
    let step = Arrow::new(&state, &state, &good)?;
    let Through::Blocks(small) = chain(&step, &blocks)? else { return refuse(Code::Broken, "this chain should go through the blocks") };
    require(matches!(through(&step, &blocks)?, Through::Not { .. }), "its single entries should differ within a block")?;
    // Several steps, from each state and from a mix.
    let look = information(&state, &blocks)?.arrow()?;
    let mix = Arrow::state(&state, &[1, 2, 4, 5].map(|n| ratio(n, 12)))?;
    let starts = [Arrow::identity(&state)?, mix];
    for start in &starts {
        let (mut whole, mut short) = (start.clone(), start.then(&look)?);
        for n in 1..=8 {
            (whole, short) = (whole.then(&step)?, short.then(&small)?);
            require(whole.then(&look)? == short, format!("after {n} steps the two chains differ"))?;
        }
    }
    let other = Arrow::new(&state, &state, &bad)?;
    let Through::Not { points, output } = chain(&other, &blocks)? else { return refuse(Code::Broken, "this chain should not go through the blocks") };
    let next = other.then(&look)?;
    require(next.at(points[0])[output] != next.at(points[1])[output], "the two states do not show a difference")?;
    let mut record = Record::new(id, json!({ "blocks": blocks.ids(), "good": texts(&good), "bad": texts(&bad) }));
    record.structure = vec![
        structure("blocks", Origin::Supplied, "states 0 and 1, and states 2 and 3"),
        structure("the smaller chain is right", Origin::Proved, "one step was compared exactly from every state, which gives all steps; 8 were compared too"),
    ];
    record.result = json!({
        "smaller_chain": texts(small.kernel().rows()),
        "steps_compared": 8,
        "witness_in_bad": points, "block": output, "their_chances": points.map(|x| next.at(x)[output].to_string()),
    });
    record.certificates = vec![Certificate::Lumped { rows: texts(&good), blocks: blocks.ids().to_vec(), reduced: texts(small.kernel().rows()) }];
    Ok(record)
}

// ------------------------------------------------------------------ to the compiler

fn wire(name: &str) -> Value {
    let labels = if name == "answer" { ["no", "yes"] } else { ["0", "1"] };
    json!({ "name": name, "labels": labels })
}

fn is(bit: bool) -> [&'static str; 2] {
    if bit { ["0", "1"] } else { ["1", "0"] }
}

/// What an input or the result of a node is called.
fn called(program: &Written, i: usize) -> String {
    if i < program.inputs { format!("x{i}") } else { format!("n{}", i - program.inputs) }
}

/// The program as a model for `compile_exactly`. Each gate is a table with four rows, and the
/// rates are the last table. With `row`, each input is a table without inputs that always gives
/// this value, so the model has no inputs. Only for wiring in full layers where everything is
/// used once.
pub fn export(program: &Written, row: Option<&[bool]>) -> Outcome<Value> {
    let inputs = program.inputs;
    // From the root down: what each layer needs, in order.
    let mut layers = vec![vec![inputs + program.nodes.len() - 1]];
    while layers[layers.len() - 1].iter().any(|&i| i >= inputs) {
        let last = &layers[layers.len() - 1];
        if last.iter().any(|&i| i < inputs) {
            return refuse(Code::UnknownAction, "only wiring in full layers can be exported");
        }
        layers.push(last.iter().flat_map(|&i| program.nodes[i - inputs]).collect());
    }
    let mut leaves = layers.pop().expect("there is a root");
    let order = leaves.clone();
    leaves.sort_unstable();
    if leaves != (0..inputs).collect::<Vec<_>>() {
        return refuse(Code::UnknownAction, "only a program that uses every input once can be exported");
    }
    let mut steps = vec![];
    if let Some(row) = row {
        if row.len() != inputs {
            return refuse(Code::Malformed, "the row has another length");
        }
        let fixed = (0..inputs).map(|i| json!({ "table": { "from": [], "to": [wire(&called(program, i))], "rows": [is(row[i])] } }));
        steps.push(json!({ "beside": fixed.collect::<Vec<_>>() }));
    }
    let same = |i: usize| (called(program, i), called(program, i));
    let from: Vec<_> = (0..inputs).map(|i| wire(&called(program, i))).collect();
    steps.push(json!({ "pick": { "from": from, "to": order.into_iter().map(same).collect::<Vec<_>>() } }));
    for layer in layers.iter().rev() {
        let gate = |&i: &usize| {
            let k = i - inputs;
            let rows: Vec<_> = (0..4).map(|at| is(program.gates[k] >> at & 1 == 1)).collect();
            json!({ "table": { "from": program.nodes[k].map(|i| wire(&called(program, i))), "to": [wire(&called(program, i))], "rows": rows } })
        };
        steps.push(json!({ "beside": layer.iter().map(gate).collect::<Vec<_>>() }));
    }
    let mut rates = vec![];
    for rate in &program.rates {
        rates.push([(rat_int(1) - number(rate)?).to_string(), rate.clone()]);
    }
    let root = called(program, inputs + program.nodes.len() - 1);
    steps.push(json!({ "table": { "from": [wire(&root)], "to": [wire("answer")], "rows": rates } }));
    Ok(json!({ "finite": { "then": steps } }))
}

fn number(text: &str) -> Outcome<Rational> {
    text.parse().or_else(|_| refuse(Code::Malformed, format!("`{text}` is not a number")))
}

/// The chance of yes for one row, one gate after the other. This shares nothing with [`export`].
fn directly(program: &Written, row: &[bool]) -> Outcome<Rational> {
    let mut values = row.to_vec();
    for (&[left, right], gate) in program.nodes.iter().zip(&program.gates) {
        let at = match (values[left], values[right]) {
            (false, false) => 1,
            (false, true) => 2,
            (true, false) => 4,
            (true, true) => 8,
        };
        values.push(gate & at != 0);
    }
    number(&program.rates[usize::from(values[values.len() - 1])])
}

/// The compiler, which has to be built already. It is next to this program, or for a test in
/// `examples` of a directory further up.
fn compiler() -> Outcome<PathBuf> {
    let here = std::env::current_exe()?;
    let near = here.ancestors().skip(1).flat_map(|up| [up.join("compile_exactly"), up.join("examples/compile_exactly")]);
    match near.into_iter().find(|path| path.is_file()) {
        Some(path) => Ok(path),
        None => refuse(Code::NotBuilt, "first do `cargo build --release -p iprob --example compile_exactly`"),
    }
}

/// What the compiler said to one question.
struct Reply {
    answer: Value,
    proof: Value,
    seconds: [f64; 2],
}

/// Files that are gone at the end.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Outcome<Self> {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("iprob-symmetry-{}-{k}", std::process::id()));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // It is only a temporary directory, so there is nothing to do if this fails.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run `replay`, which reads a proof and checks it without the planner.
fn replay(proof: &Value) -> Outcome<Result<String, String>> {
    let scratch = Scratch::new()?;
    let file = scratch.0.join("proof.json");
    std::fs::write(&file, proof.to_string())?;
    let done = Command::new(compiler()?).arg("replay").arg(&file).output()?;
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).trim().replace(&*file.to_string_lossy(), "proof");
    Ok(if done.status.success() { Ok(text(&done.stdout)) } else { Err(text(&done.stderr)) })
}

/// Ask for an output, and have the proof checked by a second process.
fn ask(model: &Value, output: &str) -> Outcome<Result<Reply, String>> {
    let scratch = Scratch::new()?;
    let file = scratch.0.join("model.json");
    std::fs::write(&file, json!({ "model": model, "question": { "outputs": [output], "domain": "all" } }).to_string())?;
    let start = Instant::now();
    let done = Command::new(compiler()?).arg("plan").arg(&file).output()?;
    let planning = start.elapsed().as_secs_f64();
    if !done.status.success() {
        return Ok(Err(String::from_utf8_lossy(&done.stderr).trim().to_string()));
    }
    let proof: Value = serde_json::from_slice(&done.stdout)?;
    // It must be about what was asked, and not only be a good proof of something.
    require(proof["model"] == *model && proof["question"]["outputs"] == json!([output]), "the proof is about another question")?;
    let start = Instant::now();
    if let Err(why) = replay(&proof)? {
        return refuse(Code::Broken, format!("the proof was not accepted: {why}"));
    }
    Ok(Ok(Reply { answer: proof["answer"].clone(), proof, seconds: [planning, start.elapsed().as_secs_f64()] }))
}

/// The chance of yes for one row, by the names in the answer. An input that is not listed does
/// not matter.
fn looked_up(answer: &Value, row: &[bool]) -> Outcome<Rational> {
    let bad = || refuse(Code::Broken, "the answer of the compiler has another form than expected");
    let table = &answer["table"];
    if table["outputs"] != json!([wire("answer")]) {
        return bad();
    }
    let mut at = 0;
    for input in table["inputs"].as_array().into_iter().flatten() {
        let name = input["name"].as_str().unwrap_or_default();
        let Some(i) = name.strip_prefix('x').and_then(|i| i.parse::<usize>().ok()).filter(|&i| i < row.len()) else { return bad() };
        if *input != wire(name) {
            return bad();
        }
        at = 2 * at + usize::from(row[i]);
    }
    let [Some(no), Some(yes)] = [0, 1].map(|k| table["rows"][at][k].as_str()) else { return bad() };
    let (no, yes) = (number(no)?, number(yes)?);
    require(no + &yes == rat_int(1), "a row of the answer does not add to 1")?;
    Ok(yes)
}

/// The best program for one of the data sets of four bits, through the compiler and back.
fn compiled(id: &str, which: &str) -> Outcome<Record> {
    let Some(counts) = demo::counts(which) else { return refuse(Code::Malformed, format!("there is no data set `{which}`")) };
    let found = demo::search(Way::Children, &counts);
    let gone = demo::left_out(found.chosen);
    let rates = demo::fit(gone.table(), &counts).rates;
    let mut seconds = serde_json::Map::new();
    let mut chances = vec![];
    // The program that was fitted, and one that the search left out as the same.
    for (name, program) in [("chosen", found.chosen.written(&found.rates)), ("left out", gone.written(&rates))] {
        let model = export(&program, None)?;
        let reply = ask(&model, "answer")?.or_else(|why| refuse(Code::Broken, why))?;
        for x in 0..16 {
            let row = [3, 2, 1, 0].map(|k| x >> k & 1 == 1);
            let (got, want) = (looked_up(&reply.answer, &row)?, directly(&program, &row)?);
            require(got == want && want == found.predictions[x], format!("{name}, row {x:04b}: {got} and not {want}"))?;
            if name == "chosen" {
                chances.push(got.to_string());
            }
        }
        seconds.insert(name.into(), json!({ "plan process": reply.seconds[0], "replay process": reply.seconds[1] }));
        if name == "chosen" {
            // One wrong number in the answer has to be noticed.
            let mut wrong = reply.proof;
            let row = &mut wrong["answer"]["table"]["rows"][0];
            row.as_array_mut().expect("it was read").reverse();
            require(replay(&wrong)?.is_err(), "a proof with a wrong answer was accepted")?;
        }
    }
    let mut record = Record::new(id, json!({ "counts": counts.as_slice(), "question": "answer, for all values of the four inputs" }));
    record.structure = vec![
        structure("gates and rates", Origin::Inferred, "fitted to the counts"),
        structure("the answers belong to the program", Origin::Proved, "by the proof of the compiler, its replay in another process, and all 16 rows here"),
        structure("the program is true of new data", Origin::Assumed, "the compiler says nothing about this"),
    ];
    record.result = json!({ "program": found.chosen.written(&found.rates), "rows_compared": 16, "chances": chances, "left_out_program_gives_the_same": true, "wrong_answer_rejected": true });
    record.cost["seconds"] = Value::Object(seconds);
    Ok(record)
}

/// A program on many inputs, learned from rows. Rows are given one at a time as fixed values.
fn compiled_wide(id: &str, inputs: usize) -> Outcome<Record> {
    const COMPARED: usize = 20;
    let config = Config::new(Task::Aligned, inputs, 0);
    let made = data::generate(&config)?;
    let wiring = Wiring::balanced(&(0..inputs).collect::<Vec<_>>());
    let program = models::learned(&made.splits.train, &made.splits.validation, &wiring, &config)?;
    let mut g = random(0, Stream::Test);
    let (mut seconds, mut chances) = ([0.0; 2], vec![]);
    for k in 0..COMPARED {
        // Few inputs on in some rows and many in others, so that both rates are met.
        let share = (k + 1) as f64 / (COMPARED + 1) as f64;
        let row: Vec<bool> = (0..inputs).map(|_| g.random_bool(share)).collect();
        let reply = ask(&export(&program, Some(&row))?, "answer")?.or_else(|why| refuse(Code::Broken, why))?;
        let (got, want) = (looked_up(&reply.answer, &row)?, directly(&program, &row)?);
        require(reply.answer["table"]["inputs"] == json!([]), "a model with fixed inputs has none left")?;
        require(got == want, format!("row {k}: {got} and not {want}"))?;
        chances.push(got.to_string());
        (0..2).for_each(|i| seconds[i] += reply.seconds[i]);
    }
    let kinds = chances.iter().collect::<std::collections::BTreeSet<_>>().len();
    require(kinds == 2, "the rows met only one of the two rates")?;
    // The same program for all rows at once. This is expected to be too much from some width on.
    let start = Instant::now();
    let open = match ask(&export(&program, None)?, "answer")? {
        Ok(reply) => {
            // It answers, so its answer is compared on random rows too.
            for _ in 0..1000 {
                let row: Vec<bool> = (0..inputs).map(|_| g.random()).collect();
                require(looked_up(&reply.answer, &row)? == directly(&program, &row)?, "the table for all rows is wrong")?;
            }
            json!({ "answered": true, "rows_compared": 1000 })
        }
        Err(why) => json!({ "answered": false, "why": why }),
    };
    let open_seconds = start.elapsed().as_secs_f64();
    let mut record = Record::new(id, json!({ "config": config }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, "the one that made the answers"),
        structure("gates and rates", Origin::Inferred, "by the search of the previous experiment"),
        structure("the answers belong to the program", Origin::Proved, "for the rows that were asked, and for no others"),
    ];
    record.result = json!({ "program": program, "rows_given_as_values": COMPARED, "chances": chances, "all_rows_at_once": open });
    record.cost["seconds"] = json!({ "plan processes": seconds[0], "replay processes": seconds[1], "all rows at once": open_seconds });
    Ok(record)
}

// ------------------------------------------------------------------ the cases

const CASES: [&str; 10] =
    ["information", "counts", "factor", "chain", "compile/first", "compile/second", "compile/crossing", "compile/8", "compile/16", "compile/32"];

pub fn cases(_stage: Stage) -> Outcome<Vec<String>> {
    Ok(CASES.map(|name| format!("adapters/{name}")).into())
}

pub fn run(id: &str) -> Outcome<Record> {
    match id.split('/').skip(1).collect::<Vec<_>>()[..] {
        ["information"] => groups(id),
        ["counts"] => added(id),
        ["factor"] => factored(id),
        ["chain"] => chains(id),
        ["compile", inputs @ ("8" | "16" | "32")] => compiled_wide(id, inputs.parse().expect("it is a number")),
        ["compile", which] => compiled(id, which),
        _ => refuse(Code::Malformed, format!("there is no case `{id}`")),
    }
}

pub fn check() -> Outcome<String> {
    for id in cases(Stage::Full)? {
        run(&id).or_else(|why| refuse(why.code, format!("{id}: {}", why.detail)))?;
    }
    Ok("the library and the package agree on 225 pairs of partitions, and the compiler gives the answers of 6 fitted programs".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_adapters_agree_with_the_library() {
        for id in ["information", "counts", "factor", "chain"] {
            run(&format!("adapters/{id}")).unwrap();
        }
    }

    /// `check` and the cases do this. A test cannot rely on another program being built.
    #[test]
    fn the_compiler_gives_the_same_if_it_is_there() {
        match compiled("adapters/compile/first", "first") {
            Err(why) if why.code == Code::NotBuilt => eprintln!("not compared: {}", why.detail),
            done => assert_eq!(done.unwrap().result["rows_compared"], 16),
        }
    }

    #[test]
    fn what_cannot_be_exported_is_refused() {
        let program = |inputs, nodes: Vec<[usize; 2]>| Written { inputs, gates: vec![8; nodes.len()], nodes, rates: ["1/4".into(), "3/4".into()] };
        assert!(export(&program(4, vec![[0, 2], [3, 1], [5, 4]]), None).is_ok());
        for bad in [program(3, vec![[0, 1], [3, 2]]), program(3, vec![[0, 1], [1, 2], [3, 4]]), program(4, vec![[0, 1], [1, 2], [4, 5]])] {
            assert_eq!(export(&bad, None).unwrap_err().code, Code::UnknownAction);
        }
        assert_eq!(export(&program(2, vec![[0, 1]]), Some(&[true])).unwrap_err().code, Code::Malformed);
    }
}
