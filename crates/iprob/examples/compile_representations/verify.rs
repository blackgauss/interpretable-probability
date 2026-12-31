//! Check a record against the model as given, without the search and without the code that made the
//! smaller model. The module is called `recheck`, as `verify` is the checker of `compile_exactly`, which
//! is used unchanged for the inner proofs.
//!
//! It reads the text itself and uses no other file of this experiment. What has to hold:
//!
//! 1. **An expression.** It goes through the model as given once and gives the wires and tables their numbers itself. Every
//!    wire has a map onto blocks that are numbered as they first appear. Every row of every table, needed or not, is
//!    at least 0 and adds to 1, and has the same total in every block of outputs as all other rows whose
//!    inputs are in the same blocks. Those totals are the smaller table. Inputs and wires that are asked for keep all their
//!    labels. By induction along the wiring the smaller model then has the same law of what is asked for.
//! 2. **A sum.** The class of `c + 1` depends on the class of `c` only, and the read is the same for a whole class. Then
//!    the class of `a + b` depends on the classes of `a` and `b` only: say `a <= a'`. From `a` and from `a'` the same
//!    steps lead through the same classes, so `a + b'` is where `a' + b'` is, and in the same way it is where `a + b` is.
//!    None of these is over the largest count. So the draws can be added in any grouping. No draw may be added twice.
//! 3. **The parts.** The model of every proof is the smaller expression at that place, table by table, with the law of
//!    each part inside of it as a table. Every part is used once, by one that comes later, so there is no circle. The
//!    last part is the whole, and is asked what the record is asked.
//! 4. **The proofs.** `compile_exactly` accepts each. Equal proofs are checked once, and nothing that is shared is
//!    written out.
//!
//! The work is one look at every number of the program and of each proof, and what the old checker takes. The memory is
//! that of the program, about 24 bytes for each number, and of one proof at a time, which the old checker needs as
//! a tree of JSON values. What would need too much is `Unsupported` before it is read.

use crate::verify::Verdict::{self, Accepted, Rejected, Unsupported};
use iprob::{rat_one, rat_zero, Rational};
use serde::Deserialize;
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

type Checked<T> = Result<T, Verdict>;

/// Bytes of a certificate.
const MOST_BYTES: usize = 64 << 20;
/// Numbers in the tables of the model as given.
const MOST_NUMBERS: usize = 100_000_000;
/// Bytes for one proof while the old checker looks at it, by the guess of [`Shape::held`].
const MOST_HELD: usize = 360 << 20;
/// Lists and objects inside each other. `serde_json` reads no more.
const DEEPEST: usize = 127;
/// Signs of one name or fraction. To read a fraction takes up to the square of this. The old planner stops at 2^18 bits
/// above and below, which is less.
const LONGEST: usize = 160_000;

fn no<T>(why: impl Into<String>) -> Checked<T> {
    Err(Rejected(why.into()))
}

fn ensure(is: bool, why: impl FnOnce() -> String) -> Checked<()> {
    if is { Ok(()) } else { no(why()) }
}

fn too_much<T>(why: impl Into<String>) -> Checked<T> {
    Err(Unsupported(why.into()))
}

fn verdict(checked: Checked<usize>) -> Verdict {
    checked.map_or_else(|why| why, Accepted)
}

/// Whether this certificate, a record or a plain proof of the old planner, is right and is about this program and
/// this question. `program` is what `Program::text` writes. Whoever has the model should ask this and not
/// [`replay`], which says that a record is right about the program inside of it. That can be any other one.
pub fn about(text: &str, program: &str, question: &Value) -> Verdict {
    verdict(if text.starts_with(r#"{"format":"#) { check(text, Some((program, question))) } else { plain(text, program, question) })
}

/// Whether what a certificate says of its own program and question is right.
pub fn replay(text: &str) -> Verdict {
    verdict(if text.starts_with(r#"{"format":"#) { check(text, None) } else { held(text).and_then(|proof| old(&proof)) })
}

/// A proof of the old planner about the model as given.
fn plain(text: &str, program: &str, question: &Value) -> Checked<usize> {
    let proof = held(text)?;
    ensure(proof["question"] == *question, || "the proof is about another question than the one that was asked".into())?;
    let Program::Expr(tree) = read(program)? else { return no("a plain proof cannot be about a sum") };
    let same = tree.same(&proof["model"]["finite"], &mut vec![], &mut Cuts::default());
    drop(tree);
    same.or_else(|_| no("the proof is about another model than the one that was given"))?;
    old(&proof)
}

fn old(proof: &Value) -> Checked<usize> {
    match crate::verify::replay(proof) {
        Accepted(claims) => Ok(claims),
        Rejected(why) => no(format!("an inner proof: {why}")),
        Unsupported(why) => too_much(format!("an inner proof: {why}")),
    }
}

fn sized(text: &str) -> Checked<()> {
    if text.len() > MOST_BYTES { too_much(format!("a certificate of more than {MOST_BYTES} bytes is not checked")) } else { Ok(()) }
}

fn check(text: &str, given: Option<(&str, &Value)>) -> Checked<usize> {
    sized(text)?;
    let lines = Lines::read(text)?;
    let question = held(lines.question)?;
    if let Some((program, asked)) = given {
        ensure(question == *asked, || "the record is about another question than the one that was asked".into())?;
        ensure(lines.program == program, || "the record is about another model than the one that was given".into())?;
    }
    let maps = read::<Vec<Vec<usize>>>(lines.maps)?.into_iter().map(Map::new).collect::<Checked<Vec<_>>>()?;
    let (small, mut claims) = match (read(lines.program)?, read(lines.how)?) {
        (Program::Expr(tree), How::Maps(places)) => smaller(tree, places, &maps, &question)?,
        (Program::Sum(sum), How::Classes { map, order }) => {
            let map = maps.get(map).ok_or_else(|| Rejected("the classes have a map that is not there".into()))?;
            Fold::new(sum, map, order, &question)?
        }
        _ => return no("this is not the way for such a model"),
    };

    // All answers first, as a proof can have the law of a part that is proved in a later line. That is no circle: a
    // proof says that a model has an answer, whatever the other proofs say, and all are checked before the end.
    let answers = lines.proofs.iter().map(|p| Ok(read::<Answered>(p)?.answer)).collect::<Checked<Vec<_>>>()?;
    let parts: Vec<Part> = read(lines.parts)?;
    let having = order(&parts, answers.len())?;
    let last = parts.len() - 1;
    for (text, having) in lines.proofs.iter().zip(having) {
        let proof = held(text)?;
        for (k, part) in having.into_iter().map(|k| (k, &parts[k])) {
            let (spot, end) = small.at(&part.at).ok_or_else(|| Rejected(format!("part {k} is at a place that does not exist")))?;
            let asked = match (k == last, end) {
                (true, _) => question.clone(),
                (false, Some(name)) => json!({ "outputs": [name], "domain": "all" }),
                _ => return no(format!("part {k} has inputs, or more or less than one output, so it is no draw of its own")),
            };
            ensure(proof["question"] == asked, || format!("the proof of part {k} is about another question"))?;
            let inside = part.uses.iter().map(|&u| (&parts[u].at[part.at.len()..], &answers[parts[u].proof])).collect();
            let mut cuts = Cuts { inside, met: 0 };
            small.same(spot, &proof["model"]["finite"], &mut cuts).or_else(|why| match why {
                Rejected(why) => no(format!("the proof of part {k} is about another model: {why}")),
                other => Err(other),
            })?;
            ensure(cuts.met == part.uses.len(), || format!("part {k} uses a part that is not directly inside of it"))?;
            claims += 1 + part.uses.len();
        }
        claims += old(&proof)?;
    }
    ensure(answers[parts[last].proof] == held(lines.answer)?, || "the proof of the whole has another answer".into())?;
    Ok(claims)
}

// ------------------------------------------------------------------ reading

/// What is in each line. Nothing is read yet.
struct Lines<'a> {
    question: &'a str,
    program: &'a str,
    maps: &'a str,
    how: &'a str,
    proofs: Vec<&'a str>,
    parts: &'a str,
    answer: &'a str,
}

impl<'a> Lines<'a> {
    fn read(text: &'a str) -> Checked<Self> {
        let mut lines = text.lines().peekable();
        let mut next = |name: &str| {
            let field = |line: &'a str| line.strip_prefix(&*format!(r#"{{"{name}":"#))?.strip_suffix('}');
            let found = lines.peek().copied().and_then(field).ok_or_else(|| Rejected(format!("the line `{name}` is missing, or not where it should be")))?;
            lines.next();
            Ok(found)
        };
        let version: [&str; 2] = [next("format")?, next("rule")?];
        ensure(version == [r#""compile_representations/1""#, r#""local_maps/1""#], || "this is a record of another version".into())?;
        let [question, program, maps, how] = [next("question")?, next("program")?, next("maps")?, next("how")?];
        let proofs = std::iter::from_fn(|| next("proof").ok()).collect();
        let all = Self { question, program, maps, how, proofs, parts: next("parts")?, answer: next("answer")? };
        ensure(lines.next().is_none(), || "there is a line too many".into())?;
        Ok(all)
    }
}

/// What a text holds, before anything is made of it.
struct Shape {
    deep: usize,
    values: usize,
    objects: usize,
    longest: usize,
}

impl Shape {
    fn of(text: &str) -> Self {
        let (mut now, mut quoted, mut skip, mut start) = (0usize, false, false, 0);
        let mut out = Self { deep: 0, values: 1, objects: 0, longest: 0 };
        for (k, b) in text.bytes().enumerate() {
            match b {
                _ if skip => skip = false,
                b'\\' if quoted => skip = true,
                b'"' => {
                    out.longest = out.longest.max(if quoted { k - start } else { 0 });
                    (quoted, start) = (!quoted, k);
                }
                _ if quoted => {}
                b'[' | b'{' => {
                    now += 1;
                    out.deep = out.deep.max(now);
                    out.values += 1;
                    out.objects += usize::from(b == b'{');
                }
                b']' | b'}' => now = now.saturating_sub(1),
                b',' => out.values += 1,
                _ => {}
            }
        }
        out
    }

    /// Bytes for a proof and what the old checker makes of it: for each number 32 to 64 in a list, 32 for its text, and
    /// 128 as a fraction. An object starts with a node for 11 fields.
    fn held(&self, text: &str) -> usize {
        2 * text.len() + 220 * self.values + 640 * self.objects
    }
}

fn read<'a, T: Deserialize<'a>>(text: &'a str) -> Checked<T> {
    let shape = Shape::of(text);
    if shape.deep > DEEPEST || shape.longest > LONGEST {
        return too_much(format!("lists that are {} deep, or {} signs in one text, are not read; the limits are {DEEPEST} and {LONGEST}", shape.deep, shape.longest));
    }
    serde_json::from_str(text).map_err(|why| Rejected(format!("a line does not have the right form: {why}")))
}

/// Read a proof, a question or an answer as a whole. It has to be written in the one way in which `serde_json` writes it, so that no
/// field is there twice with two values, of which this would only see one. All else in a record is read into types that
/// allow no field twice.
fn held(text: &str) -> Checked<Value> {
    struct Same<'a>(&'a [u8]);
    impl std::io::Write for Same<'_> {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.strip_prefix(bytes).ok_or(std::io::ErrorKind::InvalidData)?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    sized(text)?;
    let needs = Shape::of(text).held(text);
    if needs > MOST_HELD {
        return too_much(format!("a proof that takes about {} MiB to check; the limit is {}", needs >> 20, MOST_HELD >> 20));
    }
    let value: Value = read(text)?;
    let mut rest = Same(text.as_bytes());
    let same = serde_json::to_writer(&mut rest, &value).is_ok() && rest.0.is_empty();
    ensure(same, || "a proof, the question or the answer has a field twice, or is written in another way".into())?;
    Ok(value)
}

/// Text that is not copied if it is in the record as it is.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Text<'a>(#[serde(borrow)] Cow<'a, str>);

impl Text<'_> {
    fn is(&self, v: &Value) -> bool {
        v.as_str() == Some(&*self.0)
    }
}

/// A chance, written in the one way in which it is written, and at least 0.
fn chance(text: &Text) -> Checked<Rational> {
    match &*text.0 {
        "0" => Ok(rat_zero()),
        "1" => Ok(rat_one()),
        other => match other.parse::<Rational>() {
            Ok(p) if p > rat_zero() && p.to_string() == other => Ok(p),
            _ => no(format!("`{}` is no chance in its shortest form", other.chars().take(40).collect::<String>())),
        },
    }
}

fn texts(row: Vec<Rational>) -> Vec<Text<'static>> {
    row.into_iter().map(|p| Text(if p == rat_zero() { "0".into() } else { p.to_string().into() })).collect()
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire<'a> {
    #[serde(borrow)]
    name: Text<'a>,
    #[serde(borrow)]
    labels: Vec<Text<'a>>,
}

impl Wire<'_> {
    fn good(&self) -> Checked<()> {
        ensure(!self.name.0.is_empty() && !self.labels.is_empty(), || "a wire has no name or no labels".into())?;
        distinct(self.labels.iter())
    }

    fn is(&self, v: &Value) -> bool {
        self.name.is(&v["name"]) && every(&self.labels, &v["labels"], Text::is)
    }
}

fn distinct<'a>(names: impl Iterator<Item = &'a Text<'a>>) -> Checked<()> {
    let mut all: Vec<_> = names.collect();
    let n = all.len();
    all.sort_unstable();
    all.dedup();
    ensure(all.len() == n, || "a name or a label is there twice".into())
}

/// A list of the same length, in which each one is the same.
fn every<T>(all: &[T], v: &Value, is: impl Fn(&T, &Value) -> bool) -> bool {
    v.as_array().is_some_and(|v| v.len() == all.len() && all.iter().zip(v).all(|(a, v)| is(a, v)))
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Program<'a> {
    Expr(#[serde(borrow)] Tree<'a>),
    Sum(#[serde(borrow)] Sum<'a>),
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Tree<'a> {
    Table(#[serde(borrow)] Table<'a>),
    Then(#[serde(borrow)] Vec<Tree<'a>>),
    Beside(#[serde(borrow)] Vec<Tree<'a>>),
    Pick(#[serde(borrow)] Pick<'a>),
    Repeat(#[serde(borrow)] Repeat<'a>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table<'a> {
    #[serde(borrow)]
    from: Vec<Wire<'a>>,
    #[serde(borrow)]
    to: Vec<Wire<'a>>,
    #[serde(borrow)]
    rows: Vec<Vec<Text<'a>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pick<'a> {
    #[serde(borrow)]
    from: Vec<Wire<'a>>,
    /// The new name and the old one.
    #[serde(borrow)]
    to: Vec<(Text<'a>, Text<'a>)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Repeat<'a> {
    times: u64,
    #[serde(borrow)]
    body: Box<Tree<'a>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum How {
    Maps(Places),
    Classes { map: usize, order: Order },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Places {
    of: Vec<usize>,
    inside: Vec<(usize, Places)>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Order {
    Left,
    Balanced,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Part {
    at: Vec<usize>,
    uses: Vec<usize>,
    proof: usize,
}

#[derive(Deserialize)]
struct Answered {
    answer: Value,
}

/// The number of the block of each point.
struct Map {
    block: Vec<usize>,
    blocks: usize,
}

impl Map {
    fn new(block: Vec<usize>) -> Checked<Self> {
        let mut blocks = 0;
        for &b in &block {
            ensure(b <= blocks, || "the blocks of a map are not numbered as they first appear".into())?;
            blocks = blocks.max(b + 1);
        }
        Ok(Self { block, blocks })
    }

    fn whole(&self) -> bool {
        self.blocks == self.block.len()
    }
}

// ------------------------------------------------------------------ the parts

/// The parts make a tree: every one but the last is used once, by one that comes later and is around it, and
/// those that one uses are next to each other, from left to right. Gives the parts that have each proof.
fn order(parts: &[Part], proofs: usize) -> Checked<Vec<Vec<usize>>> {
    ensure(parts.last().is_some_and(|p| p.at.is_empty()), || "the last part has to be the whole".into())?;
    let (mut used, mut having) = (vec![0; parts.len()], vec![vec![]; proofs]);
    for (k, part) in parts.iter().enumerate() {
        ensure(part.proof < proofs, || format!("part {k} has a proof that is not there"))?;
        having[part.proof].push(k);
        for &u in &part.uses {
            ensure(u < k, || format!("part {k} uses part {u}, which does not come before it"))?;
            used[u] += 1;
            ensure(parts[u].at.len() > part.at.len() && parts[u].at.starts_with(&part.at), || format!("part {u} is not inside of part {k}, which uses it"))?;
        }
        let apart = part.uses.windows(2).all(|two| parts[two[0]].at < parts[two[1]].at && !parts[two[1]].at.starts_with(&parts[two[0]].at));
        ensure(apart, || format!("the parts that part {k} uses are not next to each other from left to right"))?;
    }
    let last = parts.len() - 1;
    ensure(used[last] == 0 && used[..last].iter().all(|&n| n == 1), || "a part is not used exactly once".into())?;
    ensure(having.iter().all(|parts| !parts.is_empty()), || "there is a proof that no part has".into())?;
    Ok(having)
}

/// The answers of the parts inside of one part, by the way that leads to them from there.
#[derive(Default)]
struct Cuts<'a> {
    inside: BTreeMap<&'a [usize], &'a Value>,
    met: usize,
}

impl Cuts<'_> {
    /// If there is a part here, whether `v` is a table without inputs that has its law.
    fn here(&mut self, path: &[usize], v: &Value) -> Option<Checked<()>> {
        let law = &self.inside.get(path)?["table"];
        self.met += 1;
        let same = law["inputs"] == json!([]) && *v == json!({ "table": { "from": [], "to": law["outputs"], "rows": law["rows"] } });
        Some(ensure(same, || "a part in it does not have the law that was proved for it".into()))
    }
}

/// The smaller model.
enum Small<'a> {
    Tree(Tree<'a>),
    Fold(Fold<'a>),
}

/// A place in it.
#[derive(Clone, Copy)]
enum Spot<'s, 'a> {
    Tree(&'s Tree<'a>),
    Whole,
    /// The uses from the first number to before the second, and the name of their sum.
    Uses(usize, usize, &'static str),
}

impl<'a> Small<'a> {
    /// What is at the end of this way, and its output if it has one and no inputs.
    fn at(&self, path: &[usize]) -> Option<(Spot<'_, 'a>, Option<&str>)> {
        match self {
            Small::Tree(tree) => {
                let tree = path.iter().try_fold(tree, |tree, &k| match tree {
                    Tree::Then(all) | Tree::Beside(all) => all.get(k),
                    _ => None,
                })?;
                let (from, to) = (tree.from(), tree.to());
                Some((Spot::Tree(tree), if from.is_empty() && to.len() == 1 { Some(to[0]) } else { None }))
            }
            Small::Fold(fold) => {
                let Some((0, path)) = path.split_first() else { return path.is_empty().then_some((Spot::Whole, Some(&fold.read.name.0))) };
                let (mut lo, mut hi, mut name) = (0, fold.laws.len(), "sum");
                for step in path.chunks(2) {
                    let middle = (hi - lo > 1).then(|| fold.middle(lo, hi))?;
                    match step {
                        [0, 0] => (hi, name) = (middle, "a"),
                        [0, 1] => (lo, name) = (middle, "b"),
                        _ => return None,
                    }
                }
                Some((Spot::Uses(lo, hi, name), Some(name)))
            }
        }
    }

    fn same(&self, spot: Spot<'_, 'a>, v: &Value, cuts: &mut Cuts) -> Checked<()> {
        match (self, spot) {
            (_, Spot::Tree(tree)) => tree.same(v, &mut vec![], cuts),
            (Small::Fold(fold), Spot::Whole) => fold.whole(v, cuts),
            (Small::Fold(fold), Spot::Uses(lo, hi, name)) => fold.same(v, (lo, hi, name), &mut vec![], cuts),
            (Small::Tree(_), _) => no("a tree has no uses"),
        }
    }
}

/// The name of an operation and what it holds.
fn tagged(v: &Value) -> Checked<(&str, &Value)> {
    let mut fields = v.as_object().into_iter().flatten();
    match (fields.next(), fields.next()) {
        (Some((name, inner)), None) => Ok((name, inner)),
        _ => no("an operation is missing"),
    }
}

/// The parts of a `then` or `beside`, which has to have so many.
fn parts<'v>(v: &'v Value, op: &str, many: usize) -> Checked<&'v [Value]> {
    match v[op].as_array() {
        Some(all) if all.len() == many => Ok(all),
        _ => no(format!("there should be a `{op}` with {many} parts")),
    }
}

// ------------------------------------------------------------------ an expression

impl<'a> Tree<'a> {
    /// The wires that it starts from.
    fn from(&self) -> Vec<&Wire<'a>> {
        match self {
            Tree::Table(Table { from, .. }) | Tree::Pick(Pick { from, .. }) => from.iter().collect(),
            Tree::Then(steps) => steps.first().map(Tree::from).unwrap_or_default(),
            Tree::Beside(all) => all.iter().flat_map(Tree::from).collect(),
            Tree::Repeat(r) => r.body.from(),
        }
    }

    /// The names of the wires where it ends.
    fn to(&self) -> Vec<&str> {
        match self {
            Tree::Table(t) => t.to.iter().map(|w| &*w.name.0).collect(),
            Tree::Pick(p) => p.to.iter().map(|(new, _)| &*new.0).collect(),
            Tree::Then(steps) => steps.last().map(Tree::to).unwrap_or_default(),
            Tree::Beside(all) => all.iter().flat_map(Tree::to).collect(),
            Tree::Repeat(r) => r.body.to(),
        }
    }

    /// Whether `v` is this, with a table in place of each part that was cut out.
    fn same(&self, v: &Value, path: &mut Vec<usize>, cuts: &mut Cuts) -> Checked<()> {
        if let Some(cut) = cuts.here(path, v) {
            return cut;
        }
        let (op, inner) = tagged(v)?;
        let wires = |all: &[Wire], v: &Value| every(all, v, Wire::is);
        let (name, same) = match self {
            Tree::Then(all) | Tree::Beside(all) => {
                let name = if matches!(self, Tree::Then(_)) { "then" } else { "beside" };
                for (k, (one, v)) in all.iter().zip(parts(v, name, all.len())?).enumerate() {
                    path.push(k);
                    one.same(v, path, cuts)?;
                    path.pop();
                }
                (name, true)
            }
            Tree::Table(t) => ("table", wires(&t.from, &inner["from"]) && wires(&t.to, &inner["to"]) && every(&t.rows, &inner["rows"], |row, v| every(row, v, Text::is))),
            Tree::Pick(p) => ("pick", wires(&p.from, &inner["from"]) && every(&p.to, &inner["to"], |(new, old), v| every(&[new, old], v, |t, v| t.is(v)))),
            Tree::Repeat(r) => {
                r.body.same(&inner["body"], &mut vec![], &mut Cuts::default())?;
                ("repeat", inner["times"] == json!(r.times))
            }
        };
        ensure(op == name && same, || format!("a `{name}` is another one, or has another number, name or label, at {path:?}"))
    }
}

/// Every table on the blocks of its wires, if that is exact.
fn smaller<'a>(mut tree: Tree<'a>, places: Places, maps: &[Map], question: &Value) -> Checked<(Small<'a>, usize)> {
    let mut walk = Walk { maps, places, wires: tree.from().into_iter().cloned().collect(), nodes: 0, numbers: 0, claims: 0 };
    let inputs = walk.ends(0)?;
    let ends = walk.all(&mut tree, &inputs)?;
    walk.done()?;
    let mut keep: Vec<usize> = inputs.iter().map(|e| e.1).collect();
    for name in question["outputs"].as_array().into_iter().flatten() {
        let found = ends.iter().find(|(new, _)| new.is(name)).map(|e| e.1);
        keep.push(found.ok_or_else(|| Rejected(format!("there is no output {name}")))?);
    }
    for &w in &keep {
        ensure(walk.map(w)?.whole(), || format!("wire {w} is asked for or given, and its map merges labels"))?;
    }
    Ok((Small::Tree(tree), walk.claims + keep.len()))
}

/// The name and the number of a wire at one place. A `pick` can give a wire another name.
type End<'a> = (Text<'a>, usize);

/// Goes through the model as given, numbers its wires, and puts its blocks in the place of each wire.
struct Walk<'m, 'a> {
    maps: &'m [Map],
    places: Places,
    wires: Vec<Wire<'a>>,
    nodes: usize,
    numbers: usize,
    claims: usize,
}

impl<'m, 'a> Walk<'m, 'a> {
    fn map(&self, wire: usize) -> Checked<&'m Map> {
        match self.places.of.get(wire).and_then(|&m| self.maps.get(m)) {
            Some(map) if map.block.len() == self.wires[wire].labels.len() => Ok(map),
            _ => no(format!("wire {wire} has no map for its labels")),
        }
    }

    fn done(&self) -> Checked<()> {
        ensure(self.places.of.len() == self.wires.len(), || "there are maps for wires that do not exist".into())?;
        ensure(self.places.inside.is_empty(), || "there are maps for the inside of something that is no `repeat`".into())
    }

    /// The wires from number `first` on.
    fn ends(&self, first: usize) -> Checked<Vec<End<'a>>> {
        self.wires[first..].iter().try_for_each(Wire::good)?;
        let ends: Vec<End> = self.wires.iter().map(|w| w.name.clone()).zip(0..).skip(first).collect();
        distinct(ends.iter().map(|e| &e.0))?;
        Ok(ends)
    }

    /// The next node, which makes these wires.
    fn make(&mut self, to: Vec<Wire<'a>>) -> Checked<Vec<End<'a>>> {
        let first = self.wires.len();
        self.nodes += 1;
        self.wires.extend(to);
        self.ends(first)
    }

    /// The wires that an operation says it starts from must be the first ones that are there.
    fn starts<'e>(&self, from: &[Wire<'a>], at: &'e [End<'a>]) -> Checked<&'e [End<'a>]> {
        let fits = from.len() <= at.len() && from.iter().zip(at).all(|(w, (name, k))| w.name == *name && w.labels == self.wires[*k].labels);
        ensure(fits, || "an operation starts from other wires than it gets".into())?;
        Ok(&at[..from.len()])
    }

    /// The wires `at` on their blocks.
    fn small(&self, at: &[End<'a>]) -> Checked<Vec<Wire<'a>>> {
        let one = |(name, w): &End<'a>| {
            let map = self.map(*w)?;
            let labels = if map.whole() { self.wires[*w].labels.clone() } else { (0..map.blocks).map(|b| Text(b.to_string().into())).collect() };
            Ok(Wire { name: name.clone(), labels })
        };
        at.iter().map(one).collect()
    }

    /// An operation that takes all the wires `at`.
    fn all(&mut self, tree: &mut Tree<'a>, at: &[End<'a>]) -> Checked<Vec<End<'a>>> {
        let (used, ends) = self.go(tree, at)?;
        ensure(used == at.len(), || "a wire is not used by the next step, not even to forget it".into())?;
        Ok(ends)
    }

    /// Go through one operation that starts at the first of the wires `at`. Gives how many it takes, and where it ends.
    fn go(&mut self, tree: &mut Tree<'a>, at: &[End<'a>]) -> Checked<(usize, Vec<End<'a>>)> {
        let (used, ends) = match tree {
            Tree::Then(steps) => {
                let (first, rest) = steps.split_first_mut().ok_or_else(|| Rejected("`then` needs a step".into()))?;
                let (used, mut now) = self.go(first, at)?;
                for step in rest {
                    now = self.all(step, &now)?;
                }
                (used, now)
            }
            Tree::Beside(all) => {
                let (mut used, mut ends) = (0, vec![]);
                for one in all {
                    let (more, end) = self.go(one, &at[used..])?;
                    used += more;
                    ends.extend(end);
                }
                (used, ends)
            }
            Tree::Pick(p) => {
                let mine = self.starts(&p.from, at)?;
                let one = |(new, old): &(Text<'a>, Text<'a>)| match mine.iter().find(|(name, _)| name == old) {
                    Some((_, w)) if !new.0.is_empty() => Ok((new.clone(), *w)),
                    _ => no("a `pick` takes a wire that is not there, or gives one no name"),
                };
                let ends = p.to.iter().map(one).collect::<Checked<_>>()?;
                p.from = self.small(mine)?;
                (mine.len(), ends)
            }
            Tree::Table(t) => {
                let mine = self.starts(&t.from, at)?;
                let ends = self.make(std::mem::take(&mut t.to))?;
                self.table(&mut t.rows, mine, &ends)?;
                (t.from, t.to) = (self.small(mine)?, self.small(&ends)?);
                (mine.len(), ends)
            }
            Tree::Repeat(r) => {
                let state: Vec<Wire> = r.body.from().into_iter().cloned().collect();
                let mine = self.starts(&state, at)?;
                let ends = self.make(state.clone())?;
                let node = self.nodes - 1;
                let Some(k) = self.places.inside.iter().position(|(n, _)| *n == node) else { return no(format!("there are no maps for the inside of node {node}")) };
                let places = self.places.inside.swap_remove(k).1;
                let mut inner = Walk { maps: self.maps, places, wires: state.clone(), nodes: 0, numbers: self.numbers, claims: self.claims };
                let inputs = inner.ends(0)?;
                let last = inner.all(&mut r.body, &inputs)?;
                // a step ends with the wires it starts from
                ensure(last.len() == state.len() && inner.starts(&state, &last).is_ok(), || format!("the step of node {node} does not end where it starts"))?;
                // the blocks must be the same before the first step, between two steps and after the last
                for (k, (_, w)) in last.iter().enumerate() {
                    let maps = [inner.map(k)?, inner.map(*w)?, self.map(mine[k].1)?, self.map(ends[k].1)?];
                    ensure(maps.iter().all(|m| m.block == maps[0].block), || format!("the state of node {node} does not have the same blocks all the time"))?;
                }
                inner.done()?;
                (self.numbers, self.claims) = (inner.numbers, inner.claims + 1);
                (mine.len(), ends)
            }
        };
        distinct(ends.iter().map(|e| &e.0))?;
        Ok((used, ends))
    }

    /// Every row, added up in each block of outputs, has to be the same for all inputs in the same blocks. Then
    /// there is one row for each block of inputs in their place.
    fn table(&mut self, rows: &mut Vec<Vec<Text<'a>>>, at: &[End<'a>], made: &[End<'a>]) -> Checked<()> {
        let node = self.nodes - 1;
        let maps = |wires: &[End]| wires.iter().map(|e| self.map(e.1)).collect::<Checked<Vec<_>>>();
        let (high, wide) = (maps(at)?, maps(made)?);
        // with many wires this can be more than any number, and then no table has so many rows
        let points = |maps: &[&Map]| maps.iter().fold(1usize, |n, m| n.saturating_mul(m.block.len()));
        let blocks = |maps: &[&Map]| maps.iter().map(|m| m.blocks).product::<usize>();
        // the block of a point, the last wire varying fastest
        let block = |maps: &[&Map], mut x: usize| {
            let (mut b, mut step) = (0, 1);
            for m in maps.iter().rev() {
                b += step * m.block[x % m.block.len()];
                step *= m.blocks;
                x /= m.block.len();
            }
            b
        };
        let columns = points(&wide);
        ensure(rows.len() == points(&high) && rows.iter().all(|row| row.len() == columns), || format!("node {node} has a table of the wrong size"))?;
        self.numbers += rows.len() * columns;
        if self.numbers > MOST_NUMBERS {
            return too_much(format!("more than {MOST_NUMBERS} numbers in tables are not checked"));
        }
        let place: Vec<usize> = (0..columns).map(|y| block(&wide, y)).collect();
        // for each block of inputs its first point, and the totals from there
        let mut small: Vec<Option<(usize, Vec<Rational>)>> = vec![None; blocks(&high)];
        for (x, row) in rows.iter().enumerate() {
            let mut totals = vec![rat_zero(); blocks(&wide)];
            for (p, &b) in row.iter().zip(&place).filter(|(p, _)| p.0 != "0") {
                totals[b] += chance(p)?;
            }
            ensure(totals.iter().sum::<Rational>() == rat_one(), || format!("row {x} of node {node} does not add to 1"))?;
            match &mut small[block(&high, x)] {
                Some((first, old)) => {
                    let other = old.iter().zip(&totals).position(|(a, b)| a != b);
                    ensure(other.is_none(), || {
                        let b = other.unwrap_or(0);
                        format!("rows {first} and {x} of node {node} are in one block, and go to block {b} with {} and {}", old[b], totals[b])
                    })?;
                }
                free => *free = Some((x, totals)),
            }
            self.claims += 1;
        }
        if !high.iter().chain(&wide).all(|m| m.whole()) {
            *rows = small.into_iter().map(|row| texts(row.expect("every block has a point").1)).collect();
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ a sum

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sum<'a> {
    #[serde(borrow)]
    draws: Vec<Vec<Text<'a>>>,
    uses: Vec<usize>,
    #[serde(borrow)]
    reads: Vec<Read<'a>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Read<'a> {
    #[serde(borrow)]
    wire: Wire<'a>,
    of: Vec<usize>,
}

/// A sum on its classes. Its expression is not made, as in a chain it is as deep as there are draws. What is
/// compared with a proof is only as deep as that proof.
struct Fold<'a> {
    /// The law of the class of each use.
    laws: Vec<Vec<Text<'a>>>,
    /// The largest count of all uses before each one, and of all.
    before: Vec<usize>,
    class: Vec<usize>,
    /// The smallest count of each class.
    least: Vec<usize>,
    /// How many classes the counts up to each one have.
    classes: Vec<usize>,
    read: Wire<'a>,
    /// The label of the read for each class.
    says: Vec<usize>,
    order: Order,
}

impl<'a> Fold<'a> {
    fn new(sum: Sum<'a>, map: &Map, order: Order, question: &Value) -> Checked<(Small<'a>, usize)> {
        let draws = sum.draws.iter().map(|law| law.iter().map(chance).collect()).collect::<Checked<Vec<Vec<Rational>>>>()?;
        let bad = draws.iter().position(|law| law.iter().sum::<Rational>() != rat_one());
        ensure(bad.is_none(), || format!("the chances of draw {} do not add to 1", bad.unwrap_or(0)))?;
        let mut again = vec![false; draws.len()];
        for &u in &sum.uses {
            ensure(u < draws.len(), || "a draw is added that is not there".into())?;
            ensure(!std::mem::replace(&mut again[u], true), || format!("draw {u} is added twice. It is one draw, and here it would be two"))?;
        }
        ensure(!sum.uses.is_empty(), || "a sum needs a draw".into())?;
        let before: Vec<usize> = std::iter::once(0).chain(sum.uses.iter().scan(0, |n, &u| { *n += draws[u].len() - 1; Some(*n) })).collect();
        let most = before[sum.uses.len()];
        let class = map.block.clone();
        ensure(class.len() == most + 1, || format!("the classes are not for the counts from 0 to {most}"))?;
        for read in &sum.reads {
            read.wire.good()?;
            ensure(read.of.len() == most + 1 && read.of.iter().all(|&y| y < read.wire.labels.len()), || "a read does not have a label for every count".into())?;
        }
        distinct(sum.reads.iter().map(|r| &r.wire.name))?;
        let asked = sum.reads.into_iter().find(|r| question["outputs"] == json!([r.wire.name.0]));
        let Read { wire: read, of } = asked.ok_or_else(|| Rejected("the question is not about one of the reads".into()))?;

        let mut least = vec![];
        let mut classes = vec![];
        for (count, &c) in class.iter().enumerate() {
            if c == least.len() {
                least.push(count);
            }
            classes.push(least.len());
        }
        let mut next: Vec<Option<(usize, usize)>> = vec![None; map.blocks];
        for (count, &c) in class.iter().enumerate() {
            ensure(of[count] == of[least[c]], || format!("the counts {} and {count} are in one class, and `{}` tells them apart", least[c], read.name.0))?;
            let Some(&after) = class.get(count + 1) else { break };
            let (first, same) = *next[c].get_or_insert((count, after));
            ensure(same == after, || format!("the counts {first} and {count} are in one class, and with 1 more they are not"))?;
        }
        let law = |&u: &usize| {
            let mut out = vec![rat_zero(); classes[draws[u].len() - 1]];
            draws[u].iter().zip(&class).for_each(|(p, &c)| out[c] += p);
            texts(out)
        };
        let laws = sum.uses.iter().map(law).collect();
        let says = least.iter().map(|&count| of[count]).collect();
        let claims = draws.len() + 2 * class.len();
        Ok((Small::Fold(Self { laws, before, class, least, classes, read, says, order }), claims))
    }

    fn middle(&self, lo: usize, hi: usize) -> usize {
        match self.order {
            Order::Left => hi - 1,
            Order::Balanced => lo + (hi - lo).div_ceil(2),
        }
    }

    /// The classes that a sum of these uses can have.
    fn size(&self, lo: usize, hi: usize) -> usize {
        self.classes[self.before[hi] - self.before[lo]]
    }

    fn whole(&self, v: &Value, cuts: &mut Cuts) -> Checked<()> {
        let n = self.laws.len();
        let steps = parts(v, "then", 2)?;
        self.same(&steps[0], (0, n, "sum"), &mut vec![0], cuts)?;
        let last = &steps[1]["table"];
        let same = last["to"].as_array().is_some_and(|to| to.len() == 1 && self.read.is(&to[0]))
            && every(&[("sum", self.size(0, n))], &last["from"], numbered)
            && every(&self.says, &last["rows"], |&y, row| points_at(row, y, self.read.labels.len()));
        ensure(same, || "the last table does not read the classes".into())
    }

    fn same(&self, v: &Value, (lo, hi, name): (usize, usize, &str), path: &mut Vec<usize>, cuts: &mut Cuts) -> Checked<()> {
        if let Some(cut) = cuts.here(path, v) {
            return cut;
        }
        let own = [(name, self.size(lo, hi))];
        if hi - lo == 1 {
            let table = &v["table"];
            let same = table["from"] == json!([]) && every(&own, &table["to"], numbered) && every(&self.laws[lo..hi], &table["rows"], |law, row| every(law, row, Text::is));
            return ensure(same, || format!("the law of use {lo} is not that of its classes"));
        }
        let (middle, steps) = (self.middle(lo, hi), parts(v, "then", 2)?);
        let two = [(lo, middle, "a"), (middle, hi, "b")];
        for (k, (half, v)) in two.iter().zip(parts(&steps[0], "beside", 2)?).enumerate() {
            path.extend([0, k]);
            self.same(v, *half, path, cuts)?;
            path.truncate(path.len() - 2);
        }
        let from = two.map(|(lo, hi, name)| (name, self.size(lo, hi)));
        let gate = &steps[1]["table"];
        // the class of the smallest counts stands for that of all others
        let adds = |x: usize| self.class[self.least[x / from[1].1] + self.least[x % from[1].1]];
        let rows = gate["rows"].as_array().filter(|rows| rows.len() == from[0].1 * from[1].1);
        let same = every(&from, &gate["from"], numbered)
            && every(&own, &gate["to"], numbered)
            && rows.is_some_and(|rows| rows.iter().enumerate().all(|(x, row)| points_at(row, adds(x), own[0].1)));
        ensure(same, || format!("the table that adds the uses {lo} to {hi} is another one"))
    }
}

/// A wire with this name and the labels 0, 1, ..
fn numbered(&(name, size): &(&str, usize), v: &Value) -> bool {
    let labels = v["labels"].as_array().filter(|l| l.len() == size);
    v["name"] == name && labels.is_some_and(|l| l.iter().enumerate().all(|(k, label)| *label == k.to_string().as_str()))
}

/// A row of so many numbers with 1 at one place and 0 everywhere else.
fn points_at(row: &Value, place: usize, size: usize) -> bool {
    let row = row.as_array().filter(|row| row.len() == size);
    row.is_some_and(|row| row.iter().enumerate().all(|(y, p)| *p == if y == place { "1" } else { "0" }))
}
