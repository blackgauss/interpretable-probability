//! Every program on four bits. A and B meet in a gate, C and D meet in another, and the two
//! results meet in the root. The rate of yes is fitted for each value of the root.
//!
//! There are 16 gates for each of the three nodes, so 4,096 programs. Many of them are the same
//! function, and a function and its opposite make the same two groups of inputs, so with fitted
//! rates they predict the same. The search is done in four ways that must agree.
//!
//! The wiring is supplied. That two programs predict the same is proved, by looking at all 16
//! inputs. The counts are written by hand. In two of the three data sets they follow a rule of
//! this very shape, so that these programs do well there says nothing about other data.

use crate::adapters::information;
use crate::program::{apply, Gate};
use crate::record::{refuse, require, structure, Certificate, Code, Graph, Origin, Outcome, Record, Stage, Structure, Written};
use iprob::{rat_f64, rat_int, Information, Rational, Space};
use iprob_symmetry::{Permutation, PermutationGroup, Relation};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;

/// How many inputs there are, and how many rows that makes.
const BITS: usize = 4;
const ROWS: usize = 16;

/// The answers for all 16 rows of the inputs A, B, C and D. The last input changes fastest. The
/// first row is the highest bit, so a smaller number is also a smaller text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Table(pub u16);

impl Table {
    pub fn at(self, row: usize) -> bool {
        self.0 >> (ROWS - 1 - row) & 1 == 1
    }

    pub fn opposite(self) -> Self {
        Self(!self.0)
    }

    /// The smaller of the table and its opposite: the one whose first row is 0. It stands for the
    /// two groups of rows, whatever they are called.
    pub fn key(self) -> Self {
        self.min(self.opposite())
    }

    pub fn text(self) -> String {
        format!("{:016b}", self.0)
    }
}

/// The gates of a program: for A and B, for C and D, and for the root.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Setting {
    pub left: Gate,
    pub right: Gate,
    pub root: Gate,
}

/// The wiring as in `learn_a_program`: inputs 0 to 3, then the results of the nodes.
const NODES: [[usize; 2]; 3] = [[0, 1], [2, 3], [4, 5]];

/// The inputs on all rows at once, in the order of the bits of a [`Table`].
const COLUMNS: [u64; BITS] = [0x00ff, 0x0f0f, 0x3333, 0x5555];

impl Setting {
    pub fn all() -> impl Iterator<Item = Self> {
        (0..4096u16).map(|k| Self { left: (k >> 8) as Gate, right: (k >> 4 & 15) as Gate, root: (k & 15) as Gate })
    }

    /// All rows at once.
    pub fn table(self) -> Table {
        let [a, b, c, d] = COLUMNS;
        Table(apply(self.root, apply(self.left, a, b), apply(self.right, c, d)) as u16)
    }

    /// The root for one row, one gate after the other.
    pub fn value(self, row: usize) -> usize {
        let gate = |gate: Gate, left: usize, right: usize| usize::from(gate >> (2 * left + right) & 1);
        let [a, b, c, d] = [3, 2, 1, 0].map(|k| row >> k & 1);
        gate(self.root, gate(self.left, a, b), gate(self.right, c, d))
    }

    pub fn written(self, rates: &[Rational; 2]) -> Written {
        let gates = vec![self.left, self.right, self.root];
        Written { inputs: BITS, nodes: NODES.to_vec(), gates, rates: rates.each_ref().map(Rational::to_string) }
    }
}

/// The opposite of a gate.
pub fn negate(gate: Gate) -> Gate {
    gate ^ 15
}

/// The gate that does the same when its left side comes in flipped. It is right for every gate,
/// also for one that ignores that side: then nothing changes.
pub fn flip_left(gate: Gate) -> Gate {
    gate >> 2 & 0b0011 | gate << 2 & 0b1100
}

/// The same for the right side.
pub fn flip_right(gate: Gate) -> Gate {
    gate >> 1 & 0b0101 | gate << 1 & 0b1010
}

/// The same program with every node 0 for inputs that are all 0. The last value says whether the
/// root was flipped: then the two rates have to change places.
pub fn settle(mut s: Setting) -> (Setting, bool) {
    if s.left & 1 == 1 {
        (s.left, s.root) = (negate(s.left), flip_left(s.root));
    }
    if s.right & 1 == 1 {
        (s.right, s.root) = (negate(s.right), flip_right(s.root));
    }
    let flipped = s.root & 1 == 1;
    if flipped {
        s.root = negate(s.root);
    }
    (s, flipped)
}

/// Two programs that make the same groups, and which group of one is which of the other.
#[derive(Clone, Debug)]
pub struct Transport {
    pub from: Setting,
    pub to: Setting,
    /// Rate `b` of `from` is rate `blocks[b]` of `to`.
    pub blocks: [usize; 2],
}

impl Transport {
    /// Refuses two programs that make different groups, and a `to` that is not its own key.
    pub fn between(from: Setting, to: Setting) -> Outcome<Self> {
        let blocks = if from.table() == to.table() { [0, 1] } else { [1, 0] };
        let made = Self { from, to, blocks };
        made.check()?;
        Ok(made)
    }

    /// Look at all 16 rows.
    pub fn check(&self) -> Outcome<()> {
        let bad = |what: &str| refuse(Code::BadCertificate, what);
        if self.blocks != [0, 1] && self.blocks != [1, 0] {
            return bad("the two rates do not go to two places");
        }
        if self.to.value(0) != 0 {
            return bad("the representative is not a key: its first row is not 0");
        }
        match (0..ROWS).find(|&row| self.blocks[self.from.value(row)] != self.to.value(row)) {
            Some(row) => bad(&format!("row {row:04b} goes to the wrong rate")),
            None => Ok(()),
        }
    }

    pub fn rates(&self, rates: &[Rational; 2]) -> [Rational; 2] {
        let mut out = rates.clone();
        (0..2).for_each(|b| out[self.blocks[b]] = rates[b].clone());
        out
    }

    fn certificate(&self, rates: &[Rational; 2]) -> Certificate {
        let (from, to) = (self.from.written(rates), self.to.written(&self.rates(rates)));
        Certificate::Transport { from, to, key: self.to.table().text(), blocks: self.blocks }
    }
}

/// How often the answer was no and yes, for each row.
pub type Counts = [[u32; 2]; ROWS];

/// The two rates that fit a table, and how good that is.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub rates: [Rational; 2],
    /// The product of the chances of all answers seen.
    pub score: Rational,
}

pub fn tally(table: Table, counts: &Counts) -> [[u32; 2]; 2] {
    let mut out = [[0; 2]; 2];
    for (row, [no, yes]) in counts.iter().enumerate() {
        let block = &mut out[usize::from(table.at(row))];
        block[0] += no;
        block[1] += yes;
    }
    out
}

/// The product of the chances of all answers if the rates are these.
pub fn score(table: Table, counts: &Counts, rates: &[Rational; 2]) -> Rational {
    let power = |rate: Rational, n: u32| rate.pow(n as i32);
    let blocks = tally(table, counts);
    let each = blocks.iter().zip(rates).map(|([no, yes], rate)| power(rat_int(1) - rate, *no) * power(rate.clone(), *yes));
    each.fold(rat_int(1), |all, one| all * one)
}

/// Fit both rates, with half a count added to yes and to no. This is the same for a table and its
/// opposite with the rates exchanged. A group without rows, or whose rows were never seen, gets
/// 1/2 and does not change the score.
pub fn fit(table: Table, counts: &Counts) -> Fit {
    let rates = tally(table, counts).map(|[no, yes]| Rational::new((2 * yes + 1).into(), (2 * (no + yes) + 2).into()));
    let score = score(table, counts, &rates);
    Fit { rates, score }
}

/// The chance of yes for each row.
pub fn predictions(table: Table, rates: &[Rational; 2]) -> Vec<Rational> {
    (0..ROWS).map(|row| rates[usize::from(table.at(row))].clone()).collect()
}

/// Bits per answer, for people. Nothing is decided by it.
pub fn bits(table: Table, counts: &Counts, rates: &[Rational; 2]) -> f64 {
    let seen: u32 = counts.iter().flatten().sum();
    let loss = |n: u32, rate: f64| if n == 0 { 0.0 } else { -f64::from(n) * rate.log2() };
    let blocks = tally(table, counts);
    let each = blocks.iter().zip(rates).map(|([no, yes], rate)| loss(*no, 1.0 - rat_f64(rate)) + loss(*yes, rat_f64(rate)));
    each.sum::<f64>() / f64::from(seen)
}

/// Which programs a search fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Every one of the 4,096.
    Each,
    /// Make all 4,096, and fit each different truth table once.
    Tables,
    /// Make all 4,096, and fit a truth table and its opposite once.
    Keys,
    /// Take one of each gate and its opposite on every node before putting them together.
    Children,
}

impl Way {
    pub const ALL: [Way; 4] = [Way::Each, Way::Tables, Way::Keys, Way::Children];

    fn name(self) -> &'static str {
        match self {
            Way::Each => "each program",
            Way::Tables => "each truth table",
            Way::Keys => "each pair of groups",
            Way::Children => "gates up to flips first",
        }
    }
}

/// Programs that predict the same, and one that stands for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub table: Table,
    /// The first one in order.
    pub setting: Setting,
    /// How many of the 4,096 programs it stands for. An average over programs needs this.
    pub programs: u32,
}

/// What there is to fit, in order of the tables, and how many programs were made for that.
pub fn entries(way: Way) -> (usize, Vec<Entry>) {
    if way == Way::Each {
        let all: Vec<_> = Setting::all().map(|setting| Entry { table: setting.table(), setting, programs: 1 }).collect();
        return (all.len(), all);
    }
    let mut found: BTreeMap<Table, Entry> = BTreeMap::new();
    let mut made = 0;
    let mut meet = |setting: Setting, programs: u32| {
        made += 1;
        let table = if way == Way::Tables { setting.table() } else { setting.table().key() };
        found.entry(table).or_insert(Entry { table, setting, programs: 0 }).programs += programs;
    };
    if way == Way::Children {
        for setting in settled() {
            // Each node can be flipped or not, and the 8 programs that this makes are different.
            meet(setting, 8);
        }
    } else {
        Setting::all().for_each(|setting| meet(setting, 1));
    }
    (made, found.into_values().collect())
}

/// All programs that [`settle`] leaves as they are: 8 gates on each node are 0 for two zeros.
pub fn settled() -> impl Iterator<Item = Setting> {
    let half = || (0..16).step_by(2);
    half().flat_map(move |left| half().flat_map(move |right| half().map(move |root| Setting { left, right, root })))
}

/// What a search found.
#[derive(Clone, Debug)]
pub struct Found {
    pub made: usize,
    pub fits: usize,
    /// The keys of all programs with the best score.
    pub best: Vec<Table>,
    pub score: Rational,
    /// The first program with the smallest of these keys, and its rates.
    pub chosen: Setting,
    pub rates: [Rational; 2],
    pub predictions: Vec<Rational>,
    /// Making the programs and their keys, and then fitting.
    pub seconds: [f64; 2],
}

/// Fit everything that this way has to fit, and keep the best. Ties go to the smallest key and
/// then to the first program.
pub fn search(way: Way, counts: &Counts) -> Found {
    let start = Instant::now();
    let (made, entries) = entries(way);
    let making = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut best: Option<(Rational, Vec<(Table, Setting)>)> = None;
    for entry in &entries {
        let score = fit(entry.table, counts).score;
        let it = (entry.table.key(), entry.setting);
        match &mut best {
            Some((top, ties)) if score == *top => ties.push(it),
            Some((top, _)) if score < *top => {}
            _ => best = Some((score, vec![it])),
        }
    }
    let (score, mut ties) = best.expect("there are programs");
    ties.sort_unstable();
    let chosen = ties[0].1;
    let rates = fit(chosen.table(), counts).rates;
    let predictions = predictions(chosen.table(), &rates);
    let fitting = start.elapsed().as_secs_f64();
    let mut best: Vec<_> = ties.into_iter().map(|(key, _)| key).collect();
    best.dedup();
    Found { made, fits: entries.len(), best, score, chosen, rates, predictions, seconds: [making, fitting] }
}

/// The same search in all four ways. They have to agree on the best keys, their score and all
/// predictions.
fn compare(counts: &Counts) -> Outcome<Vec<Found>> {
    let found: Vec<_> = Way::ALL.iter().map(|&way| search(way, counts)).collect();
    for (way, one) in Way::ALL.iter().zip(&found) {
        let same = one.best == found[0].best && one.score == found[0].score && one.predictions == found[0].predictions;
        require(same, format!("{} gives another answer than {}", way.name(), Way::Each.name()))?;
    }
    Ok(found)
}

/// Three data sets. They are small, their inputs are not equally common, one row was never seen
/// and some rows got both answers.
pub fn counts(name: &str) -> Option<Counts> {
    Some(match name {
        // Mostly (A or B) and (C or D), which is a program of this shape. 1010 is missing.
        "first" => [
            [4, 0], [2, 0], [1, 1], [3, 0], [2, 0], [0, 3], [1, 2], [0, 1],
            [5, 0], [0, 2], [0, 0], [0, 4], [1, 0], [1, 3], [0, 1], [0, 2],
        ],
        // Mostly (A or B, not both) or (C and D), also of this shape. 0111 is missing.
        "second" => [
            [3, 0], [1, 0], [2, 1], [0, 2], [0, 4], [0, 1], [1, 3], [0, 0],
            [0, 1], [0, 2], [0, 1], [1, 2], [4, 0], [2, 0], [1, 0], [0, 3],
        ],
        // Mostly (A and C) or (B and D). No program of this shape says that. 0011 is missing. The
        // counts stay the same if A and B change places and C and D do too. They were changed by
        // hand until different programs were equally good.
        "crossing" => [
            [5, 0], [2, 0], [2, 0], [0, 0], [1, 0], [0, 3], [5, 0], [1, 2],
            [1, 0], [5, 0], [0, 3], [1, 2], [2, 0], [1, 2], [1, 2], [0, 3],
        ],
        _ => return None,
    })
}

fn known() -> Vec<Structure> {
    vec![
        structure("wiring", Origin::Supplied, "A meets B, C meets D"),
        structure("gates", Origin::Inferred, "the best of all programs of this wiring on these counts"),
        structure("rates", Origin::Inferred, "fitted, with half a count added to each answer"),
        structure("same predictions", Origin::Proved, "all 16 inputs were compared"),
    ]
}

fn texts(numbers: &[Rational]) -> Vec<String> {
    numbers.iter().map(Rational::to_string).collect()
}

fn keys(tables: &[Table]) -> Vec<String> {
    tables.iter().map(|table| table.text()).collect()
}

/// A program that the smaller search never fits: the one with all three gates flipped and the
/// same function as the chosen one, turned around.
pub fn left_out(chosen: Setting) -> Setting {
    let Setting { left, right, root } = chosen;
    Setting { left: negate(left), right: negate(right), root: negate(flip_right(flip_left(root))) }
}

fn searched(id: &str, counts: &Counts) -> Outcome<Record> {
    let found = compare(counts)?;
    // The middle of several times, one after the other.
    let mut seconds = serde_json::Map::new();
    for way in Way::ALL {
        let mut times: Vec<_> = (0..5).map(|_| search(way, counts).seconds).collect();
        times.sort_by(|a, b| (a[0] + a[1]).total_cmp(&(b[0] + b[1])));
        let [making, fitting] = times[2];
        seconds.insert(way.name().into(), json!({ "keys": making, "fits": fitting, "total": making + fitting }));
    }
    let last = &found[3];
    let gone = left_out(last.chosen);
    let transport = Transport::between(gone, last.chosen)?;
    let rates = fit(gone.table(), counts).rates;
    require(transport.rates(&rates) == last.rates, "the rates of the program left out do not fit")?;
    let ways = Way::ALL.iter().zip(&found).map(|(way, one)| json!({ "way": way.name(), "made": one.made, "fits": one.fits }));
    let mut record = Record::new(id, json!({ "counts": counts.as_slice() }));
    record.structure = known();
    record.result = json!({
        "ways": ways.collect::<Vec<_>>(),
        "best": keys(&last.best),
        "score": last.score.to_string(),
        "bits_per_answer": bits(last.chosen.table(), counts, &last.rates),
        "chosen": last.chosen.written(&last.rates),
        "predictions": texts(&last.predictions),
    });
    record.certificates = vec![transport.certificate(&rates)];
    record.cost["seconds"] = Value::Object(seconds);
    Ok(record)
}

/// The two rates of a root that are given and not fitted.
fn quarters() -> [Rational; 2] {
    [1, 3].map(|k| Rational::new(k.into(), 4.into()))
}

/// How many different lists of 16 predictions all programs make together if the rates are fixed.
fn families(rates: &[Rational; 2]) -> usize {
    let all = entries(Way::Tables).1;
    all.iter().map(|entry| predictions(entry.table, rates)).collect::<std::collections::BTreeSet<_>>().len()
}

/// The highest score and all tables that reach it, with rates that are fixed.
fn best_fixed(tables: impl Iterator<Item = Table>, counts: &Counts, rates: &[Rational; 2]) -> (Rational, Vec<Table>) {
    let scored: Vec<_> = tables.map(|table| (score(table, counts, rates), table)).collect();
    let top = scored.iter().map(|(score, _)| score).max().expect("there are tables").clone();
    let mut ties: Vec<_> = scored.into_iter().filter(|(score, _)| *score == top).map(|(_, table)| table).collect();
    ties.sort_unstable();
    ties.dedup();
    (top, ties)
}

/// Rates that are fixed at 1/4 and 3/4. Turning the root around now changes what is predicted, so
/// a program and its opposite have to be kept apart. The gates below can still be flipped.
fn fixed(id: &str) -> Outcome<Record> {
    let rates = quarters();
    // The answers of `first` turned around, so that the best program says yes for the first row
    // and is not its own key.
    let mut counts = counts("first").expect("it is there");
    counts.iter_mut().for_each(|row| row.reverse());
    let every: Vec<_> = entries(Way::Tables).1.into_iter().map(|entry| entry.table).collect();
    // Settled gates below, and all 16 gates at the root.
    let below = || settled().flat_map(|s| [s, Setting { root: negate(s.root), ..s }]);
    let (whole, part) = (best_fixed(every.iter().copied(), &counts, &rates), best_fixed(below().map(Setting::table), &counts, &rates));
    require(whole == part, "flipping only the gates below changes the answer")?;
    let merged = best_fixed(entries(Way::Keys).1.into_iter().map(|entry| entry.table), &counts, &rates);
    let mut different: Vec<_> = below().map(Setting::table).collect();
    different.sort_unstable();
    different.dedup();
    require(different == every, "settled gates do not make every truth table")?;
    let one = whole.1[0];
    let mut record = Record::new(id, json!({ "counts": counts.as_slice(), "rates": texts(&rates) }));
    record.structure = vec![
        structure("wiring", Origin::Supplied, "A meets B, C meets D"),
        structure("rates", Origin::Supplied, "fixed, and not the same for both values of the root"),
        structure("gates", Origin::Inferred, "the best of all programs of this wiring on these counts"),
    ];
    record.result = json!({
        "different_predictions": {
            "fitted rates": entries(Way::Keys).1.len(),
            "fixed at 1/4 and 3/4": families(&rates),
            "fixed at 1/2 and 1/2": families(&[1, 1].map(|k| Rational::new(k.into(), 2.into()))),
        },
        "made_with_root_not_merged": below().count(),
        "best": keys(&whole.1),
        "score": whole.0.to_string(),
        "best_if_merged": keys(&merged.1),
        "score_if_merged": merged.0.to_string(),
        "first_row": { "best": predictions(one, &rates)[0].to_string(), "its opposite": predictions(one.opposite(), &rates)[0].to_string() },
    });
    Ok(record)
}

/// Four places in a ring. What a turn cannot change about four bits is more than how many are on.
fn orbits(id: &str) -> Outcome<Record> {
    let ring = Relation::new(&[0; BITS], (0..BITS).map(|i| (i, (i + 1) % BITS, 1)))?;
    let turn = Permutation::from_cycles(BITS, &[&[0, 1, 2, 3]])?;
    let swap = Permutation::from_cycles(BITS, &[&[0, 1]])?;
    ring.check(&turn)?;
    require(ring.check(&swap).is_err(), "exchanging two neighbours should break the ring")?;
    let group = PermutationGroup::new(BITS, vec![turn.clone()])?;
    let row = |x: usize| [3, 2, 1, 0].map(|k| x >> k & 1);
    let act = |p: &Permutation, x: usize| p.apply(&row(x)).map_or(ROWS, |bits| bits.iter().fold(0, |n, bit| 2 * n + bit));
    let orbits = group.orbits_on(ROWS, act)?;

    // Both as information about the same 16 points, to ask which tells more.
    let bit = |name| Space::new(name, &["0", "1"]);
    let space = bit("a")?.times(&bit("b")?).times(&bit("c")?).times(&bit("d")?);
    let by_orbit = information(&space, &orbits)?;
    let by_count = Information::by(&space, |x| row(x).iter().sum::<usize>());
    let (one, other) = (0b1100, 0b1010);
    let mut record = Record::new(id, json!({ "places": BITS, "edges": "each place to the next, in a ring" }));
    record.structure = vec![
        structure("symmetry", Origin::Supplied, "one step around the ring, written by hand"),
        structure("symmetry holds", Origin::Proved, "every edge was compared"),
    ];
    record.result = json!({
        "orbits_of_places": group.orbits().blocks(),
        "orbits_of_rows": orbits.blocks(),
        "counts_of_rows": by_count.groups(),
        "orbit_tells_count": by_orbit.tells(&by_count)?,
        "count_tells_orbit": by_count.tells(&by_orbit)?,
        "same_count_other_orbit": [format!("{one:04b}"), format!("{other:04b}")],
        "their_orbits": [orbits.ids()[one], orbits.ids()[other]],
        "their_counts": [one.count_ones(), other.count_ones()],
        "orbit_of_each_row": orbits.ids(),
    });
    let graph = Graph { points: vec!["0".into(); BITS], edges: (0..BITS).map(|i| (i, (i + 1) % BITS, "1".into())).collect() };
    // Not from a search, so it does not claim to be complete.
    record.certificates = vec![Certificate::Symmetry {
        graph,
        generators: vec![turn.images().to_vec()],
        orbits: group.orbits().ids().to_vec(),
        unresolved: vec![],
        nodes: 0,
        complete: false,
    }];
    Ok(record)
}

const CASES: [&str; 5] = ["demo/first", "demo/second", "demo/crossing", "demo/fixed", "demo/orbits"];

pub fn cases(_stage: Stage) -> Outcome<Vec<String>> {
    Ok(CASES.map(String::from).into())
}

pub fn run(id: &str) -> Outcome<Record> {
    match id.strip_prefix("demo/") {
        Some("fixed") => fixed(id),
        Some("orbits") => orbits(id),
        Some(name) if counts(name).is_some() => searched(id, &counts(name).expect("it is there")),
        _ => refuse(Code::Malformed, format!("there is no case `{id}`")),
    }
}

/// A gate in words where it has a common name, and as its four outputs where not.
fn gate(gate: Gate, left: &str, right: &str) -> String {
    match gate {
        0b1000 => format!("{left} and {right}"),
        0b1110 => format!("{left} or {right}"),
        0b0110 => format!("{left} differs from {right}"),
        0b0111 => format!("not ({left} and {right})"),
        0b0001 => format!("not ({left} or {right})"),
        0b1001 => format!("{left} is {right}"),
        0b1100 => left.into(),
        0b1010 => right.into(),
        0b0011 => format!("not {left}"),
        0b0101 => format!("not {right}"),
        0b0000 => "never".into(),
        0b1111 => "always".into(),
        _ => format!("[{}] of {left}, {right}", (0..4).map(|k| char::from(b'0' + (gate >> k & 1))).collect::<String>()),
    }
}

fn words(s: Setting) -> String {
    let (left, right) = (gate(s.left, "A", "B"), gate(s.right, "C", "D"));
    gate(s.root, &format!("({left})"), &format!("({right})"))
}

/// The whole demonstration, as text.
pub fn show() -> Outcome<()> {
    println!("Four bits, A to D. A and B meet in a gate, C and D meet in another, and the two results");
    println!("meet in the root. The rate of yes is fitted for each value of the root.\n");
    let count = |way| entries(way).1.len();
    println!("  {:>5}  settings of the three gates", count(Way::Each));
    println!("  {:>5}  different functions of the four bits", count(Way::Tables));
    println!("  {:>5}  different ways to put the 16 inputs in two groups\n", count(Way::Keys));
    for name in ["first", "second", "crossing"] {
        let counts = counts(name).expect("it is there");
        let record = run(&format!("demo/{name}"))?;
        let found = search(Way::Children, &counts);
        println!("Data set `{name}`, {} answers. Every way below finds the same best groups and predictions.", counts.iter().flatten().sum::<u32>());
        println!("  {:<24} {:>8} {:>6} {:>10} {:>10} {:>10}", "", "programs", "fits", "keys, ms", "fits, ms", "both, ms");
        for one in record.result["ways"].as_array().expect("it is a list") {
            let way = one["way"].as_str().expect("it is a name");
            let ms = |what: &str| 1e3 * record.cost["seconds"][way][what].as_f64().unwrap_or(f64::NAN);
            println!("  {way:<24} {:>8} {:>6} {:>10.3} {:>10.3} {:>10.3}", whole(&one["made"]), whole(&one["fits"]), ms("keys"), ms("fits"), ms("total"));
        }
        println!("  best: {}, {:.4} bits for each answer", words(found.chosen), record.result["bits_per_answer"].as_f64().unwrap_or(f64::NAN));
        println!("  chance of yes in its two groups of inputs: {}", found.rates.each_ref().map(Rational::to_string).join(" and "));
        println!("  equally good ways to put the inputs in two groups: {}", found.best.len());
        for table in &found.best {
            println!("    {}", table.text());
        }
        let gone = left_out(found.chosen);
        let transport = Transport::between(gone, found.chosen)?;
        let rates = fit(gone.table(), &counts).rates;
        println!("  never fitted: {}", words(gone));
        println!("    its rates {} go to places {} and {}, which gives {}\n", rates.each_ref().map(Rational::to_string).join(" and "), transport.blocks[0], transport.blocks[1], transport.rates(&rates).each_ref().map(Rational::to_string).join(" and "));
    }
    println!("The last way needs no search for symmetries. It is a plain fact about gates that are free:");
    println!("a gate can be flipped if the gate above it is changed to match. Nearly all of the time is");
    println!("saved by not fitting the same groups twice, which a list of what was fitted does as well.\n");

    let record = run("demo/fixed")?;
    let r = &record.result;
    println!("With rates fixed at 1/4 and 3/4 there are {} different predictions, not {}. The best", r["different_predictions"]["fixed at 1/4 and 3/4"], r["different_predictions"]["fitted rates"]);
    println!("score is {:.3e}. Treating opposites as the same would find {:.3e} at most.", number(&r["score"]), number(&r["score_if_merged"]));
    println!("With both rates fixed at 1/2, all programs predict the same: {}.\n", r["different_predictions"]["fixed at 1/2 and 1/2"]);

    let record = run("demo/orbits")?;
    let r = &record.result;
    println!("Four places in a ring, which may be turned. All four places are in one orbit. The 16 rows");
    println!("of bits have {} orbits, but only {} counts: 1100 and 1010 have the same count and cannot be", r["orbits_of_rows"], r["counts_of_rows"]);
    println!("turned into each other. So the count forgets something that a turn keeps.");
    Ok(())
}

/// An exact number from a record, to show it.
fn number(text: &Value) -> f64 {
    text.as_str().and_then(|text| text.parse::<Rational>().ok()).map_or(f64::NAN, |q| rat_f64(&q))
}

/// A count from a record, to show it.
fn whole(count: &Value) -> u64 {
    count.as_u64().unwrap_or(u64::MAX)
}

/// Everything that the demonstration rests on, on every program.
pub fn check() -> Outcome<String> {
    for s in Setting::all() {
        let table = s.table();
        require((0..ROWS).all(|row| usize::from(table.at(row)) == s.value(row)), format!("two ways to evaluate {s:?} differ"))?;
        let (to, flipped) = settle(s);
        let transport = Transport::between(s, to)?;
        require(settle(to) == (to, false), format!("{to:?} is not settled"))?;
        require(to.table() == table.key(), format!("the key of {s:?} is wrong"))?;
        require(flipped == (transport.blocks == [1, 0]), format!("the rates of {s:?} go to the wrong places"))?;
    }
    let sizes = Way::ALL.map(entries).map(|(made, entries)| (made, entries.len()));
    require(sizes == [(4096, 4096), (4096, 520), (4096, 260), (512, 260)], format!("wrong counts: {sizes:?}"))?;
    let (all, few) = (entries(Way::Keys).1, entries(Way::Children).1);
    let same = all.iter().zip(&few).all(|(a, b)| (a.table, a.programs) == (b.table, b.programs));
    require(same, "the gates up to flips do not stand for the same programs")?;
    for id in CASES {
        run(id)?;
    }
    // Counts that nobody planned, some of them with many rows that were never seen.
    let mut g = crate::data::random(0, crate::data::Stream::Search);
    for k in 0..20 {
        let most = [1, 3, 6][k % 3];
        let counts: Counts = std::array::from_fn(|_| [0; 2].map(|_| rand::Rng::random_range(&mut g, 0..=most)));
        compare(&counts)?;
    }
    Ok("4096 settings, 520 functions, 260 pairs of groups, 512 programs made. All 4096 maps between rates hold, and four searches agree on 23 data sets".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whole_check_passes() {
        check().unwrap();
    }

    #[test]
    fn a_table_is_written_in_the_order_of_the_inputs() {
        // A, passed on by the first gate and by the root.
        let a = Setting { left: 0b1100, right: 0, root: 0b1100 };
        assert_eq!(a.table().text(), "0000000011111111");
        // (A and B) and (C and D) is yes only in the last row.
        assert_eq!(Setting { left: 8, right: 8, root: 8 }.table().text(), "0000000000000001");
        assert_eq!(Table(0x8001).key(), Table(0x7ffe));
        assert_eq!([flip_left(0b1100), flip_right(0b1100), flip_left(0b0001), flip_right(0b0001)], [0b0011, 0b1100, 0b0100, 0b0010]);
    }

    #[test]
    fn a_wrong_map_or_key_is_refused() {
        let from = Setting { left: 14, right: 14, root: 7 };
        let good = Transport::between(from, settle(from).0).unwrap();
        assert_eq!(good.blocks, [1, 0]);
        for blocks in [[0, 1], [0, 0], [1, 1], [1, 2]] {
            assert_eq!(Transport { blocks, ..good.clone() }.check().unwrap_err().code, Code::BadCertificate);
        }
        // Every change of one gate that is another function, and a representative that is no key.
        for bit in 0..4 {
            for to in [Setting { left: good.to.left ^ 1 << bit, ..good.to }, Setting { right: good.to.right ^ 1 << bit, ..good.to }, Setting { root: good.to.root ^ 1 << bit, ..good.to }] {
                assert_eq!(Transport { to, ..good.clone() }.check().is_ok(), to.table() == good.to.table());
            }
        }
        assert!(Transport::between(settle(from).0, from).is_err());
    }

    #[test]
    fn the_fit_is_the_same_for_the_opposite() {
        let counts = counts("first").unwrap();
        for entry in entries(Way::Tables).1 {
            let (one, other) = (fit(entry.table, &counts), fit(entry.table.opposite(), &counts));
            assert_eq!(one.score, other.score);
            assert_eq!([&one.rates[0], &one.rates[1]], [&other.rates[1], &other.rates[0]]);
        }
        // A constant has one group. The other rate is 1/2 and does not count.
        let constant = fit(Table(0), &counts);
        assert_eq!(constant.rates[1], Rational::new(1.into(), 2.into()));
        assert_eq!(constant.score, score(Table(0), &counts, &[constant.rates[0].clone(), rat_int(0)]));
    }

    #[test]
    fn an_average_over_programs_needs_how_many_there_are() {
        // Every program counts the same before the data, and then by its score.
        let counts = counts("second").unwrap();
        let average = |list: &[(Table, u32)]| {
            let (mut total, mut sums) = (rat_int(0), vec![rat_int(0); ROWS]);
            for (table, programs) in list {
                let Fit { rates, score } = fit(*table, &counts);
                let weight = score * rat_int(i64::from(*programs));
                predictions(*table, &rates).iter().zip(&mut sums).for_each(|(p, sum)| *sum += p * &weight);
                total += weight;
            }
            sums.into_iter().map(|sum| sum / &total).collect::<Vec<_>>()
        };
        let few = entries(Way::Children).1;
        assert_eq!(few.iter().map(|entry| entry.programs).sum::<u32>(), 4096);
        let every: Vec<_> = Setting::all().map(|s| (s.table(), 1)).collect();
        assert_eq!(average(&few.iter().map(|e| (e.table, e.programs)).collect::<Vec<_>>()), average(&every));
        assert_ne!(average(&few.iter().map(|e| (e.table, 1)).collect::<Vec<_>>()), average(&every));
    }

    #[test]
    fn the_data_sets_are_what_the_demonstration_needs() {
        let mut best = vec![];
        for name in ["first", "second", "crossing"] {
            let counts = counts(name).unwrap();
            assert_eq!(counts.iter().filter(|row| **row == [0, 0]).count(), 1);
            assert!(counts.iter().any(|[no, yes]| *no > 0 && *yes > 0));
            best.push(search(Way::Children, &counts).best);
        }
        assert_ne!(best[0], best[1]);
        assert!(best[2].len() > 1, "a data set with a tie is needed");
        // What the comments on the data sets say about their rules.
        let table = |rule: fn([bool; 4]) -> bool| {
            Table((0..ROWS).fold(0, |bits, row| bits << 1 | u16::from(rule([3, 2, 1, 0].map(|k| row >> k & 1 == 1)))))
        };
        assert_eq!(best[0], [table(|[a, b, c, d]| (a || b) && (c || d))]);
        assert_eq!(best[1], [table(|[a, b, c, d]| a != b || c && d)]);
        let crossing = table(|[a, b, c, d]| a && c || b && d).key();
        assert!(entries(Way::Keys).1.iter().all(|entry| entry.table != crossing));
        let fixed = fixed("demo/fixed").unwrap().result;
        assert_ne!(fixed["score"], fixed["score_if_merged"]);
        assert_eq!(fixed["different_predictions"], json!({ "fitted rates": 260, "fixed at 1/4 and 3/4": 520, "fixed at 1/2 and 1/2": 1 }));
        assert_eq!(fixed["made_with_root_not_merged"], 1024);
    }

    #[test]
    fn turning_a_ring_keeps_more_than_the_count() {
        let r = orbits("demo/orbits").unwrap().result;
        assert_eq!([&r["orbits_of_places"], &r["orbits_of_rows"], &r["counts_of_rows"]], [&json!(1), &json!(6), &json!(5)]);
        assert_eq!([&r["orbit_tells_count"], &r["count_tells_orbit"]], [&json!(true), &json!(false)]);
    }
}
