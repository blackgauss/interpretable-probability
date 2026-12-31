//! What a case is called, who may make it, the model and question it stands for, and ways to answer it that
//! have nothing to do with the compiler.
//!
//! A case is `FAMILY/SHAPE/nSIZE/sSEED/ASK`, such as `tree/mod8/n1024/s900/parity`. Only the program
//! and the question go to the compiler. The module is called `cases`, as `fixtures` is the one of
//! `compile_exactly`, which the tests of the old files need under that name.
//!
//! | family | shapes | size | questions |
//! |---|---|---|---|
//! | `four` | `plain`, `moved` with a quarter of row b moved from b to d | 4 states | `in_ab`, `in_a`, `which` |
//! | `tree` | `mod8`: numbers are added modulo 8, and every wire has its own order of labels. `even`: the same with one order for all, so equal gates share a table | leaves | `parity`, `mod4`, `mod8` |
//! | | `planted`: tables without chance that keep hidden pairs of blocks and are no sums. `noisy`: the same with chances | leaves | `block`, `root` |
//! | | `random`: any table without chance | leaves | `parity`, `mod4`, `mod8` of the place of the label |
//! | | `comb`: like `mod8`, but every gate adds one leaf to all the leaves before it, so the tree is as deep as it is long | leaves | `parity`, `mod4`, `mod8` |
//! | `sum` | `coins`, `shared` where the first draw is used once more | draws | `parity`, `seven` for at least 7, `count` |
//! | `chain` | 16 equal steps that keep 4 hidden blocks. `blocks`: rows of one block have other zeros. `support`: there are no zeros. `nearly`: `blocks` with 1/1000003 moved in one row | states | `block` for one of the blocks, `state` |
//! | `wide` | `coins`: next to each other and nothing else | draws | `first`, `all`, which is too much to write down |
//!
//! What a case knows and no compiler gets is in [`Case::hidden`]. Only [`Direct::Residues`] uses it.
//!
//! **Seeds.** 0 is for what has no chance in it. Seeds from [`FREE`] on are for tests, pilots and
//! timings. The seeds under `confirm` in `manifest.json` are refused by [`Case::random`] until that says
//! `"frozen": true`, and that is the only place where a seed becomes random numbers.

use crate::expr::{wire, Expr, Flat, Op, What, Wire};
use crate::plan::{digits, refuse, Answer, Code, Counts, Meter, Named, Outcome, Question, Size, Q};
use crate::record::Program;
use crate::structural::{ReadOut, Sum};
use crate::work::Work;
use iprob::{rat_int, Arrow, Rational};
use iprob_symmetry::Partition;
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const FREE: u64 = 900;

/// The place in this list is part of what makes the random numbers, so add new ones at the end.
pub const SHAPES: [(&str, &str, &[&str]); 14] = [
    ("four", "plain", &["in_ab", "in_a", "which"]),
    ("four", "moved", &["in_ab", "in_a", "which"]),
    ("tree", "mod8", &["parity", "mod4", "mod8"]),
    ("tree", "planted", &["block", "root"]),
    ("tree", "random", &["parity", "mod4", "mod8"]),
    ("sum", "coins", &["parity", "seven", "count"]),
    ("sum", "shared", &["parity", "seven", "count"]),
    ("chain", "blocks", &["block", "state"]),
    ("chain", "support", &["block", "state"]),
    ("chain", "nearly", &["block", "state"]),
    ("tree", "even", &["parity", "mod4", "mod8"]),
    ("tree", "noisy", &["block", "root"]),
    ("wide", "coins", &["first", "all"]),
    ("tree", "comb", &["parity", "mod4", "mod8"]),
];

/// The largest size of each family. Anything above is refused before a number is drawn.
const LARGEST: [(&str, usize); 5] = [("four", 4), ("tree", 1 << 13), ("sum", 1 << 13), ("chain", 512), ("wide", 1 << 12)];
/// Steps of a chain.
const STEPS: u64 = 16;

/// What is fixed before the full run. It is built into the program.
pub fn manifest() -> Outcome<Value> {
    Ok(serde_json::from_str(include_str!("manifest.json"))?)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub id: String,
    pub family: &'static str,
    pub shape: &'static str,
    pub size: usize,
    pub seed: u64,
    pub ask: &'static str,
}

/// All that a compiler gets.
#[derive(Clone, Debug)]
pub struct Given {
    pub program: Program,
    pub question: Question,
}

impl Case {
    pub fn read(id: &str) -> Outcome<Self> {
        let number = |text: &str, sign: char| text.strip_prefix(sign).and_then(|n| n.parse::<u64>().ok());
        if let [family, shape, size, seed, ask] = id.split('/').collect::<Vec<_>>()[..] {
            let known = SHAPES.iter().find(|s| (s.0, s.1) == (family, shape));
            if let (Some(&(family, shape, asks)), Some(size @ 1..), Some(seed)) = (known, number(size, 'n'), number(seed, 's')) {
                if let Some(ask) = asks.iter().find(|a| **a == ask) {
                    let case = Self { id: format!("{family}/{shape}/n{size}/s{seed}/{ask}"), family, shape, size: size as usize, seed, ask };
                    // one name for one case
                    if case.id == id {
                        return Ok(case);
                    }
                }
            }
        }
        refuse(Code::Malformed, format!("there is no case `{id}`"))
    }

    /// No error if random numbers may be made for this case now.
    pub fn allowed(&self) -> Outcome<()> {
        if self.seed >= FREE || (self.family == "four" && self.seed == 0) {
            return Ok(());
        }
        let manifest = manifest()?;
        if manifest["frozen"] == json!(true) && listed(&manifest["confirm"])?.contains(&self.id) {
            return Ok(());
        }
        refuse(Code::Unsupported, format!("`{}` is kept back: the manifest is not frozen, or does not have it", self.id))
    }

    /// The random numbers of the model. All questions about one model get the same ones. `stream` 0 is for
    /// the model, and every other one for new laws.
    fn random(&self, stream: u64) -> Outcome<ChaCha8Rng> {
        self.allowed()?;
        let place = SHAPES.iter().position(|s| (s.0, s.1) == (self.family, self.shape)).expect("it was read") as u64;
        let mut g = ChaCha8Rng::seed_from_u64(self.seed * 1_000 + place);
        g.set_stream(stream);
        Ok(g)
    }

    pub fn make(&self) -> Outcome<Given> {
        let program = self.build()?.0;
        let all = || (0..self.size).map(|k| format!("w{k}")).collect::<Vec<_>>();
        let question = match self.ask {
            "first" => Question::about(&["w0"]),
            "all" => Question::about(&all().iter().map(String::as_str).collect::<Vec<_>>()),
            ask => Question::about(&[ask]),
        };
        Ok(Given { program, question })
    }

    /// For trees of numbers: the number that each label of each leaf stands for, from left to right.
    pub fn hidden(&self) -> Outcome<Vec<Vec<usize>>> {
        Ok(self.build()?.1)
    }

    fn build(&self) -> Outcome<(Program, Vec<Vec<usize>>)> {
        let most = LARGEST.iter().find(|l| l.0 == self.family).expect("it was read").1;
        if self.size > most {
            return refuse(Code::TooLarge, format!("`{}` has at most size {most}", self.family));
        }
        let n = self.size;
        let expr = match (self.family, self.shape) {
            ("four", shape) if n == 4 && self.seed == 0 => four(shape == "moved")?,
            ("tree", "mod8" | "even" | "comb") => return adding(n, self.shape, &mut self.random(0)?).map(|(e, hidden)| (Program::Expr(e), hidden)),
            ("tree", shape) => blocks(n, shape, &mut self.random(0)?)?,
            ("chain", shape) if n >= 8 => chain(n, shape, &mut self.random(0)?)?,
            ("sum", shape) => return Ok((Program::Sum(coins(n, shape == "shared", &mut self.random(0)?)?), vec![])),
            ("wide", _) => {
                let g = &mut self.random(0)?;
                Expr::beside((0..n).map(|k| Expr::state(&crate::expr::bit(&format!("w{k}")), &coin(g))).collect::<Outcome<_>>()?)?
            }
            _ => return refuse(Code::Malformed, format!("there is no `{}/{}` with n{n} and s{}", self.family, self.shape, self.seed)),
        };
        Ok((Program::Expr(expr), vec![]))
    }

    /// New laws for all draws of the model, the `k`th ones, in the order of [`laws`]. The rest stays as it is.
    pub fn others(&self, k: u64, sizes: &[usize]) -> Outcome<Vec<Vec<Rational>>> {
        let mut g = self.random(k + 1)?;
        Ok(sizes.iter().map(|&n| if n == 2 { coin(&mut g) } else { law(n, &mut g) }).collect())
    }
}

/// The names of all cases of a part of the manifest. Naming a case does not make it.
pub fn listed(part: &Value) -> Outcome<Vec<String>> {
    let mut out = vec![];
    for (shape, some) in part.as_object().into_iter().flatten() {
        let all = |field: &str| some[field].as_array().cloned().unwrap_or_default();
        for size in all("sizes") {
            for seed in all("seeds") {
                for ask in all("asks") {
                    out.push(format!("{shape}/n{size}/s{seed}/{}", ask.as_str().unwrap_or("?")));
                }
            }
        }
    }
    out.iter().try_for_each(|id| Case::read(id).map(drop))?;
    Ok(out)
}

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

/// A table without chance: for each point of `from` the point of `to`.
fn function(from: &[Wire], to: &[Wire], f: impl Fn(usize) -> usize) -> Outcome<Expr> {
    let points = |wires: &[Wire]| wires.iter().map(|w| w.size()).product::<usize>();
    let row = |x| (0..points(to)).map(|y| rat_int((f(x) == y) as i64)).collect();
    Expr::table(from, to, &(0..points(from)).map(row).collect::<Vec<_>>())
}

// ------------------------------------------------------------------ four states

/// Four states, the same step twice, and one table that says three things about the state.
pub fn four(moved: bool) -> Outcome<Expr> {
    let state = wire("state", &["a", "b", "c", "d"])?;
    let quarters = |row: [i64; 4]| row.map(|n| r(n, 4)).to_vec();
    let b = if moved { [0, 2, 0, 2] } else { [0, 3, 0, 1] };
    let step = Expr::table(&[state.clone()], &[state.clone()], &[[2, 1, 1, 0], b, [1, 0, 2, 1], [0, 1, 0, 3]].map(quarters))?;
    let says = [wire("in_ab", &["no", "yes"])?, wire("in_a", &["no", "yes"])?, wire("which", &["a", "b", "c", "d"])?];
    Expr::then(vec![
        Expr::state(&state, &[r(1, 2), r(1, 4), r(1, 8), r(1, 8)])?,
        Expr::repeat(step, 2)?,
        function(&[state], &says, |x| 8 * usize::from(x < 2) + 4 * usize::from(x < 1) + x)?,
    ])
}

// ------------------------------------------------------------------ trees

/// A tree over the leaves `0..leaves`, written branch by branch: `then [beside [left, right], gate]`. So no
/// more than two wires are ever next to each other. The left branch ends at a wire `a` and the right one at `b`,
/// at every height, and the root at `root`. Wires in different branches can have the same name, and two gates with equal
/// tables can share one. `leaf` gets the place of a leaf and its wire. `gate` gets the two wires it reads
/// and the one it makes, and is called for every branch from left to right, inner ones first.
///
/// The left branch has the larger half if the number of leaves is odd. For a `comb` it has all leaves but one.
pub fn tree(leaves: usize, comb: bool, labels: &[&str], leaf: &mut impl FnMut(usize, &Wire) -> Outcome<Expr>, gate: &mut impl FnMut(&[Wire], &Wire) -> Outcome<Expr>) -> Outcome<Expr> {
    struct Make<'a, L, G> {
        comb: bool,
        labels: &'a [&'a str],
        leaf: &'a mut L,
        gate: &'a mut G,
    }
    impl<L: FnMut(usize, &Wire) -> Outcome<Expr>, G: FnMut(&[Wire], &Wire) -> Outcome<Expr>> Make<'_, L, G> {
        fn under(&mut self, from: usize, to: usize, name: &str) -> Outcome<Expr> {
            let end = wire(name, self.labels)?;
            if to - from == 1 {
                return (self.leaf)(from, &end);
            }
            let middle = if self.comb { to - 1 } else { from + (to - from).div_ceil(2) };
            let parts = vec![self.under(from, middle, "a")?, self.under(middle, to, "b")?];
            let two = [wire("a", self.labels)?, wire("b", self.labels)?];
            Expr::then(vec![Expr::beside(parts)?, (self.gate)(&two, &end)?])
        }
    }
    if leaves == 0 {
        return refuse(Code::Malformed, "a tree needs a leaf");
    }
    Make { comb, labels, leaf, gate }.under(0, leaves, "root")
}

type Random = ChaCha8Rng;

/// Chances with an odd bottom, before they are made shorter. So no half of the labels has the chance 1/2: a single leaf that is even as
/// often as odd would make every sum so, whatever the others are, and then 1/2 is right for many wrong reasons.
/// The same holds for the numbers modulo 4.
fn law(n: usize, g: &mut Random) -> Vec<Rational> {
    loop {
        let weights: Vec<i64> = (0..n).map(|_| g.random_range(1..16)).collect();
        let total: i64 = weights.iter().sum();
        if total % 2 == 1 {
            return weights.iter().map(|&w| r(w, total)).collect();
        }
    }
}

/// A draw of two values that is not even, for the same reason.
fn coin(g: &mut Random) -> Vec<Rational> {
    loop {
        let under = g.random_range(3..18);
        let yes = g.random_range(1..under);
        if 2 * yes != under {
            return vec![r(under - yes, under), r(yes, under)];
        }
    }
}

/// `total` balls thrown at `n` places.
fn balls(n: usize, total: usize, g: &mut Random) -> Vec<i64> {
    let mut at = vec![0; n];
    (0..total).for_each(|_| at[g.random_range(0..n)] += 1);
    at
}

/// `n` places in blocks of random sizes, each with at least one place, in a random order.
fn hide(n: usize, blocks: usize, g: &mut Random) -> Vec<usize> {
    let sizes = balls(blocks, n - blocks, g);
    let mut of: Vec<usize> = sizes.iter().enumerate().flat_map(|(b, &more)| vec![b; 1 + more as usize]).collect();
    of.shuffle(g);
    of
}

fn numbered(name: &str, letter: &str, n: usize) -> Outcome<Wire> {
    let labels: Vec<String> = (0..n).map(|k| format!("{letter}{k}")).collect();
    wire(name, &labels.iter().map(String::as_str).collect::<Vec<_>>())
}

/// What the labels of the wires of a tree stand for: first of the two inputs of a gate, then of its output.
type Senses<'a> = [&'a [usize]; 3];

/// A [`tree`] of wires with eight labels, where each wire has something that its labels stand for. `sense` makes that up for
/// every wire, and `gate` makes a table from it. Also gives what the labels of the leaves and of the root stand for.
fn grown(leaves: usize, comb: bool, g: &mut Random, sense: impl Fn(&mut Random) -> Vec<usize>, mut gate: impl FnMut(Senses, &[Wire], &Wire, &mut Random) -> Outcome<Expr>) -> Outcome<(Expr, Vec<Vec<usize>>, Vec<usize>)> {
    let names: Vec<String> = (0..8).map(|k| format!("v{k}")).collect();
    // The wires that are made and not read yet. Branches are made from left to right and inner ones first,
    // so the last two are those of the next gate.
    let open = std::cell::RefCell::new((g, Vec::<Vec<usize>>::new()));
    let mut all = vec![];
    let mut leaf = |_: usize, end: &Wire| {
        let (g, open) = &mut *open.borrow_mut();
        all.push(sense(g));
        open.push(all[all.len() - 1].clone());
        Expr::state(end, &law(8, g))
    };
    let mut gate = |two: &[Wire], end: &Wire| {
        let (g, open) = &mut *open.borrow_mut();
        let (b, a) = (open.pop().expect("a branch was made"), open.pop().expect("a branch was made"));
        let out = sense(g);
        let table = gate([&a, &b, &out], two, end, g);
        open.push(out);
        table
    };
    let expr = tree(leaves, comb, &names.iter().map(String::as_str).collect::<Vec<_>>(), &mut leaf, &mut gate)?;
    let root = open.borrow_mut().1.pop().expect("the root was made");
    Ok((expr, all, root))
}

/// The root of a tree is read by one table that says all three things.
fn residues(all: Expr, number: &[usize]) -> Outcome<Expr> {
    let says = [numbered("parity", "", 2)?, numbered("mod4", "", 4)?, numbered("mod8", "", 8)?];
    let last = function(all.to(), &says, |x| (number[x] % 2) * 32 + (number[x] % 4) * 8 + number[x])?;
    Expr::then(vec![all, last])
}

/// Numbers from 0 to 7, added up modulo 8. If the shape is not `even`, every wire has its own order of labels, so a label
/// says nothing, and no two gates need to have the same table.
fn adding(leaves: usize, shape: &str, g: &mut Random) -> Outcome<(Expr, Vec<Vec<usize>>)> {
    let even = shape == "even";
    let order = |g: &mut Random| {
        let mut order: Vec<usize> = (0..8).collect();
        if !even {
            order.shuffle(g);
        }
        order
    };
    let mut same: BTreeMap<String, Expr> = BTreeMap::new();
    let gate = |[a, b, out]: Senses, two: &[Wire], end: &Wire, _: &mut Random| {
        if let Some(table) = same.get(&end.name()) {
            return Ok(table.clone());
        }
        let place = |v: usize| out.iter().position(|&o| o == v).expect("every number has a label");
        let table = function(two, std::slice::from_ref(end), |x| place((a[x / 8] + b[x % 8]) % 8))?;
        if even {
            same.insert(end.name(), table.clone());
        }
        Ok(table)
    };
    let (all, hidden, root) = grown(leaves, shape == "comb", g, order, gate)?;
    Ok((residues(all, &root)?, hidden))
}

/// Gates that are no sums. For `random` a gate is any table without chance. For the others every wire has
/// two hidden blocks of random sizes, and the block of the output depends on the blocks of the inputs, on both of them, by a
/// rule of its own for each gate. Which label of the block it is depends on more.
fn blocks(leaves: usize, shape: &str, g: &mut Random) -> Outcome<Expr> {
    if shape == "random" {
        let gate = |_: Senses, two: &[Wire], end: &Wire, g: &mut Random| {
            let to: Vec<usize> = (0..64).map(|_| g.random_range(0..8)).collect();
            function(two, std::slice::from_ref(end), |x| to[x])
        };
        let (all, _, root) = grown(leaves, false, g, |_| (0..8).collect(), gate)?;
        return residues(all, &root);
    }
    let gate = |[a, b, out]: Senses, two: &[Wire], end: &Wire, g: &mut Random| {
        // how likely block 1 is, in 16ths
        let rule = loop {
            let rule = [0; 4].map(|_| if shape == "planted" { 16 * g.random_range(0..2) } else { g.random_range(1..16) });
            if rule[..2] != rule[2..] && (rule[0], rule[2]) != (rule[1], rule[3]) {
                break rule;
            }
        };
        let row = |x: usize| {
            let one = rule[2 * a[x / 8] + b[x % 8]];
            let mut row = vec![rat_int(0); 8];
            for (block, share) in [(0, 16 - one), (1, one)] {
                let own: Vec<usize> = (0..8).filter(|&y| out[y] == block).collect();
                let balls = if shape == "planted" { balls(own.len(), 1, g) } else { balls(own.len(), 16, g) };
                let all: i64 = balls.iter().sum();
                own.iter().zip(balls).for_each(|(&y, n)| row[y] = r(share * n, 16 * all));
            }
            row
        };
        Expr::table(two, std::slice::from_ref(end), &(0..64).map(row).collect::<Vec<_>>())
    };
    let (all, _, root) = grown(leaves, false, g, |g| hide(8, 2, g), gate)?;
    let says = [wire("block", &["no", "yes"])?, numbered("root", "v", 8)?];
    let last = function(all.to(), &says, |x| 8 * root[x] + x)?;
    Expr::then(vec![all, last])
}

// ------------------------------------------------------------------ chains and sums

/// One state that takes the same step [`STEPS`] times.
fn chain(n: usize, shape: &str, g: &mut Random) -> Outcome<Expr> {
    const BLOCKS: usize = 4;
    let block = hide(n, BLOCKS, g);
    let own: Vec<Vec<usize>> = (0..BLOCKS).map(|b| (0..n).filter(|&x| block[x] == b).collect()).collect();
    // `total` balls, with at least one everywhere if there are to be no zeros
    let least = usize::from(shape == "support");
    let share = |n: usize, total: usize, g: &mut Random| balls(n, total - least * n, g).iter().map(|&b| r(b + least as i64, total as i64)).collect::<Vec<_>>();
    let between: Vec<Vec<Rational>> = (0..BLOCKS).map(|_| share(BLOCKS, 16, g)).collect();
    let mut rows = vec![vec![rat_int(0); n]; n];
    for (x, row) in rows.iter_mut().enumerate() {
        for (own, all) in own.iter().zip(&between[block[x]]) {
            own.iter().zip(share(own.len(), if least == 1 { 4 * n } else { 16 }, g)).for_each(|(&y, part)| row[y] = all * part);
        }
    }
    if shape == "nearly" {
        let small = r(1, 1_000_003);
        let x = own.iter().find(|b| b.len() > 1).expect("there are more states than blocks")[0];
        let from = (0..n).find(|&y| rows[x][y] > small).expect("a row adds up to 1");
        let to = (0..n).find(|&y| block[y] != block[from]).expect("there are other blocks");
        rows[x][from] -= &small;
        rows[x][to] += &small;
    }
    let state = numbered("now", "s", n)?;
    let one = std::slice::from_ref(&state);
    let says = [wire("block", &["no", "yes"])?, numbered("state", "s", n)?];
    Expr::then(vec![Expr::state(&state, &law(n, g))?, Expr::repeat(Expr::table(one, one, &rows)?, STEPS)?, function(one, &says, |x| n * usize::from(block[x] == 0) + x)?])
}

/// A count of draws that are 0 or 1, each with a chance of its own. If `again`, the first draw counts twice.
fn coins(draws: usize, again: bool, g: &mut Random) -> Outcome<Sum> {
    let most = draws + usize::from(again);
    let read = |name: &str, labels: Vec<String>, of: &dyn Fn(usize) -> usize| ReadOut { wire: Named { name: name.into(), labels }, of: (0..=most).map(of).collect() };
    let words = |all: &[&str]| all.iter().map(|w| w.to_string()).collect();
    Sum {
        draws: (0..draws).map(|_| coin(g).into_iter().map(Q).collect()).collect(),
        uses: (0..draws).chain(again.then_some(0)).collect(),
        reads: vec![
            read("parity", words(&["0", "1"]), &|c| c % 2),
            read("seven", words(&["no", "yes"]), &|c| usize::from(c >= 7)),
            read("count", (0..=most).map(|c| c.to_string()).collect(), &|c| c),
        ],
    }
    .checked()
}

// ------------------------------------------------------------------ other laws

/// The laws of all draws of a model, in the order in which they are written.
pub fn laws(program: &Program) -> Vec<Vec<Rational>> {
    match program {
        Program::Expr(expr) => expr.flat().nodes.iter().filter(|n| n.from.is_empty()).filter_map(|n| if let What::Table(t) = &n.what { Some(t.at(0).to_vec()) } else { None }).collect(),
        Program::Sum(sum) => sum.draws.iter().map(|law| law.iter().map(|p| p.0.clone()).collect()).collect(),
    }
}

/// The same expression with other laws. All tables with inputs are shared.
pub fn with_laws(expr: &Expr, laws: &mut impl Iterator<Item = Vec<Rational>>) -> Outcome<Expr> {
    match expr.op() {
        Op::Then(parts) => Expr::then(parts.iter().map(|p| with_laws(p, laws)).collect::<Outcome<_>>()?),
        Op::Beside(parts) => Expr::beside(parts.iter().map(|p| with_laws(p, laws)).collect::<Outcome<_>>()?),
        Op::Table(_) if expr.from().is_empty() => match laws.next() {
            Some(law) => Expr::table(&[], expr.to(), &[law]),
            None => refuse(Code::Malformed, "there are too few laws"),
        },
        _ => Ok(expr.clone()),
    }
}

// ------------------------------------------------------------------ ways that share nothing with the compiler

/// Exact numbers, so that one evaluator can work in fractions and in whole numbers. Asking a fraction whether it is
/// equal to a new zero is slow, so nobody does that here.
pub trait Number: Clone {
    fn zero() -> Self;
    fn is_zero(&self) -> bool;
    fn is_one(&self) -> bool;
    fn times(&self, other: &Self) -> Self;
    fn plus(&mut self, other: &Self);
}

impl Number for Rational {
    fn zero() -> Self {
        rat_int(0)
    }
    fn is_zero(&self) -> bool {
        self.numer().sign() == Sign::NoSign
    }
    fn is_one(&self) -> bool {
        self.numer() == self.denom()
    }
    fn times(&self, other: &Self) -> Self {
        self * other
    }
    fn plus(&mut self, other: &Self) {
        *self += other;
    }
}

/// Only for numbers that are known to fit. See [`Held::law`] and [`Both::send`].
impl Number for u128 {
    fn zero() -> Self {
        0
    }
    fn is_zero(&self) -> bool {
        *self == 0
    }
    fn is_one(&self) -> bool {
        *self == 1
    }
    fn times(&self, other: &Self) -> Self {
        self * other
    }
    fn plus(&mut self, other: &Self) {
        *self += other;
    }
}

impl Number for BigInt {
    fn zero() -> Self {
        0.into()
    }
    fn is_zero(&self) -> bool {
        self.sign() == Sign::NoSign
    }
    fn is_one(&self) -> bool {
        self.bits() == 1 && self.sign() == Sign::Plus
    }
    fn times(&self, other: &Self) -> Self {
        self * other
    }
    fn plus(&mut self, other: &Self) {
        *self += other;
    }
}

/// Whole numbers, and what all of them are to be divided by.
fn whole<'a>(numbers: impl Iterator<Item = &'a Rational> + Clone) -> (Vec<BigInt>, BigInt) {
    let under = numbers.clone().fold(BigInt::from(1), |c, x| if x.denom().is_one() || c == *x.denom() || c.is_multiple_of(x.denom()) { c } else { c.lcm(x.denom()) });
    (numbers.map(|x| if *x.denom() == under { x.numer().clone() } else { x.numer() * (&under / x.denom()) }).collect(), under)
}

/// For every point of the inputs the outputs that can come out, without zeros.
pub type Rows<T> = Vec<Vec<(usize, T)>>;

/// One table that leads to what is asked, with only the output that is used.
pub struct Table {
    from: Vec<usize>,
    to: usize,
    /// Among the outputs of the table, and how many there are of each.
    output: usize,
    sizes: Vec<usize>,
    arrow: Arc<Arrow>,
    times: u64,
}

impl Table {
    fn rows(&self) -> Rows<Rational> {
        let after: usize = self.sizes[self.output + 1..].iter().product();
        let row = |row: &Vec<Rational>| {
            let mut out: Vec<(usize, Rational)> = vec![];
            for (y, p) in row.iter().enumerate().filter(|(_, p)| !p.is_zero()) {
                let y = y / after % self.sizes[self.output];
                match out.iter_mut().find(|o| o.0 == y) {
                    Some(old) => old.1 += p,
                    None => out.push((y, p.clone())),
                }
            }
            out
        };
        self.arrow.kernel().rows().iter().map(row).collect()
    }

    /// The same in whole numbers.
    fn whole(&self) -> (Rows<BigInt>, BigInt) {
        let rows = self.rows();
        let (values, under) = whole(rows.iter().flatten().map(|(_, p)| p));
        let mut values = values.into_iter();
        (rows.iter().map(|row| row.iter().map(|&(y, _)| (y, values.next().expect("as many"))).collect()).collect(), under)
    }

    fn wide(&self) -> usize {
        self.sizes[self.output]
    }
}

/// The tables between the draws and the one wire that is asked for. Every wire is read at most once, so all wires
/// that are there at the same time are independent, and one law for each is enough.
pub struct Path {
    /// For each draw that is needed its place in [`laws`] and its wire.
    draws: Vec<(usize, usize)>,
    tables: Vec<Table>,
    asked: usize,
    wires: usize,
    name: Named,
}

impl Path {
    fn new(expr: &Expr, question: &Question) -> Outcome<Self> {
        let no = |why: &str| refuse(Code::Unsupported, format!("the direct ways are for {why}"));
        let flat = expr.flat();
        let [asked] = expr.places(question)?[..] else { return no("one output") };
        let asked = flat.outputs[asked];
        let (mut draws, mut tables) = (vec![], vec![]);
        let mut need = vec![false; flat.wires.len()];
        need[asked] = true;
        let mut draw = flat.nodes.iter().filter(|n| n.from.is_empty()).count();
        for node in flat.nodes.iter().rev() {
            draw -= usize::from(node.from.is_empty());
            let used: Vec<usize> = (0..node.to.len()).filter(|&k| need[node.to[k]]).collect();
            let [output] = used[..] else {
                if used.is_empty() {
                    continue;
                }
                return no("tables with one output that is used");
            };
            if node.from.is_empty() && node.to.len() == 1 {
                draws.push((draw, node.to[0]));
                continue;
            }
            for &w in &node.from {
                if std::mem::replace(&mut need[w], true) {
                    return no("wires that are read once");
                }
            }
            let (arrow, times) = match &node.what {
                What::Table(arrow) => (arrow.clone(), 1),
                What::Repeat(body, times) => match body.op() {
                    Op::Table(arrow) if body.to().len() == 1 => (arrow.clone(), *times),
                    _ => return no("steps that are one table with one wire"),
                },
            };
            tables.push(Table { from: node.from.clone(), to: node.to[output], output, sizes: node.to.iter().map(|&w| flat.wires[w].size()).collect(), arrow, times });
        }
        if flat.inputs > 0 {
            return no("models without inputs");
        }
        draws.reverse();
        tables.reverse();
        Ok(Self { draws, tables, asked, wires: flat.wires.len(), name: Named { name: question.outputs[0].clone(), labels: labels(&flat.wires[asked]) } })
    }
}

impl Path {
    /// What `make` gives for each table. A table that is there many times, by its place in memory, is looked at once, as the
    /// compiler does it too.
    fn once<T>(&self, make: impl Fn(&Table) -> T) -> Vec<Arc<T>> {
        let mut made: BTreeMap<(*const Arrow, usize), Arc<T>> = BTreeMap::new();
        self.tables.iter().map(|t| made.entry((Arc::as_ptr(&t.arrow), t.output)).or_insert_with(|| Arc::new(make(t))).clone()).collect()
    }
}

fn labels(wire: &Wire) -> Vec<String> {
    (0..wire.size()).map(|k| wire.label(k)).collect()
}

fn answered(wire: &Named, row: Vec<Rational>) -> Answer {
    Answer::Table { inputs: vec![], outputs: vec![wire.clone()], rows: vec![row.into_iter().map(Q).collect()] }
}

/// Send the laws of the inputs through a table. Zeros are skipped, and nothing is multiplied by 1.
fn push<T: Number>(rows: &Rows<T>, inputs: &[&[T]], wide: usize, meter: &mut Counts) -> Vec<T> {
    let times = |a: &T, b: &T, meter: &mut Counts| match (a.is_one(), b.is_one()) {
        (true, _) => b.clone(),
        (_, true) => a.clone(),
        _ => {
            meter.multiplications += 1;
            a.times(b)
        }
    };
    meter.nodes += 1;
    meter.hold(wide);
    let mut out = vec![T::zero(); wide];
    let sizes: Vec<usize> = inputs.iter().map(|l| l.len()).collect();
    let mut at = vec![0; sizes.len()];
    for (x, row) in rows.iter().enumerate() {
        if x > 0 {
            // the next point, the last input first
            for (v, n) in at.iter_mut().zip(&sizes).rev() {
                *v = (*v + 1) % n;
                if *v > 0 {
                    break;
                }
            }
        }
        if inputs.iter().zip(&at).any(|(law, &v)| law[v].is_zero()) {
            continue;
        }
        let first = std::borrow::Cow::Borrowed(&inputs[0][at[0]]);
        let p = inputs[1..].iter().zip(&at[1..]).fold(first, |p, (law, &v)| std::borrow::Cow::Owned(times(&p, &law[v], meter)));
        for (y, q) in row {
            meter.additions += u64::from(!out[*y].is_zero());
            out[*y].plus(&times(&p, q, meter));
        }
    }
    out
}

/// The chances of one wire as whole numbers and what they are to be divided by, in 128 bits for as long as that is enough.
pub enum Held {
    Short(Vec<u128>, u128),
    Long(Vec<BigInt>, BigInt),
}

impl Held {
    /// A law, added up in the blocks of its draw if there is a map. No total is over the bottom, as a law adds up to 1.
    fn law(law: &[Rational], map: Option<&Partition>) -> Self {
        let wide = map.map_or(law.len(), Partition::blocks);
        let place = |v: usize| map.map_or(v, |m| m.ids()[v]);
        let short = || -> Option<Self> {
            let parts = law.iter().map(|p| Some((u64::try_from(p.numer()).ok()?, u64::try_from(p.denom()).ok()?))).collect::<Option<Vec<_>>>()?;
            let under = parts.iter().try_fold(1u64, |c, &(_, d)| if c % d == 0 { Some(c) } else { c.checked_mul(d / c.gcd(&d)) })?;
            let mut out = vec![0; wide];
            parts.iter().enumerate().for_each(|(v, (p, d))| out[place(v)] += u128::from(p * (under / d)));
            Some(Self::Short(out, under.into()))
        };
        short().unwrap_or_else(|| {
            let (tops, under) = whole(law.iter());
            let mut out = vec![BigInt::zero(); wide];
            tops.iter().enumerate().for_each(|(v, p)| out[place(v)] += p);
            Self::Long(out, under)
        })
    }

    fn long(self) -> (Vec<BigInt>, BigInt) {
        match self {
            Self::Short(tops, under) => (tops.into_iter().map(BigInt::from).collect(), under.into()),
            Self::Long(tops, under) => (tops, under),
        }
    }
}

/// One table in 128 bits, if it fits, and as it is in `whole`.
pub struct Both {
    short: Option<(Rows<u128>, u128)>,
    long: (Rows<BigInt>, BigInt),
}

impl Both {
    fn new(table: &Table) -> Self {
        let long = table.whole();
        let row = |row: &Vec<(usize, BigInt)>| row.iter().map(|(y, p)| Some((*y, u128::try_from(p).ok()?))).collect::<Option<Vec<_>>>();
        let short = long.0.iter().map(row).collect::<Option<_>>().zip(u128::try_from(&long.1).ok());
        Self { short, long }
    }

    /// Send the laws of one or two wires through the table. All totals together are the product of the bottoms, so nothing is too long if that
    /// product is not.
    fn send(&self, inputs: Vec<Held>, wide: usize) -> Held {
        let short = self.short.as_ref().and_then(|(rows, under)| {
            let all = inputs.iter().map(|i| if let Held::Short(tops, under) = i { Some((&tops[..], *under)) } else { None }).collect::<Option<Vec<_>>>()?;
            let under = all.iter().try_fold(*under, |a, i| a.checked_mul(i.1))?;
            Some(Held::Short(pairs(rows, all[0].0, all.get(1).map_or(&[1], |i| i.0), wide), under))
        });
        short.unwrap_or_else(|| {
            let all: Vec<_> = inputs.into_iter().map(Held::long).collect();
            let one = [BigInt::from(1)];
            let under = all.iter().fold(self.long.1.clone(), |a, i| a * &i.1);
            Held::Long(pairs(&self.long.0, &all[0].0, all.get(1).map_or(&one, |i| &i.0), wide), under)
        })
    }
}

/// [`push`] for two inputs, without a meter and without a copy where there is nothing to multiply.
fn pairs<T: Number>(rows: &Rows<T>, a: &[T], b: &[T], wide: usize) -> Vec<T> {
    let mut out = vec![T::zero(); wide];
    for (row, (x, y)) in rows.iter().zip(a.iter().flat_map(|x| b.iter().map(move |y| (x, y)))) {
        if x.is_zero() || y.is_zero() || row.is_empty() {
            continue;
        }
        let p = x.times(y);
        for (o, q) in row {
            if q.is_one() { out[*o].plus(&p) } else { out[*o].plus(&p.times(q)) }
        }
    }
    out
}

/// Ways to answer a question that share no code with the compiler or its checks but the model itself. Each is made once
/// for a model and a question and then gets the laws of all draws, so new laws need no new tables.
pub enum Direct {
    /// All ways in which the draws and tables can come out, one after the other. Only for tiny models.
    Enumerate(Program, Question),
    /// The ordinary evaluator of a tree: one law for each wire, with full tables, in fractions.
    Tree(Path, Vec<Arc<Rows<Rational>>>),
    /// The same in whole numbers, with one bottom for each wire. With maps, each law is first added up within the blocks of its draw.
    Whole(Path, Vec<Arc<(Rows<BigInt>, BigInt)>>, Option<Vec<Partition>>),
    /// The same with numbers of 128 bits for as long as they fit. It was made after the full run, to see what the gain of the
    /// maps is worth if a product is cheap, and it counts nothing.
    Short(Path, Vec<Arc<Both>>, Option<Vec<Partition>>),
    /// `Arrow::then`, table by table.
    Compose(Path, Vec<Arrow>),
    /// For a chain: what the end says about each start, worked out once in whole numbers. Then an answer is one sum.
    Ahead(Path, Vec<Vec<BigInt>>, BigInt),
    /// The law of a count, one draw after the other in whole numbers.
    Count(Count),
}

/// A count that may start again: from `tail` on it is only known modulo `period`.
pub struct Count {
    /// For each draw that is used its place in [`laws`], and what each of its values adds.
    draws: Vec<(usize, Vec<usize>)>,
    tail: usize,
    period: usize,
    /// The label of each count that is told apart.
    read: Vec<usize>,
    name: Named,
}

impl Count {
    fn at(&self, count: usize) -> usize {
        if count < self.tail + self.period { count } else { self.tail + (count - self.tail) % self.period }
    }

    /// The smallest tail and period, with a period of at most `most`, for which the read is the same for equal counts. A period
    /// is given up as soon as it cannot be better than what is there, so this takes a few looks at the read.
    fn shortest(read: &[usize], most: usize) -> (usize, usize) {
        let mut best = (read.len(), 1);
        for period in 1..=most {
            if period >= best.0 + best.1 {
                break;
            }
            let tail = (0..read.len().saturating_sub(period)).rev().find(|&c| read[c] != read[c + period]).map_or(0, |c| c + 1);
            if tail + period < best.0 + best.1 {
                best = (tail, period);
            }
        }
        best
    }
}

/// How often each draw is used. A draw that is used twice is still one draw.
fn how_often(sum: &Sum) -> Vec<(usize, usize)> {
    let mut times = BTreeMap::new();
    sum.uses.iter().for_each(|&k| *times.entry(k).or_insert(0) += 1);
    times.into_iter().collect()
}

impl Direct {
    /// Everything that can be done before the laws are known. `hidden` is only for `residues`: see [`Case::hidden`].
    pub fn new(way: &str, case: &Case, program: &Program, question: &Question, hidden: &[Vec<usize>]) -> Outcome<Self> {
        let no = || refuse(Code::Unsupported, format!("`{way}` is not a way for `{}`", case.id));
        if way == "enumerate" {
            return Ok(Self::Enumerate(program.clone(), question.clone()));
        }
        let expr = match program {
            Program::Expr(expr) => expr,
            Program::Sum(sum) => {
                let names: Vec<String> = sum.reads.iter().map(|r| r.wire.name.clone()).collect();
                let [k] = question.places(&names)?[..] else { return no() };
                let ReadOut { wire, of } = &sum.reads[k];
                let (tail, period) = match way {
                    "count" => (of.len(), 1),
                    "capped" => Count::shortest(of, 1),
                    "wrapped" => Count::shortest(of, usize::MAX),
                    "residues" if case.ask == "parity" => (0, 2),
                    _ => return no(),
                };
                let draws = how_often(sum).into_iter().map(|(k, times)| (k, (0..sum.draws[k].len()).map(|v| v * times).collect())).collect();
                return Ok(Self::Count(Count { draws, tail, period, read: of[..of.len().min(tail + period)].to_vec(), name: wire.clone() }));
            }
        };
        if way == "residues" {
            let Some(n) = [("parity", 2), ("mod4", 4), ("mod8", 8)].iter().find(|a| a.0 == case.ask).map(|a| a.1).filter(|_| ["mod8", "even", "comb"].contains(&case.shape)) else { return no() };
            let draws = hidden.iter().cloned().enumerate().collect();
            let name = Named { name: case.ask.into(), labels: (0..n).map(|k| k.to_string()).collect() };
            return Ok(Self::Count(Count { draws, tail: 0, period: n, read: (0..n).collect(), name }));
        }
        let path = Path::new(expr, question)?;
        Ok(match way {
            "tree" => {
                let rows = path.once(Table::rows);
                Self::Tree(path, rows)
            }
            "whole" => {
                let rows = path.once(Table::whole);
                Self::Whole(path, rows, None)
            }
            "short" => Self::short(path, None)?,
            "compose" => {
                let one = |t: &Table| -> Outcome<Arrow> { Ok(if t.sizes.len() == 1 { (*t.arrow).clone() } else { t.arrow.then(&Arrow::wires(t.arrow.target(), &[t.output])?)? }) };
                let arrows = path.tables.iter().map(one).collect::<Outcome<_>>()?;
                Self::Compose(path, arrows)
            }
            "ahead" => {
                if path.draws.len() != 1 || path.tables.is_empty() || path.tables.iter().any(|t| t.from.len() != 1) {
                    return no();
                }
                let (values, under) = ahead(&path);
                Self::Ahead(path, values, under)
            }
            _ => return no(),
        })
    }

    fn short(path: Path, maps: Option<Vec<Partition>>) -> Outcome<Self> {
        if path.tables.iter().any(|t| t.from.is_empty() || t.from.len() > 2) {
            return refuse(Code::Unsupported, "this way is for tables with one or two inputs");
        }
        let tables = path.once(Both::new);
        Ok(Self::Short(path, tables, maps))
    }

    /// The evaluator `whole`, or `short`, for a smaller model, with the map of each draw.
    pub fn on_blocks(small: &Expr, maps: Vec<Partition>, question: &Question, short: bool) -> Outcome<Self> {
        let path = Path::new(small, question)?;
        if short {
            return Self::short(path, Some(maps));
        }
        let rows = path.once(Table::whole);
        Ok(Self::Whole(path, rows, Some(maps)))
    }

    /// The meter holds what is worked out here and not the laws, which are given, as `finite` counts it too.
    pub fn run(&self, laws: &[Vec<Rational>], meter: &mut Counts, work: &mut Work) -> Outcome<Answer> {
        Ok(match self {
            Self::Enumerate(program, question) => enumerate(program, question, laws, work)?,
            Self::Tree(path, tables) => {
                let (mut wires, mut made) = (vec![vec![]; path.wires], vec![true; path.wires]);
                path.draws.iter().for_each(|&(k, w)| (wires[w], made[w]) = (laws[k].clone(), false));
                for (table, rows) in path.tables.iter().zip(tables) {
                    for _ in 0..table.times {
                        let new = push(rows, &table.from.iter().map(|&w| &wires[w][..]).collect::<Vec<_>>(), table.wide(), meter);
                        table.from.iter().filter(|&&w| std::mem::replace(&mut made[w], true)).for_each(|&w| meter.release(wires[w].len()));
                        // the next step starts where this one ended
                        wires[if table.times > 1 { table.from[0] } else { table.to }] = new;
                    }
                    if table.times > 1 {
                        wires[table.to] = std::mem::take(&mut wires[table.from[0]]);
                    }
                    table.from.iter().for_each(|&w| wires[w] = vec![]);
                }
                answered(&path.name, std::mem::take(&mut wires[path.asked]))
            }
            Self::Whole(path, tables, maps) => {
                let (mut wires, mut made) = (vec![(vec![], BigInt::from(1)); path.wires], vec![true; path.wires]);
                for &(k, w) in &path.draws {
                    let (law, under) = whole(laws[k].iter());
                    let small = maps.as_ref().map(|maps| {
                        let mut small = vec![BigInt::zero(); maps[k].blocks()];
                        law.iter().zip(maps[k].ids()).for_each(|(p, &b)| small[b] += p);
                        small
                    });
                    (wires[w], made[w]) = ((small.unwrap_or(law), under), false);
                }
                for (table, (rows, under)) in path.tables.iter().zip(tables.iter().map(|t| &**t)) {
                    let mut inputs: Vec<(Vec<BigInt>, BigInt)> = table.from.iter().map(|&w| std::mem::take(&mut wires[w])).collect();
                    for _ in 0..table.times {
                        let new = push(rows, &inputs.iter().map(|l| &l.0[..]).collect::<Vec<_>>(), table.wide(), meter);
                        // after the first step the only input is one that was made here
                        table.from.iter().zip(&inputs).filter(|(&w, _)| std::mem::replace(&mut made[w], true)).for_each(|(_, l)| meter.release(l.0.len()));
                        inputs = vec![(new, inputs.iter().fold(under.clone(), |a, l| a * &l.1))];
                    }
                    wires[table.to] = inputs.pop().expect("there is a step");
                }
                fractions(&path.name, &wires[path.asked].0, &wires[path.asked].1)
            }
            Self::Short(path, tables, maps) => {
                let mut wires: Vec<Option<Held>> = (0..path.wires).map(|_| None).collect();
                for &(k, w) in &path.draws {
                    wires[w] = Some(Held::law(&laws[k], maps.as_ref().map(|maps| &maps[k])));
                }
                for (table, both) in path.tables.iter().zip(tables) {
                    let mut inputs: Vec<Held> = table.from.iter().map(|&w| wires[w].take().expect("it was made")).collect();
                    for _ in 0..table.times {
                        inputs = vec![both.send(inputs, table.wide())];
                    }
                    wires[table.to] = inputs.pop();
                }
                let (tops, under) = wires[path.asked].take().expect("it was made").long();
                fractions(&path.name, &tops, &under)
            }
            Self::Compose(path, arrows) => {
                let mut wires: Vec<Option<Arrow>> = vec![None; path.wires];
                for &(k, w) in &path.draws {
                    let at = path.tables.iter().zip(arrows).find_map(|(t, a)| Some((a, t.from.iter().position(|&f| f == w)?)));
                    let space = match at {
                        Some((arrow, at)) if arrow.source().factors() > 1 => Arrow::wires(arrow.source(), &[at])?.target().clone(),
                        Some((arrow, _)) => arrow.source().clone(),
                        None => return refuse(Code::Unsupported, "nothing reads this draw, so there is nothing to compose"),
                    };
                    wires[w] = Some(Arrow::state(&space, &laws[k])?);
                }
                for (table, arrow) in path.tables.iter().zip(arrows) {
                    let mut inputs = table.from.iter().map(|&w| wires[w].take().expect("it was made"));
                    let first = inputs.next().expect("it has an input");
                    let mut law = inputs.try_fold(first, |a, b| a.beside(&b))?;
                    for _ in 0..table.times {
                        meter.compose();
                        law = law.then(arrow)?;
                    }
                    wires[table.to] = Some(law);
                }
                answered(&path.name, wires[path.asked].take().expect("it was made").at(0).to_vec())
            }
            Self::Ahead(path, values, under) => {
                let (law, bottom) = whole(laws[path.draws[0].0].iter());
                let mut out = vec![BigInt::zero(); path.name.labels.len()];
                for (p, row) in law.iter().zip(values).filter(|(p, _)| !p.is_zero()) {
                    for (total, q) in out.iter_mut().zip(row).filter(|(_, q)| !q.is_zero()) {
                        meter.multiplications += 1;
                        *total += p * q;
                    }
                }
                fractions(&path.name, &out, &(bottom * under))
            }
            Self::Count(count) => {
                let (mut law, mut under) = (vec![BigInt::from(1)], BigInt::from(1));
                meter.hold(law.len());
                for (k, adds) in &count.draws {
                    let (next, bottom) = whole(laws[*k].iter());
                    let most = adds.iter().max().expect("a draw has a value");
                    let mut out = vec![BigInt::zero(); (law.len() + most).min(count.tail + count.period)];
                    meter.hold(out.len());
                    for (c, p) in law.iter().enumerate().filter(|(_, p)| !p.is_zero()) {
                        for (add, q) in adds.iter().zip(&next).filter(|(_, q)| !q.is_zero()) {
                            meter.multiplications += 1;
                            meter.additions += 1;
                            out[count.at(c + add)] += p * q;
                        }
                    }
                    meter.release(law.len());
                    (law, under) = (out, under * bottom);
                }
                let mut out = vec![BigInt::zero(); count.name.labels.len()];
                law.iter().zip(&count.read).for_each(|(p, &y)| out[y] += p);
                fractions(&count.name, &out, &under)
            }
        })
    }
}

fn fractions(name: &Named, tops: &[BigInt], under: &BigInt) -> Answer {
    answered(name, tops.iter().map(|x| Rational::new(x.clone(), under.clone())).collect())
}

/// What the end of a chain says about each start. Steps are done one by one going back, or by squaring if that takes fewer products.
fn ahead(path: &Path) -> (Vec<Vec<BigInt>>, BigInt) {
    let dense = |rows: &Rows<BigInt>, wide: usize| -> Vec<Vec<BigInt>> {
        let one = |row: &Vec<(usize, BigInt)>| {
            let mut out = vec![BigInt::zero(); wide];
            row.iter().for_each(|(y, p)| out[*y] = p.clone());
            out
        };
        rows.iter().map(one).collect()
    };
    let product = |a: &[Vec<BigInt>], b: &[Vec<BigInt>]| -> Vec<Vec<BigInt>> {
        let row = |row: &Vec<BigInt>| {
            let mut out = vec![BigInt::zero(); b[0].len()];
            for (p, next) in row.iter().zip(b).filter(|(p, _)| !p.is_zero()) {
                out.iter_mut().zip(next).filter(|(_, q)| !q.is_zero()).for_each(|(t, q)| *t += p * q);
            }
            out
        };
        a.iter().map(row).collect()
    };
    let last = path.name.labels.len();
    let mut said: Option<Vec<Vec<BigInt>>> = None;
    let mut under = BigInt::from(1);
    for table in path.tables.iter().rev() {
        let (rows, bottom) = table.whole();
        let step = dense(&rows, table.wide());
        under *= bottom.pow(table.times as u32);
        let after = |step: &[Vec<BigInt>], said: Option<Vec<Vec<BigInt>>>| said.map_or_else(|| step.to_vec(), |s| product(step, &s));
        let squares = u64::from(table.times.max(1).ilog2());
        if (squares + 1) * step.len() as u64 >= table.times * last as u64 || table.times < 2 {
            (0..table.times).for_each(|_| said = Some(after(&step, said.take())));
            continue;
        }
        let mut power = step;
        for k in 0..=squares {
            if table.times >> k & 1 == 1 {
                said = Some(after(&power, said.take()));
            }
            if k < squares {
                power = product(&power, &power);
            }
        }
    }
    (said.unwrap_or_default(), under)
}

/// One table over numbered wires, for [`enumerate`].
type Do = (Vec<usize>, Vec<usize>, Arc<Arrow>);

/// Go through every way in which a model can come out. It holds one point at a time, and has to ask before it starts.
fn enumerate(program: &Program, question: &Question, laws: &[Vec<Rational>], work: &mut Work) -> Outcome<Answer> {
    let some = |law: &[Rational]| law.iter().filter(|p| !p.is_zero()).count();
    let sum = match program {
        Program::Sum(sum) => sum,
        Program::Expr(expr) => {
            /// Give each wire a number, and each step of a `repeat` wires of its own.
            fn add(flat: &Flat, at: Vec<usize>, sizes: &mut Vec<usize>, all: &mut Vec<Do>) -> Vec<usize> {
                let mut own = at;
                for node in &flat.nodes {
                    let from: Vec<usize> = node.from.iter().map(|&w| own[w]).collect();
                    match &node.what {
                        What::Table(arrow) => {
                            let to: Vec<usize> = node.to.iter().map(|&w| (sizes.push(flat.wires[w].size()), sizes.len() - 1).1).collect();
                            own.extend(&to);
                            all.push((from, to, arrow.clone()));
                        }
                        What::Repeat(body, times) => {
                            let body = body.flat();
                            let step = |at: Vec<usize>, _| {
                                let inside = add(&body, at, sizes, all);
                                body.outputs.iter().map(|&w| inside[w]).collect()
                            };
                            own.extend((0..*times).fold(from, step));
                        }
                    }
                }
                own
            }
            let expr = with_laws(expr, &mut laws.iter().cloned())?;
            let (flat, mut sizes, mut all) = (expr.flat(), vec![], vec![]);
            if flat.inputs > 0 {
                return refuse(Code::Unsupported, "only models without inputs are gone through");
            }
            let own = add(&flat, vec![], &mut sizes, &mut all);
            work.joint(&Size::product(all.iter().map(|t| t.2.kernel().rows().iter().map(|row| some(row)).max().unwrap_or(0))))?;
            let asked: Vec<usize> = expr.places(question)?.iter().map(|&k| flat.outputs[k]).collect();
            let mut out = vec![rat_int(0); work.table(asked.iter().map(|&w| flat.wires[w].size()))?];
            let place = |wires: &[usize], at: &[usize]| wires.iter().fold(0, |x, &w| x * sizes[w] + at[w]);
            fn go(k: usize, all: &[Do], sizes: &[usize], at: &mut Vec<usize>, p: Rational, done: &mut dyn FnMut(&[usize], Rational)) {
                let Some((from, to, arrow)) = all.get(k) else { return done(at, p) };
                let x = from.iter().fold(0, |x, &w| x * sizes[w] + at[w]);
                for (y, q) in arrow.at(x).iter().enumerate().filter(|(_, q)| !q.is_zero()) {
                    to.iter().zip(digits(y, &to.iter().map(|&w| sizes[w]).collect::<Vec<_>>())).for_each(|(&w, v)| at[w] = v);
                    go(k + 1, all, sizes, at, &p * q, done);
                }
            }
            let asked_at: Vec<usize> = asked.iter().map(|&w| own[w]).collect();
            go(0, &all, &sizes, &mut vec![0; sizes.len()], rat_int(1), &mut |at, p| out[place(&asked_at, at)] += p);
            let outputs = asked.iter().zip(&question.outputs).map(|(&w, name)| Named { name: name.clone(), labels: labels(&flat.wires[w]) }).collect();
            return Ok(Answer::Table { inputs: vec![], outputs, rows: vec![out.into_iter().map(Q).collect()] });
        }
    };
    let names: Vec<String> = sum.reads.iter().map(|r| r.wire.name.clone()).collect();
    let [k] = question.places(&names)?[..] else { return refuse(Code::Unsupported, "one question at a time") };
    let read = &sum.reads[k];
    let sizes: Vec<usize> = laws.iter().map(Vec::len).collect();
    let all = Size::product(sizes.iter().copied());
    work.joint(&all)?;
    let mut out = vec![rat_int(0); read.wire.labels.len()];
    for point in 0..all.small().expect("it is below the limit") {
        let at = digits(point, &sizes);
        let count: usize = sum.uses.iter().map(|&k| at[k]).sum();
        out[read.of[count]] += at.iter().zip(laws).map(|(&v, law)| &law[v]).product::<Rational>();
    }
    Ok(answered(&read.wire, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work::Caps;

    fn ask(id: &str, way: &str) -> Outcome<Answer> {
        let case = Case::read(id)?;
        let given = case.make()?;
        let (direct, mut meter) = (Direct::new(way, &case, &given.program, &given.question, &case.hidden()?)?, Counts::default());
        let answer = direct.run(&laws(&given.program), &mut meter, &mut Work::new(Caps::tiny()))?;
        // the last table is still there, and nothing was given back that was never held
        assert!(meter.held <= meter.largest_table && meter.held <= meter.peak_entries, "{id} {way}: {meter:?}");
        Ok(answer)
    }

    /// Every direct way against going through all points, or against `Arrow` where that is too long.
    #[test]
    fn the_direct_ways_agree() {
        let mut done = 0;
        for (family, shape, asks) in SHAPES {
            for size in [2, 4, 8] {
                for id in asks.iter().map(|ask| format!("{family}/{shape}/n{size}/s{}/{ask}", if family == "four" { 0 } else { 901 })) {
                    let case = Case::read(&id).unwrap();
                    let Ok(given) = case.make() else { continue };
                    let mut right = ask(&id, "enumerate");
                    if let (Err(why), Program::Expr(expr)) = (&right, &given.program) {
                        assert_eq!(why.code, Code::TooLong, "{id}");
                        right = crate::oracle(expr, &given.question, &mut Work::new(Caps::tiny()));
                    }
                    let Ok(right) = right else { continue };
                    for way in ["tree", "whole", "short", "compose", "ahead", "count", "capped", "wrapped", "residues"] {
                        match ask(&id, way) {
                            Ok(answer) => {
                                done += 1;
                                assert_eq!(answer, right, "{id} {way}");
                            }
                            Err(why) => assert_eq!(why.code, Code::Unsupported, "{id} {way}: {why}"),
                        }
                    }
                }
            }
        }
        assert!(done > 100, "{done}");
    }

    /// The shared draw counts twice. As two draws it would give another answer.
    #[test]
    fn a_shared_draw_is_not_two_draws() {
        let Program::Sum(mut sum) = Case::read("sum/shared/n4/s900/parity").unwrap().make().unwrap().program else { panic!() };
        let question = Question::about(&["count"]);
        let run = |sum: &Sum| enumerate(&Program::Sum(sum.clone()), &question, &laws(&Program::Sum(sum.clone())), &mut Work::new(Caps::tiny())).unwrap();
        let one = run(&sum);
        sum.draws.push(sum.draws[0].clone());
        *sum.uses.last_mut().unwrap() = 4;
        assert_ne!(one, run(&sum.checked().unwrap()));
    }

    #[test]
    fn how_much_of_a_count_is_needed() {
        let read = |f: &dyn Fn(usize) -> usize| (0..100).map(f).collect::<Vec<_>>();
        assert_eq!(Count::shortest(&read(&|c| c % 2), usize::MAX), (0, 2));
        assert_eq!(Count::shortest(&read(&|c| usize::from(c >= 7)), usize::MAX), (7, 1));
        assert_eq!(Count::shortest(&read(&|c| if c < 5 { 9 } else { c % 3 }), usize::MAX), (5, 3));
        assert_eq!(Count::shortest(&read(&|c| c), usize::MAX).0, 99);
        assert_eq!(Count::shortest(&read(&|c| c % 2), 1).0, 99);
    }

    /// New laws change the draws and nothing else, and all ways can use them.
    #[test]
    fn other_laws_for_the_same_model() {
        for id in ["tree/planted/n8/s900/block", "tree/even/n8/s900/mod4", "chain/blocks/n8/s900/block"] {
            let case = Case::read(id).unwrap();
            let given = case.make().unwrap();
            let expr = given.program.expr().unwrap();
            let old = laws(&given.program);
            assert_eq!(with_laws(expr, &mut old.iter().cloned()).unwrap(), *expr);
            let new = case.others(0, &old.iter().map(Vec::len).collect::<Vec<_>>()).unwrap();
            assert!(new != old && new != case.others(1, &old.iter().map(Vec::len).collect::<Vec<_>>()).unwrap());
            let other = with_laws(expr, &mut new.iter().cloned()).unwrap();
            let run = |e: &Expr, laws: &[Vec<Rational>]| Direct::new("whole", &case, &Program::Expr(e.clone()), &given.question, &[]).unwrap().run(laws, &mut Counts::default(), &mut Work::new(Caps::default())).unwrap();
            assert_eq!(run(expr, &new), run(&other, &laws(&Program::Expr(other.clone()))));
            assert_ne!(run(expr, &new), run(expr, &old));
        }
    }

    /// What is too large is refused before a number is drawn, and equal gates of `even` are one table.
    #[test]
    fn limits_and_shared_tables() {
        for id in ["tree/mod8/n8193/s900/parity", "sum/coins/n1000000/s900/count", "chain/blocks/n513/s900/block", "wide/coins/n1000000000/s900/all"] {
            assert_eq!(Case::read(id).unwrap().make().unwrap_err().code, Code::TooLarge, "{id}");
        }
        let tables = |id: &str| {
            let program = Case::read(id).unwrap().make().unwrap().program;
            let flat = program.expr().unwrap().flat();
            let all: std::collections::BTreeSet<_> = flat.nodes.iter().filter(|n| n.from.len() == 2).filter_map(|n| if let What::Table(t) = &n.what { Some(Arc::as_ptr(t)) } else { None }).collect();
            all.len()
        };
        assert_eq!((tables("tree/even/n64/s900/parity"), tables("tree/mod8/n64/s900/parity")), (3, 63));
    }
}
