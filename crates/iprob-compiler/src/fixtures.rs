//! The models and questions of the experiment, and answers to them that were written by hand.
//!
//! A [`Case`] has what the planner gets, which is `model` and `question`, and what only the
//! records need. Nothing but those two may be given to [`crate::plan::prove`].
//!
//! A model and its answer by hand are made from the same chances, which are drawn from a fixed
//! seed. What is written by hand knows how the model was made, and the planner does not. Nothing
//! here uses the planner.
//!
//! | family | variants | what is asked |
//! |---|---|---|
//! | `coins` | `biased`, `projected`, `apart`, `copied` | two coins with a known answer |
//! | `product` | `plain`, `turned` in another order and in groups | `first`, `ends`, and `all` if small |
//! | `hierarchy` | `plain` level by level, `regrouped` branch by branch | `root`, `child` |
//! | `star` | `plain`: one hidden cause of many effects, joined one by one | `last` |
//! | `shared` | `plain`: one parent of two children | `both`, `first`, `parent` |
//! | `dense` | `plain`: one table over four bits, with nothing to leave out | `all`, `first` |
//! | `repeat` | `plain`, `split` in two halves, `open` without a start, `noisy` with a draw inside the step, `varying` with a new table for each step | `end` |
//! | `network` | `stable`, `mixed`, `ambiguous`, `turned` with the units of `mixed` in another order, `narrow` where joining layers costs more | `left`, `right`, `both` |
//! | `fitted` | `switches`: trained as in the example `train_a_network` | `whole`, `corner` |
//!
//! The width is the number of bits, of steps, or of units in a hidden layer.

use crate::expr::{bit, Expr};
use crate::plan::{q, Answer, Meter, Model, Named, Net, Outcome, Question};
use iprob::{rat_int, rat_one, rat_zero, Layer, Network, Rational};
use num_bigint::BigInt;
use num_integer::Integer;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Seeds that may be looked at while the program is still changing.
pub const PILOT: [u64; 3] = [1, 2, 3];
/// Seeds that are kept back until the cases, limits and criteria are fixed.
pub const CONFIRM: [u64; 2] = [4, 5];
/// A seed that no run has. With it, any case can be tried out without looking at one that counts.
pub const TRIAL: u64 = 100;

/// One question about one model.
pub struct Case {
    /// `family/variant/w<width>/s<seed>/<ask>`. The same id always gives the same case.
    pub id: String,
    pub family: String,
    pub variant: String,
    pub width: u64,
    pub seed: u64,
    /// A short name for the question.
    pub ask: String,
    /// `pilot`, `confirm`, `trial`, or `control` for a case with a known answer.
    pub split: String,
    pub model: Model,
    pub question: Question,
    /// Where to run a network. Empty for a finite model.
    pub points: Vec<Vec<Rational>>,
}

/// What a case is, before it is built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spec {
    pub family: &'static str,
    pub variant: &'static str,
    pub width: u64,
    pub seed: u64,
    pub ask: &'static str,
    /// Whether it is one of the smallest sizes of its family.
    pub smallest: bool,
}

impl Spec {
    pub fn id(&self) -> String {
        format!("{}/{}/w{}/s{}/{}", self.family, self.variant, self.width, self.seed, self.ask)
    }

    pub fn split(&self) -> &'static str {
        match self.seed {
            0 => "control",
            TRIAL => "trial",
            s if CONFIRM.contains(&s) => "confirm",
            _ => "pilot",
        }
    }
}

/// Every case, in the order in which they are run. `pilot` leaves out all but the smallest sizes,
/// and never gives a seed of [`CONFIRM`].
pub fn specs(pilot: bool) -> Vec<Spec> {
    let mut out = vec![];
    let coins = [("biased", "first"), ("biased", "both"), ("biased", "turned"), ("projected", "first"), ("apart", "both"), ("copied", "both")];
    for (variant, ask) in coins {
        out.push(Spec { family: "coins", variant, width: 2, seed: 0, ask, smallest: true });
    }
    let seeds: Vec<u64> = if pilot { PILOT.to_vec() } else { PILOT.into_iter().chain(CONFIRM).collect() };
    let mut all = |family, variant, widths: &[u64], small: usize, asks: &[&'static str]| {
        for (k, &width) in widths.iter().enumerate().filter(|(k, _)| !pilot || *k < small) {
            for &seed in &seeds {
                out.extend(asks.iter().map(|&ask| Spec { family, variant, width, seed, ask, smallest: k < small }));
            }
        }
    };
    all("product", "plain", &[4, 8, 32, 128, 1_024], 2, &["first", "ends"]);
    all("product", "plain", &[4, 8], 1, &["all"]);
    all("product", "turned", &[8, 1_024], 1, &["first", "ends"]);
    all("hierarchy", "plain", &[4, 8, 16, 32, 64, 128, 256, 512, 1_024], 2, &["root", "child"]);
    all("hierarchy", "regrouped", &[8, 128], 1, &["root", "child"]);
    all("star", "plain", &[4, 16, 64], 1, &["last"]);
    all("shared", "plain", &[2], 1, &["both", "first", "parent"]);
    all("dense", "plain", &[4], 1, &["all", "first"]);
    all("repeat", "plain", &[0, 1, 2, 15, 64, 256, 1_024], 4, &["end"]);
    all("repeat", "split", &[2, 15, 1_024], 2, &["end"]);
    all("repeat", "open", &[0, 1, 15, 1_024], 3, &["end"]);
    all("repeat", "noisy", &[2, 15, 256], 2, &["end"]);
    all("repeat", "varying", &[2, 15, 64], 2, &["end"]);
    for variant in ["stable", "mixed", "ambiguous"] {
        all("network", variant, &[4, 16, 64], 1, &["left", "right", "both"]);
    }
    all("network", "turned", &[4, 16], 1, &["left", "right", "both"]);
    all("network", "narrow", &[4, 16, 64], 1, &["left", "right", "both"]);
    all("fitted", "switches", &[2, 3, 4], 1, &["whole", "corner"]);
    out
}

/// The ids of all cases, in the order in which they are run.
pub fn ids() -> Vec<String> {
    specs(false).iter().map(Spec::id).collect()
}

/// What the case with this id is. The id of any case can also be given with the seed [`TRIAL`].
pub fn spec(id: &str) -> Option<Spec> {
    let same = |s: Spec| [Spec { seed: TRIAL, ..s.clone() }, s];
    specs(false).into_iter().flat_map(same).find(|s| s.id() == id)
}

/// The case with this id.
pub fn case(id: &str) -> Option<Case> {
    Some(build(&spec(id)?).expect("the cases are well formed"))
}

/// Small cases that every path can do, of every kind. None has a seed of [`CONFIRM`].
pub fn small() -> Vec<Case> {
    let few = |s: &Spec| s.seed <= 2 && s.width <= if s.family == "repeat" { 15 } else { 4 };
    let tiny = specs(true).into_iter().filter(few);
    tiny.map(|s| build(&s).expect("the cases are well formed")).collect()
}

// ------------------------------------------------------------------ chances

fn r(a: i64, b: i64) -> Rational {
    Rational::new(a.into(), b.into())
}

fn not(p: &Rational) -> Rational {
    rat_one() - p
}

/// The same numbers for every variant and question of a family, at one width and seed.
fn dice(family: &str, width: u64, seed: u64) -> ChaCha8Rng {
    let name = family.bytes().fold(0u64, |n, b| n.wrapping_mul(257).wrapping_add(b.into()));
    ChaCha8Rng::seed_from_u64(name.wrapping_mul(1_000_003).wrapping_add(width).wrapping_mul(1_000_003).wrapping_add(seed))
}

/// A chance that is not 0 or 1.
fn chance(g: &mut ChaCha8Rng) -> Rational {
    let under = g.random_range(3..=16);
    r(g.random_range(1..under), under)
}

fn chances<const N: usize>(g: &mut ChaCha8Rng) -> [Rational; N] {
    std::array::from_fn(|_| chance(g))
}

/// A row for `0` and `1`, from the chance of `1`.
fn row(p: &Rational) -> Vec<Rational> {
    vec![not(p), p.clone()]
}

fn rows(ps: &[Rational]) -> Vec<Vec<Rational>> {
    ps.iter().map(row).collect()
}

/// The chances of `1` of independent bits.
fn product(width: u64, seed: u64) -> Vec<Rational> {
    let g = &mut dice("product", width, seed);
    (0..width).map(|_| chance(g)).collect()
}

/// The chance of `1` of each leaf, and of each gate given its two inputs, level by level.
struct Tree {
    leaves: Vec<Rational>,
    gates: Vec<Vec<[Rational; 4]>>,
}

/// Each gate is one of the ten functions that need both of their inputs, and is wrong with a
/// chance of its own.
fn tree(width: u64, seed: u64) -> Tree {
    let g = &mut dice("hierarchy", width, seed);
    let leaves = (0..width).map(|_| chance(g)).collect();
    let mut gate = || {
        let table = [1, 2, 4, 6, 7, 8, 9, 11, 13, 14][g.random_range(0..10)];
        let wrong = r(1, g.random_range(3..=16));
        std::array::from_fn(|k| if table >> k & 1 == 1 { not(&wrong) } else { wrong.clone() })
    };
    let levels = (1..=width.ilog2()).map(|l| (0..width >> l).map(|_| gate()).collect()).collect();
    Tree { leaves, gates: levels }
}

/// A hidden cause, the chance of `1` of each effect given the cause, and the gates that join them.
struct Star {
    cause: Rational,
    effects: Vec<[Rational; 2]>,
    gates: Vec<[Rational; 4]>,
}

fn star(width: u64, seed: u64) -> Star {
    let g = &mut dice("star", width, seed);
    Star { cause: chance(g), effects: (0..width).map(|_| chances(g)).collect(), gates: (1..width).map(|_| chances(g)).collect() }
}

/// The chance of `1` at the start, and after each step from `0` and from `1`. `noise` is the
/// chance of a draw inside each step, and `gate` the chance of `1` given the state and that draw.
struct Chain {
    start: Rational,
    steps: Vec<[Rational; 2]>,
    noise: Rational,
    gate: [Rational; 4],
}

fn chain(width: u64, seed: u64) -> Chain {
    let g = &mut dice("repeat", width, seed);
    let start = chance(g);
    let (noise, gate) = (chance(g), chances(g));
    Chain { start, steps: (0..width.max(1)).map(|_| chances(g)).collect(), noise, gate }
}

/// The chance of a parent, and of each child given the parent.
fn shared(seed: u64) -> (Rational, [Rational; 2], [Rational; 2]) {
    let g = &mut dice("shared", 2, seed);
    (chance(g), chances(g), chances(g))
}

/// One table over four bits.
fn dense(seed: u64) -> Vec<Rational> {
    let g = &mut dice("dense", 4, seed);
    let weights: Vec<i64> = (0..16).map(|_| g.random_range(1..20)).collect();
    let total = weights.iter().sum();
    weights.iter().map(|&w| r(w, total)).collect()
}

// ------------------------------------------------------------------ finite models

fn coin(name: &str, p: &Rational) -> Outcome<Expr> {
    Expr::state(&bit(name), &row(p))
}

fn coins(variant: &str) -> Outcome<Expr> {
    let two = |a, b| Expr::beside(vec![coin("a", &a)?, coin("b", &b)?]);
    match variant {
        "apart" => two(r(1, 2), r(1, 2)),
        // one fair coin that is read twice
        "copied" => Expr::then(vec![coin("c", &r(1, 2))?, Expr::pick(&[bit("c")], &[("a", "c"), ("b", "c")])?]),
        // only one of the coins is still there at the end
        "projected" => Expr::then(vec![two(r(2, 5), r(3, 7))?, Expr::pick(&[bit("a"), bit("b")], &[("a", "a")])?]),
        _ => two(r(2, 5), r(3, 7)),
    }
}

fn product_model(turned: bool, width: u64, seed: u64) -> Outcome<Expr> {
    let ps = product(width, seed);
    let mut order: Vec<usize> = (0..ps.len()).collect();
    if turned {
        order.shuffle(&mut dice("order", width, seed));
    }
    let all: Vec<Expr> = order.iter().map(|&k| coin(&format!("x{k}"), &ps[k])).collect::<Outcome<_>>()?;
    if !turned {
        return Expr::beside(all);
    }
    Expr::beside(all.chunks(order.len() / 4).map(|part| Expr::beside(part.to_vec())).collect::<Outcome<_>>()?)
}

/// The outputs are the root and its two children.
fn tree_model(regrouped: bool, width: u64, seed: u64) -> Outcome<Expr> {
    let tree = tree(width, seed);
    let top = tree.gates.len();
    let name = |level: usize, k: usize| match (level, k) {
        (0, k) => format!("x{k}"),
        (l, 0) if l + 1 == top => "left".into(),
        (l, _) if l + 1 == top => "right".into(),
        (l, k) => format!("g{l}.{k}"),
    };
    let gate = |l: usize, k: usize| Expr::table(&[bit(&name(l - 1, 2 * k)), bit(&name(l - 1, 2 * k + 1))], &[bit(&name(l, k))], &rows(&tree.gates[l - 1][k]));
    let leaf = |k: usize| coin(&name(0, k), &tree.leaves[k]);
    /// Everything under one gate, and then the gate.
    fn under(l: usize, k: usize, leaf: &impl Fn(usize) -> Outcome<Expr>, gate: &impl Fn(usize, usize) -> Outcome<Expr>) -> Outcome<Expr> {
        if l == 0 {
            return leaf(k);
        }
        Expr::then(vec![Expr::beside(vec![under(l - 1, 2 * k, leaf, gate)?, under(l - 1, 2 * k + 1, leaf, gate)?])?, gate(l, k)?])
    }
    let mut steps = if regrouped {
        vec![Expr::beside(vec![under(top - 1, 0, &leaf, &gate)?, under(top - 1, 1, &leaf, &gate)?])?]
    } else {
        let mut levels = vec![Expr::beside((0..tree.leaves.len()).map(leaf).collect::<Outcome<_>>()?)?];
        for l in 1..top {
            levels.push(Expr::beside((0..tree.gates[l - 1].len()).map(|k| gate(l, k)).collect::<Outcome<_>>()?)?);
        }
        levels
    };
    let children = [bit("left"), bit("right")];
    steps.push(Expr::pick(&children, &[("left", "left"), ("right", "right"), ("a", "left"), ("b", "right")])?);
    let root = Expr::table(&[bit("a"), bit("b")], &[bit("root")], &rows(&tree.gates[top - 1][0]))?;
    steps.push(Expr::beside(vec![Expr::identity(&children)?, root])?);
    Expr::then(steps)
}

/// The cause is written first. Whoever adds it up first needs a table over all the effects.
fn star_model(width: u64, seed: u64) -> Outcome<Expr> {
    let star = star(width, seed);
    let n = star.effects.len();
    let copies: Vec<String> = (0..n).map(|k| format!("c{k}")).collect();
    let effect = |k: usize| Expr::table(&[bit(&copies[k])], &[bit(&format!("x{k}"))], &rows(&star.effects[k]));
    let mut steps = vec![
        coin("c", &star.cause)?,
        Expr::pick(&[bit("c")], &copies.iter().map(|c| (c.as_str(), "c")).collect::<Vec<_>>())?,
        Expr::beside((0..n).map(effect).collect::<Outcome<_>>()?)?,
    ];
    for k in 1..n {
        let at = steps[steps.len() - 1].to().to_vec();
        let gate = Expr::table(&at[..2], &[bit(&format!("y{k}"))], &rows(&star.gates[k - 1]))?;
        steps.push(Expr::beside(vec![gate, Expr::identity(&at[2..])?])?);
    }
    Expr::then(steps)
}

fn shared_model(seed: u64) -> Outcome<Expr> {
    let (parent, a, b) = shared(seed);
    let child = |from: &str, to: &str, ps: &[Rational]| Expr::table(&[bit(from)], &[bit(to)], &rows(ps));
    Expr::then(vec![
        coin("c", &parent)?,
        Expr::pick(&[bit("c")], &[("c", "c"), ("for a", "c"), ("for b", "c")])?,
        Expr::beside(vec![Expr::identity(&[bit("c")])?, child("for a", "a", &a)?, child("for b", "b", &b)?])?,
    ])
}

fn chain_model(variant: &str, width: u64, seed: u64) -> Outcome<Expr> {
    let chain = chain(width, seed);
    let s = [bit("s")];
    let step = |k: usize| Expr::table(&s, &s, &rows(&chain.steps[k]));
    let start = coin("s", &chain.start)?;
    match variant {
        "open" => Expr::repeat(step(0)?, width),
        "split" => Expr::then(vec![start, Expr::repeat(step(0)?, width / 2)?, Expr::repeat(step(0)?, width - width / 2)?]),
        "varying" => Expr::then([Ok(start)].into_iter().chain((0..width as usize).map(step)).collect::<Outcome<_>>()?),
        "noisy" => {
            let draw = Expr::beside(vec![Expr::identity(&s)?, coin("noise", &chain.noise)?])?;
            let gate = Expr::table(&[bit("s"), bit("noise")], &s, &rows(&chain.gate))?;
            Expr::then(vec![start, Expr::repeat(Expr::then(vec![draw, gate])?, width)?])
        }
        _ => Expr::then(vec![start, Expr::repeat(step(0)?, width)?]),
    }
}

// ------------------------------------------------------------------ networks

/// What a unit was made to do on the box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Dead,
    Linear,
    Bent,
}

/// A network with what is known about it from how it was made: for each hidden unit what it
/// does, and which output it belongs to. `None` is for both.
#[derive(Clone)]
struct Planted {
    ranges: Vec<(Rational, Rational)>,
    layers: Vec<Layer>,
    units: Vec<Vec<(Kind, Option<usize>)>>,
}

/// A small fraction that is not 0.
fn weight(g: &mut ChaCha8Rng) -> Rational {
    let size = r(g.random_range(1..=3), g.random_range(1..=4));
    if g.random_bool(0.5) { size } else { -size }
}

/// The lowest and highest of a weighted sum, each input on its own.
fn reach(weights: &[Rational], ranges: &[(Rational, Rational)]) -> (Rational, Rational) {
    weights.iter().zip(ranges).fold((rat_zero(), rat_zero()), |(low, high), (w, (a, b))| {
        let (a, b) = if *w < rat_zero() { (w * b, w * a) } else { (w * a, w * b) };
        (low + a, high + b)
    })
}

/// Two hidden layers and two outputs that share no unit. What each unit does is made to hold by
/// what is added to it. The first dead and the first linear unit of a layer touch 0 exactly.
fn planted(variant: &str, width: u64, seed: u64) -> Planted {
    let g = &mut dice("network", width, seed);
    let kinds: &[Kind] = match variant {
        "stable" => &[Kind::Linear, Kind::Dead],
        "ambiguous" | "narrow" => &[Kind::Bent],
        _ => &[Kind::Bent, Kind::Linear, Kind::Dead],
    };
    let mut out = Planted { ranges: vec![], layers: vec![], units: vec![] };
    let half = width as usize / 2;
    let branch = |unit: usize| Some(unit / half);
    let mut before: Vec<Option<usize>>;
    let mut ranges: Vec<(Rational, Rational)>;
    let mut hidden = 2;
    if variant == "narrow" {
        // one unit adds up many inputs, and is never below 0
        out.ranges = vec![(rat_zero(), rat_one()); 16];
        let weights: Vec<Rational> = (0..16).map(|_| r(g.random_range(1..=3), g.random_range(1..=4))).collect();
        ranges = vec![reach(&weights, &out.ranges)];
        out.layers.push((vec![weights], vec![rat_zero()]));
        out.units.push(vec![(Kind::Linear, None)]);
        before = vec![None];
        hidden = 1;
    } else {
        out.ranges = (0..4)
            .map(|_| {
                let low = r(g.random_range(-4..=1), 2);
                (low.clone(), low + r(g.random_range(1..=4), 2))
            })
            .collect();
        ranges = out.ranges.clone();
        before = vec![None; 4];
    }
    for layer in 0..hidden {
        let (mut weights, mut plus, mut after, mut units, mut met) = (vec![], vec![], vec![], vec![], vec![]);
        for unit in 0..width as usize {
            let own = branch(unit);
            let row: Vec<Rational> = before.iter().map(|b| if b.is_none() || *b == own { weight(g) } else { rat_zero() }).collect();
            let (low, high) = reach(&row, &ranges);
            let kind = kinds[(unit + layer + unit / half) % kinds.len()];
            let away = if met.contains(&kind) { r(g.random_range(0..=3), 2) } else { rat_zero() };
            met.push(kind);
            let add = match kind {
                Kind::Dead => -&high - away,
                Kind::Linear => away - &low,
                Kind::Bent => -(&low + (&high - &low) * r(g.random_range(2..=6), 8)),
            };
            after.push(((&low + &add).max(rat_zero()), (&high + &add).max(rat_zero())));
            weights.push(row);
            plus.push(add);
            units.push((kind, own));
        }
        out.layers.push((weights, plus));
        out.units.push(units);
        before = (0..width as usize).map(branch).collect();
        ranges = after;
    }
    let last = (0..2).map(|o| before.iter().map(|b| if *b == Some(o) { weight(g) } else { rat_zero() }).collect()).collect();
    out.layers.push((last, vec![weight(g), weight(g)]));
    out
}

/// The same network with the units of each hidden layer in another order.
fn turned(mut net: Planted, width: u64, seed: u64) -> Planted {
    let g = &mut dice("order", width, seed);
    for l in 0..net.units.len() {
        let mut order: Vec<usize> = (0..net.units[l].len()).collect();
        order.shuffle(g);
        let (weights, plus) = net.layers[l].clone();
        net.layers[l] = (order.iter().map(|&u| weights[u].clone()).collect(), order.iter().map(|&u| plus[u].clone()).collect());
        net.units[l] = order.iter().map(|&u| net.units[l][u]).collect();
        for row in &mut net.layers[l + 1].0 {
            *row = order.iter().map(|&u| row[u].clone()).collect();
        }
    }
    net
}

/// The planted network without the units that are dead or belong to another output. If none of
/// those that are left bends, all layers become one.
fn sliced(net: &Planted, wanted: &[usize]) -> Vec<Layer> {
    let kept = |l: usize| -> Vec<usize> {
        match net.units.get(l) {
            Some(units) => (0..units.len()).filter(|&u| units[u].0 != Kind::Dead && units[u].1.is_none_or(|b| wanted.contains(&b))).collect(),
            None => wanted.to_vec(),
        }
    };
    let mut before: Vec<usize> = (0..net.ranges.len()).collect();
    let mut layers: Vec<Layer> = vec![];
    for (l, (weights, plus)) in net.layers.iter().enumerate() {
        let units = kept(l);
        layers.push((units.iter().map(|&u| before.iter().map(|&b| weights[u][b].clone()).collect()).collect(), units.iter().map(|&u| plus[u].clone()).collect()));
        before = units;
    }
    if net.units.iter().flatten().any(|u| u.0 == Kind::Bent) {
        return layers;
    }
    let join = |(w, b): Layer, (v, c): Layer| -> Layer {
        let through = |row: &[Rational], k: usize| row.iter().zip(&w).map(|(x, inner)| x * &inner[k]).sum();
        let weights = v.iter().map(|row| (0..net.ranges.len()).map(|k| through(row, k)).collect()).collect();
        let plus = v.iter().zip(&c).map(|(row, c)| row.iter().zip(&b).map(|(x, b)| x * b).sum::<Rational>() + c).collect();
        (weights, plus)
    };
    layers.into_iter().reduce(join).into_iter().collect()
}

fn inputs(net: &Planted) -> Vec<String> {
    (0..net.ranges.len()).map(|k| format!("u{k}")).collect()
}

/// The network without the units from which no weight leads to a wanted output. This works for any
/// network and does not look at the box. It is the simplest way to use the question.
pub fn reached(net: &Net, wanted: &[usize]) -> Outcome<Network> {
    let given = net.network.layers();
    let mut kept = wanted.to_vec();
    let mut layers: Vec<Layer> = vec![];
    for (l, (weights, plus)) in given.iter().enumerate().rev() {
        let mut before: Vec<usize> = match l {
            0 => (0..net.from.len()).collect(),
            _ => (0..given[l - 1].1.len()).filter(|&u| kept.iter().any(|&k| weights[k][u] != rat_zero())).collect(),
        };
        if before.is_empty() {
            before.push(0); // a layer needs a unit
        }
        layers.push((kept.iter().map(|&k| before.iter().map(|&u| weights[k][u].clone()).collect()).collect(), kept.iter().map(|&k| plus[k].clone()).collect()));
        kept = before;
    }
    layers.reverse();
    let from: Vec<&str> = net.from.iter().map(String::as_str).collect();
    let to: Vec<&str> = wanted.iter().map(|&k| net.to[k].as_str()).collect();
    Ok(Network::new(&from, &to, &layers)?)
}

/// The two ends of the box, the middle, and five points in between.
fn inside(ranges: &[(Rational, Rational)], g: &mut ChaCha8Rng) -> Vec<Vec<Rational>> {
    let at = |share: &mut dyn FnMut() -> Rational| ranges.iter().map(|(low, high)| low + (high - low) * share()).collect::<Vec<_>>();
    let mut out = vec![at(&mut || rat_int(0)), at(&mut || rat_int(1)), at(&mut || r(1, 2))];
    (0..5).for_each(|_| out.push(at(&mut || r(g.random_range(0..=7), 7))));
    out
}

/// The light with two switches of the example `train_a_network`, learned from its four cases.
fn fitted(width: u64, seed: u64) -> Outcome<Net> {
    let v = |row: &[i64]| row.iter().map(|&x| rat_int(x)).collect::<Vec<_>>();
    let light: Vec<iprob::Case> = [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|&(a, b)| (v(&[a, b]), v(&[a ^ b]))).collect();
    let learned = Network::learn(&["a", "b"], &["light"], &[width as usize], &light, 40, seed)?;
    Net::new(&["a", "b"], &["light"], learned.network.layers())
}

// ------------------------------------------------------------------ all together

fn outputs(spec: &Spec) -> Vec<String> {
    let w = spec.width;
    let own = |names: &[&str]| names.iter().map(|n| n.to_string()).collect();
    match (spec.family, spec.ask) {
        ("coins", "first") => own(&["a"]),
        ("coins", "turned") => own(&["b", "a"]),
        ("coins", _) => own(&["a", "b"]),
        ("product", "first") => own(&["x0"]),
        ("product", "ends") => own(&["x0", &format!("x{}", w - 1)]),
        ("product", _) => (0..w).map(|k| format!("x{k}")).collect(),
        ("hierarchy", "child") => own(&["left"]),
        ("star", _) => own(&[&format!("y{}", w - 1)]),
        ("shared", "both") => own(&["a", "b"]),
        ("shared", "first") => own(&["a"]),
        ("shared", _) => own(&["c"]),
        ("dense", "first") => own(&["d0"]),
        ("dense", _) => (0..4).map(|k| format!("d{k}")).collect(),
        ("repeat", _) => own(&["s"]),
        ("network", "both") => own(&["left", "right"]),
        ("fitted", _) => own(&["light"]),
        (_, ask) => own(&[ask]),
    }
}

fn build(spec: &Spec) -> Outcome<Case> {
    let &Spec { family, variant, width, seed, ask, .. } = spec;
    let outputs = outputs(spec);
    let names: Vec<&str> = outputs.iter().map(String::as_str).collect();
    let mut points = vec![];
    let (model, question) = if ["network", "fitted"].contains(&family) {
        let (net, ranges) = if family == "fitted" {
            let end = if ask == "corner" { r(1, 2) } else { rat_one() };
            (fitted(width, seed)?, vec![(rat_zero(), end); 2])
        } else {
            let mut net = planted(variant, width, seed);
            if variant == "turned" {
                net = turned(net, width, seed);
            }
            (Net::new(&inputs(&net).iter().map(String::as_str).collect::<Vec<_>>(), &["left", "right"], &net.layers)?, net.ranges)
        };
        points = inside(&ranges, &mut dice("points", width, seed));
        (Model::Network(net), Question::within(&names, &ranges))
    } else {
        let expr = match family {
            "coins" => coins(variant)?,
            "product" => product_model(variant == "turned", width, seed)?,
            "hierarchy" => tree_model(variant == "regrouped", width, seed)?,
            "star" => star_model(width, seed)?,
            "shared" => shared_model(seed)?,
            "dense" => Expr::table(&[], &[0, 1, 2, 3].map(|k| bit(&format!("d{k}"))), &[dense(seed)])?,
            _ => chain_model(variant, width, seed)?,
        };
        (Model::Finite(expr), Question::about(&names))
    };
    Ok(Case { id: spec.id(), family: family.into(), variant: variant.into(), width, seed, ask: ask.into(), split: spec.split().into(), model, question, points })
}

// ------------------------------------------------------------------ by hand

/// An answer that was written for one family, with the numbers it needs. It does not have the
/// model, and nothing in it comes from the planner.
pub struct Hand {
    outputs: Vec<String>,
    how: How,
}

enum How {
    /// The answer is written down.
    Known(Vec<Vec<Rational>>),
    /// Independent bits: multiply the chances of those that are asked for.
    Local(Vec<Rational>),
    /// Go up the tree, or up one half of it.
    Up(Tree),
    /// Every value of the leaves, each with what the gates do then.
    Every(Tree),
    /// The chance of the last result for each value of the cause.
    Star(Star),
    Shared(Rational, Vec<[Rational; 2]>),
    /// Add up the parts of one table.
    Part(Vec<Rational>, usize),
    /// Carry the chance of `1` along, once from each start.
    Vector(Vec<Rational>, Vec<[Rational; 2]>, u64),
    /// `p(n) = q + (1 - a - b)^n (p(0) - q)`, where `q = a / (a + b)`.
    Closed(Vec<Rational>, [Rational; 2], u64),
    /// As `Vector`, but in whole numbers over one bottom, which is only made shorter at the end.
    Whole(Vec<Rational>, Vec<[Rational; 2]>, u64),
    Net(Network, Vec<Vec<Rational>>),
}

/// The ways that were written for this case: `by hand` for most, and others for some.
pub fn by_hand(id: &str) -> Outcome<Vec<(&'static str, Hand)>> {
    let Some(spec) = spec(id) else { return Ok(vec![]) };
    let (width, seed) = (spec.width, spec.seed);
    let how = match (spec.family, spec.variant) {
        ("coins", "apart") => vec![How::Known(vec![vec![r(1, 4); 4]])],
        ("coins", "copied") => vec![How::Known(vec![vec![r(1, 2), rat_zero(), rat_zero(), r(1, 2)]])],
        ("coins", _) => vec![How::Known(vec![match spec.ask {
            "first" => vec![r(3, 5), r(2, 5)],
            "both" => vec![r(12, 35), r(9, 35), r(8, 35), r(6, 35)],
            _ => vec![r(12, 35), r(8, 35), r(9, 35), r(6, 35)],
        }])],
        ("product", _) => {
            let ps = product(width, seed);
            vec![How::Local(match spec.ask {
                "first" => vec![ps[0].clone()],
                "ends" => vec![ps[0].clone(), ps[ps.len() - 1].clone()],
                _ => ps,
            })]
        }
        ("hierarchy", _) => {
            let part = || {
                let mut tree = tree(width, seed);
                if spec.ask == "child" {
                    tree.leaves.truncate(width as usize / 2);
                    tree.gates.pop();
                    tree.gates.iter_mut().for_each(|level| level.truncate(level.len() / 2));
                }
                tree
            };
            if width <= 8 { vec![How::Up(part()), How::Every(part())] } else { vec![How::Up(part())] }
        }
        ("star", _) => vec![How::Star(star(width, seed))],
        ("shared", _) => {
            let (c, a, b) = shared(seed);
            vec![How::Shared(c, match spec.ask {
                "both" => vec![a, b],
                "first" => vec![a],
                // the parent itself is `1` just when it is `1`
                _ => vec![[rat_zero(), rat_one()]],
            })]
        }
        ("dense", _) => vec![How::Part(dense(seed), if spec.ask == "first" { 2 } else { 16 })],
        ("repeat", variant) => {
            let mut c = chain(width, seed);
            if variant == "noisy" {
                let one = |s: usize| not(&c.noise) * &c.gate[s] + &c.noise * &c.gate[s + 1];
                c.steps = vec![[one(0), one(2)]];
            } else if variant != "varying" {
                c.steps.truncate(1);
            }
            let starts = if variant == "open" { vec![rat_zero(), rat_one()] } else { vec![c.start.clone()] };
            let mut ways = vec![How::Vector(starts.clone(), c.steps.clone(), width), How::Whole(starts.clone(), c.steps.clone(), width)];
            if variant != "varying" {
                ways.push(How::Closed(starts, c.steps[0].clone(), width));
            }
            ways
        }
        ("network", variant) => {
            let net = planted(variant, width, seed);
            let wanted: Vec<usize> = match spec.ask {
                "left" => vec![0],
                "right" => vec![1],
                _ => vec![0, 1],
            };
            let (from, to) = (inputs(&net), outputs(&spec));
            let [from, to] = [&from, &to].map(|names| names.iter().map(String::as_str).collect::<Vec<_>>());
            let network = Network::new(&from, &to, &sliced(&net, &wanted))?;
            vec![How::Net(network, inside(&net.ranges, &mut dice("points", width, seed)))]
        }
        _ => vec![],
    };
    let name = |how: &How| match how {
        How::Every(_) => "every leaf",
        How::Closed(..) => "closed form",
        How::Whole(..) => "whole numbers",
        _ => "by hand",
    };
    Ok(how.into_iter().map(|how| (name(&how), Hand { outputs: outputs(&spec), how })).collect())
}

/// The chance of `1` after a table with two or four rows, for independent inputs.
fn gate(ps: &[Rational; 4], a: &Rational, b: &Rational, meter: &mut impl Meter) -> Rational {
    meter.node();
    let (x, y) = (minus(a, meter), minus(b, meter));
    let either = |ps: &[Rational], meter: &mut _| mix(&y, &ps[0], b, &ps[1], meter);
    let (low, high) = (either(&ps[..2], meter), either(&ps[2..], meter));
    mix(&x, &low, a, &high, meter)
}

fn minus(p: &Rational, meter: &mut impl Meter) -> Rational {
    let out = not(p);
    meter.add(&out);
    out
}

/// `a x + b y`.
fn mix(a: &Rational, x: &Rational, b: &Rational, y: &Rational, meter: &mut impl Meter) -> Rational {
    let (left, right) = (a * x, b * y);
    meter.multiply(&left);
    meter.multiply(&right);
    let out = left + right;
    meter.add(&out);
    out
}

/// The chance of `1` at the top of a tree.
fn up(tree: &Tree, leaves: &[Rational], meter: &mut impl Meter) -> Rational {
    let mut at = leaves.to_vec();
    meter.hold(at.len());
    for level in &tree.gates {
        let next: Vec<Rational> = level.iter().zip(at.chunks(2)).map(|(ps, pair)| gate(ps, &pair[0], &pair[1], meter)).collect();
        meter.hold(next.len());
        meter.release(at.len());
        at = next;
    }
    meter.release(at.len());
    at.swap_remove(0)
}

/// One layer of a network as [`Network::at`] does it: a weight or an input that is 0 takes no
/// work, and the sum starts from 0.
fn layer((weights, plus): &Layer, x: &[Rational], hidden: bool, meter: &mut impl Meter) -> Vec<Rational> {
    let one = |(row, b): (&Vec<Rational>, &Rational)| {
        meter.node();
        let mut sum = rat_zero();
        for (w, x) in row.iter().zip(x).filter(|(w, x)| **w != rat_zero() && **x != rat_zero()) {
            let part = w * x;
            meter.multiply(&part);
            sum += part;
            meter.add(&sum);
        }
        sum += b;
        meter.add(&sum);
        if hidden { sum.max(rat_zero()) } else { sum }
    };
    weights.iter().zip(plus).map(one).collect()
}

/// What [`Network::at`] gives, with every step counted.
pub fn counted(network: &Network, x: &[Rational], meter: &mut impl Meter) -> Vec<Rational> {
    let last = network.layers().len() - 1;
    let mut at = x.to_vec();
    for (k, l) in network.layers().iter().enumerate() {
        meter.hold(l.1.len());
        let next = layer(l, &at, k < last, meter);
        if k > 0 {
            meter.release(at.len());
        }
        at = next;
    }
    meter.release(at.len());
    at
}

impl Hand {
    /// The whole answer, or for a network that at all points.
    pub fn answer(&self, meter: &mut impl Meter) -> Outcome<Answer> {
        let How::Net(network, points) = &self.how else {
            let two = || vec!["0".to_string(), "1".to_string()];
            let name = |name: &String| Named { name: name.clone(), labels: two() };
            let rows = self.rows(meter);
            let inputs = if rows.len() == 2 { vec![Named { name: "s".into(), labels: two() }] } else { vec![] };
            return Ok(Answer::Table { inputs, outputs: self.outputs.iter().map(name).collect(), rows: q(&rows) });
        };
        let values: Vec<_> = points.iter().map(|x| counted(network, x, meter)).collect();
        Ok(Answer::Points { outputs: self.outputs.clone(), points: q(points), values: q(&values) })
    }

    /// Whether the operations are counted. Those on whole numbers are not.
    pub fn counts(&self) -> bool {
        !matches!(self.how, How::Whole(..))
    }

    /// The network, if there is one. A call is then one point.
    pub fn network(&self) -> Option<&Network> {
        if let How::Net(network, _) = &self.how { Some(network) } else { None }
    }

    /// The chances, for all but a network.
    pub fn rows(&self, meter: &mut impl Meter) -> Vec<Vec<Rational>> {
        let one = |p: Rational, meter: &mut _| vec![minus(&p, meter), p];
        match &self.how {
            How::Known(rows) => rows.clone(),
            How::Local(ps) => {
                let mut out = vec![rat_one()];
                for p in ps {
                    meter.node();
                    let both = one(p.clone(), meter);
                    let next: Vec<Rational> = out.iter().flat_map(|x| both.iter().map(move |y| x * y)).collect();
                    next.iter().for_each(|x| meter.multiply(x));
                    meter.hold(next.len());
                    meter.release(if out.len() > 1 { out.len() } else { 0 });
                    out = next;
                }
                meter.release(out.len());
                vec![out]
            }
            How::Up(tree) => {
                let p = up(tree, &tree.leaves, meter);
                vec![one(p, meter)]
            }
            How::Every(tree) => {
                let n = tree.leaves.len();
                let mut total = rat_zero();
                for k in 0..1usize << n {
                    let values: Vec<bool> = (0..n).map(|i| k >> i & 1 == 1).collect();
                    let mut weight = rat_one();
                    for (p, &v) in tree.leaves.iter().zip(&values) {
                        weight *= if v { p.clone() } else { not(p) };
                        meter.multiply(&weight);
                    }
                    let known: Vec<Rational> = values.iter().map(|&v| rat_int(v as i64)).collect();
                    weight *= up(tree, &known, meter);
                    meter.multiply(&weight);
                    total += weight;
                    meter.add(&total);
                }
                vec![one(total, meter)]
            }
            How::Star(star) => {
                let given = |c: usize, meter: &mut _| {
                    let first = star.effects[0][c].clone();
                    star.gates.iter().zip(&star.effects[1..]).fold(first, |y, (ps, x)| gate(ps, &y, &x[c], meter))
                };
                let (low, high) = (given(0, meter), given(1, meter));
                let other = minus(&star.cause, meter);
                let p = mix(&other, &low, &star.cause, &high, meter);
                vec![one(p, meter)]
            }
            How::Shared(c, children) => {
                let mut out = vec![rat_zero(); 1 << children.len()];
                for (value, weight) in [minus(c, meter), c.clone()].into_iter().enumerate() {
                    for (k, slot) in out.iter_mut().enumerate() {
                        let mut part = weight.clone();
                        for (i, ps) in children.iter().enumerate() {
                            let p = &ps[value];
                            part *= if k >> (children.len() - 1 - i) & 1 == 1 { p.clone() } else { not(p) };
                            meter.multiply(&part);
                        }
                        *slot += part;
                        meter.add(slot);
                    }
                }
                vec![out]
            }
            How::Part(table, parts) => {
                let sum = |part: &[Rational], meter: &mut dyn FnMut(&Rational)| {
                    let mut parts = part.iter();
                    let first = parts.next().cloned().unwrap_or_else(rat_zero);
                    parts.fold(first, |total, p| {
                        let total = total + p;
                        meter(&total);
                        total
                    })
                };
                vec![table.chunks(16 / parts).map(|part| sum(part, &mut |x| meter.add(x))).collect()]
            }
            How::Vector(starts, steps, times) => {
                let run = |start: &Rational, meter: &mut _| {
                    let last = (0..*times as usize).fold(start.clone(), |p, k| {
                        let [low, high] = &steps[k % steps.len()];
                        let other = minus(&p, meter);
                        mix(&other, low, &p, high, meter)
                    });
                    one(last, meter)
                };
                starts.iter().map(|p| run(p, meter)).collect()
            }
            How::Whole(starts, steps, times) => {
                let whole = |[low, high]: &[Rational; 2]| {
                    let bottom = low.denom().lcm(high.denom());
                    let top = |p: &Rational| p.numer() * (&bottom / p.denom());
                    (top(low), top(high), bottom)
                };
                let steps: Vec<(BigInt, BigInt, BigInt)> = steps.iter().map(whole).collect();
                let run = |start: &Rational| {
                    let (mut top, mut bottom) = (start.numer().clone(), start.denom().clone());
                    for k in 0..*times as usize {
                        let (low, high, more) = &steps[k % steps.len()];
                        top = (&bottom - &top) * low + top * high;
                        bottom *= more;
                    }
                    let p = Rational::new(top, bottom);
                    vec![not(&p), p]
                };
                starts.iter().map(run).collect()
            }
            How::Closed(starts, [low, high], times) => {
                // from 0 to 1 with chance a, and from 1 to 0 with chance b
                let (a, b) = (low, minus(high, meter));
                let both = a + &b;
                meter.add(&both);
                let (settled, shrink) = (a / &both, minus(&both, meter));
                meter.multiply(&settled);
                let (mut power, mut base, mut n) = (rat_one(), shrink, *times);
                while n > 0 {
                    if n & 1 == 1 {
                        power *= &base;
                        meter.multiply(&power);
                    }
                    n >>= 1;
                    if n > 0 {
                        base = &base * &base;
                        meter.multiply(&base);
                    }
                }
                let run = |start: &Rational, meter: &mut _| {
                    let part = &power * (start - &settled);
                    let p = &settled + part;
                    one(p, meter)
                };
                // two more additions and one product for each start
                starts.iter().map(|p| {
                    meter.add(p);
                    meter.multiply(&power);
                    let found = run(p, meter);
                    meter.add(&found[1]);
                    found
                }).collect()
            }
            How::Net(..) => unreachable!("a network has points and no rows"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Counts, Limits};
    use std::collections::BTreeSet;

    #[test]
    fn the_pilot_never_has_a_seed_that_is_kept_back() {
        let (pilot, all) = (specs(true), specs(false));
        assert!(pilot.iter().all(|s| s.split() != "confirm" && !CONFIRM.contains(&s.seed) && s.smallest));
        assert!(pilot.iter().all(|s| all.contains(s)));
        assert!(small().iter().all(|c| c.split != "confirm"));
        let ids: BTreeSet<String> = all.iter().map(Spec::id).collect();
        assert_eq!(ids.len(), all.len());
        // every case with a drawn chance is there for each of the five seeds
        for s in all.iter().filter(|s| s.seed > 0) {
            assert!((1..=5).all(|seed| ids.contains(&Spec { seed, ..s.clone() }.id())), "{}", s.id());
        }
    }

    /// Questions about one model get the same model, and both orders of a model the same answer.
    #[test]
    fn a_question_does_not_change_the_model() {
        for (a, b) in [
            ("product/plain/w8/s1/first", "product/plain/w8/s1/ends"),
            ("hierarchy/plain/w8/s1/root", "hierarchy/plain/w8/s1/child"),
            ("network/mixed/w4/s1/left", "network/mixed/w4/s1/both"),
            ("fitted/switches/w2/s1/whole", "fitted/switches/w2/s1/corner"),
        ] {
            assert_eq!(case(a).unwrap().model, case(b).unwrap().model);
        }
    }

    /// What was written by hand agrees with the library, for every small case and for both ways
    /// to put a model together.
    #[test]
    fn by_hand_agrees_with_the_library() {
        let limits = Limits::default();
        let few = |s: &Spec| s.seed <= 2 && s.width <= if s.family == "repeat" { 15 } else { 8 };
        let mut compared = 0;
        for spec in specs(true).into_iter().filter(few) {
            let case = build(&spec).unwrap();
            let mut counts = Counts::default();
            for (name, hand) in by_hand(&case.id).unwrap() {
                let found = hand.answer(&mut counts).unwrap();
                assert_eq!(counts.held, 0, "{} {name}", case.id);
                match &case.model {
                    Model::Finite(expr) => {
                        let diagram = expr.diagram().unwrap().answer(expr, &case.question, &limits).unwrap();
                        assert_eq!(diagram.differs(&found), None, "{} {name}", case.id);
                        let whole = expr.eager_answer(&expr.eager(&limits).unwrap(), &case.question).unwrap();
                        assert_eq!(whole.differs(&found), None, "{} {name}", case.id);
                    }
                    Model::Network(net) => {
                        let places = net.places(&case.question).unwrap().0;
                        let Answer::Points { values, .. } = &found else { panic!("not points") };
                        for (x, value) in case.points.iter().zip(values) {
                            let whole = net.network.at(x).unwrap();
                            assert_eq!(whole, counted(&net.network, x, &mut ()));
                            let want: Vec<_> = places.iter().map(|&k| crate::plan::Q(whole[k].clone())).collect();
                            assert_eq!(*value, want, "{} {name}", case.id);
                        }
                    }
                }
                compared += 1;
            }
        }
        assert!(compared > 100, "only {compared}");
    }

    /// Leaving out what the question does not reach changes no answer.
    #[test]
    fn what_is_not_reached_does_not_count() {
        for spec in specs(true).into_iter().filter(|s| ["network", "fitted"].contains(&s.family)) {
            let case = build(&spec).unwrap();
            let Model::Network(net) = &case.model else { panic!("not a network") };
            let places = net.places(&case.question).unwrap().0;
            let small = reached(net, &places).unwrap();
            let units = |n: &Network| n.layers().iter().map(|l| l.1.len()).sum::<usize>();
            assert!(!["left", "right"].contains(&spec.ask) || units(&small) < units(&net.network), "{}", case.id);
            for x in &case.points {
                let all = net.network.at(x).unwrap();
                assert_eq!(small.at(x).unwrap(), places.iter().map(|&k| all[k].clone()).collect::<Vec<_>>(), "{}", case.id);
            }
        }
    }

    /// Each unit does on the box what it was made to do, at all points that are tried.
    #[test]
    fn planted_units_do_what_they_should() {
        for (variant, width, seed) in [("stable", 16, 1), ("mixed", 16, 2), ("ambiguous", 16, 3), ("narrow", 4, 1)] {
            let net = planted(variant, width, seed);
            for x in inside(&net.ranges, &mut dice("points", width, seed)) {
                let mut at = x;
                for (l, units) in net.units.iter().enumerate() {
                    let before = layer(&net.layers[l], &at, false, &mut ());
                    for (v, (kind, _)) in before.iter().zip(units) {
                        assert!(*kind != Kind::Dead || *v <= rat_zero());
                        assert!(*kind != Kind::Linear || *v >= rat_zero());
                    }
                    at = before.into_iter().map(|v| v.max(rat_zero())).collect();
                }
            }
        }
    }
}
