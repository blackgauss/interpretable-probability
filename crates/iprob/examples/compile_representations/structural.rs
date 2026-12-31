//! A question about the sum of many independent draws, without a table over all of them.
//!
//! | here | callers | nearest operation | what that lacks |
//! |---|---|---|---|
//! | [`fewest`] | [`classes`]. It stands alone only so that the tests can try it against all partitions | `refine::stable` | a count has no table for one more: that would have a row for every count and a column for every count. And the largest count has no next one, so there is nothing to split it by |
//! | [`breaks`] | [`on_classes`]. It stands alone for the same reason | `quotient::factor` | the largest count, which has no next one |
//! | [`on_classes`] | [`classes`], and `compile::add_up` with every count on its own | `hierarchy::rebuild` | an expression with all counts to start from |
//!
//! **Why this is no `Expr`.** An `Expr` has to give a running count its own wire, and the table that adds one more
//! draw has a number for every count before, every value and every count after. See the test in `tests.rs`: with
//! draws of two values the last table is over the limit of the library from 707 draws on in a chain, and from 158 in a balanced tree. The sum is **supplied**. What can be found is how little of a count
//! a question needs.
//!
//! **What a [`Sum`] means.** Every entry of `draws` is one draw of a count 0, 1, .. with these chances. `uses` says which
//! draws are added up. A draw that is there twice is one draw that counts twice, and no second draw. The
//! question names one of `reads`, which has a value for every count from 0 up to the largest one possible.
//!
//! **The classes.** A map from counts to classes, numbered as they first appear, is good for a question if
//! the value of the read is the same for a whole class, and the class of `a + b` depends only on the classes of
//! `a` and `b`, for all counts whose sum is at most the largest one. Then so many counts can be added in any
//! grouping: adding is associative on counts, and going to classes keeps sums. The class of 0 is
//! the identity.
//!
//! **The reduced expression** of the uses `lo..hi`, for a wire called `name`, is
//!
//! - for one use: a table without inputs to `name`, with the chances of the draw added up in each class,
//! - for more: `then [beside [lo..mid as "a", mid..hi as "b"], table from a, b to name]`, where `mid` is `hi - 1`
//!   for [`crate::record::Order::Left`] and `lo + (hi - lo + 1) / 2` for `Balanced`.
//!
//! A wire has the classes that the counts up to the largest one of its uses can reach, with the labels `0`, `1`, ... As
//! classes are numbered as they appear these are the first ones. The whole is
//! `then [0..n as "sum", table from sum to the read]`. A pair of classes that no two counts reach together does not
//! exist by this rule, as each side has only classes that it can reach, and any two of its counts can be added.
//!
//! This needs every use to be another draw, as `beside` draws every part anew. A draw that is used twice is refused as
//! `unsupported`.
//!
//! **How much work**, for N draws of a count up to v, M = Nv, and c classes. No table over all draws is ever made, and
//! none over all counts unless the question needs all of them.
//!
//! | what | how much |
//! |---|---|
//! | [`fewest`] | at most c (M + 1) comparisons, so (M + 1)^2 / 2 if nothing can be put together, and then mostly one for each distance |
//! | [`breaks`] | M + 1 counts, one time |
//! | gates | N - 1, each with at most c^3 numbers balanced and (v + 1) c^2 to the left, no two of the same shape made twice |
//! | the classes a wire has | those its counts reach, so at the ends of a balanced tree fewer than c |
//! | products of chances | c^2 for a gate balanced, (v + 1) c to the left |
//! | nesting | `4 log2 N` brackets balanced and `4 N` to the left, so to the left a proof has at most 28 draws |
//!
//! With all counts c is M + 1, and all tables together grow like N^3. They are refused before the first is
//! made. If a chance has a common denominator of B bits, the law of m draws has fractions of up to mB bits. To the left every step
//! multiplies a long number by a short one, N^2 B^2 bits in all for each class, and the fractions of the library look for a common divisor of two long numbers
//! each time, which takes longer than the product. Balanced, the long products are few and near the root.

use crate::expr::Expr;
use crate::plan::{refuse, Code, Domain, Named, Outcome, Question, BYTES_PER_ENTRY, Q};
use crate::record::Order;
use crate::work::Work;
use iprob::{rat_one, rat_zero, Arrow, Rational, Space};
use iprob_symmetry::Partition;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// One output: its name and labels, and which label each count has.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadOut {
    pub wire: Named,
    pub of: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sum {
    pub draws: Vec<Vec<Q>>,
    pub uses: Vec<usize>,
    pub reads: Vec<ReadOut>,
}

impl Sum {
    /// The largest count that can come out.
    pub fn most(&self) -> usize {
        self.uses.iter().map(|&k| self.draws[k].len() - 1).sum()
    }

    /// Everything fits together, also what no question needs.
    pub fn checked(self) -> Outcome<Self> {
        let no = |why: String| refuse(Code::Malformed, why);
        for (k, law) in self.draws.iter().enumerate() {
            if law.iter().any(|p| p.0 < rat_zero()) || law.iter().map(|p| &p.0).sum::<Rational>() != rat_one() {
                return no(format!("the chances of draw {k} do not add to 1, or one is below 0"));
            }
        }
        if self.uses.is_empty() || self.uses.iter().any(|&k| k >= self.draws.len()) {
            return no("a sum needs draws that are there".into());
        }
        for read in &self.reads {
            crate::expr::wire(&read.wire.name, &read.wire.labels.iter().map(String::as_str).collect::<Vec<_>>())?;
            if read.of.len() != self.most() + 1 || read.of.iter().any(|&y| y >= read.wire.labels.len()) {
                return no(format!("`{}` needs a label for every count from 0 to {}", read.wire.name, self.most()));
            }
        }
        Ok(self)
    }

    /// The read that a question is about.
    fn asked(&self, question: &Question) -> Outcome<&ReadOut> {
        if question.domain != Domain::All {
            return refuse(Code::Malformed, "a finite model is asked about all of its inputs");
        }
        match question.places(&self.reads.iter().map(|r| r.wire.name.clone()).collect::<Vec<_>>())?[..] {
            [k] => Ok(&self.reads[k]),
            _ => refuse(Code::Unsupported, "a sum is asked for one thing at a time"),
        }
    }
}

/// The most draws of a chain. It is an expression in an expression for every draw, and going through that takes room on the
/// stack: 4,096 draws fit into 4 MiB and not into 2.
const LONGEST: usize = 1 << 12;

/// The class of every count for this question, and the smaller expression by the rule above.
pub fn classes(sum: &Sum, question: &Question, order: Order, work: &mut Work) -> Outcome<(Partition, Expr)> {
    let map = fewest(&sum.asked(question)?.of, work)?;
    let small = on_classes(sum, question, &map, order, work)?;
    Ok((map, small))
}

/// A map with the fewest classes that is good for a read. It only compares values of the read and is not told about
/// parity, thresholds or remainders.
///
/// If a good map has at most `k` classes, two of the counts 0 to `k` are in the same one, say `a < b`. Adding the same to both
/// keeps them together, so from `a` on the read repeats itself every `b - a` counts, as far as it goes. The other way round, if it
/// does that, this is a good map: every count below `a` on its own, and the others by their remainder after dividing by `b - a`. It has `b`
/// classes. So it is enough to try each distance, and to go down from the largest count for as long as the read
/// repeats. This takes at most `k` times as many steps as there are counts. For a threshold the distance is 1, for a
/// remainder `a` is 0, and if no distance below the largest count will do, every count stays on its own.
pub fn fewest(of: &[usize], work: &mut Work) -> Outcome<Partition> {
    let (mut start, mut step) = (of.len() - 1, 1);
    for by in 1..of.len() {
        if by >= start + step {
            break;
        }
        let mut low = of.len() - by;
        while low > 0 {
            work.read(1, 2)?;
            if of[low - 1] != of[low - 1 + by] {
                break;
            }
            low -= 1;
        }
        if low + by < start + step {
            (start, step) = (low, by);
        }
    }
    Ok(Partition::by(of.len(), |n| if n < start { n } else { start + (n - start) % step }))
}

/// Two counts of one class with another value of the read, or with other classes after one more is added. If there are
/// none, the map is good, and that is **the law of the fold**: the class of `a + b` depends only on those of `a` and `b`.
///
/// One more is enough. Let `a` and `a'` be in one class, `b` and `b'` too, and both sums be possible. Then `a' + b` or `a + b'` is possible,
/// as these two add up to the same as the two sums. Go there and then on. Each way adds the same to both counts of a
/// class, one by one, and never goes over the larger of the two ends.
pub fn breaks(map: &Partition, of: &[usize], work: &mut Work) -> Outcome<Option<[usize; 2]>> {
    if map.points() != of.len() {
        return refuse(Code::Malformed, format!("a map for {} counts, and there are {}", map.points(), of.len()));
    }
    work.read(of.len(), 2)?;
    let mut first = vec![None; map.blocks()];
    Ok((0..of.len()).find_map(|n| {
        let f = *first[map.ids()[n]].get_or_insert(n);
        let next = |n: usize| map.ids().get(n + 1);
        (of[f] != of[n] || next(n).is_some_and(|c| next(f) != Some(c))).then_some([f, n])
    }))
}

/// The smaller expression for any map, found here or given by others. The map is checked first. Chances are only
/// looked at here, so the same map does for other chances of the same draws.
pub fn on_classes(sum: &Sum, question: &Question, map: &Partition, order: Order, work: &mut Work) -> Outcome<Expr> {
    let read = sum.asked(question)?;
    if let Some([a, b]) = breaks(map, &read.of, work)? {
        return refuse(Code::Malformed, format!("the counts {a} and {b} are in one class, but `{}` or the class of one more tells them apart", read.wire.name));
    }
    // `beside` draws again for every part, so the same draw must not be in two of them
    let mut used = vec![false; sum.draws.len()];
    if let Some(k) = sum.uses.iter().find(|&&k| std::mem::replace(&mut used[k], true)) {
        return refuse(Code::Unsupported, format!("draw {k} is used twice, and two uses of one draw are not two draws"));
    }
    if order == Order::Left && sum.uses.len() > LONGEST {
        return refuse(Code::TooLong, format!("a chain of {} draws; the limit is {LONGEST}", sum.uses.len()));
    }
    let ends = std::iter::once(0).chain(sum.uses.iter().scan(0, |n, &k| {
        *n += sum.draws[k].len() - 1;
        Some(*n)
    }));
    let mut first = vec![];
    let reach = map.ids().iter().enumerate().map(|(n, &c)| {
        if c == first.len() {
            first.push(n);
        }
        first.len()
    });
    let reach = reach.collect();
    let mut fold = Fold { sum, map, order, ends: ends.collect(), reach, first, gates: HashMap::new(), cells: 0 };
    let all = fold.over(0, sum.uses.len(), "sum", work)?;
    let to = crate::expr::wire(&read.wire.name, &read.wire.labels.iter().map(String::as_str).collect::<Vec<_>>())?;
    work.table([map.blocks(), to.size()])?;
    let says = Arrow::function(&all.to()[0], &to, |c| read.of[fold.first[c]])?;
    let last = Expr::arrow(all.to(), &[to], Arc::new(says))?;
    Expr::then(vec![all, last])
}

/// The classes on both sides and after adding, and the name of the wire.
type Shape = ([usize; 3], &'static str);

struct Fold<'a> {
    sum: &'a Sum,
    map: &'a Partition,
    order: Order,
    /// The largest count of the first so many uses.
    ends: Vec<usize>,
    /// How many classes the counts from 0 to this one have.
    reach: Vec<usize>,
    /// The smallest count of each class.
    first: Vec<usize>,
    /// Gates of one shape are one table. `None` until it is made.
    gates: HashMap<Shape, Option<Arc<Arrow>>>,
    cells: usize,
}

impl Fold<'_> {
    fn over(&mut self, from: usize, to: usize, name: &'static str, work: &mut Work) -> Outcome<Expr> {
        let blocks = |a: usize, b: usize| self.reach[self.ends[b] - self.ends[a]];
        if to - from == 1 {
            let law = &self.sum.draws[self.sum.uses[from]];
            work.table([law.len()])?;
            work.read(1, law.len())?;
            let mut row = vec![rat_zero(); blocks(from, to)];
            law.iter().enumerate().for_each(|(n, p)| row[self.map.ids()[n]] += &p.0);
            return Expr::state(&Space::numbered(name, row.len())?, &row);
        }
        let middle = match self.order {
            Order::Left => to - 1,
            Order::Balanced => from + (to - from).div_ceil(2),
        };
        let shape = ([blocks(from, middle), blocks(middle, to), blocks(from, to)], name);
        // All tables on the way down are asked for before the first of them is made.
        if !self.gates.contains_key(&shape) {
            self.cells += work.table(shape.0)?;
            if self.cells.saturating_mul(BYTES_PER_ENTRY) > work.caps.plan.bytes {
                return refuse(Code::TooLarge, format!("the tables for adding have more than {} numbers together", work.caps.plan.bytes / BYTES_PER_ENTRY));
            }
            self.gates.insert(shape, None);
        }
        let both = Expr::beside(vec![self.over(from, middle, "a", work)?, self.over(middle, to, "b", work)?])?;
        let gate = match &self.gates[&shape] {
            Some(gate) => gate.clone(),
            None => {
                let right = shape.0[1];
                let add = |x: usize| self.map.ids()[self.first[x / right] + self.first[x % right]];
                let gate = Arc::new(Arrow::function(&both.to()[0].times(&both.to()[1]), &Space::numbered(name, shape.0[2])?, add)?);
                self.gates.insert(shape, Some(gate.clone()));
                gate
            }
        };
        let end = Space::numbered(name, shape.0[2])?;
        let gate = Expr::arrow(both.to(), &[end], gate)?;
        Expr::then(vec![both, gate])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::What;
    use crate::finite;
    use crate::hierarchy::{cut, piece};
    use crate::plan::{Answer, Counts, Limits, Rules, Size};
    use crate::work::Caps;
    use iprob::rat_int;

    fn work() -> Work {
        Work::new(Caps::default())
    }

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// Reads by a rule. The labels do not say what the rule is.
    fn sum(draws: Vec<Vec<Rational>>, reads: &[(&str, &dyn Fn(usize) -> usize)]) -> Sum {
        let most: usize = draws.iter().map(|d| d.len() - 1).sum();
        let read = |&(name, f): &(&str, &dyn Fn(usize) -> usize)| {
            let of: Vec<usize> = (0..=most).map(f).collect();
            let labels = (0..=*of.iter().max().unwrap()).map(|k| format!("l{k}")).collect();
            ReadOut { wire: Named { name: name.into(), labels }, of }
        };
        let uses = (0..draws.len()).collect();
        Sum { draws: draws.into_iter().map(|d| d.into_iter().map(Q).collect()).collect(), uses, reads: reads.iter().map(read).collect() }.checked().unwrap()
    }

    /// Coins with different chances. None is fair, as one fair coin makes the whole sum even with 1/2, whatever the others are,
    /// and then a wrong way can be right by luck.
    fn coins(n: usize) -> Vec<Vec<Rational>> {
        (0..n as i64).map(|k| r(1 + k * 7 % 11, 25 + k % 5)).map(|p| vec![rat_int(1) - &p, p]).collect()
    }

    /// Three questions about one sum.
    fn three(draws: Vec<Vec<Rational>>) -> Sum {
        sum(draws, &[("parity", &|n| n % 2), ("seven", &|n| (n >= 7) as usize), ("count", &|n| n)])
    }

    fn law(expr: &Expr, name: &str) -> Vec<Rational> {
        let (_, ready) = finite::compile(expr, &Question::about(&[name]), &Rules::all(), &Limits::default()).unwrap();
        let Answer::Table { rows, .. } = ready.run(&mut Counts::default()).unwrap() else { panic!("a finite model") };
        rows[0].iter().map(|p| p.0.clone()).collect()
    }

    /// The simplest way: carry the chances of all counts, and add one draw at a time.
    fn stream(sum: &Sum, read: usize) -> Vec<Rational> {
        let mut now = vec![rat_int(1)];
        for &k in &sum.uses {
            let mut next = vec![rat_zero(); now.len() + sum.draws[k].len() - 1];
            now.iter().enumerate().for_each(|(n, p)| sum.draws[k].iter().enumerate().for_each(|(m, q)| next[n + m] += p * &q.0));
            now = next;
        }
        let read = &sum.reads[read];
        let mut out = vec![rat_zero(); read.wire.labels.len()];
        now.iter().zip(&read.of).for_each(|(p, &y)| out[y] += p);
        out
    }

    /// Whether the class of a sum depends only on the classes, by trying all pairs of pairs.
    fn good(map: &Partition, of: &[usize]) -> bool {
        let (n, c) = (of.len(), map.ids());
        let mut seen = HashMap::new();
        (0..n).all(|a| *seen.entry((c[a], n)).or_insert(of[a]) == of[a]) && (0..n).all(|a| (0..n - a).all(|b| *seen.entry((c[a], c[b])).or_insert(c[a + b]) == c[a + b]))
    }

    fn partitions(points: usize) -> Vec<Partition> {
        let mut out = vec![vec![0]];
        for _ in 1..points {
            out = out.into_iter().flat_map(|p: Vec<usize>| (0..=p.iter().max().unwrap() + 1).map(move |b| [&p[..], &[b]].concat())).collect();
        }
        out.iter().map(|p| Partition::by(points, |x| p[x])).collect()
    }

    /// For every read of up to six counts with up to three values: no map that is good by trying everything has fewer
    /// classes than the one that is found, and `breaks` says the same as trying everything for every map.
    #[test]
    fn no_good_map_has_fewer_classes() {
        for n in 1..=6 {
            let all = partitions(n);
            for code in 0..3usize.pow(n as u32) {
                let of: Vec<usize> = (0..n).map(|k| code / 3usize.pow(k as u32) % 3).collect();
                let found = fewest(&of, &mut work()).unwrap();
                assert!(good(&found, &of));
                for map in &all {
                    let is = good(map, &of);
                    assert_eq!(breaks(map, &of, &mut work()).unwrap().is_none(), is, "{map:?} {of:?}");
                    assert!(!is || map.blocks() >= found.blocks(), "{map:?} {of:?}");
                }
            }
        }
    }

    /// The classes come from the read alone: 2 for parity, 8 for a threshold of 7, 5 for a remainder after a start, and all for the count.
    /// The threshold keeps `min(7, n)`, for which the rule of the brief holds.
    #[test]
    fn classes_of_some_reads() {
        let blocks = |f: &dyn Fn(usize) -> usize| fewest(&(0..200).map(f).collect::<Vec<_>>(), &mut work()).unwrap();
        assert_eq!(blocks(&|n| n % 2).blocks(), 2);
        assert_eq!(blocks(&|n| (n >= 7) as usize), Partition::by(200, |n| n.min(7)));
        assert_eq!(blocks(&|n| if n < 2 { n } else { 2 + n % 3 }).blocks(), 5);
        assert_eq!(blocks(&|n| n).blocks(), 200);
        assert_eq!(blocks(&|_| 0).blocks(), 1);
        // a break at the very end is seen
        assert_eq!(blocks(&|n| if n == 199 { 5 } else { n % 2 }).blocks(), 200);
        assert!((0..60).all(|a: usize| (0..60).all(|b| (a + b).min(7) == (a.min(7) + b.min(7)).min(7))));
    }

    #[test]
    fn a_wrong_threshold_is_found() {
        let model = three(coins(12));
        let (question, six) = (Question::about(&["seven"]), Partition::by(13, |n| n.min(6)));
        assert_eq!(breaks(&six, &model.reads[1].of, &mut work()).unwrap(), Some([6, 7]));
        assert_eq!(on_classes(&model, &question, &six, Order::Left, &mut work()).unwrap_err().code, Code::Malformed);
        // The read alone is no map for adding: 0 and 6 are both below 7, and with one more they differ.
        assert_eq!(breaks(&Partition::by(13, |n| n >= 7), &model.reads[1].of, &mut work()).unwrap(), Some([0, 6]));
        // A finer map is not the smallest and is right.
        let finer = on_classes(&model, &question, &Partition::by(13, |n| n.min(9)), Order::Balanced, &mut work()).unwrap();
        assert_eq!(law(&finer, "seven"), stream(&model, 1));
    }

    /// Left, balanced and one draw at a time agree with each other, also for draws of several values and sizes that are no power of
    /// two. For up to 10 draws they agree with going through all ways the draws can come out.
    #[test]
    fn every_order_gives_the_same_law() {
        let mixed = |n: usize| (0..n as i64).map(|k| (0..1 + k % 4).map(|v| r(1 + (v * 3 + k) % 5, 1)).collect::<Vec<_>>()).map(|w| { let all: Rational = w.iter().sum(); w.iter().map(|x| x / &all).collect() }).collect();
        for draws in [coins(1), coins(2), coins(7), coins(10), coins(33), mixed(1), mixed(9), mixed(20)] {
            let model = three(draws);
            for (k, name) in ["parity", "seven", "count"].into_iter().enumerate() {
                let want = stream(&model, k);
                for order in [Order::Left, Order::Balanced] {
                    let (map, small) = classes(&model, &Question::about(&[name]), order, &mut work()).unwrap();
                    assert_eq!(law(&small, name), want, "{name} {order:?}");
                    assert!(small.flat().wires.iter().all(|w| w.size() <= map.blocks().max(model.reads[k].wire.labels.len())));
                }
                if model.draws.len() <= 10 {
                    let sizes: Vec<usize> = model.draws.iter().map(Vec::len).collect();
                    let mut all = vec![rat_zero(); want.len()];
                    let mut oracle = Work::new(Caps::tiny());
                    oracle.joint(&Size::product(sizes.iter().copied())).unwrap();
                    for x in 0..sizes.iter().product() {
                        let at = crate::plan::digits(x, &sizes);
                        all[model.reads[k].of[at.iter().sum::<usize>()]] += at.iter().zip(&model.draws).map(|(&v, d)| &d[v].0).product::<Rational>();
                    }
                    assert_eq!(all, want);
                }
            }
        }
    }

    /// One coin that counts twice is always even. Two coins like it are not, so the shared draw is refused and not drawn twice.
    #[test]
    fn a_shared_draw_is_not_two_draws() {
        let third = vec![r(2, 3), r(1, 3)];
        let two = sum(vec![third.clone(), third.clone()], &[("parity", &|n| n % 2)]);
        let shared = Sum { uses: vec![0, 0], ..two.clone() }.checked().unwrap();
        let question = Question::about(&["parity"]);
        let (_, small) = classes(&two, &question, Order::Left, &mut work()).unwrap();
        assert_eq!(law(&small, "parity"), [r(5, 9), r(4, 9)]);
        let once: Vec<Rational> = (0..2).map(|odd| (0..2).filter(|v| 2 * v % 2 == odd).map(|v| third[v].clone()).sum()).collect();
        assert_eq!(once, [rat_int(1), rat_int(0)]);
        for order in [Order::Left, Order::Balanced] {
            assert_eq!(classes(&shared, &question, order, &mut work()).unwrap_err().code, Code::Unsupported);
        }
    }

    /// Prove one piece after the other, and give the last law and the most brackets and tables of any piece.
    fn in_pieces(small: &Expr, name: &str, most: usize) -> (Vec<Rational>, usize, usize) {
        let parts = cut(small, most).unwrap();
        let (mut laws, mut tables) = (vec![], 0);
        for k in 0..parts.len() {
            let model = piece(small, &parts, k, &laws).unwrap();
            tables = tables.max(model.flat().nodes.len());
            let name = if k + 1 == parts.len() { name.to_string() } else { model.to()[0].name() };
            laws.push(law(&model, &name));
        }
        (laws.pop().unwrap(), parts.len(), tables)
    }

    /// 1,024 draws: narrow tables whatever the order, one table for each shape, and the law of the plain way. The counts themselves are refused before
    /// anything is made. A chain is deep, so this has a thread with more room.
    #[test]
    fn a_thousand_draws() {
        let run = || {
            let n = 1_024;
            let model = sum(coins(n), &[("parity", &|n| n % 2), ("seven", &|n| (n >= 7) as usize), ("mod5", &|n| n % 5), ("count", &|n| n)]);
            for (k, (name, width)) in [("parity", 2), ("seven", 8), ("mod5", 5)].into_iter().enumerate() {
                let want = stream_classes(&model, k);
                for order in [Order::Left, Order::Balanced] {
                    let mut work = work();
                    let (map, small) = classes(&model, &Question::about(&[name]), order, &mut work).unwrap();
                    assert_eq!((map.blocks(), work.visited()), (width, 0));
                    let flat = small.flat();
                    let tables: Vec<_> = flat.nodes.iter().map(|n| if let What::Table(t) = &n.what { t.clone() } else { panic!() }).collect();
                    let mut gates: Vec<_> = tables.iter().filter(|t| t.source().size() > 1).map(Arc::as_ptr).collect();
                    gates.sort_unstable();
                    gates.dedup();
                    assert!(flat.nodes.len() == 2 * n && gates.len() <= 24, "{}", gates.len());
                    assert!(tables.iter().all(|t| t.source().size() * t.target().size() <= width.pow(3)));
                    let (got, parts, most) = in_pieces(&small, name, 256);
                    assert_eq!(got, want, "{name} {order:?}");
                    assert!(parts > 4 && most <= 256);
                }
            }
            for order in [Order::Left, Order::Balanced] {
                let mut work = work();
                assert_eq!(classes(&model, &Question::about(&["count"]), order, &mut work).unwrap_err().code, Code::TooLarge);
                assert!(work.numbers() < 10 * n as u64);
            }
        };
        std::thread::Builder::new().stack_size(64 << 20).spawn(run).unwrap().join().unwrap();
    }

    /// One draw at a time, with the classes known: the simplest way that has as little to carry.
    fn stream_classes(sum: &Sum, read: usize) -> Vec<Rational> {
        let read = &sum.reads[read];
        let map = fewest(&read.of, &mut work()).unwrap();
        let first: Vec<usize> = map.members().iter().map(|c| c[0]).collect();
        let mut now = vec![rat_int(1)];
        now.resize(map.blocks(), rat_zero());
        for &k in &sum.uses {
            let mut next = vec![rat_zero(); now.len()];
            for (c, p) in now.iter().enumerate().filter(|(_, p)| **p != rat_zero()) {
                sum.draws[k].iter().enumerate().for_each(|(m, q)| next[map.ids()[first[c] + m]] += p * &q.0);
            }
            now = next;
        }
        let mut out = vec![rat_zero(); read.wire.labels.len()];
        now.iter().zip(&first).for_each(|(p, &n)| out[read.of[n]] += p);
        out
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        let model = three(coins(5));
        let code = |outputs: &[&str]| classes(&model, &Question::about(outputs), Order::Left, &mut work()).unwrap_err().code;
        assert_eq!([code(&["other"]), code(&[]), code(&["parity", "seven"])], [Code::UnknownOutput, Code::Malformed, Code::Unsupported]);
        assert_eq!(breaks(&Partition::by(5, |_| 0), &model.reads[0].of, &mut work()).unwrap_err().code, Code::Malformed);
        let long = sum(coins(LONGEST + 1), &[("parity", &|n| n % 2)]);
        assert_eq!(classes(&long, &Question::about(&["parity"]), Order::Left, &mut work()).unwrap_err().code, Code::TooLong);
        assert!(classes(&long, &Question::about(&["parity"]), Order::Balanced, &mut work()).is_ok());
        for wrong in [Sum { uses: vec![], ..model.clone() }, Sum { uses: vec![0, 9], ..model.clone() }, Sum { uses: vec![0, 1], ..model.clone() }] {
            assert_eq!(wrong.checked().unwrap_err().code, Code::Malformed);
        }
    }
}
