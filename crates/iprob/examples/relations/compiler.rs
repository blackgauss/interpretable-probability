//! One product of two tables, done in several ways that must all give the same fractions.
//!
//! For an input `x` and an output `y` each way adds up `first[x][h] * next[h][y]` over the places
//! `h` in between, in the order of `h`. They differ in how they find the products that are not 0,
//! and in the numbers they use. A product is only left out if one of its two numbers was read and
//! is 0, so an output that is never reached gets an exact 0.

use crate::bench::Case;
use crate::expr::Expr;
use crate::finite::{self, Ready};
use crate::plan::{log2_up, refuse, Answer, Code, Counts, Estimate, Limits, Outcome, Question, Refusal, Rules, Size};
use crate::support::positive;
use iprob::{rat_zero, Arrow, Rational, Space};
use iprob_symmetry::Relation;
use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use serde::{Deserialize, Serialize};
use std::mem::{size_of, size_of_val};
use std::ops::{AddAssign, Mul};
use std::sync::Arc;

/// What was done, counted by the ways themselves, also while they are timed. Add up whole lists
/// at once, not one by one, so that counting costs next to nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    /// Numbers of a table that were compared with 0.
    pub scanned: u64,
    /// Inputs with a place in between and an output that were looked at, also if skipped then.
    pub visited: u64,
    /// Operations that were carried out on two numbers, fractions or whole.
    pub multiplications: u64,
    pub additions: u64,
    /// What an index takes, by the sizes of its lists. 0 if there is none. If each use makes its
    /// own, it is the largest of them.
    pub index_bytes: u64,
}

/// A way that is ready. It can be called many times and keeps no answer.
pub type Use<'a, T> = Box<dyn Fn(&mut Work) -> Outcome<T> + 'a>;

/// All ways, in the order in which they are run.
///
/// | way | what it is |
/// |---|---|
/// | `arrow` | `Arrow::then`, the reference |
/// | `compiler` | the plan of `compile_exactly`, run by its own unchanged loop |
/// | `dense` | input, output, place in between, as the compiler does it, with a cheap test for 0 |
/// | `rows` | input, place in between, output, straight from the tables. A place that the input does not lead to is skipped with its whole row |
/// | `index` | the same, on lists of the places above 0 that are made first |
/// | `graph` | the same, on the lists of one `iprob_symmetry::Relation` |
/// | `whole` | `dense` in whole numbers |
/// | `rows, whole` | `rows` in whole numbers |
/// | `index, whole` | `index` in whole numbers |
/// | `compiler, index` | the opt-in path of the compiler, on the same plan as `compiler`. It makes its lists in every use |
///
/// `rows` makes no list, so what `index` gains must be a gain over `rows`. In whole numbers each
/// row of the first table has a denominator of its own, and the second table has one.
pub const WAYS: [&str; 10] = ["arrow", "compiler", "dense", "rows", "index", "graph", "whole", "rows, whole", "index, whole", "compiler, index"];

/// Get ready: plan, make an index, or change to whole numbers. All of this is timed once. The
/// `work` is for getting ready alone. A use gives one row for each input, in the order of its
/// points, and one number for each output.
///
/// The spaces are compared first, and everything too large is refused before it is made.
pub fn prepare<'a>(way: &str, first: &'a Arrow, next: &'a Arrow, limits: &Limits, work: &mut Work) -> Outcome<Use<'a, Vec<Vec<Rational>>>> {
    if first.target() != next.source() {
        return refuse(Code::Malformed, "the second table starts somewhere else than the first one ends");
    }
    let tables @ [a, b] = [first, next].map(|t| t.kernel().rows());
    let sizes @ [inputs, between, outputs] = [first.source(), first.target(), next.target()].map(Space::size);
    if !WAYS.contains(&way) {
        return refuse(Code::Malformed, format!("there is no way `{way}`"));
    }
    let (way, whole) = way.strip_suffix(", whole").map_or((way, way == "whole"), |way| (way, true));
    // for whole numbers, what each input is to be divided by, and the whole second table
    let under = whole.then(|| (a.iter().map(|row| common(row)).collect::<Vec<_>>(), b.iter().fold(BigInt::from(1), |c, row| c.lcm(&common(row)))));
    let bits = match &under {
        Some((own, all)) => own.iter().map(BigInt::bits).max().unwrap_or(1) + all.bits(),
        None => {
            // a sum has no denominator longer than those of all its products together
            let longest = |t: &[Vec<Rational>]| t.iter().flatten().map(|p| p.denom().bits()).max().unwrap_or(1);
            (longest(a) + longest(b)).saturating_mul(between as u64)
        }
    };
    allow(sizes, bits, limits)?;
    let whole = under.map(|(own, all)| Whole::new(tables, own, all, work));
    let cells = (between * (inputs + outputs)) as u64;
    Ok(match way {
        "arrow" => Box::new(move |work| {
            // it multiplies and adds every number, 0 or not, and starts each sum from 0
            let all = (inputs * between * outputs) as u64;
            work.visited += all;
            work.multiplications += all;
            work.additions += all;
            Ok(first.then(next)?.kernel().rows().to_vec())
        }),
        "compiler" | "compiler, index" => {
            let (ready, on_lists) = (planned(first, next, limits)?, way == "compiler, index");
            // Its loop does not say what it looks at, so this is worked out from how it goes. It
            // reads the second number only if the first is not 0. After the product it copies the
            // whole table, with another test for 0, before that is laid out.
            let copied = inputs * outputs;
            let led: usize = a.iter().map(|row| positive(row).count()).sum();
            let asked = if on_lists { between * (inputs + outputs) } else { 0 };
            let loops = [asked + copied * between + led * outputs, copied * between, 0];
            Box::new(move |work| {
                let (mut counts, mut looked) = (Counts::default(), None);
                let answer = if on_lists { ready.run_on_lists(&mut counts, &mut |seen| looked = Some(seen))? } else { ready.run(&mut counts)? };
                let Answer::Table { rows, .. } = answer else { unreachable!("a finite plan gives a table") };
                // without lists it was the loop, also if they were asked for, and seen not to pay
                let [scanned, visited, bytes] = looked.unwrap_or(loops);
                work.scanned += (scanned + copied) as u64;
                work.visited += (visited + copied) as u64;
                work.index_bytes = work.index_bytes.max(bytes as u64);
                work.multiplications += counts.multiplications;
                work.additions += counts.additions;
                Ok(rows.into_iter().map(|row| row.into_iter().map(|p| p.0).collect()).collect())
            })
        }
        "dense" | "whole" => Box::new(move |work| {
            Ok(match &whole {
                None => fractions(dense(tables, |p| p.numer().sign() == Sign::Plus, work), |_, p| p),
                Some(w) => fractions(dense(w.tables(), |n| n.sign() == Sign::Plus, work), |x, n| w.divided(x, n)),
            })
        }),
        "rows" => Box::new(move |work| {
            // each row that it comes to is read again
            Ok(follow(tables, &whole, true, |x| positive(&a[x]), |h| positive(&b[h]), work))
        }),
        "index" => {
            let [from, to] = tables.map(|t| t.iter().map(|row| positive(row).collect::<Vec<usize>>()).collect::<Vec<_>>());
            work.scanned += cells;
            work.index_bytes += from.iter().chain(&to).map(|l| size_of_val(l) + l.capacity() * size_of::<usize>()).sum::<usize>() as u64;
            Box::new(move |work| Ok(follow(tables, &whole, false, |x| from[x].iter().copied(), |h| to[h].iter().copied(), work)))
        }
        "graph" => {
            // the inputs, then the places in between, then the outputs, each with a color
            let points: Vec<u8> = [0, 1, 2].iter().zip(sizes).flat_map(|(&k, n)| std::iter::repeat_n(k, n)).collect();
            let (h, y) = (inputs, inputs + between);
            let edges = |t: &'a [Vec<Rational>], up: usize, across: usize| t.iter().enumerate().flat_map(move |(k, row)| positive(row).map(move |j| (up + k, across + j, ())));
            let graph = Relation::new(&points, edges(a, 0, h).chain(edges(b, h, y)))?;
            work.scanned += cells;
            // each edge is there twice, by its start and by its end
            let ends = |k: usize| size_of_val(graph.from(k)) + size_of_val(Relation::into(&graph, k)) + 2 * size_of::<Vec<(usize, u32)>>() + size_of::<u32>();
            work.index_bytes += (0..points.len()).map(ends).sum::<usize>() as u64;
            Box::new(move |work| Ok(follow(tables, &whole, false, |x| graph.from(x).iter().map(move |e| e.0 - h), |k| graph.from(h + k).iter().map(move |e| e.0 - y), work)))
        }
        _ => unreachable!("all ways are above"),
    })
}

/// Say no to a product that is over a limit, before anything is made. `bits` is the longest that a
/// denominator can get, but for what the sums add.
fn allow([inputs, between, outputs]: [usize; 3], bits: u64, limits: &Limits) -> Outcome<()> {
    let (all, entries) = (Size::product([inputs, between, outputs]), Size::product([inputs, outputs]));
    limits.allow(&Estimate {
        largest_table: entries.clone(),
        peak_entries: entries,
        multiplications: all.clone(),
        additions: all,
        bits: Size((bits + log2_up(&Size::of(between))).into()),
        ..Estimate::default()
    })
}

/// The plan of the other example for these two tables, ready to run.
fn planned(first: &Arrow, next: &Arrow, limits: &Limits) -> Outcome<Ready> {
    let one = |t: &Arrow| Expr::arrow(&[t.source().clone()], &[t.target().clone()], Arc::new(t.clone()));
    let model = Expr::then(vec![one(first)?, one(next)?])?;
    Ok(finite::compile(&model, &Question::about(&[&next.target().name()]), &Rules::all(), limits)?.1)
}

/// Two tables in whole numbers. Each row of the first one has a denominator of its own.
struct Whole {
    values: [Vec<Vec<BigInt>>; 2],
    /// What the sums for each input are to be divided by.
    under: Vec<BigInt>,
}

/// The smallest common denominator of a row.
fn common(row: &[Rational]) -> BigInt {
    row.iter().fold(BigInt::from(1), |c, p| if c.is_multiple_of(p.denom()) { c } else { c.lcm(p.denom()) })
}

impl Whole {
    fn new([a, b]: [&[Vec<Rational>]; 2], own: Vec<BigInt>, all: BigInt, work: &mut Work) -> Self {
        let mut times = |row: &[Rational], under: &BigInt| {
            let mut out = vec![BigInt::from(0); row.len()];
            for k in positive(row) {
                work.multiplications += 1;
                out[k] = row[k].numer() * (under / row[k].denom());
            }
            work.scanned += row.len() as u64;
            out
        };
        let values = [a.iter().zip(&own).map(|(row, under)| times(row, under)).collect(), b.iter().map(|row| times(row, &all)).collect()];
        Self { values, under: own.iter().map(|under| under * &all).collect() }
    }

    fn tables(&self) -> [&[Vec<BigInt>]; 2] {
        [&self.values[0], &self.values[1]]
    }

    fn divided(&self, x: usize, n: BigInt) -> Rational {
        Rational::new(n, self.under[x].clone())
    }
}

/// Sums as fractions, and an exact 0 where there was nothing to add up.
fn fractions<N>(found: Vec<Vec<Option<N>>>, end: impl Fn(usize, N) -> Rational) -> Vec<Vec<Rational>> {
    found.into_iter().enumerate().map(|(x, row)| row.into_iter().map(|sum| sum.map_or_else(rat_zero, |n| end(x, n))).collect()).collect()
}

/// For each output look at every place in between.
fn dense<N>([a, b]: [&[Vec<N>]; 2], above: impl Fn(&N) -> bool, work: &mut Work) -> Vec<Vec<Option<N>>>
where
    N: AddAssign,
    for<'n> &'n N: Mul<&'n N, Output = N>,
{
    let outputs = b[0].len();
    let (mut led, mut done, mut made) = (0, 0, 0);
    let mut cell = |row: &Vec<N>, y: usize| {
        let mut total: Option<N> = None;
        for (p, next) in row.iter().zip(b) {
            if above(p) {
                led += 1;
                if above(&next[y]) {
                    done += 1;
                    add(&mut total, p * &next[y]);
                }
            }
        }
        made += u64::from(total.is_some());
        total
    };
    let out = a.iter().map(|row| (0..outputs).map(|y| cell(row, y)).collect()).collect();
    let all = (a.len() * b.len() * outputs) as u64;
    work.visited += all;
    work.scanned += all + led;
    work.multiplications += done;
    work.additions += done - made;
    out
}

fn add<N: AddAssign>(total: &mut Option<N>, more: N) {
    match total {
        Some(t) => *t += more,
        None => *total = Some(more),
    }
}

/// Go only where the lists lead, and add up in fractions, or in whole numbers if there are some.
/// `scans` says that the lists are read from the rows of the tables on the way.
fn follow<I: Iterator<Item = usize>, J: Iterator<Item = usize>>(
    tables: [&[Vec<Rational>]; 2],
    whole: &Option<Whole>,
    scans: bool,
    first: impl Fn(usize) -> I,
    next: impl Fn(usize) -> J,
    work: &mut Work,
) -> Vec<Vec<Rational>> {
    match whole {
        None => fractions(followed(tables, scans, first, next, work), |_, p| p),
        Some(w) => fractions(followed(w.tables(), scans, first, next, work), |x, n| w.divided(x, n)),
    }
}

/// For one output the places in between come up in the same order as in [`dense`]. Two ways to
/// the same output are two products.
fn followed<N, I, J>([a, b]: [&[Vec<N>]; 2], scans: bool, first: impl Fn(usize) -> I, next: impl Fn(usize) -> J, work: &mut Work) -> Vec<Vec<Option<N>>>
where
    N: AddAssign,
    for<'n> &'n N: Mul<&'n N, Output = N>,
    I: Iterator<Item = usize>,
    J: Iterator<Item = usize>,
{
    let outputs = b[0].len();
    let (mut led, mut done, mut made) = (0, 0, 0);
    let row = |x: usize| {
        let mut out: Vec<Option<N>> = (0..outputs).map(|_| None).collect();
        for h in first(x) {
            led += 1;
            for y in next(h) {
                done += 1;
                add(&mut out[y], &a[x][h] * &b[h][y]);
            }
        }
        made += out.iter().flatten().count() as u64;
        out
    };
    let out = (0..a.len()).map(row).collect();
    let read = led * outputs as u64;
    work.scanned += if scans { (a.len() * b.len()) as u64 + read } else { 0 };
    work.visited += if scans { read } else { done };
    work.multiplications += done;
    work.additions += done - made;
    out
}

/// Compare all ways on small cases, and say in a few words what was compared.
pub fn check() -> Outcome<String> {
    let mut cases = small()?;
    for id in crate::bench::cases(true)?.iter().filter(|id| id.starts_with("product/")) {
        cases.push((id.clone(), Case::read(id)?.tables()?));
    }
    let (mut answers, mut lists) = (0, 0);
    for (name, [first, next]) in &cases {
        let (compared, on_lists) = compare(first, next).map_err(|why| Refusal { why: format!("{name}: {}", why.why), ..why })?;
        answers += compared;
        lists += usize::from(on_lists);
    }
    require(0 < lists && lists < cases.len(), || "the compiler has to take lists for some pairs, and the loop for others".into())?;
    Ok(format!("{answers} answers of {} ways on {} pairs of tables are those of `Arrow::then`, number by number, and the counts are right. The compiler took lists for {lists} pairs", WAYS.len(), cases.len()))
}

fn require(holds: bool, what: impl FnOnce() -> String) -> Outcome<()> {
    if holds { Ok(()) } else { refuse(Code::Malformed, what()) }
}

/// Do these tables in all ways. The counts are compared with ones that are made here by looking
/// at every input, place in between and output.
///
/// Gives how many answers were compared, and if the compiler took lists.
fn compare(first: &Arrow, next: &Arrow) -> Outcome<(usize, bool)> {
    let limits = Limits::default();
    let want = first.then(next)?;
    let [inputs, between, outputs] = [first.source(), first.target(), next.target()].map(Space::size);
    let zero = rat_zero();
    let (mut products, mut led) = (0, 0);
    for (x, h, y) in (0..inputs).flat_map(|x| (0..between).flat_map(move |h| (0..outputs).map(move |y| (x, h, y)))) {
        led += u64::from(first.at(x)[h] != zero);
        products += u64::from(first.at(x)[h] != zero && next.at(h)[y] != zero);
    }
    let below = next.kernel().rows().iter().flatten().filter(|p| **p != zero).count() as u64;
    let made = want.kernel().rows().iter().flatten().filter(|p| **p != zero).count() as u64;
    let [all, copied, cells] = [inputs * between * outputs, inputs * outputs, between * (inputs + outputs)].map(|n| n as u64);
    let mut on_lists = false;
    for way in WAYS {
        let (mut before, mut work) = (Work::default(), Work::default());
        let ready = prepare(way, first, next, &limits, &mut before)?;
        for _ in 0..2 {
            work = Work::default();
            let found = ready(&mut work)?;
            require(found == want.kernel().rows(), || format!("`{way}` gives other fractions than `arrow`"))?;
        }
        // the compiler takes lists only if they can save something
        let (read, most) = (2 * cells, led.min(below * inputs as u64));
        let lists = way == "compiler, index" && read + most < all;
        on_lists |= lists;
        let looked = match way {
            "arrow" => [0, all],
            _ if lists => [read + copied, products + copied],
            "compiler" => [all + led + copied, all + copied],
            "compiler, index" => [cells + all + led + copied, all + copied],
            "dense" | "whole" => [all + led, all],
            "rows" | "rows, whole" => [(inputs * between) as u64 + led, led],
            _ => [0, products],
        };
        let done = if way == "arrow" { [all, all] } else { [products, products - made] };
        require([work.scanned, work.visited, work.multiplications, work.additions] == [looked[0], looked[1], done[0], done[1]], || format!("`{way}` counts {work:?}"))?;
        let listed = ["index", "graph", "index, whole"].contains(&way);
        let turned = way.ends_with("whole");
        require(before.scanned == cells * (u64::from(listed) + u64::from(turned)) && (before.index_bytes > 0) == listed && (work.index_bytes > 0) == lists, || format!("`{way}` counts {before:?} for getting ready, and {work:?}"))?;
    }
    Ok((2 * WAYS.len(), on_lists))
}

/// Pairs of tables that are easy to get wrong.
fn small() -> Outcome<Vec<(String, [Arrow; 2])>> {
    let r = |a: i64, b: i64| Rational::new(a.into(), b.into());
    let table = |from: &Space, to: &Space, rows: &[&[Rational]]| Arrow::new(from, to, &rows.iter().map(|row| row.to_vec()).collect::<Vec<_>>());
    let (none, one, half, third) = (r(0, 1), r(1, 1), r(1, 2), r(1, 3));
    let (start, coin) = (Space::new("start", &["go"])?, Space::new("coin", &["0", "1"])?);
    let (x, h, y) = (Space::numbered("x", 2)?, Space::numbered("h", 3)?, Space::numbered("y", 2)?);
    let two = Space::new("two", &["00", "01", "10", "11"])?;
    let toss = table(&start, &coin, &[&[half.clone(), half.clone()]])?;
    let first = table(&x, &h, &[&[half.clone(), half.clone(), none.clone()], &[none.clone(), none.clone(), one.clone()]])?;
    let last = |row: &[Rational]| table(&h, &y, &[&[one.clone(), none.clone()], &[one.clone(), none.clone()], row]);
    let tiny = Rational::new(1.into(), BigInt::from(10).pow(400));
    let rare = table(&x, &h, &[&[tiny.clone(), &one - &tiny, none.clone()], &[none.clone(), one.clone(), none.clone()]])?;
    let apart = table(&h, &y, &[&[none.clone(), one.clone()], &[one.clone(), none.clone()], &[half.clone(), half.clone()]])?;
    let more = Space::numbered("more", 5)?;
    let wide = table(&coin, &more, &[&[none.clone(), third.clone(), none.clone(), &one - &third, none.clone()], &[none.clone(), none.clone(), none.clone(), one.clone(), none.clone()]])?;
    let onto = Arrow::function(&two, &coin, |k| k / 3)?;
    Ok([
        ("the demo", [first.clone(), last(&[third.clone(), &one - &third])?]),
        ("the demo with another last row", [first.clone(), last(&[half.clone(), half.clone()])?]),
        ("the demo with another place at 0", [first, last(&[none.clone(), one.clone()])?]),
        ("a coin that is copied", [toss.clone(), Arrow::function(&coin, &two, |k| 3 * k)?]),
        // the second coin does not depend on the first, but each coin alone looks the same
        ("two coins", [toss.clone(), table(&coin, &two, &[&[half.clone(), half.clone(), none.clone(), none.clone()], &[none.clone(), none.clone(), half.clone(), half.clone()]])?]),
        ("a very small chance", [rare, apart]),
        ("outputs that nothing leads to", [onto, wide]),
        ("one place in between", [Arrow::function(&coin, &start, |_| 0)?, toss]),
        ("a step from a space to itself", [Arrow::identity(&coin)?, Arrow::uniform(&coin)?.then(&Arrow::identity(&coin)?).and_then(|p| table(&coin, &coin, &[p.at(0), p.at(0)]))?]),
    ]
    .map(|(name, tables)| (name.to_string(), tables))
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ways_agree() {
        println!("{}", check().unwrap());
    }

    fn answer(way: &str, [first, next]: &[Arrow; 2]) -> Vec<Vec<Rational>> {
        prepare(way, first, next, &Limits::default(), &mut Work::default()).unwrap()(&mut Work::default()).unwrap()
    }

    /// Both coins can fall on both sides, one by one. Only the pairs tell the two cases apart.
    #[test]
    fn a_copied_coin_is_not_two_coins() {
        let all = small().unwrap();
        let of = |name: &str| &all.iter().find(|c| c.0 == name).unwrap().1;
        let quarter = Rational::new(1.into(), 4.into());
        let half = Rational::new(1.into(), 2.into());
        for way in WAYS {
            let (copied, two) = (answer(way, of("a coin that is copied")), answer(way, of("two coins")));
            assert_eq!(copied, [[half.clone(), rat_zero(), rat_zero(), half.clone()]], "{way}");
            assert_eq!(two, [vec![quarter.clone(); 4]], "{way}");
            let alone = |row: &[Rational]| [&row[0] + &row[1], &row[0] + &row[2]];
            assert_eq!(alone(&copied[0]), alone(&two[0]));
        }
    }

    /// An index belongs to the tables that it was made from, and it keeps hold of them.
    #[test]
    fn other_tables_need_another_index() {
        let all = small().unwrap();
        let [one, other] = [&all[0].1, &all[2].1];
        for way in WAYS {
            assert_ne!(answer(way, one), answer(way, other), "{way}");
            assert_eq!(answer(way, other), other[0].then(&other[1]).unwrap().kernel().rows(), "{way}");
        }
    }

    #[test]
    fn what_does_not_fit_is_refused_before_it_is_done() {
        let [first, next] = &small().unwrap()[0].1;
        let mut work = Work::default();
        let mut code = |way: &str, first: &Arrow, next: &Arrow, limits: &Limits| prepare(way, first, next, limits, &mut work).err().map(|why| why.code);
        let limits = Limits::default();
        let renamed = Arrow::new(&Space::new("h", &["0", "2", "1"]).unwrap(), next.target(), next.kernel().rows()).unwrap();
        for way in WAYS {
            assert_eq!(code(way, first, &renamed, &limits), Some(Code::Malformed));
            assert_eq!(code(way, first, next, &Limits { entries: 3, ..limits.clone() }), Some(Code::TooLarge));
            assert_eq!(code(way, first, next, &Limits { bytes: 100, ..limits.clone() }), Some(Code::TooLarge));
            assert_eq!(code(way, first, next, &Limits { operations: 10, ..limits.clone() }), Some(Code::TooLong));
            assert_eq!(code(way, first, next, &Limits { bits: 1, ..limits.clone() }), Some(Code::TooLong));
        }
        for way in ["", "sparse", "whole, whole", "arrow, whole", "compiler, whole", "graph, index"] {
            assert_eq!(code(way, first, next, &limits), Some(Code::Malformed), "{way}");
        }
        assert_eq!(work, Work::default());
    }
}
