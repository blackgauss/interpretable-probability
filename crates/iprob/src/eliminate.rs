//! Multiplying tables and adding up what nobody asked about.
//!
//! The answer does not depend on the order, but the work does. So the order is chosen
//! first, from the shapes alone, and a question that is too large is refused before any
//! arithmetic. The arithmetic itself is the same for any [`Number`].

use crate::arrow::MAX_ENTRIES;
use crate::{Error, Rational, Result};
use num_bigint::BigInt;
use num_integer::Integer;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{AddAssign, MulAssign};

/// What a table can hold.
pub(crate) trait Number:
    Clone + PartialEq + Send + Sync + for<'a> AddAssign<&'a Self> + for<'a> MulAssign<&'a Self>
{
    fn whole(n: u8) -> Self;
    /// This, divided by `total`.
    fn part(self, total: &Self) -> Rational;
}

impl Number for Rational {
    fn whole(n: u8) -> Self {
        Rational::from_integer(n.into())
    }
    fn part(self, total: &Self) -> Rational {
        self / total
    }
}

/// Whole numbers leave the common denominator out. Adding fractions means reducing each
/// sum, and that is where nearly all the time would go.
impl Number for BigInt {
    fn whole(n: u8) -> Self {
        n.into()
    }
    fn part(self, total: &Self) -> Rational {
        Rational::new(self, total.clone())
    }
}

/// A table over some of the variables, the last varying fastest.
#[derive(Debug, Clone)]
pub(crate) struct Table<N> {
    pub(crate) over: Vec<usize>,
    pub(crate) values: Vec<N>,
}

/// Fractions as whole numbers, and the smallest denominator that they have in common.
/// `None` if that is longer than `most_bits`.
pub(crate) fn over_one_denominator(values: &[Rational], most_bits: u64) -> Option<(Vec<BigInt>, BigInt)> {
    let mut common = BigInt::from(1);
    for v in values {
        if !common.is_multiple_of(v.denom()) {
            common = common.lcm(v.denom());
            if common.bits() > most_bits {
                return None;
            }
        }
    }
    Some((values.iter().map(|v| v.numer() * (&common / v.denom())).collect(), common))
}

/// The tables in whole numbers, and what the product of all of them is to be divided by.
/// `None` if some table has no denominator of a reasonable size.
pub(crate) fn in_whole_numbers(tables: &[Table<Rational>]) -> Option<(Vec<Table<BigInt>>, BigInt)> {
    const MOST_BITS: u64 = 1024;
    let mut under = BigInt::from(1);
    let mut out = vec![];
    for table in tables {
        let (values, common) = over_one_denominator(&table.values, MOST_BITS)?;
        out.push(Table { over: table.over.clone(), values });
        under *= common;
    }
    Some((out, under))
}

/// An order in which to add up the `hidden` variables, given which variables each table
/// is over, and the size of the largest table on the way.
///
/// Finding the best order is itself too hard. So this makes one plan by each of a few
/// rules, which costs next to nothing, and takes the one with the smallest
/// largest table.
pub(crate) fn order(shapes: Vec<Vec<usize>>, hidden: Vec<usize>, size: impl Fn(usize) -> usize) -> (Vec<usize>, usize) {
    // which variables share a table with which
    let mut near: BTreeMap<usize, BTreeSet<usize>> = hidden.iter().map(|&v| (v, BTreeSet::new())).collect();
    for shape in &shapes {
        for &v in shape {
            near.entry(v).or_default().extend(shape.iter().filter(|&&u| u != v));
        }
    }
    // step by step away from the first variable, whatever order they are listed in
    let mut outwards: Vec<usize> = vec![];
    let mut met = BTreeSet::new();
    for &start in near.keys() {
        let mut next = outwards.len();
        if met.insert(start) {
            outwards.push(start);
        }
        while next < outwards.len() {
            let v = outwards[next];
            outwards.extend(near[&v].iter().filter(|&&u| met.insert(u)));
            next += 1;
        }
    }
    let steps: BTreeMap<usize, usize> = outwards.into_iter().zip(0..).collect();
    let plan = |rule: usize| {
        let (mut near, mut hidden) = (near.clone(), hidden.clone());
        let (mut out, mut largest, mut work) = (vec![], 1, 0usize);
        while !hidden.is_empty() {
            let table = |v: usize| near[&v].iter().fold(size(v), |n, &u| n.saturating_mul(size(u)));
            let new = |v: usize| near[&v].iter().map(|u| near[&v].difference(&near[u]).count() - 1).sum::<usize>();
            let next = (0..hidden.len()).min_by_key(|&k| match (rule, hidden[k]) {
                (0, v) => (table(v), v, 0),      // the smallest table next
                (1, v) => (new(v), table(v), v), // the fewest variables brought together
                (2, v) => (v, 0, 0),             // as they come, such as along a sequence
                (_, v) => (steps[&v], 0, 0),     // outwards from one end
            });
            let v = hidden.swap_remove(next.expect("one is left"));
            largest = largest.max(table(v));
            work = work.saturating_add(table(v));
            let around = near.remove(&v).expect("not yet added up");
            for u in &around {
                let n = near.get_mut(u).expect("still there");
                n.extend(around.iter().filter(|w| *w != u));
                n.remove(&v);
            }
            out.push(v);
        }
        (largest, work, out)
    };
    let best = (0..4).map(plan).min_by_key(|p| (p.0, p.1)).expect("there are rules");
    (best.2, best.0)
}

/// Multiply the tables and add up everything but `keep`, over which the result is laid out.
pub(crate) fn eliminate<N: Number>(
    mut tables: Vec<Table<N>>,
    keep: &[usize],
    size: impl Fn(usize) -> usize + Copy,
) -> Result<Vec<N>> {
    let all: BTreeSet<usize> = tables.iter().flat_map(|t| t.over.iter().copied()).collect();
    let hidden = all.into_iter().filter(|v| !keep.contains(v)).collect();
    let (order, largest) = order(tables.iter().map(|t| t.over.clone()).collect(), hidden, size);
    let largest = largest.max(keep.iter().fold(1, |n, &v| n.saturating_mul(size(v))));
    if largest > MAX_ENTRIES {
        return Err(Error::Malformed(format!(
            "this needs a table of {largest} numbers; the limit is {MAX_ENTRIES}"
        )));
    }
    for v in order {
        let (with, without): (Vec<_>, Vec<_>) = tables.into_iter().partition(|t| t.over.contains(&v));
        let around: BTreeSet<usize> = with.iter().flat_map(|t| t.over.iter().copied()).filter(|&u| u != v).collect();
        let over: Vec<usize> = around.into_iter().collect();
        tables = without;
        let values = multiply(&with, &over, Some(v), size);
        tables.push(Table { over, values });
    }
    Ok(multiply(&tables, keep, None, size))
}

/// The product of the tables, laid out over `over`, with `inner` added up.
fn multiply<N: Number>(
    tables: &[Table<N>],
    over: &[usize],
    inner: Option<usize>,
    size: impl Fn(usize) -> usize,
) -> Vec<N> {
    let all: Vec<usize> = over.iter().copied().chain(inner).collect();
    let sizes: Vec<usize> = all.iter().map(|&v| size(v)).collect();
    let strides: Vec<Vec<usize>> = tables.iter().map(|t| all.iter().map(|&v| stride(&t.over, v, &size)).collect()).collect();
    let each = inner.map_or(1, &size);
    let cells = sizes.iter().product::<usize>() / each;
    debug_assert!(cells * each <= MAX_ENTRIES, "the plan said it would be smaller");
    let run = |start: usize, end: usize| -> Vec<N> {
        let mut at = vec![0; all.len()];
        let mut rest = start * each;
        for (a, n) in at.iter_mut().zip(&sizes).rev() {
            *a = rest % n;
            rest /= n;
        }
        let mut places: Vec<usize> =
            strides.iter().map(|s| s.iter().zip(&at).map(|(s, a)| s * a).sum()).collect();
        let mut out = Vec::with_capacity(end - start);
        for _ in start..end {
            let mut sum = N::whole(0);
            for _ in 0..each {
                if let Some(product) = product(tables, &places) {
                    sum += &product;
                }
                // one step on, carrying like a counter
                for k in (0..all.len()).rev() {
                    at[k] += 1;
                    let wrap = at[k] == sizes[k];
                    for (place, s) in places.iter_mut().zip(&strides) {
                        *place += s[k];
                        if wrap {
                            *place -= s[k] * sizes[k];
                        }
                    }
                    if !wrap {
                        break;
                    }
                    at[k] = 0;
                }
            }
            out.push(sum);
        }
        out
    };
    const PART: usize = 512;
    if cells <= PART {
        return run(0, cells);
    }
    let parts: Vec<Vec<N>> =
        (0..cells.div_ceil(PART)).into_par_iter().map(|k| run(k * PART, cells.min((k + 1) * PART))).collect();
    parts.into_iter().flatten().collect()
}

/// How far one step in `v` moves in a table over `over`.
fn stride(over: &[usize], v: usize, size: impl Fn(usize) -> usize) -> usize {
    over.iter().position(|&u| u == v).map_or(0, |k| over[k + 1..].iter().map(|&u| size(u)).product())
}

/// The product of one entry of each table, or `None` if it is 0.
fn product<N: Number>(tables: &[Table<N>], places: &[usize]) -> Option<N> {
    let zero = N::whole(0);
    let entries = || tables.iter().zip(places).map(|(t, &p)| &t.values[p]);
    if entries().any(|e| *e == zero) {
        return None;
    }
    let mut entries = entries();
    let mut out = entries.next().cloned().unwrap_or_else(|| N::whole(1));
    entries.for_each(|e| out *= e);
    Some(out)
}

/// Drop the tables that have nothing to do with `keep`. They only multiply everything by
/// the same number, so what is left has the right proportions, unless that number is 0.
/// They stay if there is no quick proof that it is not.
pub(crate) fn relevant<N: Number>(
    tables: Vec<Table<N>>,
    keep: &[usize],
    size: impl Fn(usize) -> usize,
) -> Vec<Table<N>> {
    let mut reached: BTreeSet<usize> = keep.iter().copied().collect();
    loop {
        let before = reached.len();
        for t in &tables {
            if t.over.iter().any(|v| reached.contains(v)) {
                reached.extend(&t.over);
            }
        }
        if reached.len() == before {
            break;
        }
    }
    let (mut needed, rest): (Vec<_>, Vec<_>) =
        tables.into_iter().partition(|t| t.over.iter().any(|v| reached.contains(v)));
    if !possible(&rest, size) {
        needed.extend(rest);
    }
    needed
}

/// Look for values of all variables at which no table is 0, going back where it gets
/// stuck. `false` if there are none, or if it takes too long.
fn possible<N: Number>(tables: &[Table<N>], size: impl Fn(usize) -> usize) -> bool {
    const STEPS: usize = 100_000;
    let zero = N::whole(0);
    let vars: Vec<usize> =
        tables.iter().flat_map(|t| t.over.iter().copied()).collect::<BTreeSet<_>>().into_iter().collect();
    // each table is checked as soon as its last variable has a value
    let mut checks: Vec<Vec<(&Table<N>, Vec<(usize, usize)>)>> = vars.iter().map(|_| vec![]).collect();
    for t in tables {
        let moves: Vec<(usize, usize)> = t
            .over
            .iter()
            .map(|&v| (vars.binary_search(&v).expect("listed"), stride(&t.over, v, &size)))
            .collect();
        match moves.iter().map(|m| m.0).max() {
            Some(last) => checks[last].push((t, moves)),
            None if t.values[0] == zero => return false,
            None => {}
        }
    }
    let mut at = vec![0; vars.len()];
    let mut k = 0;
    for _ in 0..STEPS {
        if k == vars.len() {
            return true;
        }
        if at[k] == size(vars[k]) {
            at[k] = 0;
            if k == 0 {
                return false;
            }
            k -= 1;
            at[k] += 1;
        } else if checks[k].iter().all(|(t, m)| t.values[m.iter().map(|&(v, by)| at[v] * by).sum::<usize>()] != zero) {
            k += 1;
        } else {
            at[k] += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_and_narrow_grids_need_small_tables_either_way_round() {
        for (high, wide, most) in [(60, 6, 1 << 7), (6, 60, 1 << 8), (200, 1, 1 << 2)] {
            let at = |i: usize, j: usize| i * wide + j;
            let shapes: Vec<Vec<usize>> = (0..high * wide)
                .map(|k| (k / wide, k % wide))
                .map(|(i, j)| {
                    let above = (i > 0).then(|| at(i - 1, j));
                    let left = (j > 0).then(|| at(i, j - 1));
                    above.into_iter().chain(left).chain([at(i, j)]).collect()
                })
                .collect();
            let hidden: Vec<usize> = (0..high * wide - 1).collect();
            let (mut found, largest) = order(shapes, hidden.clone(), |_| 2);
            found.sort();
            assert_eq!(found, hidden);
            assert!(largest <= most, "{high} by {wide}: {largest}");
        }
    }
}
