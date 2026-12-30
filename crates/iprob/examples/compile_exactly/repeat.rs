//! Do the same step many times: one by one, or by squaring.
//!
//! A step is a square table over the whole state. Squaring is only right because every step is
//! the same table with new draws. Steps that differ are different nodes of the model, and never
//! get here. Whatever the steps share has to be part of the state.
//!
//! What each way costs is said at [`crate::plan::Make::Repeat`].

use crate::plan::{Method, Meter, Size};
use iprob::{rat_one, rat_zero, Rational};
use num_bigint::BigUint;

/// How often a whole step is put after a whole step, and how often a step after the rows that
/// are wanted. `onto` says if the rows start from an earlier table. If not, the first step is
/// there without work.
pub fn compositions(times: u64, method: Method, onto: bool) -> (u64, u64) {
    match method {
        _ if times == 0 => (0, 0),
        Method::OneByOne => (0, times - u64::from(!onto)),
        Method::Square => (u64::from(times.ilog2() + times.count_ones()) - 1, u64::from(onto)),
    }
}

/// The multiplications for that, with `points` points of the state and `rows` rows.
pub fn multiplications(times: u64, method: Method, onto: bool, points: &Size, rows: &Size) -> BigUint {
    let (whole, some) = compositions(times, method, onto);
    let square = &points.0 * &points.0;
    &square * &points.0 * whole + &square * &rows.0 * some
}

/// Take squaring if it needs fewer multiplications. Gives what it saves, or why it is not used.
/// This does not look at how long the fractions get, which is the same in the end for both.
pub fn saves(times: u64, onto: bool, points: &Size, rows: &Size) -> Result<Size, String> {
    if times < 2 {
        return Err(format!("{times} steps leave nothing to square"));
    }
    let [one, square] = [Method::OneByOne, Method::Square].map(|m| multiplications(times, m, onto, points, rows));
    if square < one {
        Ok(Size(one - square))
    } else {
        Err(format!("{times} steps take {} multiplications one by one, and {} by squaring", Size(one), Size(square)))
    }
}

/// Where the steps start. For each row that is wanted: some points of the state, and the place
/// of its chance in `values`. Without `values`, a row has one point, with chance 1.
pub struct Start<'a, F: Fn(usize) -> Vec<(usize, usize)>> {
    pub rows: usize,
    pub row: F,
    pub values: Option<&'a [Rational]>,
}

/// The rows of `start` after `times` steps, one after the other. `step` has `points` rows of
/// `points` numbers, and is held already. It is released here, and the result is held.
pub fn run<F: Fn(usize) -> Vec<(usize, usize)>>(start: &Start<F>, step: Vec<Rational>, points: usize, times: u64, method: Method, meter: &mut impl Meter) -> Vec<Rational> {
    let (step, left) = match method {
        Method::Square if times > 0 => (power(step, points, times, meter), 1),
        _ => (step, times),
    };
    let mut now = match start.values {
        Some(values) if left > 0 => {
            let row = |k| (start.row)(k).into_iter().map(|(x, at)| (x, &values[at])).collect();
            product(start.rows, row, &step, points, meter)
        }
        values => {
            let mut out = Vec::with_capacity(start.rows * points);
            meter.hold(start.rows * points);
            for k in 0..start.rows {
                let first = out.len();
                let row = (start.row)(k);
                if left > 0 {
                    // the first step on its own: the row of the only point there is
                    out.extend_from_slice(&step[row[0].0 * points..][..points]);
                } else {
                    out.resize(first + points, rat_zero());
                    row.into_iter().for_each(|(x, at)| out[first + x] = values.map_or_else(rat_one, |v| v[at].clone()));
                }
            }
            out
        }
    };
    for _ in 1..left {
        let next = product(start.rows, |k| whole(&now, points, k), &step, points, meter);
        meter.release(now.len());
        now = next;
    }
    meter.release(step.len());
    now
}

fn whole(table: &[Rational], points: usize, k: usize) -> Vec<(usize, &Rational)> {
    table[k * points..][..points].iter().enumerate().collect()
}

/// `times` steps, at least 1. No power above that is worked out.
fn power(step: Vec<Rational>, points: usize, mut times: u64, meter: &mut impl Meter) -> Vec<Rational> {
    let (mut base, mut done) = (step, None::<Vec<Rational>>);
    loop {
        if times % 2 == 1 {
            done = Some(match done {
                None if times == 1 => return base,
                None => {
                    meter.hold(base.len());
                    base.clone()
                }
                Some(old) => {
                    let new = product(points, |k| whole(&old, points, k), &base, points, meter);
                    meter.release(old.len());
                    new
                }
            });
        }
        times /= 2;
        if times == 0 {
            meter.release(base.len());
            return done.expect("the highest bit is 1");
        }
        let next = product(points, |k| whole(&base, points, k), &base, points, meter);
        meter.release(base.len());
        base = next;
    }
}

/// Some rows, each a list of points with their chances, and then a step. This is what
/// [`iprob::Kernel::compose`] does, but it counts, skips zeros and takes rows with gaps.
fn product<'a>(rows: usize, row: impl Fn(usize) -> Vec<(usize, &'a Rational)>, step: &[Rational], points: usize, meter: &mut impl Meter) -> Vec<Rational> {
    let zero = rat_zero();
    meter.compose();
    meter.hold(rows * points);
    let mut out = Vec::with_capacity(rows * points);
    for k in 0..rows {
        let mut row = row(k);
        row.retain(|(_, p)| **p != zero);
        for y in 0..points {
            let mut total: Option<Rational> = None;
            for (x, p) in &row {
                let q = &step[x * points + y];
                if *q == zero {
                    continue;
                }
                let part = *p * q;
                meter.multiply(&part);
                total = Some(match total {
                    None => part,
                    Some(mut t) => {
                        t += part;
                        meter.add(&t);
                        t
                    }
                });
            }
            out.push(total.unwrap_or_else(rat_zero));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Counts;
    use iprob::Kernel;

    fn r(a: i64, b: i64) -> Rational {
        Rational::new(a.into(), b.into())
    }

    /// Both ways against the library, for every number of steps up to 40, with the counts that
    /// the formulas give. No entry is 0 here, so nothing is skipped.
    #[test]
    fn both_ways_are_the_steps_of_the_library() {
        let step = Kernel::new(&[vec![r(1, 2), r(1, 3), r(1, 6)], vec![r(1, 5), r(1, 5), r(3, 5)], vec![r(2, 7), r(4, 7), r(1, 7)]]).unwrap();
        let first = [r(1, 4), r(1, 2), r(1, 4)];
        let mut want = Kernel::identity(3);
        for times in 0..=40 {
            let from = Kernel::from_rows_unchecked(vec![first.to_vec()]).compose(&want).unwrap();
            for method in [Method::OneByOne, Method::Square] {
                let check = |out: Vec<Rational>, want: &Kernel, onto: bool, seen: Counts| {
                    assert_eq!(out, want.rows().concat(), "{times} {method:?}");
                    let (whole, some) = compositions(times, method, onto);
                    let rows = want.n_rows();
                    assert_eq!(seen.compositions, whole + some);
                    let most = multiplications(times, method, onto, &Size::of(3), &Size::of(rows));
                    assert_eq!(BigUint::from(seen.multiplications), most);
                    assert_eq!(seen.held, (rows * 3) as u64);
                };
                let rows = step.rows().concat();
                let mut seen = Counts::default();
                seen.hold(9);
                let all = Start { rows: 3, row: |k| vec![(k, 0)], values: None };
                check(run(&all, rows.clone(), 3, times, method, &mut seen), &want, false, seen);
                let mut seen = Counts::default();
                seen.hold(9);
                let one = Start { rows: 1, row: |_| (0..3).map(|x| (x, x)).collect(), values: Some(&first) };
                check(run(&one, rows, 3, times, method, &mut seen), &from, true, seen);
            }
            want = want.compose(&step).unwrap();
        }
    }

    #[test]
    fn squaring_is_only_taken_if_it_is_less_work() {
        let (two, one) = (Size::of(2), Size::of(1));
        // the whole table: 3 steps are 2 products both ways
        assert!([0, 1, 2, 3].iter().all(|&n| saves(n, false, &two, &two).is_err()));
        assert_eq!(saves(4, false, &two, &two), Ok(Size::of(8)));
        // from a distribution, where a step one by one is only half of the work
        assert!([0, 1, 2, 3, 4, 5].iter().all(|&n| saves(n, true, &two, &one).is_err()));
        assert_eq!(saves(1_024, true, &two, &one), Ok(Size::of(4_096 - 84)));
        assert_eq!(compositions(1_024, Method::Square, true), (10, 1));
        assert_eq!(compositions(u64::MAX, Method::Square, false), (126, 0));
        // a large state: carrying a single row stays cheaper for long
        assert!(saves(1_024, true, &Size::of(200), &one).is_err());
    }
}
