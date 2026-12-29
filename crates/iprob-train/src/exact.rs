//! Whole-number arithmetic that the models share.

use iprob::Rational;
use num_bigint::BigInt;
use num_integer::Integer;

/// The least common multiple of the denominators of some values, 1 if there are none.
pub(crate) fn common_denominator<'a>(values: impl IntoIterator<Item = &'a Rational>) -> BigInt {
    values.into_iter().fold(BigInt::from(1), |common, value| {
        if (&common % value.denom()) == BigInt::ZERO {
            common // as nearly always, and faster than a gcd
        } else {
            common.lcm(value.denom())
        }
    })
}

/// `value` times `scale`, which is a multiple of its denominator.
pub(crate) fn scaled(value: &Rational, scale: &BigInt) -> BigInt {
    value.numer() * (scale / value.denom())
}

/// Solve a square system of whole numbers. Each row holds one equation, with its right-hand
/// side last. `None` if there is no unique solution.
///
/// This is the fraction-free elimination of Bareiss. Every update is
/// `(a[i][j] * pivot - a[i][k] * a[k][j]) / previous pivot`, and the division leaves no rest,
/// because after `k` steps each entry is a minor of the original matrix (Sylvester's
/// identity). So all entries stay whole, and none has to be reduced with a gcd. A row that
/// starts with 0 is updated as well, as the next division depends on it.
///
/// As long as the pivots are on the diagonal, a symmetric matrix stays symmetric, and half
/// the work is enough.
pub(crate) fn solve(mut rows: Vec<Vec<BigInt>>) -> Option<Vec<Rational>> {
    let n = rows.len();
    if n == 0 || rows.iter().any(|row| row.len() != n + 1) {
        return None;
    }
    let mut symmetric = (0..n).all(|j| (j + 1..n).all(|k| rows[j][k] == rows[k][j]));
    let mut previous = BigInt::from(1);
    for column in 0..n {
        if symmetric && rows[column][column] == BigInt::ZERO {
            // Rows must be swapped, so fill in what was left out.
            for j in column..n {
                for k in j + 1..n {
                    rows[k][j] = rows[j][k].clone();
                }
            }
            symmetric = false;
        }
        let pivot = (column..n).find(|&row| rows[row][column] != BigInt::ZERO)?;
        rows.swap(column, pivot);
        let (above, below) = rows.split_at_mut(column + 1);
        let line = &above[column];
        for (at, row) in below.iter_mut().enumerate() {
            let own = column + 1 + at;
            // In a symmetric matrix, the row of the pivot says what is below it.
            let factor = if symmetric { line[own].clone() } else { row[column].clone() };
            for entry in if symmetric { own } else { column + 1 }..=n {
                row[entry] = (&row[entry] * &line[column] - &factor * &line[entry]) / &previous;
            }
        }
        previous = line[column].clone();
    }

    // Only going back up needs fractions.
    let whole = |x: &BigInt| Rational::from_integer(x.clone());
    let mut solution = vec![iprob::rat_zero(); n];
    for column in (0..n).rev() {
        let known: Rational = (column + 1..n).map(|k| whole(&rows[column][k]) * &solution[k]).sum();
        solution[column] = (whole(&rows[column][n]) - known) / whole(&rows[column][column]);
    }
    Some(solution)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    fn whole(rows: &[&[i64]]) -> Vec<Vec<BigInt>> {
        rows.iter().map(|row| row.iter().map(|&x| x.into()).collect()).collect()
    }

    fn some(v: &[i64]) -> Option<Vec<Rational>> {
        Some(v.iter().map(|&x| iprob::rat_int(x)).collect())
    }

    #[test]
    fn it_handles_pivots_and_singular_systems() {
        assert_eq!(solve(whole(&[&[0, 2, 4], &[1, 3, 5]])), some(&[-1, 2]));
        assert_eq!(solve(whole(&[&[1, 2, 1], &[2, 4, 2]])), None);
        // symmetric, so half the work
        assert_eq!(solve(whole(&[&[2, 1, 0, 3], &[1, 3, 1, 5], &[0, 1, 2, 3]])), some(&[1, 1, 1]));
        // symmetric, but rows have to be swapped, at once and later on
        assert_eq!(solve(whole(&[&[0, 1, 1], &[1, 2, 3]])), some(&[1, 1]));
        assert_eq!(solve(whole(&[&[1, 1, 1, 3], &[1, 1, 2, 4], &[1, 2, 5, 8]])), some(&[1, 1, 1]));
    }

    /// The answer solves the system, for matrices of both kinds.
    #[test]
    fn what_it_finds_is_a_solution() {
        let g = &mut rand_chacha::ChaCha8Rng::seed_from_u64(1);
        let mut solved = 0;
        for round in 0..400 {
            let n = g.random_range(1..7);
            let mut rows: Vec<Vec<BigInt>> = (0..n).map(|_| (0..=n).map(|_| g.random_range(-2..3).into()).collect()).collect();
            if round % 2 == 0 {
                for j in 0..n {
                    for k in 0..j {
                        rows[j][k] = rows[k][j].clone();
                    }
                }
            }
            let Some(x) = solve(rows.clone()) else { continue };
            solved += 1;
            for row in rows {
                let left: Rational = row.iter().zip(&x).map(|(a, x)| x * a).sum();
                assert_eq!(left, Rational::from_integer(row[n].clone()));
            }
        }
        assert!(solved > 200, "{solved}");
    }
}
