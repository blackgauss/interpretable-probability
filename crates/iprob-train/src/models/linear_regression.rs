use std::str::FromStr;

use serde_json::json;

use iprob::Blp;

use crate::{
    rat_usize, rational_value, rationals_value, Data, Error, FitInput, MetricKind, ModelFit,
    Params, Predict, Rational, Result,
};

use super::Model;

/// Equally weighted least squares with an intercept.
pub struct LinearRegression;

impl Model for LinearRegression {
    const NAME: &'static str = "linear_regression";
    const METRIC: MetricKind = MetricKind::Mse;
    type Fitted = Blp;

    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
        if !matches!(params, Params::Empty) {
            return Err(Error::malformed("linear_regression params must be empty"));
        }
        let Data::Rows { x, y } = &input.train else {
            return Err(Error::malformed("linear_regression requires row data"));
        };
        let n = x.len();
        if n == 0 {
            return Err(Error::malformed("the training set is empty"));
        }
        // Most requests have small denominators and numerators, so the
        // scatter matrix can be accumulated exactly in `i128`.  That avoids
        // a `BigInt` gcd reduction for every rational addition and product.
        // Any request that does not fit returns `None` and falls through to
        // the general rational path below, so big or awkward numbers keep
        // exactly the same answers.
        if let Some(result) = fit_integer(x, y) {
            return result;
        }

        // Form the centred normal equations directly.  With equal weights the
        // common factor 1/n in both sides of the covariance system cancels,
        // so only the scatter matrix and its right-hand side are needed.
        let columns = x[0].len();
        let mut sums_x = vec![crate::rat_zero(); columns];
        let mut sum_y = crate::rat_zero();
        let mut scatter = vec![vec![crate::rat_zero(); columns]; columns];
        let mut scatter_y = vec![crate::rat_zero(); columns];
        for (row, target) in x.iter().zip(y) {
            sum_y += target;
            for j in 0..columns {
                sums_x[j] += &row[j];
                scatter_y[j] += &row[j] * target;
                for k in j..columns {
                    let term = &row[j] * &row[k];
                    scatter[j][k] += &term;
                    if j != k {
                        scatter[k][j] += term;
                    }
                }
            }
        }
        let n = rat_usize(n);
        for j in 0..columns {
            scatter_y[j] -= &sums_x[j] * &sum_y / &n;
            for k in j..columns {
                scatter[j][k] -= &sums_x[j] * &sums_x[k] / &n;
                if j != k {
                    scatter[k][j] = scatter[j][k].clone();
                }
            }
        }
        let beta = solve_exact(&scatter, &scatter_y)
            .ok_or_else(|| Error::singular("no unique least-squares solution"))?;
        let alpha = (sum_y
            - beta
                .iter()
                .zip(sums_x.iter())
                .map(|(coefficient, sum)| coefficient * sum)
                .sum::<Rational>())
            / n;
        // The residual's expectation is exactly zero for a fitted intercept;
        // avoiding its row-by-row recalculation also avoids a second pass over
        // all of the rational data.
        Ok(Blp {
            alpha,
            beta,
            error: crate::rat_zero(),
        })
    }

    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit> {
        let Data::Rows { x, .. } = data else {
            return Err(Error::malformed("linear_regression requires row data"));
        };
        let Predict::Rows(predict_rows) = predict else {
            return Err(Error::malformed(
                "linear_regression requires row predictions",
            ));
        };
        let slow_line = |row: &[crate::Rational]| {
            fitted.alpha.clone()
                + fitted
                    .beta
                    .iter()
                    .zip(row)
                    .map(|(coefficient, value)| coefficient * value)
                    .sum::<crate::Rational>()
        };
        // Put every coefficient over one common denominator `D` once, so a
        // prediction is `alpha + (sum p_j * a_j) / (D * L)`, where `a_j` is
        // the row entry over the row's own denominator `L`.  That is one
        // integer dot product per row instead of one rational product and
        // addition (each with a gcd reduction on ~1000-bit numbers) per
        // coefficient.  A row whose denominator lcm exceeds 512 bits, or a
        // coefficient denominator past 8192 bits, uses the slow line.
        let fast = if fitted.beta.is_empty() {
            None
        } else {
            let mut common = fitted.beta[0].denom().clone();
            let mut usable = true;
            for coefficient in &fitted.beta[1..] {
                let mut left = common.clone();
                let mut right = coefficient.denom().clone();
                while right != Default::default() {
                    let remainder = left % right.clone();
                    left = right;
                    right = remainder;
                }
                common = (common.clone() / left) * coefficient.denom();
                if common.bits() > 8192 {
                    usable = false;
                    break;
                }
            }
            if usable {
                let scaled_beta: Vec<_> = fitted
                    .beta
                    .iter()
                    .map(|coefficient| {
                        coefficient.numer().clone() * (&common / coefficient.denom())
                    })
                    .collect();
                Some((common, scaled_beta))
            } else {
                None
            }
        };
        let fast_line = |row: &[crate::Rational]| -> Option<crate::Rational> {
            let (common, scaled_beta) = fast.as_ref()?;
            if row.is_empty() {
                return Some(fitted.alpha.clone());
            }
            if row.len() != scaled_beta.len() {
                return None;
            }
            let mut row_common = row[0].denom().clone();
            for value in &row[1..] {
                let mut left = row_common.clone();
                let mut right = value.denom().clone();
                while right != Default::default() {
                    let remainder = left % right.clone();
                    left = right;
                    right = remainder;
                }
                row_common = (row_common.clone() / left) * value.denom();
                if row_common.bits() > 512 {
                    return None;
                }
            }
            let mut dot = common.clone() - common.clone();
            for (scaled, value) in scaled_beta.iter().zip(row) {
                dot += scaled * value.numer() * (&row_common / value.denom());
            }
            Some(
                fitted.alpha.clone()
                    + crate::Rational::new(dot, common.clone() * &row_common),
            )
        };
        let line = |row: &[crate::Rational]| fast_line(row).unwrap_or_else(|| slow_line(row));
        let evaluation = x
            .iter()
            .map(|row| vec![crate::Prediction::Number(line(row))])
            .collect();
        let predictions = predict_rows
            .iter()
            .map(|row| crate::Prediction::Number(line(row)))
            .collect();
        Ok(ModelFit {
            fitted: json!({
                "intercept": rational_value(&fitted.alpha),
                "coefficients": rationals_value(&fitted.beta),
            }),
            predictions,
            evaluation,
        })
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn rat_i128(value: i128) -> Rational {
    Rational::from_str(&value.to_string()).expect("an i128 is an exact rational")
}

/// Fit from integer scatter sums when every value, once put over one common
/// denominator, fits comfortably in `i128`.
///
/// With `x = a / D` and `y = b / D` for integers `a`, `b`, the centred
/// scatter matrix is `(n * sum(a a^T) - sum(a) sum(a)^T) / (n D^2)` and the
/// centred right-hand side is `(n * sum(a b) - sum(a) sum(b)) / (n D^2)`.
/// The common factor `1 / (n D^2)` cancels, so solving the integer system
/// `M beta = r` gives the same `beta` exactly.  Returns `None` whenever a
/// checked `i128` operation would overflow or a denominator does not fit
/// in `u128`, leaving the caller to use the general rational path.
fn fit_integer(x: &[Vec<Rational>], y: &[Rational]) -> Option<Result<Blp>> {
    let columns = x.first()?.len();
    if x.iter().any(|row| row.len() != columns) || x.len() != y.len() {
        return None;
    }
    let mut common: Option<u128> = None;
    for value in x.iter().flat_map(|row| row.iter()).chain(y.iter()) {
        let denom = u128::try_from(value.denom()).ok()?;
        common = Some(match common {
            None => denom,
            Some(previous) => {
                previous
                    .checked_div(gcd_u128(previous, denom))?
                    .checked_mul(denom)?
            }
        });
    }
    let common = common?;
    if common > i128::MAX as u128 {
        return None;
    }
    let common = common as i128;
    let n = x.len() as i128;
    let mut sums_x = vec![0i128; columns];
    let mut sum_y: i128 = 0;
    let mut scatter = vec![vec![0i128; columns]; columns];
    let mut scatter_y = vec![0i128; columns];
    let mut scaled_row = Vec::with_capacity(columns);
    // A value `numer / denom` over the common denominator is
    // `numer * (common / denom)`; the division is exact by construction.
    let scaled = |value: &Rational| -> Option<i128> {
        Some(
            i128::try_from(value.numer())
                .ok()?
                .checked_mul(common.checked_div(i128::try_from(value.denom()).ok()?)?)?,
        )
    };
    for (row, target) in x.iter().zip(y) {
        scaled_row.clear();
        for value in row {
            scaled_row.push(scaled(value)?);
        }
        let b = scaled(target)?;
        sum_y = sum_y.checked_add(b)?;
        for j in 0..columns {
            let a = scaled_row[j];
            sums_x[j] = sums_x[j].checked_add(a)?;
            scatter_y[j] = scatter_y[j].checked_add(a.checked_mul(b)?)?;
            for k in j..columns {
                let term = a.checked_mul(scaled_row[k])?;
                scatter[j][k] = scatter[j][k].checked_add(term)?;
                if j != k {
                    scatter[k][j] = scatter[k][j].checked_add(term)?;
                }
            }
        }
    }
    let mut matrix = Vec::with_capacity(columns);
    let mut rhs = Vec::with_capacity(columns);
    for j in 0..columns {
        let mut matrix_row = Vec::with_capacity(columns);
        for k in 0..columns {
            let entry = n
                .checked_mul(scatter[j][k])?
                .checked_sub(sums_x[j].checked_mul(sums_x[k])?)?;
            matrix_row.push(rat_i128(entry));
        }
        matrix.push(matrix_row);
        rhs.push(rat_i128(
            n.checked_mul(scatter_y[j])?
                .checked_sub(sums_x[j].checked_mul(sum_y)?)?,
        ));
    }
    let Some(beta) = solve_exact(&matrix, &rhs) else {
        return Some(Err(Error::singular("no unique least-squares solution")));
    };
    // mean(y) - beta . mean(x), written with the scaled integer sums:
    // (sum_y - beta . sums_x) / (n * D).
    let alpha = (rat_i128(sum_y)
        - beta
            .iter()
            .zip(sums_x.iter())
            .map(|(coefficient, sum)| coefficient * rat_i128(*sum))
            .sum::<Rational>())
        / (rat_usize(x.len()) * rat_i128(common));
    Some(Ok(Blp {
        alpha,
        beta,
        error: crate::rat_zero(),
    }))
}

/// Solve an exact square system with fraction-free Bareiss elimination.
fn solve_exact(matrix: &[Vec<Rational>], rhs: &[Rational]) -> Option<Vec<Rational>> {
    let n = matrix.len();
    if n == 0 || rhs.len() != n || matrix.iter().any(|row| row.len() != n) {
        return None;
    }

    // Scaling each equation by the lcm of its denominators leaves its solution
    // unchanged and lets the elimination use integer arithmetic.  The integer
    // type is inferred from the numerator and denominator accessors, avoiding
    // another crate dependency.
    let one = matrix[0][0].denom().clone() / matrix[0][0].denom().clone();
    // Integer inputs need no denominator clearing at all.
    let all_integers = matrix
        .iter()
        .flat_map(|row| row.iter())
        .chain(rhs.iter())
        .all(|entry| *entry.denom() == one);
    let mut rows: Vec<Vec<_>> = if all_integers {
        matrix
            .iter()
            .zip(rhs.iter())
            .map(|(row, value)| {
                row.iter()
                    .chain(std::iter::once(value))
                    .map(|entry| entry.numer().clone())
                    .collect()
            })
            .collect()
    } else {
        matrix
            .iter()
            .zip(rhs.iter())
            .map(|(row, value)| {
                let mut common = row[0].denom().clone();
                for entry in row.iter().chain(std::iter::once(value)) {
                    let mut left = common.clone();
                    let mut right = entry.denom().clone();
                    while right != Default::default() {
                        let remainder = left % right.clone();
                        left = right;
                        right = remainder;
                    }
                    common = (common.clone() / left) * entry.denom();
                }
                row.iter()
                    .chain(std::iter::once(value))
                    .map(|entry| entry.numer().clone() * (&common / entry.denom()))
                    .collect()
            })
            .collect()
    };
    let zero = one.clone() - one.clone();
    // The scatter matrix is symmetric, and Bareiss updates preserve that
    // symmetry when the pivot is on the diagonal.  Computing only the upper
    // triangle then halves the elimination work.  A row swap (or a
    // non-symmetric input) switches the rest of the elimination back to the
    // general update, which is correct for any matrix.
    let mut symmetric = (0..n).all(|j| (j + 1..n).all(|k| rows[j][k] == rows[k][j]));
    let mut previous = one;
    for column in 0..n.saturating_sub(1) {
        if symmetric && rows[column][column] != zero {
            let pivot_value = rows[column][column].clone();
            for row in column + 1..n {
                let factor = rows[row][column].clone();
                for entry in row..n {
                    rows[row][entry] =
                        (&rows[row][entry] * &pivot_value - &factor * &rows[column][entry])
                            / &previous;
                    if entry != row {
                        rows[entry][row] = rows[row][entry].clone();
                    }
                }
                rows[row][n] =
                    (&rows[row][n] * &pivot_value - &factor * &rows[column][n]) / &previous;
                rows[row][column] = zero.clone();
            }
            previous = pivot_value;
            continue;
        }
        let pivot = (column..n).find(|&row| rows[row][column] != zero)?;
        if pivot != column {
            rows.swap(column, pivot);
            symmetric = false;
        }
        let pivot_value = rows[column][column].clone();
        for row in column + 1..n {
            for entry in column + 1..=n {
                rows[row][entry] =
                    (&rows[row][entry] * &pivot_value - &rows[row][column] * &rows[column][entry])
                        / &previous;
            }
            rows[row][column] = zero.clone();
        }
        previous = pivot_value;
    }

    // Only the triangular back substitution still needs rational arithmetic.
    let mut solution = vec![crate::rat_zero(); n];
    for column in (0..n).rev() {
        if rows[column][column] == zero {
            return None;
        }
        let mut value = Rational::from_integer(rows[column][n].clone());
        for other in column + 1..n {
            value -= Rational::from_integer(rows[column][other].clone()) * &solution[other];
        }
        solution[column] = value / Rational::from_integer(rows[column][column].clone());
    }
    Some(solution)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use iprob::{best_linear_predictor, Measure};
    use serde_json::json;

    use super::*;

    fn rat(text: &str) -> Rational {
        Rational::from_str(text).unwrap()
    }

    fn rows(x: &[&[&str]], y: &[&str]) -> Data {
        Data::Rows {
            x: x.iter()
                .map(|row| row.iter().map(|value| rat(value)).collect())
                .collect(),
            y: y.iter().map(|value| rat(value)).collect(),
        }
    }

    #[test]
    fn direct_fit_matches_the_library_blp() {
        let train = rows(
            &[&["1/2", "2"], &["2", "-1/3"], &["4/5", "3"], &["5", "2/7"]],
            &["1/3", "3", "-2/5", "7"],
        );
        let fitted = LinearRegression::fit(
            &Params::Empty,
            &FitInput {
                train: train.clone(),
                validation: None,
            },
        )
        .unwrap();
        let Data::Rows { x, y } = &train else {
            panic!("test data is row data")
        };
        let weights = vec![crate::rat_one() / crate::rat_usize(x.len()); x.len()];
        let measure = Measure::new(&weights).unwrap();
        let columns: Vec<Vec<_>> = (0..x[0].len())
            .map(|column| x.iter().map(|row| row[column].clone()).collect())
            .collect();
        let expected = best_linear_predictor(&measure, y, &columns).unwrap();
        assert_eq!(fitted.alpha, expected.alpha);
        assert_eq!(fitted.beta, expected.beta);
        assert_eq!(fitted.error, expected.error);
    }

    #[test]
    fn elimination_handles_pivots_and_singular_systems() {
        let matrix = vec![vec![rat("0"), rat("2")], vec![rat("1"), rat("3")]];
        let rhs = vec![rat("4"), rat("5")];
        assert_eq!(solve_exact(&matrix, &rhs), Some(vec![rat("-1"), rat("2")]));

        let singular = vec![vec![rat("1"), rat("2")], vec![rat("2"), rat("4")]];
        assert_eq!(solve_exact(&singular, &rhs), None);

        // A symmetric system exercises the upper-triangle-only update.
        let symmetric = vec![vec![rat("2"), rat("1"), rat("0")], vec![rat("1"), rat("3"), rat("1")], vec![rat("0"), rat("1"), rat("2")]];
        assert_eq!(
            solve_exact(&symmetric, &vec![rat("3"), rat("5"), rat("3")]),
            Some(vec![rat("1"), rat("1"), rat("1")])
        );
        // A symmetric matrix whose first pivot is zero needs a row swap.
        let swapped = vec![vec![rat("0"), rat("1")], vec![rat("1"), rat("2")]];
        assert_eq!(
            solve_exact(&swapped, &vec![rat("1"), rat("3")]),
            Some(vec![rat("1"), rat("1")])
        );
    }

    #[test]
    fn end_to_end_line_and_singular_error() {
        let answer = crate::answer_file(&json!({
            "id": "line",
            "model": "linear_regression",
            "params": {},
            "data": {"x": [["1"], ["2"], ["3"]], "y": ["5", "8", "11"]},
            "predict": [["10"]]
        }));
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["intercept"], "2");
        assert_eq!(answer["fitted"]["coefficients"], json!(["3"]));
        assert_eq!(answer["predictions"], json!(["32"]));
        assert_eq!(answer["metrics"]["train"]["mse"], "0");

        let answer = crate::answer_file(&json!({
            "id": "singular",
            "model": "linear_regression",
            "params": {},
            "data": {"x": [["1", "1"], ["2", "2"], ["4", "4"]], "y": ["1", "0", "3"]}
        }));
        assert_eq!(answer["ok"], false);
        assert_eq!(answer["error"], "singular");
    }
}
