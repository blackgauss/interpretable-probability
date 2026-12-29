use num_bigint::BigInt;
use serde_json::{json, Value};

use crate::exact::{common_denominator, scaled, solve};
use crate::{
    rational_value, rationals_value, Data, Error, FitInput, MetricKind, ModelFit,
    Params, Predict, Rational, Result,
};

use super::Model;

/// A ridge fit for one candidate `lambda`, before the validation choice.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Candidate {
    lambda: Rational,
    intercept: Rational,
    coefficients: Vec<Rational>,
    validation_mse: Option<Rational>,
}

/// The fitted ridge model: the lambda chosen on validation (or the only
/// lambda), its train-only fit, and every lambda's validation MSE in the
/// order the lambdas were given.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitted {
    lambda: Rational,
    intercept: Rational,
    coefficients: Vec<Rational>,
    validation_mse: Vec<Option<Rational>>,
}

/// Ridge regression with an unpenalised intercept.
///
/// For a lambda, minimising `(1/n) * sum((y - a - b.x)^2) + lambda * sum(b^2)`
/// over `a` and `b` gives, after centring on the training means,
///
/// ```text
/// (Cov(X) + lambda * I) * b = Cov(X, y)
/// a = mean(y) - b . mean(X)
/// ```
///
/// The fit below does not centre the data or use `iprob::moments`. It
/// scales each column (and `y`) by the least common multiple of that
/// column's denominators, so every scaled value is an integer. The normal
/// equations with an intercept,
///
/// ```text
/// [ n,     sum x^T  ] [ a' ]   [ sum y  ]
/// [ sum x, sum xx^T + n*lambda*diag(p) ] [ w ] = [ sum x y ]
/// ```
///
/// with `a' = L_y * a`, `w_j = L_y * b_j / L_j` and `p_j = L_j^2`, are
/// then an *integer* system (the `lambda` diagonal is cleared by
/// multiplying each row by `lambda`'s denominator). It is solved
/// by fraction-free Bareiss elimination, which keeps every intermediate
/// value an integer and divides exactly, instead of reducing a
/// `BigRational` with a gcd on every operation. The matrix is a Gram
/// matrix plus a diagonal penalty, so it is positive semi-definite and
/// its leading principal minors are the Bareiss pivots.
pub struct Ridge;

impl Model for Ridge {
    const NAME: &'static str = "ridge";
    const METRIC: MetricKind = MetricKind::Mse;
    type Fitted = Fitted;

    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
        let Params::Ridge { lambdas } = params else {
            return Err(Error::malformed("ridge requires ridge parameters"));
        };
        if lambdas.is_empty() {
            return Err(Error::malformed("`lambdas` must not be empty"));
        }
        let Data::Rows { x, y } = &input.train else {
            return Err(Error::malformed("ridge requires row data"));
        };
        if x.is_empty() || x.len() != y.len() {
            return Err(Error::malformed(
                "the training set is empty or has mismatched `x` and `y`",
            ));
        }
        let columns = x[0].len();
        if columns == 0 || x.iter().any(|row| row.len() != columns) {
            return Err(Error::malformed(
                "training rows have no columns or different lengths",
            ));
        }

        // The validation view, if the dispatcher supplied one. Ridge is the
        // only model given validation data, and test data never reaches here.
        let validation: Option<(&Vec<Vec<Rational>>, &Vec<Rational>)> = match &input.validation {
            Some(Data::Rows { x, y }) => Some((x, y)),
            Some(_) => {
                return Err(Error::malformed("ridge requires row validation data"));
            }
            None => None,
        };
        if let Some((validation_x, validation_y)) = &validation {
            if validation_x.len() != validation_y.len()
                || validation_x.iter().any(|row| row.len() != columns)
            {
                return Err(Error::malformed(
                    "validation rows have mismatched `x` and `y`",
                ));
            }
        }
        let validation_is_empty =
            validation.map_or(true, |(validation_x, _)| validation_x.is_empty());

        let n = x.len();
        // Integer scales: the lcm of each column's denominators (and of
        // `y`'s).
        let col_scales: Vec<BigInt> =
            (0..columns).map(|j| common_denominator(x.iter().map(|row| &row[j]))).collect();
        let y_scale = common_denominator(y);
        let zero_big = BigInt::ZERO;
        let one_big = BigInt::from(1);
        let n_big = BigInt::from(n);

        let scaled_x: Vec<Vec<_>> = x
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(j, value)| scaled(value, &col_scales[j]))
                    .collect()
            })
            .collect();
        let scaled_y: Vec<_> = y
            .iter()
            .map(|target| scaled(target, &y_scale))
            .collect();

        // Integer raw sums, upper triangle only for `sum_xx` (symmetric).
        // These are shared by every lambda; only the penalty diagonal
        // changes between lambdas.
        let mut sum_x: Vec<_> = vec![zero_big.clone(); columns];
        let mut sum_y = zero_big.clone();
        let mut sum_xx: Vec<Vec<_>> = vec![vec![zero_big.clone(); columns]; columns];
        let mut sum_xy: Vec<_> = vec![zero_big.clone(); columns];
        for (row, target) in scaled_x.iter().zip(scaled_y.iter()) {
            sum_y += target.clone();
            for j in 0..columns {
                sum_x[j] += row[j].clone();
                sum_xy[j] += row[j].clone() * target.clone();
                for k in j..columns {
                    sum_xx[j][k] += row[j].clone() * row[k].clone();
                }
            }
        }
        for j in 0..columns {
            for k in 0..j {
                sum_xx[j][k] = sum_xx[k][j].clone();
            }
        }
        let penalty: Vec<_> = col_scales
            .iter()
            .map(|scale| scale.clone() * scale.clone())
            .collect();

        // Score validation with integer arithmetic as well. A common scale
        // for the validation columns and targets lets each candidate use one
        // final rational reduction instead of reducing every dot product.
        let validation_scaling = if validation_is_empty {
            None
        } else {
            let (validation_x, validation_y) = validation.unwrap();
            let validation_x_scale = common_denominator(validation_x.iter().flatten());
            let validation_y_scale = common_denominator(validation_y);
            let scaled_validation_x: Vec<Vec<_>> = validation_x
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|value| scaled(value, &validation_x_scale))
                        .collect()
                })
                .collect();
            let scaled_validation_y: Vec<_> = validation_y
                .iter()
                .map(|target| scaled(target, &validation_y_scale))
                .collect();
            Some((
                scaled_validation_x,
                scaled_validation_y,
                validation_x_scale,
                validation_y_scale,
            ))
        };

        // Fit every lambda on train only. A lambda with no unique solution
        // makes the whole request singular, even if another lambda is unique.
        let mut candidates = Vec::with_capacity(lambdas.len());
        for lambda in lambdas {
            let d_lam = lambda.denom().clone();
            let lam_num = lambda.numer().clone();
            let m = columns + 1;
            let mut matrix: Vec<Vec<_>> = Vec::with_capacity(m);
            let mut row0 = Vec::with_capacity(m + 1);
            // Every equation gets the denominator, so that the matrix stays symmetric.
            row0.push(&n_big * &d_lam);
            row0.extend(sum_x.iter().map(|sum| sum * &d_lam));
            row0.push(&sum_y * &d_lam);
            matrix.push(row0);
            for j in 0..columns {
                let mut row = Vec::with_capacity(m + 1);
                row.push(sum_x[j].clone() * d_lam.clone());
                for k in 0..columns {
                    if k == j {
                        row.push(
                            d_lam.clone() * sum_xx[j][k].clone()
                                + n_big.clone() * lam_num.clone() * penalty[j].clone(),
                        );
                    } else {
                        row.push(sum_xx[j][k].clone() * d_lam.clone());
                    }
                }
                row.push(sum_xy[j].clone() * d_lam.clone());
                matrix.push(row);
            }
            let sol = solve(matrix).ok_or_else(|| {
                Error::singular(format!("no unique ridge solution for lambda {lambda}"))
            })?;
            let intercept = sol[0].clone() / Rational::new_raw(y_scale.clone(), one_big.clone());
            let coefficients: Vec<Rational> = (0..columns)
                .map(|j| {
                    sol[j + 1].clone() * Rational::new_raw(col_scales[j].clone(), one_big.clone())
                        / Rational::new_raw(y_scale.clone(), one_big.clone())
                })
                .collect();
            let validation_mse = if validation_is_empty {
                None
            } else {
                let (
                    scaled_validation_x,
                    scaled_validation_y,
                    validation_x_scale,
                    validation_y_scale,
                ) = validation_scaling.as_ref().unwrap();
                let parameter_denominator =
                    common_denominator(std::iter::once(&intercept).chain(&coefficients));
                let intercept_numerator = scaled(&intercept, &parameter_denominator);
                let coefficient_numerators: Vec<_> = coefficients
                    .iter()
                    .map(|coefficient| scaled(coefficient, &parameter_denominator))
                    .collect();
                let prediction_denominator = parameter_denominator * validation_x_scale.clone();
                let residual_denominator =
                    prediction_denominator.clone() * validation_y_scale.clone();
                let mut squared_residuals = zero_big.clone();
                for (row, target) in scaled_validation_x.iter().zip(scaled_validation_y.iter()) {
                    let mut prediction_numerator =
                        intercept_numerator.clone() * validation_x_scale.clone();
                    for j in 0..columns {
                        prediction_numerator += coefficient_numerators[j].clone() * row[j].clone();
                    }
                    let residual = prediction_numerator * validation_y_scale.clone()
                        - target.clone() * prediction_denominator.clone();
                    squared_residuals += residual.clone() * residual;
                }
                let denominator = residual_denominator.clone()
                    * residual_denominator
                    * BigInt::from(scaled_validation_y.len());
                Some(Rational::new(squared_residuals, denominator))
            };
            candidates.push(Candidate {
                lambda: lambda.clone(),
                intercept,
                coefficients,
                validation_mse,
            });
        }

        if validation_is_empty {
            if candidates.len() != 1 {
                return Err(Error::malformed(
                    "more than one lambda with an empty validation set",
                ));
            }
            let candidate = &candidates[0];
            return Ok(Fitted {
                lambda: candidate.lambda.clone(),
                intercept: candidate.intercept.clone(),
                coefficients: candidate.coefficients.clone(),
                validation_mse: candidates
                    .iter()
                    .map(|candidate| candidate.validation_mse.clone())
                    .collect(),
            });
        }

        // Smallest validation MSE wins; on a tie the larger lambda wins.
        // The chosen fit is the one already fitted on train, never refitted.
        let mut best = 0;
        for index in 1..candidates.len() {
            let (mse, lambda) = (
                candidates[index]
                    .validation_mse
                    .as_ref()
                    .ok_or_else(|| Error::malformed("missing validation MSE"))?,
                &candidates[index].lambda,
            );
            let (best_mse, best_lambda) = (
                candidates[best]
                    .validation_mse
                    .as_ref()
                    .ok_or_else(|| Error::malformed("missing validation MSE"))?,
                &candidates[best].lambda,
            );
            if mse < best_mse || (mse == best_mse && lambda > best_lambda) {
                best = index;
            }
        }
        let chosen = &candidates[best];
        Ok(Fitted {
            lambda: chosen.lambda.clone(),
            intercept: chosen.intercept.clone(),
            coefficients: chosen.coefficients.clone(),
            validation_mse: candidates
                .iter()
                .map(|candidate| candidate.validation_mse.clone())
                .collect(),
        })
    }

    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit> {
        let Data::Rows { x, .. } = data else {
            return Err(Error::malformed("ridge requires row data"));
        };
        let Predict::Rows(predict_rows) = predict else {
            return Err(Error::malformed("ridge requires row predictions"));
        };
        let line = |row: &[Rational]| {
            fitted.intercept.clone()
                + fitted
                    .coefficients
                    .iter()
                    .zip(row.iter())
                    .map(|(coefficient, value)| coefficient * value)
                    .sum::<Rational>()
        };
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
                "lambda": rational_value(&fitted.lambda),
                "intercept": rational_value(&fitted.intercept),
                "coefficients": rationals_value(&fitted.coefficients),
                "validation_mse": fitted
                    .validation_mse
                    .iter()
                    .map(|value| match value {
                        Some(value) => rational_value(value),
                        None => Value::Null,
                    })
                    .collect::<Vec<_>>(),
            }),
            predictions,
            evaluation,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use iprob::{best_linear_predictor, Measure};
    use serde_json::json;

    use super::*;
    use crate::models::Model;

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

    fn fit_input(train: Data, validation: Option<Data>) -> FitInput {
        FitInput { train, validation }
    }

    fn empty_rows() -> Data {
        Data::Rows {
            x: Vec::new(),
            y: Vec::new(),
        }
    }

    /// The line `y = 2 + 3x` through `(1, 5)`, `(2, 8)`, `(3, 11)`.
    fn line_train() -> Data {
        rows(&[&["1"], &["2"], &["3"]], &["5", "8", "11"])
    }

    #[test]
    fn lambda_zero_matches_best_linear_predictor() {
        let train = rows(
            &[&["1", "2"], &["2", "1"], &["4", "3"], &["5", "2"]],
            &["1", "3", "2", "5"],
        );
        let fitted = Ridge::fit(
            &Params::Ridge {
                lambdas: vec![crate::rat_zero()],
            },
            &fit_input(train.clone(), Some(empty_rows())),
        )
        .unwrap();

        // The reference, computed independently through iprob.
        let Data::Rows { x, y } = &train else {
            panic!("test data is row data")
        };
        let weights = vec![rat("1") / rat(x.len().to_string().as_str()); x.len()];
        let measure = Measure::new(&weights).unwrap();
        let columns: Vec<Vec<_>> = (0..x[0].len())
            .map(|column| x.iter().map(|row| row[column].clone()).collect())
            .collect();
        let blp = best_linear_predictor(&measure, y, &columns).unwrap();

        assert_eq!(fitted.lambda, crate::rat_zero());
        assert_eq!(fitted.intercept, blp.alpha);
        assert_eq!(fitted.coefficients, blp.beta);
        assert_eq!(fitted.validation_mse, vec![None]);
    }

    #[test]
    fn hand_worked_lambda_one() {
        // By hand on `line_train`: mean(x) = 2, mean(y) = 8,
        // Var(x) = (1 + 0 + 1)/3 = 2/3, Cov(x, y) = (3 + 0 + 3)/3 = 2.
        // With lambda = 1, (2/3 + 1) * b = 2, so b = 6/5 and
        // a = 8 - (6/5) * 2 = 28/5. This is the mean-squared-error penalty:
        // a penalty on the un-normalised sum would give b = 2 instead.
        // The intercept is unpenalised: with lambda = 10, b = 3/16 and
        // a = 8 - (3/16) * 2 = 61/8, approaching mean(y) = 8, not 0.
        let fitted = Ridge::fit(
            &Params::Ridge {
                lambdas: vec![rat("1")],
            },
            &fit_input(line_train(), Some(empty_rows())),
        )
        .unwrap();
        assert_eq!(fitted.lambda, rat("1"));
        assert_eq!(fitted.intercept, rat("28/5"));
        assert_eq!(fitted.coefficients, vec![rat("6/5")]);

        let fitted = Ridge::fit(
            &Params::Ridge {
                lambdas: vec![rat("10")],
            },
            &fit_input(line_train(), Some(empty_rows())),
        )
        .unwrap();
        assert_eq!(fitted.intercept, rat("61/8"));
        assert_eq!(fitted.coefficients, vec![rat("3/16")]);
    }

    #[test]
    fn smallest_validation_mse_wins_and_the_fit_is_not_refitted() {
        // Validation point (4, 20). Lambda 0 (train fit 2 + 3x) predicts 14,
        // MSE 36. Lambda 1 predicts 28/5 + (6/5)*4 = 52/5, MSE (48/5)^2 =
        // 2304/25. The smaller MSE wins even though it is the smaller lambda,
        // and `validation_mse` stays in the order the lambdas were given.
        let validation = rows(&[&["4"]], &["20"]);
        let fitted = Ridge::fit(
            &Params::Ridge {
                lambdas: vec![rat("1"), rat("0")],
            },
            &fit_input(line_train(), Some(validation)),
        )
        .unwrap();
        assert_eq!(fitted.lambda, rat("0"));
        assert_eq!(fitted.intercept, rat("2"));
        assert_eq!(fitted.coefficients, vec![rat("3")]);
        assert_eq!(
            fitted.validation_mse,
            vec![Some(rat("2304/25")), Some(rat("36"))]
        );

        // The fitted JSON and predictions use that train-only fit: refitting
        // on train + validation would change the slope, and predicting at 4
        // with the chosen fit gives 14.
        let all = rows(&[&["1"], &["2"], &["3"], &["4"]], &["5", "8", "11", "20"]);
        let fit = Ridge::predict(&fitted, &all, &Predict::Rows(vec![vec![rat("4")]])).unwrap();
        assert_eq!(fit.fitted["lambda"], "0");
        assert_eq!(fit.fitted["intercept"], "2");
        assert_eq!(fit.fitted["coefficients"][0], "3");
        assert_eq!(fit.fitted["validation_mse"][0], "2304/25");
        assert_eq!(fit.fitted["validation_mse"][1], "36");
        assert!(
            matches!(&fit.predictions[..], [crate::Prediction::Number(value)] if *value == rat("14"))
        );
    }

    #[test]
    fn tie_on_validation_picks_the_larger_lambda() {
        // Flat y: every lambda fits b = 0, intercept 3, with validation MSE 0,
        // so the tie rule, not the order given, decides.
        let train = rows(&[&["1"], &["2"], &["3"]], &["3", "3", "3"]);
        let validation = rows(&[&["4"], &["5"]], &["3", "3"]);
        for lambdas in [
            vec![rat("1"), rat("5"), rat("2")],
            vec![rat("2"), rat("1"), rat("5")],
            vec![rat("5"), rat("1")],
        ] {
            let fitted = Ridge::fit(
                &Params::Ridge { lambdas },
                &fit_input(train.clone(), Some(validation.clone())),
            )
            .unwrap();
            assert_eq!(fitted.lambda, rat("5"));
            assert_eq!(fitted.intercept, rat("3"));
            assert_eq!(fitted.coefficients, vec![crate::rat_zero()]);
        }
    }

    #[test]
    fn more_than_one_lambda_with_empty_validation_is_malformed() {
        for validation in [Some(empty_rows()), None] {
            let error = Ridge::fit(
                &Params::Ridge {
                    lambdas: vec![rat("1"), rat("2")],
                },
                &fit_input(line_train(), validation),
            )
            .unwrap_err();
            assert!(
                matches!(error, Error::Malformed(_)),
                "expected malformed, got {error:?}"
            );
        }
    }

    #[test]
    fn any_singular_lambda_is_singular() {
        // Duplicated columns: lambda 1 is unique, lambda 0 is not, and the
        // request is singular either way.
        let train = rows(&[&["1", "1"], &["2", "2"], &["4", "4"]], &["1", "0", "3"]);
        for lambdas in [vec![rat("0")], vec![rat("1"), rat("0")]] {
            let error = Ridge::fit(
                &Params::Ridge { lambdas },
                &fit_input(train.clone(), Some(empty_rows())),
            )
            .unwrap_err();
            assert!(
                matches!(error, Error::Singular(_)),
                "expected singular, got {error:?}"
            );
        }
    }

    #[test]
    fn end_to_end_duplicated_columns_with_positive_lambda() {
        // The corner case, by hand: mean(x) = 7/3 for both columns,
        // mean(y) = 4/3, Cov with lambda 1/2 gives 37/18 on the diagonal and
        // 14/9 off it, right-hand side 11/9 for both. By symmetry both
        // coefficients are 22/65, the intercept is 4/3 - 2*(22/65)*(7/3) =
        // -16/65, and predicting at (1, 2) gives -16/65 + 3*(22/65) = 10/13.
        let answer = crate::answer_file(&json!({
            "id": "ridge-corner",
            "model": "ridge",
            "params": { "lambdas": ["1/2"] },
            "data": { "x": [["1", "1"], ["2", "2"], ["4", "4"]], "y": ["1", "0", "3"] },
            "predict": [["1", "2"]]
        }));
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["lambda"], "1/2");
        assert_eq!(answer["fitted"]["intercept"], "-16/65");
        assert_eq!(answer["fitted"]["coefficients"], json!(["22/65", "22/65"]));
        assert_eq!(answer["fitted"]["validation_mse"], json!([null]));
        assert_eq!(answer["predictions"][0], "10/13");

        // The same request with two lambdas and no split is malformed.
        let answer = crate::answer_file(&json!({
            "id": "ridge-two-no-validation",
            "model": "ridge",
            "params": { "lambdas": ["1", "2"] },
            "data": { "x": [["1"], ["2"], ["3"]], "y": ["5", "8", "11"] }
        }));
        assert_eq!(answer["ok"], false);
        assert_eq!(answer["error"], "malformed");
    }
}
