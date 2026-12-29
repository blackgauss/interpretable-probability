use iprob::{Kernel, Rational};
use serde_json::json;

use super::Model;
use crate::{
    rat_one, rat_usize, rat_zero, rationals_value, Data, Error, FitInput, MetricKind, ModelFit,
    Params, Predict, Prediction, Result,
};

/// Naive Bayes with exact, smoothed feature likelihoods.
///
/// The fitted value has two representations, chosen in `fit`:
///
/// * a fast integer representation, when `alpha = p/q` and every count-based
///   numerator and denominator below fit in a `u64` without overflow; and
/// * the plain `Kernel` representation used before, for any other `alpha`.
///
/// Both represent exactly the same model. The fast one is what makes
/// evaluation fast: see `FastTables`.
pub struct NaiveBayes;

/// Compare nonnegative rationals by cross multiplication, avoiding `Ratio`'s
/// general-purpose division-based ordering.
fn best_class(weights: &[Rational]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (index, weight) in weights.iter().enumerate() {
        if best.is_none_or(|best_index| {
            weights[best_index].numer() * weight.denom()
                < weight.numer() * weights[best_index].denom()
        }) {
            best = Some(index);
        }
    }
    best
}

/// Greatest common divisor of two `u64`s, by Euclid's algorithm.
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// The format string for the reduced fraction `num / den` (`den > 0`).
fn reduced_string(num: u64, den: u64) -> String {
    if num == 0 {
        return "0".to_string();
    }
    let g = gcd_u64(num, den);
    let (num, den) = (num / g, den / g);
    if den == 1 {
        num.to_string()
    } else {
        format!("{num}/{den}")
    }
}

/// Rational integers `0, 1, ..., 9, 10`, used to build other integers from
/// their decimal digits without naming `BigInt` (which this crate does not
/// depend on directly; it is reached only through `Rational::numer`).
fn digit_rationals() -> Vec<Rational> {
    (0..=10).map(|d| crate::rat_int(d)).collect()
}

/// The exact rational integer `value`, built digit by digit from
/// `digit_rationals`. Only used for small, `u64`-sized values in `fit` and
/// in the rare exact fallbacks, never in the float fast path.
fn rational_from_u64(value: u64, digits: &[Rational]) -> Rational {
    let ten = digits[10].numer().clone();
    let mut result = digits[0].numer().clone();
    for byte in value.to_string().bytes() {
        result = result * ten.clone() + digits[(byte - b'0') as usize].numer().clone();
    }
    Rational::from_integer(result)
}

/// The fast representation.
///
/// Write `alpha = p/q` in lowest terms. Then, for a feature count `cnt` and a
/// class count `cc`,
///
/// ```text
/// (cnt + alpha) / (cc + alpha * level)
///     = (cnt*q + p) / (cc*q + p*level),
/// ```
///
/// the `q` in the two `alpha` terms cancelling. Call the numerator `N` and the
/// denominator `D`. The unnormalised weight of class `c` for a row is
///
/// ```text
/// (cc_c / n) * prod_columns N(col, c, row[col]) / D(col, c),
/// ```
///
/// and `D` does not depend on the row. So `fit` stores the `u64` `N` and `D`
/// tables, the log of every `N`, and per class the log of the prior count and
/// the sum of the logs of the `D`s. Evaluation then scores a row with one
/// `f64` addition per (column, class) and only falls back to exact big-integer
/// products when the top two float scores are close enough that rounding
/// could change the winner (see `predict_class_row`).
pub struct FastTables {
    /// `N`, flattened by column: `column_offset[col]` is the start, and
    /// inside a column the index is `class * levels[col] + value`.
    numer: Vec<u64>,
    /// `log(N)`, in the same layout as `numer`.
    log_numer: Vec<f64>,
    /// `D`, flattened by column then class.
    denom: Vec<u64>,
    /// Start index of each column in `numer` / `log_numer`.
    column_offset: Vec<usize>,
    /// `log(class_count)` for classes seen in training, `-inf` otherwise.
    log_prior_count: Vec<f64>,
    /// `sum over columns of log(D)` for each class.
    log_denom_product: Vec<f64>,
    /// `n * prod_columns D`, as an exact integer rational, for exact
    /// comparisons and posteriors. One entry per class.
    denom_product: Vec<Rational>,
    /// Whether the class occurred in training. Classes with a zero prior
    /// have weight zero for every row and can never win (at least one class
    /// occurred, since training is non-empty).
    active: Vec<bool>,
}

impl FastTables {
    /// Build the fast tables from the counted data, or `None` if `alpha`
    /// does not fit in `u64`s or any `N` / `D` would overflow a `u64`.
    /// The caller then uses the exact `Kernel` representation instead.
    fn try_build(
        classes: usize,
        levels: &[usize],
        class_counts: &[usize],
        feature_counts: &[Vec<Vec<usize>>],
        alpha: &Rational,
    ) -> Option<Self> {
        let alpha_num: u64 = alpha.numer().to_string().parse().ok()?;
        let alpha_den: u64 = alpha.denom().to_string().parse().ok()?;
        if alpha_num == 0 || alpha_den == 0 {
            return None;
        }
        let n: u64 = class_counts.iter().sum::<usize>().try_into().ok()?;

        let mut numer = Vec::new();
        let mut log_numer = Vec::new();
        let mut denom = Vec::new();
        let mut column_offset = Vec::with_capacity(levels.len());
        let mut log_denom_product = vec![0.0f64; classes];

        for (column, &level) in levels.iter().enumerate() {
            column_offset.push(numer.len());
            // `D` depends only on the class and the column.
            let mut column_denoms = Vec::with_capacity(classes);
            for class in 0..classes {
                let d = (class_counts[class] as u64)
                    .checked_mul(alpha_den)?
                    .checked_add(alpha_num.checked_mul(level as u64)?)?;
                if d == 0 {
                    return None;
                }
                log_denom_product[class] += (d as f64).ln();
                column_denoms.push(d);
            }
            denom.extend_from_slice(&column_denoms);
            for class in 0..classes {
                for value in 0..level {
                    let count = feature_counts[column][class][value] as u64;
                    let num = count
                        .checked_mul(alpha_den)?
                        .checked_add(alpha_num)?;
                    if num == 0 {
                        return None;
                    }
                    numer.push(num);
                    log_numer.push((num as f64).ln());
                }
            }
        }

        // `denom_product` is the only big-integer work in `fit` for the fast
        // path, and it is done once per class rather than once per row.
        let digits = digit_rationals();
        let mut denom_product = Vec::with_capacity(classes);
        for class in 0..classes {
            let mut product = rational_from_u64(n, &digits);
            for column in 0..levels.len() {
                let factor = rational_from_u64(denom[column * classes + class], &digits);
                // Both factors are integers, so multiplying their numerators
                // is the whole product; keep the denominator 1.
                product = Rational::new_raw(
                    product.numer().clone() * factor.numer().clone(),
                    rat_one().numer().clone(),
                );
            }
            denom_product.push(product);
        }

        let active = class_counts.iter().map(|&count| count > 0).collect();
        let log_prior_count = class_counts
            .iter()
            .map(|&count| if count == 0 { f64::NEG_INFINITY } else { (count as f64).ln() })
            .collect();

        Some(Self {
            numer,
            log_numer,
            denom,
            column_offset,
            log_prior_count,
            log_denom_product,
            denom_product,
            active,
        })
    }

    fn fitted_json(&self, levels: &[usize], class_counts: &[usize], n: usize) -> serde_json::Value {
        let classes = class_counts.len();
        let priors: Vec<String> = class_counts
            .iter()
            .map(|&count| reduced_string(count as u64, n as u64))
            .collect();
        let mut likelihoods: Vec<Vec<Vec<String>>> = Vec::with_capacity(levels.len());
        for (column, &level) in levels.iter().enumerate() {
            let mut column_rows = Vec::with_capacity(classes);
            for class in 0..classes {
                let d = self.denom[column * classes + class];
                let base = self.column_offset[column] + class * level;
                column_rows.push(
                    (0..level)
                        .map(|value| reduced_string(self.numer[base + value], d))
                        .collect(),
                );
            }
            likelihoods.push(column_rows);
        }
        json!({ "priors": priors, "likelihoods": likelihoods })
    }

    /// The exact unnormalised numerator of every class for `row`:
    /// `class_count * prod_columns N(col, class, row[col])`, as integer
    /// rationals. The matching denominators are `denom_product`.
    ///
    /// Only used for the two requested predictions and for evaluation rows
    /// whose float scores are too close to call, so building each `N`
    /// factor from its `u64` on the fly is cheaper than storing a big
    /// rational table for every entry.
    fn exact_numerators(&self, levels: &[usize], class_counts: &[usize], row: &[usize]) -> Vec<Rational> {
        let classes = class_counts.len();
        let digits = digit_rationals();
        let one = rat_one().numer().clone();
        let mut numerators: Vec<Rational> = class_counts
            .iter()
            .map(|&count| rational_from_u64(count as u64, &digits))
            .collect();
        for (column, &value) in row.iter().enumerate() {
            let base = self.column_offset[column];
            let level = levels[column];
            for class in 0..classes {
                if numerators[class] == rat_zero() {
                    // A zero prior stays zero whatever the features are.
                    continue;
                }
                let factor = rational_from_u64(self.numer[base + class * level + value], &digits);
                numerators[class] = Rational::new_raw(
                    numerators[class].numer().clone() * factor.numer().clone(),
                    one.clone(),
                );
            }
        }
        numerators
    }

    /// Exact best class for a row, from the numerator and denominator
    /// products. Ties keep the smallest label.
    fn exact_best_class(&self, numerators: &[Rational]) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (index, numerator) in numerators.iter().enumerate() {
            if best.is_none_or(|best_index| {
                numerators[best_index].numer() * self.denom_product[index].numer()
                    < numerator.numer() * self.denom_product[best_index].numer()
            }) {
                best = Some(index);
            }
        }
        best
    }

    /// The class for an evaluation row: float scores first, exact products
    /// only when the top two are within a generous rounding bound. The
    /// bound grows with the number of columns, since each of the
    /// additions (and each log) can round; `1e-7` per column is orders of
    /// magnitude above the few-ulp error of these sums, and far below a
    /// typical score gap, so the fallback is rare.
    fn predict_class_row(
        &self,
        levels: &[usize],
        class_counts: &[usize],
        row: &[usize],
    ) -> Result<usize> {
        let classes = class_counts.len();
        let mut scores = vec![f64::NEG_INFINITY; classes];
        for class in 0..classes {
            if self.active[class] {
                // `- log_denom_product`: the denominator product is in the
                // denominator of the weight, not the numerator.
                scores[class] = self.log_prior_count[class] - self.log_denom_product[class];
            }
        }
        for (column, &value) in row.iter().enumerate() {
            let base = self.column_offset[column];
            let level = levels[column];
            for class in 0..classes {
                if self.active[class] {
                    scores[class] += self.log_numer[base + class * level + value];
                }
            }
        }
        let mut best: Option<usize> = None;
        let mut second: f64 = f64::NEG_INFINITY;
        for (index, &score) in scores.iter().enumerate() {
            match best {
                None => best = Some(index),
                Some(best_index) if score > scores[best_index] => {
                    second = scores[best_index];
                    best = Some(index);
                }
                Some(_) => {
                    if score > second {
                        second = score;
                    }
                }
            }
        }
        let Some(best_index) = best else {
            return Err(Error::malformed("naive Bayes posterior is empty"));
        };
        if scores[best_index] - second > 1e-7 * (row.len() as f64 + 1.0) {
            return Ok(best_index);
        }
        // Too close to call in floating point: decide exactly.
        let numerators = self.exact_numerators(levels, class_counts, row);
        self.exact_best_class(&numerators)
            .ok_or_else(|| Error::malformed("naive Bayes posterior is empty"))
    }

    /// An exact posterior for a requested prediction row.
    fn predict_row(
        &self,
        levels: &[usize],
        class_counts: &[usize],
        row: &[usize],
    ) -> Result<Prediction> {
        let numerators = self.exact_numerators(levels, class_counts, row);
        let weights: Vec<Rational> = numerators
            .into_iter()
            .zip(&self.denom_product)
            .map(|(numerator, denominator)| {
                Rational::new_raw(numerator.numer().clone(), denominator.numer().clone())
            })
            .collect();
        let total = weights.iter().sum::<Rational>();
        if total <= rat_zero() {
            return Err(Error::malformed(
                "naive Bayes posterior has zero total mass",
            ));
        }
        let class = best_class(&weights)
            .ok_or_else(|| Error::malformed("naive Bayes posterior is empty"))?;
        let posterior = weights
            .into_iter()
            .map(|weight| weight / total.clone())
            .collect::<Vec<_>>();
        Ok(Prediction::Class { class, posterior })
    }
}

/// The fitted priors and one label-to-level kernel per feature column, for
/// alphas the fast integer representation cannot hold.
pub struct SlowTables {
    priors: Vec<Rational>,
    likelihoods: Vec<Kernel>,
}

impl SlowTables {
    fn predict_row(&self, row: &[usize], normalize: bool) -> Result<Prediction> {
        self.predict_row_inner(row, normalize)
    }

    fn predict_class_row(&self, row: &[usize]) -> Result<Prediction> {
        self.predict_row_inner(row, false)
    }

    fn predict_row_inner(&self, row: &[usize], normalize: bool) -> Result<Prediction> {
        if row.len() != self.likelihoods.len() {
            return Err(Error::malformed(
                "naive Bayes prediction row has the wrong length",
            ));
        }

        let mut weights = self.priors.clone();
        for (column, (&value, kernel)) in row.iter().zip(&self.likelihoods).enumerate() {
            for (class, weight) in weights.iter_mut().enumerate() {
                let likelihood = kernel
                    .rows()
                    .get(class)
                    .and_then(|row| row.get(value))
                    .ok_or_else(|| {
                        Error::malformed(format!(
                            "naive Bayes prediction is outside column {column}'s range"
                        ))
                    })?;
                // Keep the product unreduced until the posterior is needed.
                // Reduced rational multiplication would run a gcd at every
                // feature, although the final answers are reduced anyway.
                *weight = Rational::new_raw(
                    weight.numer().clone() * likelihood.numer().clone(),
                    weight.denom().clone() * likelihood.denom().clone(),
                );
            }
        }

        let class = best_class(&weights)
            .ok_or_else(|| Error::malformed("naive Bayes posterior is empty"))?;
        if !normalize {
            // Evaluation only needs the class; skip the total and the
            // division that the previous version computed and discarded.
            return Ok(Prediction::Class {
                class,
                posterior: Vec::new(),
            });
        }
        let total = weights.iter().sum::<Rational>();
        if total <= rat_zero() {
            return Err(Error::malformed(
                "naive Bayes posterior has zero total mass",
            ));
        }
        let posterior = weights
            .into_iter()
            .map(|weight| weight / total.clone())
            .collect::<Vec<_>>();
        Ok(Prediction::Class { class, posterior })
    }
}

/// The fitted naive Bayes model.
pub struct NaiveBayesParameters {
    levels: Vec<usize>,
    class_counts: Vec<usize>,
    n: usize,
    /// Some when the fast integer representation holds, None otherwise.
    fast: Option<FastTables>,
    /// Some exactly when `fast` is None.
    slow: Option<SlowTables>,
}

impl NaiveBayesParameters {
    fn check_row(&self, row: &[usize]) -> Result<()> {
        if row.len() != self.levels.len() {
            return Err(Error::malformed(
                "naive Bayes prediction row has the wrong length",
            ));
        }
        for (column, &value) in row.iter().enumerate() {
            if value >= self.levels[column] {
                return Err(Error::malformed(format!(
                    "naive Bayes prediction is outside column {column}'s range"
                )));
            }
        }
        Ok(())
    }

    fn predict_class_row(&self, row: &[usize]) -> Result<Prediction> {
        self.check_row(row)?;
        if let Some(fast) = &self.fast {
            let class = fast.predict_class_row(&self.levels, &self.class_counts, row)?;
            Ok(Prediction::Class {
                class,
                posterior: Vec::new(),
            })
        } else {
            self.slow
                .as_ref()
                .expect("a fitted model has fast or slow tables")
                .predict_class_row(row)
        }
    }

    fn predict_row(&self, row: &[usize]) -> Result<Prediction> {
        self.check_row(row)?;
        if let Some(fast) = &self.fast {
            fast.predict_row(&self.levels, &self.class_counts, row)
        } else {
            self.slow
                .as_ref()
                .expect("a fitted model has fast or slow tables")
                .predict_row(row, true)
        }
    }
}

impl Model for NaiveBayes {
    const NAME: &'static str = "naive_bayes";
    const METRIC: MetricKind = MetricKind::Accuracy;
    type Fitted = NaiveBayesParameters;

    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
        let Params::NaiveBayes {
            classes,
            levels,
            alpha,
        } = params
        else {
            return Err(Error::malformed("wrong parameters for naive_bayes"));
        };
        if *classes == 0
            || levels.is_empty()
            || levels.iter().any(|&level| level == 0)
            || alpha <= &rat_zero()
        {
            return Err(Error::malformed("invalid naive Bayes parameters"));
        }
        let Data::Labels { x, y } = &input.train else {
            return Err(Error::malformed("naive_bayes requires label data"));
        };
        if x.is_empty() || x.len() != y.len() {
            return Err(Error::malformed(
                "naive Bayes training data is empty or mismatched",
            ));
        }

        let mut class_counts = vec![0usize; *classes];
        let mut feature_counts: Vec<Vec<Vec<usize>>> = levels
            .iter()
            .map(|&level| vec![vec![0; level]; *classes])
            .collect();
        for (row, label) in x.iter().zip(y) {
            if row.len() != levels.len() {
                return Err(Error::malformed(
                    "naive Bayes training row has the wrong length",
                ));
            }
            let class = *label;
            if class >= *classes {
                return Err(Error::malformed(
                    "naive Bayes training label is out of range",
                ));
            }
            class_counts[class] += 1;
            for (column, (&value, &level)) in row.iter().zip(levels).enumerate() {
                if value >= level {
                    return Err(Error::malformed(
                        "naive Bayes training level is out of range",
                    ));
                }
                feature_counts[column][class][value] += 1;
            }
        }

        let n = x.len();
        let fast = FastTables::try_build(
            *classes,
            levels,
            &class_counts,
            &feature_counts,
            alpha,
        );
        let slow = if fast.is_some() {
            None
        } else {
            // The previous representation. Cache the rational for each
            // distinct count once, rather than parsing `rat_usize` for
            // every table entry.
            // `level` can exceed the number of training rows, so the cache
            // must run to the larger of the two.
            let count_rationals: Vec<Rational> =
                (0..=n.max(*levels.iter().max().unwrap_or(&0))).map(rat_usize).collect();
            let numerator_by_count: Vec<Rational> = count_rationals
                .iter()
                .map(|count| count.clone() + alpha.clone())
                .collect();
            let priors = class_counts
                .iter()
                .map(|count| count_rationals[*count].clone() / count_rationals[n].clone())
                .collect();
            let likelihoods = levels
                .iter()
                .enumerate()
                .map(|(column, &level)| {
                    let rows = (0..*classes)
                        .map(|class| {
                            let denominator =
                                count_rationals[class_counts[class]].clone()
                                    + alpha.clone() * count_rationals[level].clone();
                            (0..level)
                                .map(|value| {
                                    numerator_by_count[feature_counts[column][class][value]].clone()
                                        / denominator.clone()
                                })
                                .collect::<Vec<Rational>>()
                        })
                        .collect::<Vec<_>>();
                    // Every row is a smoothed count distribution, so its exact
                    // entries already sum to one. Avoid rechecking those sums.
                    Kernel::from_rows_unchecked(rows)
                })
                .collect::<Vec<_>>();
            Some(SlowTables {
                priors,
                likelihoods,
            })
        };
        Ok(NaiveBayesParameters {
            levels: levels.clone(),
            class_counts,
            n,
            fast,
            slow,
        })
    }

    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit> {
        let Data::Labels { x, .. } = data else {
            return Err(Error::malformed("naive_bayes requires label data"));
        };
        let Predict::Labels(predict_rows) = predict else {
            return Err(Error::malformed("naive_bayes requires label predictions"));
        };
        let evaluation = x
            .iter()
            .map(|row| fitted.predict_class_row(row).map(|prediction| vec![prediction]))
            .collect::<Result<Vec<_>>>()?;
        let predictions = predict_rows
            .iter()
            .map(|row| fitted.predict_row(row))
            .collect::<Result<Vec<_>>>()?;
        let fitted_value = if let Some(fast) = &fitted.fast {
            fast.fitted_json(&fitted.levels, &fitted.class_counts, fitted.n)
        } else {
            let slow = fitted
                .slow
                .as_ref()
                .expect("a fitted model has fast or slow tables");
            json!({
                "priors": rationals_value(&slow.priors),
                "likelihoods": slow
                    .likelihoods
                    .iter()
                    .map(|kernel| {
                        kernel
                            .rows()
                            .iter()
                            .map(|row| rationals_value(row))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>(),
            })
        };
        Ok(ModelFit {
            fitted: fitted_value,
            predictions,
            evaluation,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn hand_computed_fit_and_posterior_include_an_unseen_label() {
        let input = json!({
            "id": "hand",
            "model": "naive_bayes",
            "params": {"classes": 3, "levels": [2], "alpha": 1},
            "data": {"x": [[0], [0], [1], [1]], "y": [0, 0, 1, 1]},
            "predict": [[0], [1]]
        });
        let answer = crate::answer_file(&input);
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["priors"], json!(["1/2", "1/2", "0"]));
        assert_eq!(
            answer["fitted"]["likelihoods"],
            json!([[["3/4", "1/4"], ["1/4", "3/4"], ["1/2", "1/2"]]])
        );
        assert_eq!(
            answer["predictions"],
            json!([
                {"class": 0, "posterior": ["3/4", "1/4", "0"]},
                {"class": 1, "posterior": ["1/4", "3/4", "0"]}
            ])
        );
        assert_eq!(answer["metrics"]["train"]["accuracy"], "1");
    }

    #[test]
    fn posterior_ties_choose_the_smallest_label() {
        let input = json!({
            "id": "tie",
            "model": "naive_bayes",
            "params": {"classes": 4, "levels": [3], "alpha": 1},
            "data": {"x": [[0], [1], [0], [1]], "y": [2, 2, 1, 1]},
            "predict": [[0], [2]]
        });
        let answer = crate::answer_file(&input);
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["priors"], json!(["0", "1/2", "1/2", "0"]));
        assert_eq!(
            answer["predictions"],
            json!([
                {"class": 1, "posterior": ["0", "1/2", "1/2", "0"]},
                {"class": 1, "posterior": ["0", "1/2", "1/2", "0"]}
            ])
        );
    }

    #[test]
    fn alpha_with_a_large_numerator_still_matches_the_exact_formula() {
        // alpha = 10^9 is a JSON integer in the request, as in the speed
        // harness's broken-request mutations. The fast path must still
        // answer with the exact likelihoods, not a float approximation.
        let input = json!({
            "id": "big-alpha",
            "model": "naive_bayes",
            "params": {"classes": 2, "levels": [2], "alpha": 1000000000},
            "data": {"x": [[0], [0], [1], [1]], "y": [0, 0, 1, 1]},
            "predict": [[0], [1]]
        });
        let answer = crate::answer_file(&input);
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["priors"], json!(["1/2", "1/2"]));
        assert_eq!(answer["predictions"][0]["class"], 0);
        assert_eq!(answer["predictions"][1]["class"], 1);
        // (2 + 10^9) / (2 + 2*10^9), reduced by the common factor 2.
        assert_eq!(
            answer["fitted"]["likelihoods"][0][0][0],
            "500000001/1000000001"
        );
    }
}
