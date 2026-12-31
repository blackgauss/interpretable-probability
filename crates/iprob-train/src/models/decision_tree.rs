use iprob::{conditional_expectation, AtomSpace, Measure, Rational};
use num_bigint::BigInt;
use num_integer::Integer;
use serde_json::{json, Value};

use crate::{
    rat_int, rat_one, rat_usize, rat_zero, rational_value, Data, Error, FitInput, MetricKind,
    ModelFit, Params, Predict, Prediction, Result,
};

use super::Model;

/// A regression tree whose leaves are conditional means of the training rows.
pub struct DecisionTree;

/// The fitted tree. The row indices in its leaves are used to form the
/// [`AtomSpace`] during fitting and by the tests for conditional expectations.
pub struct FittedTree {
    root: Node,
}

impl FittedTree {
    /// Root in the same exact wire format as the training response.
    /// Use when the caller will route its own rows and needs no training predictions.
    pub fn structure(&self) -> Value {
        self.root.to_value()
    }
}

enum Node {
    Leaf {
        rows: Vec<usize>,
        value: Rational,
    },
    Split {
        feature: usize,
        threshold: Rational,
        left: Box<Node>,
        right: Box<Node>,
    },
}

struct BestSplit {
    gain: Rational,
    feature: usize,
    threshold: Rational,
}

/// Check the shape of row data before the tree indexes it.
fn checked_rows(data: &Data) -> Result<(&[Vec<Rational>], &[Rational])> {
    let Data::Rows { x, y } = data else {
        return Err(Error::malformed("decision_tree requires row data"));
    };
    let valid = !x.is_empty()
        && x.len() == y.len()
        && !x[0].is_empty()
        && x.iter().all(|row| row.len() == x[0].len());
    if !valid {
        return Err(Error::malformed(
            "decision_tree requires nonempty, rectangular rows",
        ));
    }
    Ok((x, y))
}

/// Scale every `x` and `y` value by one common denominator, if that can be
/// done in `i128` without endangering the gain comparisons in [`grow_int`].
///
/// Returns `(xs, ys, scale)` where each scaled value is `value * scale`, an
/// integer, or `None` to use the exact `Rational` path. The timed workloads
/// use small denominators, so their common denominator (2520 for denominators
/// 1..=9) is tiny and the whole search becomes integer arithmetic. Values
/// with huge numerators or denominators fall back, so exactness for them
/// never depends on this bound.
///
/// The gain of a split is `D^2 / (n * left * right)` with
/// `D = n * left_sum - left * total_sum` (see [`grow_int`]). With
/// `M = max |scaled value|`, `|D| <= 2 * n^2 * M`, and that has to fit in
/// `i128` (with margin). Comparing two gains needs longer products, which
/// [`larger`] takes care of.
fn scaled_data(
    x: &[Vec<Rational>],
    y: &[Rational],
    mass: usize,
) -> Option<(Vec<Vec<i128>>, Vec<i128>, i128)> {
    // Numerator and denominator of each reduced value, as `i128`s.
    let mut parts: Vec<Vec<(i128, i128)>> = Vec::with_capacity(x.len());
    let mut y_parts: Vec<(i128, i128)> = Vec::with_capacity(y.len());
    let part = |value: &Rational| -> Option<(i128, i128)> {
        let numer: i128 = value.numer().try_into().ok()?;
        let denom: i128 = value.denom().try_into().ok()?;
        if denom <= 0 || numer == i128::MIN {
            return None;
        }
        Some((numer, denom))
    };
    for row in x {
        let mut row_parts = Vec::with_capacity(row.len());
        for value in row {
            row_parts.push(part(value)?);
        }
        parts.push(row_parts);
    }
    for value in y {
        y_parts.push(part(value)?);
    }
    // Least common multiple of all denominators.
    let mut scale: i128 = 1;
    for row in &parts {
        for &(_, denom) in row {
            scale = scale.checked_div(scale.gcd(&denom))?.checked_mul(denom)?;
        }
    }
    for &(_, denom) in &y_parts {
        scale = scale.checked_div(scale.gcd(&denom))?.checked_mul(denom)?;
    }
    // Leaf denominators are `scale * n` and threshold denominators `2 * scale`.
    scale.checked_mul(2)?;
    scale.checked_mul(mass as i128)?;
    // Scale every value, tracking the largest scaled magnitude.
    let mut max_scaled: i128 = 0;
    let mut scale_value = |part: &(i128, i128)| -> Option<i128> {
        let scaled = part.0.checked_mul(scale.checked_div(part.1)?)?;
        max_scaled = max_scaled.max(scaled.checked_abs()?);
        Some(scaled)
    };
    let mut xs = Vec::with_capacity(x.len());
    for row in &parts {
        let mut scaled_row = Vec::with_capacity(row.len());
        for part in row {
            scaled_row.push(scale_value(part)?);
        }
        xs.push(scaled_row);
    }
    let mut ys = Vec::with_capacity(y.len());
    for part in &y_parts {
        ys.push(scale_value(part)?);
    }
    // The bound on `D` derived above, with a factor of 2 to spare.
    let n = mass as i128;
    n.checked_mul(n)?.checked_mul(max_scaled)?.checked_mul(4)?;
    Some((xs, ys, scale))
}

/// Whether `a^2 * b > c^2 * d`. Only if that is too long for `i128` does it take longer numbers.
fn larger(a: i128, b: usize, c: i128, d: usize) -> bool {
    let short = |x: i128, y: usize| x.checked_mul(x)?.checked_mul(y as i128);
    match (short(a, b), short(c, d)) {
        (Some(left), Some(right)) => left > right,
        _ => BigInt::from(a) * a * b > BigInt::from(c) * c * d,
    }
}

struct BestIntSplit {
    /// `n * left_sum - left_len * total_sum` for the scaled `y` values.
    d: i128,
    left_len: usize,
    right_len: usize,
    feature: usize,
    /// Last scaled `x` value in the left group and first in the right group.
    cut: i128,
    next: i128,
}

/// Integer version of [`grow`], on values pre-scaled by [`scaled_data`].
///
/// The SSE gain of a split is `D^2 / (n * left * right)` where
/// `D = n * left_sum - left * total_sum`: it is the between-group term
/// `left_sum^2/left + right_sum^2/right - total_sum^2/n` rewritten, with
/// the common `1/scale^2` factor (and `n`) cancelling in comparisons. A
/// candidate therefore needs only two integer multiplications and a
/// cross-multiplication against the incumbent, instead of `Rational`
/// divisions and gcd reductions, and `D == 0` is exactly zero gain. Ties
/// keep the incumbent, so features and thresholds are still visited in
/// documented order and the first (smallest feature, smallest threshold)
/// wins. Leaf values and thresholds are rebuilt as exact rationals.
#[allow(clippy::too_many_arguments)]
fn grow_int(
    weights: Option<&[usize]>,
    xs: &[Vec<i128>],
    ys: &[i128],
    rows: Vec<usize>,
    max_depth: usize,
    min_leaf: usize,
    depth: usize,
    scale: i128,
) -> Node {
    let mass = |i: usize| weights.map_or(1, |w| w[i]);
    let n: usize = weights.map_or_else(|| rows.len(), |w| rows.iter().map(|&i| w[i]).sum());
    let total_sum: i128 = rows.iter().map(|&row| ys[row] * mass(row) as i128).sum();
    let leaf = || Node::Leaf {
        rows: rows.clone(),
        // Mean: (total_sum / scale) / n.
        value: Rational::new(total_sum.into(), (scale * n as i128).into()),
    };
    if depth >= max_depth || n / 2 < min_leaf {
        return leaf();
    }
    let mut best: Option<BestIntSplit> = None;
    for feature in 0..xs[0].len() {
        let mut order = rows.clone();
        order.sort_by(|a, b| xs[*a][feature].cmp(&xs[*b][feature]));
        let mut left_sum: i128 = 0;
        let mut left_mass = 0;
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len() && xs[order[end]][feature] == xs[order[start]][feature] {
                end += 1;
            }
            for &row in &order[start..end] {
                left_sum += ys[row] * mass(row) as i128;
                left_mass += mass(row);
            }
            if end < order.len() && left_mass >= min_leaf && n - left_mass >= min_leaf {
                let d = n as i128 * left_sum - left_mass as i128 * total_sum;
                if d != 0 {
                    let replace = match &best {
                        None => true,
                        Some(current) => larger(
                            d,
                            current.left_len * current.right_len,
                            current.d,
                            left_mass * (n - left_mass),
                        ),
                    };
                    if replace {
                        best = Some(BestIntSplit {
                            d,
                            left_len: left_mass,
                            right_len: n - left_mass,
                            feature,
                            cut: xs[order[start]][feature],
                            next: xs[order[end]][feature],
                        });
                    }
                }
            }
            start = end;
        }
    }
    match best {
        Some(best) => {
            // `x <= threshold` is `scaled x <= cut`, since scaled `x`
            // values are integers and the threshold lies strictly between
            // `cut` and `next`.
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &row in &rows {
                if xs[row][best.feature] <= best.cut {
                    left.push(row);
                } else {
                    right.push(row);
                }
            }
            Node::Split {
                feature: best.feature,
                threshold: Rational::new((best.cut + best.next).into(), (2 * scale).into()),
                left: Box::new(grow_int(
                    weights,
                    xs,
                    ys,
                    left,
                    max_depth,
                    min_leaf,
                    depth + 1,
                    scale,
                )),
                right: Box::new(grow_int(
                    weights,
                    xs,
                    ys,
                    right,
                    max_depth,
                    min_leaf,
                    depth + 1,
                    scale,
                )),
            }
        }
        None => leaf(),
    }
}

impl Node {
    /// Collect the leaves in left-to-right order. Since every recursive split
    /// partitions its parent's rows, this is a partition of all training rows.
    fn atom_space(&self) -> Result<AtomSpace> {
        fn collect(node: &Node, atoms: &mut Vec<Vec<usize>>) {
            match node {
                Node::Leaf { rows, .. } => atoms.push(rows.clone()),
                Node::Split { left, right, .. } => {
                    collect(left, atoms);
                    collect(right, atoms);
                }
            }
        }
        let mut atoms = Vec::new();
        collect(self, &mut atoms);
        AtomSpace::new(&atoms).map_err(|error| Error::malformed(error.to_string()))
    }

    /// Replace the placeholder leaf values with the conditional expectations
    /// returned in atom order.
    fn set_leaf_values(&mut self, values: &[Rational], next: &mut usize) -> Result<()> {
        match self {
            Node::Leaf { value, .. } => {
                let replacement = values.get(*next).cloned().ok_or_else(|| {
                    Error::malformed("conditional expectation has too few leaf values")
                })?;
                *value = replacement;
                *next += 1;
                Ok(())
            }
            Node::Split { left, right, .. } => {
                left.set_leaf_values(values, next)?;
                right.set_leaf_values(values, next)?;
                Ok(())
            }
        }
    }

    fn prediction<'a>(&'a self, row: &[Rational]) -> Option<&'a Rational> {
        let mut node = self;
        loop {
            match node {
                Node::Leaf { value, .. } => return Some(value),
                Node::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let value = row.get(*feature)?;
                    node = if value <= threshold {
                        left.as_ref()
                    } else {
                        right.as_ref()
                    };
                }
            }
        }
    }

    fn to_value(&self) -> Value {
        match self {
            Node::Leaf { value, .. } => json!({ "leaf": rational_value(value) }),
            Node::Split {
                feature,
                threshold,
                left,
                right,
            } => json!({
                "feature": feature,
                "threshold": rational_value(threshold),
                "left": left.to_value(),
                "right": right.to_value(),
            }),
        }
    }
}

/// Grow one node. Features and thresholds are visited in documented order, and a
/// candidate replaces the incumbent only for a strictly larger gain. Consequently
/// equal gains retain the smallest feature and then the smallest threshold.
fn grow(
    weights: &[Rational],
    x: &[Vec<Rational>],
    y: &[Rational],
    rows: Vec<usize>,
    max_depth: usize,
    min_leaf: usize,
    depth: usize,
) -> Node {
    // y holds weighted targets.
    let total_sum = rows.iter().map(|&row| &y[row]).sum::<Rational>();
    let total = rows.iter().map(|&row| &weights[row]).sum::<Rational>();
    let minimum = rat_usize(min_leaf);
    let mut best: Option<BestSplit> = None;
    if depth < max_depth {
        for feature in 0..x[0].len() {
            // Sort row indices once, then use prefix sums to evaluate every
            // threshold without rescanning and recomputing both child SSEs.
            let mut order = rows.clone();
            order.sort_by(|a, b| x[*a][feature].cmp(&x[*b][feature]));
            let mut prefix = rat_zero();
            let mut mass = rat_zero();
            let mut start = 0;
            while start < order.len() {
                let mut end = start + 1;
                while end < order.len() && x[order[end]][feature] == x[order[start]][feature] {
                    end += 1;
                }
                for &row in &order[start..end] {
                    mass += &weights[row];
                    prefix += &y[row];
                }
                let right_mass = &total - &mass;
                if end < order.len() && mass >= minimum && right_mass >= minimum {
                    let threshold =
                        (&x[order[start]][feature] + &x[order[end]][feature]) / rat_int(2);
                    let left_sum = &prefix;
                    let right_sum = &total_sum - left_sum;
                    // With weighted sums, SSE = sum(w*y²) - sum(w*y)² / mass.
                    // The Q terms cancel in the gain, leaving this between-
                    // group expression. It is exactly the format's SSE gain.
                    let gain = left_sum * left_sum / &mass + &right_sum * &right_sum / right_mass
                        - &total_sum * &total_sum / &total;
                    let replace = match &best {
                        None => true,
                        Some(current) => gain > current.gain,
                    };
                    if gain > rat_zero() && replace {
                        best = Some(BestSplit {
                            gain,
                            feature,
                            threshold,
                        });
                    }
                }
                start = end;
            }
        }
    }
    match best {
        Some(best) => {
            // Partition only once. Building children at every improved cut
            // could rescan all rows for each distinct feature value.
            let (left, right) = rows
                .into_iter()
                .partition(|&i| x[i][best.feature] <= best.threshold);
            Node::Split {
                feature: best.feature,
                threshold: best.threshold,
                left: Box::new(grow(weights, x, y, left, max_depth, min_leaf, depth + 1)),
                right: Box::new(grow(weights, x, y, right, max_depth, min_leaf, depth + 1)),
            }
        }
        None => Node::Leaf {
            rows,
            value: total_sum / total,
        },
    }
}

impl DecisionTree {
    /// Fit with optional nonnegative observation masses. Both minimum child
    /// sizes and leaf means use raw mass. Zero-mass points cannot set cuts.
    pub fn fit_weighted(
        params: &Params,
        input: &FitInput,
        weights: Option<&[Rational]>,
    ) -> Result<FittedTree> {
        let Params::DecisionTree {
            max_depth,
            min_leaf,
        } = params
        else {
            return Err(Error::malformed("wrong parameters for decision_tree"));
        };
        if *min_leaf == 0 {
            return Err(Error::malformed("`min_leaf` must be at least 1"));
        }
        let (x, y) = checked_rows(&input.train)?;

        let mut frequencies = Vec::new();
        let mut total = Some(x.len());
        let rows = if let Some(w) = weights {
            if w.len() != x.len() || w.iter().any(|v| v < &rat_zero()) {
                return Err(Error::malformed("expected aligned nonnegative weights"));
            }
            total = w.iter().try_fold(0usize, |sum, v| {
                if !v.is_integer() {
                    return None;
                }
                let n: usize = v.numer().try_into().ok()?;
                frequencies.push(n);
                sum.checked_add(n)
            });
            let ids: Vec<_> = (0..w.len()).filter(|&i| w[i] > rat_zero()).collect();
            if ids.is_empty() {
                return Err(Error::malformed("zero training mass"));
            }
            ids
        } else {
            (0..x.len()).collect()
        };
        // Bound cross-products of child masses separately from scaled targets.
        if let Some((xs, ys, scale)) = total.and_then(|n| {
            n.checked_mul(n)?;
            scaled_data(x, y, n)
        }) {
            let root = grow_int(
                weights.map(|_| frequencies.as_slice()),
                &xs,
                &ys,
                rows,
                *max_depth,
                *min_leaf,
                0,
                scale,
            );
            return Ok(FittedTree { root });
        }
        if let Some(w) = weights {
            let weighted = y.iter().zip(w).map(|(a, b)| a * b).collect::<Vec<_>>();
            let root = grow(w, x, &weighted, rows, *max_depth, *min_leaf, 0);
            return Ok(FittedTree { root });
        }
        let mut root = grow(
            &vec![rat_one(); x.len()],
            x,
            y,
            rows,
            *max_depth,
            *min_leaf,
            0,
        );
        // A leaf is an atom of the training-row partition. Under the uniform
        // measure, conditional_expectation gives exactly the mean in each leaf.
        let leaves = root.atom_space()?;
        let weights = vec![rat_one() / rat_usize(x.len()); x.len()];
        let measure =
            Measure::new(&weights).map_err(|error| Error::malformed(error.to_string()))?;
        let expectations = conditional_expectation(&measure, y, &leaves)
            .map_err(|error| Error::malformed(error.to_string()))?;
        let mut next_leaf = 0;
        root.set_leaf_values(&expectations, &mut next_leaf)?;
        if next_leaf != expectations.len() {
            return Err(Error::malformed(
                "conditional expectation has extra leaf values",
            ));
        }
        Ok(FittedTree { root })
    }
}
impl Model for DecisionTree {
    const NAME: &'static str = "decision_tree";
    const METRIC: MetricKind = MetricKind::Mse;
    type Fitted = FittedTree;

    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
        Self::fit_weighted(params, input, None)
    }

    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit> {
        let (x, _) = checked_rows(data)?;
        let Predict::Rows(predict_rows) = predict else {
            return Err(Error::malformed("decision_tree requires row predictions"));
        };
        let width = x[0].len();
        if predict_rows.iter().any(|row| row.len() != width) {
            return Err(Error::malformed(
                "decision_tree prediction row has the wrong length",
            ));
        }
        let evaluate = |row: &[Rational]| {
            fitted
                .root
                .prediction(row)
                .cloned()
                .map(Prediction::Number)
                .ok_or_else(|| Error::malformed("decision_tree prediction row has too few columns"))
        };
        let evaluation = x
            .iter()
            .map(|row| evaluate(row).map(|prediction| vec![prediction]))
            .collect::<Result<Vec<_>>>()?;
        let predictions = predict_rows
            .iter()
            .map(|row| evaluate(row))
            .collect::<Result<Vec<_>>>()?;
        Ok(ModelFit {
            fitted: json!({ "tree": fitted.structure() }),
            predictions,
            evaluation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit_tree(
        x: Vec<Vec<Rational>>,
        y: Vec<Rational>,
        max_depth: usize,
        min_leaf: usize,
    ) -> FittedTree {
        let input = FitInput {
            train: Data::Rows { x, y },
            validation: None,
        };
        DecisionTree::fit(
            &Params::DecisionTree {
                max_depth,
                min_leaf,
            },
            &input,
        )
        .unwrap()
    }

    fn predictions(fitted: &FittedTree, x: &[Vec<Rational>]) -> Vec<Rational> {
        x.iter()
            .map(|row| fitted.root.prediction(row).unwrap().clone())
            .collect()
    }

    /// Large targets need comparisons beyond `i128`, but not another tree.
    #[test]
    fn the_size_of_the_targets_does_not_change_the_tree() {
        let number = |k: usize, by: usize| rat_int((k * by % 101) as i64);
        let x: Vec<Vec<Rational>> = (0..200)
            .map(|k| vec![number(k, 37), number(k, 59), number(k, 83)])
            .collect();
        let y: Vec<Rational> = (0..200).map(|k| number(k * k, 13) - rat_int(50)).collect();
        let large = rat_int(1_000_000_000_000_000_003);
        let times: Vec<Rational> = y.iter().map(|y| y * &large).collect();
        assert!(scaled_data(&x, &times, x.len()).is_some());
        assert!(
            larger(i128::MAX, 2, i128::MAX, 1)
                && !larger(i128::MAX, 1, -i128::MAX, 1)
                && larger(-3, 1, 2, 2)
        );
        let small = predictions(&fit_tree(x.clone(), y, 6, 2), &x);
        let found = predictions(&fit_tree(x.clone(), times, 6, 2), &x);
        assert!(small.iter().any(|p| *p != small[0]));
        assert!(small.iter().zip(&found).all(|(s, f)| s * &large == *f));
    }

    #[test]
    fn training_predictions_are_the_conditional_expectation() {
        let x = vec![
            vec![rat_int(0)],
            vec![rat_int(1)],
            vec![rat_int(2)],
            vec![rat_int(3)],
        ];
        let y = vec![rat_int(0), rat_int(0), rat_int(6), rat_int(6)];
        let fitted = fit_tree(x.clone(), y.clone(), 1, 1);
        let leaves = fitted.root.atom_space().unwrap();
        assert_eq!(leaves.atoms().len(), 2);
        let weights = vec![rat_one() / rat_usize(x.len()); x.len()];
        let measure = Measure::new(&weights).unwrap();
        let expected = conditional_expectation(&measure, &y, &leaves).unwrap();
        for (row_index, row) in x.iter().enumerate() {
            assert_eq!(
                fitted.root.prediction(row).unwrap(),
                &expected[leaves.atom_of(row_index)]
            );
        }
    }

    #[test]
    fn hand_worked_split_uses_the_midpoint_and_leaf_means() {
        // The root SSE is 24. The split at 3/2 has SSE 0, larger than the
        // gain from 1/2, so its two leaves predict 0 and 6.
        let x = vec![vec![rat_int(0)], vec![rat_int(1)], vec![rat_int(2)]];
        let y = vec![rat_int(0), rat_int(0), rat_int(6)];
        let fitted = fit_tree(x, y, 2, 1);
        assert_eq!(
            fitted.root.to_value(),
            json!({
                "feature": 0,
                "threshold": "3/2",
                "left": {"leaf": "0"},
                "right": {"leaf": "6"}
            })
        );
        let query = vec![
            vec![rat_int(1)],
            vec![rat_int(3) / rat_int(2)],
            vec![rat_int(8)],
        ];
        assert_eq!(
            predictions(&fitted, &query),
            vec![rat_int(0), rat_int(0), rat_int(6)]
        );
    }

    #[test]
    fn equal_gains_choose_the_smallest_feature() {
        let x = vec![
            vec![rat_int(0), rat_int(0)],
            vec![rat_int(1), rat_int(1)],
            vec![rat_int(2), rat_int(2)],
        ];
        let y = vec![rat_int(0), rat_int(0), rat_int(6)];
        let fitted = fit_tree(x, y, 1, 1);
        let tree = fitted.root.to_value();
        assert_eq!(tree["feature"], json!(0));
        assert_eq!(tree["threshold"], json!("3/2"));
    }

    #[test]
    fn equal_gains_choose_the_smallest_threshold() {
        // Both thresholds have gain 6; 1/2 is considered first.
        let x = vec![vec![rat_int(0)], vec![rat_int(1)], vec![rat_int(2)]];
        let y = vec![rat_int(0), rat_int(6), rat_int(0)];
        let fitted = fit_tree(x, y, 1, 1);
        let tree = fitted.root.to_value();
        assert_eq!(tree["threshold"], json!("1/2"));
        assert_eq!(tree["right"], json!({"leaf": "3"}));
    }

    #[test]
    fn oversized_min_leaf_makes_one_group_without_overflow() {
        let tree = fit_tree(
            vec![vec![rat_int(0)], vec![rat_int(1)]],
            vec![rat_int(0), rat_int(1)],
            1,
            usize::MAX,
        );
        assert_eq!(tree.structure(), json!({"leaf": "1/2"}));
    }

    #[test]
    fn zero_gain_at_the_root_does_not_split_for_a_deeper_gain() {
        // Each root split has gain zero, but either child could be split on
        // the other feature. The format therefore requires one leaf.
        let x = vec![
            vec![rat_int(0), rat_int(0)],
            vec![rat_int(0), rat_int(1)],
            vec![rat_int(1), rat_int(0)],
            vec![rat_int(1), rat_int(1)],
        ];
        let y = vec![rat_int(0), rat_int(1), rat_int(1), rat_int(0)];
        let fitted = fit_tree(x, y, 2, 1);
        assert_eq!(fitted.root.to_value(), json!({"leaf": "1/2"}));
    }
}
