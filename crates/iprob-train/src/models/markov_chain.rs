use serde_json::json;

use crate::{
    rat_usize, rationals_matrix_value, rationals_value, Data, Error, FitInput, MetricKind,
    ModelFit, Params, Predict, Result,
};

use super::Model;

/// Greatest common divisor of two big integers, by Euclid's algorithm.
///
/// The type is deliberately left to inference: `iprob-train` depends on
/// `iprob`, not directly on the big-integer crate, so the integer type
/// behind `crate::Rational` can be used but not named. A macro expands
/// into the calling function, where the type is inferred from the
/// arguments. All values passed here are nonnegative.
macro_rules! bigint_gcd {
    ($a:expr, $b:expr) => {{
        let mut x = $a;
        let mut y = $b;
        let zero = crate::rat_zero().numer().clone();
        while y != zero {
            let remainder = x.clone() % y.clone();
            x = y;
            y = remainder;
        }
        x
    }};
}

/// Markov chain fitted by counting, with `alpha` smoothing.
///
/// Multi-step predictions are computed with integer arithmetic over a
/// single common denominator instead of exact rationals step by step.
/// Each transition row is kept in the unreduced integer form
/// `A[i][j] / B[i]`, where `A` and `B` come from clearing the denominator
/// of `alpha` (see `fit`). With `L` the least common multiple of all the
/// `B[i]`, one step of the chain is the integer matrix
/// `C[i][j] = A[i][j] * (L / B[i])` applied to a numerator vector, and
/// the common denominator is multiplied by `L` each step. The numerator
/// vector is therefore a single big-integer vector and the loop does no
/// gcd reductions at all; each entry is reduced to a `Rational` once, at
/// the end. The old `Kernel::apply` version reduced after every multiply
/// and add, and its denominators grew through the iteration, which was
/// almost all of the running time.
///
/// A row that no training sequence leaves is uniform: `(0 + alpha) /
/// (alpha * states)` for `alpha > 0`, and the format's uniform rule
/// for `alpha == 0`. Zero steps is the starting state itself.
pub struct MarkovChain;

pub struct Fitted {
    states: usize,
    initial: Vec<crate::Rational>,
    /// The reduced transition rows, for the fitted output and the metric.
    transition: Vec<Vec<crate::Rational>>,
    /// Integer-valued `C[i][j] = A[i][j] * (L / B[i])`, stored as rationals
    /// with denominator 1 so the underlying integer type need not be named.
    scaled: Vec<Vec<crate::Rational>>,
    /// The integer `L`, least common multiple of all row denominators `B[i]`.
    lcm: crate::Rational,
}

impl Fitted {
    /// Distributions after each step count in `steps` (which must be
    /// sorted increasingly, duplicates allowed), from the point mass on
    /// `state` pushed through the transition matrix that many times.
    ///
    /// Walking once to the largest step count and snapshotting at each
    /// requested one shares work between requests from the same state.
    /// The state is validated by the caller (`parse_predict`); the check
    /// here is kept so this helper cannot index out of bounds on its own.
    fn walk(
        &self,
        state: usize,
        steps: &[usize],
    ) -> Result<Vec<Vec<crate::Rational>>> {
        if state >= self.states {
            return Err(Error::malformed("prediction state is outside the state range"));
        }
        // Work on the underlying integers directly. `numer()` of an
        // integer-valued rational is that integer; the type is inferred.
        let scaled: Vec<Vec<_>> = self
            .scaled
            .iter()
            .map(|row| row.iter().map(|value| value.numer().clone()).collect())
            .collect();
        let zero = crate::rat_zero().numer().clone();
        let mut current: Vec<_> = vec![zero.clone(); self.states];
        current[state] = crate::rat_one().numer().clone();
        let mut denominator = crate::rat_one().numer().clone();
        let step_denominator = self.lcm.numer().clone();
        let mut done = 0usize;
        let mut out = Vec::with_capacity(steps.len());
        for &wanted in steps {
            while done < wanted {
                let mut next: Vec<_> = vec![zero.clone(); self.states];
                for (from, weight) in current.iter().enumerate() {
                    if *weight == zero {
                        continue;
                    }
                    for (to, factor) in scaled[from].iter().enumerate() {
                        if *factor == zero {
                            continue;
                        }
                        // Borrow both large integers: cloning every matrix
                        // entry for every source state is costly once the
                        // distributions become dense.
                        next[to] += weight * factor;
                    }
                }
                current = next;
                denominator = denominator * step_denominator.clone();
                done += 1;
            }
            out.push(
                current
                    .iter()
                    .map(|numerator| {
                        crate::Rational::new(numerator.clone(), denominator.clone())
                    })
                    .collect(),
            );
        }
        Ok(out)
    }
}

impl Model for MarkovChain {
    const NAME: &'static str = "markov_chain";
    const METRIC: MetricKind = MetricKind::TransitionAccuracy;
    type Fitted = Fitted;

    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
        let Params::MarkovChain { states, alpha } = params else {
            return Err(Error::malformed("wrong parameters for markov_chain"));
        };
        let Data::Sequences(sequences) = &input.train else {
            return Err(Error::malformed("markov_chain requires sequence data"));
        };
        if sequences.is_empty() {
            return Err(Error::malformed("the training set is empty"));
        }
        let states = *states;
        if states == 0 {
            return Err(Error::malformed("`states` must be positive"));
        }

        let mut starts = vec![0usize; states];
        let mut counts = vec![vec![0usize; states]; states];
        for sequence in sequences {
            if sequence.is_empty() {
                return Err(Error::malformed("sequences must not be empty"));
            }
            if let Some(&first) = sequence.first() {
                if first >= states {
                    return Err(Error::malformed("state is outside the state range"));
                }
                starts[first] += 1;
            }
            for pair in sequence.windows(2) {
                let (from, to) = (pair[0], pair[1]);
                if from >= states || to >= states {
                    return Err(Error::malformed("state is outside the state range"));
                }
                counts[from][to] += 1;
            }
        }

        let n = rat_usize(sequences.len());
        let initial: Vec<crate::Rational> = starts
            .iter()
            .map(|&count| rat_usize(count) / n.clone())
            .collect();

        // Write each row as A[i][j] / B[i] with integer A and B, by
        // clearing the denominator of alpha: with alpha = ap / aq,
        //   (count + alpha) / (row_total + alpha * states)
        //       = (count * aq + ap) / (row_total * aq + ap * states).
        // A and B are still big integers in general (alpha may be huge),
        // but they are ordinary counts scaled by alpha's numerator and
        // denominator, so they stay small for ordinary requests.
        let alpha_num = alpha.numer().clone();
        let alpha_den = alpha.denom().clone();
        let states_big = rat_usize(states).numer().clone();
        let mut numerators: Vec<Vec<_>> = Vec::with_capacity(states);
        let mut denominators: Vec<_> = Vec::with_capacity(states);
        for row in &counts {
            let row_total: usize = row.iter().sum();
            if row_total == 0 {
                // Uniform row (see the struct comment), for any alpha.
                numerators.push(vec![crate::rat_one().numer().clone(); states]);
                denominators.push(states_big.clone());
                continue;
            }
            let row_total_big = rat_usize(row_total).numer().clone();
            let mut row_num: Vec<_> = row
                .iter()
                .map(|&count| {
                    rat_usize(count).numer().clone() * alpha_den.clone() + alpha_num.clone()
                })
                .collect();
            let mut row_den = row_total_big * alpha_den.clone() + alpha_num.clone() * states_big.clone();
            // Dividing the whole row by the gcd of all its entries and
            // its denominator changes no entry, and only ever shrinks
            // the common denominator L computed below.
            let mut common = row_num[0].clone();
            for value in &row_num[1..] {
                common = bigint_gcd!(common, value.clone());
            }
            common = bigint_gcd!(common, row_den.clone());
            if common != crate::rat_one().numer().clone() {
                row_num = row_num
                    .into_iter()
                    .map(|value| value / common.clone())
                    .collect();
                row_den = row_den / common;
            }
            numerators.push(row_num);
            denominators.push(row_den);
        }
        let transition: Vec<Vec<crate::Rational>> = numerators
            .iter()
            .zip(&denominators)
            .map(|(row, denominator)| {
                row.iter()
                    .map(|numerator| crate::Rational::new(numerator.clone(), denominator.clone()))
                    .collect()
            })
            .collect();
        // L = lcm of all row denominators, computed one row at a time.
        let mut lcm = denominators[0].clone();
        for denominator in &denominators[1..] {
            lcm = lcm.clone() / bigint_gcd!(lcm.clone(), denominator.clone()) * denominator.clone();
        }
        let scaled: Vec<Vec<crate::Rational>> = numerators
            .iter()
            .zip(&denominators)
            .map(|(row, denominator)| {
                let factor = lcm.clone() / denominator.clone();
                row.iter()
                    .map(|numerator| {
                        crate::Rational::from_integer(numerator.clone() * factor.clone())
                    })
                    .collect()
            })
            .collect();
        Ok(Fitted {
            states,
            initial,
            transition,
            scaled,
            lcm: crate::Rational::from_integer(lcm),
        })
    }

    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit> {
        let Data::Sequences(sequences) = data else {
            return Err(Error::malformed("markov_chain requires sequence data"));
        };
        let Predict::Markov(requests) = predict else {
            return Err(Error::malformed(
                "markov_chain requires markov predictions",
            ));
        };
        // Answer each distinct starting state once, walking its
        // distribution up to the largest requested step count and
        // snapshotting at the requested ones (in increasing order), so
        // duplicate or nested requests from the same state share work.
        // Results are placed back in the request order.
        let mut by_state: Vec<Vec<(usize, usize)>> = vec![Vec::new(); fitted.states];
        for (index, request) in requests.iter().enumerate() {
            if request.state >= fitted.states {
                return Err(Error::malformed(
                    "prediction state is outside the state range",
                ));
            }
            by_state[request.state].push((request.steps, index));
        }
        let mut predictions: Vec<Option<crate::Prediction>> =
            Vec::with_capacity(requests.len());
        predictions.resize_with(requests.len(), || None);
        for (state, mut wanted) in by_state.into_iter().enumerate() {
            if wanted.is_empty() {
                continue;
            }
            wanted.sort_unstable_by_key(|&(steps, _)| steps);
            let step_counts: Vec<usize> = wanted.iter().map(|&(steps, _)| steps).collect();
            let results = fitted.walk(state, &step_counts)?;
            for (result, &(_, index)) in results.into_iter().zip(&wanted) {
                predictions[index] = Some(crate::Prediction::Distribution(result));
            }
        }
        let predictions: Vec<crate::Prediction> = predictions
            .into_iter()
            .map(|prediction| prediction.ok_or_else(|| Error::malformed("missing prediction")))
            .collect::<Result<Vec<_>>>()?;

        // One 1-step distribution per transition, indexed by source state.
        // The shared metric takes the argmax (first largest, i.e. smallest
        // state on a tie) as the guess for the next state.
        let evaluation: Vec<Vec<crate::Prediction>> = sequences
            .iter()
            .map(|sequence| {
                sequence
                    .windows(2)
                    .map(|pair| {
                        crate::Prediction::Distribution(fitted.transition[pair[0]].clone())
                    })
                    .collect()
            })
            .collect();

        Ok(ModelFit {
            fitted: json!({
                "initial": rationals_value(&fitted.initial),
                "transition": rationals_matrix_value(&fitted.transition),
            }),
            predictions,
            evaluation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::answer_file;
    use serde_json::{json, Value};

    fn answer(request: Value) -> Value {
        answer_file(&request)
    }

    /// Worked by hand: states 0,1,2, alpha 0, sequences
    /// `[[0, 1, 0, 2], [1, 2], [2]]`.
    ///
    /// Starts are one each, so `initial` is `1/3, 1/3, 1/3`. Counts are
    /// `0->1, 0->2, 1->0, 1->2`, so rows 0 and 1 are `0, 1/2, 1/2` and
    /// `1/2, 0, 1/2`; state 2 is never left, so its row is uniform.
    /// Two steps from 0: `1/2 * row(1) + 1/2 * row(2)`
    /// `= [1/4 + 1/6, 1/6, 1/4 + 1/6] = [5/12, 1/6, 5/12]`.
    /// Transition guesses (argmax, smallest on a tie): `0->1` guessed 1
    /// (tie 1 vs 2) right, `1->0` guessed 0 (tie 0 vs 2) right, `0->2`
    /// guessed 1 wrong, `1->2` guessed 0 wrong: `n = 4`, accuracy `1/2`.
    #[test]
    fn hand_worked_example_with_ties_and_uniform_row() {
        let got = answer(json!({
            "id": "hand", "model": "markov_chain",
            "params": {"states": 3, "alpha": "0"},
            "data": {"sequences": [[0, 1, 0, 2], [1, 2], [2]]},
            "predict": [
                {"state": 0, "steps": 0},
                {"state": 0, "steps": 1},
                {"state": 0, "steps": 2},
                {"state": 2, "steps": 1}
            ]
        }));
        assert_eq!(got["ok"], true, "{got}");
        assert_eq!(
            got["fitted"]["initial"],
            json!(["1/3", "1/3", "1/3"])
        );
        assert_eq!(
            got["fitted"]["transition"],
            json!([
                ["0", "1/2", "1/2"],
                ["1/2", "0", "1/2"],
                ["1/3", "1/3", "1/3"]
            ])
        );
        assert_eq!(
            got["predictions"],
            json!([
                ["1", "0", "0"],
                ["0", "1/2", "1/2"],
                ["5/12", "1/6", "5/12"],
                ["1/3", "1/3", "1/3"]
            ])
        );
        assert_eq!(got["metrics"]["train"]["n"], 4);
        assert_eq!(got["metrics"]["train"]["accuracy"], "1/2");
        assert_eq!(got["metrics"]["validation"]["n"], 0);
        assert!(got["metrics"]["validation"]["accuracy"].is_null());
        assert!(got["metrics"]["test"]["accuracy"].is_null());
    }

    /// Smoothing: states 2, alpha 1, sequences `[[0, 1], [1]]`.
    /// Row 0: `(0+1, 1+1) / (1 + 1*2) = [1/3, 2/3]`. Row 1 has no exits,
    /// but alpha makes it `(1, 1) / 2 = [1/2, 1/2]`, not the alpha-0
    /// uniform rule (which coincides here). Two steps from 0:
    /// `1/3 * row(0) + 2/3 * row(1) = [4/9, 5/9]`.
    #[test]
    fn alpha_smoothing() {
        let got = answer(json!({
            "id": "alpha", "model": "markov_chain",
            "params": {"states": 2, "alpha": "1"},
            "data": {"sequences": [[0, 1], [1]]},
            "predict": [
                {"state": 1, "steps": 1},
                {"state": 0, "steps": 2}
            ]
        }));
        assert_eq!(got["ok"], true, "{got}");
        assert_eq!(got["fitted"]["initial"], json!(["1/2", "1/2"]));
        assert_eq!(
            got["fitted"]["transition"],
            json!([["1/3", "2/3"], ["1/2", "1/2"]])
        );
        assert_eq!(
            got["predictions"],
            json!([["1/2", "1/2"], ["4/9", "5/9"]])
        );
        // The only transition is 0->1, guessed as argmax of row 0 (1).
        assert_eq!(got["metrics"]["train"]["n"], 1);
        assert_eq!(got["metrics"]["train"]["accuracy"], "1");
    }

    /// A single state is degenerate but well defined, at any step count.
    #[test]
    fn single_state_any_steps() {
        let got = answer(json!({
            "id": "one", "model": "markov_chain",
            "params": {"states": 1, "alpha": "0"},
            "data": {"sequences": [[0, 0, 0]]},
            "predict": [{"state": 0, "steps": 64}]
        }));
        assert_eq!(got["ok"], true, "{got}");
        assert_eq!(got["fitted"]["initial"], json!(["1"]));
        assert_eq!(got["fitted"]["transition"], json!([["1"]]));
        assert_eq!(got["predictions"], json!([["1"]]));
        assert_eq!(got["metrics"]["train"]["accuracy"], "1");
    }

    /// A state that nothing leaves (alpha 0) gets a uniform row, and a
    /// 1-step prediction from it is that uniform row, tied everywhere.
    /// (Metric guesses only ever use rows of states that were left, so
    /// the tie rule for guesses is exercised by the hand example above.)
    #[test]
    fn unseen_state_row_is_uniform() {
        let got = answer(json!({
            "id": "unseen", "model": "markov_chain",
            "params": {"states": 3, "alpha": "0"},
            "data": {"sequences": [[2, 1]]},
            "predict": [{"state": 1, "steps": 1}]
        }));
        assert_eq!(got["ok"], true, "{got}");
        assert_eq!(got["fitted"]["transition"][1], json!(["1/3", "1/3", "1/3"]));
        assert_eq!(got["predictions"], json!([["1/3", "1/3", "1/3"]]));
        assert_eq!(got["metrics"]["train"]["n"], 1);
        assert_eq!(got["metrics"]["train"]["accuracy"], "1");
    }

    #[test]
    fn malformed_requests_are_refused_not_panicked() {
        for (label, request) in [
            (
                "state out of range in data",
                json!({"id": "b1", "model": "markov_chain",
                       "params": {"states": 2, "alpha": "0"},
                       "data": {"sequences": [[0, 2]]}}),
            ),
            (
                "steps above 64",
                json!({"id": "b2", "model": "markov_chain",
                       "params": {"states": 2, "alpha": "0"},
                       "data": {"sequences": [[0, 1]]},
                       "predict": [{"state": 0, "steps": 65}]}),
            ),
            (
                "negative alpha",
                json!({"id": "b3", "model": "markov_chain",
                       "params": {"states": 2, "alpha": "-1"},
                       "data": {"sequences": [[0, 1]]}}),
            ),
            (
                "empty sequence",
                json!({"id": "b4", "model": "markov_chain",
                       "params": {"states": 2, "alpha": "0"},
                       "data": {"sequences": [[]]}}),
            ),
        ] {
            let got = answer(request);
            assert_eq!(got["ok"], false, "{label}: {got}");
            assert_eq!(got["error"], "malformed", "{label}: {got}");
        }
    }
}
