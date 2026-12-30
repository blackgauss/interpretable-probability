//! Exact, deterministic training requests for the classical models.
//!
//! The program and library share [`answer_file`]. Requests contain either one
//! object or an array of objects; answers have the same outer shape. All model
//! arithmetic uses [`Rational`], and the only random operation is the seeded
//! Fisher–Yates shuffle used by [`parse_split`].
//!
//! The small fixture in `fixtures/linear.json` is also a documentation example:
//!
//! ```rust
//! let input: serde_json::Value = serde_json::from_str(include_str!(concat!(
//!     env!("CARGO_MANIFEST_DIR"), "/fixtures/linear.json"
//! ))).unwrap();
//! let answer = iprob_train::answer_file(&input);
//! assert_eq!(answer["fitted"]["intercept"], "2");
//! assert_eq!(answer["fitted"]["coefficients"][0], "3");
//! assert_eq!(answer["predictions"][0], "32");
//! ```

#![forbid(unsafe_code)]

use std::fmt;
use std::str::FromStr;

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Map, Value};

pub use iprob::{rat_int, rat_one, rat_zero, Rational};

mod exact;
pub mod models;

/// A usize as an exact rational.
pub fn rat_usize(value: usize) -> Rational {
    Rational::from_integer(value.into())
}

/// The error categories exposed by the JSON format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The request does not follow the format.
    Malformed(String),
    /// The model has no unique solution.
    Singular(String),
    /// The named model is unknown or still a stub.
    UnsupportedModel(String),
}

impl Error {
    /// Construct a malformed-request error.
    pub fn malformed(note: impl Into<String>) -> Self {
        Self::Malformed(note.into())
    }

    /// Construct a singular-model error.
    pub fn singular(note: impl Into<String>) -> Self {
        Self::Singular(note.into())
    }

    /// Construct an unsupported-model error.
    pub fn unsupported_model(model: impl Into<String>) -> Self {
        Self::UnsupportedModel(model.into())
    }

    /// The JSON `error` value.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Malformed(_) => "malformed",
            Self::Singular(_) => "singular",
            Self::UnsupportedModel(_) => "unsupported_model",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(note) | Self::Singular(note) | Self::UnsupportedModel(note) => {
                formatter.write_str(note)
            }
        }
    }
}

/// The result type used by the training library.
pub type Result<T> = std::result::Result<T, Error>;

/// Typed parameters after the shared JSON checks have run.
#[derive(Debug, Clone)]
pub enum Params {
    /// Linear regression has no parameters.
    Empty,
    /// Ridge regression's candidate penalties.
    Ridge { lambdas: Vec<Rational> },
    /// Naive Bayes' label count, per-column levels, and smoothing.
    NaiveBayes {
        classes: usize,
        levels: Vec<usize>,
        alpha: Rational,
    },
    /// Markov chain's state count and smoothing.
    MarkovChain { states: usize, alpha: Rational },
    /// Regression tree's depth and minimum leaf size.
    DecisionTree { max_depth: usize, min_leaf: usize },
}

/// Validated input data. Markov chains are sequences; all other models use rows.
#[derive(Debug, Clone)]
pub enum Data {
    /// Exact regression rows and targets.
    Rows {
        /// One row per item.
        x: Vec<Vec<Rational>>,
        /// One target per item.
        y: Vec<Rational>,
    },
    /// Integer features and labels for naive Bayes.
    Labels {
        /// One row per item.
        x: Vec<Vec<usize>>,
        /// One label per item.
        y: Vec<usize>,
    },
    /// Nonempty sequences of integer states.
    Sequences(Vec<Vec<usize>>),
}

fn select<T: Clone>(values: &[T], indices: &[usize]) -> Result<Vec<T>> {
    indices
        .iter()
        .map(|&index| {
            values
                .get(index)
                .cloned()
                .ok_or_else(|| Error::malformed("split index is outside the data"))
        })
        .collect()
}

impl Data {
    /// The number of split items (rows or sequences).
    pub fn len(&self) -> usize {
        match self {
            Self::Rows { x, .. } => x.len(),
            Self::Labels { x, .. } => x.len(),
            Self::Sequences(sequences) => sequences.len(),
        }
    }

    /// Whether there are no items.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copy just the requested items, preserving their order.
    pub fn subset(&self, indices: &[usize]) -> Result<Self> {
        match self {
            Self::Rows { x, y } => Ok(Self::Rows {
                x: select(x, indices)?,
                y: select(y, indices)?,
            }),
            Self::Labels { x, y } => Ok(Self::Labels {
                x: select(x, indices)?,
                y: select(y, indices)?,
            }),
            Self::Sequences(sequences) => Ok(Self::Sequences(select(sequences, indices)?)),
        }
    }
}

/// One Markov prediction request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkovPrediction {
    /// Starting state.
    pub state: usize,
    /// Number of transitions, from 0 through 64.
    pub steps: usize,
}

/// Validated prediction requests, with the shape required by each model.
#[derive(Debug, Clone)]
pub enum Predict {
    /// Exact regression rows.
    Rows(Vec<Vec<Rational>>),
    /// Integer naive Bayes rows.
    Labels(Vec<Vec<usize>>),
    /// Markov starting states and step counts.
    Markov(Vec<MarkovPrediction>),
}

/// The metric calculated by the shared dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// Mean squared error.
    Mse,
    /// Classification accuracy.
    Accuracy,
    /// Next-state accuracy for Markov transitions.
    TransitionAccuracy,
}

impl MetricKind {
    fn name(self) -> &'static str {
        match self {
            Self::Mse => "mse",
            Self::Accuracy | Self::TransitionAccuracy => "accuracy",
        }
    }
}

/// A model prediction before it is written as JSON.
#[derive(Debug, Clone)]
pub enum Prediction {
    /// A regression value.
    Number(Rational),
    /// A naive Bayes class and its complete posterior. A Markov chain also uses it for the
    /// most likely next state when it is scored, and then leaves the posterior empty.
    Class {
        /// The selected class, with ties resolved by the model/shared argmax.
        class: usize,
        /// Posterior probabilities in class order.
        posterior: Vec<Rational>,
    },
    /// A distribution over states.
    Distribution(Vec<Rational>),
}

impl Prediction {
    /// Convert a prediction to its JSON representation.
    pub fn to_value(&self) -> Value {
        match self {
            Self::Number(value) => rational_value(value),
            Self::Class { class, posterior } => serde_json::json!({
                "class": class,
                "posterior": rationals_value(posterior),
            }),
            Self::Distribution(distribution) => rationals_value(distribution),
        }
    }
}

/// The three disjoint, sorted index lists produced by the seeded split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    /// Training item indices.
    pub train: Vec<usize>,
    /// Validation item indices.
    pub validation: Vec<usize>,
    /// Test item indices.
    pub test: Vec<usize>,
}

impl Split {
    /// Write the split in the answer format.
    pub fn to_value(&self) -> Value {
        serde_json::json!({
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        })
    }
}

/// The data visible while a model is being fitted.
///
/// `train` always contains only training items. `validation` is `Some` only for
/// ridge, and is empty when the request has no validation items. Test items are
/// never included in this value.
#[derive(Debug, Clone)]
pub struct FitInput {
    /// Training rows or sequences.
    pub train: Data,
    /// Validation rows or sequences for ridge only.
    pub validation: Option<Data>,
}

impl FitInput {
    /// Build the restricted fitting view from the original data and split.
    pub fn new(data: &Data, split: &Split, include_validation: bool) -> Result<Self> {
        Ok(Self {
            train: data.subset(&split.train)?,
            validation: if include_validation {
                Some(data.subset(&split.validation)?)
            } else {
                None
            },
        })
    }
}

/// The model-specific part of a successful answer.
#[derive(Debug, Clone)]
pub struct ModelFit {
    /// Fitted parameters, already shaped as JSON.
    pub fitted: Value,
    /// Predictions for the request's `predict` field.
    pub predictions: Vec<Prediction>,
    /// Predictions used for evaluation, indexed by original input item.
    pub evaluation: Vec<Vec<Prediction>>,
}

/// A completely measured model answer, ready for the shared JSON writer.
#[derive(Debug, Clone)]
pub struct ModelAnswer {
    /// The split used for fitting and measuring.
    pub split: Split,
    /// Fitted parameters.
    pub fitted: Value,
    /// Train/validation/test metrics.
    pub metrics: Value,
    /// Requested predictions.
    pub predictions: Vec<Prediction>,
}

/// Return a required object field, or a malformed error.
pub fn required_field<'a>(input: &'a Value, key: &str) -> Result<&'a Value> {
    input
        .as_object()
        .and_then(|object| object.get(key))
        .ok_or_else(|| Error::malformed(format!("missing or wrongly typed field `{key}`")))
}

fn check_fields(object: &Map<String, Value>, allowed: &[&str]) -> Result<()> {
    if let Some(field) = object
        .keys()
        .find(|field| !allowed.contains(&field.as_str()))
    {
        return Err(Error::malformed(format!("unexpected field `{field}`")));
    }
    Ok(())
}

fn json_integer_text(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Read an exact request number: a rational string or a JSON integer.
///
/// JSON floating-point literals are deliberately rejected rather than rounded.
pub fn parse_rational(value: &Value) -> Result<Rational> {
    match value {
        Value::String(text) => Rational::from_str(text.trim())
            .map_err(|_| Error::malformed(format!("invalid exact number `{text}`"))),
        Value::Number(number) => {
            let text = number.to_string();
            if !json_integer_text(&text) {
                return Err(Error::malformed(
                    "exact request numbers must be strings or JSON integers",
                ));
            }
            Rational::from_str(&text)
                .map_err(|_| Error::malformed(format!("invalid exact number `{text}`")))
        }
        _ => Err(Error::malformed("expected an exact number")),
    }
}

/// Read an unsigned 64-bit JSON integer, such as a split seed.
pub fn parse_u64(value: &Value) -> Result<u64> {
    let Value::Number(number) = value else {
        return Err(Error::malformed("expected an unsigned JSON integer"));
    };
    if !json_integer_text(&number.to_string()) {
        return Err(Error::malformed("expected an unsigned JSON integer"));
    }
    number
        .as_u64()
        .ok_or_else(|| Error::malformed("integer is outside the unsigned 64-bit range"))
}

/// Read a JSON integer that fits in usize.
pub fn parse_usize(value: &Value) -> Result<usize> {
    let integer = parse_u64(value)?;
    usize::try_from(integer)
        .map_err(|_| Error::malformed("integer does not fit in this platform's usize"))
}

/// Convert an exact rational to its JSON string representation.
pub fn rational_value(value: &Rational) -> Value {
    Value::String(value.to_string())
}

/// Convert exact rationals to a JSON array of strings.
pub fn rationals_value(values: &[Rational]) -> Value {
    Value::Array(values.iter().map(rational_value).collect())
}

/// Convert a matrix of exact rationals to a JSON array of string arrays.
pub fn rationals_matrix_value(values: &[Vec<Rational>]) -> Value {
    Value::Array(values.iter().map(|row| rationals_value(row)).collect())
}

/// The first largest entry, resolving ties toward the smallest index.
pub fn argmax(values: &[Rational]) -> Option<usize> {
    let mut best: Option<(usize, &Rational)> = None;
    for (index, value) in values.iter().enumerate() {
        if best.is_none_or(|(_, current)| value > current) {
            best = Some((index, value));
        }
    }
    best.map(|(index, _)| index)
}

fn check_table_size(size: u128) -> Result<()> {
    if size > 1_000_000 {
        Err(Error::malformed(format!(
            "fitted table has {size} numbers, more than 1,000,000"
        )))
    } else {
        Ok(())
    }
}

/// Parse and validate the parameters for one named model.
pub fn parse_params(model: &str, value: &Value) -> Result<Params> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::malformed("`params` must be an object"))?;
    match model {
        "linear_regression" => {
            check_fields(object, &[])?;
            Ok(Params::Empty)
        }
        "ridge" => {
            check_fields(object, &["lambdas"])?;
            let values = required_field(value, "lambdas")?
                .as_array()
                .ok_or_else(|| Error::malformed("`lambdas` must be an array"))?;
            if values.is_empty() {
                return Err(Error::malformed("`lambdas` must not be empty"));
            }
            let lambdas: Vec<Rational> =
                values.iter().map(parse_rational).collect::<Result<_>>()?;
            if lambdas.iter().any(|lambda| *lambda < rat_zero()) {
                return Err(Error::malformed("ridge lambdas must be nonnegative"));
            }
            Ok(Params::Ridge { lambdas })
        }
        "naive_bayes" => {
            check_fields(object, &["classes", "levels", "alpha"])?;
            let classes64 = parse_u64(required_field(value, "classes")?)?;
            if classes64 == 0 {
                return Err(Error::malformed("`classes` must be positive"));
            }
            let level_values = required_field(value, "levels")?
                .as_array()
                .ok_or_else(|| Error::malformed("`levels` must be an array"))?;
            if level_values.is_empty() {
                return Err(Error::malformed("`levels` must not be empty"));
            }
            let mut level64 = Vec::with_capacity(level_values.len());
            let mut level_sum = 0u128;
            for value in level_values {
                let level = parse_u64(value)?;
                if level == 0 {
                    return Err(Error::malformed("every level count must be positive"));
                }
                level_sum = level_sum
                    .checked_add(level as u128)
                    .ok_or_else(|| Error::malformed("level count overflow"))?;
                level64.push(level);
            }
            let table_size = (classes64 as u128)
                .checked_mul(level_sum)
                .ok_or_else(|| Error::malformed("fitted table size overflow"))?;
            check_table_size(table_size)?;
            let classes = usize::try_from(classes64)
                .map_err(|_| Error::malformed("class count does not fit in usize"))?;
            let levels = level64
                .into_iter()
                .map(|level| {
                    usize::try_from(level)
                        .map_err(|_| Error::malformed("level count does not fit in usize"))
                })
                .collect::<Result<Vec<_>>>()?;
            let alpha = parse_rational(required_field(value, "alpha")?)?;
            if alpha <= rat_zero() {
                return Err(Error::malformed("naive Bayes alpha must be positive"));
            }
            Ok(Params::NaiveBayes {
                classes,
                levels,
                alpha,
            })
        }
        "markov_chain" => {
            check_fields(object, &["states", "alpha"])?;
            let states64 = parse_u64(required_field(value, "states")?)?;
            if states64 == 0 {
                return Err(Error::malformed("`states` must be positive"));
            }
            let table_size = (states64 as u128) * (states64 as u128);
            check_table_size(table_size)?;
            let states = usize::try_from(states64)
                .map_err(|_| Error::malformed("state count does not fit in usize"))?;
            let alpha = parse_rational(required_field(value, "alpha")?)?;
            if alpha < rat_zero() {
                return Err(Error::malformed("Markov alpha must be nonnegative"));
            }
            Ok(Params::MarkovChain { states, alpha })
        }
        "decision_tree" => {
            check_fields(object, &["max_depth", "min_leaf"])?;
            let max_depth = parse_usize(required_field(value, "max_depth")?)?;
            let min_leaf = parse_usize(required_field(value, "min_leaf")?)?;
            if min_leaf == 0 {
                return Err(Error::malformed("`min_leaf` must be at least 1"));
            }
            Ok(Params::DecisionTree {
                max_depth,
                min_leaf,
            })
        }
        other => Err(Error::unsupported_model(other)),
    }
}

fn exact_matrix(value: &Value, name: &str) -> Result<Vec<Vec<Rational>>> {
    let rows = value
        .as_array()
        .ok_or_else(|| Error::malformed(format!("`{name}` must be an array")))?;
    if rows.is_empty() {
        return Err(Error::malformed(format!("`{name}` has no items")));
    }
    let mut width = None;
    let mut result = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| Error::malformed(format!("`{name}[{index}]` must be an array")))?;
        if row.is_empty() {
            return Err(Error::malformed("rows must have at least one column"));
        }
        if let Some(expected) = width {
            if row.len() != expected {
                return Err(Error::malformed(format!(
                    "row {} has {} values, expected {expected}",
                    index + 1,
                    row.len()
                )));
            }
        } else {
            width = Some(row.len());
        }
        result.push(row.iter().map(parse_rational).collect::<Result<Vec<_>>>()?);
    }
    Ok(result)
}

fn exact_vector(value: &Value, name: &str) -> Result<Vec<Rational>> {
    let values = value
        .as_array()
        .ok_or_else(|| Error::malformed(format!("`{name}` must be an array")))?;
    values.iter().map(parse_rational).collect()
}

fn label_matrix(value: &Value, levels: &[usize]) -> Result<Vec<Vec<usize>>> {
    let rows = value
        .as_array()
        .ok_or_else(|| Error::malformed("`x` must be an array"))?;
    if rows.is_empty() {
        return Err(Error::malformed("`x` has no items"));
    }
    let mut result = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let row = row
            .as_array()
            .ok_or_else(|| Error::malformed("each `x` row must be an array"))?;
        if row.len() != levels.len() {
            return Err(Error::malformed(format!(
                "row {} has {} values, expected {}",
                index + 1,
                row.len(),
                levels.len()
            )));
        }
        let mut parsed = Vec::with_capacity(row.len());
        for (column, value) in row.iter().enumerate() {
            let level = parse_usize(value)?;
            if level >= levels[column] {
                return Err(Error::malformed(format!(
                    "level {level} is outside column {column}'s range"
                )));
            }
            parsed.push(level);
        }
        result.push(parsed);
    }
    Ok(result)
}

fn label_vector(value: &Value, classes: usize) -> Result<Vec<usize>> {
    let values = value
        .as_array()
        .ok_or_else(|| Error::malformed("`y` must be an array"))?;
    values
        .iter()
        .map(|value| {
            let label = parse_usize(value)?;
            if label >= classes {
                Err(Error::malformed(format!(
                    "label {label} is outside the class range"
                )))
            } else {
                Ok(label)
            }
        })
        .collect()
}

fn sequences(value: &Value, states: usize) -> Result<Vec<Vec<usize>>> {
    let sequences = value
        .as_array()
        .ok_or_else(|| Error::malformed("`sequences` must be an array"))?;
    if sequences.is_empty() {
        return Err(Error::malformed("`sequences` has no items"));
    }
    sequences
        .iter()
        .map(|sequence| {
            let sequence = sequence
                .as_array()
                .ok_or_else(|| Error::malformed("each sequence must be an array"))?;
            if sequence.is_empty() {
                return Err(Error::malformed("sequences must not be empty"));
            }
            sequence
                .iter()
                .map(|value| {
                    let state = parse_usize(value)?;
                    if state >= states {
                        Err(Error::malformed(format!(
                            "state {state} is outside the state range"
                        )))
                    } else {
                        Ok(state)
                    }
                })
                .collect()
        })
        .collect()
}

/// Parse and validate the model-specific `data` object.
pub fn parse_data(model: &str, params: &Params, value: &Value) -> Result<Data> {
    match model {
        "linear_regression" => {
            if !matches!(params, Params::Empty) {
                return Err(Error::malformed("wrong parameters for linear_regression"));
            }
            let x = exact_matrix(required_field(value, "x")?, "x")?;
            let y = exact_vector(required_field(value, "y")?, "y")?;
            if x.len() != y.len() {
                return Err(Error::malformed("`x` and `y` have different lengths"));
            }
            Ok(Data::Rows { x, y })
        }
        "ridge" => {
            if !matches!(params, Params::Ridge { .. }) {
                return Err(Error::malformed("wrong parameters for ridge"));
            }
            let x = exact_matrix(required_field(value, "x")?, "x")?;
            let y = exact_vector(required_field(value, "y")?, "y")?;
            if x.len() != y.len() {
                return Err(Error::malformed("`x` and `y` have different lengths"));
            }
            Ok(Data::Rows { x, y })
        }
        "decision_tree" => {
            if !matches!(params, Params::DecisionTree { .. }) {
                return Err(Error::malformed("wrong parameters for decision_tree"));
            }
            let x = exact_matrix(required_field(value, "x")?, "x")?;
            let y = exact_vector(required_field(value, "y")?, "y")?;
            if x.len() != y.len() {
                return Err(Error::malformed("`x` and `y` have different lengths"));
            }
            Ok(Data::Rows { x, y })
        }
        "naive_bayes" => {
            let Params::NaiveBayes {
                classes, levels, ..
            } = params
            else {
                return Err(Error::malformed("wrong parameters for naive_bayes"));
            };
            let x = label_matrix(required_field(value, "x")?, levels)?;
            let y = label_vector(required_field(value, "y")?, *classes)?;
            if x.len() != y.len() {
                return Err(Error::malformed("`x` and `y` have different lengths"));
            }
            Ok(Data::Labels { x, y })
        }
        "markov_chain" => {
            let Params::MarkovChain { states, .. } = params else {
                return Err(Error::malformed("wrong parameters for markov_chain"));
            };
            Ok(Data::Sequences(sequences(
                required_field(value, "sequences")?,
                *states,
            )?))
        }
        other => Err(Error::unsupported_model(other)),
    }
}

fn exact_predict_rows(value: Option<&Value>, width: usize) -> Result<Vec<Vec<Rational>>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let rows = value
        .as_array()
        .ok_or_else(|| Error::malformed("`predict` must be an array"))?;
    rows.iter()
        .map(|row| {
            let row = row
                .as_array()
                .ok_or_else(|| Error::malformed("each prediction row must be an array"))?;
            if row.len() != width {
                return Err(Error::malformed(format!(
                    "prediction row has {} values, expected {width}",
                    row.len()
                )));
            }
            row.iter().map(parse_rational).collect()
        })
        .collect()
}

fn label_predict_rows(value: Option<&Value>, levels: &[usize]) -> Result<Vec<Vec<usize>>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let rows = value
        .as_array()
        .ok_or_else(|| Error::malformed("`predict` must be an array"))?;
    rows.iter()
        .map(|row| {
            let row = row
                .as_array()
                .ok_or_else(|| Error::malformed("each prediction row must be an array"))?;
            if row.len() != levels.len() {
                return Err(Error::malformed("prediction row has the wrong length"));
            }
            row.iter()
                .enumerate()
                .map(|(column, value)| {
                    let level = parse_usize(value)?;
                    if level >= levels[column] {
                        Err(Error::malformed("prediction level is outside its range"))
                    } else {
                        Ok(level)
                    }
                })
                .collect()
        })
        .collect()
}

fn markov_predict(value: Option<&Value>, states: usize) -> Result<Vec<MarkovPrediction>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let requests = value
        .as_array()
        .ok_or_else(|| Error::malformed("`predict` must be an array"))?;
    requests
        .iter()
        .map(|request| {
            let state = parse_usize(required_field(request, "state")?)?;
            let steps = parse_usize(required_field(request, "steps")?)?;
            if state >= states {
                return Err(Error::malformed(
                    "prediction state is outside the state range",
                ));
            }
            if steps > 64 {
                return Err(Error::malformed("Markov predictions have at most 64 steps"));
            }
            Ok(MarkovPrediction { state, steps })
        })
        .collect()
}

/// Parse and validate the optional `predict` field.
pub fn parse_predict(
    model: &str,
    params: &Params,
    data: &Data,
    value: Option<&Value>,
) -> Result<Predict> {
    match model {
        "linear_regression" | "ridge" | "decision_tree" => {
            let Data::Rows { x, .. } = data else {
                return Err(Error::malformed("row model requires row data"));
            };
            Ok(Predict::Rows(exact_predict_rows(value, x[0].len())?))
        }
        "naive_bayes" => {
            let Params::NaiveBayes { levels, .. } = params else {
                return Err(Error::malformed("wrong parameters for naive_bayes"));
            };
            Ok(Predict::Labels(label_predict_rows(value, levels)?))
        }
        "markov_chain" => {
            let Params::MarkovChain { states, .. } = params else {
                return Err(Error::malformed("wrong parameters for markov_chain"));
            };
            Ok(Predict::Markov(markov_predict(value, *states)?))
        }
        other => Err(Error::unsupported_model(other)),
    }
}

fn floor_count(n: usize, fraction: &Rational) -> Result<usize> {
    let n_exact = Rational::from_str(&n.to_string())
        .map_err(|_| Error::malformed("could not represent the item count"))?;
    let scaled = fraction.clone() * n_exact;
    // Split fractions are nonnegative, so truncation toward zero is floor.
    scaled
        .to_integer()
        .to_string()
        .parse::<usize>()
        .map_err(|_| Error::malformed("split count does not fit in usize"))
}

/// Make the deterministic seeded split for `n` rows or sequences.
///
/// With no split object every item is training data. With a split object the
/// validation and test counts are exact floors of `n * fraction`; the remaining
/// items are training data. An empty training set is malformed.
pub fn parse_split(value: Option<&Value>, n: usize) -> Result<Split> {
    let Some(value) = value else {
        return Ok(Split {
            train: (0..n).collect(),
            validation: Vec::new(),
            test: Vec::new(),
        });
    };
    if n == 0 {
        return Err(Error::malformed("no items to split"));
    }
    let object = value
        .as_object()
        .ok_or_else(|| Error::malformed("`split` must be an object"))?;
    check_fields(object, &["seed", "validation", "test"])?;
    let seed = parse_u64(required_field(value, "seed")?)?;
    let validation = parse_rational(required_field(value, "validation")?)?;
    let test = parse_rational(required_field(value, "test")?)?;
    if validation < rat_zero() || test < rat_zero() {
        return Err(Error::malformed("split fractions must be nonnegative"));
    }
    let validation_count = floor_count(n, &validation)?;
    let test_count = floor_count(n, &test)?;
    let held_out = validation_count
        .checked_add(test_count)
        .ok_or_else(|| Error::malformed("split counts overflow"))?;
    if held_out >= n {
        return Err(Error::malformed("the training set is empty"));
    }

    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    order.shuffle(&mut rng);
    let mut validation_indices = order[..validation_count].to_vec();
    let mut test_indices = order[validation_count..held_out].to_vec();
    let mut train = order[held_out..].to_vec();
    validation_indices.sort_unstable();
    test_indices.sort_unstable();
    train.sort_unstable();
    Ok(Split {
        train,
        validation: validation_indices,
        test: test_indices,
    })
}

/// Mean squared error, or `None` for an empty or mismatched input.
pub fn mse(predicted: &[Rational], actual: &[Rational]) -> Option<Rational> {
    if predicted.is_empty() || predicted.len() != actual.len() {
        return None;
    }
    let one_by_one = || {
        let mut total = rat_zero();
        for (prediction, actual) in predicted.iter().zip(actual) {
            let residual = prediction - actual;
            total += residual.clone() * residual;
        }
        total
    };
    let total = exact::squared_differences(predicted, actual).unwrap_or_else(one_by_one);
    Some(total / rat_usize(predicted.len()))
}

/// Fraction of equal predictions, or `None` for an empty or mismatched input.
pub fn accuracy(predicted: &[usize], actual: &[usize]) -> Option<Rational> {
    if predicted.is_empty() || predicted.len() != actual.len() {
        return None;
    }
    let correct = predicted
        .iter()
        .zip(actual)
        .filter(|(prediction, actual)| prediction == actual)
        .count();
    Some(rat_usize(correct) / rat_usize(predicted.len()))
}

fn regression_metric(
    y: &[Rational],
    indices: &[usize],
    evaluation: &[Vec<Prediction>],
) -> Result<(usize, Option<Rational>)> {
    if indices.is_empty() {
        return Ok((0, None));
    }
    let mut predicted = Vec::with_capacity(indices.len());
    let mut actual = Vec::with_capacity(indices.len());
    for &index in indices {
        let predictions = evaluation
            .get(index)
            .ok_or_else(|| Error::malformed("model returned too few evaluation rows"))?;
        if predictions.len() != 1 {
            return Err(Error::malformed(
                "regression evaluation needs one prediction per row",
            ));
        }
        let Prediction::Number(prediction) = &predictions[0] else {
            return Err(Error::malformed(
                "regression evaluation returned a non-number",
            ));
        };
        predicted.push(prediction.clone());
        actual.push(y[index].clone());
    }
    Ok((indices.len(), mse(&predicted, &actual)))
}

fn classification_metric(
    y: &[usize],
    indices: &[usize],
    evaluation: &[Vec<Prediction>],
) -> Result<(usize, Option<Rational>)> {
    if indices.is_empty() {
        return Ok((0, None));
    }
    let mut predicted = Vec::with_capacity(indices.len());
    let mut actual = Vec::with_capacity(indices.len());
    for &index in indices {
        let predictions = evaluation
            .get(index)
            .ok_or_else(|| Error::malformed("model returned too few evaluation rows"))?;
        if predictions.len() != 1 {
            return Err(Error::malformed(
                "classification evaluation needs one prediction per row",
            ));
        }
        let Prediction::Class { class, .. } = predictions[0] else {
            return Err(Error::malformed(
                "classification evaluation returned the wrong shape",
            ));
        };
        predicted.push(class);
        actual.push(y[index]);
    }
    Ok((indices.len(), accuracy(&predicted, &actual)))
}

fn transition_metric(
    sequences: &[Vec<usize>],
    indices: &[usize],
    evaluation: &[Vec<Prediction>],
) -> Result<(usize, Option<Rational>)> {
    let mut predicted = Vec::new();
    let mut actual = Vec::new();
    for &index in indices {
        let sequence = &sequences[index];
        let predictions = evaluation
            .get(index)
            .ok_or_else(|| Error::malformed("model returned too few evaluation sequences"))?;
        if predictions.len() + 1 != sequence.len() {
            return Err(Error::malformed(
                "Markov evaluation needs one prediction per transition",
            ));
        }
        for (position, prediction) in predictions.iter().enumerate() {
            let guess = match prediction {
                Prediction::Class { class, .. } => *class,
                Prediction::Distribution(distribution) => argmax(distribution)
                    .ok_or_else(|| Error::malformed("Markov distribution is empty"))?,
                Prediction::Number(_) => {
                    return Err(Error::malformed(
                        "Markov evaluation returned the wrong shape",
                    ))
                }
            };
            predicted.push(guess);
            actual.push(sequence[position + 1]);
        }
    }
    let n = predicted.len();
    Ok((n, accuracy(&predicted, &actual)))
}

/// Compute all three metrics without giving models access to held-out fitting data.
pub fn measure(
    data: &Data,
    split: &Split,
    evaluation: &[Vec<Prediction>],
    kind: MetricKind,
) -> Result<Value> {
    if evaluation.len() != data.len() {
        return Err(Error::malformed(
            "model returned the wrong number of evaluation items",
        ));
    }
    let parts = [
        ("train", &split.train),
        ("validation", &split.validation),
        ("test", &split.test),
    ];
    let mut output = Map::new();
    for (name, indices) in parts {
        let (n, value) = match kind {
            MetricKind::Mse => {
                let Data::Rows { y, .. } = data else {
                    return Err(Error::malformed("MSE requires row data"));
                };
                regression_metric(y, indices, evaluation)?
            }
            MetricKind::Accuracy => {
                let Data::Labels { y, .. } = data else {
                    return Err(Error::malformed("accuracy requires label data"));
                };
                classification_metric(y, indices, evaluation)?
            }
            MetricKind::TransitionAccuracy => {
                let Data::Sequences(sequences) = data else {
                    return Err(Error::malformed("transition accuracy requires sequences"));
                };
                transition_metric(sequences, indices, evaluation)?
            }
        };
        let mut metric = Map::new();
        metric.insert("n".to_string(), Value::from(n));
        metric.insert(
            kind.name().to_string(),
            value
                .map(|value| rational_value(&value))
                .unwrap_or(Value::Null),
        );
        output.insert(name.to_string(), Value::Object(metric));
    }
    Ok(Value::Object(output))
}

fn error_answer(id: &str, model: &str, error: Error) -> Value {
    serde_json::json!({
        "id": id,
        "model": model,
        "ok": false,
        "error": error.kind(),
        "note": error.to_string(),
    })
}

fn validate_envelope(input: &Value) -> Result<()> {
    if !input.is_object() {
        return Err(Error::malformed("each request must be an object"));
    }
    match input.get("id") {
        Some(Value::String(_)) => {}
        _ => return Err(Error::malformed("`id` must be a string")),
    }
    match input.get("model") {
        Some(Value::String(_)) => Ok(()),
        _ => Err(Error::malformed("`model` must be a string")),
    }
}

/// Answer one request object without panicking on malformed input.
pub fn answer_request(input: &Value) -> Value {
    let id = input
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let model = input
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let result = validate_envelope(input).and_then(|()| models::answer(input));
    match result {
        Ok(answer) => {
            let ModelAnswer {
                split,
                fitted,
                metrics,
                predictions,
            } = answer;
            let predictions: Vec<Value> = predictions.iter().map(Prediction::to_value).collect();
            serde_json::json!({
                "id": id,
                "model": model,
                "ok": true,
                "split": split.to_value(),
                "fitted": fitted,
                "metrics": metrics,
                "predictions": predictions,
            })
        }
        Err(error) => error_answer(&id, &model, error),
    }
}

/// Answer a file containing one request object or an array of request objects.
pub fn answer_file(input: &Value) -> Value {
    match input {
        Value::Array(requests) => Value::Array(requests.iter().map(answer_request).collect()),
        Value::Object(_) => answer_request(input),
        other => error_answer(
            "",
            "",
            Error::malformed(format!(
                "the file is not a request object or array: {other}"
            )),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_exact_numbers_without_rounding() {
        assert_eq!(
            parse_rational(&json!("-7/4")).unwrap(),
            rat_int(-7) / rat_int(4)
        );
        assert_eq!(parse_rational(&json!(12)).unwrap(), rat_int(12));
        assert!(parse_rational(&json!("1/0")).is_err());
        assert!(parse_rational(&json!(0.1)).is_err());
        assert!(parse_usize(&json!(-1)).is_err());
    }

    #[test]
    fn split_is_seeded_sorted_and_complete() {
        let request = json!({"seed": 7, "validation": "1/5", "test": "1/4"});
        let split = parse_split(Some(&request), 20).unwrap();
        assert_eq!(split.validation.len(), 4);
        assert_eq!(split.test.len(), 5);
        assert_eq!(split.train.len(), 11);
        let mut all: Vec<usize> = split
            .train
            .iter()
            .chain(&split.validation)
            .chain(&split.test)
            .copied()
            .collect();
        all.sort_unstable();
        assert_eq!(all, (0..20).collect::<Vec<_>>());
        for part in [&split.train, &split.validation, &split.test] {
            assert!(part.windows(2).all(|pair| pair[0] < pair[1]));
        }
        let other = parse_split(
            Some(&json!({"seed": 8, "validation": "1/5", "test": "1/4"})),
            20,
        )
        .unwrap();
        assert_ne!(split.test, other.test);
        assert!(parse_split(
            Some(&json!({"seed": 1, "validation": "1/2", "test": "1/2"})),
            4
        )
        .is_err());
        assert!(parse_split(
            Some(&json!({"seed": 1, "validation": "-1/5", "test": "1/5"})),
            20
        )
        .is_err());
    }

    #[test]
    fn fixture_has_the_known_linear_fit() {
        let input: Value = serde_json::from_str(include_str!("../fixtures/linear.json")).unwrap();
        let answer = answer_file(&input);
        assert_eq!(answer["ok"], true);
        assert_eq!(answer["fitted"]["intercept"], "2");
        assert_eq!(answer["fitted"]["coefficients"][0], "3");
        assert_eq!(answer["predictions"][0], "32");
        assert_eq!(answer["metrics"]["train"]["n"], 3);
        assert_eq!(answer["metrics"]["train"]["mse"], "0");
        assert!(answer["metrics"]["validation"]["mse"].is_null());
        assert!(answer["metrics"]["test"]["mse"].is_null());
    }

    #[test]
    fn mse_and_accuracy_are_exact_and_empty_is_null() {
        let predicted = vec![rat_int(1), rat_int(3)];
        let actual = vec![rat_int(0), rat_int(1)];
        assert_eq!(mse(&predicted, &actual), Some(rat_int(5) / rat_int(2)));
        assert_eq!(
            accuracy(&[0, 1, 1], &[0, 0, 1]),
            Some(rat_int(2) / rat_int(3))
        );
        assert_eq!(mse(&[], &[]), None);
        assert_eq!(accuracy(&[], &[]), None);
    }
}
