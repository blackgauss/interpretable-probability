//! Model dispatch and the interface shared by all five training models.
//!
//! A model implements [`Model`]. `fit` receives [`FitInput`], which contains
//! only training data and, for ridge alone, validation data. `predict` then
//! receives the fitted value and the original data to produce both requested
//! predictions and the per-item evaluations used by the shared metric code.
//!
//! ```ignore
//! impl Model for MyModel {
//!     const NAME: &'static str = "my_model";
//!     const METRIC: MetricKind = MetricKind::Mse;
//!     type Fitted = MyParameters;
//!
//!     fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted> {
//!         // Fit on input.train only; ridge may also inspect input.validation.
//!         todo!()
//!     }
//!
//!     fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict)
//!         -> Result<ModelFit>
//!     {
//!         // Return fitted JSON, requested predictions, and evaluations.
//!         todo!()
//!     }
//! }
//! ```

use serde_json::Value;

use crate::{
    parse_data, parse_params, parse_predict, parse_split, Data, Error, FitInput, MetricKind,
    ModelAnswer, ModelFit, Params, Predict, Result,
};

pub mod decision_tree;
pub mod linear_regression;
pub mod markov_chain;
pub mod naive_bayes;
pub mod ridge;

/// Every model named by the JSON format, in documented order.
pub const MODELS: [&str; 5] = [
    "linear_regression",
    "ridge",
    "naive_bayes",
    "markov_chain",
    "decision_tree",
];

/// The interface implemented by each model file.
///
/// The `evaluation` in the returned [`ModelFit`] is indexed like the original
/// input: one prediction per row for regression and naive Bayes, and one
/// prediction per transition for a Markov chain. Thus the shared code can measure
/// all three parts without giving a model access to validation or test while
/// fitting.
pub trait Model {
    /// The JSON model name.
    const NAME: &'static str;
    /// The metric computed by the shared dispatcher.
    const METRIC: MetricKind;
    /// The model's own fitted representation.
    type Fitted;

    /// Fit using only [`FitInput`]. Models do not read requests, split data, or
    /// calculate metrics here.
    fn fit(params: &Params, input: &FitInput) -> Result<Self::Fitted>;

    /// Predict requested rows and all rows needed for evaluation after fitting.
    fn predict(fitted: &Self::Fitted, data: &Data, predict: &Predict) -> Result<ModelFit>;
}

/// Dispatch one request to the model named by its `model` field.
pub fn answer(input: &Value) -> Result<ModelAnswer> {
    let model = input
        .get("model")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::malformed("`model` must be a string"))?;
    match model {
        "linear_regression" => run_model::<linear_regression::LinearRegression>(input),
        "ridge" => run_model::<ridge::Ridge>(input),
        "naive_bayes" => run_model::<naive_bayes::NaiveBayes>(input),
        "markov_chain" => run_model::<markov_chain::MarkovChain>(input),
        "decision_tree" => run_model::<decision_tree::DecisionTree>(input),
        other => Err(Error::unsupported_model(other)),
    }
}

fn run_model<M: Model>(input: &Value) -> Result<ModelAnswer> {
    let params = parse_params(M::NAME, crate::required_field(input, "params")?)?;
    let data = parse_data(M::NAME, &params, crate::required_field(input, "data")?)?;
    let predict = parse_predict(M::NAME, &params, &data, input.get("predict"))?;
    let split = parse_split(input.get("split"), data.len())?;
    let fit_input = FitInput::new(&data, &split, M::NAME == "ridge")?;
    let fitted = M::fit(&params, &fit_input)?;
    let fit = M::predict(&fitted, &data, &predict)?;
    let metrics = crate::measure(&data, &split, &fit.evaluation, M::METRIC)?;
    Ok(ModelAnswer {
        split,
        fitted: fit.fitted,
        metrics,
        predictions: fit.predictions,
    })
}
