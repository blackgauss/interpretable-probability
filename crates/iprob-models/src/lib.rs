//! Experimental, ordered finite interfaces for composing frozen iprob mechanisms.
pub mod adapters;
pub mod learning;
mod model;
mod query;
pub use iprob_compiler::{Budget, Res};
pub use model::Model;
pub use query::{Compiled, Mechanism, Query};

/// Shared symbolic wiring for finite, Gaussian and mixed mechanisms.
pub use iprob_compiler::category;
mod bridge;
