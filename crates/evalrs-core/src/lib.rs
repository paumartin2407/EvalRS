//! Rust core for EvalRS, independent of the Python bindings.

pub mod binary_ranking;
pub mod classification;
pub mod classification_stats;
pub mod float_input;
pub mod multilabel;
pub mod probability;
pub mod regression;

mod parallel;

/// Version of the Rust engine linked into the caller.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
