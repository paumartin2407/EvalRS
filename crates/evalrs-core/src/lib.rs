//! Rust core for EvalRS, independent of the Python bindings.

pub mod classification;
pub mod classification_stats;
pub mod multilabel;

mod parallel;

/// Version of the Rust engine linked into the caller.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
