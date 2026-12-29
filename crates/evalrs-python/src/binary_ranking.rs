use evalrs_core::binary_ranking::{BinaryRankingPlan, BinaryRankingStats};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::float_input;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BinaryRankingEvaluator>()?;
    module.add_function(wrap_pyfunction!(evaluate_binary_scores, module)?)?;
    Ok(())
}

/// Retain and merge paired binary scores for exact global ranking.
///
/// Metrics are roc_auc and average_precision. The positive class is 1.
#[pyclass(module = "evalrs._native")]
struct BinaryRankingEvaluator {
    plan: BinaryRankingPlan,
    stats: BinaryRankingStats,
}

#[pymethods]
impl BinaryRankingEvaluator {
    #[new]
    fn new(metrics: Vec<String>) -> PyResult<Self> {
        Ok(Self {
            plan: plan(&metrics)?,
            stats: BinaryRankingStats::default(),
        })
    }

    /// Add paired finite scores and binary labels from 1-D arrays, lists, or tuples.
    ///
    /// An invalid batch leaves the accumulated observations intact.
    fn update(&mut self, scores: &Bound<'_, PyAny>, references: &Bound<'_, PyAny>) -> PyResult<()> {
        float_input::with_scores_and_labels(scores, references, |scores, references| {
            self.stats.update(scores, references)
        })
    }

    /// Return scores in metric request order using a sorted copy of the retained pairs.
    ///
    /// An empty state yields NaN for both metrics. A single-class state yields NaN
    /// for ROC AUC, and average precision equals the positive class fraction.
    fn compute<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let scores = self
            .plan
            .compute(&self.stats)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        score_dict(py, scores)
    }

    /// Add another evaluator's observations for global ranking.
    ///
    /// The receiver keeps its metric plan. The source remains available.
    fn merge(slf: &Bound<'_, Self>, other: &Bound<'_, Self>) -> PyResult<()> {
        if slf.is(other) {
            return Err(PyValueError::new_err(
                "cannot merge an evaluator into itself",
            ));
        }
        let source = other.try_borrow()?;
        let mut receiver = slf.try_borrow_mut()?;
        receiver
            .stats
            .merge(&source.stats)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

/// Compute exact ROC AUC and average precision from finite binary prediction scores.
///
/// Pass equally long lists, tuples, or 1-D NumPy arrays. Use native-endian
/// float32 or float64 scores and signed int32 or int64 array labels. The
/// positive class is 1. Equal scores, including signed zeros, share a threshold.
#[pyfunction]
fn evaluate_binary_scores<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan(&metrics)?;
    let scores = float_input::with_scores_and_labels(scores, references, |scores, references| {
        plan.evaluate(scores, references)
    })?;
    score_dict(py, scores)
}

fn plan(metrics: &[String]) -> PyResult<BinaryRankingPlan> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    BinaryRankingPlan::new(&names).map_err(|error| PyValueError::new_err(error.to_string()))
}

fn score_dict<'py>(
    py: Python<'py>,
    scores: Vec<(&'static str, f64)>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for (name, value) in scores {
        result.set_item(name, value)?;
    }
    Ok(result)
}
