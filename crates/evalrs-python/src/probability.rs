use evalrs_core::probability::{ProbabilityPlan, ProbabilityStats};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::float_input;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ProbabilityEvaluator>()?;
    module.add_function(wrap_pyfunction!(evaluate_probabilities, module)?)?;
    Ok(())
}

/// Stream and merge categorical probability scores for a fixed class space.
///
/// Metrics are log_loss, brier_score, top_k_accuracy_<k>, and ece. The
/// calibration_bins setting controls the number of fixed-width ECE bins.
/// The normalization_atol setting is the absolute tolerance on each row's
/// probability mass. It applies to every input representation.
#[pyclass(module = "evalrs._native")]
struct ProbabilityEvaluator {
    stats: ProbabilityStats,
}

#[pymethods]
impl ProbabilityEvaluator {
    #[new]
    #[pyo3(signature = (metrics, *, num_classes, calibration_bins=15, normalization_atol=9.5367431640625e-7))]
    fn new(
        metrics: Vec<String>,
        num_classes: usize,
        calibration_bins: usize,
        normalization_atol: f64,
    ) -> PyResult<Self> {
        let stats = plan(&metrics, num_classes, calibration_bins, normalization_atol)?
            .new_stats()
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { stats })
    }

    /// Add probability rows and their paired reference class IDs.
    ///
    /// Pass nested lists or tuples, or a 2-D native-endian float32 or float64
    /// array. References may be integer lists, tuples, or 1-D native-endian
    /// int32 or int64 arrays. Callers must prevent concurrent input mutation
    /// through any alias. An invalid batch leaves the accumulated state intact.
    fn update(
        &mut self,
        probabilities: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        float_input::with_probabilities(
            probabilities,
            references,
            self.stats.num_classes(),
            |probabilities, references| self.stats.update(probabilities, references),
        )
    }

    /// Return the current scores in metric request order.
    ///
    /// Empty states yield NaN scores. Computing leaves the state reusable.
    fn compute<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        score_dict(py, self.stats.compute())
    }

    /// Add a compatible evaluator's observations.
    ///
    /// Both evaluators must use the same class count, metric set, and
    /// normalization_atol. The number of bins must also match if ECE is
    /// requested. The source remains reusable.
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

/// Compute categorical probability scores in metric request order.
///
/// Pass one probability row per reference class ID. Rows have num_classes
/// columns in class ID order and contain probabilities in [0, 1] that sum to
/// one within the absolute tolerance normalization_atol, which must be
/// finite and in [0, 1). Accepted rows are scored as supplied. NumPy inputs
/// require standard GIL-enabled CPython. Callers must prevent concurrent
/// array mutation.
#[pyfunction]
#[pyo3(signature = (probabilities, references, metrics, *, num_classes, calibration_bins=15, normalization_atol=9.5367431640625e-7))]
fn evaluate_probabilities<'py>(
    py: Python<'py>,
    probabilities: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
    calibration_bins: usize,
    normalization_atol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan(&metrics, num_classes, calibration_bins, normalization_atol)?;
    let scores = float_input::with_probabilities(
        probabilities,
        references,
        num_classes,
        |probabilities, references| plan.evaluate(probabilities, references),
    )?;
    score_dict(py, scores)
}

fn plan(
    metrics: &[String],
    num_classes: usize,
    calibration_bins: usize,
    normalization_atol: f64,
) -> PyResult<ProbabilityPlan> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    ProbabilityPlan::new_with_normalization_atol(
        &names,
        num_classes,
        calibration_bins,
        normalization_atol,
    )
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

fn score_dict<'py>(py: Python<'py>, scores: Vec<(String, f64)>) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for (name, value) in scores {
        result.set_item(name, value)?;
    }
    Ok(result)
}
