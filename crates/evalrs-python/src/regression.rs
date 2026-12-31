use evalrs_core::regression::{RegressionAccumulator, RegressionPlan};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::float_input;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RegressionEvaluator>()?;
    module.add_function(wrap_pyfunction!(evaluate_regression, module)?)?;
    Ok(())
}

/// Stream and merge single-output regression scores.
///
/// Metrics are mae, mse, rmse, r2, explained_variance, mean_error, max_error,
/// mape, and pearson. The signed error is prediction minus reference.
/// Set extended=True to retain all nine statistics with a legacy metric list.
#[pyclass(module = "evalrs._native")]
struct RegressionEvaluator {
    plan: RegressionPlan,
    stats: RegressionAccumulator,
}

#[pymethods]
impl RegressionEvaluator {
    #[new]
    #[pyo3(signature = (metrics, *, extended=false))]
    fn new(metrics: Vec<String>, extended: bool) -> PyResult<Self> {
        let plan = plan(&metrics)?;
        let stats = RegressionAccumulator::new(&plan, extended);
        Ok(Self { plan, stats })
    }

    /// Add paired values and optional nonnegative sample weights.
    ///
    /// Arrays must have native-endian float32 or float64 dtype. Callers must
    /// prevent concurrent mutation of the inputs or their aliases during the
    /// call. An invalid batch leaves the accumulated state intact.
    #[pyo3(signature = (predictions, references, *, sample_weight=None))]
    fn update(
        &mut self,
        predictions: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
        sample_weight: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if let Some(weights) = sample_weight {
            return float_input::with_weighted_vectors(
                predictions,
                references,
                weights,
                |predictions, references, weights| {
                    self.stats.update(predictions, references, Some(weights))
                },
            );
        }
        float_input::with_vectors(predictions, references, |predictions, references| {
            self.stats.update(predictions, references, None)
        })
    }

    /// Return the current scores in metric request order.
    ///
    /// Empty states yield NaN scores. Computing leaves the state reusable.
    fn compute<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let scores = self
            .stats
            .compute(&self.plan)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        score_dict(py, scores)
    }

    /// Add another regression evaluator's observations to this evaluator.
    ///
    /// The receiver keeps its metric plan. The source remains reusable.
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

/// Compute single-output regression scores in metric request order.
///
/// Pass equally long lists, tuples, or 1-D arrays of native-endian float32 or
/// float64. Values must be finite. Callers must prevent concurrent mutation of
/// any input or alias during the call. Optional sample weights use the same
/// representations, must be nonnegative and may be zero.
#[pyfunction(signature = (predictions, references, metrics, *, sample_weight=None))]
fn evaluate_regression<'py>(
    py: Python<'py>,
    predictions: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    sample_weight: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan(&metrics)?;
    if let Some(weights) = sample_weight {
        let scores = float_input::with_weighted_vectors(
            predictions,
            references,
            weights,
            |predictions, references, weights| {
                plan.evaluate_weighted(predictions, references, weights)
            },
        )?;
        return score_dict(py, scores);
    }
    let scores = float_input::with_vectors(predictions, references, |predictions, references| {
        plan.evaluate(predictions, references)
    })?;
    score_dict(py, scores)
}

fn plan(metrics: &[String]) -> PyResult<RegressionPlan> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    RegressionPlan::new(&names).map_err(|error| PyValueError::new_err(error.to_string()))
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
