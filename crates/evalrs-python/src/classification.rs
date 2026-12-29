use evalrs_core::classification::ClassificationPlan;
use evalrs_core::classification_stats::{ClassificationStats, ClassificationStatsError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::numpy_classification;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Evaluator>()?;
    module.add_function(wrap_pyfunction!(evaluate, module)?)?;
    Ok(())
}

/// Stream single-label multiclass scores for a fixed label space.
///
/// Pass an ordered collection of metric names and a positive `num_classes`.
/// Each sample has one integer class ID in the range from zero (inclusive)
/// to `num_classes` (exclusive).
///
/// Example
/// -------
/// >>> evaluator = Evaluator(metrics=["accuracy"], num_classes=2)
/// >>> evaluator.update(predictions=[0, 1], references=[0, 0])
/// >>> evaluator.compute()
/// {'accuracy': 0.5}
#[pyclass(module = "evalrs._native")]
struct Evaluator {
    plan: ClassificationPlan,
    stats: ClassificationStats,
}

#[pymethods]
impl Evaluator {
    #[new]
    #[pyo3(signature = (metrics, *, num_classes))]
    fn new(metrics: Vec<String>, num_classes: usize) -> PyResult<Self> {
        let plan = plan(&metrics)?;
        let stats = ClassificationStats::new(num_classes)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self { plan, stats })
    }

    /// Add paired predictions and references from equally long inputs.
    ///
    /// Each input may be a list, tuple, or 1-D NumPy array of native-endian
    /// signed int32 or int64. Callers must prevent concurrent mutation of
    /// either array through any alias, including native writers.
    /// An invalid batch leaves the accumulated state intact.
    fn update(
        &mut self,
        predictions: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        numpy_classification::with_labels(predictions, references, |predictions, references| {
            self.stats.update_labels(predictions, references)
        })
    }

    /// Return the current scores in metric request order.
    ///
    /// Computing scores leaves the evaluator available for further updates.
    fn compute<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        score_dict(py, self.plan.compute(&self.stats))
    }

    /// Add another evaluator's observations using this evaluator's metric plan.
    ///
    /// Both evaluators must use the same label space. The source remains reusable.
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

/// Compute single-label multiclass scores for one batch in metric request order.
///
/// Predictions and references are equally long lists, tuples, or 1-D NumPy
/// arrays of native-endian signed int32 or int64. Class IDs range from zero
/// (inclusive) to `num_classes` (exclusive). Callers must prevent concurrent
/// mutation of either array through any alias, including native writers.
///
/// Example
/// -------
/// >>> evaluate(predictions=[0, 1], references=[0, 0], metrics=["accuracy"], num_classes=2)
/// {'accuracy': 0.5}
#[pyfunction]
#[pyo3(signature = (predictions, references, metrics, *, num_classes))]
fn evaluate<'py>(
    py: Python<'py>,
    predictions: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let plan = plan(&metrics)?;
    if num_classes == 0 {
        return Err(PyValueError::new_err(
            ClassificationStatsError::ZeroClasses.to_string(),
        ));
    }
    let scores =
        numpy_classification::with_labels(predictions, references, |predictions, references| {
            plan.evaluate_labels(num_classes, predictions, references)
        })?;
    score_dict(py, scores)
}

fn plan(metrics: &[String]) -> PyResult<ClassificationPlan> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    ClassificationPlan::new(&names).map_err(|error| PyValueError::new_err(error.to_string()))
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
