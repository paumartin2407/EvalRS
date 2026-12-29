use evalrs_core::multilabel::{MultilabelError, MultilabelPlan, MultilabelStats};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{numpy_input, sequence};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(evaluate_multilabel_sparse, module)?)?;
    module.add_class::<MultilabelEvaluator>()?;
    module.add_function(wrap_pyfunction!(evaluate_multilabel, module)?)?;
    Ok(())
}

/// Accumulate sparse multilabel rows and compute metrics in request order.
///
/// Each row is a list or tuple of distinct integer class IDs in
/// `0..num_classes`. Empty rows represent empty sets.
#[pyclass(module = "evalrs._native")]
struct MultilabelEvaluator {
    stats: MultilabelStats,
    plan: MultilabelPlan,
}

#[pymethods]
impl MultilabelEvaluator {
    #[new]
    #[pyo3(signature = (metrics, *, num_classes))]
    fn new(metrics: Vec<String>, num_classes: usize) -> PyResult<Self> {
        let names: Vec<_> = metrics.iter().map(String::as_str).collect();
        Ok(Self {
            plan: MultilabelPlan::new(&names).map_err(value_error)?,
            stats: MultilabelStats::new(num_classes).map_err(value_error)?,
        })
    }

    /// Add paired prediction and reference rows. An invalid batch leaves the state intact.
    fn update(
        &mut self,
        predictions: &Bound<'_, PyAny>,
        references: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let predictions = sequence::map_items(predictions, |row| sequence::labels(&row))?;
        let references = sequence::map_items(references, |row| sequence::labels(&row))?;
        self.stats
            .update(&predictions, &references)
            .map_err(value_error)
    }

    /// Add paired flattened rows using separate class indices and row offsets.
    ///
    /// Each input may be a list, tuple, or 1-D NumPy array of native-endian
    /// signed int32 or int64. Offsets start at zero, end at the indices length,
    /// and never decrease. Two equal consecutive offsets represent an empty row.
    /// Callers must prevent concurrent mutation of the arrays during the call.
    /// An invalid batch leaves the state intact.
    fn update_sparse(
        &mut self,
        prediction_indices: &Bound<'_, PyAny>,
        prediction_offsets: &Bound<'_, PyAny>,
        reference_indices: &Bound<'_, PyAny>,
        reference_offsets: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.stats
            .update_sparse(
                &numpy_input::owned_indices(prediction_indices, "prediction_indices")?,
                &numpy_input::owned_indices(prediction_offsets, "prediction_offsets")?,
                &numpy_input::owned_indices(reference_indices, "reference_indices")?,
                &numpy_input::owned_indices(reference_offsets, "reference_offsets")?,
            )
            .map_err(value_error)
    }

    /// Return the current scores in metric request order.
    fn compute<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let scores = PyDict::new(py);
        for (name, value) in self.plan.compute(&self.stats) {
            scores.set_item(name, value)?;
        }
        Ok(scores)
    }

    /// Add the counts from a distinct evaluator with the same class space.
    ///
    /// The receiving evaluator keeps its metric plan. The source remains available
    /// for further updates and merges.
    fn merge(slf: &Bound<'_, Self>, other: &Bound<'_, Self>) -> PyResult<()> {
        if slf.is(other) {
            return Err(PyValueError::new_err(
                "cannot merge a multilabel evaluator into itself",
            ));
        }
        let other = other.try_borrow()?;
        slf.try_borrow_mut()?
            .stats
            .merge(&other.stats)
            .map_err(value_error)
    }
}

/// Evaluate paired sparse multilabel rows and return scores in request order.
///
/// Predictions and references are lists or tuples of rows, each containing
/// distinct integer class IDs. For example:
///
///     evaluate_multilabel(
///         predictions=[[0, 2], []],
///         references=[[0], []],
///         metrics=["subset_accuracy", "f1_micro"],
///         num_classes=3,
///     )
#[pyfunction(signature = (predictions, references, metrics, *, num_classes))]
fn evaluate_multilabel<'py>(
    py: Python<'py>,
    predictions: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut evaluator = MultilabelEvaluator::new(metrics, num_classes)?;
    evaluator.update(predictions, references)?;
    evaluator.compute(py)
}

/// Compute sparse multilabel scores from class indices and row offsets.
///
/// Each input may be a list, tuple, or 1-D NumPy array of native-endian
/// signed int32 or int64. Offsets start at zero, never decrease, and end at
/// the length of their indices. Callers must prevent concurrent mutation
/// of the arrays during the call. For example:
///
///     evaluate_multilabel_sparse(
///         prediction_indices=[0, 2],
///         prediction_offsets=[0, 2, 2],
///         reference_indices=[0],
///         reference_offsets=[0, 1, 1],
///         metrics=["subset_accuracy", "f1_micro"],
///         num_classes=3,
///     )
#[pyfunction(signature = (prediction_indices, prediction_offsets, reference_indices, reference_offsets, metrics, *, num_classes))]
fn evaluate_multilabel_sparse<'py>(
    py: Python<'py>,
    prediction_indices: &Bound<'py, PyAny>,
    prediction_offsets: &Bound<'py, PyAny>,
    reference_indices: &Bound<'py, PyAny>,
    reference_offsets: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mut evaluator = MultilabelEvaluator::new(metrics, num_classes)?;
    evaluator.update_sparse(
        prediction_indices,
        prediction_offsets,
        reference_indices,
        reference_offsets,
    )?;
    evaluator.compute(py)
}

fn value_error(error: MultilabelError) -> PyErr {
    PyValueError::new_err(error.to_string())
}
