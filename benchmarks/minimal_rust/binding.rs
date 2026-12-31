//! Built only in an isolated benchmark directory with the production adapters.
//! The caller is responsible for each kernel's documented trusted input contract.

mod classification;
mod float_input;
mod numpy_input;
mod probability;
mod ranking;
mod regression;
mod sequence;

use std::convert::Infallible;

use pyo3::prelude::*;
use pyo3::types::PyDict;

fn to_dict<'py, S>(py: Python<'py>, scores: Vec<(S, f64)>) -> PyResult<Bound<'py, PyDict>>
where
    S: AsRef<str>,
{
    let result = PyDict::new(py);
    for (name, value) in scores {
        result.set_item(name.as_ref(), value)?;
    }
    Ok(result)
}

#[pyfunction(signature = (predictions, references, metrics, *, num_classes))]
fn evaluate<'py>(
    py: Python<'py>,
    predictions: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    let plan = classification::SingleLabelPlan::new(&names);
    let scores = numpy_input::with_labels(predictions, references, |p, y| {
        Ok(plan.evaluate(num_classes, p, y))
    })?;
    to_dict(py, scores)
}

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
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    let plan = classification::SparseMultilabelPlan::new(&names);
    let p = numpy_input::owned_indices(prediction_indices, "prediction_indices")?;
    let po = numpy_input::owned_indices(prediction_offsets, "prediction_offsets")?;
    let y = numpy_input::owned_indices(reference_indices, "reference_indices")?;
    let yo = numpy_input::owned_indices(reference_offsets, "reference_offsets")?;
    to_dict(py, plan.evaluate(num_classes, &p, &po, &y, &yo))
}

#[pyfunction(signature = (predictions, references, metrics, *, sample_weight=None))]
fn evaluate_regression<'py>(
    py: Python<'py>,
    predictions: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    sample_weight: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    let plan = regression::MinimalRegression::new(&names);
    let scores = match sample_weight {
        Some(weights) => {
            float_input::with_weighted_vectors(predictions, references, weights, |p, y, w| {
                Ok::<_, Infallible>(plan.evaluate(p, y, Some(w)))
            })
        }
        None => float_input::with_vectors(predictions, references, |p, y| {
            Ok::<_, Infallible>(plan.evaluate(p, y, None))
        }),
    }?;
    to_dict(py, scores)
}

#[pyfunction(signature = (probabilities, references, metrics, *, num_classes, calibration_bins=15, normalization_atol=9.5367431640625e-7))]
fn evaluate_probabilities<'py>(
    py: Python<'py>,
    probabilities: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
    num_classes: usize,
    calibration_bins: usize,
    normalization_atol: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    let plan = probability::MinimalProbability::new(&names, num_classes, calibration_bins);
    // The production signature accepts this tolerance. The diagnostic
    // consumes probabilities whose normalization is already established.
    let _ = normalization_atol;
    let scores =
        float_input::with_probabilities(probabilities, references, num_classes, |p, y| {
            Ok::<_, Infallible>(plan.evaluate(p, y))
        })?;
    to_dict(py, scores)
}

#[pyfunction]
fn evaluate_binary_scores<'py>(
    py: Python<'py>,
    scores: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    metrics: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let names: Vec<_> = metrics.iter().map(String::as_str).collect();
    let plan = ranking::Plan::new(&names);
    let scores = float_input::with_scores_and_labels(scores, references, |p, y| {
        Ok::<_, Infallible>(plan.evaluate(p, y))
    })?;
    to_dict(py, scores)
}

#[pymodule(gil_used = true)]
fn _minimal_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(evaluate, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_multilabel_sparse, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_regression, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_probabilities, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_binary_scores, module)?)?;
    Ok(())
}
