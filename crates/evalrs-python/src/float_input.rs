//! Prepare real-valued vectors and row-major probability matrices.

use std::fmt::Display;

use evalrs_core::classification_stats::LabelSlice;
use evalrs_core::float_input::FloatSlice;
use numpy::ndarray::{Dimension, Ix1, Ix2};
use numpy::{
    Element, PyArrayDescrMethods, PyReadonlyArray, PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyList, PyTuple};

use crate::numpy_input::{self, ArrayInput, checked_slice};
use crate::sequence;

pub(crate) fn with_vectors<T, E: Display>(
    predictions: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    operation: impl FnOnce(FloatSlice<'_>, FloatSlice<'_>) -> Result<T, E>,
) -> PyResult<T> {
    let predictions = Prepared::<Ix1>::new(predictions, None)?;
    let references = Prepared::<Ix1>::new(references, None)?;
    let predictions = predictions.readonly()?;
    let references = references.readonly()?;
    predictions.check(None)?;
    references.check(None)?;

    // SAFETY: Both guards remain live. All Python-side conversions and layout
    // checks are complete. No Python callback or GIL release occurs in operation.
    unsafe { operation(predictions.values(), references.values()) }
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn with_weighted_vectors<T, E: Display>(
    predictions: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    sample_weight: &Bound<'_, PyAny>,
    operation: impl FnOnce(FloatSlice<'_>, FloatSlice<'_>, FloatSlice<'_>) -> Result<T, E>,
) -> PyResult<T> {
    let predictions = Prepared::<Ix1>::new(predictions, None)?;
    let references = Prepared::<Ix1>::new(references, None)?;
    let weights = Prepared::<Ix1>::new(sample_weight, None)?;
    let predictions = predictions.readonly()?;
    let references = references.readonly()?;
    let weights = weights.readonly()?;
    predictions.check(None)?;
    references.check(None)?;
    weights.check(None)?;

    // SAFETY: All conversions and layout checks are complete, and all three
    // guards live through the native operation with no Python callback or GIL release.
    unsafe { operation(predictions.values(), references.values(), weights.values()) }
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn with_probabilities<T, E: Display>(
    probabilities: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    num_classes: usize,
    operation: impl FnOnce(FloatSlice<'_>, LabelSlice<'_>) -> Result<T, E>,
) -> PyResult<T> {
    with_labels::<Ix2, _, _>(probabilities, references, Some(num_classes), operation)
}

pub(crate) fn with_scores_and_labels<T, E: Display>(
    scores: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    operation: impl FnOnce(FloatSlice<'_>, LabelSlice<'_>) -> Result<T, E>,
) -> PyResult<T> {
    with_labels::<Ix1, _, _>(scores, references, None, operation)
}

fn with_labels<D: Dimension, T, E: Display>(
    values: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    num_classes: Option<usize>,
    operation: impl FnOnce(FloatSlice<'_>, LabelSlice<'_>) -> Result<T, E>,
) -> PyResult<T> {
    let values = Prepared::<D>::new(values, num_classes)?;
    let references = numpy_input::Prepared::new(references)?;
    let values = values.readonly()?;
    let references = references.readonly()?;
    values.check(num_classes)?;
    references.check()?;

    // SAFETY: Both guards remain live. All Python-side conversions and layout
    // checks are complete. No Python callback or GIL release occurs in operation.
    unsafe { operation(values.values(), references.labels()) }
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

enum Prepared<'py, D> {
    Sequence(Vec<f64>),
    F32(ArrayInput<'py, f32, D>),
    F64(ArrayInput<'py, f64, D>),
}

impl<'py, D: Dimension> Prepared<'py, D> {
    fn new(input: &Bound<'py, PyAny>, num_classes: Option<usize>) -> PyResult<Self> {
        if input.is_instance_of::<PyList>() || input.is_instance_of::<PyTuple>() {
            return Ok(Self::Sequence(match num_classes {
                Some(columns) => matrix_sequence(input, columns)?,
                None => sequence::map_items(input, real_number)?,
            }));
        }

        let array = input.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err("expected a list, tuple, or NumPy array of real values")
        })?;
        if cfg!(any(Py_GIL_DISABLED, PyPy, GraalPy)) {
            return Err(PyTypeError::new_err(
                "NumPy inputs require a standard GIL-enabled CPython build",
            ));
        }
        let expected_rank = D::NDIM.expect("fixed input rank");
        if array.ndim() != expected_rank {
            return Err(PyValueError::new_err(format!(
                "NumPy input must have rank {expected_rank}"
            )));
        }
        if let Some(columns) = num_classes {
            check_columns(array.shape()[1], columns)?;
        }
        let descriptor = array.dtype();
        if descriptor.is_native_byteorder() == Some(true) {
            let py = input.py();
            if descriptor.is_equiv_to(&dtype::<f32>(py)) {
                return ArrayInput::prepare(array).map(Self::F32);
            }
            if descriptor.is_equiv_to(&dtype::<f64>(py)) {
                return ArrayInput::prepare(array).map(Self::F64);
            }
        }
        Err(PyTypeError::new_err(
            "NumPy inputs must have native-endian float32 or float64 dtype",
        ))
    }

    fn readonly(&self) -> PyResult<ReadOnly<'_, 'py, D>> {
        match self {
            Self::Sequence(values) => Ok(ReadOnly::Sequence(values)),
            Self::F32(input) => Ok(ReadOnly::F32(input.readonly()?, input)),
            Self::F64(input) => Ok(ReadOnly::F64(input.readonly()?, input)),
        }
    }
}

enum ReadOnly<'a, 'py, D: Dimension> {
    Sequence(&'a [f64]),
    F32(PyReadonlyArray<'py, f32, D>, &'a ArrayInput<'py, f32, D>),
    F64(PyReadonlyArray<'py, f64, D>, &'a ArrayInput<'py, f64, D>),
}

impl<D: Dimension> ReadOnly<'_, '_, D> {
    fn check(&self, num_classes: Option<usize>) -> PyResult<()> {
        match self {
            Self::Sequence(_) => Ok(()),
            Self::F32(array, input) => check_array(array, input, num_classes),
            Self::F64(array, input) => check_array(array, input, num_classes),
        }
    }

    // Requires successful buffer checks after both guards have been acquired.
    unsafe fn values(&self) -> FloatSlice<'_> {
        match self {
            Self::Sequence(values) => FloatSlice::F64(values),
            Self::F32(array, _) => FloatSlice::F32(unsafe { checked_slice(array) }),
            Self::F64(array, _) => FloatSlice::F64(unsafe { checked_slice(array) }),
        }
    }
}

fn check_array<T: Element, D: Dimension>(
    array: &PyReadonlyArray<'_, T, D>,
    input: &ArrayInput<'_, T, D>,
    num_classes: Option<usize>,
) -> PyResult<()> {
    input.check(array)?;
    if let Some(columns) = num_classes {
        check_columns(array.shape()[1], columns)?;
    }
    Ok(())
}

fn check_columns(actual: usize, expected: usize) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "probability rows must have {expected} columns, got {actual}"
        )));
    }
    Ok(())
}

fn matrix_sequence(input: &Bound<'_, PyAny>, columns: usize) -> PyResult<Vec<f64>> {
    let mut values = Vec::new();
    sequence::map_items(input, |row| {
        let len = if let Ok(row) = row.cast::<PyList>() {
            row.len()
        } else {
            row.cast::<PyTuple>()
                .map_err(|_| PyTypeError::new_err("probability rows must be lists or tuples"))?
                .len()
        };
        check_columns(len, columns)?;
        values
            .try_reserve(columns)
            .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
        sequence::map_items(&row, |cell| {
            values.push(real_number(cell)?);
            Ok(())
        })?;
        Ok(())
    })?;
    Ok(values)
}

fn real_number(value: Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(float) = value.cast::<PyFloat>() {
        return Ok(float.value());
    }
    if value.cast_exact::<PyInt>().is_ok() {
        let number = value.extract::<f64>()?;
        // Python compares a float and an integer exactly, including integers
        // too wide to fit in a Rust integral type.
        if !PyFloat::new(value.py(), number).as_any().eq(&value)? {
            return Err(PyValueError::new_err(
                "integer input cannot be represented exactly as float64",
            ));
        }
        return Ok(number);
    }
    Err(PyTypeError::new_err(
        "real-valued sequences require Python floats or integers, excluding booleans",
    ))
}
