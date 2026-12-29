//! Input conversion shared by the multiclass and sparse multilabel bindings.

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyList, PyTuple};

pub(crate) fn map_items<'py, T>(
    input: &Bound<'py, PyAny>,
    convert: impl FnMut(Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    if let Ok(list) = input.cast::<PyList>() {
        return list.iter().map(convert).collect();
    }
    if let Ok(tuple) = input.cast::<PyTuple>() {
        return tuple.iter().map(convert).collect();
    }
    Err(PyTypeError::new_err("expected a list or tuple"))
}

pub(crate) fn labels(input: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    map_items(input, |label| {
        if label.is_instance_of::<PyBool>() || !label.is_instance_of::<PyInt>() {
            return Err(PyTypeError::new_err("class IDs must be integers"));
        }
        label.extract()
    })
}
