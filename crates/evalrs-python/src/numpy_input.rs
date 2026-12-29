//! Prepare integer inputs before exposing any NumPy data to the Rust core.

use std::{mem, ptr};

use evalrs_core::classification_stats::{ClassificationStatsError, LabelSlice};
use numpy::ndarray::{Dimension, Ix1};
use numpy::npyffi::{
    NPY_ARRAY_ALIGNED, NPY_ARRAY_C_CONTIGUOUS, NPY_ARRAY_ENSUREARRAY, NPY_ARRAY_ENSURECOPY,
    PY_ARRAY_API,
};
use numpy::{
    Element, PyArray, PyArrayDescr, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray1, PyUntypedArray, PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use crate::sequence;

pub(crate) fn with_labels<T>(
    predictions: &Bound<'_, PyAny>,
    references: &Bound<'_, PyAny>,
    operation: impl FnOnce(LabelSlice<'_>, LabelSlice<'_>) -> Result<T, ClassificationStatsError>,
) -> PyResult<T> {
    let predictions = Prepared::new(predictions)?;
    let references = Prepared::new(references)?;
    // Both inputs are now converted or copied. Creating the first borrow guard can
    // initialize rust-numpy's shared registry, so check both buffers after acquiring
    // the guards and before creating either Rust slice.
    let predictions = predictions.readonly()?;
    let references = references.readonly()?;
    predictions.check()?;
    references.check()?;

    // SAFETY: Both guarded inputs were checked above. This call has no Python
    // callbacks or GIL releases, and callers must prevent native alias mutation.
    let result = unsafe { operation(predictions.labels(), references.labels()) };
    result.map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Convert sparse indices or offsets to the core's native index width.
pub(crate) fn owned_indices(input: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    match Prepared::new(input)? {
        Prepared::Sequence(values) => Ok(values),
        Prepared::I32(array) => array.copy_indices(name),
        Prepared::I64(array) => array.copy_indices(name),
    }
}

fn copy_indices<T: Copy + TryInto<usize>>(values: &[T], name: &str) -> PyResult<Vec<usize>> {
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(values.len())
        .map_err(|error| PyMemoryError::new_err(error.to_string()))?;
    for (index, &value) in values.iter().enumerate() {
        let value = value.try_into().map_err(|_| {
            PyValueError::new_err(format!(
                "{name}[{index}] must be a nonnegative integer representable as a native index"
            ))
        })?;
        indices.push(value);
    }
    Ok(indices)
}

pub(crate) enum Prepared<'py> {
    Sequence(Vec<usize>),
    I32(ArrayInput<'py, i32>),
    I64(ArrayInput<'py, i64>),
}

impl<'py> Prepared<'py> {
    pub(crate) fn new(input: &Bound<'py, PyAny>) -> PyResult<Self> {
        if input.is_instance_of::<PyList>() || input.is_instance_of::<PyTuple>() {
            return sequence::labels(input).map(Self::Sequence);
        }

        let array = input.cast::<PyUntypedArray>().map_err(|_| {
            PyTypeError::new_err("expected a list, tuple, or one-dimensional NumPy array")
        })?;
        // Free-threaded CPython can force the GIL off even for GIL-required modules.
        if cfg!(any(Py_GIL_DISABLED, PyPy, GraalPy)) {
            return Err(PyTypeError::new_err(
                "NumPy inputs require a standard GIL-enabled CPython build",
            ));
        }
        if array.ndim() != 1 {
            return Err(PyValueError::new_err(
                "NumPy inputs must be one-dimensional",
            ));
        }

        let descriptor = array.dtype();
        if descriptor.is_native_byteorder() == Some(true) {
            let py = input.py();
            if descriptor.is_equiv_to(&dtype::<i32>(py)) {
                return ArrayInput::prepare(array).map(Self::I32);
            }
            if descriptor.is_equiv_to(&dtype::<i64>(py)) {
                return ArrayInput::prepare(array).map(Self::I64);
            }
        }
        Err(PyTypeError::new_err(
            "NumPy inputs must have native-endian int32 or int64 dtype",
        ))
    }

    pub(crate) fn readonly(&self) -> PyResult<ReadOnly<'_, 'py>> {
        match self {
            Self::Sequence(values) => Ok(ReadOnly::Sequence(values)),
            Self::I32(input) => Ok(ReadOnly::I32(input.readonly()?, &input.descriptor)),
            Self::I64(input) => Ok(ReadOnly::I64(input.readonly()?, &input.descriptor)),
        }
    }
}

pub(crate) struct ArrayInput<'py, T, D = Ix1> {
    array: Bound<'py, PyArray<T, D>>,
    descriptor: Bound<'py, PyArrayDescr>,
}

impl<'py, T: Element, D: Dimension> ArrayInput<'py, T, D> {
    pub(crate) fn prepare(array: &Bound<'py, PyUntypedArray>) -> PyResult<Self> {
        let array = array.cast::<PyArray<T, D>>()?;
        check_size::<T>(array.shape())?;
        let array = if direct_layout(array) {
            array.clone()
        } else {
            let py = array.py();
            let flags = NPY_ARRAY_C_CONTIGUOUS
                | NPY_ARRAY_ALIGNED
                | NPY_ARRAY_ENSUREARRAY
                | NPY_ARRAY_ENSURECOPY;
            // SAFETY: The input is a live ndarray. A null dtype tells NumPy to
            // preserve its dtype. NumPy copies strided and unaligned storage in
            // logical order without constructing Rust references to its elements.
            unsafe {
                let copy = PY_ARRAY_API.PyArray_FromArray(
                    py,
                    array.as_array_ptr(),
                    ptr::null_mut(),
                    flags,
                );
                Bound::from_owned_ptr_or_err(py, copy)?.cast_into::<PyArray<T, D>>()?
            }
        };
        Ok(Self {
            descriptor: array.dtype(),
            array,
        })
    }

    fn copy_indices(&self, name: &str) -> PyResult<Vec<usize>>
    where
        T: Copy + TryInto<usize>,
    {
        let array = self.readonly()?;
        check_buffer(&array, &self.descriptor)?;
        // SAFETY: The guard and buffer were checked. The copy has no Python
        // callbacks or GIL release, and callers must prevent alias mutation.
        copy_indices(unsafe { checked_slice(&array) }, name)
    }

    pub(crate) fn readonly(&self) -> PyResult<PyReadonlyArray<'py, T, D>> {
        self.check(&self.array)?;
        self.array
            .try_readonly()
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    pub(crate) fn check(&self, array: &Bound<'_, PyArray<T, D>>) -> PyResult<()> {
        check_buffer(array, &self.descriptor)
    }
}

fn direct_layout<T: Element, D: Dimension>(array: &Bound<'_, PyArray<T, D>>) -> bool {
    // SAFETY: The typed wrapper refers to a live NumPy array.
    let aligned = unsafe { (*array.as_array_ptr()).flags & NPY_ARRAY_ALIGNED != 0 };
    array.is_c_contiguous()
        && aligned
        && array.data().is_aligned()
        && (array.shape().contains(&0) || packed_strides::<T>(array.shape(), array.strides()))
}

fn packed_strides<T>(shape: &[usize], strides: &[isize]) -> bool {
    let mut expected = mem::size_of::<T>() as isize;
    for (&size, &stride) in shape.iter().zip(strides).rev() {
        if stride != expected {
            return false;
        }
        // The size has already been checked and all dimensions are nonzero.
        expected *= size as isize;
    }
    true
}

fn check_size<T>(shape: &[usize]) -> PyResult<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |size, &dimension| size.checked_mul(dimension))
        .filter(|&size| size <= isize::MAX as usize / mem::size_of::<T>())
        .ok_or_else(|| PyValueError::new_err("NumPy input exceeds the supported buffer size"))
}

pub(crate) enum ReadOnly<'a, 'py> {
    Sequence(&'a [usize]),
    I32(PyReadonlyArray1<'py, i32>, &'a Bound<'py, PyArrayDescr>),
    I64(PyReadonlyArray1<'py, i64>, &'a Bound<'py, PyArrayDescr>),
}

impl ReadOnly<'_, '_> {
    pub(crate) fn check(&self) -> PyResult<()> {
        match self {
            Self::Sequence(_) => Ok(()),
            Self::I32(array, descriptor) => check_buffer(array, descriptor),
            Self::I64(array, descriptor) => check_buffer(array, descriptor),
        }
    }

    // Requires a successful check on these guards after all Python preparation.
    pub(crate) unsafe fn labels(&self) -> LabelSlice<'_> {
        match self {
            Self::Sequence(values) => LabelSlice::Usize(values),
            Self::I32(array, _) => LabelSlice::I32(unsafe { checked_slice(array) }),
            Self::I64(array, _) => LabelSlice::I64(unsafe { checked_slice(array) }),
        }
    }
}

fn check_buffer<T: Element, D: Dimension>(
    array: &Bound<'_, PyArray<T, D>>,
    descriptor: &Bound<'_, PyArrayDescr>,
) -> PyResult<()> {
    if D::NDIM != Some(array.ndim()) || !array.dtype().is(descriptor) {
        return Err(PyValueError::new_err(
            "NumPy array rank or dtype changed during input preparation",
        ));
    }
    if check_size::<T>(array.shape())? == 0 || (direct_layout(array) && !array.data().is_null()) {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "NumPy array buffer is no longer suitable for a contiguous read",
        ))
    }
}

// Requires a checked, unchanged buffer; rust-numpy 0.27 checks contiguity only.
pub(crate) unsafe fn checked_slice<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
) -> &'a [T] {
    // NumPy's empty arrays need not have an aligned, non-null base address.
    if array.shape().contains(&0) {
        &[]
    } else {
        array.as_slice().expect("checked NumPy array layout")
    }
}

#[cfg(all(test, not(any(Py_GIL_DISABLED, PyPy, GraalPy))))]
mod tests {
    use std::ffi::CString;

    use pyo3::types::PyDict;

    use super::*;

    #[test]
    #[ignore = "requires NumPy in PyO3's selected interpreter"]
    fn numpy_preparation_borrows_contiguous_and_copies_strided_or_unaligned() {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            globals.set_item("np", py.import("numpy")?)?;
            for dtype in ["int32", "int64"] {
                globals.set_item("dtype", dtype)?;
                for (expression, borrow_original) in [
                    ("np.arange(4, dtype=dtype)", true),
                    ("np.arange(8, dtype=dtype)[::2]", false),
                    ("np.arange(4, dtype=dtype)[::-1]", false),
                    ("np.arange(4, dtype=dtype)[1:2:2]", false),
                    (
                        "np.ndarray(4, dtype=dtype, buffer=bytearray(33), offset=1)",
                        false,
                    ),
                ] {
                    let code = CString::new(expression).unwrap();
                    let original = py.eval(&code, Some(&globals), None)?;
                    let prepared = Prepared::new(&original)?;
                    let array = match &prepared {
                        Prepared::I32(input) => input.array.as_any(),
                        Prepared::I64(input) => input.array.as_any(),
                        Prepared::Sequence(_) => panic!("expected a prepared ndarray"),
                    };
                    assert_eq!(
                        array.is(&original),
                        borrow_original,
                        "{dtype}: {expression}"
                    );
                    prepared.readonly()?.check()?;
                }
            }
            Ok::<_, PyErr>(())
        })
        .unwrap();
    }
}
