use pyo3::prelude::*;

mod classification;
mod multilabel;
mod numpy_classification;
mod sequence;

#[pymodule(gil_used = true)]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", evalrs_core::VERSION)?;
    classification::register(module)?;
    multilabel::register(module)?;
    Ok(())
}
