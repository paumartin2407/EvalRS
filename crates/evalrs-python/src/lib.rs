use pyo3::prelude::*;

mod binary_ranking;
mod classification;
mod float_input;
mod multilabel;
mod numpy_input;
mod probability;
mod regression;
mod sequence;

#[pymodule(gil_used = true)]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", evalrs_core::VERSION)?;
    binary_ranking::register(module)?;
    classification::register(module)?;
    multilabel::register(module)?;
    regression::register(module)?;
    probability::register(module)?;
    Ok(())
}
