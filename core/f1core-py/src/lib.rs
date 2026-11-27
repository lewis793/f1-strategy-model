//! Python binding: `f1core.call(json: str, grid: bytes) -> str`. The grid is a flat
//! little-endian f64 buffer (numpy `.tobytes()`), see `engine::api`.

use pyo3::prelude::*;

#[pyfunction]
fn call(py: Python<'_>, input: &str, grid: &[u8]) -> PyResult<String> {
    if grid.len() % 8 != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("grid buffer length must be a multiple of 8"));
    }
    let buf: Vec<f64> = grid.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
    let input = input.to_owned();
    Ok(py.detach(move || engine::call(&input, &buf)))
}

#[pymodule]
fn f1core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(call, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
