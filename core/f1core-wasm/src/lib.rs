//! Browser binding: `call(json, grid: Float64Array) -> string` (see `f1core::api`).

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn call(input: &str, grid: &[f64]) -> String {
    f1core::call(input, grid)
}
