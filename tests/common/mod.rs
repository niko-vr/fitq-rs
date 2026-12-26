// SPDX-License-Identifier: Apache-2.0

//! Shared helpers for the conformance tests: official vector lookup and download,
//! a tiny raw DEFLATE/ZIP/NPZ reader, NumPy `.npy` parsing, base64, SHA-256
//! helpers and the float comparison rules of the `fitq-golden/1` format.

#![allow(dead_code)]
#![allow(unused_imports)]

mod inflate;
mod misc;
mod npz;
mod vectors;

pub use inflate::inflate;
pub use misc::*;
pub use npz::*;
pub use vectors::*;
