// SPDX-License-Identifier: Apache-2.0

//! # fitq-rs
//!
//! Zero-dependency Rust decoder and conformance suite for **FITQ 2.0**
//! (0.5-6.0 bits per weight trellis quantization).
//!
//! * All 15 `fq` trellis codes (`fq0p5` .. `fq6`) decode bit-exactly to their
//!   unsigned 8-bit code values and FP32 rotated-basis weights.
//! * `plain8`, `int8row`, `packedrow`, `exact` and `signs` storage kinds.
//! * Sharded `safetensors` + `fitq_manifest.json` reader with zero-copy memory
//!   maps (Unix), full container v2 validation and SHA-256 integrity checks
//!   including the layout-invariant `weights_sha256` and `meta.signature`.
//! * Built-in normalized Sylvester Hadamard rotations and original-basis
//!   unrotation in FP64 rounded once to FP32.
//! * Block-128 dynamic INT8 activation quantization (`A8`) with the normative
//!   FP32 operation order (ties-to-even, `1e-8` floor).
//!
//! The core modules (`codes`, `decode`, `fp`, `hadamard`, `json`, `sha256`)
//! only need `core` + `alloc`; the file reader lives behind the default `std`
//! feature.
//!
//! ```
//! use fitq_rs::{code_spec, Code};
//! let spec = code_spec(Code::Fq4);
//! assert_eq!(spec.words, 32);
//! assert!(!spec.needs_signed_i8_xor());
//! ```
//!
//! Opening a checkpoint folder and decoding one tensor:
//!
//! ```no_run
//! use fitq_rs::FitqFile;
//! let fq = FitqFile::open("vectors_v2/single")?;
//! let dec = fq.decode("model.language_model.layers.0.proj_fq4.weight")?;
//! # Ok::<(), fitq_rs::Error>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod codes;
pub mod decode;
pub mod error;
pub mod fp;
pub mod hadamard;
pub mod json;
pub mod math;
pub mod sha256;
pub mod simd;

#[cfg(feature = "std")]
pub mod file;

pub use codes::{code_spec, Code, CodeSpec, Family, ALL_CODES};
pub use decode::{
    a8_quantize_block128, block_dot_s8_from_u8, block_dot_s8_xor, block_dot_u8,
    decode_int8row, decode_packed_matrix, decode_packedrow, decode_plain8_matrix,
    factored_centre_epilogue, matmul_f64_to_f32, q_to_weight_value, signs_to_f32,
    unrotate_matrix, unrotate_output, A8,
};
pub use error::Error;
pub use simd::{
    a8_quantize_block128 as a8_quantize_block128_simd, active_backend, available_backends, Backend,
};

#[cfg(feature = "std")]
pub use file::{Decoded, FitqFile, Kind, Stored, TensorRecord};
