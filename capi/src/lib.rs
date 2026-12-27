// SPDX-License-Identifier: Apache-2.0

//! C ABI for `fitq-rs`: the `fitq_rs_*` symbols declared in `fitq_rs.h`.
//!
//! `cargo build --release` at the repository root produces
//! `target/release/libfitq_rs.so` and `target/release/libfitq_rs.a`.
//!
//! With `--no-default-features` this crate still builds as a cdylib and
//! staticlib, exporting only [`fitq_rs_active_backend`]; the file reader and
//! the decoding functions need the default `std` feature. Panics unwind (no
//! `panic = "abort"` profile), so the `catch_unwind` guard in the full C ABI
//! turns a Rust panic into an error return instead of aborting the host
//! process.

/// Active SIMD backend: `0` scalar, `1` AVX2, `2` AVX-512, `3` NEON.
///
/// Always available, also in the `no_std` build. Never allocates and never
/// sets the last error.
#[no_mangle]
pub extern "C" fn fitq_rs_active_backend() -> u32 {
    fitq_rs::simd::active_backend() as u32
}

#[cfg(feature = "std")]
mod ffi;
#[cfg(feature = "std")]
pub use ffi::*;
#[cfg(test)]
mod tests;
