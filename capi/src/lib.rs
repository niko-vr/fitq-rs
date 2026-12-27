// SPDX-License-Identifier: Apache-2.0

//! C ABI for `fitq-rs`: the `fitq_rs_*` symbols declared in `fitq_rs.h`.
//!
//! `cargo build --release` at the repository root produces
//! `target/release/libfitq_rs.so` and `target/release/libfitq_rs.a`.
//!
//! With `--no-default-features` this crate still builds as a `no_std` cdylib
//! and staticlib, exporting only [`fitq_rs_active_backend`]; the file reader
//! and the decoding functions need the default `std` feature.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(feature = "std"))]
#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    loop {}
}

// The `no_std` cdylib still links the `alloc` crate through `fitq-rs`. This
// stub allocator satisfies the link (nothing in the `no_std` build allocates)
// and returns null if something ever tries to.
#[cfg(not(feature = "std"))]
mod no_std_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::ptr::null_mut;

    struct NeverAlloc;

    unsafe impl GlobalAlloc for NeverAlloc {
        unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
            null_mut()
        }
        unsafe fn dealloc(&self, _ptr: *mut u8, _layout: Layout) {}
        unsafe fn realloc(&self, _ptr: *mut u8, _layout: Layout, _new_size: usize) -> *mut u8 {
            null_mut()
        }
        unsafe fn alloc_zeroed(&self, _layout: Layout) -> *mut u8 {
            null_mut()
        }
    }

    #[global_allocator]
    static ALLOC: NeverAlloc = NeverAlloc;
}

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
