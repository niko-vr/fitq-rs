// SPDX-License-Identifier: Apache-2.0

//! `extern "C"` entry points of `libfitq_rs` (see `fitq_rs.h`).

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr::{null_mut, null};

use fitq_rs::FitqFile;

/// An opened checkpoint. Opaque to C callers; created by [`fitq_rs_open`] and
/// released by [`fitq_rs_close`].
pub struct FitqHandle {
    fq: FitqFile,
    names: Vec<CString>,
    sha: CString,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: &str) {
    let clean: String = msg.chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::new(clean).unwrap_or_default());
}

fn clear_error() {
    LAST_ERROR.with(|e| *e.borrow_mut() = CString::default());
}

/// Run `f`, turning a panic into an error return instead of unwinding across
/// the C boundary.
fn guard<R>(on_panic: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_error("internal panic in fitq_rs");
            on_panic
        }
    }
}

unsafe fn name_arg<'a>(func: &str, name: *const c_char) -> Result<&'a str, ()> {
    if name.is_null() {
        set_error(&format!("{}: tensor name is null", func));
        return Err(());
    }
    match CStr::from_ptr(name).to_str() {
        Ok(s) => Ok(s),
        Err(_) => {
            set_error(&format!("{}: tensor name is not valid UTF-8", func));
            Err(())
        }
    }
}

/// `fitq_rs_version`: the library version as a static NUL-terminated string.
#[no_mangle]
pub extern "C" fn fitq_rs_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// `fitq_rs_last_error`: the last error message on the calling thread, or an
/// empty string when the last call succeeded. The pointer stays valid until
/// the next failing call on the same thread.
#[no_mangle]
pub extern "C" fn fitq_rs_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// `fitq_rs_open`: open and fully verify a FITQ 2.0 checkpoint folder (or its
/// `fitq_manifest.json`). Returns `NULL` on error and sets the last error.
///
/// # Safety
///
/// `path` must be `NULL` or point to a NUL-terminated C string. The returned
/// handle must be released with `fitq_rs_close` and not used afterwards.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_open(path: *const c_char) -> *mut FitqHandle {
    if path.is_null() {
        set_error("fitq_rs_open: path is null");
        return null_mut();
    }
    let Ok(s) = CStr::from_ptr(path).to_str() else {
        set_error("fitq_rs_open: path is not valid UTF-8");
        return null_mut();
    };
    guard(null_mut(), || match FitqFile::open(s) {
        Ok(fq) => {
            let names = fq
                .tensors
                .keys()
                .map(|n| CString::new(n.as_str()).unwrap_or_default())
                .collect();
            let sha = CString::new(fq.weights_sha256.as_str()).unwrap_or_default();
            clear_error();
            Box::into_raw(Box::new(FitqHandle { fq, names, sha }))
        }
        Err(e) => {
            set_error(&format!("fitq_rs_open: {}", e));
            null_mut()
        }
    })
}

/// `fitq_rs_close`: release a handle. `NULL` and already closed handles are
/// not valid; calling with `NULL` is a no-op.
///
/// # Safety
///
/// `h` must be `NULL` or a handle returned by `fitq_rs_open` that has not been
/// closed yet, and it must not be used again after this call.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_close(h: *mut FitqHandle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// `fitq_rs_tensor_count`: number of tensors in the checkpoint (0 for `NULL`).
///
/// # Safety
///
/// `h` must be `NULL` or a live handle returned by `fitq_rs_open`.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_tensor_count(h: *const FitqHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).fq.tensors.len()
}

/// `fitq_rs_tensor_name`: tensor name by sorted index, or `NULL` when `index`
/// is out of range. The string is owned by the handle and stays valid until
/// `fitq_rs_close`.
///
/// # Safety
///
/// `h` must be `NULL` or a live handle returned by `fitq_rs_open`.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_tensor_name(h: *const FitqHandle, index: usize) -> *const c_char {
    if h.is_null() {
        return null();
    }
    let handle = &*h;
    match handle.names.get(index) {
        Some(n) => n.as_ptr(),
        None => null(),
    }
}

/// `fitq_rs_weights_sha256`: layout-invariant `meta.weights_sha256` as a
/// NUL-terminated hex string owned by the handle, or `NULL` for `NULL`.
///
/// # Safety
///
/// `h` must be `NULL` or a live handle returned by `fitq_rs_open`.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_weights_sha256(h: *const FitqHandle) -> *const c_char {
    if h.is_null() {
        return null();
    }
    (*h).sha.as_ptr()
}

/// `fitq_rs_tensor_dims`: write the tensor shape into `dims[0..rank]` and
/// return `rank` (>= 1). Returns `-1` and sets the last error on failure
/// (unknown tensor, `dims_len` too small).
///
/// # Safety
///
/// `h` must be `NULL` or a live handle; `name` must be `NULL` or a
/// NUL-terminated C string; `dims` must be `NULL` or point to at least
/// `dims_len` writable `u64` slots.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_tensor_dims(
    h: *const FitqHandle,
    name: *const c_char,
    dims: *mut u64,
    dims_len: usize,
) -> c_int {
    if h.is_null() {
        set_error("fitq_rs_tensor_dims: handle is null");
        return -1;
    }
    let Ok(name) = name_arg("fitq_rs_tensor_dims", name) else {
        return -1;
    };
    let Some(tr) = (*h).fq.tensor(name) else {
        set_error(&format!("fitq_rs_tensor_dims: unknown tensor '{}'", name));
        return -1;
    };
    if tr.shape.len() > dims_len || dims.is_null() {
        set_error(&format!(
            "fitq_rs_tensor_dims: tensor '{}' has rank {}, dims_len is {}",
            name,
            tr.shape.len(),
            dims_len
        ));
        return -1;
    }
    for (i, &d) in tr.shape.iter().enumerate() {
        *dims.add(i) = d as u64;
    }
    clear_error();
    tr.shape.len() as c_int
}

/// `fitq_rs_decode_f32`: decode a tensor to original-basis FP32 weights
/// (`out_len` floats, row-major, bit-exact with the Rust API). Returns `0` on
/// success, `-1` and sets the last error on failure (unknown tensor, decode
/// error, `out_len` mismatch, `NULL` buffer).
///
/// # Safety
///
/// `h` must be `NULL` or a live handle; `name` must be `NULL` or a
/// NUL-terminated C string; `out` must be `NULL` or point to at least
/// `out_len` writable `f32` slots.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_decode_f32(
    h: *const FitqHandle,
    name: *const c_char,
    out: *mut f32,
    out_len: usize,
) -> c_int {
    if h.is_null() {
        set_error("fitq_rs_decode_f32: handle is null");
        return -1;
    }
    let Ok(name) = name_arg("fitq_rs_decode_f32", name) else {
        return -1;
    };
    if out.is_null() && out_len != 0 {
        set_error("fitq_rs_decode_f32: output buffer is null");
        return -1;
    }
    guard(-1, || match (*h).fq.decode(name) {
        Ok(dec) => {
            if dec.orig.len() != out_len {
                set_error(&format!(
                    "fitq_rs_decode_f32: tensor '{}' has {} values, buffer holds {}",
                    name,
                    dec.orig.len(),
                    out_len
                ));
                return -1;
            }
            std::ptr::copy_nonoverlapping(dec.orig.as_ptr(), out, out_len);
            clear_error();
            0
        }
        Err(e) => {
            set_error(&format!("fitq_rs_decode_f32: {}", e));
            -1
        }
    })
}

/// `fitq_rs_decode_u8`: copy the stored codes/bytes of a tensor (for `packed`:
/// the unsigned code values `q`, one byte per weight; for `signs`: packed sign
/// bits; for `exact`: raw dtype bytes) into `out[0..out_len]`. Returns `0` on
/// success, `-1` and sets the last error on failure (including `out_len`
/// mismatch, where the message names the required size).
///
/// # Safety
///
/// `h` must be `NULL` or a live handle; `name` must be `NULL` or a
/// NUL-terminated C string; `out` must be `NULL` or point to at least
/// `out_len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn fitq_rs_decode_u8(
    h: *const FitqHandle,
    name: *const c_char,
    out: *mut u8,
    out_len: usize,
) -> c_int {
    if h.is_null() {
        set_error("fitq_rs_decode_u8: handle is null");
        return -1;
    }
    let Ok(name) = name_arg("fitq_rs_decode_u8", name) else {
        return -1;
    };
    if out.is_null() && out_len != 0 {
        set_error("fitq_rs_decode_u8: output buffer is null");
        return -1;
    }
    guard(-1, || match (*h).fq.decode(name) {
        Ok(dec) => {
            let src = dec.stored.as_bytes();
            if src.len() != out_len {
                set_error(&format!(
                    "fitq_rs_decode_u8: tensor '{}' stores {} bytes, buffer holds {}",
                    name,
                    src.len(),
                    out_len
                ));
                return -1;
            }
            std::ptr::copy_nonoverlapping(src.as_ptr(), out, out_len);
            clear_error();
            0
        }
        Err(e) => {
            set_error(&format!("fitq_rs_decode_u8: {}", e));
            -1
        }
    })
}
