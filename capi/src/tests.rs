// SPDX-License-Identifier: Apache-2.0

//! C ABI smoke tests. The functions are declared as `extern "C"` here and
//! called through the exported `fitq_rs_*` symbols of this crate.

use std::ffi::{c_char, CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;

use fitq_rs::FitqFile;

#[repr(C)]
struct Handle {
    _private: [u8; 0],
}

extern "C" {
    fn fitq_rs_version() -> *const c_char;
    fn fitq_rs_last_error() -> *const c_char;
    fn fitq_rs_active_backend() -> u32;
    fn fitq_rs_open(path: *const c_char) -> *mut Handle;
    fn fitq_rs_close(h: *mut Handle);
    fn fitq_rs_tensor_count(h: *const Handle) -> usize;
    fn fitq_rs_tensor_name(h: *const Handle, index: usize) -> *const c_char;
    fn fitq_rs_weights_sha256(h: *const Handle) -> *const c_char;
    fn fitq_rs_tensor_dims(h: *const Handle, name: *const c_char, dims: *mut u64, dims_len: usize) -> i32;
    fn fitq_rs_decode_f32(h: *const Handle, name: *const c_char, out: *mut f32, out_len: usize) -> i32;
    fn fitq_rs_decode_u8(h: *const Handle, name: *const c_char, out: *mut u8, out_len: usize) -> i32;
}

fn cstr(p: *const c_char) -> String {
    assert!(!p.is_null(), "unexpected NULL string");
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

fn vectors_single() -> Option<PathBuf> {
    let dir = root().join("vectors_v2").join("single");
    if dir.join("fitq_manifest.json").is_file() {
        Some(dir)
    } else {
        None
    }
}

const PACKED_TENSOR: &str = "model.language_model.layers.0.mlp.experts.0.down";

#[test]
fn c_abi_version_and_backend() {
    let v = cstr(unsafe { fitq_rs_version() });
    assert_eq!(v, env!("CARGO_PKG_VERSION"));
    let b = unsafe { fitq_rs_active_backend() };
    assert!(b <= 3, "backend code {} out of range", b);
    println!("C ABI: version {} backend code {}", v, b);
}

#[test]
fn c_abi_errors_set_last_error() {
    unsafe {
        let missing = CString::new("/nonexistent/fitq-checkpoint").unwrap();
        let h = fitq_rs_open(missing.as_ptr());
        assert!(h.is_null());
        let err = cstr(fitq_rs_last_error());
        assert!(err.starts_with("fitq_rs_open:"), "last error: {}", err);
        assert!(err.contains("/nonexistent/fitq-checkpoint"));

        let h = fitq_rs_open(std::ptr::null());
        assert!(h.is_null());
        assert!(cstr(fitq_rs_last_error()).contains("path is null"));

        // NULL handle is handled without crashing.
        assert_eq!(fitq_rs_tensor_count(std::ptr::null()), 0);
        assert!(fitq_rs_tensor_name(std::ptr::null(), 0).is_null());
        assert!(fitq_rs_weights_sha256(std::ptr::null()).is_null());
        assert_eq!(fitq_rs_decode_f32(std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), 0), -1);
        assert!(cstr(fitq_rs_last_error()).contains("handle is null"));
        fitq_rs_close(std::ptr::null_mut());
    }
}

#[test]
fn c_abi_open_decode_matches_rust() {
    let Some(dir) = vectors_single() else {
        println!("vectors_v2/single not present; run scripts/fetch_vectors.sh to enable this test");
        return;
    };
    let dir_s = CString::new(dir.to_str().unwrap()).unwrap();
    let h = unsafe { fitq_rs_open(dir_s.as_ptr()) };
    assert!(!h.is_null(), "open failed: {}", cstr(unsafe { fitq_rs_last_error() }));
    unsafe {
        assert_eq!(fitq_rs_tensor_count(h), 33);
        let name = cstr(fitq_rs_tensor_name(h, 0));
        assert!(!name.is_empty());
        assert!(fitq_rs_tensor_name(h, 33).is_null());
        assert_eq!(
            cstr(fitq_rs_weights_sha256(h)),
            "7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862"
        );

        let rust = FitqFile::open(&dir).unwrap();
        // dims + decode of a known packed tensor
        let tname = CString::new(PACKED_TENSOR).unwrap();
        let mut dims = [0u64; 4];
        let rank = fitq_rs_tensor_dims(h, tname.as_ptr(), dims.as_mut_ptr(), 4);
        assert_eq!(rank, 2);
        assert_eq!(&dims[..2], &[16, 32]);
        assert_eq!(fitq_rs_tensor_dims(h, tname.as_ptr(), dims.as_mut_ptr(), 1), -1);
        assert!(cstr(fitq_rs_last_error()).contains("rank 2"));

        let want = rust.decode(PACKED_TENSOR).unwrap();
        let n = want.orig.len();
        assert_eq!(n, 16 * 32);
        let mut out = vec![0f32; n];
        assert_eq!(fitq_rs_decode_f32(h, tname.as_ptr(), out.as_mut_ptr(), n), 0);
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(cstr(fitq_rs_last_error()), "");

        // Wrong buffer size is refused with the required size in the message.
        assert_eq!(fitq_rs_decode_f32(h, tname.as_ptr(), out.as_mut_ptr(), n - 1), -1);
        let e = cstr(fitq_rs_last_error());
        assert!(e.contains("512 values"), "last error: {}", e);

        // Stored u8 codes of the packed tensor.
        let mut q = vec![0u8; n];
        assert_eq!(fitq_rs_decode_u8(h, tname.as_ptr(), q.as_mut_ptr(), n), 0);
        assert_eq!(q, want.stored.as_bytes());

        // Unknown tensor.
        let bad = CString::new("no.such.tensor").unwrap();
        assert_eq!(fitq_rs_decode_f32(h, bad.as_ptr(), out.as_mut_ptr(), n), -1);
        assert!(cstr(fitq_rs_last_error()).contains("no.such.tensor"));

        fitq_rs_close(h);
    }
    println!("C ABI: open/decode through exported symbols matches the Rust API bit-for-bit");
}

fn find_cc() -> Option<&'static str> {
    ["cc", "gcc", "clang"].into_iter().find(|&cc| Command::new(cc).arg("--version").output().map(|o| o.status.success()).unwrap_or(false)).map(|v| v as _)
}

#[test]
fn c_example_compiles_and_runs() {
    let Some(cc) = find_cc() else {
        println!("no C compiler found; skipping the C example build");
        return;
    };
    let r = root();
    let lib_dir = r.join("target").join("release");
    let so = lib_dir.join("libfitq_rs.so");
    if !so.is_file() {
        println!("target/release/libfitq_rs.so not built; run `cargo build --release` to enable the C example test");
        return;
    }
    let example = r.join("examples").join("c").join("decode_example.c");
    assert!(example.is_file(), "missing {}", example.display());
    let out_bin = r.join("target").join("c_example_test");
    let status = Command::new(cc)
        .arg("-O2")
        .arg(format!("-I{}", r.display()))
        .arg(&example)
        .arg(format!("-L{}", lib_dir.display()))
        .arg("-lfitq_rs")
        .arg(format!("-Wl,-rpath,{}", lib_dir.display()))
        .arg("-o")
        .arg(&out_bin)
        .status()
        .expect("run C compiler");
    assert!(status.success(), "compiling the C example against fitq_rs.h failed");

    let Some(dir) = vectors_single() else {
        println!("C example compiled, but vectors_v2/single is not present for a run");
        return;
    };
    let output = Command::new(&out_bin)
        .env_remove("LD_LIBRARY_PATH")
        .arg(&dir)
        .arg(PACKED_TENSOR)
        .output()
        .expect("run the C example");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "C example failed: stdout={} stderr={}", stdout, stderr);
    assert!(stdout.contains("fitq-rs 0.1.0"), "stdout: {}", stdout);
    assert!(stdout.contains("tensor model.language_model.layers.0.mlp.experts.0.down"), "stdout: {}", stdout);
    assert!(stdout.contains("shape [16, 32]"), "stdout: {}", stdout);
    assert!(stdout.contains("first values"), "stdout: {}", stdout);
    println!("C example built with {} and ran:\n{}", cc, stdout.trim());

    // Also run the auto-pick path (no tensor name argument).
    let output = Command::new(&out_bin)
        .env_remove("LD_LIBRARY_PATH")
        .arg(&dir)
        .output()
        .expect("run the C example");
    assert!(output.status.success(), "C example (auto-pick) failed: {}", String::from_utf8_lossy(&output.stderr));
    let _ = Path::new(&out_bin);
}
