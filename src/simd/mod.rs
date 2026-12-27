// SPDX-License-Identifier: Apache-2.0

//! Vectorised kernels for the hot FITQ 2.0 paths, with a bit-exact scalar
//! fallback.
//!
//! Kernels (all produce output identical to the scalar reference):
//!
//! * [`unpack_ring_u8`]: V16/V8/V4 trellis ring unpack into unsigned `q` bytes;
//! * [`unpack_ring_i8`]: the same ring unpack directly into signed INT8
//!   (`q ^ 0x80` for the codes with `q_max > 127`, see FORMAT.md section 2.3);
//! * [`unpack_packed_matrix_i8`]: packed tile streams -> INT8 matrix `[N, K]`;
//! * [`decode_packed_matrix`]: packed tile streams -> rotated-basis FP32
//!   matrix (SIMD unpack plus SIMD dequantization);
//! * [`a8_quantize_block128`]: block-128 dynamic INT8 activation quantizer;
//! * [`gemv_s8`] / [`gemm_s8`]: INT8 (signed x signed) matrix-vector and
//!   matrix-matrix products with exact `i32` accumulation.
//!
//! Backends: scalar (always), x86_64 AVX2, x86_64 AVX-512 (F + BW + VL) and
//! aarch64 NEON. Selection happens at run time through
//! `std::is_x86_feature_detected!` / `std::arch::is_aarch64_feature_detected!`
//! when the `std` feature is on; without `std` the compile-time
//! `cfg!(target_feature = ...)` of the build decides.

use alloc::vec;
use alloc::vec::Vec;

use crate::codes::CodeSpec;
use crate::decode::{a8_quantize_block128 as a8_scalar, A8};
use crate::error::Error;

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
#[cfg(target_arch = "aarch64")]
pub mod neon;

/// A SIMD kernel backend.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Backend {
    /// Portable scalar reference (the bit-exact baseline).
    Scalar = 0,
    /// x86_64 AVX2 (256-bit integer and float vectors).
    Avx2 = 1,
    /// x86_64 AVX-512 F + BW + VL (512-bit vectors).
    Avx512 = 2,
    /// aarch64 Advanced SIMD (NEON, 128-bit vectors).
    Neon = 3,
}

impl Backend {
    /// Short lowercase name, as used in the benchmark JSON.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Scalar => "scalar",
            Backend::Avx2 => "avx2",
            Backend::Avx512 => "avx512",
            Backend::Neon => "neon",
        }
    }

    /// Integer code used by the C ABI (`fitq_rs_active_backend`).
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx2() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "avx2")
    }
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx512() -> bool {
    #[cfg(feature = "std")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl"
        ))
    }
}

#[cfg(target_arch = "aarch64")]
fn cpu_has_neon() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "neon")
    }
}

/// The best backend this CPU supports, detected at run time (`std`) or from
/// the compile-time target features (no `std`).
pub fn detect_backend() -> Backend {
    #[cfg(target_arch = "x86_64")]
    {
        if cpu_has_avx512() {
            return Backend::Avx512;
        }
        if cpu_has_avx2() {
            return Backend::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cpu_has_neon() {
            return Backend::Neon;
        }
    }
    Backend::Scalar
}

/// The backend used by the dispatchers in this module (detected once).
#[cfg(feature = "std")]
pub fn active_backend() -> Backend {
    use std::sync::OnceLock;
    static ACTIVE: OnceLock<Backend> = OnceLock::new();
    *ACTIVE.get_or_init(detect_backend)
}

/// The backend used by the dispatchers in this module.
#[cfg(not(feature = "std"))]
pub fn active_backend() -> Backend {
    detect_backend()
}

/// True when `backend` can run on this CPU.
pub fn is_supported(backend: Backend) -> bool {
    match backend {
        Backend::Scalar => true,
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => cpu_has_avx2(),
        #[cfg(target_arch = "x86_64")]
        Backend::Avx512 => cpu_has_avx512(),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => cpu_has_neon(),
        _ => false,
    }
}

/// Every backend that can run on this CPU, scalar first.
pub fn available_backends() -> Vec<Backend> {
    let mut v = vec![Backend::Scalar];
    for b in [Backend::Avx2, Backend::Avx512, Backend::Neon] {
        if b != Backend::Scalar && is_supported(b) {
            v.push(b);
        }
    }
    v
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// Validate a ring exactly like `CodeSpec::decode_ring` does.
pub(crate) fn check_ring(spec: &CodeSpec, words: &[u32], nvals: usize, out_len: usize) -> Result<(), Error> {
    if !spec.ring_pad_bits_zero(words, nvals) {
        return Err(Error::format(alloc::format!(
            "{}: invalid ring of {} values ({} words) or non-zero pad bits",
            spec.name,
            nvals,
            words.len()
        )));
    }
    if out_len < nvals {
        return Err(Error::format("unpack_ring: output slice too small"));
    }
    Ok(())
}

/// Split a validated ring into its coarse words, fine words, step count and
/// coarse stream bit count.
#[inline]
pub(crate) fn ring_parts<'a>(
    spec: &CodeSpec,
    words: &'a [u32],
    nvals: usize,
) -> (&'a [u32], &'a [u32], usize, usize) {
    let ns = nvals / spec.v;
    let (wc, wf) = spec.ring_words(ns);
    (&words[..wc], &words[wc..wc + wf], ns, ns * spec.ks_c)
}

/// One ring -> unsigned `q` bytes with an explicit backend.
pub fn unpack_ring_u8_with(
    backend: Backend,
    spec: &CodeSpec,
    words: &[u32],
    nvals: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    check_ring(spec, words, nvals, out.len())?;
    dispatch_unpack(backend, spec, words, nvals, out.as_mut_ptr(), false);
    Ok(())
}

/// One ring -> unsigned `q` bytes with the active backend.
pub fn unpack_ring_u8(spec: &CodeSpec, words: &[u32], nvals: usize, out: &mut [u8]) -> Result<(), Error> {
    unpack_ring_u8_with(active_backend(), spec, words, nvals, out)
}

/// One ring -> signed INT8 with an explicit backend (`q` for codes with
/// `q_max <= 127`, `q ^ 0x80` for `fq5`, `fq5p5`, `fq6`).
pub fn unpack_ring_i8_with(
    backend: Backend,
    spec: &CodeSpec,
    words: &[u32],
    nvals: usize,
    out: &mut [i8],
) -> Result<(), Error> {
    check_ring(spec, words, nvals, out.len())?;
    let flip = spec.needs_signed_i8_xor();
    dispatch_unpack(backend, spec, words, nvals, out.as_mut_ptr() as *mut u8, flip);
    Ok(())
}

/// One ring -> signed INT8 with the active backend.
pub fn unpack_ring_i8(spec: &CodeSpec, words: &[u32], nvals: usize, out: &mut [i8]) -> Result<(), Error> {
    unpack_ring_i8_with(active_backend(), spec, words, nvals, out)
}

fn dispatch_unpack(backend: Backend, spec: &CodeSpec, words: &[u32], nvals: usize, out: *mut u8, xor80: bool) {
    #[cfg(target_arch = "x86_64")]
    match backend {
        Backend::Avx2 if cpu_has_avx2() => {
            // SAFETY: the ring is validated and AVX2 is present on this CPU.
            unsafe { avx2::unpack_ring(spec, words, nvals, out, xor80) };
            return;
        }
        Backend::Avx512 if cpu_has_avx512() => {
            // SAFETY: the ring is validated and AVX-512 F+BW+VL is present.
            unsafe { avx512::unpack_ring(spec, words, nvals, out, xor80) };
            return;
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if backend == Backend::Neon && cpu_has_neon() {
        // SAFETY: the ring is validated and NEON is present.
        unsafe { neon::unpack_ring(spec, words, nvals, out, xor80) };
        return;
    }
    let _ = (backend,);
    // SAFETY: the ring is validated and `out` has room for `nvals` bytes.
    unsafe { scalar_read_ring(spec, words, nvals, out, xor80) };
}

/// Scalar fallback used by the dispatcher: decode to `q` (or the signed XOR
/// form) directly into `out`.
unsafe fn scalar_read_ring(spec: &CodeSpec, words: &[u32], nvals: usize, out: *mut u8, xor80: bool) {
    let (coarse, fine, ns, b_bits) = ring_parts(spec, words, nvals);
    for t in 0..ns {
        scalar::decode_step(spec, coarse, fine, b_bits, t, out, xor80);
    }
}

/// Unpack the packed tile streams of an `[N, K]` matrix directly into an INT8
/// matrix `out` `[N, K]` (row-major): `q` for codes with `q_max <= 127`,
/// `q ^ 0x80` (`q - 128`) for `fq5`, `fq5p5`, `fq6`. This is the weight form
/// the INT8 GEMV/GEMM kernels consume.
pub fn unpack_packed_matrix_i8(
    spec: &CodeSpec,
    streams: &[u32],
    n: usize,
    k: usize,
    out: &mut [i8],
) -> Result<(), Error> {
    let (nt, kt) = check_matrix_shape(spec, streams, n, k, out.len())?;
    let flip = spec.needs_signed_i8_xor();
    let backend = active_backend();
    let mut tile = [0i8; 256];
    // n_tile outer, k_tile inner: each 16-row block is written left to right in
    // consecutive 16-byte pieces, so the output writes stream through memory.
    for n_tile in 0..nt {
        for k_tile in 0..kt {
            let w0 = (k_tile * nt + n_tile) * spec.words;
            let words = &streams[w0..w0 + spec.words];
            dispatch_unpack(backend, spec, words, 256, tile.as_mut_ptr() as *mut u8, flip);
            for r in 0..16 {
                let row = n_tile * 16 + r;
                // SAFETY: tile has 256 bytes, out has n * k bytes, and the
                // 16-byte row piece is inside both.
                unsafe {
                    let src = tile.as_ptr().add(r * 16);
                    let dst = out.as_mut_ptr().add(row * k + k_tile * 16);
                    core::ptr::copy_nonoverlapping(src, dst, 16);
                }
            }
        }
    }
    Ok(())
}

fn check_matrix_shape(spec: &CodeSpec, streams: &[u32], n: usize, k: usize, out_len: usize) -> Result<(usize, usize), Error> {
    if n % 16 != 0 || k % 16 != 0 || n == 0 || k == 0 {
        return Err(Error::format("packed matrix shape must be positive multiples of 16"));
    }
    let nt = n / 16;
    let kt = k / 16;
    if streams.len() != nt * kt * spec.words {
        return Err(Error::format(alloc::format!(
            "packed streams: expected {} words, got {}",
            nt * kt * spec.words,
            streams.len()
        )));
    }
    if out_len != n * k {
        return Err(Error::format("packed matrix: output slice has the wrong size"));
    }
    Ok((nt, kt))
}

/// Decode the `packed` streams of an `[N, K]` matrix into rotated-basis FP32
/// weights with the active backend: SIMD ring unpack plus SIMD
/// `((q - centre) * unit) * s_row` dequantization. Bit-identical to
/// [`crate::decode::decode_packed_matrix`].
#[allow(clippy::too_many_arguments)]
pub fn decode_packed_matrix(
    spec: &CodeSpec,
    streams: &[u32],
    n: usize,
    k: usize,
    unit: f32,
    s_row: &[f32],
    mut q_out: Option<&mut [u8]>,
    out_rot: &mut [f32],
) -> Result<(), Error> {
    let (nt, kt) = check_matrix_shape(spec, streams, n, k, out_rot.len())?;
    if s_row.len() < n {
        return Err(Error::format("packed matrix: s_row has the wrong size"));
    }
    let backend = active_backend();
    if backend == Backend::Scalar {
        return crate::decode::decode_packed_matrix(spec, streams, n, k, unit, s_row, q_out, out_rot);
    }
    let mut tile = [0u8; 256];
    // n_tile outer, k_tile inner (contiguous row writes, see unpack_packed_matrix_i8).
    for n_tile in 0..nt {
        for k_tile in 0..kt {
            let w0 = (k_tile * nt + n_tile) * spec.words;
            let words = &streams[w0..w0 + spec.words];
            dispatch_unpack(backend, spec, words, 256, tile.as_mut_ptr(), false);
            for r in 0..16 {
                let row = n_tile * 16 + r;
                let sr = s_row[row];
                let dst_off = row * k + k_tile * 16;
                if let Some(q) = q_out.as_deref_mut() {
                    q[dst_off..dst_off + 16].copy_from_slice(&tile[r * 16..r * 16 + 16]);
                }
                // SAFETY: tile row has 16 bytes and dst has 16 floats of room.
                unsafe {
                    dequant16(
                        backend,
                        spec.centre,
                        unit,
                        sr,
                        tile.as_ptr().add(r * 16),
                        out_rot.as_mut_ptr().add(dst_off),
                    );
                }
            }
        }
    }
    Ok(())
}

/// `((q as f32 - centre) * unit) * s_row` for 16 `q` bytes.
unsafe fn dequant16(backend: Backend, centre: f32, unit: f32, s_row: f32, q: *const u8, dst: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    match backend {
        Backend::Avx2 => return avx2::dequant16(centre, unit, s_row, q, dst),
        Backend::Avx512 if cpu_has_avx512() => return avx512::dequant16(centre, unit, s_row, q, dst),
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if backend == Backend::Neon {
        return neon::dequant16(centre, unit, s_row, q, dst);
    }
    let _ = backend;
    for c in 0..16 {
        let qv = *q.add(c);
        *dst.add(c) = ((qv as f32 - centre) * unit) * s_row;
    }
}

// ---------------------------------------------------------------------------
// block-128 dynamic INT8 activation quantization (A8)
// ---------------------------------------------------------------------------

/// Block-128 dynamic INT8 activation quantization with an explicit backend.
/// Bit-identical to [`crate::decode::a8_quantize_block128`]: exact FP32
/// operation order, ties-to-even rounding, `1e-8` floor on `amax`.
pub fn a8_quantize_block128_with(
    backend: Backend,
    x_rot: &[f32],
    m: usize,
    k: usize,
    block: usize,
) -> Result<A8, Error> {
    if block == 0 || !k.is_multiple_of(block) || x_rot.len() != m * k {
        return Err(Error::format(alloc::format!(
            "A8: K={} is not divisible by block size {} or input has the wrong size",
            k, block
        )));
    }
    let nb = k / block;
    #[cfg(target_arch = "x86_64")]
    let simd = match backend {
        Backend::Avx2 if cpu_has_avx2() => Some(0),
        Backend::Avx512 if cpu_has_avx512() => Some(1),
        _ => None,
    };
    #[cfg(target_arch = "aarch64")]
    let simd = match backend {
        Backend::Neon if cpu_has_neon() => Some(2),
        _ => None,
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd: Option<u8> = None;
    let _ = backend;
    if block != 128 || simd.is_none() {
        return a8_scalar(x_rot, m, k, block);
    }
    let mut out = A8 {
        q: vec![0i8; m * k],
        scale: vec![0f32; m * nb],
        block_sum: vec![0i32; m * nb],
    };
    #[cfg(target_arch = "x86_64")]
    if simd == Some(0) {
        // SAFETY: block == 128, k % 128 == 0, buffers have m*k / m*nb room, AVX2 present.
        unsafe { avx2::a8_quantize_block128(x_rot, m, k, &mut out.q, &mut out.scale, &mut out.block_sum) };
        return Ok(out);
    }
    #[cfg(target_arch = "x86_64")]
    if simd == Some(1) {
        // SAFETY: as above, AVX-512 F+BW+VL present.
        unsafe { avx512::a8_quantize_block128(x_rot, m, k, &mut out.q, &mut out.scale, &mut out.block_sum) };
        return Ok(out);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: as above, NEON present.
        unsafe { neon::a8_quantize_block128(x_rot, m, k, &mut out.q, &mut out.scale, &mut out.block_sum) };
    }
    Ok(out)
}

/// Block-128 dynamic INT8 activation quantization with the active backend.
pub fn a8_quantize_block128(x_rot: &[f32], m: usize, k: usize, block: usize) -> Result<A8, Error> {
    a8_quantize_block128_with(active_backend(), x_rot, m, k, block)
}

// ---------------------------------------------------------------------------
// INT8 GEMV / GEMM (signed x signed -> exact i32)
// ---------------------------------------------------------------------------

/// `out[r] = sum_j x[j] * w[r * k + j]` for `r in 0..n`, with an explicit
/// backend. `x` is `[k]`, `w` is `[n, k]` row-major, both signed INT8; the
/// accumulation is exact `i32` (identical to the scalar loop).
pub fn gemv_s8_with(
    backend: Backend,
    x: &[i8],
    k: usize,
    w: &[i8],
    n: usize,
    out: &mut [i32],
) -> Result<(), Error> {
    if x.len() < k || w.len() < n.saturating_mul(k) || out.len() < n {
        return Err(Error::format("gemv_s8: input or output slice too small"));
    }
    #[cfg(target_arch = "x86_64")]
    match backend {
        Backend::Avx2 if cpu_has_avx2() => {
            // SAFETY: slices are long enough for n rows of k elements; AVX2 present.
            unsafe { avx2::gemv_s8(&x[..k], k, w, n, out) };
            return Ok(());
        }
        Backend::Avx512 if cpu_has_avx512() => {
            // SAFETY: as above, AVX-512 F+BW+VL present.
            unsafe { avx512::gemv_s8(&x[..k], k, w, n, out) };
            return Ok(());
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if backend == Backend::Neon && cpu_has_neon() {
        // SAFETY: as above, NEON present.
        unsafe { neon::gemv_s8(&x[..k], k, w, n, out) };
        return Ok(());
    }
    let _ = backend;
    for r in 0..n {
        let row = &w[r * k..r * k + k];
        out[r] = scalar::dot_s8(&x[..k], row);
    }
    Ok(())
}

/// `out[r] = sum_j x[j] * w[r * k + j]` with the active backend.
pub fn gemv_s8(x: &[i8], k: usize, w: &[i8], n: usize, out: &mut [i32]) -> Result<(), Error> {
    gemv_s8_with(active_backend(), x, k, w, n, out)
}

/// `out[m_i, r] = sum_j x[m_i, j] * w[r, j]` for `x` `[m, k]`, `w` `[n, k]`,
/// `out` `[m, n]` with an explicit backend.
pub fn gemm_s8_with(
    backend: Backend,
    x: &[i8],
    m: usize,
    k: usize,
    w: &[i8],
    n: usize,
    out: &mut [i32],
) -> Result<(), Error> {
    if x.len() < m.saturating_mul(k) || w.len() < n.saturating_mul(k) || out.len() < m.saturating_mul(n) {
        return Err(Error::format("gemm_s8: input or output slice too small"));
    }
    for mi in 0..m {
        gemv_s8_with(
            backend,
            &x[mi * k..mi * k + k],
            k,
            w,
            n,
            &mut out[mi * n..mi * n + n],
        )?;
    }
    Ok(())
}

/// `out[m_i, r] = sum_j x[m_i, j] * w[r, j]` with the active backend.
pub fn gemm_s8(x: &[i8], m: usize, k: usize, w: &[i8], n: usize, out: &mut [i32]) -> Result<(), Error> {
    gemm_s8_with(active_backend(), x, m, k, w, n, out)
}
