// SPDX-License-Identifier: Apache-2.0

//! Value decoding for every FITQ 2.0 storage kind: `packed`, `plain8`,
//! `int8row`, `packedrow`, `exact`, `signs`, and the block-128 dynamic INT8
//! activation quantizer `A8` (FORMAT.md sections 1.3, 2 and 4).

use alloc::vec;
use alloc::vec::Vec;

use crate::codes::{CodeSpec, K0, K1};
use crate::error::Error;
use crate::fp;
use crate::hadamard;
use crate::math::round_ties_even_f32;

/// Exact FP32 dequantization chain for trellis codes:
/// `w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)`.
#[inline]
pub fn q_to_weight_value(q: u8, centre: f32, unit: f32, s_row: f32) -> f32 {
    ((q as f32 - centre) * unit) * s_row
}

/// Dequantize one ring/row of `q` values with one row scale.
pub fn q_row_to_weight(q: &[u8], spec: &CodeSpec, unit: f32, s_row: f32, out: &mut [f32]) {
    for (dst, &q) in out.iter_mut().zip(q) {
        *dst = q_to_weight_value(q, spec.centre, unit, s_row);
    }
}

/// Decode the `packed` streams `[K/16, N/16, W]` of an `[N, K]` matrix into
/// the rotated-basis FP32 weights. When `q_out` is given, the unsigned code
/// values `[N, K]` are written there too.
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
    if out_rot.len() != n * k {
        return Err(Error::format("packed matrix: output slice has the wrong size"));
    }
    let mut tile_q = [0u8; 256];
    for k_tile in 0..kt {
        for n_tile in 0..nt {
            let w0 = (k_tile * nt + n_tile) * spec.words;
            let words = &streams[w0..w0 + spec.words];
            // Full 256-value ring: every tile is one ring.
            decode_full(spec, words, &mut tile_q)?;
            for r in 0..16 {
                let row = n_tile * 16 + r;
                let sr = s_row[row];
                let dst_row = row * k + k_tile * 16;
                let src = r * 16;
                for c in 0..16 {
                    let qv = tile_q[src + c];
                    if let Some(q) = q_out.as_deref_mut() {
                        q[dst_row + c] = qv;
                    }
                    out_rot[dst_row + c] = ((qv as f32 - spec.centre) * unit) * sr;
                }
            }
        }
    }
    Ok(())
}

/// Decode one full 256-value ring into `out[..256]`.
fn decode_full(spec: &CodeSpec, words: &[u32], out: &mut [u8; 256]) -> Result<(), Error> {
    if words.len() != spec.words {
        return Err(Error::format(alloc::format!(
            "{}: full ring needs {} words, got {}",
            spec.name,
            spec.words,
            words.len()
        )));
    }
    spec.decode_ring(words, 256, out)
}

/// `plain8` matrix `[N, K]`: `w_tilde = s_row * (fp32(u) - 128)`.
pub fn decode_plain8_matrix(
    u8_bytes: &[u8],
    n: usize,
    k: usize,
    s_row: &[f32],
    out_rot: &mut [f32],
) -> Result<(), Error> {
    if u8_bytes.len() != n * k || out_rot.len() != n * k || s_row.len() != n {
        return Err(Error::format("plain8 matrix: wrong byte/slice size"));
    }
    for r in 0..n {
        let sr = s_row[r];
        let row = &u8_bytes[r * k..(r + 1) * k];
        for c in 0..k {
            out_rot[r * k + c] = sr * (row[c] as f32 - 128.0);
        }
    }
    Ok(())
}

/// `int8row` table `[R, d]`: `w = fp32(scale) * (fp32(u) - 128)`.
pub fn decode_int8row(
    u8_bytes: &[u8],
    r: usize,
    d: usize,
    scales: &[f32],
    mut q_out: Option<&mut [u8]>,
    out: &mut [f32],
) -> Result<(), Error> {
    if u8_bytes.len() != r * d || scales.len() != r || out.len() != r * d {
        return Err(Error::format("int8row table: wrong slice size"));
    }
    for row in 0..r {
        let sc = scales[row];
        for col in 0..d {
            let u = u8_bytes[row * d + col];
            if let Some(q) = q_out.as_deref_mut() {
                q[row * d + col] = u;
            }
            out[row * d + col] = sc * (u as f32 - 128.0);
        }
    }
    Ok(())
}

/// `packedrow` table `[R, d]`: each row is `floor(d / 256)` full 256-value
/// pieces of `W` words plus an optional tail ring, decoded as `packed` with
/// `s_row := fp32(scale)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_packedrow(
    spec: &CodeSpec,
    streams: &[u32],
    r: usize,
    d: usize,
    unit: f32,
    scales: &[f32],
    mut q_out: Option<&mut [u8]>,
    out: &mut [f32],
) -> Result<(), Error> {
    let rw = spec.row_words(d);
    if streams.len() != r * rw || scales.len() != r || out.len() != r * d {
        return Err(Error::format("packedrow table: wrong slice size"));
    }
    let nfull = d / 256;
    let tail = d % 256;
    let (tail_wc, tail_wf) = if tail > 0 {
        spec.ring_words(tail / spec.v)
    } else {
        (0, 0)
    };
    let mut buf = [0u8; 256];
    let mut tail_buf = [0u8; 256];
    for row in 0..r {
        let sc = scales[row];
        let wrow = &streams[row * rw..(row + 1) * rw];
        let orow = &mut out[row * d..(row + 1) * d];
        for piece in 0..nfull {
            let words = &wrow[piece * spec.words..(piece + 1) * spec.words];
            decode_full(spec, words, &mut buf)?;
            let base = piece * 256;
            for c in 0..256 {
                let qv = buf[c];
                if let Some(q) = q_out.as_deref_mut() {
                    q[row * d + base + c] = qv;
                }
                orow[base + c] = q_to_weight_value(qv, spec.centre, unit, sc);
            }
        }
        if tail > 0 {
            let words = &wrow[nfull * spec.words..nfull * spec.words + tail_wc + tail_wf];
            spec.decode_ring(words, tail, &mut tail_buf)?;
            let base = nfull * 256;
            for c in 0..tail {
                let qv = tail_buf[c];
                if let Some(q) = q_out.as_deref_mut() {
                    q[row * d + base + c] = qv;
                }
                orow[base + c] = q_to_weight_value(qv, spec.centre, unit, sc);
            }
        }
    }
    Ok(())
}

/// Decode `signs` bits into FP32 values: bit 1 means `-1.0`, bit 0 means `+1.0`.
pub fn signs_to_f32(raw: &[u8], n: usize) -> Vec<f32> {
    fp::sign_bits(raw, n)
        .into_iter()
        .map(|b| if b != 0 { -1.0f32 } else { 1.0f32 })
        .collect()
}

/// Result of the block-128 dynamic INT8 activation quantizer.
#[derive(Clone, Debug, PartialEq)]
pub struct A8 {
    /// Quantized activations `[M, K]` as signed bytes in `-127..=127`.
    pub q: Vec<i8>,
    /// Per-row, per-block FP32 scale `amax / 127.0` (`[M, K / block]`).
    pub scale: Vec<f32>,
    /// Per-row, per-block sum of the quantized activations (`[M, K / block]`).
    pub block_sum: Vec<i32>,
}

/// Block-128 dynamic INT8 activation quantization, exact FP32 operation order
/// with ties-to-even rounding and a `1e-8` floor on `amax` (FORMAT.md section 4).
pub fn a8_quantize_block128(x_rot: &[f32], m: usize, k: usize, block: usize) -> Result<A8, Error> {
    if block == 0 || !k.is_multiple_of(block) || x_rot.len() != m * k {
        return Err(Error::format(alloc::format!(
            "A8: K={} is not divisible by block size {} or input has the wrong size",
            k, block
        )));
    }
    let nb = k / block;
    let mut out = A8 {
        q: vec![0i8; m * k],
        scale: vec![0f32; m * nb],
        block_sum: vec![0i32; m * nb],
    };
    for row in 0..m {
        for b in 0..nb {
            let xs = &x_rot[row * k + b * block..row * k + (b + 1) * block];
            let mut amax = 0f32;
            for &x in xs {
                let a = x.abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax < 1e-8 {
                amax = 1e-8;
            }
            let s_inv = 127.0f32 / amax;
            let mut sum: i32 = 0;
            for (i, &x) in xs.iter().enumerate() {
                let scaled = x * s_inv;
                let r = round_ties_even_f32(scaled).clamp(-127.0, 127.0) as i8;
                out.q[row * k + b * block + i] = r;
                sum += r as i32;
            }
            out.scale[row * nb + b] = amax / 127.0f32;
            out.block_sum[row * nb + b] = sum;
        }
    }
    Ok(out)
}

/// Block dot sums of quantized activations `x_q` `[M, K]` against unsigned
/// code values `q` `[R, K]`: `dot[m, r, b] = sum_{k in block b} x_q[m, k] * q[r, k]`.
pub fn block_dot_u8(
    x_q: &[i8],
    q: &[u8],
    m: usize,
    r: usize,
    k: usize,
    block: usize,
) -> Vec<i32> {
    let nb = k / block;
    let mut dot = vec![0i32; m * r * nb];
    for mi in 0..m {
        for ri in 0..r {
            for b in 0..nb {
                let mut acc: i32 = 0;
                let base = b * block;
                for i in 0..block {
                    acc += (x_q[mi * k + base + i] as i32) * (q[ri * k + base + i] as i32);
                }
                dot[(mi * r + ri) * nb + b] = acc;
            }
        }
    }
    dot
}

/// Signed-`i8` block dot sums: `q_s8 = (q ^ 0x80) as i8 = q - 128`, so
/// `dot_s8 = dot_u8 - 128 * block_sum`.
pub fn block_dot_s8_from_u8(dot_u8: &[i32], block_sum: &[i32], m: usize, nb: usize) -> Vec<i32> {
    let mut out = vec![0i32; dot_u8.len()];
    // Subtract 128 * block_sum[:, None, :].
    let rnb = dot_u8.len() / m;
    let r = rnb / nb;
    for mi in 0..m {
        for ri in 0..r {
            for b in 0..nb {
                let i = (mi * r + ri) * nb + b;
                out[i] = dot_u8[i] - 128 * block_sum[mi * nb + b];
            }
        }
    }
    out
}

/// Factored-centre epilogue for one code over `m` batch rows and `r` output
/// rows: returns `y_rot[m, r]` in FP32 (FORMAT.md section 2.2, computed in FP64
/// like the reference: `s_row * unit * (sum_b scale_b * dot - centre * sum_b scale_b * sum_a_b)`).
#[allow(clippy::too_many_arguments)]
pub fn factored_centre_epilogue(
    dot_u8: &[i32],
    x_scale: &[f32],
    x_block_sum: &[i32],
    s_row: &[f32],
    unit: f64,
    centre: f64,
    m: usize,
    r: usize,
    nb: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; m * r];
    for mi in 0..m {
        let mut weighted_sum_a = 0f64;
        for b in 0..nb {
            weighted_sum_a += (x_block_sum[mi * nb + b] as f64) * (x_scale[mi * nb + b] as f64);
        }
        for ri in 0..r {
            let mut weighted_acc = 0f64;
            for b in 0..nb {
                weighted_acc +=
                    (dot_u8[(mi * r + ri) * nb + b] as f64) * (x_scale[mi * nb + b] as f64);
            }
            let a = (s_row[ri] as f64) * unit;
            let inner = weighted_acc - centre * weighted_sum_a;
            y[mi * r + ri] = (a * inner) as f32;
        }
    }
    y
}

/// Apply the rotated output transform and output signs to `y_rot` `[M, N]`:
/// `y = FWHT(y_rot, rot_out) * s_out` in FP64, rounded once to FP32.
pub fn unrotate_output(
    y_rot: &[f32],
    m: usize,
    n: usize,
    rot_out: usize,
    sig_out: Option<&[u8]>,
) -> Vec<f32> {
    let mut buf = hadamard::fwht_out_rows_f64(y_rot, m, n, rot_out);
    for mi in 0..m {
        for ni in 0..n {
            if let Some(s) = sig_out {
                if ni < s.len() && s[ni] != 0 {
                    buf[mi * n + ni] = -buf[mi * n + ni];
                }
            }
        }
    }
    buf.into_iter().map(|v| v as f32).collect()
}

/// FP64 matrix product `y = x [M, K] * w^T [K, N]`, rounded once to FP32.
/// `w` is the original-basis weight matrix `[N, K]`; used for the `y_fp32`
/// reference of the end-to-end check.
pub fn matmul_f64_to_f32(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0f64;
            for ki in 0..k {
                acc += (x[mi * k + ki] as f64) * (w[ni * k + ki] as f64);
            }
            y[mi * n + ni] = acc as f32;
        }
    }
    y
}

/// Unrotate a decoded rotated-basis matrix `[rows, cols]` to the original
/// basis (wrapper over [`hadamard::unrotate`]).
pub fn unrotate_matrix(
    w_tilde: &[f32],
    rows: usize,
    cols: usize,
    rot_in: usize,
    sig_in: Option<&[u8]>,
    rot_out: usize,
    sig_out: Option<&[u8]>,
) -> Vec<f32> {
    hadamard::unrotate(w_tilde, rows, cols, rot_in, sig_in, rot_out, sig_out)
}

/// Reference check helper: the `s8 x s8` XOR identity for the three high-rate
/// codes, computed directly: `dot_s8[m, r, b] = sum x_q * (int8)(q ^ 0x80)`.
pub fn block_dot_s8_xor(
    x_q: &[i8],
    q: &[u8],
    m: usize,
    r: usize,
    k: usize,
    block: usize,
) -> Vec<i32> {
    let nb = k / block;
    let mut dot = vec![0i32; m * r * nb];
    for mi in 0..m {
        for ri in 0..r {
            for b in 0..nb {
                let mut acc: i32 = 0;
                let base = b * block;
                for i in 0..block {
                    let qs8 = (q[ri * k + base + i] ^ 0x80) as i8 as i32;
                    acc += (x_q[mi * k + base + i] as i32) * qs8;
                }
                dot[(mi * r + ri) * nb + b] = acc;
            }
        }
    }
    dot
}

/// Keep the unused-constant check honest: `K0`/`K1` are re-exported from the
/// code table so callers writing their own kernels use the same constants.
pub const HASH_CONSTANTS: ([u32; 4], [u32; 4]) = (K0, K1);
