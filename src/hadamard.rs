// SPDX-License-Identifier: Apache-2.0

//! Normalized Sylvester Hadamard blocks and the original-basis unrotation
//! `W = diag(s_out) blockdiag(H_b_out) W_tilde blockdiag(H_b_in) diag(s_in)`
//! computed in FP64 and rounded once to FP32 (FORMAT.md section 1.3).

use alloc::vec;
use alloc::vec::Vec;

use crate::math::sqrt_f64;

/// In-place FWHT of one block of `b` FP64 values (Sylvester butterflies).
/// The caller divides by `sqrt(b)` after all butterflies of the block.
#[inline]
pub fn fwht_block_f64(block: &mut [f64]) {
    let b = block.len();
    debug_assert!(b.is_power_of_two());
    let mut h = 1;
    while h < b {
        let mut i = 0;
        while i < b {
            for j in 0..h {
                let u = block[i + j];
                let v = block[i + j + h];
                block[i + j] = u + v;
                block[i + j + h] = u - v;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

/// FWHT of every block of `b` along one row, then divide by `sqrt(b)`.
fn fwht_row(row: &mut [f64], b: usize) {
    let inv = sqrt_f64(b as f64);
    for chunk in row.chunks_exact_mut(b) {
        fwht_block_f64(chunk);
        for x in chunk.iter_mut() {
            *x /= inv;
        }
    }
}

/// Normalized FWHT along the last axis of a row-major `[rows, cols]` FP64
/// matrix, in blocks of `b` (divides each block by `sqrt(b)`).
pub fn fwht_rows_f64(x: &mut [f64], rows: usize, cols: usize, b: usize) {
    debug_assert!(cols.is_multiple_of(b));
    for r in 0..rows {
        fwht_row(&mut x[r * cols..(r + 1) * cols], b);
    }
}

/// Same as [`fwht_rows_f64`] but on FP32 values: widen to FP64, transform,
/// round back to FP32. Matches `had_b(x.astype(f64)).astype(f32)`.
pub fn fwht_rows_f32(x: &[f32], rows: usize, cols: usize, b: usize) -> Vec<f32> {
    let mut buf = vec![0f64; rows * cols];
    for (dst, src) in buf.iter_mut().zip(x) {
        *dst = *src as f64;
    }
    fwht_rows_f64(&mut buf, rows, cols, b);
    buf.into_iter().map(|v| v as f32).collect()
}

/// Apply `diag(sign)` along columns to a row-major FP64 matrix.
fn apply_col_signs(x: &mut [f64], rows: usize, cols: usize, signs: &[u8]) {
    for r in 0..rows {
        let row = &mut x[r * cols..(r + 1) * cols];
        for (v, s) in row.iter_mut().zip(signs) {
            if *s != 0 {
                *v = -*v;
            }
        }
    }
}

/// Unrotate a rotated-basis FP32 matrix `[rows, cols]` back to the original
/// basis. `sig_in` holds the input sign bits (`cols` long, required when
/// `rot_in > 1`), `sig_out` the output sign bits (`rows` long, required when
/// `rot_out > 1`). The transform runs in FP64 and rounds once to FP32.
pub fn unrotate(
    w_tilde: &[f32],
    rows: usize,
    cols: usize,
    rot_in: usize,
    sig_in: Option<&[u8]>,
    rot_out: usize,
    sig_out: Option<&[u8]>,
) -> Vec<f32> {
    let mut x: Vec<f64> = w_tilde.iter().map(|&v| v as f64).collect();
    if rot_in > 1 {
        fwht_rows_f64(&mut x, rows, cols, rot_in);
        if let Some(s) = sig_in {
            apply_col_signs(&mut x, rows, cols, s);
        }
    }
    if rot_out > 1 {
        // Transform along the row axis in blocks of `rot_out`: butterflies
        // across rows, then divide by sqrt(rot_out).
        let inv = sqrt_f64(rot_out as f64);
        let mut start = 0;
        while start < rows {
            let end = start + rot_out;
            let mut h = 1;
            while h < rot_out {
                let mut base = start;
                while base < end {
                    for j in 0..h {
                        let r0 = base + j;
                        let r1 = base + j + h;
                        let (a_off, b_off) = (r0 * cols, r1 * cols);
                        for c in 0..cols {
                            let u = x[a_off + c];
                            let v = x[b_off + c];
                            x[a_off + c] = u + v;
                            x[b_off + c] = u - v;
                        }
                    }
                    base += 2 * h;
                }
                h *= 2;
            }
            for r in start..end {
                for c in 0..cols {
                    x[r * cols + c] /= inv;
                }
            }
            start += rot_out;
        }
        if let Some(s) = sig_out {
            for r in 0..rows {
                if r < s.len() && s[r] != 0 {
                    for c in 0..cols {
                        x[r * cols + c] = -x[r * cols + c];
                    }
                }
            }
        }
    }
    x.into_iter().map(|v| v as f32).collect()
}

/// Unrotate a batch row vector `y_rot` `[rows, cols]` where the output side is
/// transformed along `cols` in blocks of `rot_out` and multiplied by
/// `sig_out`. Used by the block-128 A8 epilogue in the end-to-end check
/// (`y_a8 = FWHT(y_rot_a8, rot_out) * s_out`).
pub fn fwht_out_rows_f64(y_rot: &[f32], rows: usize, cols: usize, rot_out: usize) -> Vec<f64> {
    let mut buf: Vec<f64> = y_rot.iter().map(|&v| v as f64).collect();
    fwht_rows_f64(&mut buf, rows, cols, rot_out);
    buf
}
