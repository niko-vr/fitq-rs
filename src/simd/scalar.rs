// SPDX-License-Identifier: Apache-2.0

//! Scalar reference kernels. The ring step decoder here is the same bit
//! arithmetic as [`crate::codes::CodeSpec::decode_ring`], written per step so
//! the SIMD kernels can hand their tail steps to it.

use crate::codes::{fine_lanes, window_bits, CodeSpec, Family, K0, K1};
use crate::error::Error;

/// Decode one ring of `nvals` values with the scalar code path.
pub fn unpack_ring_u8(spec: &CodeSpec, words: &[u32], nvals: usize, out: &mut [u8]) -> Result<(), Error> {
    spec.decode_ring(words, nvals, out)
}

/// Decode one ring of `nvals` values into signed INT8: `q` for codes with
/// `q_max <= 127`, `q ^ 0x80` (`q - 128`) for `fq5`, `fq5p5`, `fq6`.
pub fn unpack_ring_i8(spec: &CodeSpec, words: &[u32], nvals: usize, out: &mut [i8]) -> Result<(), Error> {
    let mut buf = [0u8; 256];
    spec.decode_ring(words, nvals, &mut buf[..nvals])?;
    let flip = spec.needs_signed_i8_xor();
    for i in 0..nvals {
        out[i] = if flip { (buf[i] ^ 0x80) as i8 } else { buf[i] as i8 };
    }
    Ok(())
}

/// Decode step `t` of a validated ring into `out[t * v .. t * v + v]`.
///
/// # Safety
/// `out` must be valid for writes of `ns * spec.v` bytes and `coarse` /
/// `fine` must be the validated ring slices for `ns` steps.
#[inline]
pub(crate) unsafe fn decode_step(
    spec: &CodeSpec,
    coarse: &[u32],
    fine: &[u32],
    b_bits: usize,
    t: usize,
    out: *mut u8,
    xor80: bool,
) {
    let state = window_bits(coarse, b_bits, t, spec.ks_c, spec.l);
    let ph = t & 3;
    let a = state.wrapping_mul(K0[ph]);
    let b = state.wrapping_mul(K1[ph]);
    let fl = if spec.is_split() { fine_lanes(fine, t, spec.f_bits) } else { 0 };
    let base = t * spec.v;
    let flip = if xor80 { 0x8080_8080u32 } else { 0 };
    let split = spec.is_split();

    macro_rules! quad {
        ($at:expr, $cw:expr) => {{
            let cw: u32 = $cw;
            let bytes = if split {
                let mut v = 0u32;
                let mut e = 0;
                while e < 4 {
                    let c = (cw >> (8 * e)) & 0xFF;
                    let f = (fl >> (8 * e)) & 0xFF;
                    let q = (spec.sc * c + spec.delta * f) & 0xFF;
                    v |= q << (8 * e);
                    e += 1;
                }
                v
            } else {
                cw
            };
            let bytes = bytes ^ flip;
            core::ptr::copy_nonoverlapping(bytes.to_le_bytes().as_ptr(), out.add($at), 4);
        }};
    }

    match spec.family {
        Family::V16Lin => {
            for q in 0..4 {
                quad!(base + 4 * q, (a >> (2 * q)) & 0x0303_0303);
            }
        }
        Family::V16Tern => {
            let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
            for q in 0..4 {
                quad!(base + 4 * q, (s >> (2 * q)) & 0x0303_0303);
            }
        }
        Family::U4V8 => {
            quad!(base, a & 0x0F0F_0F0F);
            quad!(base + 4, (a >> 4) & 0x0F0F_0F0F);
        }
        Family::Q2 => {
            let cw0 = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
            quad!(base, cw0);
            if spec.v == 8 {
                let cw1 = b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F));
                quad!(base + 4, cw1);
            }
        }
        Family::Q3 => {
            let cw = a
                .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                .wrapping_add(b & 0x0F0F_0F0F);
            quad!(base, cw);
        }
        Family::Q4 => {
            let cw = a
                .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                .wrapping_add(b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F)));
            quad!(base, cw);
        }
    }
}

/// Pairwise multiply-add for `i8` slices: `sum_j x[j] * w[j]` in `i32`.
pub fn dot_s8(x: &[i8], w: &[i8]) -> i32 {
    let mut acc = 0i32;
    for j in 0..x.len() {
        acc = acc.wrapping_add((x[j] as i32).wrapping_mul(w[j] as i32));
    }
    acc
}
