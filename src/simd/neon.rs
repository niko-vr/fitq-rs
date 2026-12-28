// SPDX-License-Identifier: Apache-2.0

//! aarch64 NEON (Advanced SIMD) kernels. Every kernel is bit-identical to the
//! scalar reference in [`crate::simd::scalar`].
//!
//! Runtime dispatch checks `is_aarch64_feature_detected!("neon")` before any
//! of these functions is called.

use core::arch::aarch64::*;

use crate::codes::{fine_lanes, window_at, CodeSpec, Family, K0, K1};
use crate::simd::scalar::decode_step;
use crate::simd::ring_parts;

/// Unpack a validated ring into `out` (`nvals` bytes); see
/// [`crate::simd::avx2::unpack_ring`] for the contract.
///
/// # Safety
/// The ring must be validated with [`CodeSpec::ring_pad_bits_zero`], `out`
/// must have room for `nvals` bytes, and the CPU must support NEON.
#[target_feature(enable = "neon")]
pub unsafe fn unpack_ring(spec: &CodeSpec, words: &[u32], nvals: usize, out: *mut u8, xor80: bool) {
    let (coarse, fine, ns, b_bits) = ring_parts(spec, words, nvals);
    let k0 = vld1q_u32(K0.as_ptr());
    let k1 = vld1q_u32(K1.as_ptr());
    let m0303 = vdupq_n_u32(0x0303_0303);
    let m0f0f = vdupq_n_u32(0x0F0F_0F0F);
    let scv = vdupq_n_u32(spec.sc);
    let dv = vdupq_n_u32(spec.delta);
    let x80 = vdupq_n_u32(0x8080_8080);
    let split = spec.is_split();
    let flip = xor80 && spec.needs_signed_i8_xor();

    macro_rules! combine {
        ($cw:expr, $fl:expr) => {{
            let mut v: uint32x4_t = $cw;
            if split {
                v = vaddq_u32(vmulq_u32(v, scv), vmulq_u32($fl, dv));
            }
            if flip {
                v = veorq_u32(v, x80);
            }
            v
        }};
    }
    macro_rules! neg15 {
        ($x:expr) => {{
            let x: uint32x4_t = $x;
            vsubq_u32(x, vshlq_n_u32::<4>(x))
        }};
    }
    macro_rules! store_v8 {
        ($q0:expr, $q1:expr, $t:expr, $out:expr) => {{
            let lo = vzip1q_u32($q0, $q1);
            let hi = vzip2q_u32($q0, $q1);
            vst1q_u8($out.add(8 * $t), vreinterpretq_u8_u32(lo));
            vst1q_u8($out.add(8 * $t + 16), vreinterpretq_u8_u32(hi));
        }};
    }

    let mut t0 = 0usize;
    // Window start bit for step t: ((t + 1) * ks_c + b_bits - l) % b_bits,
    // advanced incrementally to avoid a division per step.
    let mut win = (spec.ks_c + b_bits - spec.l) % b_bits;
    while t0 + 4 <= ns {
        let mut st = [0u32; 4];
        let mut fla = [0u32; 4];
        for i in 0..4 {
            let t = t0 + i;
            st[i] = window_at(coarse, b_bits, win, spec.l);
            win += spec.ks_c;
            if win >= b_bits {
                win -= b_bits;
            }
            if split {
                fla[i] = fine_lanes(fine, t, spec.f_bits);
            }
        }
        let state = vld1q_u32(st.as_ptr());
        let flv = vld1q_u32(fla.as_ptr());
        let a = vmulq_u32(state, k0);
        let b = vmulq_u32(state, k1);
        match spec.family {
            Family::V16Lin | Family::V16Tern => {
                let s = if matches!(spec.family, Family::V16Lin) {
                    a
                } else {
                    vsubq_u32(a, vandq_u32(vshrq_n_u32::<1>(a), vdupq_n_u32(0x5555_5555)))
                };
                let q0 = vandq_u32(s, m0303);
                let q1 = vandq_u32(vshrq_n_u32::<2>(s), m0303);
                let q2 = vandq_u32(vshrq_n_u32::<4>(s), m0303);
                let q3 = vandq_u32(vshrq_n_u32::<6>(s), m0303);
                let a0 = vreinterpretq_u64_u32(vtrn1q_u32(q0, q1));
                let a1 = vreinterpretq_u64_u32(vtrn2q_u32(q0, q1));
                let b0 = vreinterpretq_u64_u32(vtrn1q_u32(q2, q3));
                let b1 = vreinterpretq_u64_u32(vtrn2q_u32(q2, q3));
                let r0 = vtrn1q_u64(a0, b0);
                let r1 = vtrn1q_u64(a1, b1);
                let r2 = vtrn2q_u64(a0, b0);
                let r3 = vtrn2q_u64(a1, b1);
                let base = out.add(16 * t0);
                vst1q_u8(base, vreinterpretq_u8_u64(r0));
                vst1q_u8(base.add(16), vreinterpretq_u8_u64(r1));
                vst1q_u8(base.add(32), vreinterpretq_u8_u64(r2));
                vst1q_u8(base.add(48), vreinterpretq_u8_u64(r3));
            }
            Family::U4V8 => {
                let q0 = combine!(vandq_u32(a, m0f0f), flv);
                let q1 = combine!(vandq_u32(vshrq_n_u32::<4>(a), m0f0f), flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 if spec.v == 8 => {
                let cw0 = vaddq_u32(a, neg15!(vandq_u32(vshrq_n_u32::<4>(a), m0f0f)));
                let cw1 = vaddq_u32(b, neg15!(vandq_u32(vshrq_n_u32::<4>(b), m0f0f)));
                let q0 = combine!(cw0, flv);
                let q1 = combine!(cw1, flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 => {
                let cw = vaddq_u32(a, neg15!(vandq_u32(vshrq_n_u32::<4>(a), m0f0f)));
                let q0 = combine!(cw, flv);
                vst1q_u8(out.add(4 * t0), vreinterpretq_u8_u32(q0));
            }
            Family::Q3 => {
                let cw = vaddq_u32(
                    vaddq_u32(a, neg15!(vandq_u32(vshrq_n_u32::<4>(a), m0f0f))),
                    vandq_u32(b, m0f0f),
                );
                let q0 = combine!(cw, flv);
                vst1q_u8(out.add(4 * t0), vreinterpretq_u8_u32(q0));
            }
            Family::Q4 => {
                let cw = vaddq_u32(
                    vaddq_u32(a, neg15!(vandq_u32(vshrq_n_u32::<4>(a), m0f0f))),
                    vaddq_u32(b, neg15!(vandq_u32(vshrq_n_u32::<4>(b), m0f0f))),
                );
                let q0 = combine!(cw, flv);
                vst1q_u8(out.add(4 * t0), vreinterpretq_u8_u32(q0));
            }
        }
        t0 += 4;
    }
    while t0 < ns {
        decode_step(spec, coarse, fine, b_bits, t0, out, flip);
        t0 += 1;
    }
}

/// `((q as f32 - centre) * unit) * s_row` for 16 `q` bytes, without FMA
/// contraction.
///
/// # Safety
/// `q` must point to 16 readable bytes, `dst` to 16 writable floats, and the
/// CPU must support NEON.
#[target_feature(enable = "neon")]
pub unsafe fn dequant16(centre: f32, unit: f32, s_row: f32, q: *const u8, dst: *mut f32) {
    let cv = vdupq_n_f32(centre);
    let uv = vdupq_n_f32(unit);
    let sv = vdupq_n_f32(s_row);
    let bytes = vld1q_u8(q);
    let lo = vmovl_u8(vget_low_u8(bytes));
    let hi = vmovl_u8(vget_high_u8(bytes));
    let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)));
    let q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo)));
    let q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)));
    let q3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi)));
    let f0 = vmulq_f32(vmulq_f32(vsubq_f32(q0, cv), uv), sv);
    let f1 = vmulq_f32(vmulq_f32(vsubq_f32(q1, cv), uv), sv);
    let f2 = vmulq_f32(vmulq_f32(vsubq_f32(q2, cv), uv), sv);
    let f3 = vmulq_f32(vmulq_f32(vsubq_f32(q3, cv), uv), sv);
    vst1q_f32(dst, f0);
    vst1q_f32(dst.add(4), f1);
    vst1q_f32(dst.add(8), f2);
    vst1q_f32(dst.add(12), f3);
}

/// Block-128 A8 quantization, bit-identical to the scalar reference.
///
/// # Safety
/// `k % 128 == 0`, `x` has `m * k` floats, `q_out` `m * k` bytes, `scale_out`
/// and `sum_out` `m * (k / 128)` entries, and the CPU must support NEON.
#[target_feature(enable = "neon")]
pub unsafe fn a8_quantize_block128(
    x: &[f32],
    m: usize,
    k: usize,
    q_out: &mut [i8],
    scale_out: &mut [f32],
    sum_out: &mut [i32],
) {
    let nb = k / 128;
    let lo = vdupq_n_f32(-127.0);
    let hi = vdupq_n_f32(127.0);
    for row in 0..m {
        for b in 0..nb {
            let base = row * k + b * 128;
            let xs = x.as_ptr().add(base);
            let mut vmax = vdupq_n_f32(0.0);
            for i in 0..32 {
                let v = vld1q_f32(xs.add(i * 4));
                let av = vabsq_f32(v);
                // Scalar `if a > amax` ignores NaN lanes. AArch64 FMAX
                // propagates NaN, so use FMAXNM to match the scalar amax.
                vmax = vmaxnmq_f32(av, vmax);
            }
            let mut amax = vmaxvq_f32(vmax);
            if amax.is_nan() || amax < 0.0 {
                amax = 0.0;
            }
            if amax < 1e-8 {
                amax = 1e-8;
            }
            let s_inv = 127.0f32 / amax;
            let sv = vdupq_n_f32(s_inv);
            let mut acc = vdupq_n_s32(0);
            for c in 0..16 {
                let xv0 = vld1q_f32(xs.add(c * 8));
                let xv1 = vld1q_f32(xs.add(c * 8 + 4));
                let scaled0 = vmulq_f32(xv0, sv);
                let r0 = vminq_f32(vmaxq_f32(vrndnq_f32(scaled0), lo), hi);
                let iv0 = vandq_s32(
                    vcvtq_s32_f32(r0),
                    vreinterpretq_s32_u32(vceqq_f32(scaled0, scaled0)),
                );
                let scaled1 = vmulq_f32(xv1, sv);
                let r1 = vminq_f32(vmaxq_f32(vrndnq_f32(scaled1), lo), hi);
                let iv1 = vandq_s32(
                    vcvtq_s32_f32(r1),
                    vreinterpretq_s32_u32(vceqq_f32(scaled1, scaled1)),
                );
                acc = vaddq_s32(acc, vaddq_s32(iv0, iv1));
                let n16 = vcombine_s16(vmovn_s32(iv0), vmovn_s32(iv1));
                let n8 = vmovn_s16(n16);
                vst1_s8(q_out.as_mut_ptr().add(base + c * 8), n8);
            }
            scale_out[row * nb + b] = amax / 127.0f32;
            sum_out[row * nb + b] = vaddvq_s32(acc);
        }
    }
}

/// `out[r] = sum_j x[j] * w[r * k + j]`, signed INT8 x signed INT8 -> exact
/// `i32`.
///
/// # Safety
/// `x.len() >= k`, `w.len() >= n * k`, `out.len() >= n`, and the CPU must
/// support NEON.
#[target_feature(enable = "neon")]
pub unsafe fn gemv_s8(x: &[i8], k: usize, w: &[i8], n: usize, out: &mut [i32]) {
    for r in 0..n {
        let wp = w.as_ptr().add(r * k);
        let mut acc = vdupq_n_s32(0);
        let mut j = 0usize;
        while j + 16 <= k {
            let xv = vld1q_s8(x.as_ptr().add(j));
            let wv = vld1q_s8(wp.add(j));
            let xl = vmovl_s8(vget_low_s8(xv));
            let xh = vmovl_s8(vget_high_s8(xv));
            let wl = vmovl_s8(vget_low_s8(wv));
            let wh = vmovl_s8(vget_high_s8(wv));
            acc = vpadalq_s16(acc, vmulq_s16(xl, wl));
            acc = vpadalq_s16(acc, vmulq_s16(xh, wh));
            j += 16;
        }
        let mut total = vaddvq_s32(acc);
        while j < k {
            total = total.wrapping_add((*x.get_unchecked(j) as i32).wrapping_mul(*wp.add(j) as i32));
            j += 1;
        }
        *out.get_unchecked_mut(r) = total;
    }
}
