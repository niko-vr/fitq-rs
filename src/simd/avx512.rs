// SPDX-License-Identifier: Apache-2.0

//! x86_64 AVX-512 (F + BW + VL) kernels. Every kernel is bit-identical to the
//! scalar reference in [`crate::simd::scalar`].
//!
//! Runtime dispatch checks `is_x86_feature_detected!("avx512f")`,
//! `"avx512bw"` and `"avx512vl"` before any of these functions is called.

use core::arch::x86_64::*;

use crate::codes::{fine_lanes, window_at, CodeSpec, Family, K0, K1};
use crate::simd::scalar::decode_step;
use crate::simd::ring_parts;

/// Unpack a validated ring into `out` (`nvals` bytes); see
/// [`crate::simd::avx2::unpack_ring`].
///
/// # Safety
/// The ring must be validated with [`CodeSpec::ring_pad_bits_zero`], `out`
/// must have room for `nvals` bytes, and the CPU must support AVX-512
/// F + BW + VL.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
pub unsafe fn unpack_ring(spec: &CodeSpec, words: &[u32], nvals: usize, out: *mut u8, xor80: bool) {
    let (coarse, fine, ns, b_bits) = ring_parts(spec, words, nvals);
    let k0p = _mm512_setr_epi32(
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
    );
    let k1p = _mm512_setr_epi32(
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
    );
    let m0303 = _mm512_set1_epi32(0x0303_0303);
    let m0f0f = _mm512_set1_epi32(0x0F0F_0F0F);
    let scv = _mm512_set1_epi32(spec.sc as i32);
    let dv = _mm512_set1_epi32(spec.delta as i32);
    let x80 = _mm512_set1_epi32(0x8080_8080u32 as i32);
    let split = spec.is_split();
    let flip = xor80 && spec.needs_signed_i8_xor();

    macro_rules! combine {
        ($cw:expr, $fl:expr) => {{
            let mut v: __m512i = $cw;
            if split {
                v = _mm512_add_epi32(_mm512_mullo_epi32(v, scv), _mm512_mullo_epi32($fl, dv));
            }
            if flip {
                v = _mm512_xor_si512(v, x80);
            }
            v
        }};
    }
    macro_rules! neg15 {
        ($x:expr) => {{
            let x: __m512i = $x;
            _mm512_sub_epi32(x, _mm512_slli_epi32::<4>(x))
        }};
    }
    macro_rules! store_v8 {
        ($q0:expr, $q1:expr, $t:expr, $out:expr) => {{
            let lo = _mm512_unpacklo_epi32($q0, $q1);
            let hi = _mm512_unpackhi_epi32($q0, $q1);
            let idx_a = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
            let idx_b = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
            let a = _mm512_permutex2var_epi32(lo, idx_a, hi);
            let b = _mm512_permutex2var_epi32(lo, idx_b, hi);
            _mm512_storeu_si512($out.add(8 * $t) as *mut __m512i, a);
            _mm512_storeu_si512($out.add(8 * $t + 64) as *mut __m512i, b);
        }};
    }

    let mut t0 = 0usize;
    // Window start bit for step t: ((t + 1) * ks_c + b_bits - l) % b_bits,
    // advanced incrementally to avoid a division per step.
    let mut win = (spec.ks_c + b_bits - spec.l) % b_bits;
    while t0 + 16 <= ns {
        let mut st = [0u32; 16];
        let mut fla = [0u32; 16];
        for i in 0..16 {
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
        let state = _mm512_loadu_si512(st.as_ptr() as *const __m512i);
        let flv = _mm512_loadu_si512(fla.as_ptr() as *const __m512i);
        let a = _mm512_mullo_epi32(state, k0p);
        let b = _mm512_mullo_epi32(state, k1p);
        match spec.family {
            Family::V16Lin | Family::V16Tern => {
                let s = if matches!(spec.family, Family::V16Lin) {
                    a
                } else {
                    _mm512_sub_epi32(
                        a,
                        _mm512_and_si512(_mm512_srli_epi32::<1>(a), _mm512_set1_epi32(0x5555_5555)),
                    )
                };
                let q0 = _mm512_and_si512(s, m0303);
                let q1 = _mm512_and_si512(_mm512_srli_epi32::<2>(s), m0303);
                let q2 = _mm512_and_si512(_mm512_srli_epi32::<4>(s), m0303);
                let q3 = _mm512_and_si512(_mm512_srli_epi32::<6>(s), m0303);
                let lo01 = _mm512_unpacklo_epi32(q0, q1);
                let hi01 = _mm512_unpackhi_epi32(q0, q1);
                let lo23 = _mm512_unpacklo_epi32(q2, q3);
                let hi23 = _mm512_unpackhi_epi32(q2, q3);
                let s0 = _mm512_unpacklo_epi64(lo01, lo23);
                let s1 = _mm512_unpackhi_epi64(lo01, lo23);
                let s2 = _mm512_unpacklo_epi64(hi01, hi23);
                let s3 = _mm512_unpackhi_epi64(hi01, hi23);
                let base = out.add(16 * t0);
                macro_rules! st4 {
                    ($v:expr, $o:expr) => {{
                        _mm_storeu_si128(base.add($o) as *mut __m128i, _mm512_castsi512_si128($v));
                        _mm_storeu_si128(base.add($o + 64) as *mut __m128i, _mm512_extracti32x4_epi32::<1>($v));
                        _mm_storeu_si128(base.add($o + 128) as *mut __m128i, _mm512_extracti32x4_epi32::<2>($v));
                        _mm_storeu_si128(base.add($o + 192) as *mut __m128i, _mm512_extracti32x4_epi32::<3>($v));
                    }};
                }
                st4!(s0, 0);
                st4!(s1, 16);
                st4!(s2, 32);
                st4!(s3, 48);
            }
            Family::U4V8 => {
                let q0 = combine!(_mm512_and_si512(a, m0f0f), flv);
                let q1 = combine!(_mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f0f), flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 if spec.v == 8 => {
                let cw0 = _mm512_add_epi32(a, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f0f)));
                let cw1 = _mm512_add_epi32(b, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(b), m0f0f)));
                let q0 = combine!(cw0, flv);
                let q1 = combine!(cw1, flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 => {
                let cw = _mm512_add_epi32(a, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f0f)));
                let q0 = combine!(cw, flv);
                _mm512_storeu_si512(out.add(4 * t0) as *mut __m512i, q0);
            }
            Family::Q3 => {
                let cw = _mm512_add_epi32(
                    _mm512_add_epi32(a, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f0f))),
                    _mm512_and_si512(b, m0f0f),
                );
                let q0 = combine!(cw, flv);
                _mm512_storeu_si512(out.add(4 * t0) as *mut __m512i, q0);
            }
            Family::Q4 => {
                let cw = _mm512_add_epi32(
                    _mm512_add_epi32(a, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f0f))),
                    _mm512_add_epi32(b, neg15!(_mm512_and_si512(_mm512_srli_epi32::<4>(b), m0f0f))),
                );
                let q0 = combine!(cw, flv);
                _mm512_storeu_si512(out.add(4 * t0) as *mut __m512i, q0);
            }
        }
        t0 += 16;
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
/// CPU must support AVX-512 F + BW + VL.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
pub unsafe fn dequant16(centre: f32, unit: f32, s_row: f32, q: *const u8, dst: *mut f32) {
    let bytes = _mm_loadu_si128(q as *const __m128i);
    let qf = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
    let cv = _mm512_set1_ps(centre);
    let uv = _mm512_set1_ps(unit);
    let sv = _mm512_set1_ps(s_row);
    let out = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(qf, cv), uv), sv);
    _mm512_storeu_ps(dst, out);
}

/// Block-128 A8 quantization, bit-identical to the scalar reference.
///
/// # Safety
/// `k % 128 == 0`, `x` has `m * k` floats, `q_out` `m * k` bytes, `scale_out`
/// and `sum_out` `m * (k / 128)` entries, and the CPU must support AVX-512
/// F + BW + VL.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
pub unsafe fn a8_quantize_block128(
    x: &[f32],
    m: usize,
    k: usize,
    q_out: &mut [i8],
    scale_out: &mut [f32],
    sum_out: &mut [i32],
) {
    let nb = k / 128;
    let absmask = _mm512_set1_epi32(0x7FFF_FFFF);
    let lo = _mm512_set1_ps(-127.0);
    let hi = _mm512_set1_ps(127.0);
    let zero = _mm512_setzero_ps();
    for row in 0..m {
        for b in 0..nb {
            let base = row * k + b * 128;
            let xs = x.as_ptr().add(base);
            let mut vmax = _mm512_setzero_ps();
            for i in 0..8 {
                let v = _mm512_loadu_ps(xs.add(i * 16));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), absmask));
                vmax = _mm512_max_ps(av, vmax);
            }
            let mut lanes = [0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), vmax);
            let mut amax = 0f32;
            for &v in &lanes {
                if v > amax {
                    amax = v;
                }
            }
            if amax < 1e-8 {
                amax = 1e-8;
            }
            let s_inv = 127.0f32 / amax;
            let sv = _mm512_set1_ps(s_inv);
            let mut sumv = _mm512_setzero_si512();
            for c in 0..8 {
                let xv = _mm512_loadu_ps(xs.add(c * 16));
                let scaled = _mm512_mul_ps(xv, sv);
                let r = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(scaled);
                let r = _mm512_min_ps(_mm512_max_ps(r, lo), hi);
                let nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(scaled, scaled);
                let r = _mm512_mask_blend_ps(nan, r, zero);
                let v = _mm512_cvtps_epi32(r);
                sumv = _mm512_add_epi32(sumv, v);
                let bytes = _mm512_cvtsepi32_epi8(v);
                _mm_storeu_si128(q_out.as_mut_ptr().add(base + c * 16) as *mut __m128i, bytes);
            }
            let mut sl = [0i32; 16];
            _mm512_storeu_si512(sl.as_mut_ptr() as *mut __m512i, sumv);
            let mut total = 0i32;
            for &v in &sl {
                total = total.wrapping_add(v);
            }
            scale_out[row * nb + b] = amax / 127.0f32;
            sum_out[row * nb + b] = total;
        }
    }
}

/// `out[r] = sum_j x[j] * w[r * k + j]`, signed INT8 x signed INT8 -> exact
/// `i32`.
///
/// # Safety
/// `x.len() >= k`, `w.len() >= n * k`, `out.len() >= n`, and the CPU must
/// support AVX-512 F + BW + VL.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl")]
pub unsafe fn gemv_s8(x: &[i8], k: usize, w: &[i8], n: usize, out: &mut [i32]) {
    let one = _mm512_set1_epi16(1);
    for r in 0..n {
        let wp = w.as_ptr().add(r * k);
        let mut acc = _mm512_setzero_si512();
        let mut j = 0usize;
        while j + 64 <= k {
            let xv = _mm512_loadu_si512(x.as_ptr().add(j) as *const __m512i);
            let wv = _mm512_loadu_si512(wp.add(j) as *const __m512i);
            let xl = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(xv));
            let xh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(xv));
            let wl = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(wv));
            let wh = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(wv));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_mullo_epi16(xl, wl), one));
            acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_mullo_epi16(xh, wh), one));
            j += 64;
        }
        let mut tmp = [0i32; 16];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc);
        let mut total = 0i32;
        for &v in &tmp {
            total = total.wrapping_add(v);
        }
        while j < k {
            total = total.wrapping_add((*x.get_unchecked(j) as i32).wrapping_mul(*wp.add(j) as i32));
            j += 1;
        }
        *out.get_unchecked_mut(r) = total;
    }
}
