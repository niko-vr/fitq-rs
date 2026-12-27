// SPDX-License-Identifier: Apache-2.0

//! x86_64 AVX2 kernels. Every kernel is bit-identical to the scalar reference
//! in [`crate::simd::scalar`] (and [`crate::decode`] / [`crate::codes`]).
//!
//! Runtime dispatch checks `is_x86_feature_detected!("avx2")` before any of
//! these functions is called.

use core::arch::x86_64::*;

use crate::codes::{fine_lanes, window_at, CodeSpec, Family, K0, K1};
use crate::simd::scalar::decode_step;
use crate::simd::ring_parts;

/// Unpack a validated ring into `out` (`nvals` bytes). With `xor80` and a code
/// whose `q_max > 127`, each byte is XORed with `0x80` (signed INT8 form).
///
/// # Safety
/// The ring must be validated with [`CodeSpec::ring_pad_bits_zero`], `out`
/// must have room for `nvals` bytes, and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn unpack_ring(spec: &CodeSpec, words: &[u32], nvals: usize, out: *mut u8, xor80: bool) {
    let (coarse, fine, ns, b_bits) = ring_parts(spec, words, nvals);
    let k0p = _mm256_setr_epi32(
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
        K0[0] as i32, K0[1] as i32, K0[2] as i32, K0[3] as i32,
    );
    let k1p = _mm256_setr_epi32(
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
        K1[0] as i32, K1[1] as i32, K1[2] as i32, K1[3] as i32,
    );
    let m0303 = _mm256_set1_epi32(0x0303_0303);
    let m0f0f = _mm256_set1_epi32(0x0F0F_0F0F);
    let scv = _mm256_set1_epi32(spec.sc as i32);
    let dv = _mm256_set1_epi32(spec.delta as i32);
    let x80 = _mm256_set1_epi32(0x8080_8080u32 as i32);
    let split = spec.is_split();
    let flip = xor80 && spec.needs_signed_i8_xor();

    macro_rules! combine {
        ($cw:expr, $fl:expr) => {{
            let mut v: __m256i = $cw;
            if split {
                v = _mm256_add_epi32(_mm256_mullo_epi32(v, scv), _mm256_mullo_epi32($fl, dv));
            }
            if flip {
                v = _mm256_xor_si256(v, x80);
            }
            v
        }};
    }
    macro_rules! neg15 {
        ($x:expr) => {{
            let x: __m256i = $x;
            _mm256_sub_epi32(x, _mm256_slli_epi32::<4>(x))
        }};
    }
    macro_rules! store_v8 {
        ($q0:expr, $q1:expr, $t:expr, $out:expr) => {{
            let lo = _mm256_unpacklo_epi32($q0, $q1);
            let hi = _mm256_unpackhi_epi32($q0, $q1);
            let a = _mm256_permute2x128_si256::<0x20>(lo, hi);
            let b = _mm256_permute2x128_si256::<0x31>(lo, hi);
            _mm256_storeu_si256($out.add(8 * $t) as *mut __m256i, a);
            _mm256_storeu_si256($out.add(8 * $t + 32) as *mut __m256i, b);
        }};
    }

    let mut t0 = 0usize;
    // Window start bit for step t: ((t + 1) * ks_c + b_bits - l) % b_bits,
    // advanced incrementally to avoid a division per step.
    let mut win = (spec.ks_c + b_bits - spec.l) % b_bits;
    while t0 + 8 <= ns {
        let mut st = [0u32; 8];
        let mut fla = [0u32; 8];
        for i in 0..8 {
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
        let state = _mm256_loadu_si256(st.as_ptr() as *const __m256i);
        let flv = _mm256_loadu_si256(fla.as_ptr() as *const __m256i);
        let a = _mm256_mullo_epi32(state, k0p);
        let b = _mm256_mullo_epi32(state, k1p);
        match spec.family {
            Family::V16Lin | Family::V16Tern => {
                let s = if matches!(spec.family, Family::V16Lin) {
                    a
                } else {
                    _mm256_sub_epi32(
                        a,
                        _mm256_and_si256(_mm256_srli_epi32::<1>(a), _mm256_set1_epi32(0x5555_5555)),
                    )
                };
                let q0 = _mm256_and_si256(s, m0303);
                let q1 = _mm256_and_si256(_mm256_srli_epi32::<2>(s), m0303);
                let q2 = _mm256_and_si256(_mm256_srli_epi32::<4>(s), m0303);
                let q3 = _mm256_and_si256(_mm256_srli_epi32::<6>(s), m0303);
                let lo01 = _mm256_unpacklo_epi32(q0, q1);
                let hi01 = _mm256_unpackhi_epi32(q0, q1);
                let lo23 = _mm256_unpacklo_epi32(q2, q3);
                let hi23 = _mm256_unpackhi_epi32(q2, q3);
                let s0 = _mm256_unpacklo_epi64(lo01, lo23);
                let s1 = _mm256_unpackhi_epi64(lo01, lo23);
                let s2 = _mm256_unpacklo_epi64(hi01, hi23);
                let s3 = _mm256_unpackhi_epi64(hi01, hi23);
                let base = out.add(16 * t0);
                _mm_storeu_si128(base as *mut __m128i, _mm256_castsi256_si128(s0));
                _mm_storeu_si128(base.add(16) as *mut __m128i, _mm256_castsi256_si128(s1));
                _mm_storeu_si128(base.add(32) as *mut __m128i, _mm256_castsi256_si128(s2));
                _mm_storeu_si128(base.add(48) as *mut __m128i, _mm256_castsi256_si128(s3));
                _mm_storeu_si128(base.add(64) as *mut __m128i, _mm256_extracti128_si256::<1>(s0));
                _mm_storeu_si128(base.add(80) as *mut __m128i, _mm256_extracti128_si256::<1>(s1));
                _mm_storeu_si128(base.add(96) as *mut __m128i, _mm256_extracti128_si256::<1>(s2));
                _mm_storeu_si128(base.add(112) as *mut __m128i, _mm256_extracti128_si256::<1>(s3));
            }
            Family::U4V8 => {
                let q0 = combine!(_mm256_and_si256(a, m0f0f), flv);
                let q1 = combine!(_mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f0f), flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 if spec.v == 8 => {
                let cw0 = _mm256_add_epi32(a, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f0f)));
                let cw1 = _mm256_add_epi32(b, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(b), m0f0f)));
                let q0 = combine!(cw0, flv);
                let q1 = combine!(cw1, flv);
                store_v8!(q0, q1, t0, out);
            }
            Family::Q2 => {
                let cw = _mm256_add_epi32(a, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f0f)));
                let q0 = combine!(cw, flv);
                _mm256_storeu_si256(out.add(4 * t0) as *mut __m256i, q0);
            }
            Family::Q3 => {
                let cw = _mm256_add_epi32(
                    _mm256_add_epi32(a, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f0f))),
                    _mm256_and_si256(b, m0f0f),
                );
                let q0 = combine!(cw, flv);
                _mm256_storeu_si256(out.add(4 * t0) as *mut __m256i, q0);
            }
            Family::Q4 => {
                let cw = _mm256_add_epi32(
                    _mm256_add_epi32(a, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(a), m0f0f))),
                    _mm256_add_epi32(b, neg15!(_mm256_and_si256(_mm256_srli_epi32::<4>(b), m0f0f))),
                );
                let q0 = combine!(cw, flv);
                _mm256_storeu_si256(out.add(4 * t0) as *mut __m256i, q0);
            }
        }
        t0 += 8;
    }
    while t0 < ns {
        decode_step(spec, coarse, fine, b_bits, t0, out, flip);
        t0 += 1;
    }
}

/// `((q as f32 - centre) * unit) * s_row` for 16 `q` bytes, without FMA
/// contraction (the scalar operation order has three separate roundings).
///
/// # Safety
/// `q` must point to 16 readable bytes, `dst` to 16 writable floats, and the
/// CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn dequant16(centre: f32, unit: f32, s_row: f32, q: *const u8, dst: *mut f32) {
    let bytes = _mm_loadu_si128(q as *const __m128i);
    let cv = _mm256_set1_ps(centre);
    let uv = _mm256_set1_ps(unit);
    let sv = _mm256_set1_ps(s_row);
    let vlo = _mm256_cvtepu8_epi32(bytes);
    let vhi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(bytes));
    let flo = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(vlo), cv), uv), sv);
    let fhi = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(vhi), cv), uv), sv);
    _mm256_storeu_ps(dst, flo);
    _mm256_storeu_ps(dst.add(8), fhi);
}

/// Block-128 A8 quantization, bit-identical to the scalar reference.
///
/// # Safety
/// `k % 128 == 0`, `x` has `m * k` floats, `q_out` `m * k` bytes, `scale_out`
/// and `sum_out` `m * (k / 128)` entries, and the CPU must support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn a8_quantize_block128(
    x: &[f32],
    m: usize,
    k: usize,
    q_out: &mut [i8],
    scale_out: &mut [f32],
    sum_out: &mut [i32],
) {
    let nb = k / 128;
    let sign = _mm256_set1_ps(-0.0);
    let lo = _mm256_set1_ps(-127.0);
    let hi = _mm256_set1_ps(127.0);
    let zero = _mm256_setzero_ps();
    let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for row in 0..m {
        for b in 0..nb {
            let base = row * k + b * 128;
            let xs = x.as_ptr().add(base);
            let mut vmax = _mm256_setzero_ps();
            for i in 0..16 {
                let v = _mm256_loadu_ps(xs.add(i * 8));
                let av = _mm256_andnot_ps(sign, v);
                vmax = _mm256_max_ps(av, vmax);
            }
            let mut lanes = [0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), vmax);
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
            let sv = _mm256_set1_ps(s_inv);
            let mut sumv = _mm256_setzero_si256();
            for c in 0..4 {
                let mut iv = [_mm256_setzero_si256(); 4];
                for (j, slot) in iv.iter_mut().enumerate() {
                    let xv = _mm256_loadu_ps(xs.add(c * 32 + j * 8));
                    let scaled = _mm256_mul_ps(xv, sv);
                    let r = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(scaled);
                    let r = _mm256_min_ps(_mm256_max_ps(r, lo), hi);
                    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(scaled, scaled);
                    let r = _mm256_blendv_ps(r, zero, nan);
                    let v = _mm256_cvtps_epi32(r);
                    sumv = _mm256_add_epi32(sumv, v);
                    *slot = v;
                }
                let p01 = _mm256_packs_epi32(iv[0], iv[1]);
                let p23 = _mm256_packs_epi32(iv[2], iv[3]);
                let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), idx);
                _mm256_storeu_si256(q_out.as_mut_ptr().add(base + c * 32) as *mut __m256i, bytes);
            }
            let mut sl = [0i32; 8];
            _mm256_storeu_si256(sl.as_mut_ptr() as *mut __m256i, sumv);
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
/// support AVX2.
#[target_feature(enable = "avx2")]
pub unsafe fn gemv_s8(x: &[i8], k: usize, w: &[i8], n: usize, out: &mut [i32]) {
    let one = _mm256_set1_epi16(1);
    for r in 0..n {
        let wp = w.as_ptr().add(r * k);
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut j = 0usize;
        while j + 32 <= k {
            let xv = _mm256_loadu_si256(x.as_ptr().add(j) as *const __m256i);
            let wv = _mm256_loadu_si256(wp.add(j) as *const __m256i);
            let xl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(xv));
            let xh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(xv));
            let wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(wv));
            let wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(wv));
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_mullo_epi16(xl, wl), one));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_mullo_epi16(xh, wh), one));
            j += 32;
        }
        let acc = _mm256_add_epi32(acc0, acc1);
        let mut tmp = [0i32; 8];
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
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
