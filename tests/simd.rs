// SPDX-License-Identifier: Apache-2.0

//! SIMD kernels vs scalar reference: every supported backend must produce
//! bit-identical output for ring unpack (u8 and INT8), packed matrix decode,
//! block-128 A8 quantization and INT8 GEMV/GEMM.

use fitq_rs::codes::{code_spec, CodeSpec, ALL_CODES};
use fitq_rs::decode::{a8_quantize_block128, decode_packed_matrix};
use fitq_rs::simd::{self, scalar, Backend};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    fn i8(&mut self) -> i8 {
        self.next_u32() as u8 as i8
    }
    fn f32(&mut self) -> f32 {
        // Uniform in [-1, 1).
        let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
        2.0 * u - 1.0
    }
}

/// Random words forming a valid ring of `nvals` values: every coarse and fine
/// pad bit is zero.
fn valid_ring(spec: &CodeSpec, nvals: usize, rng: &mut Rng) -> Vec<u32> {
    let ns = nvals / spec.v;
    let (wc, wf) = spec.ring_words(ns);
    let mut w: Vec<u32> = (0..wc + wf).map(|_| rng.next_u32()).collect();
    let cpad = 32 * wc - ns * spec.ks_c;
    if cpad > 0 {
        w[wc - 1] &= !((1u32 << cpad) - 1);
    }
    if spec.f_bits == 1 && ns % 8 == 4 {
        w[wc + wf - 1] &= !0xF0F0_F0F0;
    }
    if spec.f_bits == 3 && ns % 8 == 4 {
        w[wc + wf - 2] &= !0xC0C0_C0C0;
        w[wc + wf - 1] &= !0xC0C0_C0C0;
    }
    w
}

fn ring_sizes(spec: &CodeSpec, rng: &mut Rng) -> Vec<usize> {
    let mut out = Vec::new();
    for nvals in [32usize, 64, 96, 128, 160, 192, 224, 256] {
        let w = valid_ring(spec, nvals, rng);
        if spec.ring_pad_bits_zero(&w, nvals) {
            out.push(nvals);
        }
    }
    out
}

#[test]
fn backends_reported() {
    let active = simd::active_backend();
    let avail = simd::available_backends();
    println!("active backend: {} ({:?})", active.name(), active);
    println!("available backends: {:?}", avail.iter().map(|b| b.name()).collect::<Vec<_>>());
    assert!(avail.contains(&Backend::Scalar));
    assert!(avail.contains(&active));
    assert!(simd::is_supported(Backend::Scalar));
    for b in &avail {
        assert!(simd::is_supported(*b));
    }
}

#[test]
fn ring_unpack_matches_scalar_all_codes() {
    let mut rng = Rng(0x51A0_0001);
    let backends = simd::available_backends();
    let mut cases = 0usize;
    for &code in &ALL_CODES {
        let spec = code_spec(code);
        let sizes = ring_sizes(spec, &mut rng);
        assert!(!sizes.is_empty());
        for &nvals in &sizes {
            for _ in 0..3 {
                let words = valid_ring(spec, nvals, &mut rng);
                let mut want_u8 = vec![0u8; nvals];
                scalar::unpack_ring_u8(spec, &words, nvals, &mut want_u8).unwrap();
                let mut want_i8 = vec![0i8; nvals];
                scalar::unpack_ring_i8(spec, &words, nvals, &mut want_i8).unwrap();
                // The signed form is q for codes with q_max <= 127, q ^ 0x80 otherwise.
                for i in 0..nvals {
                    let expect = if spec.needs_signed_i8_xor() {
                        (want_u8[i] ^ 0x80) as i8
                    } else {
                        want_u8[i] as i8
                    };
                    assert_eq!(want_i8[i], expect, "{} scalar i8 form", spec.name);
                    if !spec.needs_signed_i8_xor() {
                        assert!(want_u8[i] as u32 <= spec.q_max());
                    }
                }
                for &b in &backends {
                    let mut got_u8 = vec![0u8; nvals];
                    simd::unpack_ring_u8_with(b, spec, &words, nvals, &mut got_u8).unwrap();
                    assert_eq!(
                        got_u8, want_u8,
                        "{} nvals={} backend={} unpack u8 differs",
                        spec.name, nvals, b.name()
                    );
                    let mut got_i8 = vec![0i8; nvals];
                    simd::unpack_ring_i8_with(b, spec, &words, nvals, &mut got_i8).unwrap();
                    assert_eq!(
                        got_i8, want_i8,
                        "{} nvals={} backend={} unpack i8 differs",
                        spec.name, nvals, b.name()
                    );
                    cases += 1;
                }
            }
        }
    }
    println!("ring unpack: {} code/size/backend comparisons bit-identical", cases);
}

#[test]
fn packed_matrix_decode_matches_scalar() {
    let mut rng = Rng(0x51A0_0002);
    let backends = simd::available_backends();
    for &code in &ALL_CODES {
        let spec = code_spec(code);
        for (n, k) in [(16usize, 16usize), (32, 64), (48, 32)] {
            let nt = n / 16;
            let kt = k / 16;
            let mut streams = Vec::new();
            for _ in 0..nt * kt {
                streams.extend(valid_ring(spec, 256, &mut rng));
            }
            let unit = 0.01 + 0.03 * rng.f32().abs();
            let s_row: Vec<f32> = (0..n).map(|i| 0.02 + 0.001 * i as f32).collect();
            let mut want_q = vec![0u8; n * k];
            let mut want_rot = vec![0f32; n * k];
            decode_packed_matrix(spec, &streams, n, k, unit, &s_row, Some(&mut want_q), &mut want_rot).unwrap();
            let mut want_i8 = vec![0i8; n * k];
            for i in 0..n * k {
                want_i8[i] = if spec.needs_signed_i8_xor() {
                    (want_q[i] ^ 0x80) as i8
                } else {
                    want_q[i] as i8
                };
            }
            for &b in &backends {
                // Full rotated-basis decode through the explicit backend.
                let mut got_q = vec![0u8; n * k];
                let mut got_rot = vec![0f32; n * k];
                let mut tile_q = [0u8; 256];
                for k_tile in 0..kt {
                    for n_tile in 0..nt {
                        let w0 = (k_tile * nt + n_tile) * spec.words;
                        simd::unpack_ring_u8_with(b, spec, &streams[w0..w0 + spec.words], 256, &mut tile_q).unwrap();
                        for r in 0..16 {
                            let row = n_tile * 16 + r;
                            for c in 0..16 {
                                let qv = tile_q[r * 16 + c];
                                got_q[row * k + k_tile * 16 + c] = qv;
                                got_rot[row * k + k_tile * 16 + c] =
                                    ((qv as f32 - spec.centre) * unit) * s_row[row];
                            }
                        }
                    }
                }
                assert_eq!(got_q, want_q, "{} {:?} {} q", spec.name, (n, k), b.name());
                assert_eq!(
                    got_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{} {:?} {} rotated f32",
                    spec.name,
                    (n, k),
                    b.name()
                );
                // The INT8 matrix unpack is the same q (with the signed XOR form).
                if b == simd::active_backend() {
                    let mut got_i8 = vec![0i8; n * k];
                    simd::unpack_packed_matrix_i8(spec, &streams, n, k, &mut got_i8).unwrap();
                    assert_eq!(got_i8, want_i8, "{} {:?} active backend i8 matrix", spec.name, (n, k));
                    let mut got_q2 = vec![0u8; n * k];
                    let mut got_rot2 = vec![0f32; n * k];
                    simd::decode_packed_matrix(spec, &streams, n, k, unit, &s_row, Some(&mut got_q2), &mut got_rot2)
                        .unwrap();
                    assert_eq!(got_q2, want_q, "{} {:?} active decode q", spec.name, (n, k));
                    assert_eq!(
                        got_rot2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want_rot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{} {:?} active decode rotated f32",
                        spec.name,
                        (n, k)
                    );
                }
            }
        }
    }
    println!("packed matrix decode: all codes match scalar bit-for-bit");
}

fn check_a8(backend: Backend, x: &[f32], m: usize, k: usize) {
    let want = a8_quantize_block128(x, m, k, 128).unwrap();
    let got = simd::a8_quantize_block128_with(backend, x, m, k, 128).unwrap();
    assert_eq!(got.q, want.q, "A8 q differs (backend {})", backend.name());
    assert_eq!(
        got.scale.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want.scale.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "A8 scale bits differ (backend {})",
        backend.name()
    );
    assert_eq!(got.block_sum, want.block_sum, "A8 block_sum differs (backend {})", backend.name());
}

#[test]
fn a8_quantize_matches_scalar() {
    let mut rng = Rng(0x51A0_0003);
    let backends = simd::available_backends();
    for &b in &backends {
        // Random blocks.
        for (m, k) in [(1usize, 128usize), (3, 256), (2, 640)] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.f32() * 10.0).collect();
            check_a8(b, &x, m, k);
        }
        // Edge blocks: zeros (1e-8 floor), tiny values, exact ties, saturation,
        // infinities and NaN.
        let mut x = vec![0f32; 5 * 128];
        // Block 0: all zeros.
        // Block 1: tiny values below the 1e-8 floor.
        for i in 0..128 {
            x[128 + i] = if i % 2 == 0 { 1e-12 } else { -3e-13 };
        }
        // Block 2: exact ties around +-n.5 scaled by 127 / amax.
        let amax = 127.0f32;
        for i in 0..128 {
            let v = (i as f32 - 64.0) + 0.5;
            x[256 + i] = v * amax / 127.0;
        }
        x[256 + 7] = amax;
        x[256 + 8] = -amax;
        // Block 3: saturation candidates and ties at the clamp boundary.
        for i in 0..128 {
            x[384 + i] = match i % 5 {
                0 => amax * 1.5,
                1 => -amax * 1.5,
                2 => amax * 126.5 / 127.0,
                3 => -amax * 126.5 / 127.0,
                _ => amax * ((i as f32) / 128.0),
            };
        }
        // Block 4: infinities and NaN mixed with finite values.
        for i in 0..128 {
            x[512 + i] = match i % 7 {
                0 => f32::INFINITY,
                1 => f32::NEG_INFINITY,
                2 => f32::NAN,
                3 => -0.0,
                _ => rng.f32(),
            };
        }
        check_a8(b, &x, 5, 128);
        // Block with only NaN and infinities.
        let mut y = vec![f32::NAN; 128];
        y[0] = f32::INFINITY;
        y[1] = f32::NEG_INFINITY;
        check_a8(b, &y, 1, 128);
    }
    println!("A8 block-128 quantize: bit-identical on random and edge inputs for {:?}", backends.iter().map(|b| b.name()).collect::<Vec<_>>());
}

#[test]
fn gemv_gemm_match_scalar() {
    let mut rng = Rng(0x51A0_0004);
    let backends = simd::available_backends();
    let mut cases = 0usize;
    for &k in &[1usize, 7, 15, 16, 31, 32, 33, 63, 64, 65, 96, 127, 128, 255, 1000] {
        for &n in &[1usize, 3, 8] {
            let x: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
            let w: Vec<i8> = (0..n * k).map(|_| rng.i8()).collect();
            let mut want = vec![0i32; n];
            for r in 0..n {
                want[r] = scalar::dot_s8(&x, &w[r * k..r * k + k]);
            }
            for &b in &backends {
                let mut got = vec![0i32; n];
                simd::gemv_s8_with(b, &x, k, &w, n, &mut got).unwrap();
                assert_eq!(got, want, "gemv k={} n={} backend={}", k, n, b.name());
                cases += 1;
            }
        }
    }
    // Extremes: -128 and 127 everywhere (largest products, no overflow at these sizes).
    let k = 512usize;
    let n = 4usize;
    let x = vec![-128i8; k];
    let w = vec![127i8; n * k];
    for &b in &backends {
        let mut got = vec![0i32; n];
        simd::gemv_s8_with(b, &x, k, &w, n, &mut got).unwrap();
        assert_eq!(got, vec![-128 * 127 * k as i32; n], "gemv extreme backend={}", b.name());
    }
    // GEMM: 3 rows of x.
    for &k in &[1usize, 31, 32, 64, 100] {
        let m = 3usize;
        let n = 5usize;
        let x: Vec<i8> = (0..m * k).map(|_| rng.i8()).collect();
        let w: Vec<i8> = (0..n * k).map(|_| rng.i8()).collect();
        let mut want = vec![0i32; m * n];
        for mi in 0..m {
            for r in 0..n {
                want[mi * n + r] = scalar::dot_s8(&x[mi * k..mi * k + k], &w[r * k..r * k + k]);
            }
        }
        for &b in &backends {
            let mut got = vec![0i32; m * n];
            simd::gemm_s8_with(b, &x, m, k, &w, n, &mut got).unwrap();
            assert_eq!(got, want, "gemm k={} backend={}", k, b.name());
        }
    }
    // Active-backend dispatchers agree too.
    let k = 64usize;
    let n = 2usize;
    let x: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
    let w: Vec<i8> = (0..n * k).map(|_| rng.i8()).collect();
    let mut got = vec![0i32; n];
    simd::gemv_s8(&x, k, &w, n, &mut got).unwrap();
    for r in 0..n {
        assert_eq!(got[r], scalar::dot_s8(&x, &w[r * k..r * k + k]));
    }
    println!("INT8 GEMV/GEMM: {} comparisons bit-identical", cases);
}
