// SPDX-License-Identifier: Apache-2.0

//! Token throughput on synthetic weights with Qwen / Llama matrix shapes.
//!
//! One transformer layer of linear projections plus the LM head is filled with
//! valid random packed rings of the chosen code. For one token every weight
//! matrix is unpacked from the packed codes to INT8 and multiplied with an
//! INT8 activation vector (`gemv_s8`). Nothing is cached between tokens, so the
//! number is a kernel-throughput bound at model shapes, not an inference
//! engine number. No attention, KV cache, norms, sampling or real weights are
//! involved.

use std::time::Instant;

use fitq_rs::codes::{code_spec, Code, CodeSpec};
use fitq_rs::simd;

use crate::Rng;

pub struct ModelSpec {
    pub name: &'static str,
    pub hidden: usize,
    pub intermediate: usize,
    pub kv_dim: usize,
    pub layers: usize,
    pub vocab: usize,
}

/// Shapes from the published model configurations.
pub const MODELS: [ModelSpec; 2] = [
    ModelSpec {
        name: "qwen2.5-0.5b",
        hidden: 896,
        intermediate: 4864,
        kv_dim: 128,
        layers: 24,
        vocab: 151936,
    },
    ModelSpec {
        name: "llama-3-8b",
        hidden: 4096,
        intermediate: 14336,
        kv_dim: 1024,
        layers: 32,
        vocab: 128256,
    },
];

pub struct Timings {
    pub layer_unpack_ms: f64,
    pub layer_gemv_ms: f64,
    pub lm_unpack_ms: f64,
    pub lm_gemv_ms: f64,
    pub ms_per_token: f64,
    pub tok_per_s: f64,
    pub ms_per_token_cached: f64,
    pub tok_per_s_cached: f64,
    pub gbps_int8_weights: f64,
    pub int8_weight_bytes: u64,
    pub packed_weight_bytes: u64,
    pub repeats: usize,
}

struct Matrix {
    n: usize,
    k: usize,
    streams: Vec<u32>,
    w: Vec<i8>,
    out: Vec<i32>,
    x: Vec<i8>,
}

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

fn make_matrix(spec: &CodeSpec, n: usize, k: usize, rng: &mut Rng) -> Matrix {
    let nt = n / 16;
    let kt = k / 16;
    let mut streams = Vec::with_capacity(nt * kt * spec.words);
    for _ in 0..nt * kt {
        streams.extend(valid_ring(spec, 256, rng));
    }
    let x: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
    Matrix {
        n,
        k,
        streams,
        w: vec![0i8; n * k],
        out: vec![0i32; n],
        x,
    }
}

fn unpack_pass(spec: &CodeSpec, mats: &mut [Matrix]) {
    for m in mats.iter_mut() {
        simd::unpack_packed_matrix_i8(spec, &m.streams, m.n, m.k, &mut m.w).unwrap();
    }
    std::hint::black_box(&mats[0].w[mats[0].w.len() - 1]);
}

fn gemv_pass(mats: &mut [Matrix]) {
    for m in mats.iter_mut() {
        simd::gemv_s8(&m.x, m.k, &m.w, m.n, &mut m.out).unwrap();
    }
    std::hint::black_box(&mats[0].out[0]);
}

/// Measure unpack + GEMV for one layer and the LM head with `code`.
pub fn measure(model: &ModelSpec, code: Code, repeats: usize, rng: &mut Rng) -> Timings {
    let spec = code_spec(code);
    let (h, i, kv) = (model.hidden, model.intermediate, model.kv_dim);
    let defs: [(&str, usize, usize); 7] = [
        ("q_proj", h, h),
        ("k_proj", kv, h),
        ("v_proj", kv, h),
        ("o_proj", h, h),
        ("gate_proj", i, h),
        ("up_proj", i, h),
        ("down_proj", h, i),
    ];
    let mut layer: Vec<Matrix> = defs
        .iter()
        .map(|&(_, n, k)| make_matrix(spec, n, k, rng))
        .collect();
    let mut lm = [make_matrix(spec, model.vocab, h, rng)];

    // Warm-up (also fills the caches with the synthetic data).
    unpack_pass(spec, &mut layer);
    gemv_pass(&mut layer);
    unpack_pass(spec, &mut lm);
    gemv_pass(&mut lm);

    let (mut best_lu, mut best_lg, mut best_mu, mut best_mg) =
        (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    for _ in 0..repeats {
        let t = Instant::now();
        unpack_pass(spec, &mut layer);
        let dt = t.elapsed().as_secs_f64();
        if dt < best_lu {
            best_lu = dt;
        }
        let t = Instant::now();
        gemv_pass(&mut layer);
        let dt = t.elapsed().as_secs_f64();
        if dt < best_lg {
            best_lg = dt;
        }
        let t = Instant::now();
        unpack_pass(spec, &mut lm);
        let dt = t.elapsed().as_secs_f64();
        if dt < best_mu {
            best_mu = dt;
        }
        let t = Instant::now();
        gemv_pass(&mut lm);
        let dt = t.elapsed().as_secs_f64();
        if dt < best_mg {
            best_mg = dt;
        }
    }

    let layer_unpack_ms = best_lu * 1e3;
    let layer_gemv_ms = best_lg * 1e3;
    let lm_unpack_ms = best_mu * 1e3;
    let lm_gemv_ms = best_mg * 1e3;
    let ms_per_token = model.layers as f64 * (layer_unpack_ms + layer_gemv_ms) + lm_unpack_ms + lm_gemv_ms;

    let mut int8_weight_bytes: u64 = 0;
    let mut packed_weight_bytes: u64 = 0;
    for &(_, n, k) in &defs {
        int8_weight_bytes += (n * k) as u64 * model.layers as u64;
        packed_weight_bytes += (n / 16 * (k / 16) * spec.words) as u64 * 4 * model.layers as u64;
    }
    let lm_vals = (model.vocab * h) as u64;
    int8_weight_bytes += lm_vals;
    packed_weight_bytes += (model.vocab / 16 * (h / 16) * spec.words) as u64 * 4;
    let gbps_int8_weights = int8_weight_bytes as f64 / (ms_per_token / 1e3) / 1e9;
    // Second mode: INT8 weights stay resident, only the GEMV runs per token.
    let ms_per_token_cached = model.layers as f64 * layer_gemv_ms + lm_gemv_ms;

    Timings {
        layer_unpack_ms,
        layer_gemv_ms,
        lm_unpack_ms,
        lm_gemv_ms,
        ms_per_token,
        tok_per_s: 1e3 / ms_per_token,
        ms_per_token_cached,
        tok_per_s_cached: 1e3 / ms_per_token_cached,
        gbps_int8_weights,
        int8_weight_bytes,
        packed_weight_bytes,
        repeats,
    }
}
