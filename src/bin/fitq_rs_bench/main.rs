// SPDX-License-Identifier: Apache-2.0

//! CPU benchmark harness for fitq-rs. Writes `evidence/fitq_rs_cpu_bench.json`
//! (or the path given as the first argument) with measured numbers only:
//! unpack GB/s per code, block-128 A8 quantization, INT8 GEMV/GEMM, packed
//! matrix decode and token throughput on Qwen / Llama shaped matrices.
//!
//! Run with: `cargo run --release --bin fitq_rs_bench -- evidence/fitq_rs_cpu_bench.json`

mod model;
mod report;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use fitq_rs::codes::{code_spec, Code, CodeSpec, ALL_CODES};
use fitq_rs::decode::{a8_quantize_block128, decode_packed_matrix};
use fitq_rs::simd::{self, Backend};
use report::{DecodeRow, Machine, MatrixRow, Results, TokRow, UnpackRow, UnpackStat};

/// xorshift64*: deterministic pseudo-random data, no external crates.
pub struct Rng(u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    pub fn i8(&mut self) -> i8 {
        self.next_u32() as u8 as i8
    }
    pub fn f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / 16_777_216.0;
        2.0 * u - 1.0
    }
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

/// Best-of-`iters` wall time in seconds (one warm-up call first).
fn best(iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    let mut b = f64::INFINITY;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        let dt = t.elapsed().as_secs_f64();
        if dt < b {
            b = dt;
        }
    }
    b
}

fn bench_unpack(rng: &mut Rng, rng_name: &str, measured: &[Backend]) -> Vec<UnpackRow> {
    const RINGS: usize = 1024;
    let mut rows = Vec::new();
    for &code in &ALL_CODES {
        let spec = code_spec(code);
        let mut streams = Vec::with_capacity(RINGS * spec.words);
        for _ in 0..RINGS {
            streams.extend(valid_ring(spec, 256, rng));
        }
        let mut out = vec![0u8; RINGS * 256];
        let mut stats = Vec::new();
        for &b in measured {
            let dt = best(9, || {
                for r in 0..RINGS {
                    let w = &streams[r * spec.words..(r + 1) * spec.words];
                    simd::unpack_ring_u8_with(b, spec, w, 256, &mut out[r * 256..(r + 1) * 256]).unwrap();
                }
                std::hint::black_box(&out);
            });
            let vals = (RINGS * 256) as f64;
            stats.push(UnpackStat {
                backend: b.name(),
                ns_per_ring: dt * 1e9 / RINGS as f64,
                g_values_per_s: vals / dt / 1e9,
                packed_input_gbps: (RINGS * spec.words * 4) as f64 / dt / 1e9,
                int8_output_gbps: vals / dt / 1e9,
            });
        }
        let scalar = stats.iter().find(|s| s.backend == "scalar").unwrap();
        let fast = stats.iter().find(|s| s.backend == rng_name).unwrap();
        let speedup = if fast.backend == "scalar" { 1.0 } else { fast.g_values_per_s / scalar.g_values_per_s };
        rows.push(UnpackRow {
            code: spec.name,
            words_per_ring: spec.words,
            stats,
            speedup_g_values: speedup,
        });
    }
    rows
}

fn bench_gemv(measured: &[Backend], rng: &mut Rng) -> (usize, usize, usize, Vec<(&'static str, MatrixRow)>) {
    let (n, k) = (4096usize, 4096usize);
    let reps = 5usize;
    let w: Vec<i8> = (0..n * k).map(|_| rng.i8()).collect();
    let x: Vec<i8> = (0..k).map(|_| rng.i8()).collect();
    let mut out = vec![0i32; n];
    let mut rows = Vec::new();
    let mut reference = vec![0i32; n];
    for &b in measured {
        let iters = if b == Backend::Scalar { reps } else { 15 };
        let dt = best(iters, || {
            simd::gemv_s8_with(b, &x, k, &w, n, &mut out).unwrap();
            std::hint::black_box(out.as_slice());
        });
        if b == Backend::Scalar {
            reference.copy_from_slice(&out);
        } else {
            assert_eq!(out, reference, "gemv_s8 {} differs from scalar", b.name());
        }
        rows.push((
            b.name(),
            MatrixRow {
                ms: dt * 1e3,
                gbps: (n * k) as f64 / dt / 1e9,
                gops: (2 * n * k) as f64 / dt / 1e9,
            },
        ));
    }
    (n, k, reps, rows)
}

fn bench_gemm(measured: &[Backend], rng: &mut Rng) -> (usize, usize, usize, usize, Vec<(&'static str, MatrixRow)>) {
    let (m, n, k) = (16usize, 4096usize, 4096usize);
    let reps = 3usize;
    let w: Vec<i8> = (0..n * k).map(|_| rng.i8()).collect();
    let x: Vec<i8> = (0..m * k).map(|_| rng.i8()).collect();
    let mut out = vec![0i32; m * n];
    let mut rows = Vec::new();
    let mut reference = vec![0i32; m * n];
    for &b in measured {
        let iters = if b == Backend::Scalar { reps } else { 9 };
        let dt = best(iters, || {
            simd::gemm_s8_with(b, &x, m, k, &w, n, &mut out).unwrap();
            std::hint::black_box(out.as_slice());
        });
        if b == Backend::Scalar {
            reference.copy_from_slice(&out);
        } else {
            assert_eq!(out, reference, "gemm_s8 {} differs from scalar", b.name());
        }
        rows.push((
            b.name(),
            MatrixRow {
                ms: dt * 1e3,
                gbps: (n * k) as f64 / dt / 1e9,
                gops: (2 * m * n * k) as f64 / dt / 1e9,
            },
        ));
    }
    (m, n, k, reps, rows)
}

fn bench_a8(measured: &[Backend], rng: &mut Rng) -> (usize, usize, Vec<(&'static str, MatrixRow)>) {
    let (m, k) = (256usize, 512usize);
    let x: Vec<f32> = (0..m * k).map(|_| rng.f32() * 4.0).collect();
    let mut rows = Vec::new();
    let mut reference = a8_quantize_block128(&x, m, k, 128).unwrap();
    for &b in measured {
        let iters = if b == Backend::Scalar { 15 } else { 41 };
        let dt = best(iters, || {
            let a = simd::a8_quantize_block128_with(b, &x, m, k, 128).unwrap();
            std::hint::black_box(&a.q);
        });
        let got = simd::a8_quantize_block128_with(b, &x, m, k, 128).unwrap();
        assert_eq!(got.q, reference.q, "A8 {} differs from scalar", b.name());
        assert_eq!(got.block_sum, reference.block_sum);
        reference = got;
        rows.push((
            b.name(),
            MatrixRow {
                ms: dt * 1e3,
                gbps: (m * k * 4) as f64 / dt / 1e9,
                gops: 0.0,
            },
        ));
    }
    (m, k, rows)
}

fn bench_decode_matrix(rng: &mut Rng) -> Vec<DecodeRow> {
    let n = 1024usize;
    let k = 1024usize;
    let mut rows = Vec::new();
    for code in [Code::Fq4, Code::Fq6] {
        let spec = code_spec(code);
        let tiles = (n / 16) * (k / 16);
        let mut streams = Vec::with_capacity(tiles * spec.words);
        for _ in 0..tiles {
            streams.extend(valid_ring(spec, 256, rng));
        }
        let unit = f32::from_bits(spec.default_unit_bits);
        let s_row: Vec<f32> = (0..n).map(|i| 0.04 + i as f32 * 1e-6).collect();
        let mut out_s = vec![0f32; n * k];
        let mut out_v = vec![0f32; n * k];
        decode_packed_matrix(spec, &streams, n, k, unit, &s_row, None, &mut out_s).unwrap();
        let backend = simd::active_backend();
        if backend == Backend::Scalar {
            out_v.copy_from_slice(&out_s);
        } else {
            simd::decode_packed_matrix(spec, &streams, n, k, unit, &s_row, None, &mut out_v).unwrap();
        }
        assert_eq!(
            out_s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "decode_packed_matrix {} differs from scalar",
            spec.name
        );
        let dt_s = best(5, || {
            decode_packed_matrix(spec, &streams, n, k, unit, &s_row, None, &mut out_s).unwrap();
            std::hint::black_box(&out_s);
        });
        let dt_v = if backend == Backend::Scalar {
            dt_s
        } else {
            best(9, || {
                simd::decode_packed_matrix(spec, &streams, n, k, unit, &s_row, None, &mut out_v).unwrap();
                std::hint::black_box(&out_v);
            })
        };
        rows.push(DecodeRow {
            code: spec.name,
            scalar_ms: dt_s * 1e3,
            simd_ms: dt_v * 1e3,
            scalar_gbps: (n * k * 4) as f64 / dt_s / 1e9,
            simd_gbps: (n * k * 4) as f64 / dt_v / 1e9,
            speedup: dt_s / dt_v,
        });
    }
    rows
}

fn read_machine() -> Machine {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let mut cpu_model = String::from("unknown");
    let mut flags = Vec::new();
    for line in cpuinfo.lines() {
        if let Some(v) = line.strip_prefix("model name") {
            if let Some(v) = v.split(':').nth(1) {
                cpu_model = v.trim().to_string();
            }
        }
        if let Some(v) = line.strip_prefix("flags") {
            if flags.is_empty() {
                if let Some(v) = v.split(':').nth(1) {
                    flags = v.split_whitespace().map(|s| s.to_string()).collect();
                }
            }
        }
    }
    let rustc = std::process::Command::new("rustc")
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown (rustc not found on PATH at run time)".to_string());
    let generated_utc = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            format!("epoch:{}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
        });
    Machine {
        cpu_model,
        flags,
        logical_cpus: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        arch: std::env::consts::ARCH,
        rustc,
        generated_utc,
    }
}

fn main() {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "evidence/fitq_rs_cpu_bench.json".to_string());
    let m = read_machine();
    let active = simd::active_backend();
    let available = simd::available_backends();
    let measured = available.clone();
    // On aarch64 neither AVX-512 nor the "not aarch64" NEON note is pushed.
    #[allow(unused_mut)]
    let mut not_executed: Vec<&'static str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    if !simd::is_supported(Backend::Avx512) {
        not_executed.push("avx512");
    }
    #[cfg(not(target_arch = "aarch64"))]
    not_executed.push("neon");

    let mut rng = Rng(0x000B_0E00_0154);

    println!("fitq-rs bench: {} on {} (active backend: {})", m.rustc, m.cpu_model, active.name());
    println!("measuring unpack ...");
    let unpack = bench_unpack(&mut rng, active.name(), &measured);
    println!("measuring decode_packed_matrix ...");
    let decode = bench_decode_matrix(&mut rng);
    println!("measuring A8 block-128 quantize ...");
    let (a8_m, a8_k, a8_rows) = bench_a8(&measured, &mut rng);
    println!("measuring GEMV/GEMM ...");
    let (gv_n, gv_k, gv_reps, gemv_rows) = bench_gemv(&measured, &mut rng);
    let (gm_m, gm_n, gm_k, gm_reps, gemm_rows) = bench_gemm(&measured, &mut rng);
    println!("measuring token throughput on synthetic Qwen / Llama shapes ...");
    let mut tok_rows = Vec::new();
    for (mi, ms) in model::MODELS.iter().enumerate() {
        for (ci, code) in [Code::Fq4, Code::Fq5p5].iter().enumerate() {
            let repeats = if mi == 1 { 2 } else { 4 };
            let mut model_rng = Rng(0x0B0E_2000 + (mi as u64) * 16 + ci as u64);
            let t = model::measure(ms, *code, repeats, &mut model_rng);
            println!(
                "  {} {}: {:.2} ms/token, {:.1} tok/s",
                ms.name,
                code.name(),
                t.ms_per_token,
                t.tok_per_s
            );
            tok_rows.push((ms, *code, t));
        }
    }

    let scalar_a8 = a8_rows.iter().find(|(b, _)| *b == "scalar").unwrap().1.ms;
    let active_a8 = a8_rows.iter().find(|(b, _)| *b == active.name()).unwrap().1.ms;
    let scalar_gv = gemv_rows.iter().find(|(b, _)| *b == "scalar").unwrap().1.ms;
    let active_gv = gemv_rows.iter().find(|(b, _)| *b == active.name()).unwrap().1.ms;
    let scalar_gm = gemm_rows.iter().find(|(b, _)| *b == "scalar").unwrap().1.ms;
    let active_gm = gemm_rows.iter().find(|(b, _)| *b == active.name()).unwrap().1.ms;
    let tokens: Vec<TokRow> = tok_rows
        .iter()
        .map(|(ms, code, t)| {
            let spec = code_spec(*code);
            TokRow {
                model: ms.name,
                hidden: ms.hidden,
                intermediate: ms.intermediate,
                kv_dim: ms.kv_dim,
                layers: ms.layers,
                vocab: ms.vocab,
                code: spec.name,
                bpw: spec.bpw,
                repeats: t.repeats,
                layer_unpack_ms: t.layer_unpack_ms,
                layer_gemv_ms: t.layer_gemv_ms,
                lm_unpack_ms: t.lm_unpack_ms,
                lm_gemv_ms: t.lm_gemv_ms,
                ms_per_token: t.ms_per_token,
                tok_per_s: t.tok_per_s,
                ms_per_token_cached: t.ms_per_token_cached,
                tok_per_s_cached: t.tok_per_s_cached,
                int8_weight_bytes: t.int8_weight_bytes,
                packed_weight_bytes: t.packed_weight_bytes,
                gbps_int8_weights: t.gbps_int8_weights,
            }
        })
        .collect();

    let results = Results {
        machine: m,
        active: active.name(),
        available: available.iter().map(|b| b.name()).collect(),
        measured: measured.iter().map(|b| b.name()).collect(),
        not_executed,
        unpack,
        decode,
        a8_m,
        a8_k,
        a8_rows,
        a8_speedup: scalar_a8 / active_a8,
        gv_n,
        gv_k,
        gv_reps,
        gemv_rows,
        gemv_speedup: scalar_gv / active_gv,
        gm_m,
        gm_n,
        gm_k,
        gm_reps,
        gemm_rows,
        gemm_speedup: scalar_gm / active_gm,
        tokens,
    };
    let s = report::build_json(&results);

    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create evidence directory");
        }
    }
    std::fs::write(&out_path, &s).expect("write benchmark JSON");
    println!("wrote {} ({} bytes)", out_path, s.len());
}
