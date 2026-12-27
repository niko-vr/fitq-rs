// SPDX-License-Identifier: Apache-2.0

//! Throughput benchmark for the scalar FITQ 2.0 decoder (no external crates).
//!
//! Run with: `cargo bench` (or `cargo run --release --bench decode`).
//!
//! Reports, per trellis code:
//! * ring unpack throughput: packed code words -> unsigned `q` (G values/s,
//!   and GB/s of decoded FP32 weights),
//! * full matrix decode: tiles -> `q` -> rotated-basis FP32 weights,
//! * rotated 256x512 matrix decode including 128x128 unrotation (ms, GB/s).

use std::time::Instant;

use fitq_rs::codes::{code_spec, Code, CodeSpec, ALL_CODES};
use fitq_rs::decode::{decode_packed_matrix, unrotate_matrix};
use fitq_rs::{json, FitqFile};

/// xorshift64*: deterministic incompressible bytes (no external crates).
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
    fn words(&mut self, n: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let v = self.next_u64();
            out.push(v as u32);
            out.push((v >> 32) as u32);
        }
        out.truncate(n);
        out
    }
}

fn bench<T>(iters: usize, mut f: impl FnMut() -> T) -> f64 {
    // One warm-up pass, then timed passes; median-ish via best of 5.
    let _ = f();
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        let r = f();
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&r);
        if dt < best {
            best = dt;
        }
    }
    best
}

fn bench_rings() {
    println!("== ring unpack (one full 256-value ring, 64 rings in the timed loop) ==");
    println!(
        "{:<8} {:>8} {:>12} {:>12} {:>12}",
        "code", "words", "ns/256vals", "Gvals/s", "GB/s fp32"
    );
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for &code in &ALL_CODES {
        let spec: &CodeSpec = code_spec(code);
        let n_rings = 64usize;
        let words = rng.words(n_rings * spec.words);
        let mut q = vec![0u8; n_rings * 256];
        let dt = bench(7, || {
            for r in 0..n_rings {
                let w = &words[r * spec.words..(r + 1) * spec.words];
                spec.decode_ring(w, 256, &mut q[r * 256..(r + 1) * 256]).unwrap();
            }
            q.clone()
        });
        let vals = (n_rings * 256) as f64;
        let ns_per = dt * 1e9 / n_rings as f64;
        println!(
            "{:<8} {:>8} {:>12.1} {:>12.2} {:>12.2}",
            spec.name,
            spec.words,
            ns_per,
            vals / dt / 1e9,
            (vals * 4.0) / dt / 1e9
        );
    }
}

fn bench_matrix() {
    println!();
    println!("== packed matrix decode (1024x1024, tiles -> q -> rotated FP32) ==");
    println!(
        "{:<8} {:>10} {:>12} {:>12} {:>12}",
        "code", "ms", "Gvals/s", "GB/s fp32", "bits/val"
    );
    let n = 1024usize;
    let k = 1024usize;
    let mut rng = Rng(0x0bad_c0de_dead_beef);
    let s_row: Vec<f32> = (0..n).map(|i| 0.04 + (i as f32) * 1e-6).collect();
    let unit = f32::from_bits(code_spec(Code::Fq4).default_unit_bits);
    for &code in &ALL_CODES {
        let spec = code_spec(code);
        let words = rng.words((k / 16) * (n / 16) * spec.words);
        let mut q = vec![0u8; n * k];
        let mut rot = vec![0f32; n * k];
        let dt = bench(5, || {
            decode_packed_matrix(spec, &words, n, k, unit, &s_row, Some(&mut q), &mut rot).unwrap();
            rot.clone()
        });
        let vals = (n * k) as f64;
        println!(
            "{:<8} {:>10.2} {:>12.2} {:>12.2} {:>12.2}",
            spec.name,
            dt * 1e3,
            vals / dt / 1e9,
            vals * 4.0 / dt / 1e9,
            spec.ks() as f64 / spec.v as f64
        );
    }
}

fn bench_unrotate() {
    println!();
    println!("== packed 256x512 decode with rot_in=128, rot_out=128 (unrotate in FP64) ==");
    let n = 256usize;
    let k = 512usize;
    let mut rng = Rng(0xfeed_face_cafe_beef);
    let sig_in: Vec<u8> = (0..k).map(|i| ((i * 7 + 3) % 5 == 0) as u8).collect();
    let sig_out: Vec<u8> = (0..n).map(|i| ((i * 11 + 1) % 7 == 0) as u8).collect();
    let s_row = vec![0.05f32; n];
    let mut q = vec![0u8; n * k];
    let mut rot = vec![0f32; n * k];
    for &code in &ALL_CODES {
        let spec = code_spec(code);
        let unit = f32::from_bits(spec.default_unit_bits);
        let words = rng.words((k / 16) * (n / 16) * spec.words);
        let dt = bench(15, || {
            decode_packed_matrix(spec, &words, n, k, unit, &s_row, Some(&mut q), &mut rot).unwrap();
            unrotate_matrix(&rot, n, k, 128, Some(&sig_in), 128, Some(&sig_out))
        });
        println!(
            "{:<8} {:>10.3} ms  {:>8.2} GB/s (fp32 output: 0.5 MB)",
            spec.name,
            dt * 1e3,
            (n * k * 4) as f64 / dt / 1e9
        );
    }
}

fn bench_vectors() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors_v2");
    let e2e = format!("{}/e2e_256x512", base);
    let Ok(fq) = FitqFile::open(&e2e) else {
        println!();
        println!("== vectors_v2/e2e_256x512 not present; skipping end-to-end decode timing ==");
        return;
    };
    println!();
    println!("== vectors_v2/e2e_256x512 open + decode (256x512, rot 128/128) ==");
    let names: Vec<String> = fq
        .tensors
        .values()
        .filter(|t| t.kind.name() == "packed")
        .map(|t| t.name.clone())
        .collect();
    let t0 = Instant::now();
    let mut total_vals = 0usize;
    for name in &names {
        let d = fq.decode(name).unwrap();
        total_vals += d.orig.len();
        std::hint::black_box(&d.orig);
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "{} packed tensors, {} values decoded + unrotated in {:.2} ms ({:.2} Gvals/s, {:.2} GB/s fp32)",
        names.len(),
        total_vals,
        dt * 1e3,
        total_vals as f64 / dt / 1e9,
        (total_vals * 4) as f64 / dt / 1e9
    );
    let _ = json::is_sha256_hex(&fq.weights_sha256);
}

fn main() {
    println!("fitq-rs scalar decoder benchmark (release build: cargo bench)");
    bench_rings();
    bench_matrix();
    bench_unrotate();
    bench_vectors();
}
