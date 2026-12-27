// SPDX-License-Identifier: Apache-2.0

//! Result types and JSON assembly for the benchmark harness. Only measured
//! numbers are written; unmeasured items are listed explicitly.

use std::fmt::Write as _;

pub struct UnpackStat {
    pub backend: &'static str,
    pub ns_per_ring: f64,
    pub g_values_per_s: f64,
    pub packed_input_gbps: f64,
    pub int8_output_gbps: f64,
}

pub struct UnpackRow {
    pub code: &'static str,
    pub words_per_ring: usize,
    pub stats: Vec<UnpackStat>,
    pub speedup_g_values: f64,
}

pub struct MatrixRow {
    pub ms: f64,
    pub gbps: f64,
    pub gops: f64,
}

pub struct DecodeRow {
    pub code: &'static str,
    pub scalar_ms: f64,
    pub simd_ms: f64,
    pub scalar_gbps: f64,
    pub simd_gbps: f64,
    pub speedup: f64,
}

pub struct Machine {
    pub cpu_model: String,
    pub rustc: String,
    pub generated_utc: String,
    pub arch: &'static str,
    pub logical_cpus: usize,
    pub flags: Vec<String>,
}

pub struct TokRow {
    pub model: &'static str,
    pub hidden: usize,
    pub intermediate: usize,
    pub kv_dim: usize,
    pub layers: usize,
    pub vocab: usize,
    pub code: &'static str,
    pub bpw: f32,
    pub repeats: usize,
    pub layer_unpack_ms: f64,
    pub layer_gemv_ms: f64,
    pub lm_unpack_ms: f64,
    pub lm_gemv_ms: f64,
    pub ms_per_token: f64,
    pub tok_per_s: f64,
    pub ms_per_token_cached: f64,
    pub tok_per_s_cached: f64,
    pub int8_weight_bytes: u64,
    pub packed_weight_bytes: u64,
    pub gbps_int8_weights: f64,
}

pub struct Results {
    pub machine: Machine,
    pub active: &'static str,
    pub available: Vec<&'static str>,
    pub measured: Vec<&'static str>,
    pub not_executed: Vec<&'static str>,
    pub unpack: Vec<UnpackRow>,
    pub decode: Vec<DecodeRow>,
    pub a8_m: usize,
    pub a8_k: usize,
    pub a8_rows: Vec<(&'static str, MatrixRow)>,
    pub a8_speedup: f64,
    pub gv_n: usize,
    pub gv_k: usize,
    pub gv_reps: usize,
    pub gemv_rows: Vec<(&'static str, MatrixRow)>,
    pub gemv_speedup: f64,
    pub gm_m: usize,
    pub gm_n: usize,
    pub gm_k: usize,
    pub gm_reps: usize,
    pub gemm_rows: Vec<(&'static str, MatrixRow)>,
    pub gemm_speedup: f64,
    pub tokens: Vec<TokRow>,
}

fn flag(flags: &[String], name: &str) -> bool {
    flags.iter().any(|f| f == name)
}

/// Serialize the measured results as the `fitq-rs-cpu-bench/1` JSON document.
pub fn build_json(r: &Results) -> String {
    let m = &r.machine;
    let active = r.active;
    let mut s = String::with_capacity(64 * 1024);
    s.push_str("{\n");
    let _ = writeln!(s, "  \"schema\": \"fitq-rs-cpu-bench/1\",");
    let _ = writeln!(s, "  \"generated_utc\": \"{}\",", m.generated_utc);
    s.push_str("  \"machine\": {\n");
    let _ = writeln!(s, "    \"cpu_model\": \"{}\",", m.cpu_model.replace('"', "'"));
    let _ = writeln!(s, "    \"arch\": \"{}\",", m.arch);
    let _ = writeln!(s, "    \"logical_cpus\": {},", m.logical_cpus);
    let _ = writeln!(
        s,
        "    \"flags\": {{\"avx2\": {}, \"fma\": {}, \"f16c\": {}, \"avx512f\": {}, \"avx512bw\": {}, \"avx512vl\": {}, \"neon\": {}}}",
        flag(&m.flags, "avx2"),
        flag(&m.flags, "fma"),
        flag(&m.flags, "f16c"),
        flag(&m.flags, "avx512f"),
        flag(&m.flags, "avx512bw"),
        flag(&m.flags, "avx512vl"),
        flag(&m.flags, "neon"),
    );
    s.push_str("  },\n");
    s.push_str("  \"build\": {\n");
    let _ = writeln!(s, "    \"rustc\": \"{}\",", m.rustc.replace('"', "'"));
    let _ = writeln!(s, "    \"profile\": \"{}\",", if cfg!(debug_assertions) { "debug" } else { "release" });
    let _ = writeln!(s, "    \"debug_assertions\": {},", cfg!(debug_assertions));
    let _ = writeln!(s, "    \"rustflags\": \"{}\",", option_env!("RUSTFLAGS").unwrap_or("").replace('"', "'"));
    s.push_str("    \"cargo_features\": [\"std\"]\n");
    s.push_str("  },\n");
    s.push_str("  \"backends\": {\n");
    let _ = writeln!(s, "    \"active\": \"{}\",", active);
    let _ = writeln!(
        s,
        "    \"available\": [{}],",
        r.available.iter().map(|b| format!("\"{}\"", b)).collect::<Vec<_>>().join(", ")
    );
    let _ = writeln!(
        s,
        "    \"measured\": [{}],",
        r.measured.iter().map(|b| format!("\"{}\"", b)).collect::<Vec<_>>().join(", ")
    );
    let _ = writeln!(
        s,
        "    \"compiled_not_executed\": [{}],",
        r.not_executed.iter().map(|b| format!("\"{}\"", b)).collect::<Vec<_>>().join(", ")
    );
    let _ = writeln!(
        s,
        "    \"notes\": \"Dispatch is runtime feature detection (std::is_x86_feature_detected!). Measured backends on this machine: {}. Compiled but not executed here: {}.\"",
        r.measured.join(", "),
        if r.not_executed.is_empty() { "none".to_string() } else { r.not_executed.join(", ") }
    );
    s.push_str("  },\n");

    // unpack
    s.push_str("  \"unpack\": {\n");
    s.push_str("    \"description\": \"Trellis ring unpack (256 values per ring) with ring validation and pad-bit checks included, exactly as the public unpack_ring_u8_with API. g_values_per_s = unsigned q values per second; packed_input_gbps = packed U32 stream bytes read per second; int8_output_gbps = 256 output bytes per ring per second. Best of 9 runs after one warm-up, single thread.\",\n");
    s.push_str("    \"rings_per_run\": 1024,\n");
    s.push_str("    \"ring_values\": 256,\n");
    s.push_str("    \"iterations_best_of\": 9,\n");
    s.push_str("    \"codes\": [\n");
    for (i, row) in r.unpack.iter().enumerate() {
        let mut stats = String::new();
        for st in &row.stats {
            stats.push_str(&format!(
                "{{\"backend\": \"{}\", \"ns_per_ring\": {:.1}, \"g_values_per_s\": {:.3}, \"packed_input_gbps\": {:.3}, \"int8_output_gbps\": {:.3}}}",
                st.backend, st.ns_per_ring, st.g_values_per_s, st.packed_input_gbps, st.int8_output_gbps
            ));
            stats.push_str(", ");
        }
        let stats = stats.trim_end_matches(", ").to_string();
        let _ = writeln!(
            s,
            "      {{\"code\": \"{}\", \"words_per_ring\": {}, \"stats\": [{}], \"simd_speedup_g_values\": {:.2}}}{}",
            row.code,
            row.words_per_ring,
            stats,
            row.speedup_g_values,
            if i + 1 < r.unpack.len() { "," } else { "" }
        );
    }
    s.push_str("    ]\n  },\n");

    // decode_packed_matrix
    s.push_str("  \"decode_packed_matrix\": {\n");
    s.push_str("    \"description\": \"One 1024x1024 matrix: packed tile streams -> rotated-basis FP32 weights ((q - centre) * unit) * s_row), output 4 MiB. Scalar reference vs the active SIMD backend; outputs are asserted bit-identical before timing. Best of 5 (scalar) / 9 (SIMD).\",\n");
    s.push_str("    \"shape\": {\"n\": 1024, \"k\": 1024},\n");
    s.push_str("    \"cases\": [\n");
    for (i, row) in r.decode.iter().enumerate() {
        let _ = writeln!(
            s,
            "      {{\"code\": \"{}\", \"scalar\": {{\"ms\": {:.3}, \"gbps_fp32_output\": {:.3}}}, \"simd\": {{\"backend\": \"{}\", \"ms\": {:.3}, \"gbps_fp32_output\": {:.3}}}, \"speedup\": {:.2}}}{}",
            row.code,
            row.scalar_ms,
            row.scalar_gbps,
            active,
            row.simd_ms,
            row.simd_gbps,
            row.speedup,
            if i + 1 < r.decode.len() { "," } else { "" }
        );
    }
    s.push_str("    ]\n  },\n");

    // A8
    s.push_str("  \"a8_quantize_block128\": {\n");
    s.push_str("    \"description\": \"Block-128 dynamic INT8 activation quantization on random FP32 data, outputs asserted bit-identical to scalar before timing (q, scale, block_sum). GB/s = FP32 input bytes read per second. Best of 15 (scalar) / 41 (SIMD).\",\n");
    let _ = writeln!(s, "    \"shape\": {{\"m\": {}, \"k\": {}, \"block\": 128}},", r.a8_m, r.a8_k);
    s.push_str("    \"cases\": [");
    for (i, (b, row)) in r.a8_rows.iter().enumerate() {
        let _ = write!(
            s,
            "{{\"backend\": \"{}\", \"ms\": {:.4}, \"gbps_f32_input\": {:.3}}}{}",
            b,
            row.ms,
            row.gbps,
            if i + 1 < r.a8_rows.len() { ", " } else { "" }
        );
    }
    let _ = writeln!(s, "],");
    let _ = writeln!(s, "    \"simd_speedup\": {:.2}", r.a8_speedup);
    s.push_str("  },\n");

    // GEMV
    s.push_str("  \"gemv_s8\": {\n");
    s.push_str("    \"description\": \"INT8 GEMV out[r] = sum_j x[j] * w[r*k+j], w = [n, k] signed INT8, exact i32 accumulation. Outputs asserted equal to scalar before timing. GB/s = INT8 weight bytes read per second; Gops/s counts 2*n*k operations. Best of 5 (scalar) / 15 (SIMD).\",\n");
    let _ = writeln!(s, "    \"shape\": {{\"n\": {}, \"k\": {}}},", r.gv_n, r.gv_k);
    let _ = writeln!(s, "    \"scalar_best_of\": {}, \"simd_best_of\": 15,", r.gv_reps);
    s.push_str("    \"cases\": [");
    for (i, (b, row)) in r.gemv_rows.iter().enumerate() {
        let _ = write!(
            s,
            "{{\"backend\": \"{}\", \"ms\": {:.3}, \"gbps_weights\": {:.2}, \"gops\": {:.2}}}{}",
            b,
            row.ms,
            row.gbps,
            row.gops,
            if i + 1 < r.gemv_rows.len() { ", " } else { "" }
        );
    }
    let _ = writeln!(s, "],");
    let _ = writeln!(s, "    \"simd_speedup\": {:.2}", r.gemv_speedup);
    s.push_str("  },\n");

    // GEMM
    s.push_str("  \"gemm_s8\": {\n");
    s.push_str("    \"description\": \"INT8 GEMM out[m_i, r] = sum_j x[m_i, j] * w[r, j], exact i32 accumulation (GEMV per row of x). Outputs asserted equal to scalar before timing. GB/s = INT8 weight bytes read per second; Gops/s counts 2*m*n*k operations. Best of 3 (scalar) / 9 (SIMD).\",\n");
    let _ = writeln!(s, "    \"shape\": {{\"m\": {}, \"n\": {}, \"k\": {}}},", r.gm_m, r.gm_n, r.gm_k);
    let _ = writeln!(s, "    \"scalar_best_of\": {}, \"simd_best_of\": 9,", r.gm_reps);
    s.push_str("    \"cases\": [");
    for (i, (b, row)) in r.gemm_rows.iter().enumerate() {
        let _ = write!(
            s,
            "{{\"backend\": \"{}\", \"ms\": {:.3}, \"gbps_weights\": {:.2}, \"gops\": {:.2}}}{}",
            b,
            row.ms,
            row.gbps,
            row.gops,
            if i + 1 < r.gemm_rows.len() { ", " } else { "" }
        );
    }
    let _ = writeln!(s, "],");
    let _ = writeln!(s, "    \"simd_speedup\": {:.2}", r.gemm_speedup);
    s.push_str("  },\n");

    // token throughput
    s.push_str("  \"tokens_per_s\": {\n");
    s.push_str("    \"description\": \"Decode-on-the-fly token bound: for each token every linear projection of one transformer layer and the LM head is unpacked from packed codes to INT8 (unpack_packed_matrix_i8) and multiplied with one INT8 activation vector (gemv_s8). Per-token time = layers * (layer_unpack + layer_gemv) + lm_head_unpack + lm_head_gemv. The cached_int8_weights mode keeps the INT8 weights resident and reruns only the GEMV (per-token time = layers * layer_gemv + lm_head_gemv). Single thread, active SIMD backend, best of N repeats after a warm-up. Weights are synthetic (valid random packed rings of the given code), not a real checkpoint; the matrix shapes are the published Qwen2.5-0.5B and Llama-3-8B configurations. Attention, KV cache, norms, sampling, embeddings and the cost of reading the packed file from disk are not included.\",\n");
    s.push_str("    \"single_thread\": true,\n");
    s.push_str("    \"weights\": \"synthetic packed rings (random), valid pad bits\",\n");
    s.push_str("    \"models\": [\n");
    for (i, t) in r.tokens.iter().enumerate() {
        let _ = writeln!(s, "      {{");
        let _ = writeln!(s, "        \"name\": \"{}\",", t.model);
        let _ = writeln!(
            s,
            "        \"shapes\": {{\"hidden\": {}, \"intermediate\": {}, \"kv_dim\": {}, \"layers\": {}, \"vocab\": {}}},",
            t.hidden, t.intermediate, t.kv_dim, t.layers, t.vocab
        );
        s.push_str("        \"projections_per_layer\": [\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\", \"gate_proj\", \"up_proj\", \"down_proj\"],\n");
        let _ = writeln!(s, "        \"code\": \"{}\", \"bpw\": {:.2}, \"backend\": \"{}\", \"best_of_repeats\": {},", t.code, t.bpw, active, t.repeats);
        let _ = writeln!(s, "        \"layer_unpack_ms\": {:.3}, \"layer_gemv_ms\": {:.3},", t.layer_unpack_ms, t.layer_gemv_ms);
        let _ = writeln!(s, "        \"lm_head_unpack_ms\": {:.3}, \"lm_head_gemv_ms\": {:.3},", t.lm_unpack_ms, t.lm_gemv_ms);
        let _ = writeln!(s, "        \"ms_per_token\": {:.3}, \"tok_per_s\": {:.2},", t.ms_per_token, t.tok_per_s);
        let _ = writeln!(s, "        \"cached_int8_weights\": {{\"description\": \"same layer and LM head, but the INT8 weights stay resident: only the GEMV runs per token\", \"ms_per_token\": {:.3}, \"tok_per_s\": {:.2}}},", t.ms_per_token_cached, t.tok_per_s_cached);
        let _ = writeln!(
            s,
            "        \"int8_weight_bytes_per_token\": {}, \"packed_weight_bytes_per_token\": {}, \"gbps_int8_weights\": {:.3}",
            t.int8_weight_bytes, t.packed_weight_bytes, t.gbps_int8_weights
        );
        let _ = writeln!(s, "      }}{}", if i + 1 < r.tokens.len() { "," } else { "" });
    }
    s.push_str("    ]\n  },\n");

    // C99 reference
    s.push_str("  \"c99_reference\": {\n");
    s.push_str("    \"available\": false,\n");
    s.push_str("    \"reason\": \"The upstream reference project Morrowmake/fitq at the pinned commit ee2a20dc321319ad942fbe9fa86219058e3b3c4d (the source of FORMAT.md and vectors_v2/, checked 2026-12-26) ships Python and CUDA/Metal sources only; it contains no C99 decoder or C source files, so there is no scalar C99 reference to build and no C99 comparison is reported.\"\n");
    s.push_str("  },\n");

    s.push_str("  \"not_measured\": [\n");
    if r.not_executed.contains(&"avx512") {
        s.push_str("    \"AVX-512 kernel throughput: this CPU has no AVX-512, so the AVX-512 kernels are compile-checked only (see backends.compiled_not_executed).\",\n");
    }
    if r.not_executed.contains(&"neon") {
        s.push_str("    \"NEON kernel throughput: the NEON kernels were not executed on this machine (see backends.compiled_not_executed).\",\n");
    }
    s.push_str("    \"C99 scalar reference comparison: no C99 reference decoder exists upstream at the pinned commit.\",\n");
    s.push_str("    \"Real model checkpoints: token throughput uses synthetic packed weights with published matrix shapes (no Qwen or Llama checkpoint is committed or downloaded).\",\n");
    s.push_str("    \"Multi-threaded scaling: every number is single-threaded.\"\n");
    s.push_str("  ]\n");
    s.push_str("}\n");
    s
}
