# fitq-rs

Zero-dependency Rust decoder for **FITQ 2.0** — 0.5–6.0 bits-per-weight trellis quantization — with scalar and SIMD kernels, a C ABI, Python bindings, and a benchmark harness that records measured numbers only.

`fitq-rs` reads FITQ 2.0 checkpoints stored as Hugging Face sharded `safetensors` plus a `fitq_manifest.json`, validates the container, and decodes every weight back to FP32 (or INT8) bit-exactly against the official reference vectors. The hot paths have runtime-dispatched SIMD kernels for x86_64 AVX2, x86_64 AVX-512 and aarch64 NEON, and a bit-exact scalar fallback.

- **Zero dependencies.** No crates, no `build.rs`, no C in the Rust crate. The decoder core needs only `core` + `alloc`; the file reader and the C ABI need `std`.
- **All 15 trellis codes and six storage kinds.** `fq0p5` … `fq6`; `packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`; Hadamard rotations; block-128 dynamic activation quantization (`A8`).
- **SIMD with a scalar fallback.** Ring unpack V16 / V8 / V4 to `q` or INT8, packed tile streams to an INT8 matrix, packed matrix decode to rotated FP32, `A8`, and INT8 GEMV / GEMM; runtime dispatch; SIMD output asserted bit-identical to scalar.
- **Integrity.** `meta.signature`, layout-invariant `meta.weights_sha256`, per-shard and per-tensor SHA-256, `meta.source_files`, stored-value rules.
- **C ABI and Python.** `fitq_rs.h` plus `libfitq_rs.so` / `libfitq_rs.a`, and a `ctypes` binding in `python/fitq_rs.py` with no Python dependencies.

## Status

| Check | Result |
|---|---|
| `vectors_v2/single` + `vectors_v2/sharded` vs `EXPECTED.json` | **100%** — 2 folders, 66 tensor entries, 408 field checks, 0 failures |
| Layout invariance (`single` vs 4-shard `sharded`) | 33/33 tensors bit-identical, identical `weights_sha256` |
| `vectors_v2/e2e_256x512` (all 15 codes, block-128 A8) | **100%** — 15/15 codes, 133 field checks, 0 failures; `y_a8` and `y_fp32` bit-identical |
| Normative `weights_sha256` vector (FORMAT.md §1.2) | preimage and digest match |
| SIMD vs scalar (`tests/simd.rs`) | ring unpack u8 + INT8: 672 code/size/backend comparisons; packed matrix decode, A8 quantize and INT8 GEMV/GEMM bit-identical on every backend present |
| Negative tests (corrupt shard, bad signature, wrong `weights_sha256`, …) | 12/12 refused with the field named |
| C ABI (`capi/src/tests.rs`) | exported symbols, error paths, and the C example built with `cc` and run against `libfitq_rs.so` |
| Python (`python/tests/test_fitq_rs.py`) | 5 tests green against the built shared library |
| `cargo test` | all tests green, zero warnings |
| `cargo clippy --workspace --all-targets -- -D warnings` | clean, zero warnings |
| `cargo build --no-default-features` | core library builds `no_std` (`core` + `alloc` only); C ABI stub exports only `fitq_rs_active_backend` |
| CI (`.github/workflows/ci.yml`) | GitHub Actions on `ubuntu-24.04` (x86_64) and `ubuntu-24.04-arm` (aarch64): clippy, tests, active NEON check on aarch64 |

## Quick start

Requires **Rust 1.89 or newer** (the AVX-512 kernels use intrinsics that were stabilized in 1.89).

```bash
git clone https://github.com/niko-vr/fitq-rs && cd fitq-rs
cargo build --release                 # target/release/libfitq_rs.so and libfitq_rs.a
cargo test                            # Rust tests, including the C ABI tests
python3 -m unittest discover -s python/tests -v
cargo run --release --bin fitq_rs_bench -- evidence/fitq_rs_cpu_bench.json
```

The tests use the official `vectors_v2/` from Morrowmake/fitq, pinned to commit `ee2a20dc321319ad942fbe9fa86219058e3b3c4d`. Lookup order: `$FITQ_RS_VECTORS`, then `vectors_v2/` in the crate root (created by `scripts/fetch_vectors.sh`), then an automatic download with `curl` into `target/fitq-vectors/`. Every vector file is verified against the pinned SHA-256 before use.

## SIMD kernels and runtime detection

| Kernel | Public API | Scalar | AVX2 | AVX-512 (F+BW+VL) | NEON |
|---|---|---|---|---|---|
| Ring unpack V16 / V8 / V4 → `q` bytes | `simd::unpack_ring_u8` | yes | yes | yes | yes |
| Ring unpack V16 / V8 / V4 → INT8 (`q ^ 0x80` for `fq5`/`fq5p5`/`fq6`) | `simd::unpack_ring_i8` | yes | yes | yes | yes |
| Packed tile streams → INT8 matrix `[N, K]` | `simd::unpack_packed_matrix_i8` | yes | yes | yes | yes |
| Packed matrix → rotated FP32 `[N, K]` | `simd::decode_packed_matrix` | yes | yes | yes | yes |
| Block-128 dynamic INT8 activations (`A8`) | `simd::a8_quantize_block128` | yes | yes | yes | yes |
| INT8 GEMV / GEMM, exact `i32` accumulation | `simd::gemv_s8` / `simd::gemm_s8` | yes | yes | yes | yes |

- **Dispatch is at run time** with `std::is_x86_feature_detected!` / `std::arch::is_aarch64_feature_detected!`; `simd::active_backend()`, `simd::available_backends()` and `simd::is_supported()` report what this CPU can run. Without the `std` feature, the compile-time `cfg!(target_feature = ...)` decides.
- **Bit-exactness.** SIMD kernels use the same integer arithmetic (32-bit wrapping multiplies, byte-lane packing, exact `i32` dot products) and the same FP32 rounding points as the scalar path; no FMA contraction is introduced. `tests/simd.rs` compares every supported backend against scalar for all 15 codes and all valid ring sizes, plus random and edge-case A8 inputs (zeros, 1e-8 floor, ties, saturation, infinities, NaN).
- **AVX-512 and NEON are not executed on an AVX2 machine.** On x86_64 the AVX-512 kernels compile and are selected only when the CPU reports AVX-512F+BW+VL. On the aarch64 CI runner (`ubuntu-24.04-arm`) NEON is the active backend and all NEON comparisons against scalar run there; locally the NEON kernels are compile-checked with `cargo check --target aarch64-unknown-linux-gnu`.

## Benchmarks

Every number comes from [`evidence/fitq_rs_cpu_bench.json`](evidence/fitq_rs_cpu_bench.json), written by `fitq_rs_bench` on 2026-12-26 (single thread, release build, `RUSTFLAGS` empty):

- CPU: **AMD Ryzen 7 3800X** (x86_64, 4 logical CPUs visible, flags include `avx2`, `fma`, `f16c`; **no AVX-512**)
- Compiler: **rustc 1.101.0 (4fe83d837 2026-12-22)**
- Active backend: **avx2** (`scalar` and `avx2` measured; `avx512` and `neon` compiled but not executed)

Run the harness on your own machine before comparing; these are best-of-N single-run timings.

### Ring unpack per code (256-value rings, validation included)

| Code | Scalar (G values/s) | AVX2 (G values/s) | Speedup | Packed input (GB/s, AVX2) | INT8 output (GB/s, AVX2) |
|---|---:|---:|---:|---:|---:|
| `fq0p5` | 2.41 | 3.98 | 1.65× | 0.249 | 3.98 |
| `fq0p75` | 2.31 | 3.95 | 1.71× | 0.371 | 3.95 |
| `fq1` | 1.38 | 2.38 | 1.72× | 0.297 | 2.38 |
| `fq1p25` | 1.25 | 2.30 | 1.84× | 0.359 | 2.30 |
| `fq1p5` | 1.25 | 2.32 | 1.85× | 0.435 | 2.32 |
| `fq1p75` | 0.73 | 1.41 | 1.93× | 0.308 | 1.41 |
| `fq2` | 0.73 | 1.42 | 1.94× | 0.354 | 1.42 |
| `fq2p5` | 0.74 | 1.42 | 1.93× | 0.444 | 1.42 |
| `fq3` | 0.42 | 0.72 | 1.72× | 0.270 | 0.72 |
| `fq3p5` | 0.42 | 0.71 | 1.68× | 0.309 | 0.71 |
| `fq4` | 0.42 | 0.71 | 1.66× | 0.353 | 0.71 |
| `fq4p5` | 0.42 | 0.69 | 1.64× | 0.391 | 0.69 |
| `fq5` | 0.40 | 0.61 | 1.52× | 0.379 | 0.61 |
| `fq5p5` | 0.42 | 0.74 | 1.76× | 0.512 | 0.74 |
| `fq6` | 0.42 | 0.74 | 1.75× | 0.558 | 0.74 |

"Packed input GB/s" counts the compressed U32 stream bytes read per second; "INT8 output GB/s" counts the 256 unpacked bytes per ring per second. Unpack rate falls with rate because each ring is still one ring of 256 values but carries more bits per value.

### Other kernels (AVX2 vs scalar)

| Kernel | Shape | Scalar | AVX2 | Speedup |
|---|---|---:|---:|---:|
| `a8_quantize_block128` | 256 × 512, random FP32 | 0.835 ms (0.63 GB/s) | 0.030 ms (17.33 GB/s) | 27.6× |
| `gemv_s8` (`[4096, 4096]`) | n = 4096, k = 4096 | 3.351 ms (5.01 GB/s, 10.01 Gops/s) | 1.651 ms (10.16 GB/s, 20.32 Gops/s) | 2.03× |
| `gemm_s8` | m = 16, n = 4096, k = 4096 | 71.448 ms (0.23 GB/s, 7.51 Gops/s) | 17.204 ms (0.98 GB/s, 31.21 Gops/s) | 4.15× |
| `decode_packed_matrix`, `fq4` | 1024 × 1024 → rotated FP32 | 2.913 ms (1.44 GB/s) | 1.736 ms (2.42 GB/s) | 1.68× |
| `decode_packed_matrix`, `fq6` | 1024 × 1024 → rotated FP32 | 4.164 ms (1.01 GB/s) | 1.834 ms (2.29 GB/s) | 2.27× |

Outputs of the SIMD kernels are asserted equal to the scalar output before each measurement; A8 compares `q`, `scale` bits and `block_sum`.

### Token throughput on Qwen / Llama shaped matrices

These numbers use **synthetic weights**: valid random packed rings of the given code, with the published matrix shapes of Qwen2.5-0.5B (hidden 896, intermediate 4864, kv 128, 24 layers, vocab 151936) and Llama-3-8B (hidden 4096, intermediate 14336, kv 1024, 32 layers, vocab 128256). One token runs the seven linear projections of one layer (`q`, `k`, `v`, `o`, `gate`, `up`, `down`) plus the LM head, single thread. Two modes are measured:

- **Decode on the fly**: every matrix is unpacked from the packed codes to INT8 and multiplied with one INT8 activation vector, per token. Weights are not cached between tokens.
- **Cached INT8 weights**: the INT8 weights stay resident; only the GEMV runs per token.

| Model | Code | Mode | Layer unpack (ms) | Layer GEMV (ms) | LM head unpack (ms) | LM head GEMV (ms) | ms/token | tok/s |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | `fq4` | decode on the fly | 22.5 | 1.5 | 204.8 | 10.6 | 792.0 | **1.26** |
| Qwen2.5-0.5B | `fq5p5` | decode on the fly | 22.0 | 1.4 | 206.2 | 10.9 | 780.6 | **1.28** |
| Qwen2.5-0.5B | `fq4` | cached INT8 weights | 22.5 | 1.5 | 204.8 | 10.6 | 46.7 | **21.42** |
| Qwen2.5-0.5B | `fq5p5` | cached INT8 weights | 22.0 | 1.4 | 206.2 | 10.9 | 45.2 | **22.13** |
| Llama-3-8B | `fq4` | decode on the fly | 367.3 | 16.3 | 912.4 | 37.8 | 13226.8 | **0.08** |
| Llama-3-8B | `fq5p5` | decode on the fly | 386.2 | 22.1 | 917.6 | 36.6 | 14017.9 | **0.07** |
| Llama-3-8B | `fq4` | cached INT8 weights | 367.3 | 16.3 | 912.4 | 37.8 | 560.1 | **1.79** |
| Llama-3-8B | `fq5p5` | cached INT8 weights | 386.2 | 22.1 | 917.6 | 36.6 | 743.3 | **1.35** |

Row values for the cached mode repeat the same layer and LM head timings; per-token time in that mode is `layers × layer_gemv + lm_head_gemv`.

What is **not** included: attention, KV cache, normalization, sampling, embeddings, multi-threading, reading the packed file from disk, and real checkpoint weights. The decode-on-the-fly numbers are dominated by ring unpacking (about 0.6 GB/s of INT8 weights on one core); the cached numbers are a single-core GEMV bound at model shapes.

### Not measured (honest gaps in the JSON)

- **AVX-512 and NEON throughput**: the machine has no AVX-512 and is x86_64, so those kernels are only compiled and type-checked.
- **C99 scalar reference comparison**: upstream Morrowmake/fitq at the pinned commit `ee2a20dc…` has no C source files and no C99 decoder, so there is nothing to build (`c99_reference.available = false` in the JSON).
- **Real model checkpoints**: no Qwen or Llama checkpoint is committed or downloaded; token throughput uses synthetic packed weights with the published shapes.

## Usage

### Rust

```rust
use fitq_rs::{FitqFile, Stored};

fn main() -> Result<(), fitq_rs::Error> {
    // Runs every container check: meta.signature, weights_sha256, per-shard
    // and per-tensor SHA-256, meta.source_files, stored-value rules.
    let fq = FitqFile::open("path/to/fitq-checkpoint")?;
    println!("snapshot {} weights_sha256 {}", fq.snapshot, fq.weights_sha256);

    let dec = fq.decode("model.language_model.layers.0.mlp.experts.0.down")?;
    if let Stored::U8(q) = &dec.stored {
        println!("{} q codes, {} FP32 weights", q.len(), dec.orig.len());
    }
    Ok(())
}
```

SIMD kernels directly (backend selection is automatic; `_with` variants take an explicit `Backend` for tests and benchmarks):

```rust
use fitq_rs::codes::{code_spec, Code};
use fitq_rs::simd;

let spec = code_spec(Code::Fq4);
let mut q = [0u8; 256];
// `words` holds one validated full ring of 32 U32 words.
// simd::unpack_ring_u8(spec, &words, 256, &mut q)?;

// Packed matrix streams [N, K] -> INT8 [N, K], then INT8 GEMV:
// simd::unpack_packed_matrix_i8(spec, &streams, n, k, &mut w_i8)?;
// simd::gemv_s8(&x_i8, k, &w_i8, n, &mut out_i32)?;

// Block-128 dynamic INT8 activations:
// let a8 = simd::a8_quantize_block128(&x_rot, m, k, 128)?;

println!("backend {} words {}", simd::active_backend().name(), spec.words);
```

`cargo doc --open` shows the full API.

### C

```c
#include "fitq_rs.h"

FitqHandle *h = fitq_rs_open("path/to/fitq-checkpoint");
if (h == NULL) {
    fprintf(stderr, "open failed: %s\n", fitq_rs_last_error());
    return 1;
}
const char *name = fitq_rs_tensor_name(h, 0);
uint64_t dims[8];
int rank = fitq_rs_tensor_dims(h, name, dims, 8);
size_t n = 1;
for (int i = 0; i < rank; i++) n *= (size_t)dims[i];
float *w = malloc(n * sizeof(float));
fitq_rs_decode_f32(h, name, w, n);   /* -1 + fitq_rs_last_error() on failure */
fitq_rs_close(h);
```

```bash
cargo build --release
cc -O2 -I. examples/c/decode_example.c -Ltarget/release -lfitq_rs \
   -Wl,-rpath,$PWD/target/release -o target/decode_example
target/decode_example vectors_v2/single model.language_model.layers.0.mlp.experts.0.down
```

The C ABI in [`fitq_rs.h`](fitq_rs.h) is small and stable:

| Function | Purpose |
|---|---|
| `fitq_rs_version()` | library version string |
| `fitq_rs_last_error()` | last error on this thread, `""` after success |
| `fitq_rs_active_backend()` | 0 scalar, 1 AVX2, 2 AVX-512, 3 NEON |
| `fitq_rs_open(path)` / `fitq_rs_close(h)` | open and fully verify a checkpoint / release it |
| `fitq_rs_tensor_count(h)` / `fitq_rs_tensor_name(h, i)` | sorted tensor list |
| `fitq_rs_weights_sha256(h)` | layout-invariant `meta.weights_sha256` |
| `fitq_rs_tensor_dims(h, name, dims, len)` | tensor shape, returns rank |
| `fitq_rs_decode_f32(h, name, out, len)` | original-basis FP32 weights, bit-exact |
| `fitq_rs_decode_u8(h, name, out, len)` | stored codes/bytes (`packed`: `q` per weight) |

Errors return `NULL` or `-1` and set the thread-local message; strings returned by the library are borrowed and must not be freed. Panics in Rust are caught with `catch_unwind` and reported as errors, because no Cargo profile sets `panic = "abort"`.

### cargo-c

The `capi` crate carries [cargo-c](https://github.com/lu-zero/cargo-c) metadata, so the C library, header and pkg-config file can be built and installed with cargo-c instead of a manual `cc` step. The header is hand-written (`fitq_rs.h` at the repository root), so header generation is disabled and the file is installed as an asset:

```toml
[package.metadata.capi.header]
generation = false
name = "fitq_rs"
subdirectory = ""

[package.metadata.capi.install.include]
asset = [{ from = "../fitq_rs.h", to = "." }]
```

```bash
cargo cinstall --release --prefix "$HOME/.local"
cc -O2 examples/c/decode_example.c -o decode_example \
   $(PKG_CONFIG_PATH=$HOME/.local/lib64/pkgconfig pkg-config --cflags --libs fitq_rs)
```

This installs `include/fitq_rs.h`, `lib64/libfitq_rs.so` (with the `so.0.1` SONAME links), `lib64/libfitq_rs.a` and `lib64/pkgconfig/fitq_rs.pc`.

### Python

```python
import sys
sys.path.insert(0, "python")
import fitq_rs

with fitq_rs.FitqFile("vectors_v2/single") as fq:
    print(fitq_rs.version(), fitq_rs.active_backend(), fq.weights_sha256)
    w = fq.decode_f32("model.language_model.layers.0.mlp.experts.0.down")  # array('f')
    q = fq.decode_u8("model.language_model.layers.0.mlp.experts.0.down")   # bytes
```

`python/fitq_rs.py` is `ctypes` over `libfitq_rs.so` and has no Python dependencies. It finds the library in `$FITQ_RS_LIB`, `target/release`, `target/debug`, or the repository root. `examples/python/decode_example.py` decodes one tensor from the command line.

### `no_std`

The decoder core (`codes`, `decode`, `hadamard`, `fp`, `json`, `math`, `sha256`, `simd` with compile-time target features) needs only `core` + `alloc`:

```bash
cargo build --no-default-features            # workspace: no_std core lib + C ABI stub
cargo build --no-default-features -p fitq-rs # core library alone
```

The file reader (`fitq_rs::file`, `FitqFile`, `mmap`) and the full C ABI are behind the default `std` feature.

## Layout

`src/codes.rs` (15-code table and ring layout), `src/decode.rs` (all six kinds, A8, epilogue), `src/hadamard.rs`, `src/fp.rs`, `src/file/` (manifest, shards, mmap, integrity), `src/json.rs`, `src/sha256.rs`, `src/math.rs`, `src/simd/` (`mod.rs`, `scalar.rs`, `avx2.rs`, `avx512.rs`, `neon.rs`), `src/bin/fitq_rs_bench/` (harness → `evidence/fitq_rs_cpu_bench.json`), `capi/` (C ABI crate), `fitq_rs.h`, `python/`, `examples/`, `evidence/`, `scripts/fetch_vectors.sh`, `tests/`, `benches/decode.rs`, `.github/workflows/ci.yml`.

## What is validated on open

`FitqFile::open` refuses a checkpoint with a message that names the field when any rule is broken: top-level manifest keys and constants (`format`, `version`, `tile_order`, `meta.snapshot`, `meta.names`, `meta.partial`, `meta.trim`, `meta.a8_block_size`, `meta.required_features`, forbidden `meta.sizes` / `meta.stats`); shard descriptors and every shard's safetensors header (alignment, contiguous spans, zero pad, `weight_map`); every tensor record (exact key set per kind, shapes, bounds, rotations, `signs`, `unit`, parts, duplicate or unlisted keys); `meta.signature`, `meta.weights_sha256`, shard and per-tensor SHA-256, `meta.source_files`; and stored values (`s_row`, `scales`, unused sign bits, `packedrow` tail pad bits, `BOOL` bytes). FITQ 1.0 inputs and unknown kinds, codes, dtypes or keys are refused, never skipped.

## Limits

- **AVX-512 and NEON are not executed on the benchmark machine.** Both kernel sets compile (AVX-512 on x86_64, NEON via `cargo check --target aarch64-unknown-linux-gnu`) and are covered by `tests/simd.rs` on any CPU that reports the feature; the NEON tests run in CI on `ubuntu-24.04-arm`. The benchmark numbers are scalar vs AVX2 only.
- **Scalar fallback is the reference.** Every SIMD path dispatches around bit-exact integer/FP32 kernels; on unknown CPUs (or without `std` and matching target features) the scalar kernels run. The scalar path is unchanged from the conformance suite and stays bit-identical to `vectors_v2/`.
- **Token throughput is a kernel bound on synthetic weights**, not an inference engine result: no attention, KV cache, norms, sampling, embeddings, real checkpoints or disk I/O. Shapes are the published Qwen2.5-0.5B and Llama-3-8B configurations.
- **No C99 reference comparison exists**: upstream Morrowmake/fitq has no C99 decoder at the pinned commit. The scalar baseline in the tables is this crate's own scalar kernel.
- **Container v2 only**; FITQ 1.0 and unknown records are refused, never skipped.
- **Upstream files are fetched, not committed.** `FORMAT.md` and the 1.4 MB `vectors_v2/` are downloaded at the pinned commit with SHA-256 checks; without network access, set `FITQ_RS_VECTORS` and read the spec from the upstream link.
- **GEMV/GEMM are single-threaded row kernels** (GEMM is GEMV per row of `x`), with no cross-row packing, cache blocking or threading yet. Benchmarks are best-of-N on one VM core and vary with the machine.

## License

The `fitq-rs` code is licensed under Apache-2.0. See [LICENSE](LICENSE).

This crate implements the FITQ 2.0 format specified by [Morrowmake/fitq](https://github.com/Morrowmake/fitq). The upstream specification `FORMAT.md` and the conformance vectors `vectors_v2/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by Morrowmake; they are fetched on demand and not redistributed in this repository.
