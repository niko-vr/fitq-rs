# fitq-rs

Zero-dependency Rust decoder and conformance suite for **FITQ 2.0** — 0.5–6.0 bits-per-weight trellis quantization.

`fitq-rs` reads FITQ 2.0 checkpoints stored as standard Hugging Face sharded `safetensors` plus a `fitq_manifest.json`, validates the container, and decodes every weight back to FP32 with bit-exact results against the official reference vectors.

- **Zero dependencies.** No crates, no `build.rs`, no C. Only `core` + `alloc` for the decoders; the file reader uses `std` (default feature).
- **All 15 trellis codes.** `fq0p5`, `fq0p75`, `fq1`, `fq1p25`, `fq1p5`, `fq1p75`, `fq2`, `fq2p5`, `fq3`, `fq3p5`, `fq4`, `fq4p5`, `fq5`, `fq5p5`, `fq6`.
- **All six storage kinds.** `packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`.
- **Sharded `safetensors` + manifest.** Zero-copy memory maps on Unix (regular read on other targets), 256-byte alignment checks, 16 KiB shard padding, index `weight_map` check.
- **Integrity.** `meta.signature`, layout-invariant `meta.weights_sha256`, per-shard and per-tensor SHA-256, `meta.source_files`.
- **Built-in rotations.** Normalized Sylvester Hadamard blocks and original-basis unrotation in FP64, rounded once to FP32.
- **Block-128 `A8`.** Dynamic INT8 activation quantization with the normative FP32 operation order (ties-to-even, `1e-8` floor) and the factored-centre epilogue.

The format itself is documented in the upstream [FORMAT.md](https://github.com/Morrowmake/fitq/blob/ee2a20dc321319ad942fbe9fa86219058e3b3c4d/FORMAT.md) (Morrowmake/fitq, CC BY 4.0), and the conformance vectors `vectors_v2/` come from the same source. Both are fetched on demand at a pinned commit and are not tracked in git (see [Tests](#tests)).

## Status

| Check | Result |
|---|---|
| `vectors_v2/single` + `vectors_v2/sharded` vs `EXPECTED.json` | **100%** — 2 folders, 66 tensor entries, 408 field checks, 0 failures |
| Layout invariance (`single` vs 4-shard `sharded`) | 33/33 tensors bit-identical, `weights_sha256` identical |
| `vectors_v2/e2e_256x512` (all 15 codes, 256×512, rot 128/128, A8 block 128) | **100%** — 15/15 codes, 133 field checks, 0 failures |
| Normative `weights_sha256` vector (FORMAT.md §1.2) | preimage and digest match |
| Negative tests (corrupt shard, bad signature, wrong `weights_sha256`, illegal code, …) | 12/12 refused with the field named |
| `cargo test` | all tests green |

Bit-exactness on the end-to-end vectors: `X_q`, `X_scale`, `X_block_sum` exact; `dot_u8` 15/15 exact; `dot_s8` 3/3 exact (`fq5`, `fq5p5`, `fq6`); `y_rot_a8`, `y_a8` and `y_fp32` bit-identical to the reference on all 15 codes.

## Layout

```
src/
  codes.rs     15-code table, ring layout, pad-bit rules, ring decoder
  decode.rs    packed / plain8 / int8row / packedrow / signs / A8 / epilogue
  hadamard.rs  Sylvester FWHT, unrotation, output transform
  fp.rs        FP16, BF16, FP8 E4M3/E5M2, exact dtypes, sign bits
  file/        manifest validation, shards, mmap, layout, integrity checks
  json.rs      strict JSON parser and canonical ASCII writer
  sha256.rs    SHA-256
  math.rs      exact `sqrt` / ties-to-even fallbacks for `no_std`
tests/
  common/         vector fetch/verify, DEFLATE/ZIP/NPZ reader, base64, rowwise check
  conformance.rs  vectors_v2 single + sharded vs EXPECTED.json
  e2e.rs          vectors_v2 e2e_256x512
  refusals.rs     planted-fault negative tests
  units.rs        code table, pad bits, SHA-256, JSON, FP, A8, software sqrt
benches/decode.rs  scalar throughput benchmark
scripts/fetch_vectors.sh  fetches FORMAT.md and vectors_v2/ (untracked)
```

## Usage

Open a checkpoint folder and decode one tensor:

```rust
use fitq_rs::{FitqFile, Stored};

fn main() -> Result<(), fitq_rs::Error> {
    // Runs every container check, including meta.signature, weights_sha256,
    // per-shard and per-tensor SHA-256 and meta.source_files.
    let fq = FitqFile::open("path/to/fitq-checkpoint")?;

    println!("snapshot {}", fq.snapshot);
    println!("weights_sha256 {}", fq.weights_sha256);

    for name in fq.tensor_names() {
        let tr = fq.tensor(name).unwrap();
        let dec = fq.decode(name)?;
        if let Stored::U8(q) = &dec.stored {
            println!("{} {} {:?} codes {} weights {}", name, tr.kind.name(), tr.shape, q.len(), dec.orig.len());
        }
    }
    Ok(())
}
```

Decode the codes of one matrix without the file layer:

```rust
use fitq_rs::{code_spec, Code};

let spec = code_spec(Code::Fq4);
let mut q = [0u8; 256];
// `words` holds 32 U32 words of one 16x16 tile (input-major layout).
// spec.decode_ring(&words, 256, &mut q)?;
assert_eq!(spec.words, 32);
assert_eq!(spec.q_max(), 57);
```

Block-128 dynamic INT8 activations and the factored-centre epilogue:

```rust
use fitq_rs::{a8_quantize_block128, factored_centre_epilogue};

let a8 = a8_quantize_block128(&x_rot, /* rows */ 4, /* cols */ 512, 128)?;
// dot = fitq_rs::block_dot_u8(&a8.q, &q, 4, 256, 512, 128);
// y_rot = factored_centre_epilogue(&dot, &a8.scale, &a8.block_sum, &s_row, unit, centre, 4, 256, 4);
# Ok::<(), fitq_rs::Error>(())
```

`cargo doc --open` shows the full API.

### `no_std`

The decoder core (`codes`, `decode`, `hadamard`, `fp`, `json`, `math`, `sha256`) needs only `core` + `alloc`:

```bash
cargo build --no-default-features
```

The file reader (`fitq_rs::file`, `FitqFile`, mmap) is behind the default `std` feature. On Unix the shards are memory-mapped read-only with `mmap`; other targets read them into memory.

## Tests

```bash
cargo test                 # unit, vectors_v2 single+sharded, e2e_256x512, refusals
cargo test -- --nocapture  # also prints the conformance totals
```

The tests use the official `vectors_v2/` from Morrowmake/fitq, pinned to commit `ee2a20dc321319ad942fbe9fa86219058e3b3c4d`. Lookup order:

1. `$FITQ_RS_VECTORS` if set;
2. `vectors_v2/` in the crate root, created by `scripts/fetch_vectors.sh` (about 1.4 MB, CC BY 4.0, untracked);
3. otherwise the tests download the pinned files with `curl` into `target/fitq-vectors/`.

Every vector file is verified against the SHA-256 of the pinned commit before it is used, so a stale or tampered copy fails loudly. After the first fetch the tests run offline.

```bash
scripts/fetch_vectors.sh   # optional: local copies of FORMAT.md and vectors_v2/
cargo test
```

## What is validated on open

`FitqFile::open` refuses a checkpoint with a message that names the field when any of these rules is broken:

- Top-level manifest keys, `format = "FITQ"`, `version = 2`, `tile_order = "input_major"`, `meta.snapshot` in `2.0` / `2.0-dev`, `meta.names`, `meta.partial`, `meta.trim`, `meta.a8_block_size`, `meta.required_features` (unknown feature refused), forbidden `meta.sizes` / `meta.stats`.
- `meta.shards` descriptors (plain filename, 16 KiB multiple, 256-aligned `data_offset`, SHA-256, no empty shard), every shard's safetensors header (`__metadata__`, contiguous spans, pad tensors zero-filled, 256-byte alignment), and the `model*.safetensors.index.json` `weight_map`.
- Every tensor record: exact key set per kind, shapes and bounds, power-of-two rotations, `sign_in` reference and matching `signs` record, `unit` exactly representable in FP32 and positive, part names and byte sizes, duplicate safetensors names, unlisted keys.
- `meta.signature` over the stored manifest bytes, `meta.weights_sha256` recomputed from the records, shard SHA-256, per-tensor SHA-256 over parts in sorted part-name order, `meta.source_files`.
- Stored values: `s_row` finite normal FP32, `scales` finite non-zero FP16, unused sign bits zero, `packedrow` tail pad bits zero, `BOOL` bytes 0/1.

FITQ 1.0 inputs (`.fitq` binaries, legacy codes `t2`…`t6`, retired kinds such as `plain6`) are refused. Unknown record kinds, codes, dtypes and keys are refused as well: this crate does not skip records.

## Benchmark

`cargo bench` runs the scalar decoder benchmark in [`benches/decode.rs`](benches/decode.rs) (no external harness). Sample run on one x86_64 cloud VM core, release build, single thread:

| Code | Ring unpack (G values/s) | 1024×1024 decode → rotated FP32 (GB/s) | 1024×1024 decode (ms) | 256×512 decode + unrotate 128/128 (ms) |
|---|---:|---:|---:|---:|
| `fq0p5` | 1.51 | 0.86 | 4.90 | 1.29 |
| `fq0p75` | 1.45 | 1.46 | 2.88 | 1.25 |
| `fq1` | 1.15 | 1.66 | 2.53 | 1.33 |
| `fq1p25` | 1.00 | 1.61 | 2.60 | 1.35 |
| `fq1p5` | 1.00 | 1.28 | 3.28 | 1.36 |
| `fq1p75` | 0.68 | 1.13 | 3.71 | 1.33 |
| `fq2` | 0.70 | 1.12 | 3.73 | 1.36 |
| `fq2p5` | 0.69 | 1.08 | 3.89 | 1.36 |
| `fq3` | 0.48 | 0.95 | 4.42 | 1.46 |
| `fq3p5` | 0.48 | 0.73 | 5.73 | 1.49 |
| `fq4` | 0.47 | 0.81 | 5.16 | 1.43 |
| `fq4p5` | 0.47 | 0.86 | 4.89 | 1.49 |
| `fq5` | 0.44 | 0.77 | 5.45 | 1.47 |
| `fq5p5` | 0.46 | 0.78 | 5.39 | 1.44 |
| `fq6` | 0.46 | 0.76 | 5.49 | 1.47 |

Also timed in the same run: all 15 packed tensors of `vectors_v2/e2e_256x512` (1,966,080 values) decode and unrotate in 23.5 ms (0.33 GB/s of FP32 output). These are scalar kernels; the numbers are a baseline, not a limit. Run the benchmark on your own machine before comparing.

## Limits

- Scalar only: no SIMD kernels yet. `fq0p5`..`fq6` decoding is table-free bit arithmetic; block-128 `A8` and the epilogue are scalar loops.
- The reader is strict about the container version 2 layout. It does not read FITQ 1.0 and does not skip unknown records.
- `plain8` weights are stored as bytes and decoded with the same unrotation as `packed`; `exact` tensors are converted to FP32 on decode (raw bytes stay available in `Decoded::stored`).
- `unrotate` runs in FP64 and rounds once to FP32, as the format requires. Results are checked both bit-exactly and with the `2^-22` per-row tolerance rule of `fitq-golden/1`.
- The `no_std` build provides the decoder core only; opening files needs `std`.
- The upstream `FORMAT.md` and the conformance vectors are fetched on demand instead of being stored in git; without `curl` or network access, set `FITQ_RS_VECTORS` to a `vectors_v2/` checkout from the pinned upstream commit and read the spec from the upstream link above.
- Benchmarks are single-run best-of-N on one VM core and vary with the machine.

## License

The `fitq-rs` code is licensed under Apache-2.0. See [LICENSE](LICENSE).

This crate implements the FITQ 2.0 format specified by [Morrowmake/fitq](https://github.com/Morrowmake/fitq). The upstream specification `FORMAT.md` and the conformance vectors `vectors_v2/` are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by Morrowmake; they are fetched on demand and not redistributed in this repository.
