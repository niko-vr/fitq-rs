/* SPDX-License-Identifier: Apache-2.0 */
/*
 * fitq_rs.h - C ABI for fitq-rs, a FITQ 2.0 decoder (Apache-2.0).
 *
 * Link against libfitq_rs.so (cdylib) or libfitq_rs.a (staticlib):
 *
 *     cargo build --release
 *     cc -O2 -I. examples/c/decode_example.c -Ltarget/release -lfitq_rs \
 *        -Wl,-rpath,$PWD/target/release -o decode_example
 *
 * Threading: a handle may be used from one thread at a time; the last-error
 * string is per thread. Every function that can fail returns a sentinel
 * (NULL or -1) and sets the thread's last error; fitq_rs_last_error() returns
 * that message (never NULL, "" when the last call succeeded).
 *
 * Ownership: strings returned by fitq_rs_version, fitq_rs_tensor_name and
 * fitq_rs_weights_sha256 are owned by the library or the handle and must not
 * be freed. fitq_rs_last_error() is owned by the thread and stays valid until
 * the next failing call on that thread.
 */
#ifndef FITQ_RS_H
#define FITQ_RS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque opened checkpoint (fitq_rs_open / fitq_rs_close). */
typedef struct FitqHandle FitqHandle;

/*
 * Library version, e.g. "0.1.0". Static string; never NULL.
 */
const char *fitq_rs_version(void);

/*
 * Last error message on the calling thread, or "" when the last call
 * succeeded. Never NULL. Valid until the next failing call on this thread.
 */
const char *fitq_rs_last_error(void);

/*
 * Active SIMD backend: 0 = scalar, 1 = AVX2 (x86_64 AVX-512 is 2),
 * 2 = AVX-512 (F+BW+VL), 3 = NEON (aarch64). Never fails.
 */
uint32_t fitq_rs_active_backend(void);

/*
 * Open and fully verify a FITQ 2.0 checkpoint: a folder holding
 * fitq_manifest.json and its safetensors shards, or the manifest path itself.
 * Validates the container, meta.signature, meta.weights_sha256, shard and
 * per-tensor SHA-256 and meta.source_files. Returns NULL on error.
 */
FitqHandle *fitq_rs_open(const char *path);

/*
 * Release a handle. Passing NULL is a no-op. Do not use the handle (or any
 * string returned from fitq_rs_tensor_name / fitq_rs_weights_sha256) after
 * this call.
 */
void fitq_rs_close(FitqHandle *handle);

/*
 * Number of tensors in the checkpoint, sorted by name. 0 for NULL.
 */
size_t fitq_rs_tensor_count(const FitqHandle *handle);

/*
 * Tensor name at sorted index [0, fitq_rs_tensor_count()). Returns NULL when
 * the index is out of range or handle is NULL. Owned by the handle.
 */
const char *fitq_rs_tensor_name(const FitqHandle *handle, size_t index);

/*
 * Layout-invariant meta.weights_sha256 (64 lowercase hex characters).
 * Owned by the handle; NULL for a NULL handle.
 */
const char *fitq_rs_weights_sha256(const FitqHandle *handle);

/*
 * Tensor shape: writes dims[0..rank] and returns rank (>= 1). Returns -1 on
 * error (NULL handle, unknown tensor, dims == NULL, dims_len < rank).
 */
int fitq_rs_tensor_dims(const FitqHandle *handle, const char *name,
                        uint64_t *dims, size_t dims_len);

/*
 * Decode one tensor to original-basis FP32 weights (row-major, unrotated).
 * out_len must equal the product of the tensor dimensions. Bit-exact with
 * the Rust API. Returns 0 on success, -1 on error (unknown tensor, decode
 * failure, size mismatch, NULL buffer).
 */
int fitq_rs_decode_f32(const FitqHandle *handle, const char *name,
                       float *out, size_t out_len);

/*
 * Copy the stored codes or bytes of a tensor: for "packed" tensors the
 * unsigned code values q (0..q_max, one byte per weight); for "plain8" /
 * "int8row" / "packedrow" the stored bytes; for "signs" the packed sign bits
 * (ceil(n / 8) bytes); for "exact" the raw little-endian dtype bytes.
 * out_len must equal the stored byte count (the error message names the
 * required size). Returns 0 on success, -1 on error.
 */
int fitq_rs_decode_u8(const FitqHandle *handle, const char *name,
                      uint8_t *out, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif /* FITQ_RS_H */
