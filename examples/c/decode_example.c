/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Decode one tensor of a FITQ 2.0 checkpoint through the C ABI.
 *
 * Build (from the repository root, after `cargo build --release`):
 *   cc -O2 -I. examples/c/decode_example.c -Ltarget/release -lfitq_rs \
 *      -Wl,-rpath,$PWD/target/release -o target/decode_example
 *
 * Run:
 *   target/decode_example path/to/checkpoint [tensor-name]
 *
 * Without a tensor name the example picks the first tensor that decodes to
 * FP32 (the fixture checkpoints also hold numeric `signs` tables).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fitq_rs.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <checkpoint-dir> [tensor-name]\n", argv[0]);
        return 2;
    }
    printf("fitq-rs %s (SIMD backend code %u)\n", fitq_rs_version(), fitq_rs_active_backend());

    FitqHandle *h = fitq_rs_open(argv[1]);
    if (h == NULL) {
        fprintf(stderr, "open failed: %s\n", fitq_rs_last_error());
        return 1;
    }
    printf("weights_sha256 %s\n", fitq_rs_weights_sha256(h));
    size_t count = fitq_rs_tensor_count(h);
    printf("tensors %zu\n", count);

    const char *name = argc > 2 ? argv[2] : NULL;
    float *out = NULL;
    size_t out_len = 0;
    uint64_t dims[8];
    int rank = 0;

    for (size_t i = 0; i < count; i++) {
        const char *candidate = name != NULL ? name : fitq_rs_tensor_name(h, i);
        if (candidate == NULL) {
            continue;
        }
        rank = fitq_rs_tensor_dims(h, candidate, dims, 8);
        if (rank < 1 || rank > 8) {
            if (name != NULL) {
                fprintf(stderr, "dims failed: %s\n", fitq_rs_last_error());
                fitq_rs_close(h);
                return 1;
            }
            continue;
        }
        size_t n = 1;
        for (int d = 0; d < rank; d++) {
            n *= (size_t)dims[d];
        }
        float *buf = (float *)malloc(n * sizeof(float));
        if (buf == NULL) {
            fprintf(stderr, "out of memory\n");
            fitq_rs_close(h);
            return 1;
        }
        if (fitq_rs_decode_f32(h, candidate, buf, n) == 0) {
            name = candidate;
            out = buf;
            out_len = n;
            break;
        }
        free(buf);
        if (name != NULL) {
            fprintf(stderr, "decode failed: %s\n", fitq_rs_last_error());
            fitq_rs_close(h);
            return 1;
        }
    }
    if (out == NULL) {
        fprintf(stderr, "no tensor decoded: %s\n", fitq_rs_last_error());
        fitq_rs_close(h);
        return 1;
    }
    printf("tensor %s\nshape [", name);
    for (int d = 0; d < rank; d++) {
        printf("%s%llu", d == 0 ? "" : ", ", (unsigned long long)dims[d]);
    }
    printf("]\nfirst values");
    size_t show = out_len < 8 ? out_len : 8;
    for (size_t i = 0; i < show; i++) {
        printf(" %.7g", out[i]);
    }
    printf("\n");

    free(out);
    fitq_rs_close(h);
    return 0;
}
