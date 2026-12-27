#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode one tensor of a FITQ 2.0 checkpoint with the Python bindings.

Run from the repository root after `cargo build --release`:

    python3 examples/python/decode_example.py [checkpoint-dir] [tensor-name]

The default checkpoint is vectors_v2/single (fetch it with
scripts/fetch_vectors.sh); without a tensor name the first packed tensor is
decoded.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

import fitq_rs  # noqa: E402


def main(argv):
    checkpoint = argv[1] if len(argv) > 1 else os.path.join(ROOT, "vectors_v2", "single")
    wanted = argv[2] if len(argv) > 2 else "model.language_model.layers.0.mlp.experts.0.down"

    print("fitq-rs %s (SIMD backend %s)" % (fitq_rs.version(), fitq_rs.active_backend()))
    with fitq_rs.FitqFile(checkpoint) as fq:
        print("weights_sha256", fq.weights_sha256)
        names = fq.tensor_names()
        print("tensors", len(names))
        if wanted not in names:
            wanted = names[0]
        dims = fq.tensor_dims(wanted)
        w = fq.decode_f32(wanted)
        print("tensor", wanted)
        print("shape", list(dims))
        print("first values", " ".join("%.7g" % v for v in w[:8]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
