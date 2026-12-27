# SPDX-License-Identifier: Apache-2.0
"""Tests for the ctypes bindings in python/fitq_rs.py.

Run from the repository root after `cargo build --release`:

    python3 -m unittest discover -s python/tests -v
"""

import hashlib
import json
import os
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "python"))

try:
    import fitq_rs
except OSError as exc:  # shared library not built
    fitq_rs = None
    IMPORT_ERROR = str(exc)
else:
    IMPORT_ERROR = ""

SINGLE = os.path.join(ROOT, "vectors_v2", "single")
EXPECTED = os.path.join(ROOT, "vectors_v2", "EXPECTED.json")
PACKED_TENSOR = "model.language_model.layers.0.mlp.experts.0.down"
WEIGHTS_SHA = "7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862"


def _need_lib():
    if fitq_rs is None:
        raise unittest.SkipTest("libfitq_rs not built: %s" % IMPORT_ERROR)


def _need_vectors():
    if not os.path.isfile(os.path.join(SINGLE, "fitq_manifest.json")):
        raise unittest.SkipTest("vectors_v2/single not present; run scripts/fetch_vectors.sh")


class BindingTests(unittest.TestCase):
    def test_version_and_backend(self):
        _need_lib()
        self.assertRegex(fitq_rs.version(), r"^\d+\.\d+\.\d+$")
        self.assertIn(fitq_rs.active_backend(), ("scalar", "avx2", "avx512", "neon"))

    def test_open_missing_checkpoint_raises(self):
        _need_lib()
        with self.assertRaises(fitq_rs.FitqError) as ctx:
            fitq_rs.FitqFile("/nonexistent/fitq-checkpoint")
        self.assertIn("/nonexistent/fitq-checkpoint", str(ctx.exception))

    def test_open_single_and_errors(self):
        _need_lib()
        _need_vectors()
        with fitq_rs.FitqFile(SINGLE) as fq:
            self.assertEqual(len(fq), 33)
            self.assertEqual(fq.weights_sha256, WEIGHTS_SHA)
            names = fq.tensor_names()
            self.assertEqual(len(names), 33)
            self.assertEqual(names, sorted(names))
            self.assertIn(PACKED_TENSOR, names)
            self.assertEqual(fq.tensor_dims(PACKED_TENSOR), (16, 32))
            with self.assertRaises(fitq_rs.FitqError):
                fq.decode_f32("no.such.tensor")
            with self.assertRaises(fitq_rs.FitqError):
                fq.tensor_dims("no.such.tensor")
        # Closed handle is refused in Python before touching the native side.
        with self.assertRaises(fitq_rs.FitqError):
            fq.tensor_names()

    def test_decode_f32_matches_golden_sha256(self):
        _need_lib()
        _need_vectors()
        with open(EXPECTED) as fh:
            expected = json.load(fh)
        entry = expected["files"]["single"]["tensors"][PACKED_TENSOR]
        with fitq_rs.FitqFile(SINGLE) as fq:
            w = fq.decode_f32(PACKED_TENSOR)
        self.assertEqual(len(w), 16 * 32)
        raw = struct.pack("<%df" % len(w), *w)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["orig_f32_sha256"])

    def test_decode_u8_codes(self):
        _need_lib()
        _need_vectors()
        with fitq_rs.FitqFile(SINGLE) as fq:
            q = fq.decode_u8(PACKED_TENSOR)
        self.assertIsInstance(q, bytes)
        self.assertEqual(len(q), 16 * 32)
        # fq4 has q_max = 57.
        self.assertLessEqual(max(q), 57)


if __name__ == "__main__":
    unittest.main()
