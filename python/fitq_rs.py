# SPDX-License-Identifier: Apache-2.0
"""Python bindings for fitq-rs, a FITQ 2.0 decoder.

These bindings call the C ABI in ``fitq_rs.h`` through ``ctypes``; they need
no Python packages, only a built shared library::

    cargo build --release          # produces target/release/libfitq_rs.so

The loader looks up ``$FITQ_RS_LIB``, then ``target/release`` and
``target/debug`` next to this file's repository root, then the repository
root itself.

Example::

    from fitq_rs import FitqFile
    with FitqFile("vectors_v2/single") as fq:
        print(fq.weights_sha256)
        w = fq.decode_f32("model.language_model.layers.0.mlp.experts.0.down")
"""

import ctypes
import os
from array import array

__all__ = ["FitqError", "FitqFile", "active_backend", "version"]

_LIB_NAMES = ("libfitq_rs.so", "libfitq_rs.dylib", "fitq_rs.dll")
_BACKEND_NAMES = {0: "scalar", 1: "avx2", 2: "avx512", 3: "neon"}


class FitqError(RuntimeError):
    """A FITQ 2.0 container or decoding error (message from fitq_rs_last_error)."""


def _default_library_path():
    env = os.environ.get("FITQ_RS_LIB")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    candidates = []
    for sub in ("target/release", "target/debug"):
        for name in _LIB_NAMES:
            candidates.append(os.path.join(root, sub, name))
    for name in _LIB_NAMES:
        candidates.append(os.path.join(root, name))
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise OSError(
        "libfitq_rs not found (looked in target/release and target/debug); "
        "run `cargo build --release` or set FITQ_RS_LIB to the shared library"
    )


class _Library:
    def __init__(self, path=None):
        self.path = path or _default_library_path()
        cdll = ctypes.CDLL(self.path)
        cdll.fitq_rs_version.restype = ctypes.c_char_p
        cdll.fitq_rs_version.argtypes = []
        cdll.fitq_rs_last_error.restype = ctypes.c_char_p
        cdll.fitq_rs_last_error.argtypes = []
        cdll.fitq_rs_active_backend.restype = ctypes.c_uint32
        cdll.fitq_rs_active_backend.argtypes = []
        cdll.fitq_rs_open.restype = ctypes.c_void_p
        cdll.fitq_rs_open.argtypes = [ctypes.c_char_p]
        cdll.fitq_rs_close.restype = None
        cdll.fitq_rs_close.argtypes = [ctypes.c_void_p]
        cdll.fitq_rs_tensor_count.restype = ctypes.c_size_t
        cdll.fitq_rs_tensor_count.argtypes = [ctypes.c_void_p]
        cdll.fitq_rs_tensor_name.restype = ctypes.c_char_p
        cdll.fitq_rs_tensor_name.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        cdll.fitq_rs_weights_sha256.restype = ctypes.c_char_p
        cdll.fitq_rs_weights_sha256.argtypes = [ctypes.c_void_p]
        cdll.fitq_rs_tensor_dims.restype = ctypes.c_int
        cdll.fitq_rs_tensor_dims.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_size_t,
        ]
        cdll.fitq_rs_decode_f32.restype = ctypes.c_int
        cdll.fitq_rs_decode_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        cdll.fitq_rs_decode_u8.restype = ctypes.c_int
        cdll.fitq_rs_decode_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_size_t,
        ]
        self.cdll = cdll

    def last_error(self):
        msg = self.cdll.fitq_rs_last_error()
        return msg.decode("utf-8", "replace") if msg else ""

    def version(self):
        return self.cdll.fitq_rs_version().decode("ascii")

    def active_backend(self):
        code = self.cdll.fitq_rs_active_backend()
        return _BACKEND_NAMES.get(code, "unknown(%d)" % code)


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = _Library()
    return _LIB


def version():
    """Library version string, e.g. ``"0.1.0"``."""
    return _lib().version()


def active_backend():
    """Name of the SIMD backend in use: scalar, avx2, avx512 or neon."""
    return _lib().active_backend()


class FitqFile:
    """An opened and verified FITQ 2.0 checkpoint (folder or manifest path).

    Use as a context manager, or call :meth:`close` when finished.
    """

    def __init__(self, path, library=None):
        self._lib = library or _lib()
        if isinstance(path, os.PathLike):
            path = os.fspath(path)
        if not isinstance(path, str):
            raise TypeError("path must be str or os.PathLike")
        self._h = self._lib.cdll.fitq_rs_open(path.encode("utf-8"))
        if not self._h:
            raise FitqError(self._lib.last_error())

    def _check(self):
        if not self._h:
            raise FitqError("checkpoint is closed")

    def close(self):
        """Release the native handle. Safe to call more than once."""
        if getattr(self, "_h", None):
            self._lib.cdll.fitq_rs_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __len__(self):
        self._check()
        return int(self._lib.cdll.fitq_rs_tensor_count(self._h))

    @property
    def weights_sha256(self):
        """Layout-invariant ``meta.weights_sha256`` (64 hex characters)."""
        self._check()
        return self._lib.cdll.fitq_rs_weights_sha256(self._h).decode("ascii")

    def tensor_names(self):
        """All tensor names in sorted order."""
        self._check()
        cdll = self._lib.cdll
        names = []
        for i in range(int(cdll.fitq_rs_tensor_count(self._h))):
            raw = cdll.fitq_rs_tensor_name(self._h, i)
            if raw is None:
                raise FitqError("tensor name lookup failed at index %d" % i)
            names.append(raw.decode("utf-8"))
        return names

    def tensor_dims(self, name):
        """Shape of one tensor as a tuple of ints."""
        self._check()
        n = self._lib.cdll.fitq_rs_tensor_count(self._h)
        cap = 8
        while True:
            dims = (ctypes.c_uint64 * cap)()
            rank = self._lib.cdll.fitq_rs_tensor_dims(
                self._h, name.encode("utf-8"), dims, cap
            )
            if rank < 0:
                raise FitqError(self._lib.last_error())
            if rank <= cap:
                return tuple(int(dims[i]) for i in range(rank))
            cap = rank

    def decode_f32(self, name):
        """Decode a tensor to original-basis FP32 weights as ``array('f')``."""
        self._check()
        if not isinstance(name, str):
            raise TypeError("tensor name must be str")
        dims = self.tensor_dims(name)
        count = 1
        for d in dims:
            count *= d
        buf = (ctypes.c_float * count)()
        rc = self._lib.cdll.fitq_rs_decode_f32(
            self._h, name.encode("utf-8"), buf, count
        )
        if rc != 0:
            raise FitqError(self._lib.last_error())
        return array("f", buf)

    def decode_u8(self, name):
        """Stored codes or bytes of a tensor as ``bytes``.

        For ``packed`` tensors this is the unsigned code value ``q`` of every
        weight; for ``plain8``, ``int8row`` and ``packedrow`` the stored
        bytes; for ``signs`` the packed sign bits; for ``exact`` the raw
        little-endian dtype bytes.
        """
        self._check()
        if not isinstance(name, str):
            raise TypeError("tensor name must be str")
        dims = self.tensor_dims(name)
        count = 1
        for d in dims:
            count *= d
        buf = (ctypes.c_ubyte * count)()
        rc = self._lib.cdll.fitq_rs_decode_u8(
            self._h, name.encode("utf-8"), buf, count
        )
        if rc != 0:
            raise FitqError(self._lib.last_error())
        return bytes(bytearray(buf))
