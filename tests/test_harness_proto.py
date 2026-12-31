"""Safe binary frame for child->supervisor output transport (the parent-adjudication refactor).

The supervisor deserializes attacker-controlled candidate output, so the decoder must NEVER execute
code (no pickle / np.load(allow_pickle) / object dtype) and must reject every malformed/oversized
frame. These tests pin the wire format and the decoder's validation.
"""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from evolver.tasks._harness_proto import (
    MAGIC,
    MAX_ARRAY_BYTES,
    FrameError,
    frame_decode,
    frame_encode,
)


def _raw(header: dict, blob: bytes) -> bytes:
    """Hand-build a frame so tests can inject malformed headers the encoder would never emit."""
    hj = json.dumps(header).encode("utf-8")
    return MAGIC + struct.pack("<I", len(hj)) + hj + blob


def test_roundtrip_meta_and_arrays():
    meta = {"task": "t", "correct": None, "durations": {"candidate_durations_ms": [1.0, 2.0]},
            "tokens": {"correctness": [[3, 1, 4], [1, 5, 9]]}}
    arrays = {
        "corr/0": np.arange(12, dtype=np.float32).reshape(3, 4),
        "timed/0": np.array([[1.5, -2.5]], dtype=np.float64),
        "ids": np.array([7, 8, 9], dtype=np.int64),
        "mask": np.array([True, False, True]),
        "bytes": np.array([0, 255, 128], dtype=np.uint8),
        "half": np.array([1.0, 2.0], dtype=np.float16),
    }
    blob = frame_encode(meta=meta, arrays=arrays)
    got_meta, got_arrays = frame_decode(blob)
    assert got_meta == meta
    assert set(got_arrays) == set(arrays)
    for k, v in arrays.items():
        assert got_arrays[k].dtype == v.dtype
        assert got_arrays[k].shape == v.shape
        assert np.array_equal(got_arrays[k], v)


def test_empty_arrays_roundtrip():
    blob = frame_encode(meta={"ok": True}, arrays={})
    meta, arrays = frame_decode(blob)
    assert meta == {"ok": True} and arrays == {}


def test_reject_bad_magic():
    blob = frame_encode(meta={}, arrays={})
    with pytest.raises(FrameError):
        frame_decode(b"XXXX" + blob[4:])


def test_reject_truncated_header():
    with pytest.raises(FrameError):
        frame_decode(MAGIC + struct.pack("<I", 9999) + b"{}")


def test_reject_short_blob_for_header():
    """An array spec whose off+nbytes runs past the actual blob must be refused, not over-read."""
    header = {"meta": {}, "arrays": [{"id": "a", "dtype": "float32",
                                      "shape": [4], "off": 0, "nbytes": 16}]}
    with pytest.raises(FrameError):
        frame_decode(_raw(header, b"\x00\x00\x00\x00"))   # only 4 bytes, claims 16


def test_reject_object_dtype():
    header = {"meta": {}, "arrays": [{"id": "a", "dtype": "object",
                                      "shape": [1], "off": 0, "nbytes": 8}]}
    with pytest.raises(FrameError):
        frame_decode(_raw(header, b"\x00" * 8))


def test_reject_byteorder_trick():
    """Only canonical little-endian dtype names are allowed; a '>f8' (big-endian) is rejected."""
    header = {"meta": {}, "arrays": [{"id": "a", "dtype": ">f8",
                                      "shape": [1], "off": 0, "nbytes": 8}]}
    with pytest.raises(FrameError):
        frame_decode(_raw(header, b"\x00" * 8))


def test_reject_shape_nbytes_mismatch():
    header = {"meta": {}, "arrays": [{"id": "a", "dtype": "float32",
                                      "shape": [4], "off": 0, "nbytes": 12}]}   # 4*f32 = 16, not 12
    with pytest.raises(FrameError):
        frame_decode(_raw(header, b"\x00" * 12))


def test_reject_oversized_array():
    huge = MAX_ARRAY_BYTES + 8
    header = {"meta": {}, "arrays": [{"id": "a", "dtype": "uint8",
                                      "shape": [huge], "off": 0, "nbytes": huge}]}
    with pytest.raises(FrameError):
        frame_decode(_raw(header, b""))   # don't actually allocate; size check fires first


def test_reject_negative_offset_or_shape():
    for bad in ({"id": "a", "dtype": "float32", "shape": [-1], "off": 0, "nbytes": 4},
                {"id": "a", "dtype": "float32", "shape": [1], "off": -4, "nbytes": 4}):
        with pytest.raises(FrameError):
            frame_decode(_raw({"meta": {}, "arrays": [bad]}, b"\x00" * 8))


def test_encode_rejects_unsupported_dtype():
    with pytest.raises(FrameError):
        frame_encode(meta={}, arrays={"a": np.array([1 + 2j], dtype=np.complex128)})


def test_decoded_arrays_are_independent_copies():
    """A decoded array must not be a mutable view into the raw frame buffer (so later use can't be
    perturbed by aliasing); it should own its data."""
    arr = np.arange(4, dtype=np.float32)
    meta, arrays = frame_decode(frame_encode(meta={}, arrays={"a": arr}))
    a = arrays["a"]
    a[0] = 123.0                  # must not raise (writable) and must be independent
    assert arr[0] == 0.0
