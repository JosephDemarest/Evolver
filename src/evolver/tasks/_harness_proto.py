"""Safe binary frame for the untrusted measure-child -> trusted supervisor output channel.

The parent-adjudication refactor has the child ship its RAW outputs (correctness + every timed rep)
to the supervisor, which compares them to references IT computed and builds the verdict. The child
is untrusted candidate-controlled code, so the supervisor must deserialize this payload WITHOUT any
code execution: no pickle, no ``np.load(allow_pickle=True)``, no ``torch.load``, no object/structured
dtypes, no JSON object hooks. Only fixed-shape little-endian numeric buffers + plain-JSON metadata.

Wire format (all integers little-endian)::

    MAGIC(b"EVH1") | HDR_LEN(uint32) | HDR_JSON | BLOB

``HDR_JSON`` = ``{"meta": {...plain JSON...}, "arrays": [{id, dtype, shape, off, nbytes}, ...]}`` and
``BLOB`` is the concatenation of each array's C-contiguous little-endian bytes at its ``off``. Decode
is a typed ``np.frombuffer`` VIEW (validated first), then copied so the result owns its memory.
"""
from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = b"EVH1"
_HDR = struct.Struct("<I")            # uint32 header length, little-endian

# A single array may not exceed this (a KernelBench 1024x1024 f32 rep is ~4 MB; 64 MB is generous).
MAX_ARRAY_BYTES = 64 * 1024 * 1024
# Whole-frame ceiling: above every bundled task's reps x output, comfortably under the 512m sandbox
# tmpfs the frame is written to. A task that would exceed this validates a sampled subset of reps.
MAX_FRAME_BYTES = 256 * 1024 * 1024

# The ONLY dtypes that may cross the boundary, each pinned to a canonical little-endian numpy string.
# No object/structured/datetime dtypes (code-exec / arbitrary-len risk) and no byte-order variants.
_NAME_TO_NP = {
    "float16": "<f2", "float32": "<f4", "float64": "<f8",
    "int32": "<i4", "int64": "<i8",
    "uint8": "|u1", "bool": "|b1",
}
_NP_TO_NAME = {np.dtype(v).str: k for k, v in _NAME_TO_NP.items()}


class FrameError(Exception):
    """Raised on any malformed, oversized, or disallowed frame — the supervisor fails closed."""


def _dtype_name(dt: np.dtype) -> str:
    """Map a numpy dtype to its allowed wire name, or raise FrameError (rejects object/complex/etc)."""
    key = np.dtype(dt).newbyteorder("<").str if np.dtype(dt).kind in "fiu" else np.dtype(dt).str
    name = _NP_TO_NAME.get(key) or _NP_TO_NAME.get(np.dtype(dt).str)
    if name is None:
        raise FrameError(f"unsupported dtype {dt!r}")
    return name


def frame_encode(*, meta: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """Serialize plain-JSON ``meta`` + named numeric ``arrays`` into one frame. Arrays are forced to
    C-contiguous little-endian bytes of an allowed dtype; an unsupported dtype raises FrameError."""
    specs: list[dict] = []
    chunks: list[bytes] = []
    off = 0
    for aid, arr in arrays.items():
        a = np.ascontiguousarray(arr)
        name = _dtype_name(a.dtype)
        a = a.astype(_NAME_TO_NP[name], copy=False)        # normalize to little-endian canonical form
        raw = a.tobytes(order="C")
        specs.append({"id": str(aid), "dtype": name, "shape": [int(d) for d in a.shape],
                      "off": off, "nbytes": len(raw)})
        chunks.append(raw)
        off += len(raw)
    header = json.dumps({"meta": meta, "arrays": specs}).encode("utf-8")
    return MAGIC + _HDR.pack(len(header)) + header + b"".join(chunks)


def _validate_spec(spec: dict, blob_len: int, prev_end: int) -> tuple[str, np.dtype, tuple, int, int]:
    if not isinstance(spec, dict):
        raise FrameError("array spec is not an object")
    aid = spec.get("id")
    dtype_name = spec.get("dtype")
    shape = spec.get("shape")
    off = spec.get("off")
    nbytes = spec.get("nbytes")
    if not isinstance(aid, str):
        raise FrameError("array id must be a string")
    if dtype_name not in _NAME_TO_NP:                      # rejects "object", ">f8", unknown names
        raise FrameError(f"disallowed dtype {dtype_name!r}")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise FrameError("shape must be a list of non-negative ints")
    if not isinstance(off, int) or not isinstance(nbytes, int) or off < 0 or nbytes < 0:
        raise FrameError("off/nbytes must be non-negative ints")
    if nbytes > MAX_ARRAY_BYTES:
        raise FrameError(f"array {aid} exceeds MAX_ARRAY_BYTES ({nbytes} > {MAX_ARRAY_BYTES})")
    dt = np.dtype(_NAME_TO_NP[dtype_name])
    count = 1
    for d in shape:
        count *= d
    if count * dt.itemsize != nbytes:
        raise FrameError(f"array {aid}: shape {shape} x {dt.itemsize}B != nbytes {nbytes}")
    if off < prev_end:
        raise FrameError(f"array {aid}: overlapping/backwards offset {off} < {prev_end}")
    if off + nbytes > blob_len:
        raise FrameError(f"array {aid}: off+nbytes {off + nbytes} runs past blob {blob_len}")
    return aid, dt, tuple(shape), off, nbytes


def frame_decode(blob: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Validate and decode a frame into (meta, arrays). Raises FrameError on ANY anomaly. Arrays are
    independent, writable copies (never live views into the input buffer)."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise FrameError("frame must be bytes")
    mv = memoryview(blob)
    if len(mv) < len(MAGIC) + _HDR.size or bytes(mv[:len(MAGIC)]) != MAGIC:
        raise FrameError("bad magic / too short")
    if len(mv) > MAX_FRAME_BYTES:
        raise FrameError(f"frame exceeds MAX_FRAME_BYTES ({len(mv)} > {MAX_FRAME_BYTES})")
    (hdr_len,) = _HDR.unpack(mv[len(MAGIC):len(MAGIC) + _HDR.size])
    hstart = len(MAGIC) + _HDR.size
    hend = hstart + hdr_len
    if hend > len(mv):
        raise FrameError("header length runs past frame")
    try:
        header = json.loads(bytes(mv[hstart:hend]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise FrameError(f"bad header json: {e}") from e
    if not isinstance(header, dict):
        raise FrameError("header is not an object")
    meta = header.get("meta", {})
    specs = header.get("arrays", [])
    if not isinstance(meta, dict) or not isinstance(specs, list):
        raise FrameError("header meta/arrays of wrong type")
    body = mv[hend:]
    blob_len = len(body)
    out: dict[str, np.ndarray] = {}
    prev_end = 0
    for spec in specs:
        aid, dt, shape, off, nbytes = _validate_spec(spec, blob_len, prev_end)
        if aid in out:
            raise FrameError(f"duplicate array id {aid!r}")
        arr = np.frombuffer(body[off:off + nbytes], dtype=dt)   # typed view, zero code-exec
        out[aid] = arr.reshape(shape).copy()                    # own the memory; writable + isolated
        prev_end = off + nbytes
    return meta, out
