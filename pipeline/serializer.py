"""NEXU binary frame packet."""

from __future__ import annotations

import json
import struct

import numpy as np

MAGIC = 0x4E455855
HEADER_FMT = "<IIdIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 32


def encode_frame(seq: int, timestamp_ms: float, points: np.ndarray,
                 objects: list[dict], extra_meta: dict | None = None,
                 lod_level: int = 0) -> bytes:
    """Pack one frame into the NEXU wire format."""
    pts = np.ascontiguousarray(points[:, :4], dtype="<f4")
    meta = {"objects": objects, **(extra_meta or {})}
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    header = struct.pack(
        HEADER_FMT, MAGIC, seq & 0xFFFFFFFF, timestamp_ms,
        pts.shape[0], len(objects), len(meta_bytes), lod_level & 0xFF,
    )
    return header + pts.tobytes() + meta_bytes


def decode_frame(buf: bytes) -> dict:
    """Inverse of encode_frame; used by tests and Python clients."""
    if len(buf) < HEADER_SIZE:
        raise ValueError("buffer shorter than header")
    magic, seq, ts, n_points, n_objects, meta_len, flags = struct.unpack_from(HEADER_FMT, buf)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic:#x}")
    points_end = HEADER_SIZE + n_points * 16
    if len(buf) != points_end + meta_len:
        raise ValueError("buffer length does not match header")
    points = np.frombuffer(buf, dtype="<f4", count=n_points * 4,
                           offset=HEADER_SIZE).reshape(n_points, 4)
    meta = json.loads(buf[points_end:points_end + meta_len].decode("utf-8"))
    if len(meta.get("objects", [])) != n_objects:
        raise ValueError("n_objects header/meta mismatch")
    return {"seq": seq, "timestamp_ms": ts, "points": points,
            "meta": meta, "lod_level": flags & 0xFF}

