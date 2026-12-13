"""Binary protocol: round-trip fidelity and malformed-input rejection."""

import numpy as np
import pytest

from pipeline.serializer import HEADER_SIZE, decode_frame, encode_frame


def sample_objects() -> list[dict]:
    return [{
        "id": 42, "cls": "car", "pos": [10.0, -2.0, 0.8], "dim": [4.2, 1.8, 1.6],
        "yaw": 1.23, "vel": [8.1, 0.2], "conf": 0.94, "age": 12,
        "trail": [[9.0, -2.0, 0.8], [9.5, -2.0, 0.8]],
    }]


def test_round_trip_preserves_everything():
    rng = np.random.default_rng(3)
    points = rng.uniform(-50, 50, (5000, 4)).astype(np.float32)
    packet = encode_frame(seq=7, timestamp_ms=1718000000123.5, points=points,
                          objects=sample_objects(), extra_meta={"fps": 21.4}, lod_level=2)
    out = decode_frame(packet)
    assert out["seq"] == 7
    assert out["timestamp_ms"] == 1718000000123.5
    assert out["lod_level"] == 2
    np.testing.assert_array_equal(out["points"], points)
    assert out["meta"]["objects"] == sample_objects()
    assert out["meta"]["fps"] == 21.4


def test_empty_frame_round_trip():
    packet = encode_frame(0, 0.0, np.empty((0, 4), np.float32), [])
    out = decode_frame(packet)
    assert out["points"].shape == (0, 4)
    assert out["meta"]["objects"] == []


def test_header_is_exactly_32_bytes():
    assert HEADER_SIZE == 32


def test_bad_magic_rejected():
    packet = bytearray(encode_frame(0, 0.0, np.empty((0, 4), np.float32), []))
    packet[0] = 0x00
    with pytest.raises(ValueError, match="magic"):
        decode_frame(bytes(packet))


def test_truncated_buffer_rejected():
    packet = encode_frame(0, 0.0, np.ones((10, 4), np.float32), [])
    with pytest.raises(ValueError):
        decode_frame(packet[:40])


def test_seq_wraps_at_uint32():
    packet = encode_frame(2**32 + 5, 0.0, np.empty((0, 4), np.float32), [])
    assert decode_frame(packet)["seq"] == 5

