"""Cluster box fitting on partially observed vehicles."""

import math

import numpy as np

from pipeline.detector import ClusterDetector, DetectorConfig


def side_face(cx: float, cy: float, length: float = 4.2, n: int = 120) -> np.ndarray:
    """Points on the face of a parked car that faces a sensor at the origin."""
    rng = np.random.default_rng(0)
    x = rng.uniform(cx - length / 2, cx + length / 2, n)
    y = np.full(n, cy) + rng.normal(0, 0.03, n)
    z = rng.uniform(-1.6, -0.2, n)
    return np.stack([x, y, z, np.zeros(n)], axis=1).astype(np.float32)


def detect_one(pts: np.ndarray):
    det = ClusterDetector(DetectorConfig(backend="cluster"))._classify(pts)
    assert det is not None and det.cls == "car"
    return det


def test_side_view_box_extends_away_from_sensor():
    det = detect_one(side_face(-4.0, 3.0))
    assert det.center[1] > 3.0 + 0.6
    assert det.dims[1] >= 1.6 - 1e-6
    assert abs(math.sin(det.yaw)) < 0.1


def test_side_view_right_hand_side():
    det = detect_one(side_face(-4.0, -3.0))
    assert det.center[1] < -3.0 - 0.6


def test_fully_seen_car_keeps_measured_extent():
    rng = np.random.default_rng(1)
    xy = np.stack([rng.uniform(8.0, 12.2, 400), rng.uniform(2.0, 3.8, 400)], axis=1)
    pts = np.column_stack([xy, rng.uniform(-1.6, -0.2, 400), np.zeros(400)]).astype(np.float32)
    det = detect_one(pts)
    assert np.allclose(det.center[:2], [10.1, 2.9], atol=0.1)
    assert det.dims[0] > 4.0

