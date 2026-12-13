"""Preprocessing correctness: filtering, RANSAC ground fit, voxel centroids."""

import numpy as np
import pytest

from pipeline.preprocess import (
    PreprocessConfig,
    filter_points,
    preprocess,
    ransac_ground_plane,
    voxel_downsample,
)


def make_cloud(n_ground: int = 2000, n_object: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ground = np.column_stack([
        rng.uniform(-40, 40, n_ground),
        rng.uniform(-15, 15, n_ground),
        rng.normal(0.0, 0.02, n_ground),
        rng.uniform(0.1, 0.3, n_ground),
    ])
    obj = np.column_stack([
        rng.uniform(9, 13, n_object),
        rng.uniform(-2, 2, n_object),
        rng.uniform(0.4, 1.8, n_object),
        rng.uniform(0.4, 0.8, n_object),
    ])
    return np.vstack([ground, obj]).astype(np.float32)


def test_range_filter_removes_near_and_far():
    pts = np.array([
        [0.1, 0.0, 0.0, 0.5],
        [10.0, 0.0, 0.0, 0.5],
        [80.0, 0.0, 0.0, 0.5],
    ], dtype=np.float32)
    out = filter_points(pts, PreprocessConfig())
    assert len(out) == 1
    assert out[0, 0] == pytest.approx(10.0)


def test_intensity_filter():
    pts = np.array([[5, 0, 0, 0.05], [5, 0, 0, 0.5]], dtype=np.float32)
    cfg = PreprocessConfig(min_intensity=0.1)
    out = filter_points(pts, cfg)
    assert len(out) == 1


def test_ransac_finds_flat_ground():
    cloud = make_cloud()
    plane, inliers = ransac_ground_plane(cloud, PreprocessConfig())
    assert abs(plane[2]) > 0.95
    assert abs(plane[3]) < 0.3
    assert inliers[:2000].mean() > 0.9
    assert inliers[2000:].mean() < 0.1


def test_preprocess_separates_ground_from_objects():
    cloud = make_cloud()
    out = preprocess(cloud, PreprocessConfig(min_range=0.0))
    n_total = len(out["points"]) + len(out["ground"])
    assert n_total == pytest.approx(len(cloud), abs=5)
    assert len(out["ground"]) > 1500
    assert out["points"][:, 2].max() > 1.0


def test_voxel_downsample_returns_centroids():
    pts = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.04, 0.04, 0.04, 1.0],
        [5.0, 5.0, 5.0, 0.5],
    ], dtype=np.float32)
    out = voxel_downsample(pts, 0.1)
    assert out.shape == (2, 4)
    merged = out[np.argmin(out[:, 0])]
    np.testing.assert_allclose(merged, [0.02, 0.02, 0.02, 0.5], atol=1e-6)


def test_voxel_downsample_one_output_per_occupied_voxel():
    rng = np.random.default_rng(3)
    pts = np.hstack([
        rng.uniform(-70, 70, (50000, 3)),
        rng.uniform(0, 1, (50000, 1)),
    ]).astype(np.float32)
    voxel = 0.5
    expected = np.unique(np.floor(pts[:, :3] / voxel).astype(np.int64), axis=0)
    out = voxel_downsample(pts, voxel)
    assert out.shape[0] == expected.shape[0]

    nexus_cpp = pytest.importorskip("nexus_cpp")
    out_cpp = nexus_cpp.voxel_downsample(pts, voxel)
    assert out_cpp.shape[0] == expected.shape[0]


def test_preprocess_handles_empty_frame():
    out = preprocess(np.empty((0, 4), dtype=np.float32))
    assert out["points"].shape[0] == 0

