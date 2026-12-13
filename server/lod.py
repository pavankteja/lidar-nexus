"""Server-side LOD (level of detail) downsampling."""

from __future__ import annotations

import numpy as np

try:
    import nexus_cpp  # type: ignore

    _HAS_CPP = True
except ImportError:
    _HAS_CPP = False


def _voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if _HAS_CPP:
        return nexus_cpp.voxel_downsample(np.ascontiguousarray(points, np.float32), voxel)
    from pipeline.preprocess import voxel_downsample

    return voxel_downsample(points, voxel)


def _inside_any_box(points: np.ndarray, objects: list[dict], margin: float = 0.6) -> np.ndarray:
    """Boolean mask of points falling inside any tracked object's BEV AABB."""
    mask = np.zeros(len(points), dtype=bool)
    for obj in objects:
        x, y, _ = obj["pos"]
        l, w, _ = obj["dim"]
        half = (max(l, w) / 2) + margin
        mask |= (np.abs(points[:, 0] - x) < half) & (np.abs(points[:, 1] - y) < half)
    return mask


def apply_lod(points: np.ndarray, objects: list[dict], level: int,
              rng: np.random.Generator | None = None) -> np.ndarray:
    if level <= 0 or len(points) == 0:
        return points
    if level >= 3:
        return points[:0]

    if level == 2:
        return _voxel_downsample(points, 0.3)

    rng = rng or np.random.default_rng(0)
    in_box = _inside_any_box(points, objects)
    dist = np.linalg.norm(points[:, :2], axis=1)
    keep_prob = np.where(in_box, 1.0, np.where(dist < 30.0, 0.5, 0.2))
    return points[rng.random(len(points)) < keep_prob]

