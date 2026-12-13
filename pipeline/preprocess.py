"""Range filtering, RANSAC ground removal and voxel downsampling."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

if os.environ.get("NEXUS_PREPROCESS_BACKEND", "").lower() == "numpy":
    nexus_cpp = None
    _HAS_CPP = False
else:
    try:
        import nexus_cpp  # type: ignore

        _HAS_CPP = True
    except ImportError:
        nexus_cpp = None
        _HAS_CPP = False


@dataclass
class PreprocessConfig:
    min_range: float = 0.5
    max_range: float = 70.0
    min_intensity: float = 0.0
    max_intensity: float = 1.0
    ground_ransac_iters: int = 60
    ground_threshold: float = 0.18
    ground_seed_percentile: float = 20.0
    remove_ground: bool = True


def get_backend() -> str:
    return "cpp" if _HAS_CPP else "numpy"


def filter_points(points: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Range + intensity passthrough filter."""
    r2 = points[:, 0] ** 2 + points[:, 1] ** 2
    mask = (
        (r2 >= cfg.min_range**2)
        & (r2 <= cfg.max_range**2)
        & (points[:, 3] >= cfg.min_intensity)
        & (points[:, 3] <= cfg.max_intensity)
    )
    return points[mask]


def ransac_ground_plane(points: np.ndarray, cfg: PreprocessConfig,
                        rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fit a ground plane with RANSAC over the lowest-z slice of the cloud."""
    rng = rng or np.random.default_rng(0)
    z_cut = np.percentile(points[:, 2], cfg.ground_seed_percentile)
    seeds = points[points[:, 2] <= z_cut, :3]
    if len(seeds) < 3:
        return np.array([0, 0, 1, 0.0]), np.zeros(len(points), dtype=bool)

    best_plane = np.array([0.0, 0.0, 1.0, 0.0])
    best_count = -1
    for _ in range(cfg.ground_ransac_iters):
        idx = rng.choice(len(seeds), 3, replace=False)
        p0, p1, p2 = seeds[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-8:
            continue
        normal = normal / norm
        if abs(normal[2]) < 0.85:
            continue
        d = -normal @ p0
        dist = np.abs(seeds @ normal + d)
        count = int((dist < cfg.ground_threshold).sum())
        if count > best_count:
            best_count = count
            best_plane = np.array([*normal, d])

    dist_all = np.abs(points[:, :3] @ best_plane[:3] + best_plane[3])
    return best_plane, dist_all < cfg.ground_threshold


def remove_ground(points: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, np.ndarray]:
    """Returns (non_ground_points, ground_points)."""
    _, inliers = ransac_ground_plane(points, cfg)
    return points[~inliers], points[inliers]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Keep one representative point (the centroid) per occupied voxel."""
    if len(points) == 0:
        return points
    coords = np.floor(points[:, :3] / voxel_size).astype(np.int64)
    coords -= coords.min(axis=0)
    extent = coords.max(axis=0) + 1
    keys = (coords[:, 0] * extent[1] + coords[:, 1]) * extent[2] + coords[:, 2]
    _, first_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    n_voxels = len(first_idx)
    sums = np.zeros((n_voxels, points.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, points)
    counts = np.bincount(inverse, minlength=n_voxels)
    return (sums / counts[:, None]).astype(np.float32)


def preprocess(points: np.ndarray, cfg: PreprocessConfig | None = None) -> dict:
    """Full preprocessing pass."""
    cfg = cfg or PreprocessConfig()
    points = np.ascontiguousarray(points, dtype=np.float32)

    if _HAS_CPP:
        assert nexus_cpp is not None
        out = nexus_cpp.preprocess(
            points, cfg.min_range, cfg.max_range, cfg.min_intensity, cfg.max_intensity,
            cfg.ground_ransac_iters, cfg.ground_threshold, cfg.ground_seed_percentile,
            cfg.remove_ground,
        )
        return {"points": out[0], "ground": out[1]}

    filtered = filter_points(points, cfg)
    if cfg.remove_ground and len(filtered) > 100:
        non_ground, ground = remove_ground(filtered, cfg)
    else:
        non_ground, ground = filtered, np.empty((0, 4), dtype=np.float32)
    return {"points": non_ground, "ground": ground}

