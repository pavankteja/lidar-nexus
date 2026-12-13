"""Dataset abstraction layer."""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

DATA_ROOT = Path(os.environ.get("NEXUS_DATA_ROOT", Path(__file__).resolve().parent.parent / "data"))

SYNTH_N_FRAMES = int(os.environ.get("NEXUS_SYNTH_FRAMES", "1800"))


@dataclass
class GroundTruthBox:
    """Annotation box in sensor frame, used for GT overlay and the mock detector."""

    cls: str
    center: np.ndarray
    dims: np.ndarray
    yaw: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    track_id: int = -1


@dataclass
class EgoMotion:
    """Ego-vehicle kinematics in the sensor frame for a single frame."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass
class PointCloudFrame:
    timestamp: float
    points: np.ndarray
    seq: int = 0
    scene_id: str = ""
    gt_boxes: list[GroundTruthBox] = field(default_factory=list)
    ego: EgoMotion | None = None
    scene_frame: int = 0

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


class Dataset(Protocol):
    scene_id: str

    def __len__(self) -> int: ...

    def frames(self) -> Iterator[PointCloudFrame]: ...


def load_kitti_bin(path: str | Path) -> np.ndarray:
    """Parse a KITTI velodyne .bin file into an (N, 4) float32 array."""
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size % 4 != 0:
        raise ValueError(f"{path}: byte length is not a multiple of 16, not a KITTI .bin")
    return raw.reshape(-1, 4)


class KittiSequence:
    """A directory of KITTI velodyne .bin files streamed in filename order."""

    def __init__(self, velodyne_dir: str | Path, scene_id: str = "", fps: float = 10.0):
        self.dir = Path(velodyne_dir)
        self.files = sorted(self.dir.glob("*.bin"))
        if not self.files:
            raise FileNotFoundError(f"no .bin files in {self.dir}")
        self.scene_id = scene_id or self.dir.parent.name
        self.fps = fps
        self.gt_frames: dict[int, list[GroundTruthBox]] = {}
        labels = self.dir.parent / "tracklet_labels.xml"
        if labels.is_file():
            from .kitti_labels import load_tracklet_frames

            self.gt_frames = load_tracklet_frames(labels, fps=fps)
        self.ego_motions: list[EgoMotion | None] = self._load_oxts()

    def _load_oxts(self) -> list[EgoMotion | None]:
        """Parse the per-frame KITTI oxts (GPS/IMU) records into EgoMotion."""
        oxts_dir = self.dir.parent / "oxts"
        if not oxts_dir.is_dir():
            return [None] * len(self.files)
        motions: list[EgoMotion | None] = []
        for f in self.files:
            txt = oxts_dir / f"{f.stem}.txt"
            ego: EgoMotion | None = None
            if txt.is_file():
                try:
                    v = np.fromstring(txt.read_text(), sep=" ")
                    if v.size >= 23:
                        ego = EgoMotion(vx=float(v[8]), vy=float(v[9]), wz=float(v[22]))
                except (ValueError, OSError):
                    ego = None
            motions.append(ego)
        return motions

    @property
    def has_labels(self) -> bool:
        return bool(self.gt_frames)

    @property
    def has_ego(self) -> bool:
        return any(m is not None for m in self.ego_motions)

    def __len__(self) -> int:
        return len(self.files)

    def frame_at(self, i: int) -> PointCloudFrame:
        file_i = i % len(self.files)
        return PointCloudFrame(
            timestamp=i / self.fps,
            points=load_kitti_bin(self.files[file_i]),
            seq=i,
            scene_id=self.scene_id,
            gt_boxes=list(self.gt_frames.get(file_i, [])),
            ego=self.ego_motions[file_i],
            scene_frame=file_i,
        )

    def frames(self) -> Iterator[PointCloudFrame]:
        for i in range(len(self.files)):
            yield self.frame_at(i)


_CAR_DIMS = np.array([4.2, 1.8, 1.6])
_PED_DIMS = np.array([0.6, 0.6, 1.75])
_CYC_DIMS = np.array([1.8, 0.7, 1.7])


class _Actor:
    """A scripted moving object that emits a box-shaped point cluster."""

    def __init__(self, rng: np.random.Generator, cls: str, t0: float):
        self.cls = cls
        if cls == "car":
            self.dims = _CAR_DIMS * rng.uniform(0.9, 1.1, 3)
            speed = rng.uniform(5.0, 13.0)
            lane = rng.choice([-5.5, -2.0, 2.0, 5.5])
            self.pos0 = np.array([rng.uniform(-60, 60), lane, self.dims[2] / 2])
            heading = 0.0 if lane > 0 else math.pi
        elif cls == "pedestrian":
            self.dims = _PED_DIMS * rng.uniform(0.9, 1.1, 3)
            speed = rng.uniform(0.8, 1.8)
            self.pos0 = np.array([rng.uniform(-30, 30),
                                  rng.uniform(8, 14) * rng.choice([-1, 1]),
                                  self.dims[2] / 2])
            heading = rng.uniform(0, 2 * math.pi)
        else:
            self.dims = _CYC_DIMS * rng.uniform(0.9, 1.1, 3)
            speed = rng.uniform(3.0, 6.0)
            side = rng.choice([-1, 1])
            self.pos0 = np.array([rng.uniform(-50, 50), 7.2 * side, self.dims[2] / 2])
            heading = 0.0 if side > 0 else math.pi
        self.vel = np.array([speed * math.cos(heading), speed * math.sin(heading), 0.0])
        self.yaw = heading
        self.t0 = t0

    def pose_at(self, t: float) -> np.ndarray:
        pos = self.pos0 + self.vel * (t - self.t0)
        pos[0] = ((pos[0] + 75.0) % 150.0) - 75.0
        pos[1] = ((pos[1] + 25.0) % 50.0) - 25.0
        return pos

    def sample_points(self, rng: np.random.Generator, t: float, density: float) -> np.ndarray:
        """Sample LiDAR-like returns from the actor's box surface."""
        center = self.pose_at(t)
        dist = np.linalg.norm(center[:2])
        n = max(12, int(density * self.dims.prod() * 60 / max(dist, 5.0)))
        local = rng.uniform(-0.5, 0.5, (n, 3)) * self.dims
        axis = rng.integers(0, 3, n)
        sign = rng.choice([-0.5, 0.5], n)
        local[np.arange(n), axis] = sign * self.dims[axis]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pts = local @ rot.T + center
        intensity = rng.uniform(0.25, 0.8, (n, 1)).astype(np.float32)
        return np.hstack([pts.astype(np.float32), intensity])


class SyntheticScene:
    """Procedural driving scene: road, buildings, and scripted actors."""

    def __init__(self, scene_id: str = "synth_000", n_frames: int = SYNTH_N_FRAMES,
                 fps: float = 10.0, density: float = 1.0, seed: int | None = None):
        self.scene_id = scene_id
        self.n_frames = n_frames
        self.fps = fps
        self.density = density
        seed = seed if seed is not None else abs(hash(scene_id)) % (2**31)
        self._rng = np.random.default_rng(seed)
        self._static = self._build_static()
        self._actors = self._spawn_actors()

    def _build_static(self) -> np.ndarray:
        rng = self._rng
        chunks = []

        n_ground = int(22000 * self.density)
        gx = rng.uniform(-70, 70, n_ground)
        gy = rng.uniform(-30, 30, n_ground)
        gz = -0.02 * np.abs(gy) + rng.normal(0, 0.025, n_ground)
        gi = rng.uniform(0.05, 0.3, n_ground)
        chunks.append(np.stack([gx, gy, gz, gi], axis=1))

        for side in (-1, 1):
            x0 = -70.0
            while x0 < 70:
                w = rng.uniform(8, 20)
                h = rng.uniform(4, 14)
                depth = rng.uniform(16, 22) * side
                n_b = int(self.density * w * h * 1.6)
                bx = rng.uniform(x0, x0 + w, n_b)
                by = depth + rng.normal(0, 0.1, n_b)
                bz = rng.uniform(0, h, n_b)
                bi = rng.uniform(0.3, 0.9, n_b)
                chunks.append(np.stack([bx, by, bz, bi], axis=1))
                x0 += w + rng.uniform(2, 8)

        for _ in range(14):
            px, py = rng.uniform(-60, 60), rng.uniform(7, 15) * rng.choice([-1, 1])
            n_p = int(80 * self.density)
            pz = rng.uniform(0, rng.uniform(3, 6), n_p)
            pts = np.stack([
                px + rng.normal(0, 0.15, n_p),
                py + rng.normal(0, 0.15, n_p),
                pz,
                rng.uniform(0.2, 0.6, n_p),
            ], axis=1)
            chunks.append(pts)

        return np.vstack(chunks).astype(np.float32)

    def _spawn_actors(self) -> list[_Actor]:
        rng = self._rng
        actors = [_Actor(rng, "car", 0.0) for _ in range(rng.integers(6, 10))]
        actors += [_Actor(rng, "pedestrian", 0.0) for _ in range(rng.integers(3, 6))]
        actors += [_Actor(rng, "cyclist", 0.0) for _ in range(rng.integers(1, 3))]
        return actors

    def __len__(self) -> int:
        return self.n_frames

    def frame_at(self, i: int) -> PointCloudFrame:
        t = i / self.fps
        rng = np.random.default_rng(i * 7919 + 13)
        chunks = [self._static]
        gt: list[GroundTruthBox] = []
        for actor_idx, actor in enumerate(self._actors):
            center = actor.pose_at(t)
            if abs(center[0]) > 75 or abs(center[1]) > 28:
                continue
            chunks.append(actor.sample_points(rng, t, self.density))
            gt.append(GroundTruthBox(
                cls=actor.cls,
                center=center.copy(),
                dims=actor.dims.copy(),
                yaw=actor.yaw,
                velocity=actor.vel[:2].copy(),
                track_id=actor_idx,
            ))
        pts = np.vstack(chunks)
        pts = pts + rng.normal(0, 0.008, pts.shape).astype(np.float32)
        return PointCloudFrame(timestamp=t, points=pts.astype(np.float32), seq=i,
                               scene_id=self.scene_id, gt_boxes=gt, scene_frame=i)

    def frames(self) -> Iterator[PointCloudFrame]:
        for i in range(self.n_frames):
            yield self.frame_at(i)


def list_scenes() -> list[dict]:
    """Enumerate available scenes: KITTI sequences on disk plus synthetic ones."""
    scenes = []
    kitti_root = DATA_ROOT / "kitti" / "sequences"
    if kitti_root.is_dir():
        for seq_dir in sorted(kitti_root.iterdir()):
            velo = seq_dir / "velodyne"
            if velo.is_dir() and any(velo.glob("*.bin")):
                scenes.append({
                    "id": f"kitti_{seq_dir.name}",
                    "source": "kitti",
                    "n_frames": len(list(velo.glob("*.bin"))),
                    "fps": 10.0,
                })
    for i in range(3):
        scenes.append({
            "id": f"synth_{i:03d}",
            "source": "synthetic",
            "n_frames": SYNTH_N_FRAMES,
            "fps": 10.0,
        })
    return scenes


def open_scene(scene_id: str) -> Dataset:
    if scene_id.startswith("kitti_"):
        seq = scene_id.removeprefix("kitti_")
        return KittiSequence(DATA_ROOT / "kitti" / "sequences" / seq / "velodyne",
                             scene_id=scene_id)
    if scene_id.startswith("synth_"):
        return SyntheticScene(scene_id=scene_id)
    raise KeyError(f"unknown scene: {scene_id}")

