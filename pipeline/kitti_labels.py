"""KITTI raw tracklet ground truth."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASS_MAP = {
    "Car": "car",
    "Van": "car",
    "Pedestrian": "pedestrian",
    "Person (sitting)": "pedestrian",
    "Cyclist": "cyclist",
}


CAM_FOV_HALF_TAN = 0.9
CAM_MIN_X = 0.5


def in_camera_fov(x: float, y: float) -> bool:
    return x > CAM_MIN_X and abs(y) <= x * CAM_FOV_HALF_TAN


@dataclass
class Tracklet:
    track_id: int
    cls: str
    dims: np.ndarray
    first_frame: int
    positions: np.ndarray
    yaws: np.ndarray

    @property
    def last_frame(self) -> int:
        return self.first_frame + len(self.positions) - 1


def parse_tracklets(xml_path: str | Path) -> list[Tracklet]:
    root = ET.parse(str(xml_path)).getroot()
    tracklets: list[Tracklet] = []
    container = root.find("tracklets")
    if container is None:
        return tracklets
    for item in container.findall("item"):
        obj_type = item.findtext("objectType", "")
        cls = CLASS_MAP.get(obj_type)
        if cls is None:
            continue
        h = float(item.findtext("h", "0"))
        w = float(item.findtext("w", "0"))
        l = float(item.findtext("l", "0"))
        first_frame = int(item.findtext("first_frame", "0"))
        poses = item.find("poses")
        if poses is None:
            continue
        positions, yaws = [], []
        for pose in poses.findall("item"):
            tx = float(pose.findtext("tx", "0"))
            ty = float(pose.findtext("ty", "0"))
            tz = float(pose.findtext("tz", "0"))
            positions.append([tx, ty, tz + h / 2.0])
            yaws.append(float(pose.findtext("rz", "0")))
        tracklets.append(Tracklet(
            track_id=len(tracklets),
            cls=cls,
            dims=np.array([l, w, h]),
            first_frame=first_frame,
            positions=np.array(positions),
            yaws=np.array(yaws),
        ))
    return tracklets


def tracklets_to_frames(tracklets: list[Tracklet], fps: float = 10.0):
    """Expand tracklets into {frame_index: [GroundTruthBox, ...]}."""
    from .loader import GroundTruthBox

    frames: dict[int, list] = {}
    for trk in tracklets:
        n = len(trk.positions)
        for k in range(n):
            if n > 1:
                k0, k1 = (k - 1, k) if k == n - 1 else (k, k + 1)
                vel = (trk.positions[k1, :2] - trk.positions[k0, :2]) * fps
            else:
                vel = np.zeros(2)
            frames.setdefault(trk.first_frame + k, []).append(GroundTruthBox(
                cls=trk.cls,
                center=trk.positions[k].copy(),
                dims=trk.dims.copy(),
                yaw=float(trk.yaws[k]),
                velocity=vel,
                track_id=trk.track_id,
            ))
    return frames


def load_tracklet_frames(xml_path: str | Path, fps: float = 10.0):
    return tracklets_to_frames(parse_tracklets(xml_path), fps=fps)

