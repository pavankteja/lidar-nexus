"""ByteTrack-style multi-object tracking in 3D."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detection, bev_iou


@dataclass
class TrackerConfig:
    high_conf_threshold: float = 0.45
    low_conf_threshold: float = 0.1
    match_iou_threshold: float = 0.18
    center_dist_gate: float = 4.0
    min_hits_to_activate: int = 2
    max_age_lost: int = 8
    history_len: int = 30
    process_noise: float = 0.6
    measurement_noise: float = 0.25
    yaw_measurement_noise: float = 1.0
    yaw_max_step: float = 0.10
    yaw_from_vel_speed: float = 2.5
    predict_horizon_s: float = 3.0
    predict_dt_s: float = 0.3
    traj_steps: int = 15


class KalmanBox3D:
    """Constant-velocity Kalman filter over [x, y, z, vx, vy, vz, yaw, l, w, h]."""

    NX = 10
    NZ = 7

    def __init__(self, det: Detection, cfg: TrackerConfig, dt: float = 0.1):
        self.dt = dt
        self._f_dt = dt
        self.x: np.ndarray = np.zeros(self.NX)
        self.x[0:3] = det.center
        self.x[6] = det.yaw
        self.x[7:10] = det.dims

        self.P = np.eye(self.NX)
        self.P[3:6, 3:6] *= 50.0
        self.P[7:10, 7:10] *= 0.1

        self.F = np.eye(self.NX)
        self.F[0, 3] = self.F[1, 4] = self.F[2, 5] = dt

        self.H = np.zeros((self.NZ, self.NX))
        self.H[0, 0] = self.H[1, 1] = self.H[2, 2] = 1.0
        self.H[3, 6] = 1.0
        self.H[4, 7] = self.H[5, 8] = self.H[6, 9] = 1.0

        q = cfg.process_noise
        self.Q = np.eye(self.NX) * q * 0.1
        self.Q[3:6, 3:6] = np.eye(3) * q
        self.R = np.eye(self.NZ) * cfg.measurement_noise
        self.R[3, 3] = cfg.yaw_measurement_noise
        self.yaw_max_step = cfg.yaw_max_step

    def apply_ego_motion(self, dx: float, dy: float, dyaw: float) -> None:
        """Re-express the state in the *current* sensor frame after the ego moved."""
        c, s = math.cos(dyaw), math.sin(dyaw)
        rot = np.array([[c, s], [-s, c]])
        self.x[0:2] = rot @ (self.x[0:2] - np.array([dx, dy]))
        self.x[3:5] = rot @ self.x[3:5]
        self.x[6] -= dyaw
        t = np.eye(self.NX)
        t[0:2, 0:2] = rot
        t[3:5, 3:5] = rot
        self.P = t @ self.P @ t.T

    def predict(self, dt: float | None = None) -> None:
        """Advance the state by ``dt`` seconds (nominal frame interval default)."""
        step = self.dt if dt is None else dt
        if step != self._f_dt:
            self.F[0, 3] = self.F[1, 4] = self.F[2, 5] = step
            self._f_dt = step
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q * (step / self.dt)

    def update(self, det: Detection) -> None:
        z = np.array([*det.center, det.yaw, *det.dims])
        y = z - self.H @ self.x
        y[3] = (y[3] + np.pi / 2) % np.pi - np.pi / 2
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        dx = K @ y
        dx[6] = float(np.clip(dx[6], -self.yaw_max_step, self.yaw_max_step))
        self.x = self.x + dx
        self.P = (np.eye(self.NX) - K @ self.H) @ self.P

    def to_box7(self) -> np.ndarray:
        return np.array([*self.x[0:3], *self.x[7:10], self.x[6]])

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6]


class Track:
    _next_id = 1

    def __init__(self, det: Detection, cfg: TrackerConfig, frame_idx: int):
        self.id = Track._next_id
        Track._next_id += 1
        self.cls = det.cls
        self.kf = KalmanBox3D(det, cfg)
        self.cfg = cfg
        self.confidence = det.confidence
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.state = "active" if self.hits >= cfg.min_hits_to_activate else "tentative"
        self.born_at = frame_idx
        self.history: list[np.ndarray] = [det.center.copy()]
        self.out_yaw = float(det.yaw)

    def apply_ego_motion(self, dx: float, dy: float, dyaw: float) -> None:
        """Compensate the track (and its trail) for the ego's inter-frame motion."""
        self.kf.apply_ego_motion(dx, dy, dyaw)
        self.out_yaw -= dyaw
        c, s = math.cos(dyaw), math.sin(dyaw)
        rot = np.array([[c, s], [-s, c]])
        d = np.array([dx, dy])
        for p in self.history:
            p[0:2] = rot @ (p[0:2] - d)

    def predict(self, dt: float | None = None) -> None:
        self.kf.predict(dt)
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection) -> None:
        self.kf.update(det)
        self.confidence = det.confidence
        self.hits += 1
        self.time_since_update = 0
        if self.state == "tentative" and self.hits >= self.cfg.min_hits_to_activate:
            self.state = "active"
        elif self.state == "lost":
            self.state = "active"
        self.history.append(self.kf.x[0:3].copy())
        if len(self.history) > self.cfg.history_len:
            self.history.pop(0)

    def mark_missed(self) -> None:
        if self.state == "active":
            self.state = "lost"
        elif self.state == "tentative":
            self.state = "removed"
        if self.time_since_update > self.cfg.max_age_lost:
            self.state = "removed"

    def predict_trajectory(self) -> list[list[float]]:
        """Roll the constant-velocity model forward predict_horizon_s seconds."""
        cfg = self.cfg
        pos = self.kf.x[0:3]
        vel = self.kf.velocity
        var_p = float(np.trace(self.kf.P[0:3, 0:3])) / 3.0
        var_v = float(np.trace(self.kf.P[3:6, 3:6])) / 3.0
        steps = max(1, int(cfg.predict_horizon_s / cfg.predict_dt_s))
        out = []
        for k in range(1, steps + 1):
            t = k * cfg.predict_dt_s
            p = pos + vel * t
            sigma = float(np.sqrt(max(var_p + var_v * t * t, 0.0)))
            out.append([round(float(p[0]), 2), round(float(p[1]), 2),
                        round(float(p[2]), 2), round(sigma, 2)])
        return out

    def forecast(self) -> dict:
        """Fine-grained constant-velocity forecast with covariance propagation."""
        F = self.kf.F
        Q = self.kf.Q
        x: np.ndarray = self.kf.x.copy()
        P = self.kf.P.copy()
        positions: list[list[float]] = []
        sigmas: list[float] = []
        for _ in range(self.cfg.traj_steps):
            x = F @ x
            P = F @ P @ F.T + Q
            positions.append([round(float(x[0]), 2), round(float(x[1]), 2),
                              round(float(x[2]), 2)])
            sigmas.append(round(float(np.sqrt(max(P[0, 0] + P[1, 1], 0.0))), 3))
        return {"positions": positions, "sigmas": sigmas}

    def out_heading(self) -> float:
        """Slew-limited rendered heading; advances ``out_yaw`` once per frame."""
        vel = self.kf.velocity
        speed = float(np.hypot(vel[0], vel[1]))
        if speed > self.cfg.yaw_from_vel_speed:
            target = float(math.atan2(vel[1], vel[0]))
        else:
            target = float(self.kf.x[6])
        diff = (target - self.out_yaw + math.pi / 2) % math.pi - math.pi / 2
        diff = max(-self.cfg.yaw_max_step, min(self.cfg.yaw_max_step, diff))
        self.out_yaw += diff
        return self.out_yaw

    def to_dict(self) -> dict:
        vel = self.kf.velocity
        speed = float(np.hypot(vel[0], vel[1]))
        yaw = self.out_heading()
        return {
            "id": self.id,
            "cls": self.cls,
            "pos": [round(float(v), 3) for v in self.kf.x[0:3]],
            "dim": [round(float(v), 3) for v in self.kf.x[7:10]],
            "yaw": round(yaw, 4),
            "vel": [round(float(vel[0]), 3), round(float(vel[1]), 3)],
            "conf": round(float(self.confidence), 3),
            "age": self.age,
            "trail": [[round(float(c), 2) for c in p] for p in self.history],
            "pred": self.predict_trajectory() if speed > 0.5 else [],
            "trajectory": (self.forecast() if speed > 0.5
                           else {"positions": [], "sigmas": []}),
        }


def _cost_matrix(tracks: list[Track], dets: list[Detection], gate: float) -> np.ndarray:
    """Cost = 1 - BEV IoU, with a centre-distance rescue term inside the gate."""
    cost = np.ones((len(tracks), len(dets)), dtype=np.float64)
    t_pos = np.array([t.kf.x[0:2] for t in tracks])
    d_pos = np.array([d.center[0:2] for d in dets])
    dists = np.linalg.norm(t_pos[:, None, :] - d_pos[None, :, :], axis=2)
    t_cls = np.array([t.cls for t in tracks])
    d_cls = np.array([d.cls for d in dets])
    candidate = (dists < max(gate, 8.0)) & (t_cls[:, None] == d_cls[None, :])

    for i, j in zip(*np.nonzero(candidate), strict=False):
        trk, det = tracks[i], dets[j]
        tbox = trk.kf.to_box7()
        iou = bev_iou(tbox, det.to_box7())
        if iou > 0:
            cost[i, j] = 1.0 - iou
        elif dists[i, j] < gate:
            cost[i, j] = 0.85 + 0.15 * (dists[i, j] / gate)
    return cost


def _match(tracks: list[Track], dets: list[Detection], cfg: TrackerConfig
           ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    cost = _cost_matrix(tracks, dets, cfg.center_dist_gate)
    rows, cols = linear_sum_assignment(cost)
    matches, um_tracks, um_dets = [], set(range(len(tracks))), set(range(len(dets)))
    for r, c in zip(rows, cols, strict=False):
        if cost[r, c] < 1.0 - 1e-9:
            matches.append((r, c))
            um_tracks.discard(r)
            um_dets.discard(c)
    return matches, sorted(um_tracks), sorted(um_dets)


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self.frame_idx = 0

    def update(self, detections: list[Detection], ego=None, dt: float = 0.1) -> list[Track]:
        cfg = self.cfg
        self.frame_idx += 1

        if ego is not None and (ego.vx or ego.vy or ego.wz):
            dx, dy, dyaw = ego.vx * dt, ego.vy * dt, ego.wz * dt
            for trk in self.tracks:
                trk.apply_ego_motion(dx, dy, dyaw)

        for trk in self.tracks:
            trk.predict(dt)

        high = [d for d in detections if d.confidence >= cfg.high_conf_threshold]
        low = [d for d in detections
               if cfg.low_conf_threshold <= d.confidence < cfg.high_conf_threshold]

        live = [t for t in self.tracks if t.state in ("active", "tentative", "lost")]
        matches, um_track_idx, um_det_idx = _match(live, high, cfg)
        for r, c in matches:
            live[r].update(high[c])

        leftovers = [live[i] for i in um_track_idx if live[i].state in ("active", "lost")]
        matches2, um_track_idx2, _ = _match(leftovers, low, cfg)
        for r, c in matches2:
            leftovers[r].update(low[c])

        matched_stage2 = {leftovers[r].id for r, _ in matches2}
        for i in um_track_idx:
            trk = live[i]
            if trk.id not in matched_stage2:
                trk.mark_missed()

        for c in um_det_idx:
            self.tracks.append(Track(high[c], cfg, self.frame_idx))

        self.tracks = [t for t in self.tracks if t.state != "removed"]
        return [t for t in self.tracks if t.state == "active"]

    @property
    def active_count(self) -> int:
        return sum(1 for t in self.tracks if t.state == "active")

