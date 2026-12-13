"""Collision-risk assessment relative to the ego vehicle."""

from __future__ import annotations

import math
from collections.abc import Sequence

EGO_HALF_LENGTH_M = 2.4
EGO_HALF_WIDTH_M = 0.95
SAFETY_MARGIN_M = 0.3
# The ego may swerve: its possible path widens sideways by this much per second ahead.
LATERAL_SPREAD_MPS = 0.6
HORIZON_S = 10.0

CRITICAL_S = 1.5
WARNING_S = 3.5


def compute_ttc(pos: Sequence[float], vel: Sequence[float], dims: Sequence[float],
                yaw: float = 0.0, spread: float = LATERAL_SPREAD_MPS) -> float | None:
    """Seconds until the object's box first touches the ego's widening box, or None."""
    px, py = float(pos[0]), float(pos[1])
    vx, vy = float(vel[0]), float(vel[1])
    hl, hw = float(dims[0]) / 2.0, float(dims[1]) / 2.0
    c, s = math.cos(yaw), math.sin(yaw)
    obj = [(px + c * dx - s * dy, py + s * dx + c * dy)
           for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))]
    ex, ey = EGO_HALF_LENGTH_M + SAFETY_MARGIN_M, EGO_HALF_WIDTH_M + SAFETY_MARGIN_M
    ego = ((ex, ey), (ex, -ey), (-ex, -ey), (-ex, ey))

    t_enter, t_exit = 0.0, HORIZON_S
    for ax, ay in ((1.0, 0.0), (0.0, 1.0), (c, s), (-s, c)):
        e = [x * ax + y * ay for x, y in ego]
        o = [x * ax + y * ay for x, y in obj]
        e_min, e_max, o_min, o_max = min(e), max(e), min(o), max(o)
        speed = vx * ax + vy * ay
        grow = spread * abs(ay)
        for gap, rate in ((o_min - e_max, speed - grow), (e_min - o_max, -speed - grow)):
            if abs(rate) < 1e-9:
                if gap > 0:
                    return None
            elif rate > 0:
                if gap > 0:
                    return None
                t_exit = min(t_exit, -gap / rate)
            else:
                t_enter = max(t_enter, -gap / rate)
        if t_enter > t_exit:
            return None
    return t_enter


def risk_level(ttc: float | None) -> str:
    if ttc is None:
        return "none"
    if ttc < CRITICAL_S:
        return "critical"
    if ttc < WARNING_S:
        return "warning"
    return "low"


def annotate(obj: dict, rel_vel: tuple[float, float] | list[float] | None = None) -> dict:
    """Attach ttc/risk fields to a serialized track dict, in place."""
    vel = rel_vel if rel_vel is not None else obj["vel"]
    ttc = compute_ttc(obj["pos"], vel, obj["dim"], obj.get("yaw", 0.0))
    obj["ttc"] = round(ttc, 2) if ttc is not None else None
    obj["risk"] = risk_level(ttc)
    return obj
