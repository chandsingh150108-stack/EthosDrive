"""Neutral physical/metric oracle for cross-method comparison (S38).

The ASP checker cannot be the only judge when comparing ASP, STL, SMT and
MICP: it encodes the ASP rule semantics and therefore favours ASP. This
oracle is independent of the rule engine. It scores a trajectory on
physical/metric properties only:

- minimum separation to tracked agents (collision at 2.5 m);
- lane containment (distance to the nearest lane centerline vs half width);
- speed cap and comfort bounds;
- forward progress.

It is not a legal oracle. It is a *common* yardstick every planner and
corrector can be scored against, so the comparison is not circular.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from stl import lane_geom, limits_from_map, nearest_lane, trace_from_points

COLLISION_RADIUS_M = 2.5
LANE_MARGIN_M = 0.3
DEFAULT_SPEED_LIMIT = 13.4
COMFORT_A_MAX = 3.0


def evaluate(
    trajectory,
    agents: Sequence[np.ndarray] = None,
    map_data: Dict = None,
) -> Dict:
    """Score one (T, 2) trajectory with the neutral oracle."""
    pts = np.asarray(trajectory, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"trajectory must be (T, 2), got {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("trajectory contains NaN/inf")
    agents = list(agents or [])
    geom = lane_geom(map_data)
    limits = limits_from_map(map_data)
    t_count = len(pts)
    if t_count == 0:
        raise ValueError("empty trajectory")

    min_clear = float("inf")
    for t in range(t_count):
        for traj in agents:
            if t < len(traj):
                min_clear = min(
                    min_clear, float(np.linalg.norm(pts[t] - traj[t]))
                )
    has_agents = bool(agents) and np.isfinite(min_clear)
    collision = bool(has_agents and min_clear < COLLISION_RADIUS_M)

    offsets = np.zeros(t_count, dtype=float)
    halves = np.full(t_count, np.inf, dtype=float)
    for t in range(t_count):
        dist, half, _ = nearest_lane(pts[t], geom)
        offsets[t] = dist
        halves[t] = half
    has_lanes = not geom.empty
    lane_violation = False
    off_road_ratio = 0.0
    if has_lanes and np.all(np.isfinite(halves)):
        allowed = np.maximum(halves - LANE_MARGIN_M, 0.0)
        lane_violation = bool(np.any(offsets > allowed + 1e-9))
        off_road_ratio = float(np.max(offsets / np.maximum(halves, 1e-9)))

    trace = trace_from_points(pts, agents, geom)
    speed_max = float(np.max(trace.speed)) if t_count else 0.0
    accel_max = float(np.max(np.abs(trace.accel))) if t_count else 0.0
    speed_violation = bool(speed_max > limits.speed_limit + 1e-9)
    comfort_violation = bool(accel_max > limits.a_max + 1e-9)
    progress = float(pts[-1, 0] - pts[0, 0])

    if has_agents:
        safety = 100.0 * min(1.0, max(0.0, min_clear / COLLISION_RADIUS_M))
    else:
        safety = 100.0
    legality = 100.0
    legality -= 40.0 if lane_violation else 0.0
    legality -= 40.0 if speed_violation else 0.0
    legality -= 20.0 if comfort_violation else 0.0
    legality = min(100.0, max(0.0, legality))
    progress_per_step = progress / max(t_count - 1, 1)
    progress_score = 100.0 * min(1.0, max(0.0, progress_per_step / 10.0))
    oracle_score = 0.5 * safety + 0.3 * legality + 0.2 * progress_score

    return {
        "collision": collision,
        "min_clearance_m": float(min_clear) if has_agents else None,
        "lane_violation": lane_violation,
        "lane_offset_max_m": float(np.max(offsets)) if has_lanes else None,
        "lane_half_width_min_m": (
            float(np.min(halves)) if has_lanes else None
        ),
        "off_road_ratio": off_road_ratio,
        "speed_max_ms": speed_max,
        "speed_limit_ms": float(limits.speed_limit),
        "speed_violation": speed_violation,
        "accel_max_abs": accel_max,
        "comfort_violation": comfort_violation,
        "progress_m": progress,
        "safety_score": float(safety),
        "legality_score": float(legality),
        "progress_score": float(progress_score),
        "oracle_score": float(oracle_score),
    }


def summarize_neutral(rows: Sequence[Dict]) -> Dict:
    """Aggregate rows that carry a ``neutral`` dict."""
    vals = [r["neutral"] for r in rows if isinstance(r.get("neutral"), dict)]
    n = len(vals)
    if n == 0:
        return {"n": 0}
    clearances = [
        v["min_clearance_m"]
        for v in vals
        if v.get("min_clearance_m") is not None
    ]
    return {
        "n": n,
        "mean_oracle_score": float(np.mean([v["oracle_score"] for v in vals])),
        "mean_safety_score": float(np.mean([v["safety_score"] for v in vals])),
        "mean_legality_score": float(
            np.mean([v["legality_score"] for v in vals])
        ),
        "mean_progress_m": float(np.mean([v["progress_m"] for v in vals])),
        "mean_min_clearance_m": (
            float(np.mean(clearances)) if clearances else None
        ),
        "collision_rate": float(np.mean([v["collision"] for v in vals])),
        "lane_violation_rate": float(
            np.mean([v["lane_violation"] for v in vals])
        ),
        "speed_violation_rate": float(
            np.mean([v["speed_violation"] for v in vals])
        ),
        "comfort_violation_rate": float(
            np.mean([v["comfort_violation"] for v in vals])
        ),
    }
