"""Frenet sampling planner for the CommonRoad adapter (S38).

This is a small but real local motion planner: it samples lateral offsets
and target speeds along a lane reference, rolls each candidate out on the
1 s checker grid, rejects collisions/lane/speed violations, and picks the
lowest-cost feasible candidate. It is not the official CommonRoad
reactive planner, but it replaces the pure-pursuit reference tracker with
a planner that explicitly reasons about agents, lane bounds and speed.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from stl import (
    point_at_arc,
    polyline_length,
    project_to_polyline,
)

COLLISION_RADIUS_M = 2.5
LANE_MARGIN_M = 0.3


def _candidate_points(reference, s0, speed, lateral, t_count, dt):
    total = polyline_length(reference)
    points = []
    for t in range(t_count):
        s = min(max(s0 + speed * t * dt, 0.0), total)
        base, tangent = point_at_arc(reference, s)
        left = np.array([-tangent[1], tangent[0]])
        points.append(base + lateral * left)
    return np.asarray(points)


def _min_clearance(points, agents):
    best = float("inf")
    for t in range(len(points)):
        for traj in agents:
            if t < len(traj):
                best = min(
                    best, float(np.linalg.norm(points[t] - traj[t]))
                )
    return best


def plan_frenet(
    reference,
    ego_pos,
    ego_theta: float,
    ego_speed: float,
    agents: Optional[Sequence[np.ndarray]] = None,
    lane_half_width: float = 1.75,
    speed_limit: float = 13.4,
    horizon_steps: int = 4,
    dt: float = 1.0,
) -> Dict:
    """Sample lateral offsets and speeds and return the best feasible plan."""
    del ego_theta  # the reference supplies the heading; kept for API parity
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 2 or reference.shape[1] != 2:
        raise ValueError("reference must be (N, 2)")
    agents = list(agents or [])
    ego_pos = np.asarray(ego_pos, dtype=float).reshape(2)
    s0, _, _ = project_to_polyline(ego_pos, reference)
    base, tangent = point_at_arc(reference, s0)
    left = np.array([-tangent[1], tangent[0]])
    d0 = float(np.dot(ego_pos - base, left))

    max_d = max(0.5, float(lane_half_width) - LANE_MARGIN_M)
    offsets = sorted(
        {
            round(value, 4)
            for value in (-max_d, -max_d / 2.0, 0.0, max_d / 2.0, max_d)
        }
    )
    speeds = sorted(
        {
            round(min(value, speed_limit), 4)
            for value in (0.0, 3.0, 6.0, 9.0, 12.0, float(ego_speed))
        }
    )

    candidates = []
    for speed in speeds:
        if speed <= 0.05:
            points = np.repeat(ego_pos[None, :], horizon_steps, axis=0)
        else:
            points = _candidate_points(
                reference, s0, speed, 0.0, horizon_steps, dt
            )
        for lateral in offsets:
            if speed <= 0.05:
                cand = points
            else:
                cand = _candidate_points(
                    reference, s0, speed, lateral, horizon_steps, dt
                )
            cand[0] = ego_pos
            clearance = _min_clearance(cand, agents) if agents else float("inf")
            collision = bool(agents and clearance < COLLISION_RADIUS_M)
            lane_ok = abs(lateral) <= max_d + 1e-9
            speed_ok = speed <= speed_limit + 1e-9
            feasible = lane_ok and speed_ok and not collision
            penalty = 0.0
            if collision:
                penalty = 1000.0 * (COLLISION_RADIUS_M - clearance)
            if not lane_ok:
                penalty += 1000.0 * (abs(lateral) - max_d)
            cost = (
                -1.0 * speed
                + 0.5 * abs(lateral - d0)
                + 0.2 * abs(lateral)
                + penalty
            )
            candidates.append(
                {
                    "points": cand,
                    "speed": float(speed),
                    "lateral": float(lateral),
                    "clearance": float(clearance),
                    "collision": collision,
                    "lane_ok": lane_ok,
                    "speed_ok": speed_ok,
                    "feasible": feasible,
                    "cost": float(cost),
                }
            )

    feasible = [c for c in candidates if c["feasible"]]
    status = "optimal"
    if feasible:
        chosen = min(feasible, key=lambda c: c["cost"])
    else:
        # No candidate is collision-free. Still return a moving plan:
        # a stationary "plan" for a moving ego is a start-state artifact
        # (it repeats ego_pos at every step and cannot be repaired by a
        # downstream plan corrector). Prefer the largest clearance among
        # the moving candidates; only fall back to standstill when the
        # ego is already stopped.
        moving = [c for c in candidates if c["speed"] > 0.05]
        chosen = max(
            moving or candidates, key=lambda c: (c["clearance"], -c["speed"])
        )
        status = "no_feasible_candidate"
    return {
        "points": chosen["points"],
        "speed_ms": chosen["speed"],
        "lateral_m": chosen["lateral"],
        "clearance_m": chosen["clearance"],
        "collision": chosen["collision"],
        "feasible": chosen["feasible"],
        "candidates": len(candidates),
        "feasible_candidates": len(feasible),
        "status": status,
    }
