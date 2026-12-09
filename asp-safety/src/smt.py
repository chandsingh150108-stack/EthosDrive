"""SMT baseline for trajectory repair using z3 (S38).

This is a SMT formulation over the four checker-grid points. It
uses linear real arithmetic with a conservative L-infinity speed cap and
axis-aligned clearance disjunctions, and minimises deviation from the
original plan. The result is then scored by the same ASP checker and the
same STL robustness suite as the other baselines.

The formulation is intentionally simple and documented:
xNM 
- speed: ``v_s >= |dx_s| + |dy_s|`` and ``v_s <= vmax`` (an L1 cap,
  which conservatively implies the Euclidean speed cap);
- following: ``lead_x - x_t >= min_gap + headway * v_t`` using the
  L1 speed upper bound;
- clearance: ``|x_t - ax| >= c`` OR ``|y_t - ay| >= c`` (axis-aligned,
  conservative in the sense that one separated axis implies Euclidean
  separation >= c);
- lane keeping: a lateral interval from the nearest lane centerline;
- comfort: adjacent speed-variable differences bounded by ``a_max``.

z3 is imported lazily so the rest of the suite runs without it.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from stl import (
    build_specs,
    evaluate,
    lane_geom,
    limits_from_map,
    nearest_lane,
    trace_from_points,
)


def smt_available() -> bool:
    try:
        import z3  # noqa: F401
    except Exception:
        return False
    return True


def _lead_trajectory(
    agents: Sequence[np.ndarray], t: int, point: np.ndarray
) -> Optional[np.ndarray]:
    best = None
    best_dx = float("inf")
    for traj in agents:
        if t >= len(traj):
            continue
        dx = float(traj[t, 0] - point[0])
        dy = float(traj[t, 1] - point[1])
        if dx > 0.0 and abs(dy) <= 2.0 and dx < best_dx:
            best_dx = dx
            best = traj[t]
    return best


def _near_agents(
    agents: Sequence[np.ndarray], point: np.ndarray, radius: float, limit: int
) -> List[np.ndarray]:
    scored = []
    for traj in agents:
        if len(traj) == 0:
            continue
        dist = float(np.min(np.linalg.norm(traj - point, axis=1)))
        if dist <= radius:
            scored.append((dist, traj))
    scored.sort(key=lambda item: item[0])
    return [traj for _, traj in scored[:limit]]


def _to_float(value) -> float:
    if hasattr(value, "numerator_as_long") and hasattr(value, "denominator_as_long"):
        den = float(value.denominator_as_long())
        if den == 0.0:
            return 0.0
        return float(value.numerator_as_long()) / den
    return float(value)


class SMTRepairer:
    """z3 Optimize repair over the checker-grid points."""

    def __init__(
        self,
        timeout_ms: int = 2000,
        max_agents: int = 5,
        clearance_radius_m: float = 30.0,
        max_step_m: float = 6.0,
        max_deviation_m: float = 20.0,
    ):
        self.timeout_ms = int(timeout_ms)
        self.max_agents = int(max_agents)
        self.clearance_radius_m = float(clearance_radius_m)
        self.max_step_m = float(max_step_m)
        self.max_deviation_m = float(max_deviation_m)

    def repair(
        self,
        points: np.ndarray,
        agents: Optional[Sequence[np.ndarray]] = None,
        map_data: Optional[Dict] = None,
    ) -> Dict:
        import z3

        original = np.asarray(points, dtype=float).copy()
        agents = list(agents or [])
        geom = lane_geom(map_data)
        limits = limits_from_map(map_data)
        specs = build_specs(limits, len(original))
        initial = evaluate(specs, trace_from_points(original, agents, geom))

        t_count = len(original)
        if t_count < 2:
            return {
                "points": original,
                "status": "trivial",
                "solve_ms": 0.0,
                "initial_worst": float(initial["worst"]),
                "final_worst": float(initial["worst"]),
                "fixed": bool(initial["worst"] >= 0.05),
                "constraints": 0,
                "deviation_m": 0.0,
            }

        max_step = max(self.max_step_m, float(np.max(np.diff(original[:, 0]))))
        opt = z3.Optimize()
        opt.set("timeout", self.timeout_ms)
        xs = [z3.Real(f"x_{t}") for t in range(t_count)]
        ys = [z3.Real(f"y_{t}") for t in range(t_count)]
        opt.add(xs[0] == float(original[0, 0]))
        opt.add(ys[0] == float(original[0, 1]))
        for t in range(t_count):
            opt.add(xs[t] >= 0.0)
            opt.add(xs[t] <= 60.0)
            opt.add(ys[t] >= -20.0)
            opt.add(ys[t] <= 20.0)
        for t in range(1, t_count):
            _, half, center_y = nearest_lane(original[t], geom)
            if np.isfinite(half):
                margin = max(0.0, half - limits.lane_margin_m)
                opt.add(ys[t] >= center_y - margin)
                opt.add(ys[t] <= center_y + margin)
        for t in range(t_count - 1):
            opt.add(xs[t + 1] >= xs[t])
            opt.add(xs[t + 1] - xs[t] <= max_step)

        speeds = [z3.Real(f"v_{s}") for s in range(t_count - 1)]
        for s in range(t_count - 1):
            dx = xs[s + 1] - xs[s]
            dy = ys[s + 1] - ys[s]
            opt.add(speeds[s] >= z3.Abs(dx) + z3.Abs(dy))
            opt.add(speeds[s] >= 0.0)
            opt.add(speeds[s] <= limits.speed_limit)
        for s in range(1, t_count - 1):
            opt.add(speeds[s] - speeds[s - 1] <= limits.a_max)
            opt.add(speeds[s - 1] - speeds[s] <= limits.a_max)

        for t in range(t_count):
            lead = _lead_trajectory(agents, t, original[t])
            if lead is not None:
                spd = speeds[min(t, t_count - 2)]
                required = limits.min_gap_m + limits.headway_s * spd
                opt.add(xs[t] <= float(lead[0]) - required)

        for t in range(t_count):
            for traj in _near_agents(
                agents, original[t], self.clearance_radius_m, self.max_agents
            ):
                if t >= len(traj):
                    continue
                ax, ay = float(traj[t, 0]), float(traj[t, 1])
                opt.add(
                    z3.Or(
                        z3.Abs(xs[t] - ax) >= limits.clearance_m,
                        z3.Abs(ys[t] - ay) >= limits.clearance_m,
                    )
                )

        deviation = []
        for t in range(t_count):
            deviation.append(z3.Abs(xs[t] - float(original[t, 0])))
            deviation.append(z3.Abs(ys[t] - float(original[t, 1])))
        opt.minimize(z3.Sum(deviation))

        started = time.perf_counter()
        result = opt.check()
        solve_ms = (time.perf_counter() - started) * 1000.0
        status = str(result)
        repaired = original
        if result == z3.sat or (str(result) == "unknown" and opt.model() is not None):
            model = opt.model()
            repaired = np.array(
                [
                    [
                        _to_float(model.eval(xs[t], model_completion=True)),
                        _to_float(model.eval(ys[t], model_completion=True)),
                    ]
                    for t in range(t_count)
                ],
                dtype=float,
            )
            if not np.all(np.isfinite(repaired)):
                repaired = original

        final = evaluate(
            specs, trace_from_points(repaired, agents, geom)
        )
        return {
            "points": repaired,
            "status": status,
            "solve_ms": float(solve_ms),
            "initial_worst": float(initial["worst"]),
            "final_worst": float(final["worst"]),
            "fixed": bool(final["worst"] >= 0.05),
            "constraints": len(opt.assertions()),
            "deviation_m": float(
                np.mean(np.linalg.norm(repaired - original, axis=1))
            ),
        }
