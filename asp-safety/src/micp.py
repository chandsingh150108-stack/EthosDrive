"""MICP-style MILP repair baseline using SciPy HiGHS (S38).

This is a stronger constrained baseline than the linearised z3 model:

- speed is bounded by a 12-gon inscribed in the Euclidean v_max disk
  (the z3 baseline used an L1 cap);
- clearance is an 8-direction (octagon) keep-out with binary selection
  and big-M, not a single axis-aligned square;
- following, lane bounds, comfort and forward progress are linear;
- the objective minimises total absolute deviation from the plan.

The formulation is a mixed-integer *linear* program approximating the
mixed-integer convex program (MICP) used by trajectory-repair work. It is
solved with SciPy's HiGHS MILP, so no extra dependency is needed.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from stl import build_specs, evaluate, lane_geom, limits_from_map
from stl import nearest_lane, trace_from_points


def micp_available() -> bool:
    try:
        from scipy.optimize import milp  # noqa: F401
    except Exception:
        return False
    return True


def _lead(agents, t, point):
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


def _near_agents_to_path(agents, points, radius, limit):
    scored = []
    for traj in agents:
        if len(traj) == 0:
            continue
        n = min(len(traj), len(points))
        dist = float(np.min(np.linalg.norm(points[:n] - traj[:n], axis=1)))
        if dist <= radius:
            scored.append((dist, traj))
    scored.sort(key=lambda item: item[0])
    return [traj for _, traj in scored[:limit]]


def _status(res) -> str:
    labels = {
        0: "optimal",
        1: "time_limit",
        2: "infeasible",
        3: "unbounded",
        4: "other",
    }
    return labels.get(int(getattr(res, "status", 4)), "other")


class MICPRepairer:
    """MILP approximation of the MICP trajectory-repair baseline."""

    def __init__(
        self,
        time_limit_s: float = 5.0,
        max_agents: int = 5,
        clearance_radius_m: float = 30.0,
        clearance_m: float = 5.0,
        speed_sides: int = 12,
        clearance_sides: int = 8,
        max_step_m: float = 6.0,
        big_m: float = 200.0,
    ):
        self.time_limit_s = float(time_limit_s)
        self.max_agents = int(max_agents)
        self.clearance_radius_m = float(clearance_radius_m)
        self.clearance_m = float(clearance_m)
        self.speed_sides = int(speed_sides)
        self.clearance_sides = int(clearance_sides)
        self.max_step_m = float(max_step_m)
        self.big_m = float(big_m)

    def repair(
        self,
        points: np.ndarray,
        agents: Optional[Sequence[np.ndarray]] = None,
        map_data: Optional[Dict] = None,
    ) -> Dict:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix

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
                "binaries": 0,
                "deviation_m": 0.0,
            }

        selected = _near_agents_to_path(
            agents,
            original,
            self.clearance_radius_m,
            self.max_agents,
        )
        n_bin = len(selected) * t_count * self.clearance_sides
        n = 6 * t_count + (t_count - 1) + n_bin

        def xi(t):
            return t

        def yi(t):
            return t_count + t

        def dxp(t):
            return 2 * t_count + t

        def dxn(t):
            return 3 * t_count + t

        def dyp(t):
            return 4 * t_count + t

        def dyn(t):
            return 5 * t_count + t

        def spdi(s):
            return 6 * t_count + s

        def zi(a, t, k):
            return 6 * t_count + (t_count - 1) + (
                (a * t_count + t) * self.clearance_sides + k
            )

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        lb: List[float] = []
        ub: List[float] = []

        def add(row, lo, hi):
            r = len(lb)
            for idx, val in row:
                if abs(val) > 1e-12:
                    rows.append(r)
                    cols.append(idx)
                    vals.append(val)
            lb.append(lo)
            ub.append(hi)

        max_step = max(self.max_step_m, float(np.max(np.diff(original[:, 0]))))
        for t in range(t_count):
            add(
                [(dxp(t), 1.0), (dxn(t), -1.0), (xi(t), -1.0)],
                -original[t, 0],
                -original[t, 0],
            )
            add(
                [(dyp(t), 1.0), (dyn(t), -1.0), (yi(t), -1.0)],
                -original[t, 1],
                -original[t, 1],
            )
        for s in range(t_count - 1):
            add([(xi(s), 1.0), (xi(s + 1), -1.0)], -np.inf, 0.0)
            add([(xi(s + 1), 1.0), (xi(s), -1.0)], -np.inf, max_step)

        radius = limits.speed_limit * math.cos(math.pi / self.speed_sides)
        for s in range(t_count - 1):
            for k in range(self.speed_sides):
                theta = 2.0 * math.pi * k / self.speed_sides
                cx, cy = math.cos(theta), math.sin(theta)
                add(
                    [(xi(s + 1), cx), (xi(s), -cx),
                     (yi(s + 1), cy), (yi(s), -cy)],
                    -np.inf,
                    radius,
                )

        for s in range(t_count - 1):
            dx = [(xi(s + 1), 1.0), (xi(s), -1.0)]
            dy = [(yi(s + 1), 1.0), (yi(s), -1.0)]
            for coef, row in ((1.0, dx), (-1.0, dx), (1.0, dy), (-1.0, dy)):
                add([(spdi(s), 1.0)] + [(i, -coef * v) for i, v in row],
                    0.0, np.inf)
        for s in range(t_count - 2):
            add([(spdi(s + 1), 1.0), (spdi(s), -1.0)], -np.inf, limits.a_max)
            add([(spdi(s), 1.0), (spdi(s + 1), -1.0)], -np.inf, limits.a_max)

        if not geom.empty:
            for t in range(1, t_count):
                _, half, center_y = nearest_lane(original[t], geom)
                if not np.isfinite(half):
                    continue
                margin = max(0.0, half - limits.lane_margin_m)
                add([(yi(t), 1.0)], center_y - margin, center_y + margin)

        for t in range(t_count):
            lead = _lead(agents, t, original[t])
            if lead is not None:
                spd = spdi(min(t, t_count - 2))
                add(
                    [(xi(t), 1.0), (spd, limits.headway_s)],
                    -np.inf,
                    float(lead[0]) - limits.min_gap_m,
                )

        for a, traj in enumerate(selected):
            for t in range(t_count):
                if t >= len(traj):
                    continue
                ax, ay = float(traj[t, 0]), float(traj[t, 1])
                for k in range(self.clearance_sides):
                    theta = 2.0 * math.pi * k / self.clearance_sides
                    nx, ny = math.cos(theta), math.sin(theta)
                    rhs = nx * ax + ny * ay + self.clearance_m - self.big_m
                    add(
                        [(xi(t), nx), (yi(t), ny), (zi(a, t, k), -self.big_m)],
                        rhs,
                        np.inf,
                    )
                add(
                    [(zi(a, t, k), 1.0) for k in range(self.clearance_sides)],
                    1.0,
                    1.0,
                )

        vmax = limits.speed_limit
        lo = np.zeros(n, dtype=float)
        hi = np.full(n, np.inf, dtype=float)
        hi[0:t_count] = 60.0
        lo[0:t_count] = 0.0
        lo[t_count:2 * t_count] = -20.0
        hi[t_count:2 * t_count] = 20.0
        hi[2 * t_count:6 * t_count] = self.big_m
        if t_count - 1:
            hi[6 * t_count:6 * t_count + t_count - 1] = vmax * 1.2
        hi[6 * t_count + t_count - 1:] = 1.0
        lo[xi(0)] = original[0, 0]
        hi[xi(0)] = original[0, 0]
        lo[yi(0)] = original[0, 1]
        hi[yi(0)] = original[0, 1]

        integrality = np.zeros(n, dtype=int)
        integrality[6 * t_count + t_count - 1:] = 1
        c = np.zeros(n, dtype=float)
        c[2 * t_count:6 * t_count] = 1.0

        matrix = csr_matrix((vals, (rows, cols)), shape=(len(lb), n))
        constraints = LinearConstraint(matrix, np.asarray(lb), np.asarray(ub))
        started = time.perf_counter()
        res = milp(
            c,
            integrality=integrality,
            bounds=Bounds(lo, hi),
            constraints=[constraints],
            options={
                "time_limit": self.time_limit_s,
                "mip_rel_gap": 0.01,
                "disp": False,
            },
        )
        solve_ms = (time.perf_counter() - started) * 1000.0

        repaired = original
        if res.x is not None and np.all(np.isfinite(res.x)):
            repaired = np.column_stack(
                [np.asarray(res.x[0:t_count]), np.asarray(res.x[t_count:2 * t_count])]
            )
        final = evaluate(specs, trace_from_points(repaired, agents, geom))
        return {
            "points": repaired,
            "status": _status(res),
            "solve_ms": float(solve_ms),
            "initial_worst": float(initial["worst"]),
            "final_worst": float(final["worst"]),
            "fixed": bool(final["worst"] >= 0.05),
            "constraints": int(len(lb)),
            "binaries": int(n_bin),
            "deviation_m": float(
                np.mean(np.linalg.norm(repaired - original, axis=1))
            ),
        }
