"""Discrete-time STL robustness and a REDriver-style repair baseline.

This module is an independent temporal-logic baseline for the ASP safety
layer. It implements a small but genuine subset of signal temporal logic
(STL) over discrete traces:

- atomic predicates as robustness vectors over time;
- ``always`` (G), ``eventually`` (F), ``and``, ``or``, ``not``, ``implies``;
- quantitative robustness (positive = satisfied, negative = violated).

The repairer ascends the worst-spec robustness with a numerical
gradient plus a small pattern search over global and per-point moves,
then projects onto kinematic / lane bounds. It is deliberately kept
small and dependency-free (NumPy only) so the ASP-vs-STL comparison is
empirical and reproducible on the frozen ten warm contexts.

This is a baseline, not a production STL tool: it models a subset of the
rule catalogue (speed, lane keeping, following, comfort, clearance) and
is evaluated by the ASP checker for final safety, so a repair that only
satisfies its own STL specs is still scored honestly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


INF = float("inf")


@dataclass
class Limits:
    """Baseline thresholds (meters, seconds, m/s, m/s^2)."""

    speed_limit: float = 13.4
    headway_s: float = 2.0
    min_gap_m: float = 2.0
    a_max: float = 3.0
    clearance_m: float = 5.0
    lane_margin_m: float = 0.3
    has_lanes: bool = False


@dataclass
class LaneGeom:
    """Flattened lane segments and half-widths."""

    segs: np.ndarray
    widths: np.ndarray

    @property
    def empty(self) -> bool:
        return self.segs.size == 0


@dataclass
class Trace:
    """Per-timestep signals derived from a planned path."""

    points: np.ndarray
    speed: np.ndarray
    accel: np.ndarray
    lane_offset: np.ndarray
    lane_half_width: np.ndarray
    lead_gap: np.ndarray
    agent_dist: np.ndarray
    red: Optional[np.ndarray] = None
    stopline_dist: Optional[np.ndarray] = None


class Expr:
    """STL expression returning a robustness vector over time."""

    def rho(self, trace: Trace) -> np.ndarray:
        raise NotImplementedError

    def __and__(self, other: "Expr") -> "Expr":
        return And(self, other)

    def __or__(self, other: "Expr") -> "Expr":
        return Or(self, other)

    def __invert__(self) -> "Expr":
        return Not(self)


class Pred(Expr):
    def __init__(self, name: str, fn: Callable[[Trace], np.ndarray]):
        self.name = name
        self.fn = fn

    def rho(self, trace: Trace) -> np.ndarray:
        return np.asarray(self.fn(trace), dtype=float)


class Always(Expr):
    def __init__(self, child: Expr, lo: int = 0, hi: Optional[int] = None):
        self.child = child
        self.lo = int(lo)
        self.hi = None if hi is None else int(hi)

    def rho(self, trace: Trace) -> np.ndarray:
        vals = self.child.rho(trace)
        n = vals.size
        hi = n - 1 if self.hi is None else min(self.hi, n - 1)
        out = np.full(n, INF, dtype=float)
        for t in range(n):
            a = min(n, t + self.lo)
            b = min(n, t + hi + 1)
            if a < b:
                out[t] = float(np.min(vals[a:b]))
        return out


class Eventually(Expr):
    def __init__(self, child: Expr, lo: int = 0, hi: Optional[int] = None):
        self.child = child
        self.lo = int(lo)
        self.hi = None if hi is None else int(hi)

    def rho(self, trace: Trace) -> np.ndarray:
        vals = self.child.rho(trace)
        n = vals.size
        hi = n - 1 if self.hi is None else min(self.hi, n - 1)
        out = np.full(n, -INF, dtype=float)
        for t in range(n):
            a = min(n, t + self.lo)
            b = min(n, t + hi + 1)
            if a < b:
                out[t] = float(np.max(vals[a:b]))
        return out


class And(Expr):
    def __init__(self, *children: Expr):
        self.children = children

    def rho(self, trace: Trace) -> np.ndarray:
        vals = [c.rho(trace) for c in self.children]
        return np.minimum.reduce(vals)


class Or(Expr):
    def __init__(self, *children: Expr):
        self.children = children

    def rho(self, trace: Trace) -> np.ndarray:
        vals = [c.rho(trace) for c in self.children]
        return np.maximum.reduce(vals)


class Not(Expr):
    def __init__(self, child: Expr):
        self.child = child

    def rho(self, trace: Trace) -> np.ndarray:
        return -self.child.rho(trace)


class Implies(Expr):
    def __init__(self, antecedent: Expr, consequent: Expr):
        self.antecedent = antecedent
        self.consequent = consequent

    def rho(self, trace: Trace) -> np.ndarray:
        return np.maximum(-self.antecedent.rho(trace), self.consequent.rho(trace))


def limits_from_map(map_data: Optional[Dict]) -> Limits:
    """Derive baseline thresholds from the ego-frame map dict."""
    limits = Limits()
    if not map_data:
        return limits
    lanes = map_data.get("lanes") or {}
    limits.has_lanes = bool(lanes)
    posted = map_data.get("speed_limit") or {}
    values = []
    for val in posted.values():
        try:
            values.append(float(val))
        except (TypeError, ValueError):
            continue
    if values:
        limits.speed_limit = float(min(values))
    return limits


def lane_geom(map_data: Optional[Dict]) -> LaneGeom:
    """Flatten ``lanes`` + ``lane_width`` into arrays (meters)."""
    if not map_data:
        return LaneGeom(np.zeros((0, 4)), np.zeros((0,)))
    lanes = map_data.get("lanes") or {}
    widths = map_data.get("lane_width") or {}
    segs: List[Tuple[float, float, float, float]] = []
    half: List[float] = []
    for lane_id, segments in lanes.items():
        width = widths.get(lane_id)
        try:
            w = float(width)
        except (TypeError, ValueError):
            continue
        for seg in segments or []:
            try:
                segs.append(
                    (
                        float(seg["x1"]),
                        float(seg["y1"]),
                        float(seg["x2"]),
                        float(seg["y2"]),
                    )
                )
                half.append(w / 2.0)
            except (KeyError, TypeError, ValueError):
                continue
    if not segs:
        return LaneGeom(np.zeros((0, 4)), np.zeros((0,)))
    return LaneGeom(np.asarray(segs, dtype=float), np.asarray(half, dtype=float))


def _nearest_lane(point: np.ndarray, geom: LaneGeom) -> Tuple[float, float, float]:
    """Return (distance, half-width, center_y) for the nearest segment."""
    if geom.empty:
        return INF, INF, float(point[1])
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = geom.segs.T
    vx, vy = x2 - x1, y2 - y1
    wx, wy = x - x1, y - y1
    denom = vx * vx + vy * vy
    t = np.where(denom > 1e-9, (wx * vx + wy * vy) / denom, 0.0)
    t = np.clip(t, 0.0, 1.0)
    px = x1 + t * vx
    py = y1 + t * vy
    dist = np.hypot(x - px, y - py)
    idx = int(np.argmin(dist))
    center_y = float(0.5 * (geom.segs[idx, 1] + geom.segs[idx, 3]))
    return float(dist[idx]), float(geom.widths[idx]), center_y


def nearest_lane(point: np.ndarray, geom: LaneGeom) -> Tuple[float, float, float]:
    """Public alias for the nearest-lane geometry helper."""
    return _nearest_lane(point, geom)


def _polyline_segments(ref: np.ndarray):
    a = ref[:-1]
    b = ref[1:]
    seg = b - a
    lengths = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    return a, seg, lengths, cum


def polyline_length(ref: np.ndarray) -> float:
    if ref is None or len(ref) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(ref, axis=0), axis=1)))


def project_to_polyline(point, ref):
    if ref is None or len(ref) == 0:
        return 0.0, float("inf"), 0
    if len(ref) == 1:
        return 0.0, float(np.linalg.norm(point - ref[0])), 0
    a, seg, lengths, cum = _polyline_segments(ref)
    denom = np.maximum(lengths * lengths, 1e-9)
    t = np.clip(np.sum((point - a) * seg, axis=1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * seg
    dist = np.linalg.norm(point - proj, axis=1)
    idx = int(np.argmin(dist))
    s = float(cum[idx] + t[idx] * lengths[idx])
    return s, float(dist[idx]), idx


def point_at_arc(ref: np.ndarray, s: float):
    total = polyline_length(ref)
    s = min(max(float(s), 0.0), total)
    a, seg, lengths, cum = _polyline_segments(ref)
    idx = int(np.searchsorted(cum, s, side="right") - 1)
    idx = min(max(idx, 0), len(a) - 1)
    if lengths[idx] <= 1e-9:
        return ref[idx].copy(), np.array([1.0, 0.0])
    t = (s - cum[idx]) / lengths[idx]
    point = a[idx] + t * seg[idx]
    tangent = seg[idx] / lengths[idx]
    return point, tangent


def _lead_gap(point: np.ndarray, agents: Sequence[np.ndarray], t: int) -> float:
    best = INF
    for traj in agents:
        if t >= len(traj):
            continue
        ax, ay = float(traj[t, 0]), float(traj[t, 1])
        dx, dy = ax - point[0], ay - point[1]
        if dx > 0.0 and abs(dy) <= 2.0:
            best = min(best, dx)
    return best


def _agent_distance(point: np.ndarray, agents: Sequence[np.ndarray], t: int) -> float:
    best = INF
    for traj in agents:
        if t >= len(traj):
            continue
        best = min(best, float(np.hypot(*(point - traj[t]))))
    return best


def trace_from_points(
    points: np.ndarray,
    agents: Optional[Sequence[np.ndarray]] = None,
    geom: Optional[LaneGeom] = None,
    dt: float = 1.0,
) -> Trace:
    """Build the STL signal trace from a (T, 2) path."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must be (T, 2), got {pts.shape}")
    t_count = len(pts)
    if t_count == 0:
        raise ValueError("empty trajectory")
    agents = list(agents or [])
    geom = geom or LaneGeom(np.zeros((0, 4)), np.zeros((0,)))

    if t_count >= 2:
        deltas = np.diff(pts, axis=0)
        seg_speed = np.linalg.norm(deltas, axis=1) / max(dt, 1e-9)
        speed = np.empty(t_count, dtype=float)
        speed[0] = seg_speed[0]
        speed[1:] = seg_speed
    else:
        speed = np.zeros(t_count, dtype=float)
    accel = np.diff(speed, prepend=speed[0]) / max(dt, 1e-9)

    lane_offset = np.zeros(t_count, dtype=float)
    lane_half = np.full(t_count, INF, dtype=float)
    for t in range(t_count):
        dist, half, _ = _nearest_lane(pts[t], geom)
        lane_offset[t] = dist
        lane_half[t] = half

    lead_gap = np.full(t_count, INF, dtype=float)
    agent_dist = np.full(t_count, INF, dtype=float)
    for t in range(t_count):
        lead_gap[t] = _lead_gap(pts[t], agents, t)
        agent_dist[t] = _agent_distance(pts[t], agents, t)

    return Trace(
        points=pts,
        speed=speed,
        accel=accel,
        lane_offset=lane_offset,
        lane_half_width=lane_half,
        lead_gap=lead_gap,
        agent_dist=agent_dist,
    )


def build_specs(limits: Limits, n_steps: int) -> List[Tuple[str, Expr]]:
    """Build the baseline specification set."""
    specs: List[Tuple[str, Expr]] = [
        (
            "speed_limit",
            Always(
                Pred(
                    "speed_limit",
                    lambda tr: limits.speed_limit - tr.speed,
                )
            ),
        ),
        (
            "comfort",
            Always(
                Pred(
                    "comfort",
                    lambda tr: limits.a_max - np.abs(tr.accel),
                )
            ),
        ),
    ]
    if limits.has_lanes:
        specs.append(
            (
                "lane_keeping",
                Always(
                    Pred(
                        "lane_keeping",
                        lambda tr: tr.lane_half_width
                        - limits.lane_margin_m
                        - tr.lane_offset,
                    )
                ),
            )
        )
    specs.append(
        (
            "following",
            Always(
                Pred(
                    "following",
                    lambda tr: tr.lead_gap
                    - (limits.min_gap_m + limits.headway_s * tr.speed),
                )
            ),
        )
    )
    specs.append(
        (
            "clearance",
            Always(
                Pred(
                    "clearance",
                    lambda tr: tr.agent_dist - limits.clearance_m,
                )
            ),
        )
    )
    return specs


def evaluate(
    specs: Sequence[Tuple[str, Expr]], trace: Trace
) -> Dict[str, float]:
    """Return per-spec robustness at t=0 plus the worst spec."""
    values = {}
    for name, expr in specs:
        values[name] = float(expr.rho(trace)[0])
    finite = {k: v for k, v in values.items() if np.isfinite(v)}
    if finite:
        worst_name = min(finite, key=finite.get)
        worst = float(finite[worst_name])
    else:
        worst_name = "none"
        worst = INF
    return {"values": values, "worst": worst, "worst_name": worst_name}


class STLRepairer:
    """Robustness-guided repair with kinematic/lane projection.

    The repairer treats the minimum spec robustness as the objective and
    searches a small neighbourhood: a numerical-gradient step, global
    longitudinal scaling, progressive segment slowing, a lateral shift,
    and per-point moves. T=0 is never moved.
    """

    def __init__(
        self,
        max_iters: int = 12,
        step_m: float = 1.5,
        tol: float = 0.05,
        eps_m: float = 0.05,
    ):
        self.max_iters = int(max_iters)
        self.step_m = float(step_m)
        self.tol = float(tol)
        self.eps_m = float(eps_m)

    def _project(
        self,
        points: np.ndarray,
        original: np.ndarray,
        limits: Limits,
        geom: LaneGeom,
    ) -> np.ndarray:
        out = np.asarray(points, dtype=float).copy()
        n = len(out)
        if n <= 1:
            return out
        out[0] = original[0]
        deltas = np.diff(original[:, 0])
        max_step = max(6.0, float(np.max(deltas)) if deltas.size else 6.0)
        for t in range(1, n):
            lo = out[t - 1, 0]
            hi = out[t - 1, 0] + max_step
            out[t, 0] = min(max(out[t, 0], lo), hi)
            out[t, 0] = min(max(out[t, 0], 0.0), 60.0)
        for t in range(1, n):
            _, half, center_y = _nearest_lane(original[t], geom)
            if np.isfinite(half):
                margin = max(0.0, half - limits.lane_margin_m)
                out[t, 1] = min(max(out[t, 1], center_y - margin), center_y + margin)
            else:
                out[t, 1] = min(
                    max(out[t, 1], original[t, 1] - 3.0),
                    original[t, 1] + 3.0,
                )
            out[t, 1] = min(max(out[t, 1], out[t - 1, 1] - 1.5), out[t - 1, 1] + 1.5)
        return out

    def _gradient(
        self,
        points: np.ndarray,
        agents: Sequence[np.ndarray],
        geom: LaneGeom,
        specs: Sequence[Tuple[str, Expr]],
        base: float,
    ) -> np.ndarray:
        grad = np.zeros_like(points, dtype=float)
        n = len(points)
        for t in range(1, n):
            for axis in range(2):
                plus = points.copy()
                minus = points.copy()
                plus[t, axis] += self.eps_m
                minus[t, axis] -= self.eps_m
                r_plus = evaluate(
                    specs, trace_from_points(plus, agents, geom)
                )["worst"]
                r_minus = evaluate(
                    specs, trace_from_points(minus, agents, geom)
                )["worst"]
                if np.isfinite(r_plus) and np.isfinite(r_minus):
                    grad[t, axis] = (r_plus - r_minus) / (2.0 * self.eps_m)
        grad[0] = 0.0
        return grad

    def repair(
        self,
        points: np.ndarray,
        agents: Optional[Sequence[np.ndarray]] = None,
        map_data: Optional[Dict] = None,
    ) -> Dict:
        original = np.asarray(points, dtype=float).copy()
        current = original.copy()
        agents = list(agents or [])
        geom = lane_geom(map_data)
        limits = limits_from_map(map_data)
        specs = build_specs(limits, len(current))
        initial = evaluate(specs, trace_from_points(current, agents, geom))
        best = initial["worst"]
        iterations = 0
        for _ in range(self.max_iters):
            if best >= self.tol:
                break
            trace = trace_from_points(current, agents, geom)
            ev = evaluate(specs, trace)
            if ev["worst"] >= self.tol:
                best = ev["worst"]
                break
            grad = self._gradient(current, agents, geom, specs, ev["worst"])
            norm = float(np.linalg.norm(grad))
            candidates = []
            if norm > 1e-9:
                alpha = self.step_m
                for _ in range(4):
                    candidates.append(current + alpha * grad / norm)
                    alpha *= 0.5
            candidates.extend(self._pattern_candidates(current, original))
            best_candidate = None
            best_val = ev["worst"]
            for cand in candidates:
                cand = self._project(cand, original, limits, geom)
                val = evaluate(
                    specs, trace_from_points(cand, agents, geom)
                )["worst"]
                if val > best_val + 1e-4:
                    best_val = val
                    best_candidate = cand
            iterations += 1
            if best_candidate is None:
                break
            current = best_candidate
            best = best_val
        final = evaluate(specs, trace_from_points(current, agents, geom))
        return {
            "points": current,
            "iterations": iterations,
            "initial_worst": float(initial["worst"]),
            "final_worst": float(final["worst"]),
            "initial_specs": initial["values"],
            "final_specs": final["values"],
            "fixed": bool(final["worst"] >= self.tol),
            "worst_spec": final["worst_name"],
        }

    def _pattern_candidates(
        self,
        current: np.ndarray,
        original: np.ndarray,
    ) -> List[np.ndarray]:
        n = len(current)
        cands: List[np.ndarray] = []
        pivot = float(original[0, 0])
        for scale in (0.90, 0.95, 0.98, 1.02, 1.05, 1.10):
            cand = current.copy()
            cand[1:, 0] = pivot + (current[1:, 0] - pivot) * scale
            cands.append(cand)
        for scale in (0.5, 0.75):
            cand = current.copy()
            for t in range(1, n):
                cand[t, 0] = cand[t - 1, 0] + (current[t, 0] - current[t - 1, 0]) * scale
            cands.append(cand)
        for dy in (-1.0, -0.5, 0.5, 1.0):
            cand = current.copy()
            cand[1:, 1] += dy
            cands.append(cand)
        for t in range(1, n):
            for dx, dy in (
                (self.step_m, 0.0),
                (-self.step_m, 0.0),
                (0.0, self.step_m),
                (0.0, -self.step_m),
            ):
                cand = current.copy()
                cand[t, 0] += dx
                cand[t, 1] += dy
                cands.append(cand)
        return cands
