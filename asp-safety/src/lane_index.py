"""Vectorized lane-membership index (S34 Phase 1).

Mirrors `TrajectoryChecker._add_lane_membership_loop` semantics:
a point is in a lane when its perpendicular distance to a segment line
is within half the lane width and either the projection falls inside
the segment or it is within the past-the-end tolerance
(`e * (e + seg_len) <= width^2`). Lanes without a numeric width are
skipped, exactly like the historical loop.

The index is content-keyed: `content_key(map_data)` hashes the lane
geometry and widths so the checker can reuse one index per map content
without relying on object identity. `nearest_centerline_distance`
returns the clamped point-to-segment distance and the width of the
nearest lane, used by the S34 early uncorrectable gate.
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import numpy as np


class LaneIndex:
    """Flattened lane segments with vectorized membership queries."""

    def __init__(self, map_data: Dict):
        lanes = (map_data or {}).get("lanes") or {}
        widths = (map_data or {}).get("lane_width") or {}
        x1: List[float] = []
        y1: List[float] = []
        x2: List[float] = []
        y2: List[float] = []
        half: List[float] = []
        width: List[float] = []
        lane_ids: List[str] = []
        for lid, segments in lanes.items():
            try:
                lane_w = float(widths[lid])
            except (KeyError, TypeError, ValueError):
                continue
            if not np.isfinite(lane_w):
                continue
            for seg in segments or []:
                try:
                    sx1 = float(seg["x1"])
                    sy1 = float(seg["y1"])
                    sx2 = float(seg["x2"])
                    sy2 = float(seg["y2"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not all(
                    np.isfinite(v) for v in (sx1, sy1, sx2, sy2)
                ):
                    continue
                x1.append(sx1)
                y1.append(sy1)
                x2.append(sx2)
                y2.append(sy2)
                half.append(lane_w / 2.0)
                width.append(lane_w)
                lane_ids.append(str(lid))
        self.x1 = np.asarray(x1, dtype=np.float64)
        self.y1 = np.asarray(y1, dtype=np.float64)
        self.x2 = np.asarray(x2, dtype=np.float64)
        self.y2 = np.asarray(y2, dtype=np.float64)
        self.half = np.asarray(half, dtype=np.float64)
        self.width = np.asarray(width, dtype=np.float64)
        self.lane_ids = lane_ids
        # Precompute segment geometry once (S39): in_lane_facts and the
        # nearest-centerline queries are called per trajectory, so doing
        # these vector operations in __init__ avoids repeating them while
        # keeping the exact same floating-point expressions and order.
        self._dx = self.x2 - self.x1
        self._dy = self.y2 - self.y1
        self._seg_len2 = self._dx * self._dx + self._dy * self._dy
        self._safe = self._seg_len2 > 1e-12
        self._seg_len = np.sqrt(np.where(self._safe, self._seg_len2, 0.0))
        self._inv_denom = np.where(self._safe, self._seg_len2, 1.0)
        self._width_sq = self.width * self.width
        lane_positions: Dict[str, List[int]] = {}
        for pos, lid in enumerate(self.lane_ids):
            lane_positions.setdefault(lid, []).append(pos)
        self._lane_positions: List[Tuple[str, np.ndarray]] = [
            (lid, np.asarray(positions, dtype=np.intp))
            for lid, positions in lane_positions.items()
        ]
        self.polylines: Dict[str, np.ndarray] = self._build_polylines(
            lanes, widths
        )
        self.key = self.content_key(map_data)

    @property
    def n_segments(self) -> int:
        return int(self.x1.size)

    @staticmethod
    def content_key(map_data: Dict) -> str:
        """Hash lane geometry + widths without building the index."""
        digest = hashlib.sha1()
        lanes = (map_data or {}).get("lanes") or {}
        widths = (map_data or {}).get("lane_width") or {}
        for lid, segments in lanes.items():
            digest.update(str(lid).encode())
            try:
                digest.update(repr(float(widths[lid])).encode())
            except (KeyError, TypeError, ValueError):
                digest.update(b"none")
            for seg in segments or []:
                for key in ("x1", "y1", "x2", "y2"):
                    try:
                        digest.update(repr(float(seg[key])).encode())
                    except (KeyError, TypeError, ValueError):
                        digest.update(b"none")
        return digest.hexdigest()

    @staticmethod
    def _build_polylines(lanes: Dict, widths: Dict) -> Dict[str, np.ndarray]:
        """Build ordered per-lane centerline polylines (S36)."""
        polylines: Dict[str, np.ndarray] = {}
        for lid, segments in lanes.items():
            try:
                float(widths[lid])
            except (KeyError, TypeError, ValueError):
                continue
            points: List[Tuple[float, float]] = []
            for seg in segments or []:
                try:
                    x1, y1 = float(seg["x1"]), float(seg["y1"])
                    x2, y2 = float(seg["x2"]), float(seg["y2"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not np.all(np.isfinite([x1, y1, x2, y2])):
                    continue
                if not points:
                    points.append((x1, y1))
                elif np.hypot(points[-1][0] - x1, points[-1][1] - y1) > 1e-3:
                    points.append((x1, y1))
                points.append((x2, y2))
            if len(points) >= 2:
                polylines[str(lid)] = np.asarray(points, dtype=np.float64)
        return polylines

    def polyline_for(self, lane_id: str) -> Optional[np.ndarray]:
        """Return the ordered centerline polyline for a lane id."""
        return self.polylines.get(str(lane_id))

    def reference_polyline(self, point) -> Optional[Tuple[str, np.ndarray]]:
        """Nearest lane at `point` and its ordered polyline."""
        nearest = self.nearest_centerline_point(point)
        if nearest is None:
            return None
        lane_id = nearest[4]
        polyline = self.polyline_for(lane_id)
        if polyline is None or len(polyline) < 2:
            return None
        return lane_id, polyline

    @staticmethod
    def cartesian_to_frenet(
        points, polyline
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ego-frame points onto a polyline (s, d, tangent)."""
        pts = np.asarray(points, dtype=np.float64)
        line = np.asarray(polyline, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(line) < 2:
            raise ValueError("points must be (N, 2) and polyline (M>=2, 2)")
        dx = line[1:, 0] - line[:-1, 0]
        dy = line[1:, 1] - line[:-1, 1]
        seg_len = np.hypot(dx, dy)
        seg_len2 = seg_len * seg_len
        safe = seg_len2 > 1e-12
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        s_out = np.zeros(len(pts), dtype=np.float64)
        d_out = np.zeros(len(pts), dtype=np.float64)
        theta = np.zeros(len(pts), dtype=np.float64)
        for k, (px, py) in enumerate(pts):
            relx = px - line[:-1, 0]
            rely = py - line[:-1, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(
                    safe, (relx * dx + rely * dy) / np.where(safe, seg_len2, 1.0), 0.0
                )
            t = np.clip(t, 0.0, 1.0)
            cx = line[:-1, 0] + t * dx
            cy = line[:-1, 1] + t * dy
            dist = np.hypot(px - cx, py - cy)
            idx = int(np.argmin(dist))
            s_out[k] = cum[idx] + t[idx] * seg_len[idx]
            tx = dx[idx] / seg_len[idx] if safe[idx] else 1.0
            ty = dy[idx] / seg_len[idx] if safe[idx] else 0.0
            d_out[k] = tx * (py - cy[idx]) - ty * (px - cx[idx])
            theta[k] = np.arctan2(ty, tx)
        return s_out, d_out, theta

    @staticmethod
    def frenet_to_cartesian(s, d, polyline) -> np.ndarray:
        """Map (s, d) coordinates back to ego-frame points."""
        line = np.asarray(polyline, dtype=np.float64)
        if len(line) < 2:
            raise ValueError("polyline must have at least two points")
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        d_arr = np.atleast_1d(np.asarray(d, dtype=np.float64))
        if s_arr.shape != d_arr.shape:
            raise ValueError("s and d must have the same shape")
        dx = line[1:, 0] - line[:-1, 0]
        dy = line[1:, 1] - line[:-1, 1]
        seg_len = np.hypot(dx, dy)
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        total = cum[-1]
        s_clip = np.clip(s_arr, 0.0, total)
        out = np.zeros((len(s_clip), 2), dtype=np.float64)
        for k, (sk, dk) in enumerate(zip(s_clip, d_arr)):
            idx = int(np.searchsorted(cum, sk, side="right") - 1)
            idx = min(max(idx, 0), len(seg_len) - 1)
            denom = seg_len[idx] if seg_len[idx] > 1e-12 else 1.0
            frac = (sk - cum[idx]) / denom
            frac = min(max(frac, 0.0), 1.0)
            tx = dx[idx] / denom
            ty = dy[idx] / denom
            out[k, 0] = line[idx, 0] + frac * dx[idx] - dk * ty
            out[k, 1] = line[idx, 1] + frac * dy[idx] + dk * tx
        return out

    def in_lane_facts(self, vehicle_id: str, trajectory) -> List[str]:
        """Return `in_lane_fact(vid,t,lid).` strings (loop semantics)."""
        if self.n_segments == 0:
            return []
        try:
            pts = np.asarray(trajectory, dtype=np.float64)
        except (TypeError, ValueError):
            return []
        if pts.ndim != 2 or pts.shape[1] != 2:
            return []
        px = pts[:, 0][:, None]
        py = pts[:, 1][:, None]
        dx = self._dx
        dy = self._dy
        safe = self._safe
        seg_len = self._seg_len
        with np.errstate(invalid="ignore", divide="ignore"):
            s_raw = np.where(
                safe,
                ((px - self.x1) * dx + (py - self.y1) * dy)
                / self._inv_denom,
                0.0,
            )
        fx = np.where(safe, self.x1 + s_raw * dx, self.x1)
        fy = np.where(safe, self.y1 + s_raw * dy, self.y1)
        perp = np.hypot(px - fx, py - fy)
        beyond = np.where(s_raw > 1.0, s_raw - 1.0, 0.0)
        beyond = np.where(s_raw < 0.0, -s_raw, beyond)
        e = beyond * seg_len
        inside = (s_raw >= 0.0) & (s_raw <= 1.0)
        end_ok = e * (e + seg_len) <= self._width_sq[None, :]
        finite = np.isfinite(px) & np.isfinite(py)
        emit = (perp <= self.half[None, :]) & (inside | end_ok) & finite

        facts: List[str] = []
        for lid, positions in self._lane_positions:
            hit = emit[:, positions].any(axis=1)
            for t in np.flatnonzero(hit):
                facts.append(f"in_lane_fact({vehicle_id}, {int(t)}, {lid}).")
        return facts

    def nearest_centerline_distance(
        self, point
    ) -> Tuple[float, Optional[float]]:
        """Clamped point-to-segment distance and nearest lane width."""
        nearest = self.nearest_centerline_point(point)
        if nearest is None:
            return float("inf"), None
        return nearest[2], nearest[3]

    def nearest_centerline_point(
        self, point
    ) -> Optional[Tuple[float, float, float, float, str, float, float]]:
        """Nearest centerline point, distance, width, lane id, tangent."""
        if self.n_segments == 0:
            return None
        try:
            px, py = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (np.isfinite(px) and np.isfinite(py)):
            return None
        dx = self._dx
        dy = self._dy
        seg_len2 = self._seg_len2
        safe = self._safe
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(
                safe,
                ((px - self.x1) * dx + (py - self.y1) * dy)
                / self._inv_denom,
                0.0,
            )
        s = np.clip(s, 0.0, 1.0)
        cx = self.x1 + s * dx
        cy = self.y1 + s * dy
        distances = np.hypot(px - cx, py - cy)
        idx = int(np.argmin(distances))
        denom = float(seg_len2[idx]) if safe[idx] else 1.0
        tx = float(dx[idx] / denom) if safe[idx] else 1.0
        ty = float(dy[idx] / denom) if safe[idx] else 0.0
        return (
            float(cx[idx]),
            float(cy[idx]),
            float(distances[idx]),
            float(self.width[idx]),
            str(self.lane_ids[idx]),
            tx,
            ty,
        )
