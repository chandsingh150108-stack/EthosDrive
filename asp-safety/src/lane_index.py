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
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        seg_len2 = dx * dx + dy * dy
        safe = seg_len2 > 1e-12
        with np.errstate(invalid="ignore", divide="ignore"):
            s_raw = np.where(
                safe,
                ((px - self.x1) * dx + (py - self.y1) * dy)
                / np.where(safe, seg_len2, 1.0),
                0.0,
            )
        fx = np.where(safe, self.x1 + s_raw * dx, self.x1)
        fy = np.where(safe, self.y1 + s_raw * dy, self.y1)
        perp = np.hypot(px - fx, py - fy)
        seg_len = np.sqrt(np.where(safe, seg_len2, 0.0))
        beyond = np.where(s_raw > 1.0, s_raw - 1.0, 0.0)
        beyond = np.where(s_raw < 0.0, -s_raw, beyond)
        e = beyond * seg_len
        inside = (s_raw >= 0.0) & (s_raw <= 1.0)
        end_ok = e * (e + seg_len) <= (self.width * self.width)[None, :]
        finite = np.isfinite(px) & np.isfinite(py)
        emit = (perp <= self.half[None, :]) & (inside | end_ok) & finite

        lane_positions: Dict[str, List[int]] = {}
        for pos, lid in enumerate(self.lane_ids):
            lane_positions.setdefault(lid, []).append(pos)
        facts: List[str] = []
        for lid, positions in lane_positions.items():
            hit = emit[:, positions].any(axis=1)
            for t in np.flatnonzero(hit):
                facts.append(f"in_lane_fact({vehicle_id}, {int(t)}, {lid}).")
        return facts

    def nearest_centerline_distance(
        self, point
    ) -> Tuple[float, Optional[float]]:
        """Clamped point-to-segment distance and nearest lane width."""
        if self.n_segments == 0:
            return float("inf"), None
        try:
            px, py = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return float("inf"), None
        if not (np.isfinite(px) and np.isfinite(py)):
            return float("inf"), None
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        seg_len2 = dx * dx + dy * dy
        safe = seg_len2 > 1e-12
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(
                safe,
                ((px - self.x1) * dx + (py - self.y1) * dy)
                / np.where(safe, seg_len2, 1.0),
                0.0,
            )
        s = np.clip(s, 0.0, 1.0)
        cx = self.x1 + s * dx
        cy = self.y1 + s * dy
        distances = np.hypot(px - cx, py - cy)
        idx = int(np.argmin(distances))
        return float(distances[idx]), float(self.width[idx])
