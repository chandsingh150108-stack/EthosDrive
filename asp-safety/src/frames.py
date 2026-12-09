"""Frame contract for SparseDrive plans and ego-frame checker context.

SparseDrive is trained to emit future waypoints in the LIDAR_TOP frame.
The checker, map, agents, and ground truth are all ego-frame.  This
module owns the single rigid transform between those frames so the
conversion is not repeated ad hoc by each harness.

The transform is a proper SE(3) rotation + translation from the
per-sample ``calibrated_sensor`` record:

    p_ego = R_ego_lidar @ p_lidar + t_ego_lidar

For a trajectory that already carries a T=0 ego anchor, callers should
transform ``t > 0`` and keep the anchor at ``[0, 0]`` in the ego frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def quaternion_to_rotation(rotation: List[float]) -> np.ndarray:
    """nuScenes quaternion ``[w, x, y, z]`` -> 3x3 rotation matrix."""
    q = np.asarray(rotation, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"quaternion must be (4,), got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("quaternion has zero norm")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(translation: List[float], rotation: List[float]) -> np.ndarray:
    """Build a 4x4 homogeneous transform from nuScenes translation/rotation."""
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quaternion_to_rotation(rotation)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    return matrix


@dataclass(frozen=True)
class LidarEgoTransform:
    """Rigid transform from LIDAR_TOP coordinates to the ego frame."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_matrix(cls, ego_T_lidar: np.ndarray) -> "LidarEgoTransform":
        matrix = np.asarray(ego_T_lidar, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"ego_T_lidar must be (4, 4), got {matrix.shape}")
        return cls(rotation=matrix[:3, :3].copy(), translation=matrix[:3, 3].copy())

    @property
    def yaw(self) -> float:
        return float(np.arctan2(self.rotation[1, 0], self.rotation[0, 0]))

    @property
    def matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = self.translation
        return matrix

    def points(self, points, anchored: bool = False) -> np.ndarray:
        """Transform ``(N, 2)`` or ``(N, 3)`` points.

        When ``anchored`` is True, index 0 is the ego-frame current pose
        and remains exactly ``[0, 0]``; only ``points[1:]`` are mapped.
        """
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"points must be (N, 2) or (N, 3), got {pts.shape}")
        dims = pts.shape[1]
        out = pts.copy()
        indices = slice(1, None) if anchored else slice(None)
        if anchored:
            out[0] = 0.0
        if len(pts) == 0 or (anchored and len(pts) == 1):
            return out.astype(np.float32)
        xyz = np.zeros((len(pts[indices]), 3), dtype=np.float64)
        xyz[:, :dims] = pts[indices]
        xyz = xyz @ self.rotation.T + self.translation
        out[indices] = xyz[:, :dims]
        return out.astype(np.float32)

    def inverse_points(self, points, anchored: bool = False) -> np.ndarray:
        """Map ego-frame points back into the LIDAR_TOP frame."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"points must be (N, 2) or (N, 3), got {pts.shape}")
        dims = pts.shape[1]
        out = pts.copy()
        indices = slice(1, None) if anchored else slice(None)
        if anchored:
            out[0] = 0.0
        if len(pts) == 0 or (anchored and len(pts) == 1):
            return out.astype(np.float32)
        xyz = np.zeros((len(pts[indices]), 3), dtype=np.float64)
        xyz[:, :dims] = pts[indices]
        xyz = (xyz - self.translation) @ self.rotation
        out[indices] = xyz[:, :dims]
        return out.astype(np.float32)

    def boxes(self, boxes) -> np.ndarray:
        """Transform ``(N, 7)`` boxes ``[x, y, z, w, l, h, yaw]``."""
        arr = np.asarray(boxes, dtype=np.float64)
        if arr.size == 0:
            return arr.reshape(0, 7).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != 7:
            raise ValueError(f"boxes must be (N, 7), got {arr.shape}")
        out = arr.copy()
        centers = arr[:, :3] @ self.rotation.T + self.translation
        out[:, :3] = centers
        out[:, 6] = arr[:, 6] + self.yaw
        return out.astype(np.float32)

    def velocities(self, velocities) -> np.ndarray:
        """Rotate planar ``(N, 3)`` velocity vectors."""
        arr = np.asarray(velocities, dtype=np.float64)
        if arr.size == 0:
            return arr.reshape(0, 3).astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"velocities must be (N, 3), got {arr.shape}")
        return (arr @ self.rotation.T).astype(np.float32)


class NuScenesCalibrationIndex:
    """CPU-only per-sample LIDAR_TOP calibration lookup.

    Reads the raw v1.0-mini JSON tables so frame migration does not need
    torch or the nuScenes devkit.  Scene order and sample order match
    ``NuScenesLoader`` (scene list order; ``sample['next']`` chain).
    """

    def __init__(self, data_dir: str | Path, version: str = "v1.0-mini"):
        self.data_dir = Path(data_dir)
        self.version = str(version)
        self._tables: Dict[str, list] = {}

    def _table(self, name: str) -> list:
        if name not in self._tables:
            path = self.data_dir / self.version / f"{name}.json"
            if not path.exists():
                raise FileNotFoundError(f"nuScenes table missing: {path}")
            with path.open("r", encoding="utf-8") as handle:
                self._tables[name] = json.load(handle)
        return self._tables[name]

    def _index(self, name: str, key: str) -> Dict[str, dict]:
        cache_key = f"_{name}_by_{key}"
        if not hasattr(self, cache_key):
            setattr(self, cache_key, {row[key]: row for row in self._table(name)})
        return getattr(self, cache_key)

    def scene_token(self, scene_idx: int) -> str:
        scenes = self._table("scene")
        if scene_idx < 0 or scene_idx >= len(scenes):
            raise IndexError(f"scene_idx {scene_idx} out of range [0, {len(scenes)})")
        return scenes[scene_idx]["token"]

    def scene_tokens(self, scene_idx: int) -> List[str]:
        scenes = self._table("scene")
        if scene_idx < 0 or scene_idx >= len(scenes):
            raise IndexError(f"scene_idx {scene_idx} out of range [0, {len(scenes)})")
        samples = self._index("sample", "token")
        tokens: List[str] = []
        current = scenes[scene_idx]["first_sample_token"]
        while current:
            tokens.append(current)
            current = samples[current]["next"]
        return tokens

    def sample_token(self, scene_idx: int, sample_idx: Optional[int] = None) -> str:
        tokens = self.scene_tokens(scene_idx)
        if sample_idx is None:
            sample_idx = len(tokens) // 2
        if sample_idx < 0 or sample_idx >= len(tokens):
            raise IndexError(
                f"sample_idx {sample_idx} out of range [0, {len(tokens)})"
            )
        return tokens[sample_idx]

    def _lidar_sample_data(self, sample_token: str) -> dict:
        cache_key = "_lidar_sd_by_sample"
        if not hasattr(self, cache_key):
            by_sample: Dict[str, dict] = {}
            for row in self._table("sample_data"):
                filename = str(row.get("filename", ""))
                if "LIDAR_TOP" not in filename:
                    continue
                current = by_sample.get(row["sample_token"])
                if current is None or row.get("is_key_frame", False):
                    by_sample[row["sample_token"]] = row
            setattr(self, cache_key, by_sample)
        by_sample = getattr(self, cache_key)
        if sample_token not in by_sample:
            raise KeyError(f"no LIDAR_TOP sample_data for sample {sample_token}")
        return by_sample[sample_token]

    def ego_T_lidar(self, sample_token: str) -> np.ndarray:
        calibrated = self._index("calibrated_sensor", "token")
        lidar_sd = self._lidar_sample_data(sample_token)
        cal = calibrated[lidar_sd["calibrated_sensor_token"]]
        return pose_to_matrix(cal["translation"], cal["rotation"])

    def transform_for_scene(
        self, scene_idx: int, sample_idx: Optional[int] = None
    ) -> LidarEgoTransform:
        token = self.sample_token(scene_idx, sample_idx)
        return LidarEgoTransform.from_matrix(self.ego_T_lidar(token))

    def provenance(self, scene_idx: int, sample_idx: Optional[int] = None) -> dict:
        token = self.sample_token(scene_idx, sample_idx)
        transform = self.transform_for_scene(scene_idx, sample_idx)
        return {
            "scene_idx": int(scene_idx),
            "sample_idx": int(len(self.scene_tokens(scene_idx)) // 2)
            if sample_idx is None
            else int(sample_idx),
            "sample_token": token,
            "translation": transform.translation.tolist(),
            "yaw_rad": transform.yaw,
            "yaw_deg": float(np.degrees(transform.yaw)),
        }
