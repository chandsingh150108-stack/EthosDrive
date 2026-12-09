"""S37 P1 frame-contract tests (CPU-only)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from frames import (  # noqa: E402
    LidarEgoTransform,
    NuScenesCalibrationIndex,
    pose_to_matrix,
    quaternion_to_rotation,
)


def _mini_transform():
    """Known LIDAR_TOP calibration (mini scene 0)."""
    matrix = pose_to_matrix(
        [0.943713, 0.0, 1.84023],
        [
            0.7077955119163518,
            -0.006492242056004365,
            0.010646214713995808,
            -0.7063073142877817,
        ],
    )
    return LidarEgoTransform.from_matrix(matrix)


def test_quaternion_rotation_is_orthonormal():
    rotation = quaternion_to_rotation([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-12)


def test_lidar_to_ego_rotation_and_translation():
    transform = _mini_transform()
    point = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    ego = transform.points(point)[0]
    expected = transform.rotation @ point[0] + transform.translation
    np.testing.assert_allclose(ego, expected, atol=1e-6)
    assert abs(np.degrees(transform.yaw) + 89.8835) < 0.1


def test_anchored_points_keep_t0_and_transform_future():
    transform = _mini_transform()
    trajectory = np.array(
        [[0.0, 0.0], [0.0, 2.0], [0.0, 4.0]], dtype=np.float64
    )
    out = transform.points(trajectory, anchored=True)
    np.testing.assert_array_equal(out[0], [0.0, 0.0])
    assert out[1, 0] > 1.0
    assert abs(out[1, 1]) < 1.0


def test_inverse_round_trip_and_boxes_velocities():
    transform = _mini_transform()
    points = np.array([[1.0, 2.0, 0.5], [-3.0, 4.0, 1.0]], dtype=np.float64)
    ego = transform.points(points)
    back = transform.inverse_points(ego)
    np.testing.assert_allclose(back, points, atol=1e-5)

    boxes = np.array([[1.0, 2.0, 0.5, 2.0, 4.5, 1.5, 0.2]], dtype=np.float64)
    ego_boxes = transform.boxes(boxes)
    np.testing.assert_allclose(
        ego_boxes[0, 6], boxes[0, 6] + transform.yaw, atol=1e-6
    )
    vel = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    ego_vel = transform.velocities(vel)
    np.testing.assert_allclose(
        ego_vel, (transform.rotation @ vel[0])[None, :], atol=1e-6
    )


def test_calibration_index_if_mini_available():
    data_dir = Path("C:/data/sets/nuscenes")
    if not (data_dir / "v1.0-mini" / "calibrated_sensor.json").exists():
        return
    index = NuScenesCalibrationIndex(data_dir)
    provenance = index.provenance(0)
    assert provenance["sample_token"]
    assert abs(np.degrees(provenance["yaw_rad"]) + 89.8835) < 0.5
    transform = index.transform_for_scene(0)
    assert transform.matrix.shape == (4, 4)
