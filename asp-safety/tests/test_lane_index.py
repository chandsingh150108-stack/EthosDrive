"""LaneIndex parity and distance tests (S34 Phase 1)."""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker, _FactCollector  # noqa: E402
from lane_index import LaneIndex  # noqa: E402

_RULES_DIR = str(Path(__file__).parent.parent / "rules")

_MAP = {
    "lanes": {
        "l_straight": [{"x1": -10.0, "y1": 0.0, "x2": 30.0, "y2": 0.0}],
        "l_rot": [{"x1": 0.0, "y1": 10.0, "x2": 20.0, "y2": 30.0}],
        "l_narrow": [{"x1": 0.0, "y1": -10.0, "x2": 20.0, "y2": -10.0}],
        "l_nowidth": [{"x1": 0.0, "y1": 50.0, "x2": 10.0, "y2": 50.0}],
        "l_degenerate": [{"x1": 5.0, "y1": 5.0, "x2": 5.0, "y2": 5.0}],
    },
    "lane_width": {
        "l_straight": 4.0,
        "l_rot": 3.5,
        "l_narrow": 2.0,
        "l_degenerate": 4.0,
    },
}


def _trajectories():
    return {
        "ego": np.array(
            [
                [0.0, 0.0],
                [10.0, 0.5],
                [20.0, 1.9],
                [30.3, 0.2],
                [31.0, 3.0],
                [5.0, 10.0],
            ],
            dtype=np.float32,
        ),
        "vehicle_0": np.array(
            [
                [0.0, 10.0],
                [5.0, 15.0],
                [10.0, 20.0],
                [15.0, 25.0],
                [20.0, 30.0],
                [25.0, 35.0],
            ],
            dtype=np.float32,
        ),
        "vehicle_1": np.array(
            [
                [0.0, -10.0],
                [4.0, -10.0],
                [8.0, -10.0],
                [12.0, -10.0],
                [16.0, -10.0],
                [20.0, -10.0],
            ],
            dtype=np.float32,
        ),
        "vehicle_2": np.array(
            [[5.0, 5.0]] * 6,
            dtype=np.float32,
        ),
    }


def test_lane_index_matches_loop_oracle():
    """Vectorized membership must equal the historical loop facts."""
    checker = TrajectoryChecker(_RULES_DIR)
    trajs = _trajectories()
    collector = _FactCollector()
    checker._add_lane_membership_loop(collector, trajs, _MAP)
    oracle = set(collector.lines)

    index = LaneIndex(_MAP)
    facts = set()
    for vid, traj in trajs.items():
        facts.update(index.in_lane_facts(vid, traj))
    assert facts == oracle, (
        f"membership mismatch: extra={sorted(facts - oracle)} "
        f"missing={sorted(oracle - facts)}"
    )
    assert index.n_segments == 4, "lanes without a width must be skipped"
    print("  [PASS] LaneIndex membership matches the loop oracle")


def test_lane_index_nearest_centerline_distance():
    """Nearest distance and width drive the off-road gate ratio."""
    index = LaneIndex(_MAP)
    d, w = index.nearest_centerline_distance((10.0, 1.0))
    assert np.isclose(d, 1.0) and w == 4.0, (d, w)
    d, w = index.nearest_centerline_distance((10.0, 0.0))
    assert np.isclose(d, 0.0) and w == 4.0
    d, w = index.nearest_centerline_distance((-100.0, -100.0))
    assert np.isfinite(d) and w is not None
    empty = LaneIndex({"lanes": {}, "lane_width": {}})
    assert empty.nearest_centerline_distance((0.0, 0.0)) == (float("inf"), None)
    print("  [PASS] Nearest-centerline distance/width measured")


def test_lane_index_content_key_and_checker_cache():
    """The index is content-keyed and rebuilt on geometry changes."""
    key1 = LaneIndex.content_key(_MAP)
    changed = copy.deepcopy(_MAP)
    changed["lane_width"]["l_straight"] = 4.5
    assert LaneIndex.content_key(changed) != key1

    checker = TrajectoryChecker(_RULES_DIR)
    first = checker.lane_index_for(_MAP)
    second = checker.lane_index_for(_MAP)
    assert first is second, "unchanged map content must reuse the index"
    rebuilt = checker.lane_index_for(changed)
    assert rebuilt is not first, "changed width must rebuild the index"
    assert checker.lane_index_for(None) is None
    print("  [PASS] LaneIndex is content-keyed and cached")


def test_lane_index_frenet_round_trip():
    """S36: (s, d) transforms round-trip and expose the reference lane."""
    polyline = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], dtype=np.float64
    )
    points = np.array(
        [[2.0, 1.0], [10.0, 5.0], [9.0, 8.0]], dtype=np.float64
    )
    s, d, theta = LaneIndex.cartesian_to_frenet(points, polyline)
    assert np.all(np.diff(s) >= -1e-9)
    back = LaneIndex.frenet_to_cartesian(s, d, polyline)
    np.testing.assert_allclose(back, points, atol=1e-6)
    assert theta.shape == (3,)

    index = LaneIndex(_MAP)
    reference = index.reference_polyline(np.array([0.0, 0.0]))
    assert reference is not None
    lane_id, ref_line = reference
    assert lane_id == "l_straight"
    assert len(ref_line) >= 2
    s0, d0, _ = LaneIndex.cartesian_to_frenet(
        np.array([[0.0, 1.0]]), ref_line
    )
    assert abs(float(d0[0]) - 1.0) < 1e-6
    assert abs(float(s0[0]) - 10.0) < 1e-6
    print("  [PASS] Frenet (s, d) transforms and reference lane")


if __name__ == "__main__":
    test_lane_index_matches_loop_oracle()
    test_lane_index_nearest_centerline_distance()
    test_lane_index_content_key_and_checker_cache()
    test_lane_index_frenet_round_trip()
    print("\nAll LaneIndex tests passed!")
