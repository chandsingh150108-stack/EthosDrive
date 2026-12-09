"""Tests for the discrete-time STL baseline (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from stl import (  # noqa: E402
    Always,
    Eventually,
    Not,
    Pred,
    STLRepairer,
    build_specs,
    evaluate,
    lane_geom,
    limits_from_map,
    trace_from_points,
)


def _vec(trace):
    return trace


class _VecPred(Pred):
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)
        super().__init__("vec", lambda tr: self.values)


def test_always_eventually_semantics():
    p = _VecPred([1.0, -1.0, 2.0])
    got = Always(p).rho(None)
    np.testing.assert_allclose(got, [-1.0, -1.0, 2.0])
    got = Eventually(p).rho(None)
    np.testing.assert_allclose(got, [2.0, 2.0, 2.0])


def test_and_or_not_implies():
    a = _VecPred([1.0, 2.0])
    b = _VecPred([3.0, 1.0])
    np.testing.assert_allclose((a & b).rho(None), [1.0, 1.0])
    np.testing.assert_allclose((a | b).rho(None), [3.0, 2.0])
    np.testing.assert_allclose(Not(a).rho(None), [-1.0, -2.0])


def test_trace_shapes_and_speed():
    pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    tr = trace_from_points(pts)
    assert tr.points.shape == (3, 2)
    assert tr.speed.shape == (3,)
    np.testing.assert_allclose(tr.speed, [5.0, 5.0, 5.0])
    np.testing.assert_allclose(tr.accel, [0.0, 0.0, 0.0])


def test_speed_spec_and_repair_improves():
    pts = np.array([[0.0, 0.0], [15.0, 0.0], [30.0, 0.0], [45.0, 0.0]])
    limits = limits_from_map({})
    specs = build_specs(limits, len(pts))
    initial = evaluate(specs, trace_from_points(pts))
    assert initial["worst"] < 0.0
    repaired = STLRepairer(max_iters=12, step_m=1.5).repair(pts, [], {})
    assert repaired["final_worst"] > repaired["initial_worst"]
    assert repaired["iterations"] >= 1
    assert np.allclose(repaired["points"][0], pts[0])


def test_lane_spec_repair_moves_toward_center():
    map_data = {
        "lanes": {"l0": [{"x1": 0, "y1": 0, "x2": 40, "y2": 0}]},
        "lane_width": {"l0": 3.5},
    }
    pts = np.array([[0.0, 0.0], [10.0, 2.0], [20.0, 0.0], [30.0, 0.0]])
    limits = limits_from_map(map_data)
    specs = build_specs(limits, len(pts))
    initial = evaluate(specs, trace_from_points(pts, [], lane_geom(map_data)))
    assert initial["worst"] < 0.0
    repaired = STLRepairer(max_iters=12, step_m=1.0).repair(
        pts, [], map_data
    )
    assert repaired["final_worst"] > repaired["initial_worst"]
    assert abs(repaired["points"][1, 1]) < abs(pts[1, 1])
    assert not lane_geom(map_data).empty


def test_unsafe_at_anchor_is_honestly_reported():
    map_data = {
        "lanes": {"l0": [{"x1": 0, "y1": 0, "x2": 40, "y2": 0}]},
        "lane_width": {"l0": 3.5},
    }
    pts = np.array([[0.0, 5.0], [10.0, 5.0], [20.0, 5.0]])
    repaired = STLRepairer(max_iters=6, step_m=1.0).repair(pts, [], map_data)
    assert repaired["initial_worst"] < 0.0
    assert np.allclose(repaired["points"][0], pts[0])
    assert repaired["final_worst"] >= repaired["initial_worst"] - 1e-9
