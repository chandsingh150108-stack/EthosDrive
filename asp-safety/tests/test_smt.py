"""Tests for the z3 SMT repair baseline (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from smt import SMTRepairer, smt_available  # noqa: E402

pytestmark = pytest.mark.skipif(
    not smt_available(), reason="z3-solver is not installed"
)


def test_smt_speed_repair_improves_and_fixes_anchor():
    pts = np.array([[0.0, 0.0], [15.0, 0.0], [30.0, 0.0], [45.0, 0.0]])
    out = SMTRepairer(timeout_ms=3000).repair(pts, [], {})
    assert out["status"] in ("sat", "unknown")
    assert out["final_worst"] > out["initial_worst"]
    assert np.allclose(out["points"][0], pts[0])
    assert out["constraints"] > 0
    assert out["points"].shape == pts.shape


def test_smt_trivial_single_point():
    pts = np.array([[0.0, 0.0]])
    out = SMTRepairer().repair(pts, [], {})
    assert out["status"] == "trivial"
    assert out["points"].shape == (1, 2)


def test_smt_respects_lane_bounds():
    map_data = {
        "lanes": {"l0": [{"x1": 0, "y1": 0, "x2": 40, "y2": 0}]},
        "lane_width": {"l0": 3.5},
    }
    pts = np.array([[0.0, 0.0], [10.0, 5.0], [20.0, 0.0], [30.0, 0.0]])
    out = SMTRepairer(timeout_ms=3000).repair(pts, [], map_data)
    assert out["points"][1, 1] <= 1.45 + 1e-6
    assert out["final_worst"] >= out["initial_worst"] - 1e-9
