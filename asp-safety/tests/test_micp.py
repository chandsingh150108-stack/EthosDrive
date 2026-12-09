"""Tests for the MICP-style MILP baseline (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from micp import MICPRepairer, micp_available  # noqa: E402

pytestmark = pytest.mark.skipif(
    not micp_available(), reason="scipy.optimize.milp is not available"
)


def test_micp_speed_repair_keeps_anchor():
    pts = np.array([[0.0, 0.0], [15.0, 0.0], [30.0, 0.0], [45.0, 0.0]])
    out = MICPRepairer(time_limit_s=3.0).repair(pts, [], {})
    assert out["status"] in ("optimal", "time_limit")
    assert out["final_worst"] > out["initial_worst"]
    assert np.allclose(out["points"][0], pts[0])
    assert out["points"].shape == pts.shape
    assert out["constraints"] > 0


def test_micp_trivial_single_point():
    pts = np.array([[0.0, 0.0]])
    out = MICPRepairer().repair(pts, [], {})
    assert out["status"] == "trivial"
    assert out["points"].shape == (1, 2)


def test_micp_lane_bounds_respected():
    map_data = {
        "lanes": {"l0": [{"x1": 0, "y1": 0, "x2": 60, "y2": 0}]},
        "lane_width": {"l0": 3.5},
    }
    pts = np.array([[0.0, 0.0], [10.0, 5.0], [20.0, 0.0], [30.0, 0.0]])
    out = MICPRepairer(time_limit_s=3.0).repair(pts, [], map_data)
    assert out["points"][1, 1] <= 1.45 + 1e-6
    assert out["final_worst"] >= out["initial_worst"] - 1e-9
