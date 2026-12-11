"""Tests for the Frenet sampling planner (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from frenet_planner import plan_frenet  # noqa: E402

REF = np.array(
    [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]]
)


def test_frenet_basic_plan():
    out = plan_frenet(REF, np.array([0.0, 0.0]), 0.0, 8.0, [], 1.75, 13.4)
    assert out["points"].shape == (4, 2)
    assert np.allclose(out["points"][0], [0.0, 0.0])
    assert np.all(np.isfinite(out["points"]))
    assert out["feasible"]
    assert out["speed_ms"] > 0.0
    assert abs(out["lateral_m"]) <= 1.45 + 1e-9


def test_frenet_avoids_agent_or_stops():
    agent = np.array([[15.0, 0.0]] * 4)
    out = plan_frenet(
        REF, np.array([0.0, 0.0]), 0.0, 8.0, [agent], 1.75, 13.4
    )
    assert out["points"].shape == (4, 2)
    assert np.allclose(out["points"][0], [0.0, 0.0])
    if out["feasible"]:
        assert out["clearance_m"] >= 2.5
    else:
        assert out["clearance_m"] >= 0.0


def test_frenet_respects_speed_cap():
    out = plan_frenet(
        REF, np.array([0.0, 0.0]), 0.0, 30.0, [], 1.75, 8.0
    )
    assert out["speed_ms"] <= 8.0 + 1e-9
    assert out["feasible"]


def test_frenet_fallback_never_returns_stationary_plan():
    """S39: no feasible candidate must not become a start-state plan."""
    agents = [
        np.array([[x, 0.0]] * 4)
        for x in (0.0, 3.0, 6.0, 8.0, 9.0, 12.0, 16.0, 18.0, 24.0, 27.0, 36.0)
    ]
    out = plan_frenet(
        REF, np.array([0.0, 0.0]), 0.0, 8.0, agents, 1.75, 13.4
    )
    assert out["status"] == "no_feasible_candidate"
    assert out["speed_ms"] > 0.05
    assert np.ptp(out["points"][:, 0]) > 0.0
