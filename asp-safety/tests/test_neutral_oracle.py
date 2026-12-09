"""Tests for the neutral physical/metric oracle (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from neutral_oracle import evaluate, summarize_neutral  # noqa: E402

LANE = {
    "lanes": {"l0": [{"x1": 0, "y1": 0, "x2": 60, "y2": 0}]},
    "lane_width": {"l0": 3.5},
}


def test_safe_path_scores_well():
    pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
    out = evaluate(pts, [], LANE)
    assert not out["collision"]
    assert not out["lane_violation"]
    assert not out["speed_violation"]
    assert 0.0 <= out["oracle_score"] <= 100.0
    assert out["progress_m"] == 15.0


def test_agent_on_path_is_collision():
    pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
    agent = np.array([[10.0, 0.0]] * 4)
    out = evaluate(pts, [agent], LANE)
    assert out["collision"]
    assert out["min_clearance_m"] < 2.5
    assert out["safety_score"] < 100.0


def test_speeding_and_lane_violations():
    fast = np.array([[0.0, 0.0], [15.0, 0.0], [30.0, 0.0], [45.0, 0.0]])
    out = evaluate(fast, [], LANE)
    assert out["speed_violation"]
    assert out["speed_max_ms"] > 13.4
    drifted = np.array([[0.0, 3.0], [5.0, 3.0], [10.0, 3.0], [15.0, 3.0]])
    out = evaluate(drifted, [], LANE)
    assert out["lane_violation"]
    assert out["off_road_ratio"] > 1.0


def test_summarize_neutral_rates():
    pts = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]])
    rows = [
        {"neutral": evaluate(pts, [], LANE)},
        {"neutral": evaluate(pts, [np.array([[10.0, 0.0]] * 4)], LANE)},
    ]
    s = summarize_neutral(rows)
    assert s["n"] == 2
    assert s["collision_rate"] == 0.5
    assert 0.0 <= s["mean_oracle_score"] <= 100.0
