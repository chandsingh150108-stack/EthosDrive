"""Tests for the dashboard rule-timeline builder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "demo" / "build_cache.py"
SPEC = importlib.util.spec_from_file_location("build_cache", MODULE_PATH)
assert SPEC and SPEC.loader
build_cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_cache)


def _entry(rule, time, action):
    return {"rule": rule, "timestep": time, "correction_type": action}


def test_timeline_groups_counts_and_annotates_findings():
    applied = [
        _entry("unsafe_lane_change_gap", 1, "frenet_velocity_reduction_30pct"),
        _entry("unsafe_lane_change_gap", 1, "frenet_velocity_reduction_30pct"),
        _entry("cut_in", 1, "advisory_no_change"),
        _entry("qp_optimization", 0, "qp_infeasible_3r_fallback_optimal"),
    ]
    findings = [
        {"rule": "cut_in", "time": 1, "vehicle": "vehicle_0", "type": "hazard"}
    ]

    timeline = build_cache._timeline(applied, findings)

    assert [row["time"] for row in timeline] == [0, 1, 1]
    gap = next(row for row in timeline if row["rule"] == "unsafe_lane_change_gap")
    assert gap["count"] == 2
    cut_in = next(row for row in timeline if row["rule"] == "cut_in")
    assert cut_in["vehicle"] == "vehicle_0"
    assert cut_in["type"] == "hazard"


def test_timeline_is_empty_without_applied_entries():
    assert build_cache._timeline([], []) == []
