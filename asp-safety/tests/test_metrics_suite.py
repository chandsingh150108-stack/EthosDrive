"""Tests for the S38 standard metric suite."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from metrics_suite import (  # noqa: E402
    aggregate_openloop,
    collision_proxy,
    ds_sr_hm,
    latency_summary,
    rule_conformance,
    success_summary,
    wilson_ci,
)


def _rows():
    return [
        {
            "scene_idx": 0,
            "initial_safe": False,
            "initial_violations": ["speed_limit", "lane_keeping"],
            "final_safe": True,
            "residual": [],
            "newly_fixed": True,
            "latency_ms": 10.0,
        },
        {
            "scene_idx": 1,
            "initial_safe": False,
            "initial_violations": ["collision_avoidance"],
            "final_safe": False,
            "residual": ["collision_avoidance", "cut_in"],
            "newly_fixed": False,
            "latency_ms": 30.0,
        },
        {
            "scene_idx": 2,
            "initial_safe": True,
            "initial_violations": [],
            "final_safe": True,
            "residual": [],
            "newly_fixed": False,
            "latency_ms": 20.0,
        },
    ]


def test_latency_summary_percentiles():
    s = latency_summary([10.0, 20.0, 30.0])
    assert s["n"] == 3
    assert s["p50"] == 20.0
    assert 20.0 <= s["p95"] <= 30.0
    assert s["mean"] == 20.0
    assert latency_summary([])["n"] == 0


def test_wilson_ci_bounds():
    ci = wilson_ci(3, 8)
    assert ci["n"] == 8
    assert 0.0 <= ci["lo"] <= ci["point"] <= ci["hi"] <= 1.0
    assert ci["point"] == 3 / 8


def test_rule_conformance_counts():
    conf = rule_conformance(_rows())
    assert conf["speed_limit"]["initial_scenes"] == 1
    assert conf["speed_limit"]["residual_scenes"] == 0
    assert conf["speed_limit"]["fix_rate"] == 1.0
    assert conf["collision_avoidance"]["residual_scenes"] == 1
    assert conf["collision_avoidance"]["fix_rate"] == 0.0
    assert conf["cut_in"]["new_scenes"] == 1


def test_success_and_collision_proxy():
    rows = _rows()
    succ = success_summary(rows)
    assert succ["n"] == 3
    assert succ["n_initial_unsafe"] == 2
    assert succ["n_newly_fixed"] == 1
    assert abs(succ["fixed_of_unsafe"] - 0.5) < 1e-9
    assert succ["n_final_safe"] == 2
    coll = collision_proxy(rows)
    assert coll["initial_scenes"] == 1
    assert coll["residual_scenes"] == 1


def test_aggregate_openloop_structure():
    block = aggregate_openloop(_rows(), "demo")
    assert block["method"] == "demo"
    assert "success" in block
    assert "rule_conformance" in block
    assert block["latency_ms"]["n"] == 3


def test_ds_sr_hm_proxy():
    runs = [
        {
            "engine": "off",
            "sim_km": 0.6,
            "replans": 90,
            "give_ups": 0,
            "collided": False,
            "status": "distance_reached",
            "outcome": "route_completed",
            "config": {"max_distance_m": 600.0},
        },
        {
            "engine": "qp",
            "sim_km": 0.03,
            "replans": 20,
            "give_ups": 1,
            "collided": True,
            "status": "stalled",
            "outcome": "collision",
            "config": {"max_distance_m": 600.0},
        },
    ]
    out = ds_sr_hm(runs, target_km=0.6)
    assert out["available"] is True
    assert out["proxy"] is True
    assert 0.0 <= out["DS"] <= 100.0
    assert 0.0 <= out["SR"] <= 1.0
    assert 0.0 <= out["HM"] <= 100.0
    assert out["by_engine"]["off"]["SR"] == 1.0
    assert out["by_engine"]["qp"]["SR"] == 0.0
    assert ds_sr_hm([])["available"] is False
