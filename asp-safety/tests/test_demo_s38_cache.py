"""Tests for the S38 baselines cache builder (no planner, no CARLA)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "demo" / "build_s38_cache.py"
)
SPEC = importlib.util.spec_from_file_location("build_s38_cache", MODULE_PATH)
assert SPEC and SPEC.loader
build_s38_cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build_s38_cache)


def _summary(*, safe=1, n=1, unsafe=0, fixed=0, oracle=80.0):
    return {
        "method": "asp_heuristic",
        "success": {
            "n": n,
            "n_final_safe": safe,
            "n_initial_safe": n - unsafe,
            "n_initial_unsafe": unsafe,
            "n_newly_fixed": fixed,
            "fixed_of_unsafe": fixed / unsafe if unsafe else 0.0,
        },
        "neutral": {
            "collision_rate": 0.0,
            "lane_violation_rate": 0.0,
            "speed_violation_rate": 0.0,
            "comfort_violation_rate": 0.0,
            "mean_legality_score": 100.0,
            "mean_min_clearance_m": 7.0,
            "mean_progress_m": 3.0,
            "mean_safety_score": 100.0,
            "mean_oracle_score": oracle,
        },
        "collision_proxy": {
            "residual_scenes": 0,
            "residual_rate_pct": 0.0,
        },
        "latency_ms": {"p50": 10.0, "p95": 20.0},
    }


def _set(*, n=1, unsafe=0, fixed=0, l2=1.5):
    return {
        "summaries": {
            "asp_heuristic": _summary(
                n=n, unsafe=unsafe, fixed=fixed, oracle=80.0
            )
        },
        "rows": {"asp_heuristic": [{"l2": l2, "error": None}]},
        "paired": [],
        "provenance": {"git_sha": "abc123"},
    }


def _benchmark(scenario_ids):
    return {
        "n_scenarios": len(scenario_ids),
        "n_skipped": 0,
        "horizon_steps": 4,
        "scenario_ids": scenario_ids,
        "official_route": {
            sid: {"status": "ok", "n_routes": 1, "route_lanelets": [1]}
            for sid in scenario_ids
        },
        "official_route_status": {"ok": len(scenario_ids)},
        "planner_counts": {"official_frenet": len(scenario_ids)},
    }


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixtures(tmp_path: Path) -> None:
    _write(tmp_path / "stl_baseline_s38.json", _set(n=10, unsafe=8, fixed=3))
    _write(
        tmp_path / "midsize_openloop_s38.json",
        _set(n=40, unsafe=32, fixed=11),
    )
    official = _set(n=5, unsafe=5, fixed=1)
    official["benchmark"] = _benchmark(["cr_a", "cr_b"])
    _write(tmp_path / "commonroad_official_frenet_s38.json", official)
    fixture = _set(n=6, unsafe=4, fixed=4)
    fixture["benchmark"] = _benchmark(["fx_0", "fx_1"])
    _write(tmp_path / "commonroad_benchmark_frenet_s38.json", fixture)

    _write(
        tmp_path / "carla_paired_s38.json",
        {
            "n_runs": 3,
            "seeds": [1],
            "scenarios": ["S1"],
            "ds_sr_hm": {
                "by_engine": {
                    "off": {"DS": 60.0, "SR_pct": 50.0, "HM": 55.0},
                    "heuristic": {"DS": 40.0, "SR_pct": 30.0, "HM": 34.0},
                    "qp": {"DS": 35.0, "SR_pct": 20.0, "HM": 25.0},
                }
            },
            "paired": [],
            "per_run": [
                {
                    "engine": "off",
                    "collided": True,
                    "sim_km": 0.2,
                    "outcome": "route_completed",
                },
                {
                    "engine": "heuristic",
                    "collided": False,
                    "sim_km": 0.1,
                    "outcome": "route_completed",
                },
                {
                    "engine": "qp",
                    "collided": False,
                    "sim_km": 0.1,
                    "outcome": "route_completed",
                },
            ],
            "note": "test note",
        },
    )
    _write(
        tmp_path / "midsize_closed_loop_s38.json",
        {
            "executed": False,
            "protocol": {
                "runs": [{"engine": "off", "scenario": "S1", "seed": 1}],
                "seeds": [1],
                "scenarios": ["S1"],
                "engines": ["off"],
                "plan_engine": "lane",
                "max_minutes": 6,
                "max_distance_m": 600,
            },
        },
    )


def test_build_payload_and_outputs(tmp_path):
    experiments = tmp_path / "experiments"
    demo = tmp_path / "demo"
    experiments.mkdir()
    _fixtures(experiments)

    payload = build_s38_cache.build_payload(experiments)
    assert payload["kind"] == "s38_baselines"
    assert payload["git_sha"] == "abc123"
    assert payload["set_order"] == [
        "warm10",
        "synthetic40",
        "official5",
        "fixture6",
    ]

    warm = payload["sets"]["warm10"]
    assert warm["methods"][0]["mean_l2"] == 1.5
    assert warm["methods"][0]["fixed_pct"] == 37.5

    official = payload["sets"]["official5"]
    assert official["l2_meaningful"] is False
    assert official["methods"][0]["mean_l2"] is None
    assert payload["commonroad"]["planner_counts"]["official_frenet"] == 2

    closed = payload["closed_loop"]
    assert closed["n_runs"] == 3
    assert closed["engines"][0]["collisions"] == 1
    assert closed["protocol75"]["executed"] is False
    assert closed["protocol75"]["runs"] == 1
    assert "No 75-run results are claimed" in closed["protocol75"]["note"]

    cache_path, js_path = build_s38_cache.write_outputs(payload, demo)
    assert cache_path.exists()
    assert js_path.read_text(encoding="utf-8").startswith(
        "window.__S38_DATA__ = "
    )
    encoded = cache_path.read_text(encoding="utf-8")
    assert str(experiments) not in encoded
