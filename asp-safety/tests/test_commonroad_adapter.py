"""Tests for the native CommonRoad adapter (S38)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from commonroad_adapter import (  # noqa: E402
    build_selftest_scenario,
    commonroad_available,
    load_commonroad,
    load_commonroad_dir,
)

pytestmark = pytest.mark.skipif(
    not commonroad_available(), reason="commonroad-io is not installed"
)


def test_selftest_scenario_roundtrip(tmp_path):
    path = build_selftest_scenario(str(tmp_path / "selftest.xml"))
    assert path.exists() and path.stat().st_size > 0
    scenarios = load_commonroad(str(path))
    assert len(scenarios) == 1
    scenario = scenarios[0]
    assert scenario["pred"].shape == (4, 2)
    assert np.allclose(scenario["pred"][0], [0.0, 0.0])
    assert len(scenario["agents"]) >= 1
    assert scenario["map_data"]["lanes"]
    assert scenario["map_data"]["lane_width"]
    assert scenario["source"] == "commonroad"
    assert scenario["planner"] in (
        "lanelet_route_pure_pursuit",
        "lanelet_goal_connector",
        "cv_fallback",
    )
    assert isinstance(scenario["route_lanelets"], list)


def test_cv_planner_switch(tmp_path):
    path = build_selftest_scenario(str(tmp_path / "selftest.xml"))
    scenario = load_commonroad(str(path), planner="cv")[0]
    assert scenario["planner"] == "cv"
    assert scenario["pred"].shape == (4, 2)
    assert np.allclose(scenario["pred"][0], [0.0, 0.0])


def test_frenet_planner_switch(tmp_path):
    path = build_selftest_scenario(str(tmp_path / "selftest.xml"))
    scenario = load_commonroad(str(path), planner="frenet")[0]
    assert scenario["planner"] in (
        "inrepo_frenet",
        "inrepo_fallback_frenet",
        "official_frenet",
    )
    assert scenario["pred"].shape == (4, 2)
    assert np.allclose(scenario["pred"][0], [0.0, 0.0])


def test_selftest_scenario_is_checkable(tmp_path):
    from checker import TrajectoryChecker

    path = build_selftest_scenario(str(tmp_path / "selftest.xml"))
    scenario = load_commonroad(str(path))[0]
    checker = TrajectoryChecker("rules", interstep_check=True)
    safe, violations = checker.check(
        scenario["pred"],
        other_vehicles=scenario["agents"],
        map_data=scenario["map_data"],
    )
    assert isinstance(safe, bool)
    assert isinstance(violations, list)


def test_directory_loads_multiple_scenarios(tmp_path):
    build_selftest_scenario(str(tmp_path / "a.xml"), ego_velocity=8.0, obstacle_x=9.0)
    build_selftest_scenario(str(tmp_path / "b.xml"), ego_velocity=12.0, obstacle_x=12.0)
    scenarios = load_commonroad_dir(str(tmp_path))
    assert len(scenarios) == 2
    assert {s["id"] for s in scenarios} == {"cr_a", "cr_b"}
    assert all(s["pred"].shape == (4, 2) for s in scenarios)


def test_official_route_provider_if_available(tmp_path):
    import os

    provider_python = os.environ.get(
        "COMMONROAD_ROUTE_PYTHON",
        r"C:\envs\cr-route\Scripts\python.exe",
    )
    if not Path(provider_python).exists():
        pytest.skip(f"official route venv not found: {provider_python}")
    path = build_selftest_scenario(str(tmp_path / "selftest.xml"))
    scenario = load_commonroad(
        str(path),
        route_provider="official",
        route_provider_python=provider_python,
    )[0]
    assert scenario["route_provider"]["requested"] == "official"
    status = scenario["official_route"].get("status")
    assert status in ("ok", "no_route")
    if status == "ok":
        assert scenario["planner"] == "official_route_pure_pursuit"
        assert scenario["route_lanelets"]
