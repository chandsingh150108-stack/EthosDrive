"""S39 parity and regression tests for slicing, AST loading, fast keys,
lane geometry precomputation, and the cross-call exact result cache.

Every optimization is behavior-preserving; these tests compare the
optimized checker against the unsliced/full catalog and uncached paths
on exact verdicts, violations, constraints, and internal atoms.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import checker as checker_mod  # noqa: E402
from checker import (  # noqa: E402
    TrajectoryChecker,
    _FactCollector,
    _clingo_fact_sigs,
)
from data_loader import context_from_dump  # noqa: E402
from lane_index import LaneIndex  # noqa: E402
from rule_slicer import RuleSlicer  # noqa: E402

_RULES_DIR = str(Path(__file__).parent.parent / "rules")
_FRAME = Path(__file__).parent.parent / "experiments" / "warm_contexts_s34_frame_s37.json"


def _canon(result):
    ok = bool(result[0])
    violations = result[1]
    constraints = result[2] if len(result) > 2 else {}
    return (
        ok,
        sorted(
            tuple(sorted((str(k), str(v)) for k, v in item.items()))
            for item in violations
        ),
        {
            key: sorted(str(value) for value in values)
            for key, values in (constraints or {}).items()
        },
    )


def _full_checker(**kwargs):
    c = TrajectoryChecker(_RULES_DIR, **kwargs)
    c._context_exclusions = lambda *a, **k: frozenset()
    c._get_rule_slicer = lambda: None
    return c


def _sliced_checker(**kwargs):
    kwargs.setdefault("result_cache_enabled", False)
    return TrajectoryChecker(_RULES_DIR, **kwargs)


def _make_carla(
    light_color="red",
    with_light=True,
    with_intersection=True,
    n_agents=10,
    lane_id="carla_r1_l-1",
):
    t = np.arange(6, dtype=np.float64)
    ego = np.column_stack([t * 5.0, np.zeros(6)])
    agents = []
    for i in range(n_agents):
        x0 = 8.0 + 4.0 * i
        if i % 3 == 0:
            agents.append(np.column_stack([x0 + t * 3.0, np.zeros(6)]))
        elif i % 3 == 1:
            agents.append(np.column_stack([x0 + t * 4.0, np.full(6, 1.8)]))
        else:
            agents.append(np.column_stack([40.0 - t * 6.0, np.full(6, 3.5)]))
    mapd = {
        "lanes": {
            lane_id: [
                {"x1": -20.0, "y1": 0.0, "x2": 0.0, "y2": 0.0},
                {"x1": 0.0, "y1": 0.0, "x2": 3.0, "y2": 0.0},
                {"x1": 3.0, "y1": 0.0, "x2": 6.0, "y2": 0.0},
                {"x1": 6.0, "y1": 0.0, "x2": 60.0, "y2": 0.0},
            ]
        },
        "lane_width": {lane_id: 3.5},
        "road_type": {lane_id: "urban"},
        "lane_direction": {lane_id: [1.0, 0.0]},
    }
    lights = {}
    if with_intersection:
        mapd["intersections"] = {"light_7": {"x": 30.0, "y": 0.0, "radius": 15.0}}
    if with_light:
        lights = {
            "light_7": {
                "color": light_color,
                "times": [0, 1, 2, 3, 4, 5],
                "x": 30.0,
                "y": 0.0,
                "radius": 15.0,
            }
        }
    return ego, agents, mapd, (lights or None)


def test_warm_contexts_slicing_parity():
    """Runtime slicing matches the full unsliced catalog on warm contexts."""
    payload = json.loads(_FRAME.read_text())
    sliced = _sliced_checker()
    full = _full_checker()
    assert sliced._get_rule_slicer() is not None, "catalog slicing must be active"
    checked = 0
    for sid, entry in sorted(payload["scenes"].items(), key=lambda kv: int(kv[0])):
        ctx = context_from_dump(entry)
        for label in ("pred", "gt"):
            traj = np.asarray(ctx[label], dtype=np.float64)
            if traj.ndim != 2 or traj.shape[1] != 2 or len(traj) < 2:
                continue
            kwargs = {
                "map_data": ctx["map_data"],
                "other_vehicles": ctx["other_vehicles"],
            }
            a = sliced.check(
                traj,
                include_constraints=True,
                include_internal=True,
                **kwargs,
            )
            b = full.check(
                traj,
                include_constraints=True,
                include_internal=True,
                **kwargs,
            )
            assert _canon(a) == _canon(b), f"slice parity failed on scene {sid} {label}"
            checked += 1
    assert checked >= 10
    assert sliced._slice_cache, "expected at least one cached specialized slice"
    smallest = min(len(entry[0]) for entry in sliced._slice_cache.values())
    assert smallest < len(sliced._program_blob), "slice must shrink the catalog"


def test_context_feature_matrix_parity():
    """Every context feature family keeps exact parity with the full catalog."""
    ego = np.array(
        [[0, 0], [5, 0], [10, 0], [15, 0], [20, 0], [25, 0]], dtype=np.float64
    )
    agents = [
        np.array(
            [[10, 0], [15, 0], [20, 0], [25, 0], [30, 0], [35, 0]],
            dtype=np.float64,
        ),
        np.array(
            [[10, 1.8], [14, 1.8], [18, 1.8], [22, 1.8], [26, 1.8], [30, 1.8]],
            dtype=np.float64,
        ),
    ]
    map_all = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 3.5},
        "lane_direction": {"l1": [1.0, 0.0]},
        "road_type": {"l1": "urban"},
        "speed_limit": {"l1": 13.4},
        "min_speed_limit": {"l1": 5.0},
        "lane_boundary": [["l1", "l2", "solid"]],
        "lane_restriction": {"l1": ["hov", 2, 7]},
        "lane_type": {"l1": "bicycle"},
        "no_u_turn": ["l1"],
        "no_turn_on_red": {"i1": ["right"]},
        "controls_approach": {"i1": "l1"},
        "crosswalks": [{"id": "c1", "x1": 0.0, "y1": 0.0, "x2": 5.0, "y2": 5.0}],
        "sidewalks": [{"id": "s1", "x1": 0.0, "y1": 5.0, "x2": 5.0, "y2": 8.0}],
        "fixed_obstacles": [{"id": "o1", "x1": 2.0, "y1": 2.0, "x2": 3.0, "y2": 3.0}],
        "no_passing_zones": [{"id": "np1", "x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 10.0}],
        "merge_lanes": {"l1": {"end_point": 50.0}},
        "conflict_points": [{"id": "cp1", "x": 10.0, "y": 0.0}],
        "oncoming_lanes": {"l1": "i1"},
        "intersections": {"i1": {"x": 20.0, "y": 0.0, "radius": 10.0}},
        "sightline": {"l1": 50.0},
    }
    lights = {
        "i1": {
            "color": "red",
            "times": [0, 1, 2, 3, 4, 5],
            "x": 20.0,
            "y": 0.0,
            "radius": 10.0,
            "arrows": {"left": "red"},
        }
    }
    zones = [
        {
            "id": "z1",
            "x1": 0.0,
            "y1": 0.0,
            "x2": 20.0,
            "y2": 5.0,
            "type": "school",
            "active": True,
            "speed_limit": 6.7,
            "crossing_guard": "stop",
            "workers": [
                {"id": "w1", "x": 5.0, "y": 1.0, "t": 0, "times": [0, 1]}
            ],
            "lane_shifts": [{"lane": "l1", "path": "p"}],
        }
    ]
    peds = [
        {"id": "p1", "type": "pedestrian", "positions": {0: (1.0, 1.0), 1: (2.0, 2.0)}}
    ]
    weather = {
        "road_condition": {0: "wet"},
        "time_of_day": {0: "night"},
        "perception_confidence": {0: "low"},
        "weather_severity": {0: "severe"},
        "wet_speed_factor": 80,
        "headlight_range": 30.0,
        "confidence_speed_caps": {"low": 5.0},
        "threshold_adjustments": {"severe": {"speed": 80, "gap": 150}},
    }
    intent = {
        "turn": "left",
        "maneuver": "overtake",
        "maneuver_direction": "left",
        "maneuver_time": 0,
        "lead_vehicle": {0: "vehicle_0"},
        "queue_members": ["vehicle_0"],
        "predicted_positions": {"vehicle_0": {0: (10.0, 0.0)}},
        "signal_active": {"left": True},
        "overtake_side": {0: "left"},
        "lead_turning_left": ["vehicle_1"],
        "platoon": {
            "id": "p1",
            "members": ["vehicle_0"],
            "comm_active": True,
            "lead_vehicle": "vehicle_0",
        },
        "blind_spots": {"left": {"x1": 0.0, "y1": 0.0, "x2": 5.0, "y2": 5.0}},
        "occupancy": 1,
        "current_time": 7,
    }
    base = {"map_data": map_all, "other_vehicles": agents}
    cases = [
        ("bare", {}),
        ("map", {"map_data": map_all}),
        ("agents", {"map_data": map_all, "other_vehicles": agents}),
        ("lights", {**base, "traffic_lights": lights}),
        ("zones", {**base, "zones": zones}),
        ("pedestrians", {**base, "pedestrians": peds}),
        ("weather", {**base, "weather": weather}),
        ("intent", {**base, "ego_intent": intent}),
        (
            "max_internal",
            {
                **base,
                "traffic_lights": lights,
                "zones": zones,
                "pedestrians": peds,
                "weather": weather,
                "ego_intent": intent,
            },
        ),
    ]
    sliced = _sliced_checker(lane_change_abort_enabled=True)
    full = _full_checker(lane_change_abort_enabled=True)
    for name, kwargs in cases:
        a = sliced.check(
            ego, include_constraints=True, include_internal=True, **kwargs
        )
        b = full.check(
            ego, include_constraints=True, include_internal=True, **kwargs
        )
        assert _canon(a) == _canon(b), f"context parity mismatch: {name}"


def test_carla_hyphen_lane_ids_effective_facts():
    """Hyphenated lane ids are discarded by Clingo and stay parity-exact."""
    sliced = _sliced_checker()
    full = _full_checker()
    for name, kwargs in {
        "asbuilt": {},
        "wellformed": {"lane_id": "carla_r1_l1"},
        "nolight": {"with_light": False},
        "no_intersection": {"with_light": False, "with_intersection": False},
    }.items():
        ego, agents, mapd, lights = _make_carla(**kwargs)
        call_kw = {"map_data": mapd, "other_vehicles": agents}
        if lights:
            call_kw["traffic_lights"] = lights
        a = sliced.check(
            ego, include_constraints=True, include_internal=True, **call_kw
        )
        b = full.check(
            ego, include_constraints=True, include_internal=True, **call_kw
        )
        assert _canon(a) == _canon(b), f"CARLA parity mismatch: {name}"

    # Effective signatures: lane/5 is absent when the id has '-'.
    ego, agents, mapd, _ = _make_carla(lane_id="carla_r1_l-1")
    collector = _FactCollector()
    sliced._build_context_facts(
        collector, ego, agents, mapd, None, None, None, None, None, None
    )
    sigs = sliced._effective_sigs_for_chunks(collector.lines)
    assert "lane/5" not in sigs
    assert sigs == _clingo_fact_sigs("\n".join(collector.lines))

    ego, agents, mapd, _ = _make_carla(lane_id="carla_r1_l1")
    collector = _FactCollector()
    sliced._build_context_facts(
        collector, ego, agents, mapd, None, None, None, None, None, None
    )
    sigs = sliced._effective_sigs_for_chunks(collector.lines)
    assert "lane/5" in sigs
    assert sigs == _clingo_fact_sigs("\n".join(collector.lines))


def test_extras_bypass_slicing():
    """Raw ASP extras must bypass predicate slicing and keep full semantics."""
    sliced = _sliced_checker()
    full = _full_checker()
    ego = np.array(
        [[0, 0], [5, 0], [10, 0], [15, 0], [20, 0], [25, 0]], dtype=np.float64
    )
    mapd = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "intersections": {"i1": {"x": 20.0, "y": 0.0, "radius": 2.0}},
    }
    extras = {
        "facts": [
            "queue_ahead(vehicle_0, i1, 2).",
            "space_beyond_box(ego, vehicle_0, i1, 2, 100).",
            "ego_length(400).",
            "vehicle(vehicle_0).",
        ]
    }
    a = sliced.check(
        ego,
        map_data=mapd,
        extras=extras,
        include_constraints=True,
        include_internal=True,
    )
    b = full.check(
        ego,
        map_data=mapd,
        extras=extras,
        include_constraints=True,
        include_internal=True,
    )
    assert _canon(a) == _canon(b)
    assert not sliced._slice_cache, "extras must not use the predicate slicer"


def test_result_cache_cross_call_filtering_and_profile_disable():
    """A plain call caches a canonical superset that serves all flag modes."""
    ego = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], dtype=np.float64
    )
    agent = np.array([[25.0, 0.5]] * 6, dtype=np.float64)
    mapd = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 120.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "lane_direction": {"l1": [1.0, 0.0]},
        "speed_limit": {"l1": 5.0},
    }
    kwargs = {"map_data": mapd, "other_vehicles": [agent]}
    cached = TrajectoryChecker(_RULES_DIR)
    uncached = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)

    r_plain = cached.check(ego, **kwargs)
    assert len(cached._result_cache) == 1
    r_cons = cached.check(ego, include_constraints=True, **kwargs)
    r_int = cached.check(ego, include_internal=True, **kwargs)
    r_both = cached.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert len(cached._result_cache) == 1, "all flag modes share one canonical entry"
    assert len(r_plain) == 2 and len(r_cons) == 3
    assert not any(
        v.get("type") in ("ttc", "threat", "comfort", "future", "any")
        for v in r_plain[1]
    )
    assert any(
        v.get("type") in ("ttc", "threat", "comfort", "future", "any")
        for v in r_both[1]
    )
    assert r_cons[2] and any(r_cons[2].values())

    assert _canon(r_plain) == _canon(uncached.check(ego, **kwargs))
    assert _canon(r_cons) == _canon(
        uncached.check(ego, include_constraints=True, **kwargs)
    )
    assert _canon(r_int) == _canon(
        uncached.check(ego, include_internal=True, **kwargs)
    )
    assert _canon(r_both) == _canon(
        uncached.check(
            ego, include_constraints=True, include_internal=True, **kwargs
        )
    )

    profiled = TrajectoryChecker(_RULES_DIR, profile=True)
    profiled.check(ego, **kwargs)
    assert not profiled._result_cache, "result cache must be disabled under profile"
    assert profiled.last_profile.get("n_shown", 0) > 0


def test_result_cache_deepcopy_isolation():
    """Caller mutation of returned structures cannot poison cached results."""
    ego = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], dtype=np.float64
    )
    agent = np.array([[25.0, 0.5]] * 6, dtype=np.float64)
    mapd = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 120.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "speed_limit": {"l1": 5.0},
    }
    kwargs = {"map_data": mapd, "other_vehicles": [agent]}
    cached = TrajectoryChecker(_RULES_DIR)
    uncached = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)
    baseline = _canon(
        uncached.check(
            ego, include_constraints=True, include_internal=True, **kwargs
        )
    )
    first = cached.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert _canon(first) == baseline
    first[1].append({"rule": "poison", "vehicle": "ego", "time": 0})
    if first[1]:
        first[1][0]["rule"] = "poison"
    first[2]["v_max"].append((99, 99))
    second = cached.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert _canon(second) == baseline
    # Mutate the hit copy too, then verify another hit is still clean.
    second[1].clear()
    second[2]["v_max"].clear()
    third = cached.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert _canon(third) == baseline


def test_result_cache_invalidation_and_lru_bound():
    """Content/flags invalidation and bounded LRU behavior."""
    ego = np.array(
        [[0, 0], [5, 0], [10, 0], [15, 0], [20, 0], [25, 0]], dtype=np.float64
    )
    agent = np.array([[10.0, 0.0]] * 6, dtype=np.float64)
    mapd = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "speed_limit": {"l1": 5.0},
    }
    weather = {"road_condition": {0: "wet"}, "wet_speed_factor": 80}
    cached = TrajectoryChecker(_RULES_DIR, result_cache_entries=2)
    uncached = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)

    def check_both(**kw):
        a = cached.check(
            ego, include_constraints=True, include_internal=True, **kw
        )
        b = uncached.check(
            ego, include_constraints=True, include_internal=True, **kw
        )
        assert _canon(a) == _canon(b)

    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    # Mutate map dict in place.
    mapd["lane_width"]["l1"] = 1.0
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    mapd["lane_width"]["l1"] = 4.0
    # Mutate agent ndarray in place.
    agent[0, 0] = 15.0
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    # Mutate context dict in place.
    weather["road_condition"][0] = "dry"
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    # Mutate trajectory ndarray in place.
    ego[0, 0] = 2.0
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    # Flag changes must invalidate.
    cached.lane_change_abort_enabled = True
    uncached.lane_change_abort_enabled = True
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)
    # Interstep flag changes must invalidate.
    cached.interstep_check = True
    uncached.interstep_check = True
    check_both(map_data=mapd, other_vehicles=[agent], weather=weather)

    # LRU capacity bound: distinct trajectories evict old entries.
    lru = TrajectoryChecker(_RULES_DIR, result_cache_entries=2)
    for dx in (0.0, 1.0, 2.0, 3.0):
        traj = ego.copy()
        traj[:, 0] += dx
        lru.check(traj, map_data=mapd)
    assert len(lru._result_cache) <= 2


def test_lane_index_precomputed_geometry_parity():
    """Precomputed lane geometry matches the loop oracle exactly."""
    mapd = {
        "lanes": {
            "l_straight": [
                {"x1": -10.0, "y1": 0.0, "x2": 30.0, "y2": 0.0},
                {"x1": 30.0, "y1": 0.0, "x2": 50.0, "y2": 5.0},
            ],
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
    trajectories = {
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
    }
    checker = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)
    collector = _FactCollector()
    checker._add_lane_membership_loop(collector, trajectories, mapd)
    oracle = set()
    for block in collector.lines:
        oracle.update(block.splitlines())
    index = LaneIndex(mapd)
    assert index._lane_positions, "precomputed lane positions must be populated"
    facts = set()
    for vid, traj in trajectories.items():
        facts.update(index.in_lane_facts(vid, traj))
    assert facts == oracle


def test_ast_vs_string_rule_loading_parity(monkeypatch):
    """Cached AST loading matches string add loading exactly."""
    ego = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], dtype=np.float64
    )
    agent = np.array([[25.0, 0.5]] * 6, dtype=np.float64)
    mapd = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 120.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "speed_limit": {"l1": 5.0},
    }
    kwargs = {"map_data": mapd, "other_vehicles": [agent]}
    ast_checker = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)
    a = ast_checker.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert ast_checker._ast_cache, "expected cached AST nodes"
    monkeypatch.setattr(checker_mod, "clingo_ast", None)
    string_checker = TrajectoryChecker(_RULES_DIR, result_cache_enabled=False)
    b = string_checker.check(
        ego, include_constraints=True, include_internal=True, **kwargs
    )
    assert not string_checker._ast_cache
    assert _canon(a) == _canon(b)


def test_unsupported_catalog_disables_slicing():
    """Slicer returns None for unsupported directives instead of guessing."""
    slicer = RuleSlicer("#const x = 1.\n#show p/1.\np(1).\n")
    assert not slicer.supported
    assert slicer.slice({"p/1"}) is None
