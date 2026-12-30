"""Checker edge-semantics tests (TG-4 / T-7).

Shape validation, malformed-agent tolerance, cull-radius behavior,
warning-vs-violation separation, light timing keys, and determinism.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from checker import TrajectoryChecker  # noqa: E402

_RULES_DIR = str(Path(__file__).parent.parent / "rules")


def _checker(**kwargs):
    return TrajectoryChecker(_RULES_DIR, **kwargs)


def test_shape_validation():
    """Wrong shapes must raise ValueError, never silently ground."""
    c = _checker()
    for bad in [
        np.zeros((6, 3), dtype=np.float32),  # wrong width
        np.zeros((7, 2), dtype=np.float32),  # too many steps
        np.zeros((2, 2, 2), dtype=np.float32),  # wrong ndim
        np.zeros((0, 2), dtype=np.float32),  # empty plan
        np.array([[0.0, 0.0], [np.nan, 1.0]], dtype=np.float32),
    ]:
        try:
            c.check(bad)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for shape {bad.shape}")
    print("  [PASS] Shape validation rejects bad inputs")


def test_interstep_collision_opt_in():
    """S37: a crossing that clears between 1 s samples is caught."""
    ego = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float32)
    agent = np.array([[5.0, 10.0], [5.0, -10.0]], dtype=np.float32)
    off = _checker()
    safe_off, _ = off.check(ego, other_vehicles=[agent])
    assert safe_off, "1 s grid alone should miss the crossing"
    on = _checker(interstep_check=True)
    safe_on, violations = on.check(ego, other_vehicles=[agent])
    assert not safe_on
    assert any(
        v.get("rule") == "collision_avoidance"
        and v.get("source") == "interstep"
        for v in violations
    ), violations
    print("  [PASS] Inter-step collision opt-in")


def test_fixed_obstacle_swept_opt_in():
    """Fixed pole between 1 s grid samples is swept only when opted in."""
    ego = np.array(
        [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]],
        dtype=np.float32,
    )
    map_data = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 4.9, "y1": -0.2, "x2": 5.1, "y2": 0.2}
        ]
    }
    off = _checker()
    safe_off, v_off = off.check(ego, map_data=map_data)
    assert safe_off, f"grid samples miss the pole: {v_off}"
    on = _checker(interstep_check=True)
    safe_on, violations = on.check(ego, map_data=map_data)
    assert not safe_on
    swept = [
        v
        for v in violations
        if v.get("rule") == "fixed_obstacle_contact"
        and v.get("source") == "swept"
    ]
    assert swept and swept[0]["time"] == 0, violations

    # Offset path never touches the pole.
    offset = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 4.9, "y1": 4.0, "x2": 5.1, "y2": 4.5}
        ]
    }
    _, v_offset = on.check(ego, map_data=offset)
    assert not any(
        v.get("rule") == "fixed_obstacle_contact" for v in v_offset
    ), v_offset

    # No fixed obstacles: interstep path adds nothing new for a clean ego.
    safe_plain, v_plain = on.check(ego)
    assert safe_plain, v_plain
    print("  [PASS] Fixed-obstacle swept check is opt-in and offset-safe")


def test_malformed_agents_skipped():
    """Empty/malformed other_vehicles entries are skipped, not fatal."""
    c = _checker()
    ego = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )
    ok, v = c.check(
        ego,
        other_vehicles=[
            np.zeros((0, 2), dtype=np.float32),  # empty
            np.zeros((6, 3), dtype=np.float32),  # wrong width
            "junk",  # wrong type
        ],
    )
    assert ok, f"malformed agents should be skipped, got {v}"
    print("  [PASS] Malformed agents skipped without crash")


def test_cull_radius():
    """Agents beyond the cull radius are ignored."""
    c = _checker(max_agent_range_m=150.0)
    ego = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )
    far = np.array(
        [[200 + t, 0] for t in range(6)],
        dtype=np.float32,
    )
    ok, v = c.check(ego, other_vehicles=[far])
    assert ok, f"200 m agent should be culled, got {v}"
    near = np.array(
        [[0, 1] for _ in range(6)],
        dtype=np.float32,
    )
    ok2, v2 = c.check(ego, other_vehicles=[near])
    assert not ok2, "1 m agent must not be culled"
    print("  [PASS] Cull radius keeps near agents, drops far ones")


def test_warnings_never_unsafe():
    """Advisory warnings must not flip is_safe (R2.5 lane_departure)."""
    c = _checker()
    # y=1.8m: outer ~20% band of a 4m lane -> warning only, still in lane.
    traj = np.array(
        [[0, 1.8], [1, 1.8], [2, 1.8], [3, 1.8], [4, 1.8], [5, 1.8]],
        dtype=np.float32,
    )
    map_data = {
        "lanes": {"l1": [{"x1": -10, "y1": 0, "x2": 100, "y2": 0}]},
        "lane_width": {"l1": 4.0},
    }
    ok, v = c.check(traj, map_data=map_data)
    warns = [x for x in v if x.get("type", "violation") == "warning"]
    hard = [x for x in v if x.get("type", "violation") != "warning"]
    assert warns, f"expected lane_departure warning, got {v}"
    assert any(
        d["rule"] == "lane_departure" for d in warns
    ), f"warning must be named lane_departure, got {v}"
    assert ok and not hard, f"warning flipped is_safe: {v}"
    print("  [PASS] Warnings reported but never unsafe")


def test_light_time_keys():
    """Both 'time' and 'times' light keys must produce findings."""
    c = _checker()
    traj = np.array(
        [[14, 0], [16, 0], [18, 0], [20, 0], [22, 0], [24, 0]],
        dtype=np.float32,
    )
    map_data = {
        "lanes": {"l1": [{"x1": -10, "y1": 0, "x2": 50, "y2": 0}]},
        "lane_width": {"l1": 4.0},
        "controls_approach": {"i1": "l1"},
    }
    for lights in [
        {"i1": {"color": "red", "time": 3, "x": 20, "y": 0, "radius": 3}},
        {"i1": {"color": "red", "times": [3], "x": 20, "y": 0, "radius": 3}},
    ]:
        ok, v = c.check(traj, map_data=map_data, traffic_lights=lights)
        assert not ok and any(
            d["rule"] == "red_light" and d["time"] == 3 for d in v
        ), f"expected red_light@3, got {v}"
    print("  [PASS] 'time' and 'times' keys both work")


def test_determinism():
    """Repeated checks of the same scene must agree exactly."""
    c = _checker()
    ego = np.array(
        [[0, 0], [5, 0], [10, 0], [15, 0], [20, 0], [25, 0]],
        dtype=np.float32,
    )
    other = np.array(
        [[10, 3], [11, 3], [12, 3], [13, 3], [14, 3], [15, 3]],
        dtype=np.float32,
    )
    r1 = c.check(ego, other_vehicles=[other])
    r2 = c.check(ego, other_vehicles=[other])
    assert r1[0] == r2[0] and r1[1] == r2[1], f"{r1} != {r2}"
    print("  [PASS] Checks are deterministic")


def test_static_fact_cache_invalidates_on_content():
    """D7: cached map facts must refresh when map content changes."""
    c = _checker()
    m = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
    }
    traj = np.array([[5 * t, 1.5] for t in range(6)], dtype=np.float32)
    ok1, v1 = c.check(traj, map_data=m)
    assert ok1, f"wide lane should be safe, got {v1}"
    m["lane_width"]["l1"] = 1.0
    ok2, v2 = c.check(traj, map_data=m)
    assert not ok2 and any(
        d["rule"] == "lane_keeping" for d in v2
    ), f"narrow lane must invalidate cache, got {v2}"
    m["lane_width"]["l1"] = 4.0
    ok3, v3 = c.check(traj, map_data=m)
    assert ok3, f"restored lane should be safe, got {v3}"
    print("  [PASS] static fact cache invalidates on content change")


def test_explicit_times_honored():
    """Zone guard/worker facts fire only at listed timesteps (P-15).

    No invented phases: a stop guard at [3] must yield exactly
    school_guard_stop@3; a guard at [1] must yield exactly @1 (not @3).
    """
    c = _checker()
    traj = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )

    def _zones(guard_times):
        return [
            {
                "id": "z1",
                "x1": -5.0,
                "y1": -5.0,
                "x2": 15.0,
                "y2": 5.0,
                "type": "school",
                "active": True,
                "crossing_guard": "stop",
                "crossing_guard_times": guard_times,
            }
        ]

    ok, v = c.check(traj, zones=_zones([3]))
    hits = sorted(d["time"] for d in v if d["rule"] == "school_guard_stop")
    assert not ok and hits == [3], f"expected guard hit @3 only, got {v}"

    ok, v = c.check(traj, zones=_zones([1]))
    hits = sorted(d["time"] for d in v if d["rule"] == "school_guard_stop")
    assert not ok and hits == [1], f"expected guard hit @1 only, got {v}"
    print("  [PASS] Explicit guard times honored, no invented phases")


def test_check_aliasing():
    """P-15: check() never mutates input; safe path returns identical object."""
    c = _checker()
    safe = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )
    snapshot = safe.copy()
    ok, _ = c.check(safe)
    assert ok
    np.testing.assert_array_equal(safe, snapshot)

    out = c.get_safe_trajectory(safe)
    assert out is safe, "safe path must return the identical object"

    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    snapshot = fast.copy()
    out = c.get_safe_trajectory(fast)
    np.testing.assert_array_equal(fast, snapshot)
    assert out is not fast, "unsafe path must return a new object"
    print("  [PASS] check()/correction aliasing contract pinned")


def test_approach_vs_leave():
    """P-4: about_to_enter fires approaching, silent leaving/holding."""
    c = _checker()
    imap = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "intersections": {"i1": {"x": 20.0, "y": 0.0, "radius": 2.0}},
    }
    ex = {
        "facts": [
            "queue_ahead(vehicle_0, i1, 2).",
            "queue_ahead(vehicle_0, i1, 3).",
            "space_beyond_box(ego, vehicle_0, i1, 2, 100).",
            "space_beyond_box(ego, vehicle_0, i1, 3, 100).",
            "ego_length(400).",
            "vehicle(vehicle_0).",
        ]
    }
    appr = np.array(
        [[10, 0], [12, 0], [14, 0], [16, 0], [18, 0], [20, 0]],
        dtype=np.float32,
    )
    ok, v = c.check(appr, map_data=imap, extras=ex)
    assert not ok and any(
        d["rule"] == "box_blocking" for d in v
    ), f"approaching must fire box_blocking, got {v}"

    leave = np.array(
        [[20, 0], [22, 0], [24, 0], [26, 0], [28, 0], [30, 0]],
        dtype=np.float32,
    )
    ok, v = c.check(leave, map_data=imap, extras=ex)
    assert not any(
        d["rule"] == "box_blocking" for d in v
    ), f"leaving must not fire box_blocking, got {v}"

    hold = np.array([[16, 0]] * 6, dtype=np.float32)
    ok, v = c.check(hold, map_data=imap, extras=ex)
    assert not any(
        d["rule"] == "box_blocking" for d in v
    ), f"holding in band must not fire box_blocking, got {v}"
    print("  [PASS] about_to_enter distinguishes approach/leave/hold")


def test_stopped_before_proximity():
    """P-4: stopped_before needs a stop NEAR the feature (R6.5)."""
    c = _checker()
    m2 = {"crosswalks": [{"id": "c1", "x1": 10.0, "y1": -3.0, "x2": 14.0, "y2": 3.0}]}
    ped = [{"id": "p1", "positions": {t: (12.0, 0.0) for t in range(6)}}]
    ex = {"facts": ["in_crosswalk(1200, 0, c1)."]}

    stop_far = np.array([[100, 0]] * 6, dtype=np.float32)
    ok, v = c.check(stop_far, map_data=m2, pedestrians=ped, extras=ex)
    assert ok, f"stopped 86 m away has nothing to yield to, got {v}"

    stop_near = np.array([[11, 0]] * 6, dtype=np.float32)
    ok, v = c.check(stop_near, map_data=m2, pedestrians=ped, extras=ex)
    assert ok, f"stop at the crosswalk already yields, got {v}"

    moving = np.array(
        [[0, 0], [4, 0], [8, 0], [12, 0], [16, 0], [20, 0]], dtype=np.float32
    )
    ok, v = c.check(moving, map_data=m2, pedestrians=ped, extras=ex)
    assert not ok and any(
        d["rule"] == "crosswalk_yield" for d in v
    ), f"moving through must yield, got {v}"
    print("  [PASS] stopped_before is stop-line-relative")


def test_longitudinal_clearance_adjacency():
    """P-4: R4.2 is along-track; adjacent-lane proximity is R4.1's job."""
    c = _checker()
    m = {
        "lanes": {
            "l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}],
            "l2": [{"x1": -50.0, "y1": 5.0, "x2": 50.0, "y2": 5.0}],
        },
        "lane_width": {"l1": 4.0, "l2": 4.0},
    }
    ego = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32)
    side = np.array([[2, 5], [3, 5], [4, 5], [5, 5], [6, 5], [7, 5]], dtype=np.float32)
    ok, v = c.check(ego, other_vehicles=[side], map_data=m)
    assert not any(
        d["rule"] == "longitudinal_clearance" for d in v
    ), f"adjacent lane must not fire R4.2, got {v}"

    tail = np.array(
        [[0, 0], [0.5, 0], [1, 0], [1.5, 0], [2, 0], [2.5, 0]], dtype=np.float32
    )
    ok, v = c.check(ego, other_vehicles=[tail], map_data=m)
    assert not ok and any(
        d["rule"] == "longitudinal_clearance" for d in v
    ), f"same-lane tail must fire R4.2, got {v}"
    print("  [PASS] R4.2 uses along-track separation")


def test_conflict_aware_culling():
    """P-8/PR-3: fast closers beyond 150 m are kept; receders culled."""
    c = _checker(max_agent_range_m=150.0)
    ego = np.array([[0, 0]] * 6, dtype=np.float32)
    closer = np.array([[160 - 24 * t, 0] for t in range(6)], dtype=np.float32)
    ok, v = c.check(ego, other_vehicles=[closer], include_internal=True)
    assert any(
        d.get("type") == "ttc" for d in v
    ), f"24 m/s closer must be kept (ttc derived), got {v}"
    receder = np.array([[160 + 24 * t, 0] for t in range(6)], dtype=np.float32)
    ok, v = c.check(ego, other_vehicles=[receder], include_internal=True)
    assert not any(
        d.get("type") == "ttc" for d in v
    ), f"receder must be culled (no ttc), got {v}"
    print("  [PASS] Culling is conflict-aware")


def test_no_duplicate_findings():
    """RQ-4 regression: one solve per check, no duplicated dicts."""
    c = _checker()
    ego = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )
    other = np.array([[2.0, 0.0]] * 6, dtype=np.float32)
    _, v = c.check(ego, other_vehicles=[other])
    assert v, "overlap must produce findings"
    keys = [
        (
            d.get("rule"),
            d.get("vehicle"),
            d.get("vehicle2"),
            d.get("time"),
            d.get("type"),
        )
        for d in v
    ]
    assert len(keys) == len(set(keys)), f"duplicated findings: {v}"
    print("  [PASS] No duplicated findings")


def test_lane_end_tolerance():
    """Python in_lane_fact mirrors the ASP past-the-end tolerance."""
    c = _checker()
    m = {
        "lanes": {"l1": [{"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
    }
    # 1 m past the end: e*(e+L) = 1*11 <= 16 -> in lane.
    near = np.array([[t, 0] for t in range(5)] + [[11.0, 0.0]], dtype=np.float32)
    ok, v = c.check(near, map_data=m)
    assert not any(
        d["rule"] == "lane_keeping" and d["time"] == 5 for d in v
    ), f"1 m past end must hold lane, got {v}"
    # 10 m past the end: e*(e+L) = 10*20 > 16 -> out.
    far = np.array([[t, 0] for t in range(5)] + [[20.0, 0.0]], dtype=np.float32)
    ok, v = c.check(far, map_data=m)
    assert not ok and any(
        d["rule"] == "lane_keeping" and d["time"] == 5 for d in v
    ), f"10 m past end must leave, got {v}"
    print("  [PASS] Lane end tolerance mirrors ASP clause")


def test_context_subsetting_parity():
    """S32: context-gated rule subsetting is verdict/constraint exact."""
    _fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    _slow = np.array([[t, 0] for t in range(6)], dtype=np.float32)
    _map = {
        "lanes": {"l1": [{"x1": -10.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "lane_direction": {"l1": [1.0, 0.0]},
        "road_type": {"l1": "urban"},
        "speed_limit": {"l1": 5.0},
        "intersections": {"i1": {"x": 3.0, "y": 0.0, "radius": 1.5}},
        "controls_approach": {"i1": "l1"},
        "crosswalks": [{"id": "cw1", "x1": 2.5, "y1": -2.0, "x2": 3.5, "y2": 2.0}],
    }
    _lights = {"i1": {"color": "red", "times": [0, 1, 2, 3, 4, 5],
                      "x": 3.0, "y": 0.0, "radius": 1.5}}
    _weather = {
        "road_condition": {t: "wet" for t in range(6)},
        "wet_speed_factor": 80,
    }
    _zones = [{
        "id": "z1", "x1": 0.0, "y1": -2.0, "x2": 6.0, "y2": 2.0,
        "type": "construction", "active": True,
        "workers": [{"id": "w1", "x": 3.0, "y": 0.0}],
    }]
    _peds = [{"id": "p1", "positions": {t: (3.0, 0.0) for t in range(6)}}]
    _intent = {
        "turn": "left", "maneuver": "overtake", "maneuver_time": 2,
        "maneuver_direction": "left",
    }
    _extras = {"facts": [f"road_condition({t}, wet)." for t in range(6)]}
    _map_obs = dict(_map)
    _map_obs["fixed_obstacles"] = [
        {"id": "o1", "x1": 2.5, "y1": -1.0, "x2": 3.5, "y2": 1.0}
    ]

    contexts = [
        ("bare", _fast, {}),
        ("weather", _fast, {"map_data": _map, "weather": _weather}),
        ("lights", _slow, {"map_data": _map, "traffic_lights": _lights}),
        ("zones", _slow, {"zones": _zones}),
        ("pedestrians", _slow, {"map_data": _map, "pedestrians": _peds}),
        ("intent", _slow, {"ego_intent": _intent}),
        ("extras", _fast, {"map_data": _map, "extras": _extras}),
        ("fixed_obstacle", _slow, {"map_data": _map_obs}),
    ]

    def canon(result):
        ok, violations = result[0], result[1]
        constraints = result[2] if len(result) > 2 else None
        return (
            ok,
            sorted(tuple(sorted(v.items())) for v in violations),
            {
                k: sorted(str(x) for x in vals)
                for k, vals in (constraints or {}).items()
            },
        )

    subset = _checker()
    full = _checker()
    # Force the reference checker to always use the full 15-file blob.
    full._context_exclusions = lambda *a, **k: frozenset()

    for name, traj, kwargs in contexts:
        a = subset.check(
            traj, include_constraints=True, include_internal=True, **kwargs
        )
        b = full.check(
            traj, include_constraints=True, include_internal=True, **kwargs
        )
        assert canon(a) == canon(b), f"{name}: subset != full"

    six = frozenset(
        {
            "environmental.lp",
            "traffic_control.lp",
            "turning_rules.lp",
            "overtaking.lp",
            "emergency.lp",
            "intersection_behavior.lp",
        }
    )
    assert (
        subset._context_exclusions(None, None, None, None, None, None, None)
        == six
    ), "bare context must drop the six gated families"
    assert (
        subset._context_exclusions(_map, None, None, None, None, None, None)
        == six
    ), "a map alone does not activate weather/light/intent families"
    assert "traffic_control.lp" not in subset._context_exclusions(
        _map, _lights, None, None, None, None, None
    ), "lights must keep traffic_control"
    assert "environmental.lp" not in subset._context_exclusions(
        None, None, None, None, _weather, None, None
    ), "weather must keep environmental"
    assert "emergency.lp" not in subset._context_exclusions(
        None, None, _zones, None, None, None, None
    ), "zones/workers must keep emergency"
    assert subset._context_exclusions(
        None, None, None, None, None, None, {"facts": ["x."]}
    ) == frozenset(), "extras must bypass subsetting"
    print("  [PASS] Context-gated subsetting is parity-exact")


def test_checker_profile_records_breakdown():
    """S34 Phase 0: opt-in per-check profiling spans and counts."""
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    profiled = _checker(profile=True)
    ok, violations = profiled.check(fast)
    assert not ok and violations
    profile = profiled.last_profile
    for key in ("parse_load", "build_facts", "ground", "solve", "shown_scan"):
        assert key in profile, f"missing profile span {key}"
        assert profile[key] >= 0.0, f"negative span {key}"
    for key in ("build_facts", "ground", "solve", "shown_scan"):
        assert profile[key] > 0.0, f"expected positive {key}, got {profile}"
    assert profile["n_facts"] > 0
    assert profile["n_shown"] > 0

    plain = _checker()
    plain.check(fast)
    assert plain.last_profile == {}, "profiling must be off by default"
    print("  [PASS] Checker profile records breakdown only when enabled")


def test_fact_cache_parity_and_invalidation():
    """S36: split invariant+ego-delta facts are verdict-exact."""
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    map_data = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 120.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "lane_direction": {"l1": [1.0, 0.0]},
        "intersections": {"i1": {"x": 30.0, "y": 0.0, "radius": 3.0}},
    }
    lights = {
        "i1": {
            "color": "red",
            "times": list(range(6)),
            "x": 30.0,
            "y": 0.0,
            "radius": 3.0,
        }
    }
    weather = {
        "road_condition": {t: "wet" for t in range(6)},
        "wet_speed_factor": 80,
    }
    agent = np.array(
        [[25.0, 1.0 + 0.2 * t] for t in range(6)], dtype=np.float32
    )

    def canon(result):
        ok, violations = result[0], result[1]
        constraints = result[2] if len(result) > 2 else {}
        return (
            bool(ok),
            sorted(
                tuple(sorted((str(k), str(v)) for k, v in item.items()))
                for item in violations
            ),
            {
                key: sorted(str(value) for value in values)
                for key, values in constraints.items()
            },
        )

    legacy = _checker()
    cached = _checker(fact_cache_enabled=True)
    contexts = [
        {"map_data": map_data},
        {"map_data": map_data, "other_vehicles": [agent]},
        {"map_data": map_data, "traffic_lights": lights},
        {"map_data": map_data, "weather": weather},
    ]
    for kwargs in contexts:
        left = legacy.check(
            fast, include_constraints=True, include_internal=True, **kwargs
        )
        right = cached.check(
            fast, include_constraints=True, include_internal=True, **kwargs
        )
        assert canon(left) == canon(right), kwargs

    # In-place agent mutation must invalidate the cached context.
    agent[0, 1] = 6.0
    left = legacy.check(
        fast,
        include_constraints=True,
        include_internal=True,
        map_data=map_data,
        other_vehicles=[agent],
    )
    right = cached.check(
        fast,
        include_constraints=True,
        include_internal=True,
        map_data=map_data,
        other_vehicles=[agent],
    )
    assert canon(left) == canon(right)
    print("  [PASS] Fact-cache parity and invalidation")


if __name__ == "__main__":
    test_shape_validation()
    test_interstep_collision_opt_in()
    test_fixed_obstacle_swept_opt_in()
    test_malformed_agents_skipped()
    test_cull_radius()
    test_warnings_never_unsafe()
    test_light_time_keys()
    test_determinism()
    test_static_fact_cache_invalidates_on_content()
    test_explicit_times_honored()
    test_check_aliasing()
    test_approach_vs_leave()
    test_stopped_before_proximity()
    test_longitudinal_clearance_adjacency()
    test_conflict_aware_culling()
    test_no_duplicate_findings()
    test_lane_end_tolerance()
    test_context_subsetting_parity()
    test_checker_profile_records_breakdown()
    print("Checker edge tests passed!")
