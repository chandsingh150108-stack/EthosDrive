"""CARLA static-obstacle context tests (CPU-only, fake CARLA worlds).

Covers the live-probe-derived allowlist, oriented bbox -> planner-ego
conversion, environment-object primary / static-actor fallback, corridor
culling, deterministic ordering/cap, ASP-safe unique ids, checker
fixed_obstacles consumption, swept between-sample detection, offset
safety, and corrector hold/fallback.
"""

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).parent.parent
for _p in (str(_ROOT / "src"), str(_ROOT / "experiments")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from carla_context import build_static_obstacle_context  # noqa: E402
from checker import TrajectoryChecker  # noqa: E402
from corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402

_RULES_DIR = str(_ROOT / "rules")
_ASP_ID = re.compile(r"^[a-z][a-z0-9_]*$")


class _Location:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Vector:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Rotation:
    def __init__(self, yaw=0.0):
        self.yaw = yaw


class _Transform:
    def __init__(self, x=0.0, y=0.0, z=0.0, yaw=0.0):
        self.location = _Location(x, y, z)
        self.rotation = _Rotation(yaw)

    def get_matrix(self):
        th = math.radians(self.rotation.yaw)
        c, s = math.cos(th), math.sin(th)
        m = np.eye(4)
        m[0, 0], m[0, 1] = c, -s
        m[1, 0], m[1, 1] = s, c
        m[0, 3] = self.location.x
        m[1, 3] = self.location.y
        m[2, 3] = self.location.z
        return m


class _BoundingBox:
    def __init__(self, cx, cy, cz, ex, ey, ez=1.0, yaw=0.0):
        self.location = _Location(cx, cy, cz)
        self.extent = _Vector(ex, ey, ez)
        self.rotation = _Rotation(yaw)


class _EnvObject:
    def __init__(self, obj_id, name, label, bb, transform=None):
        self.id = obj_id
        self.name = name
        self.type = label
        self.bounding_box = bb
        self.transform = transform or _Transform(
            bb.location.x, bb.location.y, bb.location.z
        )


class _Actor:
    def __init__(self, actor_id, type_id, transform, bb):
        self.id = actor_id
        self.type_id = type_id
        self._transform = transform
        self.bounding_box = bb

    def get_transform(self):
        return self._transform


class _FakeWorld:
    def __init__(self, env_objects=None, actors=None, env_raises=False):
        self._env_objects = list(env_objects or [])
        self._actors = list(actors or [])
        self._env_raises = env_raises
        self.env_calls = 0

    def get_environment_objects(self, object_type=None):
        self.env_calls += 1
        if self._env_raises:
            raise RuntimeError("environment objects unavailable")
        return list(self._env_objects)

    def get_actors(self):
        return list(self._actors)


def _ego(zero=True):
    return _Transform(0.0, 0.0, 0.0, 0.0)


def _env_pole(
    obj_id,
    x,
    y,
    label="Poles",
    name="pole",
    ex=0.25,
    ey=0.25,
    yaw=0.0,
    z=1.0,
):
    bb = _BoundingBox(x, y, z, ex, ey, 2.0, yaw)
    return _EnvObject(obj_id, name, label, bb)


def test_env_objects_convert_oriented_bbox_corners_to_ego_frame():
    # Ego translated 10 m x / 5 m world-y.  World-y is planner-right, so
    # the ego-frame y is flipped.  Box ahead-left with 90 deg yaw.
    ego_tf = _Transform(10.0, 5.0, 0.0, 0.0)
    pole = _env_pole(101, 16.0, 5.0, ex=0.25, ey=0.5, yaw=0.0)
    turned = _env_pole(102, 16.0, 3.0, ex=1.0, ey=0.2, yaw=90.0)
    obstacles = build_static_obstacle_context(
        _FakeWorld([pole, turned]), ego_tf
    )
    by_id = {o["id"]: o for o in obstacles}
    assert len(by_id) == 2
    p = by_id["obs_101"]
    assert abs(p["x1"] - 5.75) < 1e-6
    assert abs(p["x2"] - 6.25) < 1e-6
    assert abs(p["y1"] - (-0.5)) < 1e-6
    assert abs(p["y2"] - 0.5) < 1e-6

    # center world (16, 3) -> vehicle (6, -2) -> ego (6, +2)
    t = by_id["obs_102"]
    assert abs(t["x1"] - 5.8) < 1e-6
    assert abs(t["x2"] - 6.2) < 1e-6
    assert abs(t["y1"] - 1.0) < 1e-6
    assert abs(t["y2"] - 3.0) < 1e-6


def test_allowlist_excludes_road_ground_sidewalk_terrain_vegetation_buildings():
    labels = [
        "Roads",
        "RoadLines",
        "Ground",
        "Sidewalks",
        "Terrain",
        "Vegetation",
        "Buildings",
        "Water",
        "RailTrack",
        "TrafficSigns",
        "TrafficLight",
        "Static",
        "Dynamic",
        "Other",
        "NONE",
        "Sky",
    ]
    excluded = [
        _env_pole(1000 + i, 8.0 + 0.1 * i, 0.0, label=label, name=f"x_{label}")
        for i, label in enumerate(labels)
    ]
    included = [
        _env_pole(1, 10.0, 0.0, label="Poles", name="streetlight"),
        _env_pole(2, 11.0, 0.0, label="Motorcycle", name="SM_Harley"),
        _env_pole(3, 12.0, 0.0, label="Car", name="SM_Tesla_parked"),
        _env_pole(4, 13.0, 0.0, label="Fences", name="SM_fence"),
        _env_pole(5, 14.0, 0.0, label="Walls", name="SM_Wall"),
    ]
    obstacles = build_static_obstacle_context(
        _FakeWorld(excluded + included), _ego()
    )
    ids = {o["id"] for o in obstacles}
    assert ids == {f"obs_{i}" for i in (1, 2, 3, 4, 5)}
    assert "obs_1000" not in ids  # Roads label excluded
    assert "obs_1002" not in ids  # Ground label excluded


def test_fallback_to_static_actors_with_actor_local_bbox():
    # No environment objects: fall back to static.* actors.  Actor
    # bounding_box is actor-local and must receive the actor transform.
    actor = _Actor(
        actor_id=7,
        type_id="static.prop.pole",
        transform=_Transform(10.0, 0.0, 0.0, 0.0),
        bb=_BoundingBox(2.0, 0.0, 0.5, 0.3, 0.4, 1.0, 0.0),
    )
    rotated = _Actor(
        actor_id=8,
        type_id="static.prop.motorcycle",
        transform=_Transform(10.0, 0.0, 0.0, 90.0),
        bb=_BoundingBox(2.0, 0.0, 0.5, 0.3, 0.4, 1.0, 0.0),
    )
    vehicle = _Actor(
        actor_id=9,
        type_id="vehicle.tesla.model3",
        transform=_Transform(5.0, 0.0, 0.0, 0.0),
        bb=_BoundingBox(0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0),
    )
    world = _FakeWorld(env_objects=[], actors=[actor, rotated, vehicle])
    obstacles = build_static_obstacle_context(world, _ego())
    by_id = {o["id"]: o for o in obstacles}
    assert set(by_id) == {"obs_7", "obs_8"}
    a = by_id["obs_7"]
    assert abs(a["x1"] - 11.7) < 1e-6 and abs(a["x2"] - 12.3) < 1e-6
    assert abs(a["y1"] - (-0.4)) < 1e-6 and abs(a["y2"] - 0.4) < 1e-6

    # yaw 90: local (2,0) -> world (10, 2) -> ego (10, -2)
    r = by_id["obs_8"]
    assert abs(r["x1"] - 9.6) < 1e-6 and abs(r["x2"] - 10.4) < 1e-6
    assert abs(r["y1"] - (-2.3)) < 1e-6 and abs(r["y2"] - (-1.7)) < 1e-6


def test_fallback_when_environment_objects_raise():
    actor = _Actor(
        actor_id=11,
        type_id="static.prop.sign",
        transform=_Transform(4.0, 0.0, 0.0, 0.0),
        bb=_BoundingBox(0.0, 0.0, 0.0, 0.2, 0.2, 1.0, 0.0),
    )
    west = _FakeWorld(actors=[actor], env_raises=True)
    obstacles = build_static_obstacle_context(west, _ego())
    assert [o["id"] for o in obstacles] == ["obs_11"]


def test_corridor_cull_deterministic_sort_cap_and_unique_ids():
    objs = [
        _env_pole(1, 10.0, 0.0),
        _env_pole(2, 5.0, 0.0),
        _env_pole(3, 100.0, 0.0),  # beyond forward corridor
        _env_pole(4, -40.0, 0.0),  # behind corridor
        _env_pole(5, 10.0, 30.0),  # beyond lateral corridor
        _env_pole(6, 15.0, 0.0),
    ]
    world = _FakeWorld(objs)
    all_obs = build_static_obstacle_context(world, _ego())
    assert [o["id"] for o in all_obs] == [
        "obs_2",
        "obs_1",
        "obs_6",
    ], "expected distance order, culled far/behind/lateral"
    again = build_static_obstacle_context(world, _ego())
    assert again == all_obs

    capped = build_static_obstacle_context(world, _ego(), max_obstacles=2)
    assert [o["id"] for o in capped] == ["obs_2", "obs_1"]

    # Duplicate / unsafe raw ids must yield ASP-safe unique ids.
    dup = [
        _env_pole("A-B", 6.0, 0.0, name="a"),
        _env_pole("A-B", 7.0, 0.0, name="b"),
        _env_pole(None, 8.0, 0.0, name="c"),
    ]
    out = build_static_obstacle_context(_FakeWorld(dup), _ego())
    ids = [o["id"] for o in out]
    assert len(ids) == 3 and len(set(ids)) == 3
    for oid in ids:
        assert _ASP_ID.fullmatch(oid), oid
    assert ids[0] == "obs_a_x2d_b"
    assert ids[1] == "obs_a_x2d_b_2"


def test_empty_or_missing_static_props_returns_empty():
    assert build_static_obstacle_context(_FakeWorld([]), _ego()) == []
    assert build_static_obstacle_context(_FakeWorld([], []), _ego()) == []
    # Degenerate boxes and unknown labels are skipped.
    bad = [
        _env_pole(1, 8.0, 0.0, ex=0.0, ey=0.0),
        _env_pole(2, 9.0, 0.0, label="Roads"),
    ]
    assert build_static_obstacle_context(_FakeWorld(bad), _ego()) == []


def test_builder_output_feeds_checker_fixed_obstacle_contract():
    # A pole ahead in planner-ego frame becomes the existing map_data
    # fixed_obstacles schema consumed by R11.3 (metres).
    world = _FakeWorld([_env_pole(42, 12.0, 0.0, ex=0.3, ey=0.3)])
    obstacles = build_static_obstacle_context(world, _ego())
    assert obstacles == [
        {
            "id": "obs_42",
            "x1": obstacles[0]["x1"],
            "y1": obstacles[0]["y1"],
            "x2": obstacles[0]["x2"],
            "y2": obstacles[0]["y2"],
        }
    ]
    checker = TrajectoryChecker(_RULES_DIR)
    ego = np.array(
        [[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0], [12.0, 0.0], [15.0, 0.0]],
        dtype=np.float32,
    )
    ok, violations = checker.check(ego, map_data={"fixed_obstacles": obstacles})
    assert not ok
    assert any(v["rule"] == "fixed_obstacle_contact" for v in violations)


def test_checker_swept_fixed_obstacle_between_grid_samples():
    # 10 m/s straight path; pole sits at x=5 between T=0 and T=1.
    ego = np.array(
        [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]],
        dtype=np.float32,
    )
    map_data = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 4.9, "y1": -0.2, "x2": 5.1, "y2": 0.2}
        ]
    }
    off = TrajectoryChecker(_RULES_DIR, interstep_check=False)
    ok_off, v_off = off.check(ego, map_data=map_data)
    assert ok_off, f"grid samples miss the pole; raw opt-in off: {v_off}"

    on = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    ok_on, v_on = on.check(ego, map_data=map_data)
    assert not ok_on
    swept = [
        v
        for v in v_on
        if v.get("rule") == "fixed_obstacle_contact"
        and v.get("source") == "swept"
    ]
    assert swept, v_on
    assert swept[0]["time"] == 0, "swept finding must use earlier grid time"

    # Pole between T=1 and T=2 -> earlier grid time 1.
    ego2 = ego.copy()
    map2 = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 14.9, "y1": -0.2, "x2": 15.1, "y2": 0.2}
        ]
    }
    ok2, v2 = on.check(ego2, map_data=map2)
    assert not ok2
    times = [
        v["time"]
        for v in v2
        if v.get("rule") == "fixed_obstacle_contact"
        and v.get("source") == "swept"
    ]
    assert times and min(times) == 1, v2


def test_checker_fixed_obstacle_direct_and_offset_path_safe():
    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    ego = np.array(
        [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0]],
        dtype=np.float32,
    )
    direct_map = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 9.8, "y1": -0.3, "x2": 10.2, "y2": 0.3}
        ]
    }
    ok, v = checker.check(ego, map_data=direct_map)
    assert not ok
    assert any(
        x["rule"] == "fixed_obstacle_contact" and x.get("source") != "swept"
        for x in v
    ), v

    offset_map = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 9.8, "y1": 4.0, "x2": 10.2, "y2": 4.5}
        ]
    }
    ok2, v2 = checker.check(ego, map_data=offset_map)
    assert not any(x["rule"] == "fixed_obstacle_contact" for x in v2), v2


def test_checker_no_fixed_obstacles_behavior_unchanged():
    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    ego = np.array(
        [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0]],
        dtype=np.float32,
    )
    ok, v = checker.check(ego, map_data={"lanes": {}})
    assert not any(x["rule"] == "fixed_obstacle_contact" for x in v)


def test_corrector_holds_before_swept_pole():
    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    plan = np.array(
        [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]],
        dtype=np.float32,
    )
    # Pole at x=25 sits between T=2 (20 m) and T=3 (30 m).
    map_data = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 24.9, "y1": -0.2, "x2": 25.1, "y2": 0.2}
        ]
    }
    corrector = TrajectoryCorrector(checker, on_failure="brake")
    corrected, applied = corrector.correct(plan, map_data=map_data)
    ok, violations = checker.check(corrected, map_data=map_data)
    assert ok, f"corrected plan still unsafe: {violations}"
    assert any(
        c.get("rule") == "fixed_obstacle_contact"
        and c.get("correction_type") == "hold_position"
        for c in applied
    ), applied
    # Held before the obstacle: no corrected point reaches the pole.
    assert float(np.max(corrected[:, 0])) < 24.0
    assert np.allclose(corrected[-1], corrected[-2])


def test_corrector_qp_falls_back_and_holds_for_fixed_obstacle():
    # R11.3 emits no QP constraint; the QP corrector must fall back to
    # the heuristic/brake path and return a checker-clean hold.
    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    plan = np.array(
        [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0], [50.0, 0.0]],
        dtype=np.float32,
    )
    map_data = {
        "fixed_obstacles": [
            {"id": "pole", "x1": 24.9, "y1": -0.2, "x2": 25.1, "y2": 0.2}
        ]
    }
    corrector = CorrectorQP(checker, on_failure="brake")
    corrected, applied = corrector.correct(plan, map_data=map_data)
    ok, violations = checker.check(corrected, map_data=map_data)
    assert ok, f"QP fallback plan still unsafe: {violations}"
    kinds = [c.get("correction_type", "") for c in applied]
    assert any(
        "fallback" in k or k in ("hold_position", "emergency_hold_uncorrectable")
        for k in kinds
    ), kinds
    assert float(np.max(corrected[:, 0])) < 24.0
