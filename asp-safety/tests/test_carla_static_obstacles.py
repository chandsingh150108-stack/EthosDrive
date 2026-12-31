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
    ez=2.0,
):
    bb = _BoundingBox(x, y, z, ex, ey, ez, yaw)
    return _EnvObject(obj_id, name, label, bb)


def test_env_objects_convert_oriented_bbox_corners_to_ego_frame():
    # Ego translated 10 m x / 5 m world-y.  World-y is planner-right, so
    # the ego-frame y is flipped.  Box ahead-left with 90 deg yaw.
    ego_tf = _Transform(10.0, 5.0, 0.0, 0.0)
    pole = _env_pole(101, 16.0, 5.0, label="Motorcycle", ex=0.25, ey=0.5, yaw=0.0)
    turned = _env_pole(102, 16.0, 3.0, label="Motorcycle", ex=1.0, ey=0.2, yaw=90.0)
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
        _env_pole(4, 13.0, 0.0, label="Fences", name="SM_fence"),
        _env_pole(5, 14.0, 0.0, label="Walls", name="SM_Wall"),
    ]
    # Parked decor vehicles are off-lane on Town10HD_Opt and their rotated
    # AABBs falsely clip the driving lane; they are excluded now.
    parked = [
        _env_pole(3, 12.0, 0.0, label="Car", name="SM_Tesla_parked"),
        _env_pole(6, 15.0, 0.0, label="Truck", name="SM_Truck"),
        _env_pole(7, 16.0, 0.0, label="Bicycle", name="SM_RoadBike"),
    ]
    obstacles = build_static_obstacle_context(
        _FakeWorld(excluded + parked + included), _ego()
    )
    ids = {o["id"] for o in obstacles}
    assert ids == {f"obs_{i}" for i in (1, 2, 4, 5)}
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


# ---------------------------------------------------------------------------
# Stage 3 static probe-fix regressions (live CARLA Town10HD_Opt evidence)


def _env_streetlight_arm(
    obj_id,
    base_x,
    base_y,
    bbox_cx,
    bbox_cy,
    ext_x=1.92,
    ext_y=0.22,
    yaw=-90.0,
    cz=4.03,
    ez=3.88,
    label="Poles",
    name="BP_StreetLight_simple78_SM_2",
):
    """Streetlight mesh whose bbox includes the overhead arm.

    Live Town10HD_Opt: the pole shaft is at the object transform origin
    (ray-cast verified), while bounding_box is offset ~1.71 m along the
    arm and spans ground (z=0.15) to ~7.91 m.
    """
    bb = _BoundingBox(bbox_cx, bbox_cy, cz, ext_x, ext_y, ez, yaw)
    tf = _Transform(base_x, base_y, 0.15, 0.0)
    return _EnvObject(obj_id, name, label, bb, transform=tf)


def test_overhead_arms_and_floating_props_excluded():
    # Live false-positive geometry: overhead traffic-light arm crossing
    # the lane at z=[4.22, 6.73] (S1_5/S1_6/S3_5/S4_6/S5_6 holds) and
    # overhead streetlight luminaire at z=7.69 (S1_4 etc.).
    traffic_arm = _env_pole(
        201,
        10.0,
        0.0,
        label="Poles",
        name="BP_TrafficLightNew_T10_master_largeBIG_rsc13_Poles_9",
        ex=4.94,
        ey=0.70,
        ez=1.26,
        yaw=0.0,
        z=5.48,
    )
    luminaire = _env_pole(
        202,
        12.0,
        0.0,
        label="Poles",
        name="BP_StreetLight_simple68_SM_2",
        ex=0.21,
        ey=0.15,
        ez=0.05,
        z=7.69,
    )
    floating_fence = _env_pole(
        203, 14.0, 0.0, label="Fences", ex=1.0, ey=0.2, ez=1.0, z=10.0
    )
    grounded_fence = _env_pole(
        204, 16.0, 0.0, label="Fences", ex=1.0, ey=0.2, ez=1.0, z=1.0
    )
    # Low traffic-light base/shaft (z=[0.04, 0.88]) stays detected.
    base = _env_pole(
        205,
        8.0,
        0.0,
        label="Poles",
        name="BP_TrafficLightNew_T10_master_largeBIG_rsc13_Poles_9",
        ex=0.28,
        ey=0.28,
        ez=0.42,
        z=0.46,
    )
    obstacles = build_static_obstacle_context(
        _FakeWorld([traffic_arm, luminaire, floating_fence, grounded_fence, base]),
        _ego(),
    )
    assert {o["id"] for o in obstacles} == {"obs_204", "obs_205"}


def test_armlike_pole_is_shrunk_to_pole_base_footprint():
    # BP_StreetLight mesh: base (-31.14, 145.94), bbox centered at
    # (-31.14, 144.23) with extent 1.92x0.22 (arm reaches across the lane
    # when projected to 2D).  Base must become a compact ~0.5 m box and
    # must not span the lane at y=0.
    light = _env_streetlight_arm(
        301,
        base_x=-31.14,
        base_y=145.94,
        bbox_cx=-31.14,
        bbox_cy=144.23,
        yaw=-90.0,
    )
    ego = _Transform(-33.0, 144.2, 0.0, 0.0)  # eastbound road pose
    obstacles = build_static_obstacle_context(_FakeWorld([light]), ego)
    assert [o["id"] for o in obstacles] == ["obs_301"]
    box = obstacles[0]
    # Base is ~1.86 m ahead (east) and 1.74 m right (world +y -> ego -y).
    assert abs((box["x1"] + box["x2"]) / 2 - 1.86) < 0.05
    assert abs((box["y1"] + box["y2"]) / 2 - (-1.74)) < 0.05
    assert box["x2"] - box["x1"] <= 0.6
    assert box["y2"] - box["y1"] <= 0.6
    assert box["y2"] < -1.0, "old 3.84 m arm footprint would span the lane"

    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    lane_plan = np.array(
        [[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0], [12.0, 0.0], [15.0, 0.0]],
        dtype=np.float32,
    )
    ok_lane, v_lane = checker.check(lane_plan, map_data={"fixed_obstacles": obstacles})
    assert not any(x["rule"] == "fixed_obstacle_contact" for x in v_lane), v_lane

    # A path drifting into the pole base must still be flagged.
    hit_plan = np.array(
        [[0.0, 0.0], [1.0, -1.0], [2.0, -1.9], [3.0, -2.8], [4.0, -3.7], [5.0, -4.6]],
        dtype=np.float32,
    )
    ok_hit, v_hit = checker.check(hit_plan, map_data={"fixed_obstacles": obstacles})
    assert not ok_hit
    assert any(x["rule"] == "fixed_obstacle_contact" for x in v_hit), v_hit


def test_prefix_s1_and_s3_pole_poses_still_return_pole_obstacles():
    # Pre-fix neural-pilot collision geometry (live probe):
    # S1 base (-31.14, 145.94) / pose (-33.0, 144.2) eastbound.
    # S3 base (114.40, 40.92) / pose (112.1, 42.2) southbound.
    from carla_context import world_point_to_ego

    s1_light = _env_streetlight_arm(
        401,
        base_x=-31.14,
        base_y=145.94,
        bbox_cx=-31.14,
        bbox_cy=144.23,
        yaw=-90.0,
    )
    s1_ego = _Transform(-33.0, 144.2, 0.0, 0.0)
    obs1 = build_static_obstacle_context(_FakeWorld([s1_light]), s1_ego)
    assert "obs_401" in {o["id"] for o in obs1}
    anchor_ego = world_point_to_ego(
        np.array([-31.14, 145.94, 0.0]), s1_ego.get_matrix()
    )
    b1 = next(o for o in obs1 if o["id"] == "obs_401")
    assert abs((b1["x1"] + b1["x2"]) / 2 - anchor_ego[0]) < 0.05
    assert abs((b1["y1"] + b1["y2"]) / 2 - anchor_ego[1]) < 0.05

    s3_light = _env_streetlight_arm(
        402,
        base_x=114.40,
        base_y=40.92,
        bbox_cx=112.69,
        bbox_cy=40.92,
        yaw=-180.0,
        name="BP_StreetLight_simple55_SM_3",
    )
    s3_ego = _Transform(112.1, 42.2, 0.0, -90.0)
    obs3 = build_static_obstacle_context(_FakeWorld([s3_light]), s3_ego)
    assert "obs_402" in {o["id"] for o in obs3}
    anchor3 = world_point_to_ego(
        np.array([114.40, 40.92, 0.0]), s3_ego.get_matrix()
    )
    b3 = next(o for o in obs3 if o["id"] == "obs_402")
    assert abs((b3["x1"] + b3["x2"]) / 2 - anchor3[0]) < 0.05
    assert abs((b3["y1"] + b3["y2"]) / 2 - anchor3[1]) < 0.05

    # A true on-path pole (base directly ahead) remains a checker hazard.
    on_path = _env_streetlight_arm(
        403,
        base_x=12.0,
        base_y=0.0,
        bbox_cx=12.0,
        bbox_cy=1.71,
        yaw=90.0,
    )
    obs_on = build_static_obstacle_context(_FakeWorld([on_path]), _ego())
    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    plan = np.array(
        [[0.0, 0.0], [4.0, 0.0], [8.0, 0.0], [12.0, 0.0], [16.0, 0.0], [20.0, 0.0]],
        dtype=np.float32,
    )
    ok, violations = checker.check(plan, map_data={"fixed_obstacles": obs_on})
    assert not ok
    assert any(v["rule"] == "fixed_obstacle_contact" for v in violations), violations


def test_parked_decor_vehicles_excluded_but_motorcycle_detected():
    # Parked Car/Truck/Bicycle off-lane props (S1_4/S3_4/S4_4 AABB clip).
    car = _env_pole(
        501,
        15.0,
        -1.4,
        label="Car",
        name="SM_MercedesCCC_Parked_14_SM_0",
        ex=2.34,
        ey=1.00,
        yaw=-70.0,
        z=0.73,
    )
    truck = _env_pole(
        502, 18.0, -2.0, label="Truck", name="SM_Truck", ex=3.67, ey=1.16, yaw=0.0
    )
    bike = _env_pole(
        503, 20.0, -2.0, label="Bicycle", name="SM_RoadBike", ex=0.82, ey=0.19, yaw=0.0
    )
    moto = _env_pole(
        504,
        10.0,
        0.0,
        label="Motorcycle",
        name="SM_Yamaha_2585_SM_0",
        ex=1.10,
        ey=0.43,
        yaw=10.0,
        z=0.77,
    )
    obstacles = build_static_obstacle_context(
        _FakeWorld([car, truck, bike, moto]), _ego()
    )
    assert [o["id"] for o in obstacles] == ["obs_504"]

    checker = TrajectoryChecker(_RULES_DIR, interstep_check=True)
    plan = np.array(
        [[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0], [12.0, 0.0], [15.0, 0.0]],
        dtype=np.float32,
    )
    ok, violations = checker.check(plan, map_data={"fixed_obstacles": obstacles})
    assert not ok
    assert any(v["rule"] == "fixed_obstacle_contact" for v in violations), violations


def test_live_s1_parked_car_aabb_clip_no_longer_holds_lane_plan():
    # Exact S1_4 first-fail geometry: ego (95.6,127.3) yaw -46, lane plan
    # follows a left curve; the rotated Mercedes parked ~3.0 m off the
    # lane centre produced an ego AABB y<=2.89 that clipped the lane at
    # x~17 (lane y~3.4) once inflated by the 0.9 m ego footprint.
    car = _env_pole(
        601,
        108.50,
        112.20,
        label="Car",
        name="SM_MercedesCCC_Parked_14_SM_0",
        ex=2.34,
        ey=1.00,
        yaw=-70.0,
        z=0.73,
    )
    ego = _Transform(95.6, 127.3, 0.0, -46.0)
    obstacles = build_static_obstacle_context(_FakeWorld([car]), ego)
    assert obstacles == []
    # Direct check of the raw AABB geometry (pre-filter) confirms the old
    # box reached the curved lane within checker footprint margin.
    from carla_context import _box_corners_world, _corners_to_ego_aabb

    raw_bb = car.bounding_box
    raw_aabb = _corners_to_ego_aabb(
        _box_corners_world(
            (raw_bb.location.x, raw_bb.location.y, raw_bb.location.z),
            raw_bb.rotation.yaw,
            raw_bb.extent.x,
            raw_bb.extent.y,
        ),
        ego.get_matrix(),
    )
    assert raw_aabb is not None
    assert raw_aabb[3] > 2.5, raw_aabb
