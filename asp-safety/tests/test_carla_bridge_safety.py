"""Offline safety tests for the CARLA bridge (no CARLA server/GPU).

These tests exercise the pure helpers extracted from
``experiments/carla_bridge.py`` plus the controller integration with a
fake ego/carla control object. Importing the bridge only needs a stub
``carla`` module when the CARLA Python bindings are absent.
"""

import math
import sys
import types
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
SRC = ROOT / "src"
for _p in (str(SRC), str(EXPERIMENTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # CARLA bindings are optional for these offline tests.
    import carla  # noqa: F401
except ImportError:
    sys.modules["carla"] = types.ModuleType("carla")

import carla_bridge  # noqa: E402
from carla_bridge import (  # noqa: E402
    BridgeConfig,
    CarlaBridge,
    _clear_collision_state,
    _plan_path_target,
    _snapshot_actor_ids,
    _sweep_world_actors,
    _update_hold_state,
)


class _DummyChecker:
    """Minimal checker-like object accepted by the corrector constructors."""

    def check(self, *args, **kwargs):
        return True, []

    def get_safe_trajectory(self, *args, **kwargs):
        return None


class _FakeActor:
    def __init__(self, actor_id, type_id, world=None, destroy_error=False):
        self.id = actor_id
        self.type_id = type_id
        self.world = world
        self.alive = True
        self.destroy_error = destroy_error

    def destroy(self):
        if self.destroy_error:
            raise RuntimeError("destroy failed")
        self.alive = False
        if self.world is not None:
            self.world.destroyed.append(self.id)


class _FakeWorld:
    def __init__(self, actors):
        self.actors = list(actors)
        self.destroyed = []
        for a in self.actors:
            a.world = self

    def get_actors(self):
        return list(self.actors)


class _FakeVehicleControl:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeEgo:
    def __init__(self, x=0.0, y=0.0, yaw=0.0, speed=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.speed = speed
        self.last_control = None

    def get_location(self):
        return types.SimpleNamespace(x=self.x, y=self.y, z=0.0)

    def get_transform(self):
        fwd = types.SimpleNamespace(
            x=math.cos(self.yaw), y=math.sin(self.yaw), z=0.0
        )
        return types.SimpleNamespace(get_forward_vector=lambda: fwd)

    def get_velocity(self):
        return types.SimpleNamespace(
            x=self.speed * math.cos(self.yaw),
            y=self.speed * math.sin(self.yaw),
            z=0.0,
        )

    def apply_control(self, control):
        self.last_control = control


def _make_bridge():
    return CarlaBridge(BridgeConfig(device="cpu"))


def test_corrector_construction_uses_matching_params_and_no_frenet():
    bridge = _make_bridge()
    bridge.checker = _DummyChecker()
    correctors = bridge._build_correctors()

    heuristic = correctors["heuristic"]
    qp = correctors["qp"]
    assert heuristic.params["lateral_shift_m"] == -2.0
    assert heuristic.params["lateral_clearance_hold_enabled"] is True
    assert heuristic.on_failure == "brake"

    assert qp.heuristic_params == {
        "lateral_shift_m": -2.0,
        "lateral_clearance_hold_enabled": True,
    }
    assert qp.lateral_clearance_hold_enabled is True
    assert qp.frenet_repair_enabled is False
    assert qp.on_failure == "brake"
    assert {"stl", "smt", "micp"}.issubset(correctors)


def test_corrector_construction_policy_enabled_by_bridge_flag():
    """Bridge enables the hold policy for both correctors; flag can disable."""
    bridge = _make_bridge()
    assert bridge.cfg.lateral_clearance_hold_enabled is True
    bridge.checker = _DummyChecker()
    correctors = bridge._build_correctors()
    assert correctors["heuristic"].params["lateral_clearance_hold_enabled"] is True
    assert correctors["qp"].lateral_clearance_hold_enabled is True
    assert (
        correctors["qp"].heuristic_params["lateral_clearance_hold_enabled"]
        is True
    )

    disabled = CarlaBridge(
        BridgeConfig(device="cpu", lateral_clearance_hold_enabled=False)
    )
    disabled.checker = _DummyChecker()
    off = disabled._build_correctors()
    assert off["heuristic"].params["lateral_clearance_hold_enabled"] is False
    assert off["qp"].lateral_clearance_hold_enabled is False
    assert off["qp"].heuristic_params["lateral_clearance_hold_enabled"] is False


def test_snapshot_and_sweep_preserves_map_props_lights_spectator():
    actors = [
        _FakeActor(5, "static.prop.building"),  # preexisting map prop
        _FakeActor(2, "traffic.traffic_light"),  # preexisting light
        _FakeActor(99, "spectator"),  # spectator
        _FakeActor(17, "vehicle.tesla.model3"),  # preexisting leaked car
        _FakeActor(18, "sensor.camera.rgb"),  # preexisting leaked sensor
        _FakeActor(4, "walker.pedestrian.0001"),  # preexisting leaked walker
    ]
    world = _FakeWorld(actors)
    preexisting = _snapshot_actor_ids(world)
    assert preexisting == {5, 2, 99, 17, 18, 4}

    destroyed = _sweep_world_actors(world, preexisting)
    by_id = {a.id: a for a in actors}
    assert by_id[5].alive  # map prop preserved
    assert by_id[2].alive  # traffic light preserved
    assert by_id[99].alive  # spectator preserved
    assert not by_id[17].alive  # leaked vehicle < 1000 swept
    assert not by_id[18].alive  # leaked sensor < 1000 swept
    assert not by_id[4].alive  # leaked walker < 1000 swept
    assert destroyed == 3
    assert sorted(world.destroyed) == [4, 17, 18]


def test_sweep_destroys_non_preexisting_and_ignores_destroy_errors():
    actors = [
        _FakeActor(5, "static.prop.sign"),
        _FakeActor(31, "vehicle.tesla.model3"),  # spawned after snapshot
        _FakeActor(32, "vehicle.tesla.model3", destroy_error=True),
    ]
    world = _FakeWorld(actors)
    destroyed = _sweep_world_actors(world, {5})
    by_id = {a.id: a for a in actors}
    assert by_id[5].alive
    assert not by_id[31].alive
    assert by_id[32].alive  # destroy raised; error swallowed
    assert destroyed == 1


def test_clear_collision_state_drains_queue_and_seen():
    q = deque(["setup-contact"])
    seen = {7, 8}
    _clear_collision_state(q, seen)
    assert len(q) == 0
    assert seen == set()


def test_update_hold_state_resets_progress_anchor_on_release():
    # Hold continues: hold_ticks increments, anchor unchanged.
    ticks, anchor = _update_hold_state(2, (1.0, 2.0), 0.0)
    assert ticks == 3 and anchor == (1.0, 2.0)
    # Boundary threshold still counts as hold (unchanged behavior).
    ticks, anchor = _update_hold_state(0, (1.0, 2.0), 1.0)
    assert ticks == 1 and anchor == (1.0, 2.0)
    # Release after a hold: counter clears and progress anchor resets.
    ticks, anchor = _update_hold_state(5, (1.0, 2.0), 3.5)
    assert ticks == 0 and anchor is None
    # Normal motion without a preceding hold keeps its progress anchor.
    ticks, anchor = _update_hold_state(0, (1.0, 2.0), 3.5)
    assert ticks == 0 and anchor == (1.0, 2.0)


def test_plan_path_target_rejects_degenerate_and_tail_held_paths():
    assert _plan_path_target([], [0.0, 0.0], 2.0) is None
    assert _plan_path_target([[0.0, 0.0]], [0.0, 0.0], 2.0) is None
    # Zero arc length (car has moved past the stale single-point path).
    zero = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    assert _plan_path_target(zero, [5.0, 0.0], 2.0) is None
    # Tail-held plan: final segment is zero length.
    held = [[0.0, 0.0], [7.0, 0.0], [14.0, 0.0], [14.0, 0.0]]
    assert _plan_path_target(held, [12.0, 0.0], 2.0) is None


def test_plan_path_target_normal_lookahead_and_extrapolation():
    path = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    target = _plan_path_target(path, [0.0, 0.0], 2.0)
    assert target is not None
    assert np.allclose(target, [2.0, 0.0])

    far = _plan_path_target(path, [0.0, 0.0], 5.0)
    assert far is not None
    assert np.allclose(far, [5.0, 0.0])


def test_control_tick_degenerate_path_steers_zero_and_brakes(monkeypatch):
    monkeypatch.setattr(
        carla_bridge.carla,
        "VehicleControl",
        _FakeVehicleControl,
        raising=False,
    )
    bridge = _make_bridge()
    ego = _FakeEgo(x=12.0, y=0.0, yaw=0.0, speed=1.0)
    bridge.ego = ego
    bridge.last_v_target = 0.0
    bridge.last_plan_world = [[11.0, 0.0], [11.0, 0.0], [11.0, 0.0]]
    bridge.hold_ticks = 0
    bridge.prev_world_pos = np.array([12.0, 0.0])

    bridge._control_tick()
    assert ego.last_control.steer == 0.0
    assert ego.last_control.brake == 1.0
    assert ego.last_control.throttle == 0.0
    assert bridge.hold_ticks == 1

    # Tail-held path ending at a stale anchor behind the car also holds
    # steering neutral instead of turning toward it.
    ego.x = 21.0
    bridge.last_plan_world = [
        [11.0, 0.0],
        [16.0, 0.0],
        [22.0, 0.0],
        [22.0, 0.0],
    ]
    bridge.prev_world_pos = np.array([21.0, 0.0])
    bridge._control_tick()
    assert ego.last_control.steer == 0.0
    assert ego.last_control.brake == 1.0
    assert bridge.hold_ticks == 2


def test_control_tick_hold_release_resets_progress_anchor(monkeypatch):
    monkeypatch.setattr(
        carla_bridge.carla,
        "VehicleControl",
        _FakeVehicleControl,
        raising=False,
    )
    bridge = _make_bridge()
    ego = _FakeEgo(x=0.0, y=0.0, yaw=0.0, speed=2.0)
    bridge.ego = ego
    bridge.last_v_target = 5.0
    bridge.last_plan_world = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [6.0, 0.0]]
    bridge.hold_ticks = 7
    bridge.last_progress_pos = (0.0, 0.0)
    bridge.prev_world_pos = np.array([0.0, 0.0])

    bridge._control_tick()
    assert bridge.hold_ticks == 0
    assert bridge.last_progress_pos is None
    # Straight forward path: neutral steering, no braking.
    assert ego.last_control.steer == 0.0
    assert ego.last_control.brake == 0.0


def test_control_tick_non_degenerate_curved_path_still_steers(monkeypatch):
    monkeypatch.setattr(
        carla_bridge.carla,
        "VehicleControl",
        _FakeVehicleControl,
        raising=False,
    )
    bridge = _make_bridge()
    ego = _FakeEgo(x=0.0, y=0.0, yaw=0.0, speed=2.0)
    bridge.ego = ego
    bridge.last_v_target = 5.0
    bridge.last_plan_world = [[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]]
    bridge.hold_ticks = 0
    bridge.prev_world_pos = np.array([0.0, 0.0])

    bridge._control_tick()
    assert bridge.hold_ticks == 0
    assert abs(ego.last_control.steer) > 0.0
