"""CARLA map-context lane id encoding regression tests (CPU-only).

Negative CARLA lane ids used to produce identifiers like
``carla_r5_l-1``. The checker emits lane ids unquoted into ASP, so
Clingo silently dropped every affected map fact and lane-member fact.
These tests exercise the encoding boundary with fake CARLA objects and
verify Clingo/checker behavior without a live CARLA server.
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import clingo
import numpy as np

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "experiments"))

from carla_context import (  # noqa: E402
    build_map_context,
    encode_carla_lane_id,
)
from checker import TrajectoryChecker  # noqa: E402

_ASP_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_RULES_DIR = str(_ROOT / "rules")


class _Location:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


class _Transform:
    def get_matrix(self):
        return np.eye(4)


class _Waypoint:
    def __init__(self, road_id, lane_id, x, y, width=3.5):
        self.road_id = road_id
        self.lane_id = lane_id
        self.lane_width = width
        self.transform = SimpleNamespace(location=_Location(x, y))
        self._next = []
        self._previous = []

    def next(self, dist):
        del dist
        return self._next

    def previous(self, dist):
        del dist
        return self._previous


class _Map:
    def __init__(self, waypoint):
        self._waypoint = waypoint

    def get_waypoint(self, location, project_to_road=True, lane_type=1):
        del location, project_to_road, lane_type
        return self._waypoint


def _waypoint_chain(road_id, lane_id):
    """Straight +x lane chain: 0, 3, 6, 9 m."""
    points = [(0.0, 0.0), (3.0, 0.0), (6.0, 0.0), (9.0, 0.0)]
    wps = [_Waypoint(road_id, lane_id, x, y) for x, y in points]
    for i in range(len(wps) - 1):
        wps[i]._next = [wps[i + 1]]
    for i in range(1, len(wps)):
        wps[i]._previous = [wps[i - 1]]
    return wps[0]


def _map_context(road_id, lane_id):
    return build_map_context(
        _Map(_waypoint_chain(road_id, lane_id)),
        _Location(0.0, 0.0),
        ego_transform=_Transform(),
    )


def _assert_asp_safe(lane_id):
    assert _ASP_ID.fullmatch(lane_id), f"not an ASP-safe identifier: {lane_id!r}"
    assert "-" not in lane_id


def test_encode_carla_lane_id_is_safe_unique_and_deterministic():
    assert encode_carla_lane_id(5, 1) == "carla_r5_l1"
    neg1 = encode_carla_lane_id(5, -1)
    assert encode_carla_lane_id(5, -1) == neg1
    _assert_asp_safe(neg1)
    assert neg1 != encode_carla_lane_id(5, 1)

    pairs = [
        (5, -1),
        (5, 1),
        (5, -2),
        (5, 2),
        (5, 0),
        (6, -1),
        (-5, -1),
    ]
    encoded = [encode_carla_lane_id(r, l) for r, l in pairs]
    for lane_id in encoded:
        _assert_asp_safe(lane_id)
    assert len(set(encoded)) == len(pairs)


def test_encode_carla_lane_id_escapes_unsafe_characters_injectively():
    unsafe_a = encode_carla_lane_id(1, "a-b")
    unsafe_b = encode_carla_lane_id(1, "a_x2d_b")
    unsafe_c = encode_carla_lane_id(1, "a_b")
    for lane_id in (unsafe_a, unsafe_b, unsafe_c):
        _assert_asp_safe(lane_id)
    assert len({unsafe_a, unsafe_b, unsafe_c}) == 3


def test_build_map_context_negative_lane_id_shares_one_safe_key():
    mapd = _map_context(5, -1)
    expected = encode_carla_lane_id(5, -1)
    _assert_asp_safe(expected)
    assert expected not in ("", "carla_r5_l-1")

    for section in ("lanes", "lane_width", "road_type", "lane_direction"):
        assert set(mapd[section]) == {expected}

    assert len(mapd["lanes"][expected]) == 3
    assert mapd["lane_width"][expected] == 3.5
    assert mapd["road_type"][expected] == "urban"
    assert mapd["lane_direction"][expected] == [1.0, 0.0]


def test_build_map_context_distinct_original_ids_get_distinct_keys():
    pairs = [(5, -1), (5, 1), (5, -2), (5, 2), (6, -1), (5, 0)]
    keys = []
    for road_id, lane_id in pairs:
        mapd = _map_context(road_id, lane_id)
        assert len(mapd["lanes"]) == 1
        key = next(iter(mapd["lanes"]))
        _assert_asp_safe(key)
        for section in ("lane_width", "road_type", "lane_direction"):
            assert set(mapd[section]) == {key}
        keys.append(key)
    assert len(set(keys)) == len(pairs)


def test_clingo_retains_encoded_lane_facts_and_drops_raw_hyphen():
    raw = "carla_r5_l-1"
    encoded = encode_carla_lane_id(5, -1)

    def atoms_for(fact):
        ctrl = clingo.Control(["--warn=none"])
        ctrl.add("base", [], fact)
        ctrl.ground([("base", [])])
        return [str(atom.symbol) for atom in ctrl.symbolic_atoms]

    templates = [
        ("lane({lid}, 0, 0, 100, 0).", "lane("),
        ("lane_width({lid}, 350).", "lane_width("),
        ("lane_direction({lid}, 100, 0).", "lane_direction("),
        ("road_type({lid}, urban).", "road_type("),
        ("in_lane_fact(ego, 0, {lid}).", "in_lane_fact("),
    ]
    for template, prefix in templates:
        raw_atoms = atoms_for(template.format(lid=raw))
        assert raw_atoms == [], f"raw hyphen fact unexpectedly parsed: {raw_atoms}"
        encoded_atoms = atoms_for(template.format(lid=encoded))
        assert any(a.startswith(prefix) for a in encoded_atoms)
        assert any(encoded in a for a in encoded_atoms)


def _rename_lane_keys(map_data, new_lid):
    old_lid = next(iter(map_data["lanes"]))
    out = {"lanes": {new_lid: map_data["lanes"][old_lid]}}
    for section in ("lane_width", "road_type", "lane_direction"):
        out[section] = {new_lid: map_data[section][old_lid]}
    return out


def test_checker_sees_encoded_negative_lane_map_facts():
    checker = TrajectoryChecker(_RULES_DIR)
    mapd = _map_context(5, -1)
    raw_mapd = _rename_lane_keys(mapd, "carla_r5_l-1")

    ego = np.array(
        [[0.0, 0.0], [0.4, 0.0], [0.8, 0.0], [1.2, 0.0], [1.6, 0.0], [2.0, 0.0]],
        dtype=np.float32,
    )
    beside = np.array(
        [[0.0, 2.0], [0.4, 2.0], [0.8, 2.0], [1.2, 2.0], [1.6, 2.0], [2.0, 2.0]],
        dtype=np.float32,
    )
    ahead = np.array(
        [[2.0, 0.0], [2.4, 0.0], [2.8, 0.0], [3.2, 0.0], [3.6, 0.0], [4.0, 0.0]],
        dtype=np.float32,
    )

    # With a retained lane fact the bare 5 m fallback is suppressed.
    is_safe, violations = checker.check(ego, other_vehicles=[beside], map_data=mapd)
    assert is_safe and violations == []

    # Without a valid lane fact (raw hyphen key), Clingo drops lane/5 and
    # the no-map collision fallback fires instead.
    is_safe_raw, violations_raw = checker.check(
        ego, other_vehicles=[beside], map_data=raw_mapd
    )
    assert not is_safe_raw
    assert [v["rule"] for v in violations_raw] == ["collision_avoidance"] * 6

    # Same-lane clearance uses the encoded lane fact and in_lane_fact/3.
    is_safe_ahead, violations_ahead = checker.check(
        ego, other_vehicles=[ahead], map_data=mapd
    )
    assert not is_safe_ahead
    rules_ahead = {v["rule"] for v in violations_ahead}
    assert rules_ahead == {"longitudinal_clearance"}

    _, violations_ahead_raw = checker.check(
        ego, other_vehicles=[ahead], map_data=raw_mapd
    )
    rules_ahead_raw = {v["rule"] for v in violations_ahead_raw}
    assert "longitudinal_clearance" not in rules_ahead_raw
    assert "collision_avoidance" in rules_ahead_raw

    # lane_keeping fires when a mapped lane exists and ego leaves it.
    off_lane = np.array(
        [[0.0, 0.0], [1.0, 0.5], [2.0, 1.0], [3.0, 1.5], [4.0, 2.0], [5.0, 2.5]],
        dtype=np.float32,
    )
    is_safe_off, violations_off = checker.check(off_lane, map_data=mapd)
    assert not is_safe_off
    assert "lane_keeping" in {v["rule"] for v in violations_off}

    _, violations_off_raw = checker.check(off_lane, map_data=raw_mapd)
    assert "lane_keeping" not in {v["rule"] for v in violations_off_raw}
