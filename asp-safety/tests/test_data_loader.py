"""Test DataLoader."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402
from checker import TrajectoryChecker  # noqa: E402
from data_loader import (  # noqa: E402
    NuScenesLoader,
    build_context_dump,
    context_from_dump,
    infer_controls_approach,
    infer_traffic_lights,
)


def test_placeholder_init():
    """Placeholder mode activates on a nonexistent path."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    assert loader.use_placeholder is True
    print("  [PASS] Initialization with placeholder successful")


def test_scene_sample():
    """Scene sample carries the exact shapes the planner validates."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    sample = loader.get_scene_sample(0)

    assert "images" in sample
    assert "intrinsics" in sample
    assert "extrinsics" in sample
    assert "ego2global" in sample
    assert "timestamp" in sample

    assert sample["images"].shape == (6, 3, 256, 704)
    assert sample["intrinsics"].shape == (6, 3, 3)
    assert sample["extrinsics"].shape == (6, 4, 4)
    assert sample["ego2global"].shape == (4, 4)
    assert isinstance(sample["timestamp"], float)

    print("  [PASS] Scene sample loaded correctly")
    print(f"    Images shape: {sample['images'].shape}")
    print(f"    Timestamp: {sample['timestamp']}")


def test_trajectory():
    """Placeholder trajectory has shape (<=6, 2) and float32 dtype."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    trajectory = loader.get_trajectory(0)

    assert trajectory.shape[1] == 2
    assert trajectory.shape[0] <= 6
    assert trajectory.dtype == np.float32

    print("  [PASS] Trajectory loaded correctly")
    print(f"    Shape: {trajectory.shape}")


def test_map_data():
    """Placeholder map data carries lanes and intersections."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    map_data = loader.get_map_data(0)

    assert "lanes" in map_data
    assert "intersections" in map_data

    print("  [PASS] Map data loaded correctly")


def test_traffic_lights():
    """Placeholder traffic lights carry the int_0 color state."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    traffic_lights = loader.get_traffic_lights(0)

    assert "int_0" in traffic_lights
    assert "color" in traffic_lights["int_0"]

    print("  [PASS] Traffic lights loaded correctly")


def test_invalid_scene_index():
    """Out-of-range scene index raises IndexError."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    try:
        loader.get_scene_sample(100)
    except IndexError:
        print("  [PASS] IndexError raised for invalid scene_idx")
        return
    raise AssertionError("expected IndexError for scene_idx=100")


def test_placeholder_scene_determinism():
    """T-12: per-scene placeholder seeds give identical samples/trajectories."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")

    s1 = loader.get_scene_sample(0)
    s2 = loader.get_scene_sample(0)
    np.testing.assert_array_equal(s1["images"], s2["images"])
    np.testing.assert_array_equal(s1["intrinsics"], s2["intrinsics"])
    assert s1["timestamp"] == s2["timestamp"]

    t1 = loader.get_trajectory(0)
    t2 = loader.get_trajectory(0)
    np.testing.assert_array_equal(t1, t2)
    print("  [PASS] Placeholder scene determinism (T-12)")


def test_reachable_red():
    """T-9: placeholder red intersection is reachable and fixable."""
    from checker import TrajectoryChecker
    from corrector import TrajectoryCorrector
    from neural_planner import SparseDrivePlanner

    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    planner = SparseDrivePlanner("nonexistent_weights.pth", device="cpu")
    images = np.zeros((6, 3, 256, 704), dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)[np.newaxis].repeat(6, axis=0)
    eye4 = np.eye(4, dtype=np.float32)[np.newaxis].repeat(6, axis=0)
    traj = planner.predict(images, eye3, eye4, eye4[0], 0.0)["trajectory"]

    checker = TrajectoryChecker(str(Path(__file__).parent.parent / "rules"))
    ok, v = checker.check(
        traj,
        map_data=loader.get_map_data(0),
        traffic_lights=loader.get_traffic_lights(0),
    )
    assert not ok and any(
        d["rule"] == "red_light" for d in v
    ), f"placeholder path must run the reachable red, got {v}"
    corrector = TrajectoryCorrector(checker)
    fixed, _ = corrector.correct(
        traj,
        map_data=loader.get_map_data(0),
        traffic_lights=loader.get_traffic_lights(0),
    )
    ok, v = checker.check(
        fixed,
        map_data=loader.get_map_data(0),
        traffic_lights=loader.get_traffic_lights(0),
    )
    assert ok, f"red hold must verify clean, got {v}"
    print("  [PASS] Reachable red fires + corrects (T-9)")


def test_hostile_scene_9():
    """T-9/P-14: scene 9 carries an obstacle on the path (fixable)."""
    from checker import TrajectoryChecker
    from corrector import TrajectoryCorrector
    from neural_planner import SparseDrivePlanner

    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    m9 = loader.get_map_data(9)
    assert "fixed_obstacles" in m9, "scene 9 must plant an obstacle"
    planner = SparseDrivePlanner("nonexistent_weights.pth", device="cpu")
    images = np.zeros((6, 3, 256, 704), dtype=np.float32)
    eye3 = np.eye(3, dtype=np.float32)[np.newaxis].repeat(6, axis=0)
    eye4 = np.eye(4, dtype=np.float32)[np.newaxis].repeat(6, axis=0)
    traj = planner.predict(images, eye3, eye4, eye4[0], 0.0)["trajectory"]

    checker = TrajectoryChecker(str(Path(__file__).parent.parent / "rules"))
    ok, v = checker.check(
        traj, map_data=m9, traffic_lights=loader.get_traffic_lights(9)
    )
    rules = set(d["rule"] for d in v)
    assert (
        not ok and "fixed_obstacle_contact" in rules
    ), f"scene 9 must hit the planted obstacle, got {v}"
    corrector = TrajectoryCorrector(checker)
    fixed, _ = corrector.correct(
        traj, map_data=m9, traffic_lights=loader.get_traffic_lights(9)
    )
    ok, v = checker.check(
        fixed, map_data=m9, traffic_lights=loader.get_traffic_lights(9)
    )
    assert ok, f"hostile scene must correct clean, got {v}"
    print("  [PASS] Hostile scene 9 fires + corrects (T-9/P-14)")


def test_infer_map_attributes_helper():
    """S32: geometry proxy classifies highway vs urban lanes."""
    lanes = {
        "hw": [
            {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 0.0},
            {"x1": 10.0, "y1": 0.0, "x2": 50.0, "y2": 0.0},
        ],
        "curve": [
            {"x1": 0.0, "y1": 5.0, "x2": 5.0, "y2": 5.0},
            {"x1": 5.0, "y1": 5.0, "x2": 5.0, "y2": 10.0},
        ],
        "narrow": [{"x1": 0.0, "y1": 10.0, "x2": 50.0, "y2": 10.0}],
        "crossing": [{"x1": 0.0, "y1": 20.0, "x2": 50.0, "y2": 20.0}],
    }
    widths = {"hw": 4.0, "curve": 4.0, "narrow": 3.0, "crossing": 4.0}
    intersections = {"i1": {"x": 25.0, "y": 20.0, "radius": 2.0}}
    road_type, speed_limit = NuScenesLoader._infer_map_attributes(
        lanes, widths, intersections
    )
    assert road_type["hw"] == "highway" and speed_limit["hw"] == 22.35
    assert road_type["curve"] == "urban" and speed_limit["curve"] == 13.4
    assert road_type["narrow"] == "urban", "narrow lanes are not highways"
    assert road_type["crossing"] == "urban", "intersection overlap vetoes highway"
    assert set(road_type) == set(lanes) == set(speed_limit)
    print("  [PASS] Map attribute inference (highway/urban proxy)")


def test_infer_map_attributes_opt_in_real():
    """S32: real loader omits attributes unless explicitly opted in."""
    loader = NuScenesLoader("C:/data/sets/nuscenes", version="v1.0-mini")
    if loader.use_placeholder:
        print("  [SKIP] no nuScenes data for opt-in map inference")
        return
    strict = loader.get_map_data(0)
    inferred = loader.get_map_data(0, infer_map_attributes=True)
    assert "road_type" not in strict and "speed_limit" not in strict
    assert set(inferred["road_type"]) <= set(inferred["lanes"])
    assert set(inferred["speed_limit"]) == set(inferred["road_type"])
    assert all(v in (13.4, 22.35) for v in inferred["speed_limit"].values())
    print("  [PASS] Real map inference is opt-in and typed")


def test_infer_traffic_lights_helper():
    """S32: stopped lead agent + closing ego -> inferred red that fires R5.1."""
    from checker import TrajectoryChecker

    map_data = {
        "lanes": {"l1": [{"x1": -10.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "intersections": {"i1": {"x": 15.0, "y": 0.0, "radius": 2.0}},
    }
    ego = np.array(
        [[0, 0], [3, 0], [6, 0], [9, 0], [12, 0], [16, 0]], dtype=np.float32
    )
    parked = {
        "a1": {
            "trajectory": np.array([[10.0, 0.0]] * 6, dtype=np.float32),
            "parked": True,
        }
    }
    lights = infer_traffic_lights(map_data, parked, ego)
    assert "i1" in lights and lights["i1"]["color"] == "red"
    assert lights["i1"]["times"] == [0, 1, 2, 3, 4, 5]
    controls = infer_controls_approach(map_data, ego, lights.keys())
    assert controls == {"i1": "l1"}

    enriched = dict(map_data)
    enriched["controls_approach"] = controls
    checker = TrajectoryChecker(str(Path(__file__).parent.parent / "rules"))
    ok, v = checker.check(ego, map_data=enriched, traffic_lights=lights)
    assert not ok and any(
        d["rule"] == "red_light" for d in v
    ), f"inferred red must fire R5.1, got {v}"

    moving = {
        "a1": {
            "trajectory": np.array(
                [[10.0 + 2 * t, 0.0] for t in range(6)], dtype=np.float32
            ),
            "parked": False,
        }
    }
    assert infer_traffic_lights(map_data, moving, ego) == {}, (
        "a moving lead must not infer a red"
    )
    print("  [PASS] Stop-behavior traffic-light inference fires R5.1")


def test_context_dump_round_trip():
    """S34 Phase 0: dump -> JSON -> checker verdict without CUDA."""
    pred = np.array(
        [[0, 0], [2, 0], [4, 0], [6, 0]], dtype=np.float32
    )
    gt = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32
    )
    agents = {
        "a1": {
            "trajectory": np.array(
                [[8.0 + t, 3.5] for t in range(6)], dtype=np.float32
            ),
            "parked": False,
            "category": "vehicle.car",
        }
    }
    map_data = {
        "lanes": {
            "l1": [{"x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": 0.0}]
        },
        "lane_width": {"l1": 3.5},
        "lane_direction": {"l1": [1.0, 0.0]},
        "intersections": {},
    }
    scene = build_context_dump(
        pred,
        gt,
        agents,
        map_data,
        inferred_map_attributes=True,
        inferred_traffic_lights=False,
    )
    rendered = json.dumps(scene)
    restored = context_from_dump(json.loads(rendered))
    assert restored["inferred_map_attributes"] is True
    np.testing.assert_allclose(restored["pred"], pred)
    np.testing.assert_allclose(restored["gt"], gt)
    assert restored["other_vehicles"] is not None
    np.testing.assert_allclose(
        restored["other_vehicles"][0], agents["a1"]["trajectory"]
    )

    checker = TrajectoryChecker(str(Path(__file__).parent.parent / "rules"))
    before = checker.check(
        pred, other_vehicles=[agents["a1"]["trajectory"]], map_data=map_data
    )
    after = checker.check(
        restored["pred"],
        other_vehicles=restored["other_vehicles"],
        map_data=restored["map_data"],
    )
    assert before[0] == after[0]
    assert sorted((v["rule"], v["time"]) for v in before[1]) == sorted(
        (v["rule"], v["time"]) for v in after[1]
    )
    print("  [PASS] Context dump round-trips to an identical verdict")


def test_window_anchor_selection_and_placeholder():
    """S36: strided anchors honor history/future and defaults."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    loader.get_scene_tokens = lambda idx: [f"t{i}" for i in range(40)]
    assert loader.get_scene_windows(0, 4, 4, 4) == [
        4, 8, 12, 16, 20, 24, 28, 32
    ]
    assert loader.get_scene_windows(0, 4, 4, 4, max_windows=2) == [4, 8]
    assert loader.get_scene_windows(0, 4, 4, 6) == [
        4, 8, 12, 16, 20, 24, 28
    ]
    frames = loader.get_scene_frames_at(0, 4, n_past=4)
    assert len(frames) == 5
    gt = loader.get_trajectory_window(0, 4, horizon_steps=4)
    assert gt.shape == (4, 2)
    assert loader.get_tracked_agents_window(0, 4) == {}
    print("  [PASS] strided window anchors and placeholder window APIs")


if __name__ == "__main__":
    test_placeholder_init()
    test_scene_sample()
    test_trajectory()
    test_map_data()
    test_traffic_lights()
    test_invalid_scene_index()
    test_placeholder_scene_determinism()
    test_reachable_red()
    test_hostile_scene_9()
    test_infer_map_attributes_helper()
    test_infer_map_attributes_opt_in_real()
    test_infer_traffic_lights_helper()
    test_context_dump_round_trip()
    print("\nAll DataLoader tests passed!")
