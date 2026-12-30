"""Stage 2 opt-in risk-ranked tracked-agent selection tests.

Covers default insertion-order compatibility, risk ordering for late
inserted near/closing tracks, deterministic tie-breaks, window-context
propagation, dump round-trip order, invalid-mode validation, and
script CLI/metadata plumbing.
"""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

import data_loader  # noqa: E402
from data_loader import (  # noqa: E402
    AGENT_RANK_MODES,
    NuScenesLoader,
    agent_risk_key,
    build_context_dump,
    context_from_dump,
    rank_agent_candidates,
)

ROOT = Path(__file__).parent.parent


class _FakeNuScenes:
    def __init__(self, times, track_positions):
        self.samples = {}
        self.sample_data = {}
        self.ego_pose = {
            "pose": {
                "translation": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        }
        self.sample_annotation = {}
        self.tokens = []
        for si, t in enumerate(times):
            tok = f"s{si}"
            self.tokens.append(tok)
            anns = []
            for inst, positions in track_positions.items():
                ann_tok = f"ann_{si}_{inst[:8]}"
                x, y = positions[si]
                self.sample_annotation[ann_tok] = {
                    "instance_token": inst,
                    "translation": [float(x), float(y), 0.0],
                    "category_name": "vehicle.car",
                }
                anns.append(ann_tok)
            sd_tok = f"sd{si}"
            self.sample_data[sd_tok] = {
                "timestamp": float(t) * 1e6,
                "ego_pose_token": "pose",
            }
            self.samples[tok] = {
                "data": {"LIDAR_TOP": sd_tok},
                "anns": anns,
                "next": f"s{si + 1}" if si + 1 < len(times) else "",
            }

    def get(self, kind, token):
        table = {
            "sample": self.samples,
            "sample_data": self.sample_data,
            "ego_pose": self.ego_pose,
            "sample_annotation": self.sample_annotation,
        }[kind]
        return table[token]


@contextmanager
def _identity_poses():
    original = data_loader._pose_to_mat
    data_loader._pose_to_mat = lambda translation, rotation: np.eye(
        4, dtype=np.float64
    )
    try:
        yield
    finally:
        data_loader._pose_to_mat = original


def _fake_loader(times, track_positions):
    loader = NuScenesLoader.__new__(NuScenesLoader)
    loader.use_placeholder = False
    loader.version = "v1.0-mini"
    loader.data_dir = Path("nonexistent")
    loader.nusc = _FakeNuScenes(times, track_positions)
    loader._sample_tokens = {0: loader.nusc.tokens[0]}
    loader.get_scene_tokens = lambda scene_idx: list(loader.nusc.tokens)
    return loader


def _scene6_tracks():
    times = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    return times, {
        # Insertion order deliberately puts high-risk tracks late.
        "far00000tokenA": [(50.0, 0.0)] * 6,
        "nearclosingtokenB": [(6.0 - t, 0.0) for t in times],
        "nearstationarytokenC": [(4.0, 0.0)] * 6,
        "closingfarDtoken": [(30.0 - 2.0 * t, 0.0) for t in times],
    }


def test_default_insertion_order_and_schema():
    """Default insertion mode preserves exact historical order/schema."""
    times, tracks = _scene6_tracks()
    loader = _fake_loader(times, tracks)
    with _identity_poses():
        agents = loader.get_tracked_agents(0)
        capped = loader.get_tracked_agents(0, max_agents=2)
    assert AGENT_RANK_MODES == ("insertion", "risk")
    expected = ["far00000", "nearclos", "nearstat", "closingf"]
    assert list(agents) == expected
    assert list(capped) == expected[:2]
    for entry in agents.values():
        assert set(entry) == {"trajectory", "parked", "category"}
        assert entry["trajectory"].shape == (6, 2)
        assert entry["trajectory"].dtype == np.float32
        assert isinstance(entry["parked"], bool)
    assert agents["nearstat"]["parked"] is True
    assert agents["far00000"]["parked"] is True


def test_risk_ranking_near_and_closing_late_inserted():
    """Risk mode ranks near then closing tracks before far static ones."""
    times, tracks = _scene6_tracks()
    loader = _fake_loader(times, tracks)
    ego = np.zeros((6, 2), dtype=np.float32)
    with _identity_poses():
        risk = loader.get_tracked_agents(0, agent_rank="risk", ego_trajectory=ego)
        capped = loader.get_tracked_agents(
            0, max_agents=2, agent_rank="risk", ego_trajectory=ego
        )
    assert list(risk) == ["nearclos", "nearstat", "closingf", "far00000"]
    assert list(capped) == ["nearclos", "nearstat"]
    # Risk key itself exposes the documented component ordering.
    key = agent_risk_key(
        "nearclosingtokenB",
        np.array([[6.0 - t, 0.0] for t in range(6)]),
        ego,
    )
    assert key[0] is False  # near collision
    assert key[1] < 2.0  # TTC in seconds
    assert key[2] == 1.0  # min gap
    assert key[3] == -1.0  # closing, larger first
    assert key[4] == "nearclosingtokenB"


def test_deterministic_ties_use_full_instance_token():
    """Identical risk metrics resolve deterministically by full token."""
    traj = np.array([[20.0, 0.0]] * 6, dtype=np.float32)
    ego = np.zeros((6, 2), dtype=np.float32)
    a = {"instance_token": "aaaaaaaa-token", "trajectory": traj}
    b = {"instance_token": "bbbbbbbb-token", "trajectory": traj}
    first = rank_agent_candidates([b, a], ego_trajectory=ego)
    second = rank_agent_candidates([a, b], ego_trajectory=ego)
    third = rank_agent_candidates([b, a], ego_trajectory=ego)
    assert [c["instance_token"] for c in first] == [
        "aaaaaaaa-token",
        "bbbbbbbb-token",
    ]
    assert first == second == third
    # Pair form is supported as well.
    pairs = rank_agent_candidates(
        [("bbbbbbbb-token", traj), ("aaaaaaaa-token", traj)],
        ego_trajectory=ego,
    )
    assert [p[0] for p in pairs] == ["aaaaaaaa-token", "bbbbbbbb-token"]


def test_risk_ranking_without_ego_defaults_to_anchor_origin():
    """Optional ego trajectory defaults to stationary at local origin."""
    times, tracks = _scene6_tracks()
    loader = _fake_loader(times, tracks)
    with _identity_poses():
        implicit = loader.get_tracked_agents(0, agent_rank="risk")
        explicit = loader.get_tracked_agents(
            0,
            agent_rank="risk",
            ego_trajectory=np.zeros((6, 2), dtype=np.float32),
        )
    assert list(implicit) == list(explicit)


def _window_tracks():
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    return times, {
        "far00000tokenA": [(50.0, 0.0)] * 7,
        "nearclosingtokenB": [(6.0 - t, 0.0) for t in times],
        "nearstationarytokenC": [(4.0, 0.0)] * 7,
        "closingfarDtoken": [(30.0 - 2.0 * t, 0.0) for t in times],
    }


def test_window_risk_ranking_and_context_propagation():
    """Window context propagates agent_rank and passes gt as ego."""
    times, tracks = _window_tracks()
    loader = _fake_loader(times, tracks)
    gt = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        dtype=np.float32,
    )
    loader.get_scene_frames_at = lambda *args, **kwargs: [{"frame": 0}]
    loader.get_trajectory_window = (
        lambda scene_idx, sample_idx, horizon_steps: gt
    )
    loader.get_map_data_at = lambda *args, **kwargs: {}

    captured = {}
    original = NuScenesLoader.get_tracked_agents_window

    def spy(self, *args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return original(self, *args, **kwargs)

    loader.get_tracked_agents_window = spy.__get__(loader)
    with _identity_poses():
        ctx = NuScenesLoader.get_window_context(
            loader,
            0,
            0,
            horizon_steps=4,
            agent_rank="risk",
            max_agents=2,
        )
    assert list(ctx["agents"]) == ["nearclos", "nearstat"]
    assert captured["kwargs"]["agent_rank"] == "risk"
    assert captured["kwargs"]["max_agents"] == 2
    assert captured["kwargs"]["ego_trajectory"] is ctx["gt"]
    np.testing.assert_allclose(captured["kwargs"]["ego_trajectory"], gt)

    # Default insertion context keeps historical order and same schema.
    with _identity_poses():
        ctx_default = NuScenesLoader.get_window_context(
            loader,
            0,
            0,
            horizon_steps=4,
            agent_rank="insertion",
            max_agents=20,
        )
    assert list(ctx_default["agents"]) == [
        "far00000",
        "nearclos",
        "nearstat",
        "closingf",
    ]


def test_window_ordering_and_dump_round_trip():
    """Risk order survives window API and JSON context dump round-trip."""
    times, tracks = _window_tracks()
    loader = _fake_loader(times, tracks)
    ego = np.zeros((4, 2), dtype=np.float32)
    with _identity_poses():
        risk = loader.get_tracked_agents_window(
            0, 0, horizon_steps=4, agent_rank="risk", ego_trajectory=ego
        )
    assert list(risk) == ["nearclos", "nearstat", "closingf", "far00000"]
    pred = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        dtype=np.float32,
    )
    gt = pred.copy()
    scene = build_context_dump(pred, gt, risk, {"lanes": {}})
    raw = json.loads(json.dumps(scene))
    assert list(raw["agents"]) == list(risk)
    restored = context_from_dump(raw)
    assert len(restored["other_vehicles"]) == len(risk)
    for vehicle, key in zip(restored["other_vehicles"], risk):
        np.testing.assert_allclose(vehicle, risk[key]["trajectory"])


def test_invalid_agent_rank_raises_everywhere():
    """Bad agent_rank values raise ValueError, including placeholder."""
    loader = NuScenesLoader("nonexistent_path", version="v1.0-mini")
    calls = [
        lambda: loader.get_tracked_agents(0, agent_rank="bogus"),
        lambda: loader.get_tracked_agents_window(
            0, 0, agent_rank="bogus"
        ),
        lambda: loader.get_window_context(0, 0, agent_rank="bogus"),
    ]
    for call in calls:
        try:
            call()
            raise AssertionError("expected ValueError for bad agent_rank")
        except ValueError as exc:
            assert "agent_rank" in str(exc)
    times, tracks = _window_tracks()
    fake = _fake_loader(times, tracks)
    try:
        fake.get_tracked_agents(0, agent_rank="riskish")
        raise AssertionError("expected ValueError for non-placeholder loader")
    except ValueError:
        pass


def test_scripts_cli_and_metadata_plumbing():
    """Listed scripts expose --agent-rank and record rank/cap metadata."""
    scripts = [
        "run_calibration.py",
        "replay_eval.py",
        "extract_windows_s36.py",
        "extract_multimodal_s35.py",
    ]
    for name in scripts:
        text = (ROOT / "experiments" / name).read_text(encoding="utf-8")
        assert '"--agent-rank"' in text, name
        assert "choices=list(AGENT_RANK_MODES)" in text, name
        assert 'default="insertion"' in text, name
        assert '"agent_rank": agent_rank' in text, name
        assert '"max_agents": int(max_agents)' in text, name


if __name__ == "__main__":
    test_default_insertion_order_and_schema()
    test_risk_ranking_near_and_closing_late_inserted()
    test_deterministic_ties_use_full_instance_token()
    test_risk_ranking_without_ego_defaults_to_anchor_origin()
    test_window_risk_ranking_and_context_propagation()
    test_window_ordering_and_dump_round_trip()
    test_invalid_agent_rank_raises_everywhere()
    test_scripts_cli_and_metadata_plumbing()
    print("\nAll agent-ranking tests passed!")
