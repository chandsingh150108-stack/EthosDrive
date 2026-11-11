"""S35 Phase 3: MultimodalShield selection and repair contracts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from mode_selector import MultimodalShield  # noqa: E402


def _modes(offsets, horizon=4):
    modes = []
    for offset in offsets:
        traj = np.zeros((horizon, 2), dtype=np.float32)
        traj[:, 0] = np.arange(horizon, dtype=np.float32)
        traj[:, 1] = offset
        modes.append(traj)
    return np.stack(modes)


class _Index:
    n_segments = 1

    def nearest_centerline_distance(self, point):
        return 20.0, 4.0


class _ModeChecker:
    """Mode identified by the y offset at t=0."""

    def __init__(self, safe_offsets, blocked_offsets=()):
        self.safe_offsets = set(safe_offsets)
        self.blocked_offsets = set(blocked_offsets)

    @staticmethod
    def _empty_constraints():
        return {
            "v_max": [],
            "v_min": [],
            "x_bounds": [],
            "y_bounds": [],
            "x_bounds_range": [],
            "y_bounds_range": [],
            "a_max": [],
            "lane_center": [],
        }

    def check(self, trajectory, **kwargs):
        y = float(trajectory[0, 1])
        if y in self.safe_offsets:
            if kwargs.get("include_constraints"):
                return True, [], self._empty_constraints()
            return True, []
        if y in self.blocked_offsets:
            violations = [
                {
                    "rule": "lane_keeping",
                    "vehicle": "ego",
                    "time": t,
                    "type": "violation",
                }
                for t in (0, 1)
            ]
        else:
            violations = [
                {
                    "rule": "collision_avoidance",
                    "vehicle": "ego",
                    "time": 1,
                    "type": "violation",
                }
            ]
        if kwargs.get("include_constraints"):
            return False, violations, self._empty_constraints()
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory

    def lane_index_for(self, map_data):
        return _Index()


class _ModeCorrector:
    params = {
        "early_gate_enabled": True,
        "off_road_ratio": 1.0,
        "boxed_in_tol_cm": 1.0,
    }

    def __init__(self, fixed_offsets=(), raise_offsets=(), record_trace=False):
        self.fixed_offsets = set(fixed_offsets)
        self.raise_offsets = set(raise_offsets)
        self.calls = []
        self.last_stats = {}
        self.last_trace = []
        self.record_trace = record_trace

    def correct(self, trajectory, **kwargs):
        y = float(trajectory[0, 1])
        self.calls.append(y)
        if y in self.raise_offsets:
            raise RuntimeError(f"uncorrectable mode {y}")
        corrected = trajectory.copy()
        if y in self.fixed_offsets:
            corrected[:, 1] = 99.0
        return corrected, [
            {
                "rule": "fake",
                "timestep": 1,
                "correction_type": "fake_fix",
                "original_value": trajectory[1].tolist(),
                "corrected_value": corrected[1].tolist(),
            }
        ]


def _select(checker, corrector, offsets, scores, top_k=6, max_repair=2):
    shield = MultimodalShield(
        checker, corrector, max_repair_modes=max_repair
    )
    return shield.select(
        _modes(offsets), np.asarray(scores, dtype=float), {}, top_k=top_k
    )


def test_selector_native_safe_mode_zero():
    """Mode 0 safe: one check, no repair, provenance mirrored."""
    checker = _ModeChecker(safe_offsets={0.0})
    corrector = _ModeCorrector()
    result = _select(checker, corrector, (0.0, 1.0, 2.0), (0.9, 0.8, 0.7))
    assert result["is_safe"] is True
    assert result["selected_mode_idx"] == 0
    assert result["modes_checked"] == 1
    assert result["native_safe_mode_found"] is True
    assert result["mode_hop_triggered"] is False
    assert corrector.calls == []
    assert corrector.last_stats["mode_selection"]["selected_mode_idx"] == 0
    print("  [PASS] native-safe mode 0 short-circuit")


def test_selector_native_safe_hop():
    """Mode 0 unsafe, mode 1 safe: screen by score and hop."""
    checker = _ModeChecker(safe_offsets={1.0})
    corrector = _ModeCorrector()
    result = _select(checker, corrector, (0.0, 1.0, 2.0), (0.9, 0.8, 0.7))
    assert result["selected_mode_idx"] == 1
    assert result["modes_checked"] == 2
    assert result["native_safe_mode_found"] is True
    assert result["mode_hop_triggered"] is True
    assert corrector.calls == []
    print("  [PASS] native-safe mode hop")


def test_selector_gate_blocks_and_repairs():
    """Blocked modes are skipped; the repair candidate is corrected."""
    checker = _ModeChecker(
        safe_offsets={99.0}, blocked_offsets={0.0, 1.0}
    )
    corrector = _ModeCorrector(fixed_offsets={2.0})
    result = _select(
        checker, corrector, (0.0, 1.0, 2.0, 3.0), (0.9, 0.8, 0.7, 0.6)
    )
    assert result["gate_blocked_modes"] == [0, 1]
    assert result["repair_attempts"] == [2]
    assert result["selected_mode_idx"] == 2
    assert result["is_safe"] is True
    assert result["mode_hop_triggered"] is True
    assert corrector.calls == [2.0]
    print("  [PASS] gate-blocked modes repaired by score")


def test_selector_caps_repair_attempts():
    """At most max_repair_modes corrector attempts, then raise."""
    checker = _ModeChecker(safe_offsets={99.0})
    corrector = _ModeCorrector(raise_offsets={0.0, 1.0, 2.0, 3.0})
    shield = MultimodalShield(checker, corrector, max_repair_modes=2)
    try:
        shield.select(
            _modes((0.0, 1.0, 2.0, 3.0)),
            np.array([0.9, 0.8, 0.7, 0.6]),
            {},
            top_k=4,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected the last repair error")
    assert corrector.calls == [0.0, 1.0], corrector.calls
    assert shield.corrector.last_stats["mode_selection"][
        "repair_attempts"
    ] == [0, 1]
    print("  [PASS] repair attempt cap")


def test_selector_diversity_and_trace():
    """Diversity is the mean pairwise mode displacement; trace mirrors."""
    checker = _ModeChecker(safe_offsets={0.0})
    corrector = _ModeCorrector(record_trace=True)
    result = _select(checker, corrector, (0.0, 1.0, 2.0), (0.9, 0.8, 0.7))
    assert abs(result["mode_diversity"] - 4.0 / 3.0) < 1e-6
    entry = corrector.last_trace[-1]
    assert entry["phase"] == "mode_selection"
    assert entry["selected_mode_idx"] == 0
    print("  [PASS] diversity and mode-selection trace")
