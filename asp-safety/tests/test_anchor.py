"""S37 P1 anchor-contract tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from corrector import TrajectoryCorrector  # noqa: E402


class _StaticT0Checker:
    """Always reports a positional T=0 finding."""

    def check(self, trajectory, **kwargs):
        violations = [
            {
                "rule": "red_light",
                "vehicle": "ego",
                "time": 0,
                "type": "violation",
            }
        ]
        if kwargs.get("include_constraints"):
            return False, violations, {}
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory


class _ForwardDifferenceT0Checker:
    """T=0 finding that depends on the 0 -> 1 segment."""

    def check(self, trajectory, **kwargs):
        if float(trajectory[1, 1]) >= 1.0:
            if kwargs.get("include_constraints"):
                return True, [], {}
            return True, []
        violations = [
            {
                "rule": "collision_avoidance",
                "vehicle": "ego",
                "vehicle2": "vehicle_0",
                "time": 0,
                "type": "violation",
                "source": "interstep",
            }
        ]
        if kwargs.get("include_constraints"):
            return False, violations, {}
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory


def test_static_t0_finding_is_anchor_locked():
    traj = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32
    )
    corrector = TrajectoryCorrector(
        _StaticT0Checker(),
        max_iterations=2,
        on_failure="brake",
        params={"early_gate_enabled": False, "convergence_damping_enabled": False},
    )
    corrected, _ = corrector.correct(traj)
    np.testing.assert_array_equal(corrected[0], traj[0])
    stats = corrector.last_stats["anchor"]
    assert stats["moved"] is False
    assert stats["start_state_uncorrectable"] is True
    assert stats["t0_static_remaining"] == ["red_light"]


def test_forward_difference_t0_finding_can_be_repaired_at_t1():
    traj = np.zeros((4, 2), dtype=np.float32)
    corrector = TrajectoryCorrector(
        _ForwardDifferenceT0Checker(),
        max_iterations=5,
        on_failure="raise",
        params={"early_gate_enabled": False, "convergence_damping_enabled": False},
    )
    corrected, _ = corrector.correct(traj)
    np.testing.assert_array_equal(corrected[0], traj[0])
    assert corrected[1, 1] >= 1.0
    stats = corrector.last_stats["anchor"]
    assert stats["moved"] is False
    assert stats["start_state_uncorrectable"] is False
