"""Test TrajectoryCorrector."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from checker import TrajectoryChecker, SOLVER_TIMEOUT_RULE
from corrector import TrajectoryCorrector, CorrectorQP, SolverTimeoutError
from correction_strategies import DEFAULT_PARAMS

_RULES_DIR = str(Path(__file__).parent.parent / "rules")


def test_trajectory_corrector():
    """Test TrajectoryCorrector initialization and correction."""
    print("Testing TrajectoryCorrector...")

    # Initialize components
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)

    assert corrector.max_iterations == 100
    print("  [PASS] Initialization successful")

    fast_traj = np.array([
        [0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]
    ], dtype=np.float32)

    corrected, corrections = corrector.correct(fast_traj)

    # Verify corrected trajectory is safe
    is_safe, _ = checker.check(corrected)
    assert is_safe, "Corrected trajectory still has violations"

    # Verify corrections were applied
    assert len(corrections) > 0
    assert corrections[0]['rule'] == 'speed_limit'

    print("  [PASS] Speed limit correction successful")
    print(f"    Applied {len(corrections)} corrections")

    safe_traj = np.array([
        [0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]
    ], dtype=np.float32)

    corrected, corrections = corrector.correct(safe_traj)

    assert len(corrections) == 0
    np.testing.assert_array_equal(corrected, safe_traj)

    print("  [PASS] Safe trajectory returned unchanged")

    # Trajectory that violates both speed and collision
    multi_violation_traj = np.array([
        [0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]
    ], dtype=np.float32)

    other_vehicle = np.array([
        [3, 1], [3.5, 1], [4, 1], [4.5, 1], [5, 1], [5.5, 1]
    ], dtype=np.float32)

    corrected, corrections = corrector.correct(
        multi_violation_traj,
        other_vehicles=[other_vehicle]
    )

    # May need multiple iterations
    assert len(corrections) > 0

    print("  [PASS] Multiple violations handled")
    print("\nAll TrajectoryCorrector tests passed!")


def test_corrector_raises_when_uncorrectable():
    """TG-3: max_iterations=0 on an unsafe input must raise RuntimeError."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker, max_iterations=0)
    fast_traj = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    try:
        corrector.correct(fast_traj)
    except RuntimeError:
        print("  [PASS] RuntimeError on uncorrectable input")
    else:
        raise AssertionError("expected RuntimeError with max_iterations=0")


def test_corrector_advisory_passthrough():
    """TG-3: advisory-only findings pass through with no geometry change."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    slow = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
        dtype=np.float32,
    )
    intent = {
        'maneuver': 'lane_change',
        'maneuver_time': 2,
        'maneuver_direction': 'left',
    }
    ok, v = checker.check(slow, ego_intent=intent)
    # late_signal is a checker-level violation but a corrector-level
    # advisory: it must be the ONLY finding in this scene.
    assert not ok and v, f"expected late_signal finding, got {v}"
    assert all(d['rule'] == 'late_signal' for d in v), f"hard findings: {v}"
    corrected, applied = corrector.correct(slow, ego_intent=intent)
    np.testing.assert_array_equal(corrected, slow)
    assert all(a['correction_type'] == 'advisory_no_change'
               for a in applied), applied
    print("  [PASS] Advisory pass-through leaves trajectory untouched")


def test_corrector_idempotent():
    """TG-3: correcting an already-corrected trajectory is a no-op."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    fast_traj = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, _ = corrector.correct(fast_traj)
    recorrected, applied = corrector.correct(corrected)
    assert applied == [], f"second correction should be empty: {applied}"
    np.testing.assert_array_equal(recorrected, corrected)
    print("  [PASS] Corrector is idempotent")


def test_min_speed_vs_cap_convergence():
    """T-8: min_hwy boost vs speed-cap scale must converge, not oscillate.

    A trajectory violating min_hwy_speed gets boosted 10%; the boost
    must not ping-pong against the speed cap across iterations: the
    fixpoint terminates safe with a monotone applied sequence.
    """
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    m = {'lanes': {'l1': [{'x1': -50.0, 'y1': 0.0, 'x2': 100.0, 'y2': 0.0}]},
         'lane_width': {'l1': 4.0},
         'road_type': {'l1': 'highway'},
         'min_speed_limit': {'l1': 10.0}}
    slow = np.array([[2 * t, 0] for t in range(6)], dtype=np.float32)
    ok, v = checker.check(slow, map_data=m)
    assert not ok and any(d['rule'] == 'min_hwy_speed' for d in v), \
        f"expected min_hwy_speed, got {v}"
    corrected, applied = corrector.correct(slow, map_data=m)
    ok, v = checker.check(corrected, map_data=m)
    assert ok, f"min-boost must converge safe, got {v}"
    kinds = [a['correction_type'] for a in applied]
    # Boosts and met-target no-ops (stale snapshot visits) only: no
    # scale-down / smoothing ping-pong with other strategies.
    assert kinds and set(kinds) <= {'velocity_boost_10pct',
                                    'min_target_met'}, \
        f"boost must not fight other strategies, got {kinds}"
    print(f"  [PASS] min_hwy boost converges without oscillation "
          f"({len(applied)} steps)")


def test_brake_fallback_holds():
    """P-6: on_failure='brake' holds instead of raising (flag+hold)."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker, max_iterations=0,
                                    on_failure='brake')
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, applied = corrector.correct(fast)
    kinds = [a['correction_type'] for a in applied]
    assert 'emergency_hold_uncorrectable' in kinds, \
        f"expected flagged hold, got {kinds}"
    # Held from T=1: tail frozen at the start point.
    np.testing.assert_array_equal(corrected[1:], np.zeros((5, 2)))
    print("  [PASS] Brake fallback flags + holds")


def test_group_cap_bounds_churn():
    """P-6: per-group cap stops single-strategy spinning.

    Infeasible band (min 20 > default cap 13.9): boost and scale-down
    ping-pong forever without caps. With group_cap=3 each side applies
    at most 3 times, then the loop honestly raises.
    """
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker, max_iterations=30,
                                    params={'group_cap': 3},
                                    on_failure='brake')
    m = {'lanes': {'l1': [{'x1': -50.0, 'y1': 0.0, 'x2': 200.0, 'y2': 0.0}]},
         'lane_width': {'l1': 4.0},
         'road_type': {'l1': 'highway'},
         'speed_limit': {'l1': 13.4},  # max 13.4 vs min 20: infeasible
         'min_speed_limit': {'l1': 20.0}}
    slow = np.array([[2 * t, 0] for t in range(6)], dtype=np.float32)
    corrected, applied = corrector.correct(slow, map_data=m)
    kinds = [a['correction_type'] for a in applied]
    assert 'emergency_hold_uncorrectable' in kinds, \
        f"infeasible band must end in flagged hold, got {kinds}"
    assert sum(k.startswith('velocity_boost') for k in kinds) <= 3, kinds
    assert sum(k == 'velocity_scaled_to_limit' for k in kinds) <= 3, kinds
    print("  [PASS] Group cap enforced, brake fallback flags hold")


def test_collision_shift_preserves_tail():
    """P-16: lateral shift translates the tail rigidly (no new spikes)."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    ego = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32)
    other = np.array(
        [[2, 0.5]] * 6, dtype=np.float32)
    corrected, applied = corrector.correct(ego, other_vehicles=[other])
    assert any(a['correction_type'].startswith('lateral_shift')
               for a in applied), f"expected a shift, got {applied}"
    # All downstream segments keep their shape; only the entry changes.
    np.testing.assert_allclose(np.diff(corrected[1:], axis=0),
                               np.diff(ego[1:], axis=0))
    print("  [PASS] Collision shift is tail-rigid")


def test_dual_identity_checker():
    """P-16: checker imported as src.checker is accepted (duck-typed)."""
    import sys as _sys
    repo_root = str(Path(__file__).parent.parent)
    if repo_root not in _sys.path:
        _sys.path.insert(0, repo_root)
    from src.checker import TrajectoryChecker as TC2
    other = TC2(_RULES_DIR)
    TrajectoryCorrector(other)  # must not raise TypeError
    print("  [PASS] Dual-identity checker accepted")


def test_safe_following_scales_tail():
    """D6: slowing at t must not stretch the [t, t+1] segment."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    traj = np.array([[5 * t, 0] for t in range(6)], dtype=np.float32)
    out, _ = corrector._correct_safe_following(traj.copy(), 2)
    diffs = np.diff(out[1:], axis=0)
    np.testing.assert_allclose(diffs[:, 0], np.full(4, 3.5), atol=1e-6)
    np.testing.assert_allclose(diffs[:, 1], np.zeros(4), atol=1e-6)
    print("  [PASS] safe-following scales the whole tail")


def test_lane_keeping_preserves_tail():
    """D5/S29: lane correction shifts the whole tail rigidly."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    orig = np.array([[0, 0], [5, 0], [10, 2], [15, 4],
                     [20, 6], [25, 8]], dtype=np.float32)
    m = {'lanes': {'l1': [{'x1': -50.0, 'y1': 0.0,
                            'x2': 50.0, 'y2': 0.0}]}}
    out, _ = corrector._correct_lane_keeping(
        orig.copy(), 2, map_data=m)
    assert out[2, 1] == 0.0, f"expected lane center 0, got {out[2, 1]}"
    np.testing.assert_allclose(
        np.diff(out[2:], axis=0), np.diff(orig[2:], axis=0),
        err_msg="lane correction must preserve tail shape")
    print("  [PASS] lane keeping shifts the tail rigidly")


def test_periodic_stagnation_stride_alignment():
    """D5/S29: compare drift at same phase (stride p), not adjacent."""
    assert DEFAULT_PARAMS['stagnation_cycles'] == 3
    assert DEFAULT_PARAMS['max_stagnation_drift_m'] == 10.0
    a = frozenset({('collision_avoidance', 'ego', '', 2)})
    b = frozenset({('lane_keeping', 'ego', '', 2)})
    sigs = [a, b, a, b, a, b, a, b]
    bounded = [0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, bounded, 2, 3, 10.0), "bounded period-2 must break"
    # Period-3 bounded cycles are allowed to keep resolving (scene 8).
    sigs3 = [a, b, a, a, b, a, a, b, a, a, b, a]
    bounded3 = [2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0,
                2.0, 1.0, 0.0]
    assert not TrajectoryCorrector._periodic_stagnation(
        sigs3, bounded3, 3, 3, 10.0), \
        "bounded period-3 must not be cut while it can resolve"
    # Growth in one phase only: cycle maxima still rise.
    one_phase_grows = [0.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, one_phase_grows, 2, 3, 10.0), \
        "phase-max drift growth must break"
    divergent = [0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, divergent, 2, 3, 10.0), "divergent drift must break"
    print("  [PASS] drift compared at same-phase stride p")


def test_stagnation_breaks_divergent_drift_cycle():
    """D5/S29: legacy point-only lane correction must not drift forever."""
    class _LegacyLaneCorrector(TrajectoryCorrector):
        def _correct_lane_keeping(self, trajectory, t, **kwargs):
            trajectory[t, 1] = 0.0
            return trajectory, "legacy_point_only"

    class _AlternatingChecker:
        def __init__(self):
            self.calls = 0

        def check(self, trajectory, **kwargs):
            self.calls += 1
            rule = ('collision_avoidance' if self.calls % 2
                    else 'lane_keeping')
            return False, [{'rule': rule, 'vehicle': 'ego', 'time': 2}]

        def get_safe_trajectory(self, trajectory, **kwargs):
            return trajectory

    fake = _AlternatingChecker()
    corrector = _LegacyLaneCorrector(
        fake, max_iterations=100, params={'group_cap': 40},
        on_failure='brake')
    corrected, applied = corrector.correct(
        np.zeros((6, 2), dtype=np.float32))
    assert fake.calls <= 12, \
        f"divergent drift burned {fake.calls} checks"
    kinds = [a['correction_type'] for a in applied]
    assert 'emergency_hold_uncorrectable' in kinds, kinds
    assert float(np.max(np.abs(corrected - np.zeros((6, 2))))) < 1e-9
    print("  [PASS] divergent drift cycle breaks early")


def test_stagnation_breaks_early():
    """PR-1: identical violation sets break to fallback in ~4 checks."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker, max_iterations=100,
                                    params={'group_cap': 0},
                                    on_failure='brake')
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, applied = corrector.correct(fast)
    # Cap 0 = no strategy may apply: sets repeat -> stagnation break
    # after 3 repeats instead of burning 100 iterations.
    assert len(applied) == 1, f"expected single hold entry, got {applied}"
    assert applied[0]['correction_type'] == 'emergency_hold_uncorrectable'
    print("  [PASS] Stagnation breaks early to flagged hold")


def test_solver_timeout_is_fail_safe():
    """P-8/PR-3: a timed-out solve is never reported as safe."""
    checker = TrajectoryChecker(_RULES_DIR, timeout_s=1e-9)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    is_safe, violations = checker.check(fast)
    assert is_safe is False
    assert any(v['rule'] == SOLVER_TIMEOUT_RULE for v in violations)
    # include_constraints keeps the 3-tuple contract on timeout.
    is_safe3, viols3, constraints = checker.check(
        fast, include_constraints=True)
    assert is_safe3 is False
    assert isinstance(constraints, dict)
    assert any(v['rule'] == SOLVER_TIMEOUT_RULE for v in viols3)
    print("  [PASS] solver timeout returns unsafe sentinel")


def test_solver_timeout_terminal_contracts():
    """P-8/PR-3: brake holds (RuntimeError subclass) / raise raises."""
    checker = TrajectoryChecker(_RULES_DIR, timeout_s=1e-9)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    brake = TrajectoryCorrector(checker, on_failure='brake')
    corrected, applied = brake.correct(fast)
    assert applied[0]['rule'] == SOLVER_TIMEOUT_RULE
    assert applied[0]['correction_type'] == 'emergency_hold_uncorrectable'
    assert np.allclose(corrected[1:], corrected[1])
    assert brake.last_stats['checks'] == 1  # short-circuit, no loops

    raising = TrajectoryCorrector(checker, on_failure='raise')
    try:
        raising.correct(fast)
        raise AssertionError("expected SolverTimeoutError")
    except SolverTimeoutError:
        pass
    assert issubclass(SolverTimeoutError, RuntimeError)

    qp_brake = CorrectorQP(checker, on_failure='brake')
    fixed, entries = qp_brake.correct(fast)
    assert entries[0]['rule'] == SOLVER_TIMEOUT_RULE
    assert qp_brake.last_stats['rounds'] == 0
    qp_raise = CorrectorQP(checker, on_failure='raise')
    try:
        qp_raise.correct(fast)
        raise AssertionError("expected SolverTimeoutError")
    except SolverTimeoutError:
        pass
    print("  [PASS] timeout short-circuits to on_failure contracts")


def test_corrector_records_stats():
    """P-8/PR-3: additive last_stats introspection for profiling."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrector.correct(fast)
    stats = corrector.last_stats
    assert stats['checks'] >= 2
    assert stats['elapsed_ms'] >= 0.0
    assert 'speed' in stats['group_counts']
    qp = CorrectorQP(checker)
    qp.correct(fast)
    assert 'rounds' in qp.last_stats
    assert 'status' in qp.last_stats
    print("  [PASS] corrector last_stats recorded")


if __name__ == "__main__":
    test_trajectory_corrector()
    test_corrector_raises_when_uncorrectable()
    test_corrector_advisory_passthrough()
    test_corrector_idempotent()
    test_min_speed_vs_cap_convergence()
    test_brake_fallback_holds()
    test_group_cap_bounds_churn()
    test_collision_shift_preserves_tail()
    test_dual_identity_checker()
    test_stagnation_breaks_early()
    test_safe_following_scales_tail()
    test_lane_keeping_preserves_tail()
    test_periodic_stagnation_stride_alignment()
    test_stagnation_breaks_divergent_drift_cycle()
    test_solver_timeout_is_fail_safe()
    test_solver_timeout_terminal_contracts()
    test_corrector_records_stats()
