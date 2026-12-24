"""Test TrajectoryCorrector."""

import copy
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402
from checker import TrajectoryChecker, SOLVER_TIMEOUT_RULE  # noqa: E402
from corrector import (  # noqa: E402
    TrajectoryCorrector,
    CorrectorQP,
    SolverTimeoutError,
    early_gate_decision,
)
from correction_strategies import DEFAULT_PARAMS  # noqa: E402

_RULES_DIR = str(Path(__file__).parent.parent / "rules")


@contextmanager
def _forced_timeout():
    """Force the checker's async solve to never finish (S34).

    A 1 ns wall-clock timeout is racy: a trivial ground program can
    finish before `handle.wait` is called. This patch keeps the real
    `_solve` timeout branch but makes the handle deterministically
    unfinished, so the fail-safe contract is tested without timing
    flakiness.
    """

    import clingo

    class _NeverHandle:
        def wait(self, timeout):
            return False

        def cancel(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    original = clingo.Control.solve
    clingo.Control.solve = lambda self, *a, **k: _NeverHandle()
    try:
        yield
    finally:
        clingo.Control.solve = original


def test_trajectory_corrector():
    """Test TrajectoryCorrector initialization and correction."""
    print("Testing TrajectoryCorrector...")

    # Initialize components
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)

    assert corrector.max_iterations == 100
    print("  [PASS] Initialization successful")

    fast_traj = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], dtype=np.float32
    )

    corrected, corrections = corrector.correct(fast_traj)

    # Verify corrected trajectory is safe
    is_safe, _ = checker.check(corrected)
    assert is_safe, "Corrected trajectory still has violations"

    # Verify corrections were applied
    assert len(corrections) > 0
    assert corrections[0]["rule"] == "speed_limit"

    print("  [PASS] Speed limit correction successful")
    print(f"    Applied {len(corrections)} corrections")

    safe_traj = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32
    )

    corrected, corrections = corrector.correct(safe_traj)

    assert len(corrections) == 0
    np.testing.assert_array_equal(corrected, safe_traj)

    print("  [PASS] Safe trajectory returned unchanged")

    # Trajectory that violates both speed and collision
    multi_violation_traj = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]], dtype=np.float32
    )

    other_vehicle = np.array([[22, 1]] * 6, dtype=np.float32)

    corrected, corrections = corrector.correct(
        multi_violation_traj, other_vehicles=[other_vehicle]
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
        "maneuver": "lane_change",
        "maneuver_time": 2,
        "maneuver_direction": "left",
    }
    ok, v = checker.check(slow, ego_intent=intent)
    # late_signal is a checker-level violation but a corrector-level
    # advisory: it must be the ONLY finding in this scene.
    assert not ok and v, f"expected late_signal finding, got {v}"
    assert all(d["rule"] == "late_signal" for d in v), f"hard findings: {v}"
    corrected, applied = corrector.correct(slow, ego_intent=intent)
    np.testing.assert_array_equal(corrected, slow)
    assert all(a["correction_type"] == "advisory_no_change" for a in applied), applied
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
    m = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 100.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "road_type": {"l1": "highway"},
        "min_speed_limit": {"l1": 10.0},
    }
    slow = np.array([[2 * t, 0] for t in range(6)], dtype=np.float32)
    ok, v = checker.check(slow, map_data=m)
    assert not ok and any(
        d["rule"] == "min_hwy_speed" for d in v
    ), f"expected min_hwy_speed, got {v}"
    corrected, applied = corrector.correct(slow, map_data=m)
    ok, v = checker.check(corrected, map_data=m)
    assert ok, f"min-boost must converge safe, got {v}"
    kinds = [a["correction_type"] for a in applied]
    # Boosts and met-target no-ops (stale snapshot visits) only: no
    # scale-down / smoothing ping-pong with other strategies.
    assert kinds and set(kinds) <= {
        "velocity_boost_10pct",
        "min_target_met",
    }, f"boost must not fight other strategies, got {kinds}"
    print(
        f"  [PASS] min_hwy boost converges without oscillation "
        f"({len(applied)} steps)"
    )


def test_brake_fallback_holds():
    """P-6: on_failure='brake' holds instead of raising (flag+hold)."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker, max_iterations=0, on_failure="brake")
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, applied = corrector.correct(fast)
    kinds = [a["correction_type"] for a in applied]
    assert (
        "emergency_hold_uncorrectable" in kinds
    ), f"expected flagged hold, got {kinds}"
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
    corrector = TrajectoryCorrector(
        checker, max_iterations=30, params={"group_cap": 3}, on_failure="brake"
    )
    m = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 200.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "road_type": {"l1": "highway"},
        "speed_limit": {"l1": 13.4},  # max 13.4 vs min 20: infeasible
        "min_speed_limit": {"l1": 20.0},
    }
    slow = np.array([[2 * t, 0] for t in range(6)], dtype=np.float32)
    corrected, applied = corrector.correct(slow, map_data=m)
    kinds = [a["correction_type"] for a in applied]
    assert (
        "emergency_hold_uncorrectable" in kinds
    ), f"infeasible band must end in flagged hold, got {kinds}"
    assert sum(k.startswith("velocity_boost") for k in kinds) <= 3, kinds
    assert sum(k == "velocity_scaled_to_limit" for k in kinds) <= 3, kinds
    print("  [PASS] Group cap enforced, brake fallback flags hold")


def test_collision_shift_preserves_tail():
    """P-16: lateral shift translates the tail rigidly (no new spikes)."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    ego = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]], dtype=np.float32)
    corrected, correction_type = corrector._correct_collision(ego.copy(), 2)
    assert correction_type.startswith("lateral_shift"), correction_type
    # T=0 is the anchored pose; the tail from T=2 is translated rigidly.
    np.testing.assert_array_equal(corrected[0], ego[0])
    np.testing.assert_allclose(np.diff(corrected[2:], axis=0), np.diff(ego[2:], axis=0))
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
    orig = np.array(
        [[0, 0], [5, 0], [10, 2], [15, 4], [20, 6], [25, 8]], dtype=np.float32
    )
    m = {"lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]}}
    out, _ = corrector._correct_lane_keeping(orig.copy(), 2, map_data=m)
    assert out[2, 1] == 0.0, f"expected lane center 0, got {out[2, 1]}"
    np.testing.assert_allclose(
        np.diff(out[2:], axis=0),
        np.diff(orig[2:], axis=0),
        err_msg="lane correction must preserve tail shape",
    )
    print("  [PASS] lane keeping shifts the tail rigidly")


def test_periodic_stagnation_stride_alignment():
    """D5/S29: compare drift at same phase (stride p), not adjacent."""
    assert DEFAULT_PARAMS["stagnation_cycles"] == 3
    assert DEFAULT_PARAMS["max_stagnation_drift_m"] == 10.0
    a = frozenset({("collision_avoidance", "ego", "", 2)})
    b = frozenset({("lane_keeping", "ego", "", 2)})
    sigs = [a, b, a, b, a, b, a, b]
    bounded = [0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, bounded, 2, 3, 10.0
    ), "bounded period-2 must break"
    # Period-3 bounded cycles are allowed to keep resolving (scene 8).
    sigs3 = [a, b, a, a, b, a, a, b, a, a, b, a]
    bounded3 = [2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0]
    assert not TrajectoryCorrector._periodic_stagnation(
        sigs3, bounded3, 3, 3, 10.0
    ), "bounded period-3 must not be cut while it can resolve"
    # Growth in one phase only: cycle maxima still rise.
    one_phase_grows = [0.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, one_phase_grows, 2, 3, 10.0
    ), "phase-max drift growth must break"
    divergent = [0.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 8.0]
    assert TrajectoryCorrector._periodic_stagnation(
        sigs, divergent, 2, 3, 10.0
    ), "divergent drift must break"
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
            rule = "collision_avoidance" if self.calls % 2 else "lane_keeping"
            return False, [{"rule": rule, "vehicle": "ego", "time": 2}]

        def get_safe_trajectory(self, trajectory, **kwargs):
            return trajectory

    fake = _AlternatingChecker()
    corrector = _LegacyLaneCorrector(
        fake, max_iterations=100, params={"group_cap": 40}, on_failure="brake"
    )
    corrected, applied = corrector.correct(np.zeros((6, 2), dtype=np.float32))
    assert fake.calls <= 12, f"divergent drift burned {fake.calls} checks"
    kinds = [a["correction_type"] for a in applied]
    assert "emergency_hold_uncorrectable" in kinds, kinds
    assert float(np.max(np.abs(corrected - np.zeros((6, 2))))) < 1e-9
    print("  [PASS] divergent drift cycle breaks early")


def test_stagnation_breaks_early():
    """PR-1: identical violation sets break to fallback in ~4 checks."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(
        checker, max_iterations=100, params={"group_cap": 0}, on_failure="brake"
    )
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, applied = corrector.correct(fast)
    # Cap 0 = no strategy may apply: sets repeat -> stagnation break
    # after 3 repeats instead of burning 100 iterations.
    assert len(applied) == 1, f"expected single hold entry, got {applied}"
    assert applied[0]["correction_type"] == "emergency_hold_uncorrectable"
    print("  [PASS] Stagnation breaks early to flagged hold")


def test_solver_timeout_is_fail_safe():
    """P-8/PR-3: a timed-out solve is never reported as safe."""
    checker = TrajectoryChecker(_RULES_DIR, timeout_s=1e-9)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    with _forced_timeout():
        is_safe, violations = checker.check(fast)
        assert is_safe is False
        assert any(v["rule"] == SOLVER_TIMEOUT_RULE for v in violations)
        # include_constraints keeps the 3-tuple contract on timeout.
        is_safe3, viols3, constraints = checker.check(
            fast, include_constraints=True
        )
        assert is_safe3 is False
        assert isinstance(constraints, dict)
        assert any(v["rule"] == SOLVER_TIMEOUT_RULE for v in viols3)
    print("  [PASS] solver timeout returns unsafe sentinel")


def test_solver_timeout_terminal_contracts():
    """P-8/PR-3: brake holds (RuntimeError subclass) / raise raises."""
    checker = TrajectoryChecker(_RULES_DIR, timeout_s=1e-9)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    with _forced_timeout():
        brake = TrajectoryCorrector(checker, on_failure="brake")
        corrected, applied = brake.correct(fast)
        assert applied[0]["rule"] == SOLVER_TIMEOUT_RULE
        assert applied[0]["correction_type"] == "emergency_hold_uncorrectable"
        assert np.allclose(corrected[1:], corrected[1])
        assert brake.last_stats["checks"] == 1  # short-circuit, no loops

        raising = TrajectoryCorrector(checker, on_failure="raise")
        try:
            raising.correct(fast)
            raise AssertionError("expected SolverTimeoutError")
        except SolverTimeoutError:
            pass
        assert issubclass(SolverTimeoutError, RuntimeError)

        qp_brake = CorrectorQP(checker, on_failure="brake")
        fixed, entries = qp_brake.correct(fast)
        assert entries[0]["rule"] == SOLVER_TIMEOUT_RULE
        assert qp_brake.last_stats["rounds"] == 0
        qp_raise = CorrectorQP(checker, on_failure="raise")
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
    assert stats["checks"] >= 2
    assert stats["elapsed_ms"] >= 0.0
    assert "speed" in stats["group_counts"]
    qp = CorrectorQP(checker)
    qp.correct(fast)
    assert "rounds" in qp.last_stats
    assert "status" in qp.last_stats
    print("  [PASS] corrector last_stats recorded")


def test_corrector_memoizes_repeated_states():
    """S32: repeated quantized states reuse the cached check verdict."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(
        checker, max_iterations=6, params={"group_cap": 0}, on_failure="brake"
    )
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, applied = corrector.correct(fast)
    assert (
        corrector.last_stats["memo_hits"] >= 2
    ), f"expected repeated-state hits, got {corrector.last_stats}"
    assert applied and applied[0]["correction_type"] == "emergency_hold_uncorrectable"

    # A cache hit must return an independent deep copy (no aliasing).
    memo = {}
    corrector._memo_hits = 0
    first = corrector._check_cached(memo, fast)
    second = corrector._check_cached(memo, fast.copy())
    assert corrector._memo_hits == 1
    assert first[0] == second[0] and first[1] == second[1]
    second[1].append({"rule": "sentinel"})
    third = corrector._check_cached(memo, fast)
    assert all(v["rule"] != "sentinel" for v in third[1])
    print("  [PASS] corrector memoizes repeated states safely")


def test_qp_memoizes_repeated_states():
    """S32: no-op solve rounds reuse the cached re-validation verdict."""

    class _NoopOptimizer:
        def solve(self, trajectory, constraints, params=None):
            return (
                np.array(trajectory, copy=True),
                {"status": "optimal", "iterations": 0},
            )

    checker = TrajectoryChecker(_RULES_DIR)
    qp = CorrectorQP(
        checker,
        optimizer=_NoopOptimizer(),
        max_rounds=3,
        heuristic_fallback=False,
        on_failure="brake",
    )
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    fixed, entries = qp.correct(fast)
    assert (
        qp.last_stats["memo_hits"] >= 2
    ), f"expected repeated-state hits, got {qp.last_stats}"
    # The terminal contract delegates to the heuristic on on_failure
    # 'brake'; the memo must not change that outcome.
    ok, _ = checker.check(fixed)
    assert ok and entries, "brake fallback must still repair the plan"
    print("  [PASS] QP memoizes repeated solve states")


def test_corrector_trace_records_iterations():
    """S34 Phase 0: opt-in per-iteration trace with profile snapshots."""
    checker = TrajectoryChecker(_RULES_DIR, profile=True)
    corrector = TrajectoryCorrector(checker, record_trace=True)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrector.correct(fast)
    trace = corrector.last_trace
    assert trace, "expected trace entries"
    first = trace[0]
    assert first["iteration"] == 0 and first["phase"] == "heuristic"
    assert "check_ms" in first and first["check_ms"] >= 0.0
    applied = [e for e in trace if e.get("groups")]
    assert applied, f"expected an applied-group entry, got {trace}"
    entry = applied[0]
    assert entry["dirty_from"] is not None
    assert any(g["rule"] == "speed_limit" for g in entry["groups"])
    assert all(
        {"group", "rule", "time", "delta_m"} <= set(g) for g in entry["groups"]
    )
    # Iteration 0 re-checks the unchanged trajectory (content memo
    # hit, no fresh profile); the pre-loop entry carries the profile.
    profiled = [
        e for e in trace if e.get("profile", {}).get("ground", 0.0) > 0.0
    ]
    assert profiled, f"expected a profiled check entry, got {trace}"

    # The final verification check is traced on the non-converging path.
    stuck = TrajectoryCorrector(
        checker,
        params={"group_cap": 0},
        on_failure="brake",
        record_trace=True,
    )
    stuck.correct(fast)
    assert stuck.last_trace[-1]["final"] is True
    print("  [PASS] Corrector trace records iterations and groups")


def test_corrector_trace_off_by_default():
    """S34 Phase 0: tracing is opt-in and costs nothing when off."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    assert corrector.record_trace is False
    assert corrector.last_trace == []
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrector.correct(fast)
    assert corrector.last_trace == []

    qp = CorrectorQP(checker)
    assert qp.record_trace is False and qp.last_trace == []
    qp.correct(fast)
    assert qp.last_trace == []
    print("  [PASS] Trace is off by default for both engines")


def test_qp_trace_records_rounds_and_fallback():
    """S34 Phase 0: QP rounds and the fallback share one timeline."""

    class _NoopOptimizer:
        def solve(self, trajectory, constraints, params=None):
            return (
                np.array(trajectory, copy=True),
                {"status": "optimal", "iterations": 0},
            )

    checker = TrajectoryChecker(_RULES_DIR, profile=True)
    qp = CorrectorQP(
        checker,
        optimizer=_NoopOptimizer(),
        max_rounds=3,
        record_trace=True,
    )
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    fixed, entries = qp.correct(fast)
    trace = qp.last_trace
    rounds = [e for e in trace if e["phase"] == "qp_round"]
    assert len(rounds) == 3, f"expected 3 QP rounds, got {rounds}"
    assert all(
        {"solve_ms", "status", "constraint_counts", "revalidate_ms",
         "residual_rules"} <= set(e)
        for e in rounds
    )
    fallback = [e for e in trace if e["phase"] == "fallback"]
    assert fallback, "fallback trace entries must be merged into the QP timeline"
    assert all(
        e["original_phase"] in {"heuristic", "early_gate"} for e in fallback
    )
    ok, _ = checker.check(fixed)
    assert ok and entries, "heuristic fallback must still repair the plan"

    brake = CorrectorQP(
        checker,
        optimizer=_NoopOptimizer(),
        max_rounds=1,
        heuristic_fallback=False,
        on_failure="brake",
        record_trace=True,
    )
    brake.correct(fast)
    assert any(e["phase"] == "fallback" for e in brake.last_trace), (
        "on_failure='brake' terminal path must also merge the trace"
    )
    print("  [PASS] QP trace merges rounds and fallback phases")


class _FakeGateIndex:
    def __init__(self, distance=20.0, width=4.0):
        self.distance = distance
        self.width = width
        self.n_segments = 1

    def nearest_centerline_distance(self, point):
        return self.distance, self.width


_GATE_VIOLATIONS = [
    {"rule": "lane_keeping", "vehicle": "ego", "time": 0, "type": "violation"},
    {"rule": "lane_keeping", "vehicle": "ego", "time": 1, "type": "violation"},
    {"rule": "lane_keeping", "vehicle": "ego", "time": 2, "type": "violation"},
    {"rule": "collision_avoidance", "vehicle": "ego", "time": 2, "type": "violation"},
]

_GATE_CONSTRAINTS = {
    "v_max": [],
    "v_min": [],
    "x_bounds": [(2, -1000000, -200)],
    "y_bounds": [(2, -200, 200), (2, 250, 1000000)],
    "x_bounds_range": [],
    "y_bounds_range": [],
    "a_max": [],
    "lane_center": [],
}


class _GateChecker:
    """Fake checker returning the boxed-in scene + a lane index."""

    def __init__(self, violations=None, constraints=None, index=None):
        self.violations = (
            _GATE_VIOLATIONS if violations is None else violations
        )
        self.constraints = (
            _GATE_CONSTRAINTS if constraints is None else constraints
        )
        self.index = index or _FakeGateIndex()

    def check(self, trajectory, **kwargs):
        if kwargs.get("include_constraints"):
            return (
                False,
                copy.deepcopy(self.violations),
                copy.deepcopy(self.constraints),
            )
        return False, copy.deepcopy(self.violations)

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory

    def lane_index_for(self, map_data):
        return self.index


_CURVED_MAP = {
    "lanes": {
        "c1": [
            {"x1": -10.0, "y1": 0.0, "x2": 0.0, "y2": 0.0},
            {"x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 6.0},
        ]
    },
    "lane_width": {"c1": 4.0},
}


def test_early_gate_decision_conditions():
    """S34: Pattern A (boxed-in) and Pattern B (off-road) are disjunctive."""
    from lane_index import LaneIndex

    traj = np.zeros((4, 2), dtype=np.float32)
    # Pattern A: disable Pattern B with a 6.0x ratio.
    boxed = early_gate_decision(
        _GateChecker(),
        traj,
        _GATE_VIOLATIONS,
        _GATE_CONSTRAINTS,
        {"off_road_ratio": 6.0},
    )
    assert boxed["triggered"] is True, boxed
    assert boxed["pattern"] == "boxed_in" and boxed["t"] == 2
    assert "collision_avoidance" in boxed["residual_rules"]

    # Pattern B: sustained lane_keeping + ratio above the threshold.
    off_road = early_gate_decision(
        _GateChecker(),
        traj,
        _GATE_VIOLATIONS,
        {},
        {"off_road_ratio": 1.0},
    )
    assert off_road["triggered"] is True
    assert off_road["pattern"] == "off_road_start"
    assert np.isclose(off_road["off_road"]["ratio0"], 5.0)

    # Ratio below the 1.0x knee: neither pattern applies.
    low_ratio = early_gate_decision(
        _GateChecker(index=_FakeGateIndex(distance=2.0, width=4.0)),
        traj,
        _GATE_VIOLATIONS,
        {},
        {"off_road_ratio": 1.0},
    )
    assert not low_ratio["triggered"]
    assert low_ratio["reason"] == "off_road_ratio_low"

    disabled = early_gate_decision(
        _GateChecker(),
        traj,
        _GATE_VIOLATIONS,
        _GATE_CONSTRAINTS,
        {"early_gate_enabled": False},
    )
    assert not disabled["triggered"] and disabled["reason"] == "disabled"

    # Open lateral interval defeats Pattern A; no sustained violation
    # defeats Pattern B.
    no_lk0 = [
        v
        for v in _GATE_VIOLATIONS
        if not (v["rule"] == "lane_keeping" and v["time"] == 0)
    ]
    open_y = dict(_GATE_CONSTRAINTS)
    open_y["y_bounds"] = [(2, -1000000, 1000000)]
    lateral_open = early_gate_decision(
        _GateChecker(violations=no_lk0),
        traj,
        no_lk0,
        open_y,
        {"off_road_ratio": 6.0},
    )
    assert not lateral_open["triggered"]

    timeout = early_gate_decision(
        _GateChecker(),
        traj,
        _GATE_VIOLATIONS
        + [{"rule": SOLVER_TIMEOUT_RULE, "vehicle": "ego", "time": 1}],
        _GATE_CONSTRAINTS,
        {},
    )
    assert not timeout["triggered"] and timeout["reason"] == "solver_timeout"

    only_lane = [
        v
        for v in _GATE_VIOLATIONS
        if not (v["rule"] == "lane_keeping" and v["time"] == 2)
    ]
    no_residual = early_gate_decision(
        _GateChecker(violations=only_lane),
        traj,
        only_lane,
        _GATE_CONSTRAINTS,
        {"off_road_ratio": 6.0},
    )
    assert not no_residual["triggered"]

    # Curved connector / lane transition: a small off-segment start is
    # recoverable and must not trip Pattern B at the 1.0x knee.
    curved_checker = _GateChecker(
        constraints={}, index=LaneIndex(_CURVED_MAP)
    )
    near_lane = np.array(
        [[0.0, 1.5], [2.0, 1.2], [4.0, 2.4], [6.0, 3.6]],
        dtype=np.float32,
    )
    recoverable = early_gate_decision(
        curved_checker,
        near_lane,
        _GATE_VIOLATIONS,
        {},
        {"off_road_ratio": 1.0},
    )
    assert not recoverable["triggered"], recoverable
    # A true off-road start (1.5 lane widths) must trip.
    far = np.array(
        [[0.0, 6.0], [2.0, 6.0], [4.0, 6.0], [6.0, 6.0]],
        dtype=np.float32,
    )
    true_off = early_gate_decision(
        curved_checker,
        far,
        _GATE_VIOLATIONS,
        {},
        {"off_road_ratio": 1.0},
    )
    assert true_off["triggered"] is True
    assert true_off["pattern"] == "off_road_start"
    print("  [PASS] Early gate: boxed-in OR off-road proof patterns")


def test_early_gate_heuristic_terminal():
    """S34: the gate short-circuits to the on_failure contract."""
    traj = np.zeros((4, 2), dtype=np.float32)
    brake = TrajectoryCorrector(
        _GateChecker(), on_failure="brake", record_trace=True
    )
    corrected, applied = brake.correct(traj)
    assert brake.last_stats["checks"] == 1
    assert applied[0]["correction_type"] == "emergency_hold_uncorrectable"
    assert np.allclose(corrected[1:], corrected[1])
    assert any(e["phase"] == "early_gate" for e in brake.last_trace)

    raising = TrajectoryCorrector(_GateChecker(), on_failure="raise")
    try:
        raising.correct(traj)
        raise AssertionError("expected RuntimeError from the early gate")
    except RuntimeError as exc:
        assert "early gate" in str(exc)

    escape = TrajectoryCorrector(
        _GateChecker(),
        max_iterations=1,
        params={"early_gate_enabled": False},
        on_failure="raise",
    )
    try:
        escape.correct(traj)
        raise AssertionError("expected RuntimeError after the fixpoint")
    except RuntimeError:
        pass
    assert escape.last_stats["checks"] > 1, "disabled gate must run the fixpoint"
    print("  [PASS] Early gate honors raise/brake and the escape hatch")


def test_early_gate_qp_skips_rounds():
    """S34: QP skips rounds when the gate proves infeasibility."""

    class _CountingOptimizer:
        def __init__(self):
            self.calls = 0

        def solve(self, trajectory, constraints, params=None):
            self.calls += 1
            return (
                np.array(trajectory, copy=True),
                {"status": "optimal", "iterations": 0},
            )

    traj = np.zeros((4, 2), dtype=np.float32)
    optimizer = _CountingOptimizer()
    qp = CorrectorQP(
        _GateChecker(),
        optimizer=optimizer,
        max_rounds=3,
        heuristic_fallback=False,
        on_failure="brake",
        record_trace=True,
    )
    corrected, applied = qp.correct(traj)
    assert optimizer.calls == 0, "gate must skip QP solve rounds"
    assert qp.last_stats["rounds"] == 0
    assert qp.last_stats["status"] == "early_gate"
    assert applied[0]["correction_type"] == "emergency_hold_uncorrectable"
    assert any(e["phase"] == "early_gate" for e in qp.last_trace)

    optimizer2 = _CountingOptimizer()
    no_gate = CorrectorQP(
        _GateChecker(),
        optimizer=optimizer2,
        max_rounds=1,
        heuristic_fallback=False,
        on_failure="brake",
        early_gate_enabled=False,
    )
    no_gate.correct(traj)
    assert optimizer2.calls >= 1, "disable must preserve the QP solve path"
    print("  [PASS] QP gate skips solve rounds; disable restores them")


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
    test_corrector_memoizes_repeated_states()
    test_qp_memoizes_repeated_states()
    test_corrector_trace_records_iterations()
    test_corrector_trace_off_by_default()
    test_qp_trace_records_rounds_and_fallback()
    test_early_gate_decision_conditions()
    test_early_gate_heuristic_terminal()
    test_early_gate_qp_skips_rounds()


def test_lane_change_abort_strategy():
    """S36: the abort strategy pulls the tail toward the origin lane."""
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(
        checker,
        params={"lane_change_abort_enabled": True, "frenet_repair_enabled": False},
    )
    map_data = {
        "lanes": {
            "l1": [{"x1": -20.0, "y1": 0.0, "x2": 60.0, "y2": 0.0}],
            "l2": [{"x1": -20.0, "y1": 4.0, "x2": 60.0, "y2": 4.0}],
        },
        "lane_width": {"l1": 4.0, "l2": 4.0},
    }
    trajectory = np.array(
        [[0, 0], [5, 0], [10, 3], [15, 4], [20, 4], [25, 4]],
        dtype=np.float32,
    )
    corrected, kind = corrector._correct_lane_change_abort(
        trajectory.copy(), 2, map_data=map_data
    )
    assert kind == "abort_lane_change_to_origin_lane"
    assert abs(float(corrected[2, 1])) < abs(float(trajectory[2, 1]))
    print("  [PASS] lane-change abort strategy")


class _DampingChecker:
    """Fake checker whose y=0 verdict alternates long -> lane (S35)."""

    def __init__(self, safe_lo=0.85, safe_hi=0.95, width=2.0):
        self.safe_lo = safe_lo
        self.safe_hi = safe_hi
        self.width = width
        self._index = _FakeGateIndex(width=width)

    def _empty_constraints(self):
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
        y = float(trajectory[1, 1])
        if self.safe_lo <= y <= self.safe_hi:
            if kwargs.get("include_constraints"):
                return True, [], self._empty_constraints()
            return True, []
        rule = (
            "longitudinal_clearance"
            if y < self.safe_lo
            else "lane_keeping"
        )
        violations = [
            {"rule": rule, "vehicle": "ego", "time": 1, "type": "violation"}
        ]
        if kwargs.get("include_constraints"):
            return False, violations, self._empty_constraints()
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory

    def lane_index_for(self, map_data):
        return self._index


class _UnknownNoopChecker:
    """Fake checker that always reports an uncorrectable unknown rule."""

    def check(self, trajectory, **kwargs):
        violations = [
            {
                "rule": "future_unknown_rule",
                "vehicle": "ego",
                "time": 1,
                "type": "violation",
            }
        ]
        if kwargs.get("include_constraints"):
            return False, violations, {}
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory


def test_convergence_damping_default_and_disable_path():
    """S35: damping is on by default; False reproduces S34 behavior."""
    assert DEFAULT_PARAMS["convergence_damping_enabled"] is True
    checker = TrajectoryChecker(_RULES_DIR)
    corrector = TrajectoryCorrector(checker)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    corrected, _ = corrector.correct(fast)
    assert checker.check(corrected)[0]
    assert (
        corrector.last_stats["real_checks"]
        == corrector.last_stats["checks"]
        - corrector.last_stats["memo_hits"]
    )
    escaped = TrajectoryCorrector(
        checker, params={"convergence_damping_enabled": False}
    )
    escaped.correct(fast)
    assert escaped.last_stats["damping"]["joint_steps"] == 0
    assert escaped.last_stats["damping"]["accelerated"] == 0


def test_triangle_damping_terminates_oscillation():
    """S35: cycle-2 triangle detection replaces the ping-pong step."""
    checker = _DampingChecker()
    traj = np.zeros((4, 2), dtype=np.float32)
    params = {
        "convergence_damping_enabled": True,
        "early_gate_enabled": False,
        "lateral_shift_m": 2.0,
        "max_step_m": 6.0,
    }
    damped = TrajectoryCorrector(
        checker, max_iterations=20, params=params
    )
    history = [
        {
            "group": "collision",
            "rule": "longitudinal_clearance",
            "time": 1,
            "sign": 1.0,
            "dx": 0.0,
            "dy": 2.0,
        },
        {
            "group": "lane",
            "rule": "lane_keeping",
            "time": 1,
            "sign": -1.0,
            "dx": 0.0,
            "dy": -2.0,
        },
        {
            "group": "collision",
            "rule": "longitudinal_clearance",
            "time": 1,
            "sign": 1.0,
            "dx": 0.0,
            "dy": 2.0,
        },
    ]
    corrected, record = damped._joint_damping_step(traj.copy(), 1, history, {})
    assert record["rule"] == "joint_triangle_projection"
    assert corrected[0, 1] == 0.0
    assert corrected[1, 1] != traj[1, 1]

    seen = {}
    first = damped._triangle_match(history, 1.0, 3, seen)
    assert first is None
    second = damped._triangle_match(history, 3.0, 3, seen)
    assert second is not None and second["time"] == 1


def test_noop_guard_breaks_unknown_group_churn():
    """S35: two consecutive no-ops stop an unknown-rule loop early."""
    checker = _UnknownNoopChecker()
    traj = np.zeros((4, 2), dtype=np.float32)
    corrector = TrajectoryCorrector(
        checker,
        max_iterations=50,
        params={
            "convergence_damping_enabled": True,
            "early_gate_enabled": False,
            "noop_break_after": 2,
        },
    )
    try:
        corrector.correct(traj)
    except RuntimeError:
        pass
    else:
        raise AssertionError("unknown no-op loop should exhaust")
    stats = corrector.last_stats
    assert stats["damping"]["noop_breaks"] == 1, stats
    assert stats["checks"] <= 4, stats


def test_step_accel_scale_caps_and_resets():
    """S35: repeated signed corrections accelerate up to the cap."""
    checker = _DampingChecker()
    corrector = TrajectoryCorrector(
        checker,
        params={
            "convergence_damping_enabled": True,
            "step_accel_gain": 0.5,
            "step_accel_max": 2.0,
        },
    )
    sig = frozenset({("cut_in", "", "", 1)})
    history = [
        {"time": 1, "group": "collision", "rule": "cut_in", "sign": 1.0},
        {"time": 1, "group": "collision", "rule": "cut_in", "sign": 1.0},
        {"time": 1, "group": "collision", "rule": "cut_in", "sign": 1.0},
    ]
    assert corrector._accel_scale(history, 1, sig, sig) == 2.0
    other = frozenset({("lane_keeping", "", "", 1)})
    assert corrector._accel_scale(history, 1, other, sig) == 1.0


class _StaticT0StateChecker:
    """Reports only an immutable T=0 collision (pinned start pose)."""

    def check(self, trajectory, **kwargs):
        violations = [
            {
                "rule": "collision_avoidance",
                "vehicle": "ego",
                "vehicle2": "vehicle_0",
                "time": 0,
                "type": "violation",
            }
        ]
        if kwargs.get("include_constraints"):
            return False, violations, {}
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory


class _HazardOnlyChecker:
    """Reports only an externally caused hazard (no ego plan defect)."""

    def check(self, trajectory, **kwargs):
        violations = [
            {
                "rule": "cut_in",
                "vehicle": "vehicle_0",
                "time": 1,
                "type": "hazard",
            }
        ]
        if kwargs.get("include_constraints"):
            return False, violations, {}
        return False, violations

    def get_safe_trajectory(self, trajectory, **kwargs):
        return trajectory


def test_static_t0_state_finding_does_not_hold():
    """S39: a pinned T=0 collision is reported, not 'corrected' by a hold."""
    traj = np.zeros((4, 2), dtype=np.float32)
    corrector = TrajectoryCorrector(
        _StaticT0StateChecker(),
        max_iterations=5,
        on_failure="brake",
        params={"early_gate_enabled": False, "convergence_damping_enabled": False},
    )
    corrected, applied = corrector.correct(traj.copy())
    kinds = [a["correction_type"] for a in applied]
    assert "emergency_hold_uncorrectable" not in kinds, kinds
    np.testing.assert_array_equal(corrected, traj)
    assert corrector.last_stats["anchor"]["start_state_uncorrectable"] is True
    assert corrector.last_stats["anchor"]["t0_static_remaining"] == [
        "collision_avoidance"
    ]


def test_hazard_findings_are_reported_not_held():
    """S39: exogenous hazards do not drive the fixpoint or the fallback."""
    traj = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    corrector = TrajectoryCorrector(
        _HazardOnlyChecker(),
        max_iterations=5,
        on_failure="brake",
        params={"early_gate_enabled": False, "convergence_damping_enabled": False},
    )
    corrected, applied = corrector.correct(traj.copy())
    kinds = [a["correction_type"] for a in applied]
    assert "emergency_hold_uncorrectable" not in kinds, kinds
    np.testing.assert_array_equal(corrected, traj)
    assert any(a["rule"] == "cut_in" for a in applied), applied


def test_collision_uses_asp_y_bound_side():
    """S39: the one-sided ASP Y corridor picks the shift direction."""
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.zeros((4, 2), dtype=np.float32)
    corrector._damping_constraints = {
        "y_bounds": [(2, 300.0, 1000000.0)]
    }
    out, kind = corrector._correct_collision(traj.copy(), 2)
    assert kind.startswith("lateral_shift"), kind
    assert out[2, 1] > 0.0
    corrector._damping_constraints = {
        "y_bounds": [(2, -1000000.0, -300.0)]
    }
    out, kind = corrector._correct_collision(traj.copy(), 2)
    assert kind.startswith("lateral_shift"), kind
    assert out[2, 1] < 0.0


def test_collision_uses_asp_x_holdback():
    """S39: an upper X bound holds ego short of an ahead threat."""
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    corrector._damping_constraints = {
        "x_bounds": [(2, -1000000.0, 100.0)]
    }
    out, kind = corrector._correct_collision(traj.copy(), 2)
    assert kind == "collision_hold_back", kind
    np.testing.assert_array_equal(out[2:], np.array([[1.0, 0.0], [1.0, 0.0]]))


def test_collision_uses_asp_x_forward_bound():
    """S39: a lower X bound opens the gap to a behind threat."""
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    corrector._damping_constraints = {
        "x_bounds": [(2, 400.0, 1000000.0)]
    }
    out, kind = corrector._correct_collision(traj.copy(), 2)
    assert kind.startswith("longitudinal_shift"), kind
    assert out[2, 0] == 4.0
    assert out[2, 1] == 0.0


def test_collision_picks_clear_side_without_hint():
    """S39: with no emitted bound, shift away from the tracked agent."""
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    agent = np.array([[0.5, 3.0], [1.5, 3.0], [2.5, 3.0], [3.5, 3.0]])
    out, kind = corrector._correct_collision(
        traj.copy(), 1, other_vehicles=[agent]
    )
    assert kind.startswith("lateral_shift"), kind
    assert np.all(out[1:, 1] < 0.0), out


def test_interstep_collision_ignores_stale_asp_bounds():
    """S39: interstep findings have no ASP bounds of their own."""
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.zeros((4, 2), dtype=np.float32)
    corrector._damping_constraints = {
        "y_bounds": [(1, 500.0, 1000000.0)]
    }
    corrector._current_violation = {
        "rule": "collision_avoidance",
        "time": 1,
        "source": "interstep",
    }
    out, kind = corrector._correct_collision(traj.copy(), 1)
    assert kind.startswith("lateral_shift"), kind
    assert abs(out[1, 1] - 2.0) < 1e-9


def test_lane_change_gap_uses_slowdown():
    """S39: R2.2 gap findings slow down instead of freezing the tail."""
    from correction_strategies import strategy_for

    assert strategy_for("unsafe_lane_change_gap")[0] == "follow"
    corrector = TrajectoryCorrector(TrajectoryChecker(_RULES_DIR))
    traj = np.array([[0, 0], [2, 0], [4, 0], [6, 0]], dtype=np.float32)
    out, info = corrector._apply_correction(
        traj.copy(), {"rule": "unsafe_lane_change_gap", "time": 2}
    )
    assert info["correction_type"].startswith("velocity_reduction"), info
    assert out[2, 0] < traj[2, 0]


class _CountingChecker:
    """Duck-typed checker wrapper that counts real check() calls."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0
        self.last_profile = {}

    def check(self, trajectory, **kwargs):
        self.calls += 1
        result = self.inner.check(trajectory, **kwargs)
        self.last_profile = getattr(self.inner, "last_profile", {})
        return result

    def __getattr__(self, name):
        return getattr(self.inner, name)


class _NoopOptimizer:
    def solve(self, trajectory, constraints, params=None):
        return (
            np.array(trajectory, copy=True),
            {"status": "optimal", "iterations": 0},
        )


def test_prechecked_trajectory_parity_and_plain_seed():
    """Prechecked 3-tuple skips the initial check and seeds the plain key."""
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    base_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    base = TrajectoryCorrector(base_checker, record_trace=True)
    base_fixed, base_applied = base.correct(fast)
    base_stats = dict(base.last_stats)

    pre_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    prechecked = pre_checker.inner.check(fast, include_constraints=True)
    assert len(prechecked) == 3
    pre = TrajectoryCorrector(pre_checker, record_trace=True)
    pre_fixed, pre_applied = pre.correct(fast, prechecked=prechecked)

    np.testing.assert_array_equal(pre_fixed, base_fixed)
    assert pre_applied == base_applied
    assert pre_checker.calls == base_checker.calls - 1
    assert pre.last_stats["checks"] == base_stats["checks"]
    assert pre.last_stats["real_checks"] == base_stats["real_checks"] - 1
    assert pre.last_stats["memo_hits"] == base_stats["memo_hits"] + 1

    def _heuristic(trace):
        return [e for e in trace if e.get("phase") == "heuristic"]

    base_entries = _heuristic(base.last_trace)
    pre_entries = _heuristic(pre.last_trace)
    assert base_entries and len(pre_entries) == len(base_entries)
    assert base_entries[0]["memo"] is False
    assert pre_entries[0]["memo"] is True
    # The plain 2-tuple key is seeded exactly as the early gate does:
    # every later loop memo hit matches the un-injected path.
    assert [e["memo"] for e in pre_entries[1:]] == [
        e["memo"] for e in base_entries[1:]
    ]


def test_prechecked_plain_two_tuple_injection_skips_initial_check():
    """Plain 2-tuple injection works when constraints are not requested."""
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    params = {
        "early_gate_enabled": False,
        "convergence_damping_enabled": False,
    }
    base_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    base = TrajectoryCorrector(base_checker, params=params)
    base_fixed, base_applied = base.correct(fast)

    pre_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    prechecked = pre_checker.inner.check(fast)
    assert len(prechecked) == 2
    pre = TrajectoryCorrector(pre_checker, params=params)
    pre_fixed, pre_applied = pre.correct(fast, prechecked=prechecked)

    np.testing.assert_array_equal(pre_fixed, base_fixed)
    assert pre_applied == base_applied
    assert pre_checker.calls == base_checker.calls - 1
    assert pre.last_stats["real_checks"] == base.last_stats["real_checks"] - 1
    assert pre.last_stats["memo_hits"] == base.last_stats["memo_hits"] + 1


def test_prechecked_early_gate_uses_zero_real_checks():
    """A constrained prechecked result drives the gate without re-checking."""
    traj = np.zeros((4, 2), dtype=np.float32)
    prechecked = _GateChecker().check(traj, include_constraints=True)

    base = TrajectoryCorrector(
        _CountingChecker(_GateChecker()),
        on_failure="brake",
        record_trace=True,
    )
    base_fixed, base_applied = base.correct(traj)

    counted = _CountingChecker(_GateChecker())
    pre = TrajectoryCorrector(
        counted, on_failure="brake", record_trace=True
    )
    pre_fixed, pre_applied = pre.correct(traj, prechecked=prechecked)

    assert counted.calls == 0
    assert pre.last_stats["checks"] == 1
    assert pre.last_stats["memo_hits"] == 1
    assert pre.last_stats["real_checks"] == 0
    np.testing.assert_array_equal(pre_fixed, base_fixed)
    assert pre_applied == base_applied
    assert any(e["phase"] == "early_gate" for e in pre.last_trace)


def test_qp_fallback_prechecked_parity_and_fewer_checks():
    """QP fallback does not re-run the identical initial check (both paths)."""
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )

    base_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    base_heur = TrajectoryCorrector(base_checker)
    base_fixed, base_entries = base_heur.correct(fast)
    base_stats = dict(base_heur.last_stats)

    qp_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    qp = CorrectorQP(
        qp_checker, optimizer=_NoopOptimizer(), max_rounds=1
    )
    fixed, entries = qp.correct(fast)
    np.testing.assert_array_equal(fixed, base_fixed)
    assert entries[0]["rule"] == "qp_optimization"
    assert entries[1:] == base_entries
    assert qp_checker.calls == base_checker.calls
    fallback = qp.last_stats["fallback"]
    assert fallback["checks"] == base_stats["checks"]
    assert fallback["real_checks"] == base_stats["real_checks"] - 1
    assert fallback["memo_hits"] == base_stats["memo_hits"] + 1

    brake_base_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    brake_base = TrajectoryCorrector(
        brake_base_checker, on_failure="brake"
    )
    brake_fixed, brake_entries = brake_base.correct(fast)
    brake_checker = _CountingChecker(TrajectoryChecker(_RULES_DIR))
    qp_brake = CorrectorQP(
        brake_checker,
        optimizer=_NoopOptimizer(),
        max_rounds=1,
        heuristic_fallback=False,
        on_failure="brake",
    )
    fixed_brake, entries_brake = qp_brake.correct(fast)
    np.testing.assert_array_equal(fixed_brake, brake_fixed)
    assert entries_brake == brake_entries
    assert brake_checker.calls == brake_base_checker.calls
    brake_fallback = qp_brake.last_stats["fallback"]
    assert brake_fallback["real_checks"] == (
        brake_base.last_stats["real_checks"] - 1
    )
    assert brake_fallback["memo_hits"] == (
        brake_base.last_stats["memo_hits"] + 1
    )


def test_qp_fallback_prechecked_preserves_raw_constraints_for_gate():
    """QP's bounds filter must not leak into the fallback's prechecked gate."""
    traj = np.zeros((4, 2), dtype=np.float32)
    violations = [
        {"rule": "lane_keeping", "vehicle": "ego", "time": 2, "type": "violation"},
        {
            "rule": "collision_avoidance",
            "vehicle": "ego",
            "time": 2,
            "type": "violation",
        },
    ]
    base_checker = _CountingChecker(_GateChecker(violations=violations))
    base = TrajectoryCorrector(base_checker, on_failure="brake")
    base_fixed, base_applied = base.correct(traj)

    qp_checker = _CountingChecker(_GateChecker(violations=violations))
    qp = CorrectorQP(
        qp_checker,
        optimizer=_NoopOptimizer(),
        max_rounds=1,
        heuristic_fallback=False,
        on_failure="brake",
        bounds="caps",
    )
    fixed, applied = qp.correct(traj)

    np.testing.assert_array_equal(fixed, base_fixed)
    assert applied == base_applied
    assert applied[-1]["correction_type"] == "emergency_hold_uncorrectable"
    assert qp_checker.calls == base_checker.calls
    fallback = qp.last_stats["fallback"]
    assert fallback["checks"] == base.last_stats["checks"] == 1
    assert fallback["memo_hits"] == 1
    assert fallback["real_checks"] == 0


def _s5_like_lateral_clearance_case():
    """S5-like plan: one lateral_clearance finding at T=1, high speed."""
    ego = np.array([[5 * t, 0.0] for t in range(6)], dtype=np.float32)
    other = np.tile([9.9, 0.9], (6, 1)).astype(np.float32)
    map_data = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 1.5},
    }
    return ego, other, map_data


def test_lateral_clearance_hold_policy_default_off():
    """Policy is opt-in: default still applies the legacy lateral shift."""
    checker = TrajectoryChecker(_RULES_DIR)
    ego, other, map_data = _s5_like_lateral_clearance_case()
    ok, violations = checker.check(
        ego, map_data=map_data, other_vehicles=[other]
    )
    assert not ok and [(v["rule"], v["time"]) for v in violations] == [
        ("lateral_clearance", 1)
    ], violations

    corrector = TrajectoryCorrector(checker, on_failure="brake")
    assert not corrector.params.get("lateral_clearance_hold_enabled", False)
    corrected, applied = corrector.correct(
        ego.copy(), map_data=map_data, other_vehicles=[other]
    )
    v_target = float(np.linalg.norm(corrected[-1] - corrected[-2]))
    assert v_target > 1.0, "default path must remain unchanged (lateral shift)"
    assert any(
        a["correction_type"].startswith("lateral_shift")
        for a in applied
    ), applied
    assert checker.check(
        corrected, map_data=map_data, other_vehicles=[other]
    )[0]


def test_lateral_clearance_hold_policy_heuristic_holds():
    """Enabled policy: lateral_clearance@1 yields zero-speed hold."""
    checker = TrajectoryChecker(_RULES_DIR)
    ego, other, map_data = _s5_like_lateral_clearance_case()
    corrector = TrajectoryCorrector(
        checker,
        on_failure="brake",
        params={"lateral_clearance_hold_enabled": True},
    )
    corrected, applied = corrector.correct(
        ego.copy(), map_data=map_data, other_vehicles=[other]
    )
    np.testing.assert_allclose(corrected[0], ego[0])
    np.testing.assert_allclose(corrected[1:], np.zeros((5, 2)), atol=1e-6)
    v_target = float(np.linalg.norm(corrected[-1] - corrected[-2]))
    assert v_target == 0.0, f"held plan must have v_target 0, got {v_target}"
    assert any(
        a["rule"] == "lateral_clearance"
        and a["correction_type"] == "lateral_clearance_hold"
        for a in applied
    ), applied
    assert checker.check(
        corrected, map_data=map_data, other_vehicles=[other]
    )[0]


def test_lateral_clearance_hold_policy_ignores_unrelated_rules():
    """Enabled policy has no effect on non-lateral_clearance rules."""
    checker = TrajectoryChecker(_RULES_DIR)
    fast = np.array(
        [[0, 0], [20, 0], [40, 0], [60, 0], [80, 0], [100, 0]],
        dtype=np.float32,
    )
    default = TrajectoryCorrector(checker, on_failure="brake")
    enabled = TrajectoryCorrector(
        checker,
        on_failure="brake",
        params={"lateral_clearance_hold_enabled": True},
    )
    base_out, base_applied = default.correct(fast.copy())
    enabled_out, enabled_applied = enabled.correct(fast.copy())
    np.testing.assert_allclose(enabled_out, base_out)
    assert [
        (a["rule"], a["correction_type"]) for a in enabled_applied
    ] == [
        (a["rule"], a["correction_type"]) for a in base_applied
    ]
    assert any(a["rule"] == "speed_limit" for a in enabled_applied)
    assert not any(
        a["correction_type"] == "lateral_clearance_hold"
        for a in enabled_applied
    )

    # Other collision rules still use the normal lateral-shift strategy.
    corrector = TrajectoryCorrector(
        checker, params={"lateral_clearance_hold_enabled": True}
    )
    corrector._current_violation = {
        "rule": "collision_avoidance",
        "time": 1,
    }
    corrector._damping_constraints = {
        "y_bounds": [(1, 300.0, 1000000.0)]
    }
    out, kind = corrector._correct_collision(
        np.zeros((4, 2), dtype=np.float32), 1
    )
    assert kind.startswith("lateral_shift"), kind
    assert out[1, 1] > 0.0

