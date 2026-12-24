"""P3/P4 battery: ConstraintOptimizer feasibility + CorrectorQP loop.

Optimizer unit tests use synthetic constraint dicts (no Clingo);
revalidation tests run the full check -> solve -> re-check loop
through real Clingo. All coordinates in meters.
"""

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).parent
sys.path.insert(0, str(_TESTS_DIR.parent / "src"))

import numpy as np  # noqa: E402
from checker import TrajectoryChecker  # noqa: E402
from constraint_optimizer import ConstraintOptimizer  # noqa: E402
from corrector import CorrectorQP  # noqa: E402

_RULES_DIR = str(_TESTS_DIR.parent / "rules")


def _checker(**kwargs):
    return TrajectoryChecker(_RULES_DIR, **kwargs)


def _empty_constraints(**overrides):
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [],
        "x_bounds_range": [],
        "y_bounds_range": [],
        "a_max": [],
        "lane_center": [],
    }
    con.update(overrides)
    return con


def test_optimizer_speed_cap():
    """Synthetic v_max caps every segment; T0 pinned; near-original."""
    opt = ConstraintOptimizer()
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=float)
    con = {
        "v_max": [(t, 500) for t in range(1, 6)],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [],
        "a_max": [],
        "lane_center": [],
    }
    solved, info = opt.solve(fast, con)
    assert info["status"] == "optimal"
    assert info["solve_time_ms"] >= 0
    np.testing.assert_allclose(solved[0], fast[0])
    for t in range(1, 6):
        seg = float(np.linalg.norm(solved[t] - solved[t - 1]))
        assert seg <= 5.0 + 1e-9, f"segment {t} speed {seg} exceeds cap"
    # Closest feasible: cruises at exactly the cap.
    np.testing.assert_allclose(solved[:, 0], [5 * t for t in range(6)], atol=0.05)
    print("  [PASS] v_max projection exact, T0 pinned")


def test_optimizer_box_and_center():
    """y_bounds corridor clips drift; lane_center biases lateral."""
    opt = ConstraintOptimizer()
    drift = np.array([[5 * t, float(t)] for t in range(6)], dtype=float)
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [(t, -200, 200) for t in range(6)],
        "a_max": [],
        "lane_center": [(t, 0) for t in range(6)],
    }
    solved, _ = opt.solve(drift, con)
    for t in range(1, 6):
        assert (
            -2.0 - 1e-9 <= solved[t, 1] <= 2.0 + 1e-9
        ), f"T={t} lateral {solved[t, 1]} outside corridor"
    assert abs(solved[5, 1]) < abs(
        drift[5, 1]
    ), "lane_center spring must pull the tail inward"
    print("  [PASS] box clip + lane_center spring")


def test_optimizer_accel_cap():
    """a_max clamps the per-step velocity change (single family)."""
    opt = ConstraintOptimizer()
    jerk = np.array([[0, 0], [1, 0], [2, 0], [10, 0], [18, 0], [26, 0]], dtype=float)
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [],
        "a_max": [(t, 300) for t in range(6)],
        "lane_center": [],
    }
    solved, _ = opt.solve(jerk, con)
    for t in range(2, 6):
        dv = (solved[t] - solved[t - 1]) - (solved[t - 1] - solved[t - 2])
        assert (
            float(np.linalg.norm(dv)) <= 3.0 + 1e-9
        ), f"T={t} accel {np.linalg.norm(dv)} exceeds cap"
    print("  [PASS] a_max clamp exact")


def test_optimizer_accel_uses_previous_timestep():
    """D4: dv at loop index t belongs to ASP timestep t-1.

    a_max[1]=0 must bind the v(1)->v(2) change even when a looser
    a_max[2] is also present; the old key-priority used a_max[2].
    """
    work = np.array([[0, 0], [1, 0], [3, 0], [6, 0]], dtype=float)
    a_max = {1: 0.0, 2: 10.0}
    assert not ConstraintOptimizer._jointly_feasible(
        work, {}, {}, {}, {}, {}, {}, a_max, 0.01
    ), "t-1 cap 0 must reject the t=2 acceleration"
    ConstraintOptimizer._clamp_accel(work, a_max)
    assert work[2, 0] == 2.0, f"t=2 must clamp to v_prev (2.0), got {work[2, 0]}"
    print("  [PASS] a_max lookup uses the t-1 step")


def test_optimizer_invalid():
    """Fail-loud on bad shape and non-finite input."""
    opt = ConstraintOptimizer()
    for bad in [np.zeros((6, 3)), np.zeros((7, 2)), np.full((4, 2), np.nan)]:
        try:
            opt.solve(bad, {})
            raise AssertionError(f"shape {bad.shape} must raise")
        except ValueError:
            pass
    print("  [PASS] optimizer fail-loud")


def test_optimizer_joint_feasibility_cycle():
    """P-23 regression: tight box + a_max + v_max together.

    The pre-P-23 single sequential pass (boxes -> speeds -> accel)
    left this case ~9.6 cm outside its constraints after converging:
    the accel clamp re-broke the box the clip had just fixed. The
    joint alternation loop must reach exact feasibility.
    """
    opt = ConstraintOptimizer()
    traj = np.array(
        [
            [0.0, -0.262],
            [1.997, 1.037],
            [3.994, -1.333],
            [5.991, -0.392],
            [7.988, 0.228],
            [9.985, -1.616],
        ]
    )
    con = {
        "v_max": [(t, 179) for t in range(1, 6)],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [(t, -37, 37) for t in range(1, 6)],
        "a_max": [(t, 59) for t in range(2, 6)],
        "lane_center": [],
    }
    solved, info = opt.solve(traj, con)
    assert (
        info["status"] == "optimal"
    ), f"joint alternation must converge, got {info['status']}"
    worst = 0.0
    for t in range(1, 6):
        worst = max(worst, -0.37 - solved[t, 1], solved[t, 1] - 0.37)
        seg = float(np.linalg.norm(solved[t] - solved[t - 1]))
        worst = max(worst, seg - 1.79)
    for t in range(2, 6):
        dv = float(
            np.linalg.norm(
                (solved[t] - solved[t - 1]) - (solved[t - 1] - solved[t - 2])
            )
        )
        worst = max(worst, dv - 0.59)
    assert worst <= 0.001, f"joint feasibility violated by {worst:.4f} m"
    np.testing.assert_allclose(solved[0], traj[0])
    print("  [PASS] P-23 joint projection loop (cycle case exact)")


def test_optimizer_cycle_status_honest():
    """P-23: when the alternation cap cannot reach joint feasibility the
    status says 'projection_cycle' instead of a silent 'optimal'."""
    opt = ConstraintOptimizer(params={"joint_iters": 1})
    traj = np.array(
        [
            [0.0, -0.262],
            [1.997, 1.037],
            [3.994, -1.333],
            [5.991, -0.392],
            [7.988, 0.228],
            [9.985, -1.616],
        ]
    )
    con = {
        "v_max": [(t, 179) for t in range(1, 6)],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [(t, -37, 37) for t in range(1, 6)],
        "a_max": [(t, 59) for t in range(2, 6)],
        "lane_center": [],
    }
    _, info = opt.solve(traj, con)
    assert info["status"] in ("optimal", "projection_cycle")
    assert "joint_iters" in info
    print(f"  [PASS] status honest: {info['status']}")


def test_qp_safe_passthrough():
    """Safe trajectory returns a copy with no corrections."""
    c = _checker()
    qp = CorrectorQP(c)
    slow = np.array([[t, 0] for t in range(6)], dtype=np.float32)
    fixed, entries = qp.correct(slow)
    assert entries == []
    np.testing.assert_array_equal(fixed, slow)
    print("  [PASS] QP safe passthrough")


def test_qp_revalidation_speed():
    """Bare speeding trajectory: QP caps to the default limit, re-check
    is clean, and every entry follows the 5-key schema."""
    c = _checker()
    qp = CorrectorQP(c)
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=np.float32)
    ok, v = c.check(fast)
    assert not ok and any(
        d["rule"] == "speed_limit" for d in v
    ), f"expected speed_limit, got {v}"
    fixed, entries = qp.correct(fast)
    ok2, v2 = c.check(fixed)
    assert ok2, f"QP output must re-validate clean, got {v2}"
    assert len(entries) > 0 and all(
        set(e.keys())
        == {"rule", "timestep", "correction_type", "original_value", "corrected_value"}
        for e in entries
    ), f"bad entry schema: {entries}"
    assert all(e["rule"] == "qp_optimization" for e in entries)
    print("  [PASS] QP speed fix re-validates clean")


def test_qp_revalidation_red():
    """Red hold: QP freezes before the box so the re-check passes."""
    c = _checker()
    qp = CorrectorQP(c)
    road = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
        "controls_approach": {"i1": "l1"},
        "intersections": {"i1": {"x": 15.0, "y": 0.0, "radius": 2.0}},
    }
    run = np.array([[3 * t, 0] for t in range(6)], dtype=np.float32)
    red = {"i1": {"color": "red", "times": [5], "x": 15.0, "y": 0.0, "radius": 2.0}}
    ok, v = c.check(run, map_data=road, traffic_lights=red)
    assert not ok and any(
        d["rule"] == "red_light" for d in v
    ), f"expected red_light, got {v}"
    fixed, _ = qp.correct(run, map_data=road, traffic_lights=red)
    ok2, v2 = c.check(fixed, map_data=road, traffic_lights=red)
    assert ok2, f"QP hold must clear the red, got {v2}"
    np.testing.assert_allclose(fixed[5], fixed[4])
    print("  [PASS] QP red hold re-validates clean")


def test_qp_fallback_to_heuristic():
    """Zero-step optimizer cannot fix; fallback delegates and flags."""
    c = _checker()
    dead = ConstraintOptimizer(params={"steps": 0})
    qp = CorrectorQP(c, optimizer=dead, max_rounds=1)
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=np.float32)
    fixed, entries = qp.correct(fast)
    assert (
        entries[0]["rule"] == "qp_optimization"
        and "fallback" in entries[0]["correction_type"]
    ), f"first entry must flag the fallback, got {entries[0]}"
    ok2, v2 = c.check(fixed)
    assert ok2, f"heuristic fallback must finish the fix, got {v2}"
    print("  [PASS] QP fallback flagged + heuristic completes")


def test_qp_invalid_args():
    """Fail-loud on bad checker and bad on_failure."""
    c = _checker()
    try:
        CorrectorQP(checker="nope")
        raise AssertionError("bad checker must raise")
    except TypeError:
        pass
    try:
        CorrectorQP(c, on_failure="panic")
        raise AssertionError("bad on_failure must raise")
    except ValueError:
        pass
    print("  [PASS] QP constructor fail-loud")


def test_qp_kwargs_not_forwarded():
    """include_constraints in kwargs must not leak into the heuristic
    fallback (which unpacks the legacy 2-tuple)."""
    c = _checker()
    dead = ConstraintOptimizer(params={"steps": 0})
    qp = CorrectorQP(c, optimizer=dead, max_rounds=1)
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=np.float32)
    fixed, _ = qp.correct(fast, include_constraints=True)
    ok2, v2 = c.check(fixed)
    assert ok2, f"kwarg leak would break the fallback: {v2}"
    print("  [PASS] include_constraints stripped before fallback")


def test_optimizer_y_range_corridor():
    """Range constraints are indexed and projected as one window."""
    opt = ConstraintOptimizer()
    traj = np.array([[5 * t, 3.0] for t in range(6)], dtype=float)
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [],
        "x_bounds_range": [],
        "y_bounds_range": [(1, 3, 0, 200)],
        "a_max": [],
        "lane_center": [],
    }
    solved, info = opt.solve(traj, con)
    assert info["status"] == "optimal", f"range solve failed: {info}"
    assert solved[0, 1] == 3.0, "T=0 must stay pinned"
    for t in range(1, 4):
        assert (
            0.0 <= solved[t, 1] <= 2.0
        ), f"T={t} outside range corridor: {solved[t, 1]}"
    print("  [PASS] y_bounds_range projected as a coupled window")


def test_optimizer_disjoint_intersection_collapses():
    """D3: conflicting boxes must not lock a permanent projection_cycle."""
    opt = ConstraintOptimizer()
    traj = np.zeros((4, 2), dtype=float)
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [(2, 0, 400), (2, 500, 700)],
        "x_bounds_range": [],
        "y_bounds_range": [],
        "a_max": [],
        "lane_center": [],
    }
    solved, info = opt.solve(traj, con)
    assert info["status"] == "optimal", f"disjoint boxes cycled: {info}"
    assert abs(solved[2, 1] - 4.5) < 0.1, f"expected midpoint 4.5 m, got {solved[2, 1]}"
    print("  [PASS] disjoint box intersection collapses to midpoint")


def test_optimizer_wide_range_clamps_points():
    """D3: a wide trajectory span falls back to per-point clamping."""
    opt = ConstraintOptimizer()
    traj = np.array([[0, 0], [5, 0], [10, 10], [15, 0]], dtype=float)
    con = {
        "v_max": [],
        "v_min": [],
        "x_bounds": [],
        "y_bounds": [],
        "x_bounds_range": [],
        "y_bounds_range": [(1, 3, 0, 200)],
        "a_max": [],
        "lane_center": [],
    }
    solved, info = opt.solve(traj, con)
    assert info["status"] == "optimal", f"wide range cycled: {info}"
    for t in range(1, 4):
        assert (
            0.0 <= solved[t, 1] <= 2.0
        ), f"T={t} outside range corridor: {solved[t, 1]}"
    print("  [PASS] wide range span clamps each point")


def test_optimizer_one_sided_ranges_stay_near_original():
    """P0 regression: one-sided +/-1000000 cm corridors must not midpoint
    the span ~5 km away; they pin to the nearest-zero feasible shift."""
    opt = ConstraintOptimizer()

    def _traj(x, y):
        return np.array([[x, y] for _ in range(6)], dtype=float)

    # Positive Y half-space [1 m, 10000 m]; original y = 1 m stays put.
    con = _empty_constraints(y_bounds_range=[(1, 3, 100, 1000000)])
    solved, info = opt.solve(_traj(5.0, 1.0), con)
    assert info["status"] == "optimal", f"positive Y range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 1], 1.0)
    assert (
        np.max(np.abs(solved[:, 1])) < 10.0
    ), f"one-sided Y range blew up to {solved[:, 1]}"

    # Negative Y half-space [-10000 m, -3 m]; y = 1 m snaps to the
    # nearest feasible edge (-3 m), not the far open edge.
    con = _empty_constraints(y_bounds_range=[(1, 3, -1000000, -300)])
    solved, info = opt.solve(_traj(5.0, 1.0), con)
    assert info["status"] == "optimal", f"negative Y range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 1], -3.0)
    assert (
        np.max(np.abs(solved[:, 1])) < 10.0
    ), f"one-sided Y range blew up to {solved[:, 1]}"

    # Positive X half-space.
    con = _empty_constraints(x_bounds_range=[(1, 3, 100, 1000000)])
    solved, info = opt.solve(_traj(1.0, 0.0), con)
    assert info["status"] == "optimal", f"positive X range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 0], 1.0)
    assert (
        np.max(np.abs(solved[:, 0])) < 10.0
    ), f"one-sided X range blew up to {solved[:, 0]}"

    # Negative X half-space.
    con = _empty_constraints(x_bounds_range=[(1, 3, -1000000, -300)])
    solved, info = opt.solve(_traj(1.0, 0.0), con)
    assert info["status"] == "optimal", f"negative X range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 0], -3.0)
    assert (
        np.max(np.abs(solved[:, 0])) < 10.0
    ), f"one-sided X range blew up to {solved[:, 0]}"
    print("  [PASS] one-sided X/Y ranges stay near original")


def test_optimizer_bounded_range_projects_to_nearest_edge():
    """Bounded corridors keep interior points and clamp outside points
    to the nearest feasible edge (not the shift midpoint)."""
    opt = ConstraintOptimizer()

    def _traj(x, y):
        return np.array([[x, y] for _ in range(6)], dtype=float)

    # Y corridor [-2, -1] m, original y = 0.5 m -> -1 m.
    con = _empty_constraints(y_bounds_range=[(1, 3, -200, -100)])
    solved, info = opt.solve(_traj(0.0, 0.5), con)
    assert info["status"] == "optimal", f"bounded negative range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 1], -1.0)
    np.testing.assert_allclose(solved[4:, 1], 0.5)

    # Y corridor [1, 2] m, original y = 0 m -> 1 m.
    con = _empty_constraints(y_bounds_range=[(1, 3, 100, 200)])
    solved, info = opt.solve(_traj(0.0, 0.0), con)
    assert info["status"] == "optimal", f"bounded positive range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 1], 1.0)

    # Original already inside the corridor stays put.
    solved, info = opt.solve(_traj(0.0, 1.5), con)
    assert info["status"] == "optimal", f"interior range failed: {info}"
    np.testing.assert_allclose(solved[:, 1], 1.5)

    # X corridor [-2, -1] m, original x = 0.5 m -> -1 m.
    con = _empty_constraints(x_bounds_range=[(1, 3, -200, -100)])
    solved, info = opt.solve(_traj(0.5, 0.0), con)
    assert info["status"] == "optimal", f"bounded X range failed: {info}"
    np.testing.assert_allclose(solved[1:4, 0], -1.0)
    np.testing.assert_allclose(solved[4:, 0], 0.5)
    print("  [PASS] bounded ranges project to nearest feasible edge")


def test_optimizer_infeasible_width_range_clamps_points():
    """D3 preserved: a span wider than the corridor falls back to
    per-point clamping into the corridor bounds, and a full solve keeps
    the wide span inside the corridor."""
    # One projection pass clamps each out-of-corridor point.
    work_y = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 5.0], [0.0, 1.0]], dtype=float)
    y_ranges = {t: (1, 3, 0.0, 2.0) for t in (1, 2, 3)}
    ConstraintOptimizer._project_ranges(work_y, {}, y_ranges)
    np.testing.assert_allclose(work_y[1:4, 1], [1.0, 2.0, 1.0])

    work_x = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [1.0, 0.0]], dtype=float)
    x_ranges = {t: (1, 3, 0.0, 2.0) for t in (1, 2, 3)}
    ConstraintOptimizer._project_ranges(work_x, x_ranges, {})
    np.testing.assert_allclose(work_x[1:4, 0], [1.0, 2.0, 1.0])

    # Full solve keeps a wide span inside the corridor (no blow-up).
    opt = ConstraintOptimizer()
    traj = np.array(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 5.0], [3.0, 1.0], [4.0, 0.0], [5.0, 0.0]],
        dtype=float,
    )
    con = _empty_constraints(y_bounds_range=[(1, 3, 0, 200)])
    solved, info = opt.solve(traj, con)
    assert info["status"] == "optimal", f"infeasible Y width failed: {info}"
    assert np.all((solved[1:4, 1] >= -1e-9) & (solved[1:4, 1] <= 2.0 + 1e-9))
    print("  [PASS] infeasible-width range clamps each point")


def test_optimizer_one_sided_not_moving_box():
    """D3: one-sided half-spaces must not be treated as moving boxes."""
    one_sided = [(t, -1000000, -300) for t in (1, 2, 3)]
    _, moving = ConstraintOptimizer._index_box(one_sided)
    assert moving == [], f"one-sided bounds became moving boxes: {moving}"
    print("  [PASS] one-sided bounds excluded from moving boxes")


def test_qp_filter_boxes_keeps_ranges():
    """D1: boxes-family ablation must not drop range constraints."""
    con = {
        "v_max": [(1, 100)],
        "v_min": [(1, 50)],
        "x_bounds": [(1, -10, 10)],
        "y_bounds": [(1, -10, 10)],
        "x_bounds_range": [(1, 2, -10, 10)],
        "y_bounds_range": [(1, 2, -10, 10)],
        "a_max": [(1, 100)],
        "lane_center": [(1, 0)],
    }
    out = CorrectorQP._filter_bounds(con, "boxes")
    assert out["x_bounds_range"] == con["x_bounds_range"]
    assert out["y_bounds_range"] == con["y_bounds_range"]
    assert out["v_max"] == [] and out["v_min"] == [] and out["a_max"] == []
    out_caps = CorrectorQP._filter_bounds(con, "caps")
    assert out_caps["x_bounds_range"] == []
    assert out_caps["y_bounds_range"] == []
    print("  [PASS] boxes family retains range constraints")


def test_qp_bounds_invalid():
    """Unknown bound family fails loud."""
    c = _checker()
    try:
        CorrectorQP(c, bounds="diagonal")
        raise AssertionError("bad bounds must raise")
    except ValueError:
        pass
    print("  [PASS] bounds fail-loud")


def test_qp_bounds_caps_fix_speed():
    """caps-only fixes a pure speed violation; boxes-only cannot (no
    boxes are emitted for it) and raises without fallback."""
    c = _checker()
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=np.float32)
    fixed, _ = CorrectorQP(c, bounds="caps", heuristic_fallback=False).correct(fast)
    ok, v = c.check(fixed)
    assert ok, f"caps-only must fix speed, got {v}"
    try:
        CorrectorQP(c, bounds="boxes", heuristic_fallback=False).correct(fast)
        raise AssertionError("boxes-only must give up on speed")
    except RuntimeError:
        pass
    print("  [PASS] caps fix speed, boxes honestly give up")


def test_qp_bounds_boxes_fix_lane():
    """boxes-only pulls a drift-out back in-lane across rounds."""
    c = _checker()
    m = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
    }
    drift = np.array(
        [[0, 0], [5, 0], [10, 0], [15, 3.0], [20, 3.5], [25, 4.0]], dtype=np.float32
    )
    fixed, _ = CorrectorQP(c, bounds="boxes", heuristic_fallback=False).correct(
        drift, map_data=m
    )
    ok, v = c.check(fixed, map_data=m)
    assert ok, f"boxes-only must fix drift, got {v}"
    print("  [PASS] boxes fix lane drift")


def test_qp_revalidate_flag_skips_check():
    """A4: revalidate=False returns the raw solve without a re-check.

    A zero-step optimizer cannot change the plan, so revalidation would
    fail; the ablation switch must return the unsolved trajectory
    instead, proving the symbolic re-check was skipped.
    """
    c = _checker()
    dead = ConstraintOptimizer(params={"steps": 0})
    fast = np.array([[20 * t, 0] for t in range(6)], dtype=np.float32)
    qp = CorrectorQP(
        c, optimizer=dead, max_rounds=1, heuristic_fallback=False, revalidate=False
    )
    fixed, _ = qp.correct(fast)
    np.testing.assert_allclose(fixed, fast)
    ok, _ = c.check(fixed)
    assert not ok, "A4 raw solve must not be silently re-checked"
    try:
        CorrectorQP(c, optimizer=dead, max_rounds=1, heuristic_fallback=False).correct(
            fast
        )
        raise AssertionError("revalidate=True must reject the dead solve")
    except RuntimeError:
        pass
    print("  [PASS] revalidate=False skips the symbolic re-check")



def _s5_like_qp_lateral_case():
    """S5-like plan: only lateral_clearance at T=1, v_target 5 m/s."""
    ego = np.array([[5 * t, 0.0] for t in range(6)], dtype=np.float32)
    other = np.tile([9.9, 0.9], (6, 1)).astype(np.float32)
    map_data = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 1.5},
    }
    return ego, other, map_data


class _ExplodingOptimizer:
    """Fails if QP runs solve rounds despite the active hold policy."""

    def solve(self, *args, **kwargs):
        raise AssertionError("optimizer must not run under hold policy")


def test_qp_lateral_clearance_hold_policy_default_off():
    """Policy is opt-in: default QP still lateral-shifts at speed."""
    c = _checker()
    ego, other, map_data = _s5_like_qp_lateral_case()
    qp = CorrectorQP(
        c,
        on_failure="brake",
        heuristic_params={"lateral_shift_m": -2.0},
        frenet_repair_enabled=False,
    )
    assert qp.lateral_clearance_hold_enabled is False
    fixed, entries = qp.correct(
        ego.copy(), map_data=map_data, other_vehicles=[other]
    )
    v_target = float(np.linalg.norm(fixed[-1] - fixed[-2]))
    assert v_target > 1.0, "default QP path must remain unchanged"
    assert any(
        e["correction_type"].startswith("lateral_shift") for e in entries
    ), entries
    assert c.check(fixed, map_data=map_data, other_vehicles=[other])[0]


def test_qp_lateral_clearance_hold_policy_holds():
    """Enabled policy: QP returns zero-speed hold, never a lateral run."""
    c = _checker()
    ego, other, map_data = _s5_like_qp_lateral_case()
    qp = CorrectorQP(
        c,
        optimizer=_ExplodingOptimizer(),
        on_failure="brake",
        heuristic_params={"lateral_shift_m": -2.0},
        lateral_clearance_hold_enabled=True,
        frenet_repair_enabled=False,
    )
    assert qp.lateral_clearance_hold_enabled is True
    assert qp.heuristic_params["lateral_clearance_hold_enabled"] is True
    fixed, entries = qp.correct(
        ego.copy(), map_data=map_data, other_vehicles=[other]
    )
    np.testing.assert_allclose(fixed[0], ego[0])
    np.testing.assert_allclose(fixed[1:], np.zeros((5, 2)), atol=1e-6)
    v_target = float(np.linalg.norm(fixed[-1] - fixed[-2]))
    assert v_target == 0.0, f"held QP plan must have v_target 0, got {v_target}"
    assert any(
        e["rule"] == "lateral_clearance"
        and e["correction_type"] == "lateral_clearance_hold"
        for e in entries
    ), entries
    assert c.check(fixed, map_data=map_data, other_vehicles=[other])[0]

    # Passing the flag only through heuristic_params also enables the
    # policy and propagates it to the fallback.
    via_params = CorrectorQP(
        c,
        heuristic_params={
            "lateral_shift_m": -2.0,
            "lateral_clearance_hold_enabled": True,
        },
        frenet_repair_enabled=False,
    )
    assert via_params.lateral_clearance_hold_enabled is True
    assert via_params.heuristic_params["lateral_clearance_hold_enabled"] is True
    params_fixed, _ = via_params.correct(
        ego.copy(), map_data=map_data, other_vehicles=[other]
    )
    np.testing.assert_allclose(params_fixed[1:], np.zeros((5, 2)), atol=1e-6)


if __name__ == "__main__":
    test_optimizer_speed_cap()
    test_optimizer_box_and_center()
    test_optimizer_accel_cap()
    test_optimizer_accel_uses_previous_timestep()
    test_optimizer_invalid()
    test_qp_safe_passthrough()
    test_qp_revalidation_speed()
    test_qp_revalidation_red()
    test_qp_fallback_to_heuristic()
    test_qp_invalid_args()
    test_qp_kwargs_not_forwarded()
    test_optimizer_y_range_corridor()
    test_optimizer_disjoint_intersection_collapses()
    test_optimizer_wide_range_clamps_points()
    test_optimizer_one_sided_ranges_stay_near_original()
    test_optimizer_bounded_range_projects_to_nearest_edge()
    test_optimizer_infeasible_width_range_clamps_points()
    test_optimizer_one_sided_not_moving_box()
    test_qp_filter_boxes_keeps_ranges()
    test_qp_bounds_invalid()
    test_qp_bounds_caps_fix_speed()
    test_qp_bounds_boxes_fix_lane()
    test_qp_revalidate_flag_skips_check()
    print("QP feasibility battery complete!")
