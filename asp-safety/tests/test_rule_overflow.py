"""Regression tests for 32-bit Clingo overflow in collision_avoidance.lp.

Covers the P0 phantom lateral_clearance findings for isolated agents at
~100 m behind/lateral (old P1*P2 and DY*DY overflow), verifies that real
near conflicts and their one-sided constraints still emit, and checks the
overflow-safe arithmetic against arbitrary-precision Python references.
"""

import sys
from pathlib import Path

import clingo
import numpy as np

_TESTS_DIR = Path(__file__).parent
_RULES_DIR = _TESTS_DIR.parent / "rules"
sys.path.insert(0, str(_TESTS_DIR.parent / "src"))

from checker import TrajectoryChecker  # noqa: E402


def _checker(**kwargs):
    return TrajectoryChecker(str(_RULES_DIR), **kwargs)


def _trunc10(value: int) -> int:
    """Clingo integer division truncates toward zero (Python // floors)."""
    q = abs(value) // 10
    return q if value >= 0 else -q


def _ref_longitudinal_overlap(ego0, ego1, other0) -> bool:
    """Arbitrary-precision reference for longitudinal_overlap at T=0."""
    ex0, ey0 = ego0
    ex1, ey1 = ego1
    vx, vy = other0
    hx = _trunc10(ex1 - ex0)
    hy = _trunc10(ey1 - ey0)
    if hx * hx + hy * hy <= 0:
        return False
    p1 = hx * _trunc10(ex0 - vx) + hy * _trunc10(ey0 - vy)
    p2 = hx * _trunc10(ex1 - vx) + hy * _trunc10(ey1 - vy)
    return p1 * p2 <= 0


def _clingo_atoms(extra_facts: str):
    """Ground helpers + collision_avoidance with facts, return atom tuples."""
    ctrl = clingo.Control(["--warn=none"])
    ctrl.load(str(_RULES_DIR / "helpers.lp"))
    ctrl.load(str(_RULES_DIR / "collision_avoidance.lp"))
    ctrl.add("base", [], extra_facts)
    ctrl.ground([("base", [])])
    atoms = set()
    with ctrl.solve(yield_=True) as handle:
        for model in handle:
            for atom in model.symbols(atoms=True):
                atoms.add((atom.name, tuple(str(a) for a in atom.arguments)))
    return atoms


def test_far_isolated_agents_safe():
    """Isolated agents ~100 m behind/ahead/lateral must not create phantoms."""
    ck = _checker()
    straight = np.array([[5.0 * t, 0.0] for t in range(6)])
    curve = np.array([[0.0, 0.0], [6.97, 0.32], [14.0, 1.5], [20.9, 3.4]])
    cases = [
        ("behind_101m", straight, np.tile([-101.0, 0.0], (6, 1))),
        ("ahead_101m", straight, np.tile([101.0, 0.0], (6, 1))),
        ("lateral_101m", straight, np.tile([0.0, 101.0], (6, 1))),
        ("lateral_offset_101m", straight, np.tile([5.0, 101.0], (6, 1))),
        ("diagonal_far", straight, np.tile([-100.0, -100.0], (6, 1))),
        ("seed2_curve_plan", curve, np.tile([-85.4, 60.0], (6, 1))),
    ]
    for name, ego, other in cases:
        ok, violations = ck.check(ego, other_vehicles=[other])
        assert ok, f"{name}: isolated far agent flagged: {violations}"
        assert violations == [], f"{name}: expected no findings, got {violations}"


def test_near_lateral_conflict_still_fires_and_emits_constraints():
    """A real alongside conflict (<1 m) fires and keeps one-sided bounds."""
    ck = _checker()
    ego = np.array([[5.0 * t, 0.0] for t in range(6)])
    other = np.array([[5.0 * t + 2.0, 0.5] for t in range(6)])
    ok, violations = ck.check(ego, other_vehicles=[other])
    assert not ok
    lateral = [
        d for d in violations if d.get("rule") == "lateral_clearance"
    ]
    assert lateral, f"expected lateral_clearance, got {violations}"
    assert {d["time"] for d in lateral} == {0, 1, 2, 3, 4}, lateral

    _, _, con = ck.check(
        ego, other_vehicles=[other], include_constraints=True
    )
    assert con["y_bounds"], f"expected y_bounds, got {con}"
    assert con["y_bounds_range"], f"expected y_bounds_range, got {con}"
    # At T=0 ego Y=0 < Y2=50 cm: one-sided lower exclusion Y <= 50-100.
    assert (0, -1000000, -50) in con["y_bounds"], con["y_bounds"]
    # Range corridor survives longitudinal_overlap and spans the overlap.
    assert any(
        t0 == 0 and t1 == 4 for t0, t1, _, _ in con["y_bounds_range"]
    ), con["y_bounds_range"]
    for _, lo, hi in con["y_bounds"]:
        assert lo == -1000000 or hi == 1000000, (lo, hi)
    for _, _, lo, hi in con["y_bounds_range"]:
        assert lo == -1000000 or hi == 1000000, (lo, hi)


def test_longitudinal_clearance_and_constraints_still_fire():
    """R4.2 keeps firing with one-sided x bounds after square removal."""
    ck = _checker()
    map_data = {
        "lanes": {"l1": [{"x1": -50.0, "y1": 0.0, "x2": 50.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
    }
    ego = np.array([[0.0, 0.0]] * 6)
    lead = np.array([[2.0, 0.0]] * 6)
    intent = {"lead_vehicle": {t: "vehicle_0" for t in range(6)}}
    ok, violations, con = ck.check(
        ego,
        other_vehicles=[lead],
        map_data=map_data,
        ego_intent=intent,
        include_constraints=True,
    )
    assert not ok
    assert any(
        d.get("rule") == "longitudinal_clearance" for d in violations
    ), violations
    assert (2, -1000000, -100) in con["x_bounds"], con["x_bounds"]
    for _, lo, hi in con["x_bounds"]:
        assert lo == -1000000 or hi == 1000000, (lo, hi)


def test_longitudinal_overlap_sign_reference_grid():
    """Compare longitudinal_overlap to big-int P1*P2<=0 across a grid."""
    ego0, ego1 = (0, 0), (500, 0)
    xs = [-20000, -10100, -500, -1, 0, 1, 100, 250, 500, 501, 1000,
          10100, 20000]
    ys = [-10000, -1000, 0, 1000, 10000]
    facts = [
        f"pos(ego,0,{ego0[0]},{ego0[1]}).",
        f"pos(ego,1,{ego1[0]},{ego1[1]}).",
    ]
    expected = set()
    for i, (x, y) in enumerate((x, y) for x in xs for y in ys):
        vid = f"v{i}"
        facts.append(f"pos({vid},0,{x},{y}).")
        if _ref_longitudinal_overlap(ego0, ego1, (x, y)):
            expected.add(("longitudinal_overlap", ("ego", vid, "0")))
    atoms = _clingo_atoms("\n".join(facts))
    actual = {
        a
        for a in atoms
        if a[0] == "longitudinal_overlap"
        and a[1][0] == "ego"
        and a[1][1] != "ego"
    }
    assert actual == expected, f"diff: {sorted(actual ^ expected)[:10]}"


def test_lateral_clearance_reference_grid():
    """Compare lateral_clearance to big-int DY^2 < ML^2*H2 across a grid."""
    xs = [0, 100, 250, 500, 600, 10000]
    ys = [-150, -120, -110, -100, -99, -50, -1, 0, 1,
          50, 99, 100, 101, 120, 150]
    facts = ["pos(ego,0,0,0).", "pos(ego,1,500,0)."]
    expected = set()
    hx, hy = _trunc10(500), 0
    h2 = hx * hx + hy * hy
    ml = 100 // 10
    for i, (x, y) in enumerate((x, y) for x in xs for y in ys):
        vid = f"v{i}"
        facts.append(f"pos({vid},0,{x},{y}).")
        if not _ref_longitudinal_overlap((0, 0), (500, 0), (x, y)):
            continue
        rx, ry = _trunc10(x), _trunc10(y)
        dy = hy * rx - hx * ry
        if dy * dy < ml * ml * h2:
            expected.add(
                ("violation", ("lateral_clearance", "ego", vid, "0"))
            )
    atoms = _clingo_atoms("\n".join(facts))
    actual = {
        a
        for a in atoms
        if a[0] == "violation"
        and len(a[1]) == 4
        and a[1][0] == "lateral_clearance"
        and a[1][1] == "ego"
        and a[1][2] != "ego"
    }
    assert actual == expected, f"diff: {sorted(actual ^ expected)[:10]}"


def test_realistic_coordinate_bounds():
    """Global coordinate offsets up to 10 km keep near/far semantics."""
    ck = _checker()
    plan = np.array([[5.0 * t, 0.0] for t in range(6)])
    for ox, oy in [(90.0, 130.0), (1000.0, -1000.0), (10000.0, -8000.0)]:
        shift = np.array([ox, oy])
        ego = plan + shift
        near = np.array(
            [[5.0 * t + ox + 2.0, oy + 0.5] for t in range(6)]
        )
        ok, violations = ck.check(ego, other_vehicles=[near])
        assert not ok and any(
            d.get("rule") == "lateral_clearance" for d in violations
        ), f"shift {(ox, oy)} near conflict lost: {violations}"
        for far in (
            np.tile([ox - 101.0, oy], (6, 1)),
            np.tile([ox, oy + 101.0], (6, 1)),
        ):
            ok_far, far_viol = ck.check(ego, other_vehicles=[far])
            assert ok_far and far_viol == [], (
                f"shift {(ox, oy)} far agent flagged: {far_viol}"
            )


def test_far_same_lane_and_bare_agent_beyond_old_square_overflow():
    """Gaps beyond ~463 m must not wrap D*D / dist2 into phantom findings."""
    ego = np.array([[0.0, 0.0]] * 6)

    # Bare trajectory: 500 m behind -> dist2 would wrap negative in 32-bit.
    bare_ck = _checker(max_agent_range_m=1000.0)
    far_bare = np.tile([-500.0, 0.0], (6, 1))
    ok, violations = bare_ck.check(ego, other_vehicles=[far_bare])
    assert ok and violations == [], f"far bare agent flagged: {violations}"

    # Same-lane longitudinal gap: 500 m ahead -> D*D would wrap negative.
    map_data = {
        "lanes": {"l1": [{"x1": -20.0, "y1": 0.0, "x2": 700.0, "y2": 0.0}]},
        "lane_width": {"l1": 4.0},
    }
    far_lead = np.tile([500.0, 0.0], (6, 1))
    ok, violations = bare_ck.check(
        ego, other_vehicles=[far_lead], map_data=map_data
    )
    assert not any(
        d.get("rule") in ("longitudinal_clearance", "collision_avoidance")
        for d in violations
    ), f"far same-lane lead phantom: {violations}"
