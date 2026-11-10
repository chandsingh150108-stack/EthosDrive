"""Diagnose P-23 conjunctive X+Y clearance emissions (GPU-free).

Reads a frozen ``trajs.json`` dump, re-runs the checker with
``include_constraints=True``, and reports where the two generic
collision families emit one-sided X *and* Y exclusions at the same
timestep:

  - ``bare_conflict`` (R4 default collision rule)
  - ``predicted_conflict`` (R13.1)

Both use a 500 cm clearance, so their entries are identifiable in the
grouped constraint dict by the ``+-1000000`` open side and a finite
edge exactly 500 cm from a tracked agent. The diagnostic also checks
whether a 500 cm edge remains inside a mapped lane and whether merging
the emitted bounds per timestep is empty (the optimizer's midpoint
collapse path).

Usage (from asp-safety/):
    python experiments/diagnose_constraints.py [--dump FILE] [--out FILE]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from constraint_optimizer import ConstraintOptimizer  # noqa: E402
from corrector import CorrectorQP  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

_OPEN = 1000000.0
_OFFSET_CM = 500.0


def _xy_cm(point):
    return float(point[0]) * 100.0, float(point[1]) * 100.0


def _matches_offset(lo, hi, center_cm):
    """True when this one-sided entry is the generic 500 cm exclusion."""
    return (abs(lo + _OPEN) < 1e-6 and abs(hi - (center_cm - _OFFSET_CM)) < 1.0) or (
        abs(lo - (center_cm + _OFFSET_CM)) < 1.0 and abs(hi - _OPEN) < 1e-6
    )


def _edge(lo, hi):
    """Finite edge of a one-sided interval (cm)."""
    return hi if hi < _OPEN else lo


def _in_lane(x_cm, y_cm, map_data):
    """Point-to-segment lane membership in the ego frame (cm)."""
    lanes = map_data.get("lanes", {})
    widths = map_data.get("lane_width", {})
    for lid, segments in lanes.items():
        width_cm = widths.get(lid)
        if width_cm is None:
            continue
        half2 = (float(width_cm) * 100.0 * 0.5) ** 2
        for seg in segments:
            x1, y1 = float(seg["x1"]) * 100.0, float(seg["y1"]) * 100.0
            x2, y2 = float(seg["x2"]) * 100.0, float(seg["y2"]) * 100.0
            dx, dy = x2 - x1, y2 - y1
            den = dx * dx + dy * dy
            if den <= 0:
                continue
            t = ((x_cm - x1) * dx + (y_cm - y1) * dy) / den
            t = min(1.0, max(0.0, t))
            px, py = x1 + t * dx, y1 + t * dy
            if (x_cm - px) ** 2 + (y_cm - py) ** 2 <= half2:
                return True
    return False


def _has_empty_merge(bounds):
    lo, hi = -1e18, 1e18
    for lo2, hi2 in bounds:
        lo = max(lo, float(lo2))
        hi = min(hi, float(hi2))
        if lo > hi:
            return True
    return False


def _drop_axis(con, pred, agents, mode):
    """Emulate Option A: keep one axis of each conjunctive 500 cm pair.

    mode='x' drops every matching Y side; 'y' drops X; 'dominant'
    keeps the axis with the larger ego/threat separation.
    """
    out = {k: list(v) for k, v in con.items()}
    drop = {"x": set(), "y": set()}
    for t in range(len(pred)):
        ex, ey = _xy_cm(pred[t])
        for agent in agents:
            if t >= len(agent):
                continue
            ax, ay = _xy_cm(agent[t])
            x_hit = any(
                _matches_offset(float(e[1]), float(e[2]), ax)
                for e in out.get("x_bounds", [])
                if int(e[0]) == t
            )
            y_hit = any(
                _matches_offset(float(e[1]), float(e[2]), ay)
                for e in out.get("y_bounds", [])
                if int(e[0]) == t
            )
            if not (x_hit and y_hit):
                continue
            if mode == "x":
                drop["y"].add(t)
            elif mode == "y":
                drop["x"].add(t)
            elif abs(ex - ax) >= abs(ey - ay):
                drop["y"].add(t)
            else:
                drop["x"].add(t)
    for axis, entries_key in (("x", "x_bounds"), ("y", "y_bounds")):
        kept = []
        for entry in out.get(entries_key, []):
            t, lo, hi = int(entry[0]), float(entry[1]), float(entry[2])
            match = False
            for agent in agents:
                if t >= len(agent):
                    continue
                ax, ay = _xy_cm(agent[t])
                if _matches_offset(lo, hi, ax if axis == "x" else ay):
                    match = True
                    break
            if not (t in drop[axis] and match):
                kept.append(entry)
        out[entries_key] = kept
    return out


def _qp_counterfactual(checker, pred, con, agents, kw, mode):
    """Option-A variant of CorrectorQP: 3 filtered solve/re-check rounds."""
    opt = ConstraintOptimizer()
    current = np.asarray(pred, dtype=float)
    accum = _drop_axis(con, pred, agents, mode)
    residual = []
    for rounds in range(1, 4):
        solved, _info = opt.solve(current, accum)
        ok, violations, c2 = checker.check(solved, include_constraints=True, **kw)
        if ok:
            return True, rounds, []
        residual = sorted({v["rule"] for v in violations})
        current = solved
        accum = CorrectorQP._merge_constraints(
            accum, _drop_axis(c2, solved, agents, mode)
        )
    return False, 3, residual


def _bounds_at(entries, t):
    return [(float(e[1]), float(e[2])) for e in entries if int(e[0]) == t]


def _ranges_at(entries, t):
    return [(float(e[2]), float(e[3])) for e in entries if int(e[0]) <= t <= int(e[1])]


def run_diagnostic(dump_path):
    dump = json.loads(Path(dump_path).read_text())
    checker = TrajectoryChecker(str(Path(__file__).parent.parent / "rules"))
    rows = []
    for sid in sorted(dump, key=int):
        s = dump[sid]
        pred = np.asarray(s["pred_1s"], dtype=np.float32)
        boxes = np.asarray(s["boxes"], dtype=np.float32)
        vels = np.asarray(s.get("velocities", np.zeros((0, 3))), dtype=np.float32)
        scores = np.asarray(s.get("scores", np.zeros((0,))), dtype=np.float32)
        agents = SafetyLayerPipeline._detections_to_trajectories(
            boxes, vels, scores, len(pred)
        )
        ok, violations, con = checker.check(
            pred,
            map_data=s["map_data"],
            other_vehicles=agents or None,
            include_constraints=True,
        )
        kw = dict(map_data=s["map_data"], other_vehicles=agents or None)
        cf = {
            mode: _qp_counterfactual(checker, pred, con, agents, kw, mode)
            for mode in ("x", "y", "dominant")
        }
        x_fixed, x_rounds, x_residual = cf["x"]
        lanes = bool(s["map_data"].get("lanes"))
        both_axis = set()
        t0_conflicts = 0
        y_merge_empty = set()
        x_merge_empty = set()
        y_edge_out = set()
        x_edge_out = set()
        for t in range(len(pred)):
            ego_x, ego_y = _xy_cm(pred[t])
            ego_in_lane = lanes and _in_lane(ego_x, ego_y, s["map_data"])
            xs = _bounds_at(con.get("x_bounds", []), t)
            ys = _bounds_at(con.get("y_bounds", []), t)
            xy = _ranges_at(con.get("x_bounds_range", []), t)
            yy = _ranges_at(con.get("y_bounds_range", []), t)
            has_x500 = False
            has_y500 = False
            for agent in agents:
                ax, ay = _xy_cm(agent[t])
                x500 = [b for b in xs if _matches_offset(b[0], b[1], ax)]
                y500 = [b for b in ys if _matches_offset(b[0], b[1], ay)]
                has_x500 = has_x500 or bool(x500)
                has_y500 = has_y500 or bool(y500)
                if x500 and y500:
                    both_axis.add(t)
                    if t == 0:
                        t0_conflicts += 1
                for lo, hi in y500:
                    if ego_in_lane and not _in_lane(
                        ego_x, _edge(lo, hi), s["map_data"]
                    ):
                        y_edge_out.add(t)
                for lo, hi in x500:
                    if ego_in_lane and not _in_lane(
                        _edge(lo, hi), ego_y, s["map_data"]
                    ):
                        x_edge_out.add(t)
            if t == 0:
                continue
            if has_y500 and _has_empty_merge(ys + yy):
                y_merge_empty.add(t)
            if has_x500 and _has_empty_merge(xs + xy):
                x_merge_empty.add(t)
        rows.append(
            {
                "scene": int(sid),
                "unsafe": not ok,
                "rules": sorted({v["rule"] for v in violations}),
                "map_lanes": lanes,
                "both_axis_steps": sorted(both_axis),
                "t0_conflicts": t0_conflicts,
                "y_merge_empty_steps": sorted(y_merge_empty),
                "x_merge_empty_steps": sorted(x_merge_empty),
                "y_edge_out_of_lane_steps": sorted(y_edge_out),
                "x_edge_out_of_lane_steps": sorted(x_edge_out),
                "x_only_fixed": bool(x_fixed),
                "x_only_rounds": x_rounds,
                "x_only_residual": x_residual,
                "y_only_fixed": bool(cf["y"][0]),
                "dominant_only_fixed": bool(cf["dominant"][0]),
            }
        )
        print(
            f"  scene {sid}: unsafe={not ok} lanes={lanes} "
            f"both_axis={len(both_axis)} t0={t0_conflicts} "
            f"y_empty={len(y_merge_empty)} x_empty={len(x_merge_empty)} "
            f"y_out={len(y_edge_out)} x_out={len(x_edge_out)} "
            f"x_only={x_fixed}@{x_rounds} "
            f"y_only={cf['y'][0]} dominant={cf['dominant'][0]}"
        )
    unsafe_rows = [r for r in rows if r["unsafe"]]
    x_fixed_n = sum(1 for r in unsafe_rows if r["x_only_fixed"])
    dom_fixed_n = sum(1 for r in unsafe_rows if r["dominant_only_fixed"])
    summary = {
        "scenes": len(rows),
        "unsafe_scenes": [r["scene"] for r in rows if r["unsafe"]],
        "both_axis_scenes": [r["scene"] for r in rows if r["both_axis_steps"]],
        "y_merge_empty_scenes": [r["scene"] for r in rows if r["y_merge_empty_steps"]],
        "y_edge_out_scenes": [
            r["scene"] for r in rows if r["y_edge_out_of_lane_steps"]
        ],
        "x_only_fixed_scenes": [r["scene"] for r in unsafe_rows if r["x_only_fixed"]],
        "x_only_fixed_rate_unsafe": (
            x_fixed_n / len(unsafe_rows) if unsafe_rows else 0.0
        ),
        "dominant_only_fixed_scenes": [
            r["scene"] for r in unsafe_rows if r["dominant_only_fixed"]
        ],
        "dominant_only_fixed_rate_unsafe": (
            dom_fixed_n / len(unsafe_rows) if unsafe_rows else 0.0
        ),
        "rows": rows,
    }
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", default=str(Path(__file__).parent / "trajs.json"))
    ap.add_argument(
        "--out", default=str(Path(__file__).parent / "p23_conjunctive_diagnostic.json")
    )
    args = ap.parse_args()
    summary = run_diagnostic(args.dump)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")
