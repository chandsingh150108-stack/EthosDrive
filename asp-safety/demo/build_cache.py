"""Precompute the demo cache from S37 frame-corrected replay contexts.

Runs the real checker + both correctors once per scene and writes a compact
JSON the web dashboard can serve without Clingo, CUDA, or the dataset. This is
a presentation artifact builder, not part of the src/rules pipeline.

Usage (from asp-safety/):
    python demo/build_cache.py
    python demo/build_cache.py --scenes 2,3,6 --engines heuristic
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _path in (str(ROOT), str(SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src.checker import TrajectoryChecker  # noqa: E402
from src.corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402
from src.data_loader import context_from_dump  # noqa: E402
from stl import STLRepairer  # noqa: E402
from smt import SMTRepairer, smt_available  # noqa: E402
from micp import MICPRepairer, micp_available  # noqa: E402

SCENE_LABELS = {
    0: ("Construction", "Left turn past construction"),
    1: ("Peds/cyclist", "Pedestrians, bike rack and a cyclist"),
    2: ("Crosswalk", "Waiting at a busy crosswalk"),
    3: ("Jaywalker", "Jaywalker by a parking lot"),
    4: ("Busy junction", "Waiting at a busy junction"),
    5: ("Intersection", "Crossing a busy intersection"),
    6: ("Parking lot", "Parking lot with many pedestrians"),
    7: ("Night speed", "High-speed night street"),
    8: ("Wet night", "Wet night pedestrian crossing"),
    9: ("Low light", "Night crosswalk in low light"),
}

DEFAULT_DUMP = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
DEFAULT_GATE = ROOT / "experiments" / "gate_a_s37.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "cache" / "scenes.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _l2(pred: np.ndarray, gt: np.ndarray) -> float:
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    return float(np.linalg.norm(pred[:n] - gt[:n], axis=1).mean())


def _round_traj(traj: np.ndarray) -> list[list[float]]:
    return [[round(float(x), 4), round(float(y), 4)] for x, y in traj]


def _compact_map(map_data: dict) -> dict:
    map_data = map_data or {}
    lanes = []
    widths = map_data.get("lane_width") or {}
    for lane_id, segments in (map_data.get("lanes") or {}).items():
        segs = []
        for seg in segments:
            try:
                segs.append(
                    [
                        round(float(seg["x1"]), 3),
                        round(float(seg["y1"]), 3),
                        round(float(seg["x2"]), 3),
                        round(float(seg["y2"]), 3),
                    ]
                )
            except (KeyError, TypeError, ValueError):
                continue
        if segs:
            lanes.append(
                {
                    "id": str(lane_id),
                    "width": round(float(widths.get(lane_id, 3.5)), 3),
                    "segments": segs,
                }
            )
    intersections = []
    for iid, state in (map_data.get("intersections") or {}).items():
        try:
            intersections.append(
                {
                    "id": str(iid),
                    "x": round(float(state["x"]), 3),
                    "y": round(float(state["y"]), 3),
                    "radius": round(float(state["radius"]), 3),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    rects = {}
    for key in ("crosswalks", "sidewalks"):
        out = []
        for rect in map_data.get(key) or []:
            try:
                out.append(
                    {
                        "id": str(rect.get("id", "")),
                        "x1": round(float(rect["x1"]), 3),
                        "y1": round(float(rect["y1"]), 3),
                        "x2": round(float(rect["x2"]), 3),
                        "y2": round(float(rect["y2"]), 3),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
        rects[key] = out
    return {
        "lanes": lanes,
        "intersections": intersections,
        "crosswalks": rects["crosswalks"],
        "sidewalks": rects["sidewalks"],
    }


def _violations(viols: list[dict]) -> list[dict]:
    out = []
    for v in viols:
        keys = ("rule", "time", "vehicle", "vehicle2", "type")
        out.append({k: v[k] for k in keys if k in v})
    return out


def _timeline(applied: list[dict], findings: list[dict] | None = None) -> list[dict]:
    """Compact per-application log for the dashboard rule panel.

    Groups identical ``(rule, time, action)`` corrections, keeps the first
    matching finding's agent/type so the UI can explain *why* the rule fired,
    and orders the log chronologically.
    """
    lookup: dict[tuple[str, int], dict] = {}
    for finding in findings or []:
        rule = str(finding.get("rule", ""))
        try:
            t = int(finding.get("time", 0))
        except (TypeError, ValueError):
            continue
        lookup.setdefault((rule, t), finding)

    grouped: dict[tuple[str, int, str], int] = {}
    for entry in applied:
        rule = str(entry.get("rule", "") or "qp_optimization")
        action = str(entry.get("correction_type", ""))
        try:
            t = int(entry.get("timestep", entry.get("time", 0)))
        except (TypeError, ValueError):
            t = 0
        key = (rule, t, action)
        grouped[key] = grouped.get(key, 0) + 1

    out = []
    for (rule, t, action), count in sorted(
        grouped.items(), key=lambda item: (item[0][1], item[0][0], item[0][2])
    ):
        item = {"rule": rule, "time": t, "action": action, "count": count}
        finding = lookup.get((rule, t))
        if finding:
            for key in ("vehicle", "vehicle2", "type"):
                if finding.get(key):
                    item[key] = finding[key]
        out.append(item)
    return out


def _corrections(applied: list[dict], error: str) -> dict:
    counts: dict[str, int] = {}
    types: dict[str, int] = {}
    held = False
    for entry in applied:
        rule = str(entry.get("rule", ""))
        if rule.startswith("emergency_hold"):
            held = True
        if rule:
            counts[rule] = counts.get(rule, 0) + 1
        ctype = str(entry.get("correction_type", ""))
        if ctype:
            types[ctype] = types.get(ctype, 0) + 1
        if "emergency_hold" in ctype:
            held = True
    if "emergency_hold_uncorrectable" in error:
        held = True
    return {
        "counts": dict(sorted(counts.items())),
        "types": dict(sorted(types.items())),
        "held": held,
    }


def _path_length(points: np.ndarray) -> float:
    if points is None or len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _changed_points(pred: np.ndarray, corrected: np.ndarray, tol: float = 1e-6) -> int:
    n = min(len(pred), len(corrected))
    if not n:
        return 0
    dist = np.linalg.norm(
        np.asarray(pred[:n], float) - np.asarray(corrected[:n], float), axis=1
    )
    return int(np.count_nonzero(dist > tol))


BASELINE_CONFIG = {
    "stl": {"max_iters": 12, "step_m": 1.5},
    "smt": {"timeout_ms": 2000},
    "micp": {"time_limit_s": 3.0},
}


def _baseline_result(
    engine: str,
    checker: TrajectoryChecker,
    pred: np.ndarray,
    gt: np.ndarray,
    agents,
    map_data,
) -> dict:
    started = time.perf_counter()
    agent_list = [np.asarray(a, dtype=np.float64) for a in agents]
    status = "ok"
    extra: dict = {}
    if engine == "stl":
        repairer = STLRepairer(**BASELINE_CONFIG["stl"])
        repaired = repairer.repair(pred, agents=agent_list, map_data=map_data)
        extra = {
            "iterations": repaired.get("iterations"),
            "initial_worst": repaired.get("initial_worst"),
            "final_worst": repaired.get("final_worst"),
            "fixed": repaired.get("fixed"),
            "worst_spec": repaired.get("worst_spec"),
        }
    elif engine == "smt":
        if not smt_available():
            raise RuntimeError("z3 is not installed")
        repairer = SMTRepairer(**BASELINE_CONFIG["smt"])
        repaired = repairer.repair(pred, agents=agent_list, map_data=map_data)
        status = str(repaired.get("status", "ok"))
        extra = {
            "initial_worst": repaired.get("initial_worst"),
            "final_worst": repaired.get("final_worst"),
            "fixed": repaired.get("fixed"),
            "deviation_m": repaired.get("deviation_m"),
            "constraints": repaired.get("constraints"),
        }
    elif engine == "micp":
        if not micp_available():
            raise RuntimeError("scipy.milp is not installed")
        repairer = MICPRepairer(**BASELINE_CONFIG["micp"])
        repaired = repairer.repair(pred, agents=agent_list, map_data=map_data)
        status = str(repaired.get("status", "ok"))
        extra = {
            "initial_worst": repaired.get("initial_worst"),
            "final_worst": repaired.get("final_worst"),
            "fixed": repaired.get("fixed"),
            "deviation_m": repaired.get("deviation_m"),
            "binaries": repaired.get("binaries"),
            "constraints": repaired.get("constraints"),
        }
    else:  # pragma: no cover - guarded by CLI
        raise ValueError(f"unknown baseline engine: {engine}")
    corrected = np.asarray(repaired["points"], dtype=np.float64)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    post_safe, post_viols = checker.check(
        corrected, other_vehicles=agents, map_data=map_data
    )
    start_state = _path_length(corrected) < 0.5 and not post_safe
    last_stats = {"kind": "baseline", "status": status}
    for key, value in extra.items():
        if isinstance(value, float):
            value = round(value, 4)
        last_stats[key] = value
    return {
        "engine": engine,
        "trajectory": _round_traj(corrected),
        "is_safe": bool(post_safe),
        "residual": _violations(post_viols),
        "applied": {},
        "correction_types": {},
        "timeline": [],
        "applied_n": _changed_points(pred, corrected),
        "held": start_state,
        "start_state": start_state,
        "error": "",
        "elapsed_ms": round(elapsed_ms, 1),
        "l2_after": round(_l2(corrected, gt), 4),
        "last_stats": last_stats,
    }


def _engine_result(
    engine: str,
    checker: TrajectoryChecker,
    pred: np.ndarray,
    gt: np.ndarray,
    agents,
    map_data,
    initial_viols: list[dict] | None = None,
) -> dict:
    if engine in BASELINE_CONFIG:
        return _baseline_result(engine, checker, pred, gt, agents, map_data)
    started = time.perf_counter()
    corrector = (
        TrajectoryCorrector(checker, on_failure="brake")
        if engine == "heuristic"
        else CorrectorQP(checker, on_failure="brake")
    )
    error = ""
    applied: list[dict] = []
    try:
        corrected, applied = corrector.correct(
            pred.copy(), other_vehicles=agents, map_data=map_data
        )
    except Exception as exc:  # fail loud in the artifact, never silently
        corrected = pred.copy()
        error = f"{type(exc).__name__}: {exc}"
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    post_safe, post_viols = checker.check(
        corrected, other_vehicles=agents, map_data=map_data
    )
    summary = _corrections(applied, error)
    start_state = summary["held"] and _path_length(corrected) < 0.5 and not post_safe
    timeline = _timeline(applied, (initial_viols or []) + post_viols)
    return {
        "engine": engine,
        "trajectory": _round_traj(corrected),
        "is_safe": bool(post_safe),
        "residual": _violations(post_viols),
        "applied": summary["counts"],
        "correction_types": summary["types"],
        "timeline": timeline,
        "applied_n": len(applied),
        "held": summary["held"],
        "start_state": bool(start_state),
        "error": error,
        "elapsed_ms": round(elapsed_ms, 1),
        "l2_after": round(_l2(corrected, gt), 4),
        "last_stats": _stats(corrector),
    }


def _stats(corrector) -> dict:
    stats = getattr(corrector, "last_stats", {}) or {}
    keep = ("iterations", "checks", "real_checks", "memo_hits", "rounds", "status")
    out = {k: stats[k] for k in keep if k in stats}
    for key in ("elapsed_ms",):
        if key in stats:
            out[key] = round(float(stats[key]), 1)
    anchor = stats.get("anchor")
    if isinstance(anchor, dict):
        out["start_state_uncorrectable"] = bool(
            anchor.get("start_state_uncorrectable", False)
        )
    return out


def _gate_rows(gate_path: Path) -> dict:
    if not gate_path.exists():
        return {}
    raw = json.loads(gate_path.read_text(encoding="utf-8"))
    rows = {}
    for run_key in ("frame_heuristic", "frame_qp"):
        run = (raw.get("runs") or {}).get(run_key) or {}
        for row in run.get("rows", []):
            idx = int(row["scene_idx"])
            rows.setdefault(idx, {})[run_key] = {
                key: row.get(key)
                for key in (
                    "initial_safe",
                    "final_safe",
                    "newly_fixed",
                    "anchor_valid",
                    "start_state_uncorrectable",
                    "initial_violations",
                    "residual",
                    "corrections",
                    "l2",
                    "error",
                )
            }
    return rows


def build(dump_path: Path, gate_path: Path, out_path: Path, scenes, engines) -> dict:
    source = json.loads(dump_path.read_text(encoding="utf-8"))
    raw_scenes = source.get("scenes") or {}
    gate = _gate_rows(gate_path)
    checker = TrajectoryChecker(rules_dir=str(ROOT / "rules"), interstep_check=True)

    out_scenes = []
    for idx in scenes:
        entry = raw_scenes.get(str(idx))
        if entry is None:
            print(f"[skip] scene {idx}: not in dump")
            continue
        ctx = context_from_dump(entry)
        pred = np.asarray(ctx["pred"], dtype=np.float64)
        gt = np.asarray(ctx["gt"], dtype=np.float64)
        agents = ctx["other_vehicles"] or []
        map_data = ctx["map_data"]
        print(f"[scene {idx}] checking {len(agents)} agents ...", flush=True)

        initial_safe, initial_viols = checker.check(
            pred, other_vehicles=agents, map_data=map_data
        )
        engines_out = {}
        for engine in engines:
            print(f"  [scene {idx}] {engine} ...", flush=True)
            engines_out[engine] = _engine_result(
                engine, checker, pred, gt, agents, map_data, initial_viols
            )
        label = SCENE_LABELS.get(
            int(idx), (f"S{idx}", f"Scene {idx}")
        )
        out_scenes.append(
            {
                "idx": int(idx),
                "code": label[0],
                "name": label[1],
                "subtitle": "nuScenes warm context",
                "pred": _round_traj(pred),
                "gt": _round_traj(gt),
                "agents": [_round_traj(a) for a in agents],
                "map": _compact_map(map_data),
                "initial_safe": bool(initial_safe),
                "initial_violations": _violations(initial_viols),
                "l2_before": round(_l2(pred, gt), 4),
                "gate": gate.get(int(idx), {}),
                "engines": engines_out,
            }
        )

    meta = {
        "kind": "asp_safety_demo_cache",
        "source": str(dump_path.relative_to(ROOT)).replace("\\", "/"),
        "gate_source": str(gate_path.relative_to(ROOT)).replace("\\", "/")
        if gate_path.exists()
        else None,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "engines": list(engines),
        "interstep_check": True,
        "scenes": [s["idx"] for s in out_scenes],
        "baseline": {
            "label": "S37 Gate A (frame-corrected)",
            "l2_frame_m": 5.623,
            "l2_frame_ci95": [3.24, 8.32],
            "l2_raw_m": 8.737,
            "initial_safe": "2/10",
            "newly_fixed": "3/8 = 0.375",
            "anchor_valid": "3/8 = 0.375",
            "final_safe": "5/10",
            "start_state_uncorrectable": 2,
            "heuristic_equals_qp": True,
            "note": (
                "Baseline numbers come from experiments/gate_a_s37.json. "
                "This page replays the saved frame-corrected contexts; per-scene "
                "corrections are recomputed locally and may differ in latency."
            ),
        },
    }
    cache = {"meta": meta, "scenes": out_scenes}
    payload = json.dumps(cache, separators=(",", ":"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload, encoding="utf-8")
    static_cache = STATIC_DIR / "cache.js"
    static_cache.parent.mkdir(parents=True, exist_ok=True)
    static_cache.write_text(
        "window.__DEMO_CACHE__ = " + payload + ";\n", encoding="utf-8"
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[ok] wrote {out_path} ({size_kb:.1f} KiB, {len(out_scenes)} scenes)")
    print(f"[ok] wrote {static_cache} (file:// fallback)")
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scenes", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--engines", default="heuristic,qp,stl,smt,micp")
    args = parser.parse_args()

    scenes = [int(s) for s in args.scenes.split(",") if s.strip()]
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    if "smt" in engines and not smt_available():
        print("[build_cache] z3 not available; skipping smt")
        engines = [e for e in engines if e != "smt"]
    if "micp" in engines and not micp_available():
        print("[build_cache] scipy.milp not available; skipping micp")
        engines = [e for e in engines if e != "micp"]
    unknown = set(engines) - {"heuristic", "qp", "stl", "smt", "micp"}
    if unknown:
        raise SystemExit(f"unknown engines: {sorted(unknown)}")
    build(args.dump, args.gate, args.out, scenes, engines)


if __name__ == "__main__":
    main()
