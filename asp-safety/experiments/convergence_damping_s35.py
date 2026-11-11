"""S35 Phase 2: convergence-damping calibration (CPU-only).

Runs the heuristic and QP correctors with damping OFF vs ON on the
frozen calibration dump (`experiments/trajs.json`) and the warm context
dump (`experiments/warm_contexts_s34.json`). Reports fix parity, real
Clingo checks (`checks - memo_hits`), and latency. Also runs the A4
no-revalidation arm on the frozen dump (false-fix must stay 1.00).

No frozen artifact is overwritten; the default output is
`experiments/convergence_damping_s35.json`.

Usage (from asp-safety/):
    python experiments/convergence_damping_s35.py
    python experiments/convergence_damping_s35.py --scenes 6,7
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import TrajectoryCorrector, CorrectorQP  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_FROZEN = ROOT / "experiments" / "trajs.json"
DEFAULT_WARM = ROOT / "experiments" / "warm_contexts_s34.json"
DEFAULT_OUT = ROOT / "experiments" / "convergence_damping_s35.json"


def _frozen_cases(path, scenes):
    dump = json.loads(Path(path).read_text())
    cases = []
    for sid in [str(i) for i in scenes]:
        if sid not in dump:
            continue
        entry = dump[sid]
        pred = np.asarray(entry["pred_1s"], dtype=np.float32)
        boxes = np.asarray(entry["boxes"], dtype=np.float32)
        vels = np.asarray(
            entry.get("velocities", np.zeros((0, 3))), dtype=np.float32
        )
        scores = np.asarray(
            entry.get("scores", np.zeros((0,))), dtype=np.float32
        )
        agents = SafetyLayerPipeline._detections_to_trajectories(
            boxes, vels, scores, len(pred)
        )
        kwargs = {
            "map_data": entry["map_data"],
            "other_vehicles": agents or None,
        }
        cases.append((sid, pred, kwargs))
    return cases


def _warm_cases(path, scenes):
    payload = json.loads(Path(path).read_text())
    scene_map = payload.get("scenes", payload)
    cases = []
    for sid in [str(i) for i in scenes]:
        if sid not in scene_map:
            continue
        ctx = context_from_dump(scene_map[sid])
        kwargs = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        cases.append((sid, ctx["pred"], kwargs))
    return cases


def _damping_params(enabled):
    return {"convergence_damping_enabled": bool(enabled)}


def _engine(kind, checker, enabled):
    params = _damping_params(enabled)
    if kind == "heuristic":
        return TrajectoryCorrector(checker, params=params)
    return CorrectorQP(checker, heuristic_params=params)


def _real_checks(stats):
    if "real_checks" in stats:
        return int(stats["real_checks"])
    fallback = stats.get("fallback") or {}
    return int(fallback.get("real_checks", 0))


def _run_cases(cases, kind, enabled, rules_dir):
    checker = TrajectoryChecker(str(rules_dir))
    engine = _engine(kind, checker, enabled)
    rows = []
    for sid, pred, kwargs in cases:
        initial_safe, _ = checker.check(pred, **kwargs)
        t0 = time.perf_counter()
        error = None
        try:
            fixed, entries = engine.correct(pred, **kwargs)
            safe, residual = checker.check(fixed, **kwargs)
        except RuntimeError as exc:
            fixed, entries, safe, residual = pred, [], False, []
            error = str(exc)
        elapsed = (time.perf_counter() - t0) * 1000.0
        stats = dict(getattr(engine, "last_stats", {}))
        fallback = stats.get("fallback") or {}
        damping = stats.get("damping") or fallback.get("damping") or {}
        rows.append(
            {
                "scene": sid,
                "initial_safe": bool(initial_safe),
                "fixed": bool(safe),
                "residual": sorted({v["rule"] for v in residual}),
                "entries": len(entries),
                "checks": int(stats.get("checks", 0)),
                "real_checks": _real_checks(stats),
                "memo_hits": int(stats.get("memo_hits", 0)),
                "rounds": int(stats.get("rounds", 0)),
                "elapsed_ms": elapsed,
                "damping": damping,
                "error": error,
            }
        )
        print(
            f"  {kind:9s} damping={'on ' if enabled else 'off'} "
            f"scene {sid}: fixed={safe} checks={rows[-1]['real_checks']} "
            f"({elapsed:.0f} ms)"
        )
    return rows


def _summary(rows):
    unsafe = [r for r in rows if not r["initial_safe"]]
    fixed = [r["scene"] for r in unsafe if r["fixed"]]
    checks = [r["real_checks"] for r in rows]
    elapsed = [r["elapsed_ms"] for r in rows]
    return {
        "scenes": len(rows),
        "unsafe": len(unsafe),
        "fixed_scenes": fixed,
        "fix_rate": (len(fixed) / len(unsafe)) if unsafe else 0.0,
        "real_checks_total": int(sum(checks)),
        "real_checks_mean": (sum(checks) / len(checks)) if checks else 0.0,
        "mean_ms": (sum(elapsed) / len(elapsed)) if elapsed else 0.0,
        "joint_steps": int(
            sum((r["damping"] or {}).get("joint_steps", 0) for r in rows)
        ),
        "noop_breaks": int(
            sum((r["damping"] or {}).get("noop_breaks", 0) for r in rows)
        ),
        "progress_breaks": int(
            sum((r["damping"] or {}).get("progress_breaks", 0) for r in rows)
        ),
    }


def _a4(cases, rules_dir):
    checker = TrajectoryChecker(str(rules_dir))
    rows = []
    for sid, pred, kwargs in cases:
        initial_safe, _ = checker.check(pred, **kwargs)
        if initial_safe:
            continue
        engine = CorrectorQP(
            checker,
            revalidate=False,
            heuristic_fallback=False,
            on_failure="brake",
        )
        try:
            candidate, _ = engine.correct(pred, **kwargs)
        except RuntimeError:
            rows.append({"scene": sid, "returned": False, "safe": False})
            continue
        safe, _ = checker.check(candidate, **kwargs)
        rows.append({"scene": sid, "returned": True, "safe": bool(safe)})
    returned = [r for r in rows if r["returned"]]
    false_fixes = [r for r in returned if not r["safe"]]
    return {
        "unsafe": len(rows),
        "returned": len(returned),
        "safe": len(returned) - len(false_fixes),
        "false_fix_rate": (
            len(false_fixes) / len(returned) if returned else 0.0
        ),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen", default=str(DEFAULT_FROZEN))
    parser.add_argument("--warm", default=str(DEFAULT_WARM))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--scenes", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--skip-a4", action="store_true")
    args = parser.parse_args()

    scenes = [int(s) for s in args.scenes.split(",") if s.strip()]
    rules_dir = ROOT / "rules"
    datasets = {
        "frozen": _frozen_cases(args.frozen, scenes),
        "warm": _warm_cases(args.warm, scenes),
    }
    payload = {"scenes": scenes, "datasets": {}}
    for name, cases in datasets.items():
        print(f"== {name} ({len(cases)} scenes)")
        block = {}
        for kind in ("heuristic", "qp"):
            for enabled in (False, True):
                rows = _run_cases(cases, kind, enabled, rules_dir)
                mode = "on" if enabled else "off"
                block[f"{kind}_{mode}"] = {
                    "summary": _summary(rows),
                    "rows": rows,
                }
        payload["datasets"][name] = block
        if name == "frozen" and not args.skip_a4:
            print("== frozen A4 (no revalidation)")
            payload["a4"] = _a4(cases, rules_dir)

    out = Path(args.out)
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
