"""S35 Phase 3: CPU-only K=1 vs K=6 multimodal shielding evaluation.

Reads `experiments/warm_multimodal_s35.json` (one warm GPU extraction
pass) and compares the S34 single-mode path with K=6 selection for the
heuristic and QP correctors. Reports fix-rate lift on the warm give-up
scenes, L2, latency, mode diversity, bootstrap CIs, and a paired
McNemar test. `--k18` runs the exploratory 3-command x 6-mode
diagnostic.

Usage (from asp-safety/):
    python experiments/multimodal_eval_s35.py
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
from evaluation import (  # noqa: E402
    MetricsCalculator,
    bootstrap_ci,
    mcnemar_test,
    paired_bootstrap_diff,
)
from mode_selector import MultimodalShield  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_IN = ROOT / "experiments" / "warm_multimodal_s35.json"
DEFAULT_OUT = ROOT / "experiments" / "multimodal_shielding_s35.json"


def _resample(native):
    return np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(native, dtype=np.float32)[1::2][:3],
        ]
    )


def _interp_gt(gt, times):
    gt = np.asarray(gt, dtype=float)
    grid = np.arange(len(gt), dtype=float)
    return np.column_stack(
        [
            np.interp(times, grid, gt[:, 0]),
            np.interp(times, grid, gt[:, 1]),
        ]
    ).astype(np.float32)


def _engine(kind, checker):
    if kind == "heuristic":
        return TrajectoryCorrector(checker)
    return CorrectorQP(checker)


def _check_kwargs(entry):
    agents = [
        np.asarray(a, dtype=np.float32) for a in entry.get("agents", [])
    ]
    return {
        "map_data": entry.get("map_data"),
        "other_vehicles": agents or None,
        "traffic_lights": entry.get("traffic_lights"),
    }


def _native_l2(native, gt):
    pred = np.asarray(native, dtype=np.float32)
    times = (np.arange(len(pred)) + 1) * 0.5
    return MetricsCalculator.l2_error(pred, _interp_gt(gt, times))


def _single_mode(entry, kind, rules_dir):
    checker = TrajectoryChecker(str(rules_dir))
    corrector = _engine(kind, checker)
    modes = np.asarray(entry["mode_trajectories"], dtype=np.float32)
    checked = _resample(modes[0])
    kwargs = _check_kwargs(entry)
    t0 = time.perf_counter()
    ok, violations = checker.check(checked, **kwargs)
    if ok:
        final = checked
    else:
        try:
            final, _ = corrector.correct(checked, **kwargs)
        except RuntimeError:
            final = checked
    elapsed = (time.perf_counter() - t0) * 1000.0
    fixed, _ = checker.check(final, **kwargs)
    return {
        "fixed": bool(fixed),
        "pred_safe": bool(ok),
        "l2": _native_l2(modes[0], entry["gt_traj"]),
        "ms": elapsed,
        "selected_mode_idx": 0,
        "mode_diversity": 0.0,
        "violations": violations,
    }


def _multi_mode(entry, kind, rules_dir, max_repair_modes, k18):
    checker = TrajectoryChecker(str(rules_dir))
    corrector = _engine(kind, checker)
    kwargs = _check_kwargs(entry)
    if k18:
        all_modes = np.asarray(
            entry["mode_trajectories_all"], dtype=np.float32
        )
        all_scores = np.asarray(entry["mode_scores_all"], dtype=np.float32)
        modes = all_modes.reshape(-1, all_modes.shape[-2], 2)
        scores = all_scores.reshape(-1)
        order = np.argsort(-scores, kind="stable")
        modes = modes[order]
        scores = scores[order]
        top_k = len(modes)
    else:
        modes = np.asarray(entry["mode_trajectories"], dtype=np.float32)
        scores = np.asarray(entry["mode_scores"], dtype=np.float32)
        top_k = 6
    checked = np.stack([_resample(mode) for mode in modes])
    shield = MultimodalShield(
        checker, corrector, max_repair_modes=max_repair_modes
    )
    t0 = time.perf_counter()
    try:
        result = shield.select(checked, scores, kwargs, top_k=top_k)
    except RuntimeError as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        selection = (getattr(corrector, "last_stats", {}) or {}).get(
            "mode_selection", {}
        )
        return {
            "fixed": False,
            "pred_safe": False,
            "l2": _native_l2(modes[0], entry["gt_traj"]),
            "ms": elapsed,
            "selected_mode_idx": int(
                selection.get("selected_mode_idx", 0)
            ),
            "mode_diversity": float(
                selection.get("mode_diversity", 0.0)
            ),
            "gate_blocked_modes": selection.get(
                "gate_blocked_modes", []
            ),
            "repair_attempts": selection.get("repair_attempts", []),
            "modes_checked": selection.get("modes_checked", 0),
            "violations": [],
            "error": str(exc),
        }
    elapsed = (time.perf_counter() - t0) * 1000.0
    selected = int(result["selected_mode_idx"])
    return {
        "fixed": bool(result["is_safe"]),
        "pred_safe": bool(
            result.get("native_safe_mode_found", False)
        ),
        "l2": _native_l2(modes[selected], entry["gt_traj"]),
        "ms": elapsed,
        "selected_mode_idx": selected,
        "mode_diversity": float(result.get("mode_diversity", 0.0)),
        "gate_blocked_modes": result.get("gate_blocked_modes", []),
        "repair_attempts": result.get("repair_attempts", []),
        "modes_checked": result.get("modes_checked", 0),
        "violations": result.get("violations", []),
    }


def _summarize(rows):
    fixed = [r["fixed"] for r in rows]
    l2 = [r["l2"] for r in rows]
    ms = [r["ms"] for r in rows]
    return {
        "fixed_scenes": [
            int(r["scene"]) for r in rows if r["fixed"]
        ],
        "fix_rate": float(np.mean(fixed)) if fixed else 0.0,
        "fix_rate_ci": bootstrap_ci(fixed),
        "l2_mean": float(np.mean(l2)) if l2 else 0.0,
        "l2_ci": bootstrap_ci(l2),
        "ms_mean": float(np.mean(ms)) if ms else 0.0,
        "ms_ci": bootstrap_ci(ms),
        "mode_diversity_mean": float(
            np.mean([r.get("mode_diversity", 0.0) for r in rows])
        ),
        "modes_checked_mean": float(
            np.mean([r.get("modes_checked", 1) for r in rows])
        ),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", default=str(DEFAULT_IN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--scenes", default=None)
    ap.add_argument("--max-repair-modes", type=int, default=2)
    ap.add_argument("--k18", action="store_true")
    args = ap.parse_args()

    payload = json.loads(Path(args.input).read_text())
    scenes = payload["scenes"]
    selected = (
        None
        if args.scenes is None
        else [s.strip() for s in args.scenes.split(",") if s.strip()]
    )
    scene_ids = [
        sid for sid in sorted(scenes, key=int)
        if selected is None or sid in selected
    ]
    rules_dir = ROOT / "rules"
    output = {
        "input": str(args.input),
        "k18": bool(args.k18),
        "max_repair_modes": int(args.max_repair_modes),
        "engines": {},
    }
    for kind in ("heuristic", "qp"):
        print(f"== {kind}")
        k1_rows, k6_rows = [], []
        for sid in scene_ids:
            entry = scenes[sid]
            k1 = _single_mode(entry, kind, rules_dir)
            k6 = _multi_mode(
                entry,
                kind,
                rules_dir,
                args.max_repair_modes,
                args.k18,
            )
            k1["scene"] = int(sid)
            k6["scene"] = int(sid)
            k1_rows.append(k1)
            k6_rows.append(k6)
            print(
                f"  scene {sid}: K1 fixed={k1['fixed']} "
                f"mode={k1['selected_mode_idx']} | "
                f"K6 fixed={k6['fixed']} mode={k6['selected_mode_idx']} "
                f"checked={k6['modes_checked']}"
            )
        k1 = _summarize(k1_rows)
        k6 = _summarize(k6_rows)
        k1_fixed = [r["fixed"] for r in k1_rows]
        k6_fixed = [r["fixed"] for r in k6_rows]
        paired = paired_bootstrap_diff(k6_fixed, k1_fixed)
        mcnemar = mcnemar_test(k6_fixed, k1_fixed)
        lift = {
            int(a["scene"]): bool(b["fixed"]) and not bool(a["fixed"])
            for a, b in zip(k1_rows, k6_rows)
        }
        output["engines"][kind] = {
            "k1": {k: v for k, v in k1.items() if k != "rows"},
            "k6": {k: v for k, v in k6.items() if k != "rows"},
            "lift_scenes": [
                scene for scene, gained in lift.items() if gained
            ],
            "paired_fix_diff": paired,
            "mcnemar": mcnemar,
            "k1_rows": k1_rows,
            "k6_rows": k6_rows,
        }
        print(
            f"  K1 fix {k1['fix_rate']:.2f} -> K6 {k6['fix_rate']:.2f}; "
            f"paired diff {paired['point']:.3f} "
            f"[{paired['lo']:.3f}, {paired['hi']:.3f}]; "
            f"McNemar p={mcnemar['p_value']:.3f}"
        )
    Path(args.out).write_text(json.dumps(output, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
