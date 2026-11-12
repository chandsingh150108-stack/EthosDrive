"""S36 Phase 4: CPU-only strided-window evaluation.

Reads `experiments/warm_windows_s36.json` and runs the heuristic and
QP correctors on each window. Reports window-level bootstrap CIs and
scene-clustered CIs (windows inside a scene are correlated), plus
paired McNemar tests.

Usage (from asp-safety/):
    python experiments/windowed_eval_s36.py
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
from evaluation import (  # noqa: E402
    MetricsCalculator,
    bootstrap_ci,
    cluster_bootstrap_ci,
    mcnemar_test,
    paired_cluster_bootstrap_diff,
)

ROOT = Path(__file__).parent.parent
DEFAULT_IN = ROOT / "experiments" / "warm_windows_s36.json"
DEFAULT_OUT = ROOT / "experiments" / "replay_warm_windowed_s36.json"
DEFAULT_MD = ROOT / "experiments" / "windowed_eval_s36.md"


def _engine(kind, checker):
    if kind == "heuristic":
        return TrajectoryCorrector(checker)
    return CorrectorQP(checker)


def _run_window(entry, kind, rules_dir):
    ctx = context_from_dump(entry)
    checker = TrajectoryChecker(str(rules_dir))
    corrector = _engine(kind, checker)
    kwargs = {
        "map_data": ctx["map_data"],
        "other_vehicles": ctx["other_vehicles"],
    }
    pred, gt = ctx["pred"], ctx["gt"]
    t0 = time.perf_counter()
    safe, violations = checker.check(pred, **kwargs)
    error = None
    if safe:
        fixed_traj = pred
    else:
        try:
            fixed_traj, _ = corrector.correct(pred, **kwargs)
        except RuntimeError as exc:
            fixed_traj = pred
            error = str(exc)
    elapsed = (time.perf_counter() - t0) * 1000.0
    fixed, _ = checker.check(fixed_traj, **kwargs)
    return {
        "scene_idx": int(entry.get("scene_idx", -1)),
        "sample_idx": int(entry.get("sample_idx", -1)),
        "pred_safe": bool(safe),
        "fixed": bool(fixed),
        "l2": MetricsCalculator.l2_error(pred, gt),
        "ms": elapsed,
        "residual": sorted(
            {
                v["rule"]
                for v in violations
                if v.get("type", "violation") != "warning"
            }
        ),
        "error": error,
    }


def _summary(rows):
    fixed = [r["fixed"] for r in rows]
    l2 = [r["l2"] for r in rows]
    ms = [r["ms"] for r in rows]
    clusters = [str(r["scene_idx"]) for r in rows]
    return {
        "n_windows": len(rows),
        "n_scenes": len(set(clusters)),
        "fixed_windows": [r["scene_idx"] for r in rows if r["fixed"]],
        "fix_rate": float(np.mean(fixed)) if fixed else 0.0,
        "fix_rate_ci": bootstrap_ci(fixed),
        "fix_rate_cluster_ci": cluster_bootstrap_ci(fixed, clusters),
        "l2_mean": float(np.mean(l2)) if l2 else 0.0,
        "l2_ci": bootstrap_ci(l2),
        "l2_cluster_ci": cluster_bootstrap_ci(l2, clusters),
        "ms_mean": float(np.mean(ms)) if ms else 0.0,
        "ms_ci": bootstrap_ci(ms),
        "ms_cluster_ci": cluster_bootstrap_ci(ms, clusters),
    }


def _md(summary, pair):
    lines = [
        "# S36 Phase 4 — Strided Window Evaluation",
        "",
        "Windows are 4-point / 3 s contexts from `warm_windows_s36.json`.",
        "Scene-clustered CIs resample whole scenes (windows are not",
        "independent).",
        "",
        "| Engine | Windows | Fix rate [window CI] | Cluster CI | L2 m | ms |",
        "|---|---|---|---|---|---|",
    ]
    for name, block in summary["engines"].items():
        s = block
        lines.append(
            f"| {name} | {s['n_windows']} | {s['fix_rate']:.3f} "
            f"[{s['fix_rate_ci']['lo']:.3f}, {s['fix_rate_ci']['hi']:.3f}] | "
            f"[{s['fix_rate_cluster_ci']['lo']:.3f}, "
            f"{s['fix_rate_cluster_ci']['hi']:.3f}] | "
            f"{s['l2_mean']:.2f} | {s['ms_mean']:.0f} |"
        )
    lines += [
        "",
        "## Paired heuristic vs QP",
        "",
        f"- Paired McNemar: {pair['mcnemar']}",
        f"- Paired cluster diff: {pair['paired_diff']}",
        "",
        "Caveats: windows overlap in scene history but not in anchor,",
        "scene-clustered CIs are the inferential unit, and the mini split",
        "remains a small convenience sample.",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", default=str(DEFAULT_IN))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    ap.add_argument("--max-windows", type=int, default=None)
    args = ap.parse_args()
    payload = json.loads(Path(args.input).read_text())
    entries = payload["scenes"]
    keys = sorted(entries, key=lambda k: tuple(int(x) for x in k.split(":")))
    if args.max_windows is not None:
        keys = keys[: args.max_windows]
    rules_dir = ROOT / "rules"
    rows = {"heuristic": [], "qp": []}
    for key in keys:
        entry = entries[key]
        for kind in rows:
            row = _run_window(entry, kind, rules_dir)
            row["window"] = key
            rows[kind].append(row)
            print(
                f"{key} {kind}: fixed={row['fixed']} "
                f"l2={row['l2']:.2f} ({row['ms']:.0f} ms)"
            )
    summary = {"engines": {}}
    for kind, kind_rows in rows.items():
        summary["engines"][kind] = _summary(kind_rows)
        summary["engines"][kind]["rows"] = kind_rows
    h = [1 if r["fixed"] else 0 for r in rows["heuristic"]]
    q = [1 if r["fixed"] else 0 for r in rows["qp"]]
    clusters = [str(r["scene_idx"]) for r in rows["heuristic"]]
    pair = {
        "mcnemar": mcnemar_test(h, q),
        "paired_diff": paired_cluster_bootstrap_diff(h, q, clusters),
    }
    summary["paired"] = pair
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(args.md).write_text(_md(summary, pair), encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
