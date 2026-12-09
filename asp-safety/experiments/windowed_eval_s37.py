"""S37 strided-window evaluation on frame-corrected contexts (CPU-only).

Reads `experiments/warm_windows_s36_frame_s37.json` and evaluates the
heuristic and constrained-projection correctors with the S37 anchor
contract and the inter-step checker enabled.  Reports initial-safe,
newly-fixed-of-unsafe, anchor-valid-fixed-of-unsafe, start-state
uncorrectable, and agent-bearing denominators with window and
scene-clustered bootstrap intervals.

Usage (from asp-safety/):
    python experiments/windowed_eval_s37.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from evaluation import (  # noqa: E402
    MetricsCalculator,
    bootstrap_ci,
    cluster_bootstrap_ci,
    mcnemar_test,
    paired_cluster_bootstrap_diff,
)

ROOT = Path(__file__).parent.parent
DEFAULT_IN = ROOT / "experiments" / "warm_windows_s36_frame_s37.json"
DEFAULT_OUT = ROOT / "experiments" / "replay_warm_windowed_s37.json"
DEFAULT_MD = ROOT / "experiments" / "windowed_eval_s37.md"


def _engine(kind, checker):
    if kind == "heuristic":
        return TrajectoryCorrector(checker)
    return CorrectorQP(checker)


def _anchor_stats(corrector):
    stats = getattr(corrector, "last_stats", {}) or {}
    anchor = stats.get("anchor")
    if not anchor:
        anchor = (stats.get("fallback") or {}).get("anchor", {})
    return anchor or {}


def _run_window(entry, kind, rules_dir):
    ctx = context_from_dump(entry)
    checker = TrajectoryChecker(str(rules_dir), interstep_check=True)
    corrector = _engine(kind, checker)
    kwargs = {
        "map_data": ctx["map_data"],
        "other_vehicles": ctx["other_vehicles"],
    }
    pred, gt = ctx["pred"], ctx["gt"]
    n_agents = len(ctx["other_vehicles"] or [])
    t0 = time.perf_counter()
    safe, violations = checker.check(pred, **kwargs)
    error = None
    anchor = {}
    if safe:
        fixed = pred
    else:
        try:
            fixed, _ = corrector.correct(pred, **kwargs)
            anchor = _anchor_stats(corrector)
        except RuntimeError as exc:
            fixed = pred
            error = str(exc)
            anchor = _anchor_stats(corrector)
    final_safe, final_violations = checker.check(fixed, **kwargs)
    elapsed = (time.perf_counter() - t0) * 1000.0
    anchor_valid = bool(
        fixed.shape == pred.shape
        and np.allclose(fixed[0], pred[0], atol=1e-9)
    )
    return {
        "scene_idx": int(entry.get("scene_idx", -1)),
        "sample_idx": int(entry.get("sample_idx", -1)),
        "window": str(entry.get("window", "")),
        "n_agents": int(n_agents),
        "pred_safe": bool(safe),
        "fixed": bool(final_safe),
        "newly_fixed": bool(not safe and final_safe),
        "anchor_valid": anchor_valid,
        "anchor_moved_stat": bool(anchor.get("moved", False)),
        "start_state_uncorrectable": bool(
            anchor.get("start_state_uncorrectable", False)
        ),
        "l2": MetricsCalculator.l2_error(pred, gt),
        "ms": elapsed,
        "initial_rules": sorted(
            {
                v["rule"]
                for v in violations
                if v.get("type", "violation") != "warning"
            }
        ),
        "residual": sorted(
            {
                v["rule"]
                for v in final_violations
                if v.get("type", "violation") != "warning"
            }
        ),
        "error": error,
    }


def _rate_ci(values, clusters):
    if not values:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    return bootstrap_ci(values)


def _summary(rows):
    initial_unsafe = [r for r in rows if not r["pred_safe"]]
    newly = [1 if r["newly_fixed"] else 0 for r in initial_unsafe]
    anchor_fixed = [
        1 if (r["newly_fixed"] and r["anchor_valid"]) else 0
        for r in initial_unsafe
    ]
    clusters_unsafe = [str(r["scene_idx"]) for r in initial_unsafe]
    clusters = [str(r["scene_idx"]) for r in rows]
    return {
        "n_windows": len(rows),
        "n_scenes": len(set(clusters)),
        "n_initial_safe": sum(1 for r in rows if r["pred_safe"]),
        "n_initial_unsafe": len(initial_unsafe),
        "n_final_safe": sum(1 for r in rows if r["fixed"]),
        "n_newly_fixed": sum(newly),
        "newly_fixed_of_unsafe": (
            float(np.mean(newly)) if newly else 0.0
        ),
        "newly_fixed_ci": _rate_ci(newly, clusters_unsafe),
        "newly_fixed_cluster_ci": (
            cluster_bootstrap_ci(newly, clusters_unsafe) if newly else {}
        ),
        "n_anchor_valid_fixed": sum(anchor_fixed),
        "anchor_valid_fixed_of_unsafe": (
            float(np.mean(anchor_fixed)) if anchor_fixed else 0.0
        ),
        "anchor_valid_ci": _rate_ci(anchor_fixed, clusters_unsafe),
        "anchor_valid_cluster_ci": (
            cluster_bootstrap_ci(anchor_fixed, clusters_unsafe)
            if anchor_fixed
            else {}
        ),
        "n_start_state_uncorrectable": sum(
            1 for r in rows if r["start_state_uncorrectable"]
        ),
        "n_anchor_moved": sum(1 for r in rows if r["anchor_moved_stat"]),
        "n_agent_windows": sum(1 for r in rows if r["n_agents"] > 0),
        "n_zero_agent_windows": sum(1 for r in rows if r["n_agents"] == 0),
        "fix_rate": (
            float(np.mean([r["fixed"] for r in rows])) if rows else 0.0
        ),
        "fix_rate_ci": bootstrap_ci([r["fixed"] for r in rows]),
        "fix_rate_cluster_ci": cluster_bootstrap_ci(
            [r["fixed"] for r in rows], clusters
        ),
        "l2_mean": (
            float(np.mean([r["l2"] for r in rows])) if rows else 0.0
        ),
        "l2_ci": bootstrap_ci([r["l2"] for r in rows]),
        "ms_mean": (
            float(np.mean([r["ms"] for r in rows])) if rows else 0.0
        ),
        "ms_ci": bootstrap_ci([r["ms"] for r in rows]),
    }


def _ci(ci):
    if not ci:
        return "n/a"
    return f"[{ci['lo']:.3f}, {ci['hi']:.3f}]"


def _md(summary, pairs):
    lines = [
        "# S37 — Strided Window Evaluation (frame-corrected)",
        "",
        "Input: `experiments/warm_windows_s36_frame_s37.json`;",
        "`interstep_check=True`; anchor contract enabled; CPU-only.",
        "Windows are 4-point / 3 s contexts; zero-agent windows are",
        "reported separately and excluded from the agent-bearing rate.",
        "",
        "## All windows",
        "",
        "| Engine | N | Initial safe | Final safe | Newly fixed / unsafe "
        "| Anchor-valid / unsafe | Uncorrectable | L2 m | ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary["engines"].items():
        lines.append(
            f"| {name} | {s['n_windows']} | {s['n_initial_safe']}/"
            f"{s['n_windows']} | {s['n_final_safe']}/{s['n_windows']} | "
            f"{s['n_newly_fixed']}/{s['n_initial_unsafe']} "
            f"({s['newly_fixed_of_unsafe']:.3f} "
            f"{_ci(s['newly_fixed_ci'])}; cluster "
            f"{_ci(s['newly_fixed_cluster_ci'])}) | "
            f"{s['n_anchor_valid_fixed']}/{s['n_initial_unsafe']} "
            f"({s['anchor_valid_fixed_of_unsafe']:.3f}) | "
            f"{s['n_start_state_uncorrectable']} | "
            f"{s['l2_mean']:.2f} | {s['ms_mean']:.0f} |"
        )
    lines += [
        "",
        "## Agent-bearing windows",
        "",
        "| Engine | N | Initial safe | Final safe | Newly fixed / unsafe "
        "| Anchor-valid / unsafe | Uncorrectable | L2 m | ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in summary["agent"].items():
        lines.append(
            f"| {name} | {s['n_windows']} | {s['n_initial_safe']}/"
            f"{s['n_windows']} | {s['n_final_safe']}/{s['n_windows']} | "
            f"{s['n_newly_fixed']}/{s['n_initial_unsafe']} "
            f"({s['newly_fixed_of_unsafe']:.3f} "
            f"{_ci(s['newly_fixed_ci'])}; cluster "
            f"{_ci(s['newly_fixed_cluster_ci'])}) | "
            f"{s['n_anchor_valid_fixed']}/{s['n_initial_unsafe']} "
            f"({s['anchor_valid_fixed_of_unsafe']:.3f}) | "
            f"{s['n_start_state_uncorrectable']} | "
            f"{s['l2_mean']:.2f} | {s['ms_mean']:.0f} |"
        )
    lines += [
        "",
        "## Paired heuristic vs constrained projection",
        "",
        f"- All windows: {pairs['all']}",
        f"- Agent-bearing: {pairs['agent']}",
        "",
        "Caveats: window intervals treat windows as independent; the",
        "scene-clustered intervals resample whole scenes and are the",
        "inferential unit. Zero-agent windows dominate the all-window",
        "rate and are not evidence of interactive repair.",
    ]
    return "\n".join(lines) + "\n"


def _pair(rows_h, rows_q):
    h = [1 if r["fixed"] else 0 for r in rows_h]
    q = [1 if r["fixed"] else 0 for r in rows_q]
    clusters = [str(r["scene_idx"]) for r in rows_h]
    return {
        "n": len(h),
        "mcnemar": mcnemar_test(h, q),
        "cluster_diff": paired_cluster_bootstrap_diff(h, q, clusters),
    }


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
        entry.setdefault("window", key)
        for kind in rows:
            row = _run_window(entry, kind, rules_dir)
            rows[kind].append(row)
            print(
                f"{key} {kind}: initial={row['pred_safe']} "
                f"final={row['fixed']} anchor={row['anchor_valid']} "
                f"agents={row['n_agents']} l2={row['l2']:.2f} "
                f"({row['ms']:.0f} ms)"
            )
    summary = {"input": str(args.input), "interstep_check": True,
               "engines": {}, "agent": {}, "paired": {}}
    for kind, kind_rows in rows.items():
        summary["engines"][kind] = _summary(kind_rows)
        summary["engines"][kind]["rows"] = kind_rows
        agent_rows = [r for r in kind_rows if r["n_agents"] > 0]
        summary["agent"][kind] = _summary(agent_rows)
        summary["agent"][kind]["rows"] = agent_rows
    summary["paired"]["all"] = _pair(
        rows["heuristic"], rows["qp"]
    )
    agent_h = [r for r in rows["heuristic"] if r["n_agents"] > 0]
    agent_q = [r for r in rows["qp"] if r["n_agents"] > 0]
    summary["paired"]["agent"] = _pair(agent_h, agent_q)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(args.md).write_text(_md(summary, summary["paired"]), encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
