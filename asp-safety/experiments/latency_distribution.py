"""Latency distribution for checker, correctors and the STL baseline (S38).

Reports p50/p95/p99/mean/max instead of a single mean, so the numbers can
sit next to REDriver (<2.5 ms plan validation) and Repair-to-Drive
(114.2 ms mean repair) honestly. The reference lines are different hosts
and rule sets; compare orders of magnitude, not exact values.

Writes experiments/latency_distribution_s38.json and .md.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from metrics_suite import latency_summary  # noqa: E402
from stl import STLRepairer, build_specs, evaluate, lane_geom  # noqa: E402
from stl import limits_from_map, trace_from_points  # noqa: E402

ROOT = Path(__file__).parent.parent
FRAME = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
OUT = ROOT / "experiments" / "latency_distribution_s38.json"
MD = ROOT / "experiments" / "latency_distribution_s38.md"

REFERENCE_MS = {
    "REDriver_plan_validation_avg": 2.5,
    "REDriver_plan_validation_max": 12.0,
    "RepairToDrive_repair_mean": 114.2,
}


def _provenance() -> dict:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        sha = None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git_sha": sha,
    }


def _time_call(fn):
    started = time.perf_counter()
    result = fn()
    return result, (time.perf_counter() - started) * 1000.0


def run(args) -> dict:
    payload = json.loads(Path(args.frame).read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    items = sorted(scenes.items(), key=lambda kv: int(kv[0]))
    if args.max_scenes:
        items = items[: args.max_scenes]

    bare = TrajectoryChecker(str(ROOT / "rules"), interstep_check=False)
    inter = TrajectoryChecker(str(ROOT / "rules"), interstep_check=True)
    heuristic = TrajectoryCorrector(inter, on_failure="brake")
    qp = CorrectorQP(inter, on_failure="brake")
    stl = STLRepairer(max_iters=args.stl_iters, step_m=args.stl_step)

    rows = []
    for sid, entry in items:
        ctx = context_from_dump(entry)
        pred = np.asarray(ctx["pred"], dtype=np.float64)
        kwargs = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        agents = list(ctx["other_vehicles"] or [])
        geom = lane_geom(ctx["map_data"])
        limits = limits_from_map(ctx["map_data"])
        specs = build_specs(limits, len(pred))
        stl_initial = evaluate(specs, trace_from_points(pred, agents, geom))

        check_result, _ = _time_call(lambda: bare.check(pred, **kwargs))
        row = {
            "scene_idx": int(sid),
            "initial_safe": bool(check_result[0]),
            "stl_initial_worst": float(stl_initial["worst"]),
            "checker_bare_ms": [],
            "checker_interstep_ms": [],
            "asp_heuristic_ms": [],
            "asp_qp_ms": [],
            "stl_ms": [],
        }
        for _ in range(args.repeats):
            _, ms = _time_call(lambda: bare.check(pred, **kwargs))
            row["checker_bare_ms"].append(ms)
            _, ms = _time_call(lambda: inter.check(pred, **kwargs))
            row["checker_interstep_ms"].append(ms)
            _, ms = _time_call(lambda: heuristic.correct(pred.copy(), **kwargs))
            row["asp_heuristic_ms"].append(ms)
            _, ms = _time_call(lambda: qp.correct(pred.copy(), **kwargs))
            row["asp_qp_ms"].append(ms)
            _, ms = _time_call(
                lambda: stl.repair(pred, agents=agents, map_data=ctx["map_data"])
            )
            row["stl_ms"].append(ms)
        rows.append(row)

    flat = lambda key, only_unsafe=False: [  # noqa: E731
        v
        for r in rows
        if (not only_unsafe or not r["initial_safe"])
        for v in r[key]
    ]
    summaries = {
        "checker_bare_all": latency_summary(flat("checker_bare_ms")),
        "checker_interstep_all": latency_summary(flat("checker_interstep_ms")),
        "asp_heuristic_unsafe": latency_summary(flat("asp_heuristic_ms", True)),
        "asp_qp_unsafe": latency_summary(flat("asp_qp_ms", True)),
        "stl_all": latency_summary(flat("stl_ms")),
        "stl_violated": latency_summary(
            [
                v
                for r in rows
                if r["stl_initial_worst"] < args.stl_tol
                for v in r["stl_ms"]
            ]
        ),
    }
    return {
        "kind": "latency_distribution_s38",
        "provenance": _provenance(),
        "frame_contexts": str(Path(args.frame)),
        "repeats": int(args.repeats),
        "stl_iters": int(args.stl_iters),
        "reference_latency_ms": REFERENCE_MS,
        "summaries": summaries,
        "rows": rows,
    }


def _md(ledger: dict) -> str:
    lines = [
        "# S38 - Latency distribution",
        "",
        f"Frame-corrected warm contexts; repeats={ledger['repeats']}; CPU-only.",
        "Correctors are measured on unsafe scenes; the checker on all scenes.",
        "",
        "| Series | n | p50 | p95 | p99 | mean | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in ledger["summaries"].items():
        lines.append(
            f"| {name} | {s['n']} | {s['p50'] or 0:.2f} "
            f"| {s['p95'] or 0:.2f} | {s['p99'] or 0:.2f} "
            f"| {s['mean'] or 0:.2f} | {s['max'] or 0:.2f} |"
        )
    lines += [
        "",
        "## Reference lines",
        "",
        "| Reference | ms |",
        "|---|---:|",
    ]
    for name, val in ledger["reference_latency_ms"].items():
        lines.append(f"| {name} | {val:.2f} |")
    lines += [
        "",
        "REDriver and Repair-to-Drive are different hosts, languages and rule",
        "sets. This table is for order-of-magnitude honesty: the checker is in",
        "the tens-of-ms range, the correctors are in the seconds range.",
        "",
        "## Per-scene",
        "",
        "| Scene | Initial | Checker bare p50 | Corrector heur p50 | QP p50 | STL p50 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in ledger["rows"]:
        def _p50(vals):
            return float(np.median(vals)) if vals else 0.0

        lines.append(
            f"| {r['scene_idx']} | {'safe' if r['initial_safe'] else 'unsafe'} "
            f"| {_p50(r['checker_bare_ms']):.2f} "
            f"| {_p50(r['asp_heuristic_ms']):.2f} "
            f"| {_p50(r['asp_qp_ms']):.2f} "
            f"| {_p50(r['stl_ms']):.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", default=str(FRAME))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--stl-iters", type=int, default=12)
    parser.add_argument("--stl-step", type=float, default=1.5)
    parser.add_argument("--stl-tol", type=float, default=0.05)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--md", default=str(MD))
    args = parser.parse_args()
    ledger = run(args)
    Path(args.out).write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )
    Path(args.md).write_text(_md(ledger), encoding="utf-8")
    print(json.dumps(ledger["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
