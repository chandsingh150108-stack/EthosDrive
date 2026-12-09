"""ASP vs STL/SMT-style correction on the same ten warm contexts (S38).

Runs three independent repair methods on the frozen frame-corrected
contexts and scores all of them with the *same* ASP checker:

- ``asp_heuristic``: the production fixpoint corrector;
- ``asp_qp``: the ASP-constrained projected-gradient corrector;
- ``stl``: the discrete-time STL robustness-ascent baseline in
  ``src/stl.py`` (a REDriver-inspired repair over a rule subset).

The STL baseline is scored by ASP, not by its own robustness, so a plan
that satisfies only the STL subset is still reported honestly. The STL
subset covers speed, lane keeping, following, comfort and clearance; it
does not model signals, right-of-way, or VRU-specific rules, and the
speed spec uses a documented default cap where the map has no posted
limit.

Writes experiments/stl_baseline_s38.json and .md.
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
from metrics_suite import aggregate_openloop, latency_summary  # noqa: E402
from metrics_suite import paired_comparisons  # noqa: E402
from micp import MICPRepairer, micp_available  # noqa: E402
from neutral_oracle import evaluate as neutral_evaluate  # noqa: E402
from smt import SMTRepairer, smt_available  # noqa: E402
from stl import STLRepairer  # noqa: E402

ROOT = Path(__file__).parent.parent
FRAME = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
OUT = ROOT / "experiments" / "stl_baseline_s38.json"
MD = ROOT / "experiments" / "stl_baseline_s38.md"

REFERENCES_MS = {
    "REDriver_plan_validation": 2.5,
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
        "branch": _branch(),
    }


def _branch() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _l2(pred: np.ndarray, gt: np.ndarray) -> float:
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    diff = np.asarray(pred[:n], float) - np.asarray(gt[:n], float)
    return float(np.mean(np.linalg.norm(diff, axis=1)))


def _rules(violations) -> list:
    return sorted(
        {v["rule"] for v in violations if v.get("type") != "warning"}
    )


def _row(scene_idx, pred, gt, initial_safe, initial_rules, final_safe, residual,
         latency_ms, method, **extra):
    return {
        "scene_idx": int(scene_idx),
        "method": method,
        "initial_safe": bool(initial_safe),
        "initial_violations": sorted(initial_rules),
        "final_safe": bool(final_safe),
        "residual": sorted(residual),
        "newly_fixed": bool(not initial_safe and final_safe),
        "l2": _l2(pred, gt),
        "latency_ms": float(latency_ms),
        **extra,
    }


def run(args) -> dict:
    payload = json.loads(Path(args.frame).read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    checker = TrajectoryChecker(
        str(ROOT / "rules"), interstep_check=bool(args.interstep)
    )
    heuristic = TrajectoryCorrector(checker, on_failure="brake")
    qp = CorrectorQP(checker, on_failure="brake")
    stl = STLRepairer(
        max_iters=args.stl_iters, step_m=args.stl_step, tol=args.stl_tol
    )
    smt = SMTRepairer(timeout_ms=args.smt_timeout) if smt_available() else None
    micp = (
        MICPRepairer(time_limit_s=args.micp_timeout)
        if micp_available()
        else None
    )

    rows = {"asp_heuristic": [], "asp_qp": [], "stl": []}
    if smt is not None:
        rows["smt"] = []
    if micp is not None:
        rows["micp"] = []
    stl_robustness = []
    for sid, entry in sorted(scenes.items(), key=lambda kv: int(kv[0])):
        ctx = context_from_dump(entry)
        pred = np.asarray(ctx["pred"], dtype=np.float64)
        gt = np.asarray(ctx["gt"], dtype=np.float64)
        kwargs = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        agents = list(ctx["other_vehicles"] or [])

        t0 = time.perf_counter()
        safe, violations = checker.check(pred, **kwargs)
        initial_rules = _rules(violations)
        check_ms = (time.perf_counter() - t0) * 1000.0

        for method, engine in (
            ("asp_heuristic", heuristic),
            ("asp_qp", qp),
        ):
            started = time.perf_counter()
            error = None
            if safe:
                fixed = pred
                applied = []
            else:
                try:
                    fixed, applied = engine.correct(pred.copy(), **kwargs)
                except RuntimeError as exc:
                    fixed = pred
                    applied = []
                    error = str(exc)
            latency = (time.perf_counter() - started) * 1000.0
            final_safe, residual = checker.check(fixed, **kwargs)
            rows[method].append(
                _row(
                    sid,
                    fixed,
                    gt,
                    safe,
                    initial_rules,
                    final_safe,
                    _rules(residual),
                    latency,
                    method,
                    check_ms=check_ms,
                    corrections=len(applied),
                    error=error,
                    neutral=neutral_evaluate(
                        fixed, agents, ctx["map_data"]
                    ),
                )
            )

        started = time.perf_counter()
        repaired = stl.repair(pred, agents=agents, map_data=ctx["map_data"])
        stl_ms = (time.perf_counter() - started) * 1000.0
        final_safe, residual = checker.check(repaired["points"], **kwargs)
        rows["stl"].append(
            _row(
                sid,
                repaired["points"],
                gt,
                safe,
                initial_rules,
                final_safe,
                _rules(residual),
                stl_ms,
                "stl",
                check_ms=check_ms,
                iterations=repaired["iterations"],
                stl_initial_worst=repaired["initial_worst"],
                stl_final_worst=repaired["final_worst"],
                stl_fixed=repaired["fixed"],
                stl_worst_spec=repaired["worst_spec"],
                neutral=neutral_evaluate(
                    repaired["points"], agents, ctx["map_data"]
                ),
            )
        )
        stl_robustness.append(
            {
                "scene_idx": int(sid),
                "initial_worst": repaired["initial_worst"],
                "final_worst": repaired["final_worst"],
                "specs_initial": repaired["initial_specs"],
                "specs_final": repaired["final_specs"],
            }
        )

        if smt is not None:
            started = time.perf_counter()
            smt_result = smt.repair(pred, agents=agents, map_data=ctx["map_data"])
            smt_ms = (time.perf_counter() - started) * 1000.0
            final_safe, residual = checker.check(smt_result["points"], **kwargs)
            rows["smt"].append(
                _row(
                    sid,
                    smt_result["points"],
                    gt,
                    safe,
                    initial_rules,
                    final_safe,
                    _rules(residual),
                    smt_ms,
                    "smt",
                    check_ms=check_ms,
                    smt_status=smt_result["status"],
                    smt_initial_worst=smt_result["initial_worst"],
                    smt_final_worst=smt_result["final_worst"],
                    smt_fixed=smt_result["fixed"],
                    smt_deviation_m=smt_result["deviation_m"],
                    constraints=smt_result["constraints"],
                    neutral=neutral_evaluate(
                        smt_result["points"], agents, ctx["map_data"]
                    ),
                )
            )

        if micp is not None:
            started = time.perf_counter()
            micp_result = micp.repair(
                pred, agents=agents, map_data=ctx["map_data"]
            )
            micp_ms = (time.perf_counter() - started) * 1000.0
            final_safe, residual = checker.check(
                micp_result["points"], **kwargs
            )
            rows["micp"].append(
                _row(
                    sid,
                    micp_result["points"],
                    gt,
                    safe,
                    initial_rules,
                    final_safe,
                    _rules(residual),
                    micp_ms,
                    "micp",
                    check_ms=check_ms,
                    micp_status=micp_result["status"],
                    micp_initial_worst=micp_result["initial_worst"],
                    micp_final_worst=micp_result["final_worst"],
                    micp_fixed=micp_result["fixed"],
                    micp_deviation_m=micp_result["deviation_m"],
                    micp_binaries=micp_result["binaries"],
                    constraints=micp_result["constraints"],
                    neutral=neutral_evaluate(
                        micp_result["points"], agents, ctx["map_data"]
                    ),
                )
            )

    summaries = {
        method: aggregate_openloop(rows[method], method) for method in rows
    }
    latencies = {
        "checker": latency_summary(
            [r["check_ms"] for r in rows["asp_heuristic"]]
        ),
        "asp_heuristic": latency_summary(
            [r["latency_ms"] for r in rows["asp_heuristic"]]
        ),
        "asp_qp": latency_summary([r["latency_ms"] for r in rows["asp_qp"]]),
        "stl": latency_summary([r["latency_ms"] for r in rows["stl"]]),
    }
    if smt is not None:
        latencies["smt"] = latency_summary(
            [r["latency_ms"] for r in rows["smt"]]
        )
    if micp is not None:
        latencies["micp"] = latency_summary(
            [r["latency_ms"] for r in rows["micp"]]
        )
    return {
        "kind": "stl_baseline_s38",
        "provenance": _provenance(),
        "frame_contexts": str(Path(args.frame)),
        "interstep_check": bool(args.interstep),
        "stl_config": {
            "max_iters": args.stl_iters,
            "step_m": args.stl_step,
            "tol": args.stl_tol,
            "default_speed_limit": 13.4,
            "specs": [
                "speed_limit",
                "comfort",
                "lane_keeping",
                "following",
                "clearance",
            ],
        },
        "smt_config": (
            {
                "timeout_ms": args.smt_timeout,
                "speed_cap": "linear L1 cap (implies Euclidean cap)",
                "clearance": "axis-aligned disjunction at 5 m",
            }
            if smt is not None
            else None
        ),
        "micp_config": (
            {
                "time_limit_s": args.micp_timeout,
                "speed_cap": "12-gon inscribed in the Euclidean cap",
                "clearance": "8-direction octagon at 5 m (binary big-M)",
                "solver": "scipy.optimize.milp (HiGHS)",
            }
            if micp is not None
            else None
        ),
        "reference_latency_ms": REFERENCES_MS,
        "latency": latencies,
        "summaries": summaries,
        "paired": paired_comparisons(rows, binary_key="final_safe"),
        "stl_robustness": stl_robustness,
        "rows": rows,
    }


def _md(ledger: dict) -> str:
    lines = [
        "# S38 - ASP vs STL/SMT/MICP baselines on the ten warm contexts",
        "",
        "Frame-corrected warm contexts; CPU-only; all methods scored by",
        "the same ASP checker (`interstep_check=%s`)."
        % ledger["interstep_check"],
        "",
        "The STL baseline models speed, lane keeping, following, comfort",
        "and clearance only. The SMT baseline adds a z3 formulation with a",
        "conservative L1 speed cap and axis-aligned clearance. MICP is a",
        "HiGHS MILP with a 12-gon Euclidean speed cap and octagonal",
        "clearance. All are scored by ASP and by the independent neutral",
        "oracle. Where the map has no posted limit the speed cap is 13.4 m/s;",
        "clearance is aligned with the 5 m ASP bubble.",
        "",
        "| Method | N | Final | Fixed/unsafe | Collision | L2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, s in ledger["summaries"].items():
        succ = s["success"]
        coll = s["collision_proxy"]
        l2 = float(
            np.mean([r["l2"] for r in ledger["rows"][method]])
        ) if ledger["rows"][method] else 0.0
        lines.append(
            f"| {method} | {succ['n']} | {succ['n_final_safe']}/{succ['n']} "
            f"| {succ['n_newly_fixed']}/{succ['n_initial_unsafe']} "
            f"| {coll['residual_scenes']}/{coll['n']} | {l2:.3f} |"
        )
    lines += [
        "",
        "## Latency (ms)",
        "",
        "| Method | n | p50 | p95 | p99 | mean | max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, lat in ledger["latency"].items():
        lines.append(
            f"| {name} | {lat['n']} | {lat['p50'] or 0:.2f} "
            f"| {lat['p95'] or 0:.2f} | {lat['p99'] or 0:.2f} "
            f"| {lat['mean'] or 0:.2f} | {lat['max'] or 0:.2f} |"
        )
    lines += [
        "",
        "Reference lines: REDriver plan validation <2.5 ms; Repair-to-Drive",
        "repair mean 114.2 ms. These are different hosts and rule sets, so",
        "compare orders of magnitude, not exact values.",
    ]
    lines += [
        "",
        "## Neutral oracle (independent of ASP)",
        "",
        "| Method | Oracle | Collision | Lane viol | Speed viol | "
        "Comfort viol | Min clearance m |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, s in ledger["summaries"].items():
        n = s.get("neutral") or {}
        if not n or n.get("n", 0) == 0:
            continue
        clear = n.get("mean_min_clearance_m")
        clear_txt = "-" if clear is None else f"{clear:.2f}"
        lines.append(
            f"| {method} | {n['mean_oracle_score']:.1f} "
            f"| {n['collision_rate']:.2f} | {n['lane_violation_rate']:.2f} "
            f"| {n['speed_violation_rate']:.2f} "
            f"| {n['comfort_violation_rate']:.2f} | {clear_txt} |"
        )
    paired = ledger.get("paired") or []
    if paired:
        lines += [
            "",
            "## Paired tests (matched scenes; A - B)",
            "",
            "| A | B | n | b01/b10 | McNemar p | ΔL2 [95% CI] | "
            "ΔOracle [95% CI] |",
            "|---|---|---:|---|---:|---|---|",
        ]

        def _diff(record):
            if not record:
                return "-"
            return (
                f"{record['point']:+.3f} "
                f"[{record['lo']:+.3f}, {record['hi']:+.3f}]"
            )

        for pair in paired:
            mcn = pair.get("mcnemar") or {}
            cont = pair.get("continuous") or {}
            lines.append(
                f"| {pair['a']} | {pair['b']} | {pair['n']} "
                f"| {mcn.get('b01', '-')}/{mcn.get('b10', '-')} "
                f"| {float(mcn.get('p_value', 1.0)):.3g} "
                f"| {_diff(cont.get('l2'))} "
                f"| {_diff(cont.get('oracle_score'))} |"
            )
    lines += [
        "",
        "## Per-rule conformance (STL)",
        "",
        "| Rule | Initial scenes | Residual scenes | Fixed | New | Fix rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rule, rec in ledger["summaries"]["stl"]["rule_conformance"].items():
        fix = "-" if rec["fix_rate"] is None else f"{rec['fix_rate']:.2f}"
        lines.append(
            f"| {rule} | {rec['initial_scenes']} | {rec['residual_scenes']} "
            f"| {rec['fixed_scenes']} | {rec['new_scenes']} | {fix} |"
        )
    lines += [
        "",
        "## Per-scene",
        "",
        "| Scene | Method | Initial | Final | Residual | L2 | Latency ms |",
        "|---:|---|---|---|---|---:|---:|",
    ]
    for method, rows in ledger["rows"].items():
        for r in rows:
            lines.append(
                f"| {r['scene_idx']} | {method} | "
                f"{'safe' if r['initial_safe'] else 'unsafe'} | "
                f"{'safe' if r['final_safe'] else 'unsafe'} | "
                f"{', '.join(r['residual']) or '-'} | {r['l2']:.3f} | "
                f"{r['latency_ms']:.1f} |"
            )
    lines += [
        "",
        "## Honest reading",
        "",
        "- The STL baseline is a rule subset, so a low ASP final-safe rate",
        "  is expected when the initial violation is a cut-in, wrong-way,",
        "  or right-of-way case the STL specs do not model.",
        "- STL speed repair can fire where ASP is silent (no posted limits on",
        "  nuScenes), so the two methods do not see identical objectives.",
        "- SMT satisfies its own linear specs on `sat` scenes but can still",
        "  leave ASP residuals (wrong-way, longitudinal clearance) because the",
        "  SMT subset and thresholds differ; `unsat` returns the original plan.",
        "  This is a measured limitation, not a bug.",
        "- MICP is a stronger MILP encoding than z3 (Euclidean-polygon speed,",
        "  octagonal clearance), but it is still a linearised approximation and",
        "  is time-limited; its status and neutral-oracle score are reported.",
        "- These are ten open-loop contexts, not a closed-loop benchmark;",
        "  see experiments/midsize_* for the scale-out work.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", default=str(FRAME))
    parser.add_argument("--interstep", action="store_true", default=True)
    parser.add_argument("--no-interstep", dest="interstep", action="store_false")
    parser.add_argument("--stl-iters", type=int, default=12)
    parser.add_argument("--stl-step", type=float, default=1.5)
    parser.add_argument("--stl-tol", type=float, default=0.05)
    parser.add_argument("--smt-timeout", type=int, default=2000)
    parser.add_argument("--micp-timeout", type=float, default=3.0)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--md", default=str(MD))
    args = parser.parse_args()
    ledger = run(args)
    Path(args.out).write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )
    Path(args.md).write_text(_md(ledger), encoding="utf-8")
    print(
        json.dumps(
            {
                method: {
                    "success": block["success"],
                    "latency": ledger["latency"][method],
                }
                for method, block in ledger["summaries"].items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
