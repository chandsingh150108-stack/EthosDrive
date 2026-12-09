"""Mid-size open-loop benchmark for ASP vs STL (S38).

Why open loop: CommonRoad, highD, inD and Fail2Drive are not on this
machine, and downloading them is out of scope for this branch. This
harness therefore provides:

1. a runnable mid-size set expanded from the ten real warm contexts by
   perturbing the tracked agents (lateral/longitudinal/time/scale);
2. a generic JSON loader for a scenario list in the internal schema;
3. explicit, documented stubs for the native dataset adapters, so the
   next step is wiring a path, not inventing a new protocol.

The synthetic set is **open loop and derived from ten real scenes**; it
is a scale-out robustness check, not a substitute for a closed-loop
benchmark. The closed-loop protocol lives in ``midsize_closed_loop.py``.

Writes experiments/midsize_openloop_s38.json and .md.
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
OUT = ROOT / "experiments" / "midsize_openloop_s38.json"
MD = ROOT / "experiments" / "midsize_openloop_s38.md"

EXTERNAL_SOURCES = {
    "commonroad": {
        "expected": "CommonRoad XML/PB scenario -> ego initial state, "
        "dynamic obstacles, lanelet network",
        "hint": "wired: install commonroad-io in the asp-safety env and use "
        "--source commonroad --external PATH (or --source commonroad-selftest).",
    },
    "highd": {
        "expected": "highD recording -> per-frame ego + surrounding tracks",
        "hint": "download highD (https://www.highd-dataset.com), then map "
        "tracks to agents and the lane centerline to map_data['lanes'].",
    },
    "ind": {
        "expected": "inD recording -> per-frame ego + surrounding tracks",
        "hint": "download inD (https://www.ind-dataset.com), then map "
        "tracks to agents and the intersection lanes to map_data['lanes'].",
    },
    "fail2drive": {
        "expected": "Fail2Drive CARLA route -> closed-loop rows",
        "hint": "use experiments/midsize_closed_loop.py; Fail2Drive is a "
        "closed-loop protocol, not an open-loop context dump.",
    },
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


def _scenario(sid, pred, gt, agents, map_data):
    return {
        "id": str(sid),
        "pred": np.asarray(pred, dtype=np.float64),
        "gt": np.asarray(gt, dtype=np.float64),
        "agents": [np.asarray(a, dtype=np.float64) for a in agents],
        "map_data": map_data or {},
    }


def load_contexts(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    out = []
    for sid, entry in sorted(scenes.items(), key=lambda kv: int(kv[0])):
        ctx = context_from_dump(entry)
        out.append(
            _scenario(
                sid,
                ctx["pred"],
                ctx["gt"],
                ctx["other_vehicles"] or [],
                ctx["map_data"],
            )
        )
    return out


def _perturb_agent(traj: np.ndarray, rng) -> np.ndarray:
    arr = np.asarray(traj, dtype=float)
    if len(arr) == 0:
        return arr
    dy = rng.uniform(-1.5, 1.5)
    dx = rng.uniform(-2.0, 2.0)
    scale = rng.uniform(0.85, 1.15)
    base = arr[0].copy()
    out = base + (arr - base) * scale
    out[:, 0] += dx
    out[:, 1] += dy
    shift = int(rng.integers(-1, 2))
    if shift > 0:
        out = np.vstack([np.repeat(out[:1], shift, axis=0), out[:-shift]])
    elif shift < 0:
        out = np.vstack([out[-shift:], np.repeat(out[-1:], -shift, axis=0)])
    return out


def synthetic_expand(scenarios, copies: int, seed: int):
    out = []
    for copy in range(copies):
        for scenario in scenarios:
            rng = np.random.default_rng(
                int(seed) + 1000 * copy + int(scenario["id"])
            )
            agents = [_perturb_agent(a, rng) for a in scenario["agents"]]
            out.append(
                _scenario(
                    f"{scenario['id']}#{copy}",
                    scenario["pred"],
                    scenario["gt"],
                    agents,
                    scenario["map_data"],
                )
            )
    return out


def load_scenarios_json(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("scenarios") if isinstance(payload, dict) else payload
    out = []
    for i, entry in enumerate(entries or []):
        agents = entry.get("agents") or []
        if isinstance(agents, dict):
            agents = [a.get("trajectory", a) for a in agents.values()]
        out.append(
            _scenario(
                entry.get("id", i),
                entry["pred"],
                entry.get("gt") or entry["pred"],
                agents,
                entry.get("map_data") or {},
            )
        )
    return out


def load_source(source: str, path: Path, copies: int, seed: int, external,
                planner: str = "route"):
    if source == "contexts":
        return load_contexts(path)
    if source == "synthetic":
        return synthetic_expand(load_contexts(path), copies, seed)
    if source == "json":
        if not external:
            raise ValueError("--source json requires --external PATH")
        return load_scenarios_json(Path(external))
    if source in ("commonroad", "commonroad-selftest"):
        from commonroad_adapter import (
            build_selftest_scenario,
            commonroad_available,
            load_commonroad,
            load_commonroad_dir,
        )

        if not commonroad_available():
            raise NotImplementedError(
                "commonroad-io is not installed in this interpreter; run "
                "with the asp-safety env or pip install commonroad-io"
            )
        target = external
        if source == "commonroad-selftest":
            target = str(build_selftest_scenario())
        if not target:
            raise ValueError("--source commonroad requires --external PATH")
        target_path = Path(target)
        if target_path.is_dir():
            return load_commonroad_dir(str(target_path), planner=planner)
        return load_commonroad(str(target_path), planner=planner)
    if source in EXTERNAL_SOURCES:
        info = EXTERNAL_SOURCES[source]
        raise NotImplementedError(
            f"native '{source}' adapter not wired on this branch. "
            f"Expected: {info['expected']}. Hint: {info['hint']}"
        )
    raise ValueError(f"unknown source: {source}")


def _rules(violations):
    return sorted({v["rule"] for v in violations if v.get("type") != "warning"})


def _l2(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return float(np.mean(np.linalg.norm(np.asarray(a[:n]) - np.asarray(b[:n]), axis=1)))


def _row(scenario_id, method, initial_safe, initial_rules, final_safe,
         residual, latency_ms, l2, **extra):
    return {
        "scene_idx": scenario_id,
        "method": method,
        "initial_safe": bool(initial_safe),
        "initial_violations": sorted(initial_rules),
        "final_safe": bool(final_safe),
        "residual": sorted(residual),
        "newly_fixed": bool(not initial_safe and final_safe),
        "latency_ms": float(latency_ms),
        "l2": float(l2),
        **extra,
    }


def run(args, scenarios=None):
    if scenarios is None:
        scenarios = load_source(
            args.source,
            Path(args.frame),
            args.copies,
            args.seed,
            args.external,
            planner=getattr(args, "planner", "route"),
        )
    if args.max_scenes:
        scenarios = scenarios[: args.max_scenes]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "smt" in methods and not smt_available():
        print("[midsize] z3 not available; dropping smt", file=sys.stderr)
        methods = [m for m in methods if m != "smt"]
    if "micp" in methods and not micp_available():
        print("[midsize] scipy.milp not available; dropping micp", file=sys.stderr)
        methods = [m for m in methods if m != "micp"]

    checker = TrajectoryChecker(
        str(ROOT / "rules"), interstep_check=bool(args.interstep)
    )
    heuristic = TrajectoryCorrector(checker, on_failure="brake")
    qp = CorrectorQP(checker, on_failure="brake")
    stl = STLRepairer(max_iters=args.stl_iters, step_m=args.stl_step)
    smt = SMTRepairer(timeout_ms=args.smt_timeout) if "smt" in methods else None
    micp = (
        MICPRepairer(time_limit_s=args.micp_timeout)
        if "micp" in methods
        else None
    )

    rows = {m: [] for m in methods}
    for scenario in scenarios:
        pred = scenario["pred"]
        gt = scenario["gt"]
        agents = scenario["agents"]
        map_data = scenario["map_data"]
        kwargs = {"map_data": map_data, "other_vehicles": agents or None}
        t0 = time.perf_counter()
        initial_safe, violations = checker.check(pred, **kwargs)
        check_ms = (time.perf_counter() - t0) * 1000.0
        initial_rules = _rules(violations)

        for method in methods:
            started = time.perf_counter()
            error = None
            extra = {}
            if method == "none" or initial_safe:
                fixed = pred
            elif method == "asp_heuristic":
                try:
                    fixed, _ = heuristic.correct(pred.copy(), **kwargs)
                except RuntimeError as exc:
                    fixed = pred
                    error = str(exc)
            elif method == "asp_qp":
                try:
                    fixed, _ = qp.correct(pred.copy(), **kwargs)
                except RuntimeError as exc:
                    fixed = pred
                    error = str(exc)
            elif method == "stl":
                repaired = stl.repair(pred, agents=agents, map_data=map_data)
                fixed = repaired["points"]
                extra = {
                    "stl_initial_worst": repaired["initial_worst"],
                    "stl_final_worst": repaired["final_worst"],
                    "stl_fixed": repaired["fixed"],
                    "iterations": repaired["iterations"],
                }
            elif method == "smt":
                repaired = smt.repair(pred, agents=agents, map_data=map_data)
                fixed = repaired["points"]
                extra = {
                    "smt_status": repaired["status"],
                    "smt_initial_worst": repaired["initial_worst"],
                    "smt_final_worst": repaired["final_worst"],
                    "smt_fixed": repaired["fixed"],
                    "smt_deviation_m": repaired["deviation_m"],
                    "constraints": repaired["constraints"],
                }
            elif method == "micp":
                repaired = micp.repair(
                    pred, agents=agents, map_data=map_data
                )
                fixed = repaired["points"]
                extra = {
                    "micp_status": repaired["status"],
                    "micp_initial_worst": repaired["initial_worst"],
                    "micp_final_worst": repaired["final_worst"],
                    "micp_fixed": repaired["fixed"],
                    "micp_deviation_m": repaired["deviation_m"],
                    "micp_binaries": repaired["binaries"],
                    "constraints": repaired["constraints"],
                }
            else:
                raise ValueError(f"unknown method: {method}")
            latency = (time.perf_counter() - started) * 1000.0
            final_safe, residual = checker.check(fixed, **kwargs)
            rows[method].append(
                _row(
                    scenario["id"],
                    method,
                    initial_safe,
                    initial_rules,
                    final_safe,
                    _rules(residual),
                    latency,
                    _l2(fixed, gt),
                    check_ms=check_ms,
                    error=error,
                    neutral=neutral_evaluate(fixed, agents, map_data),
                    **extra,
                )
            )

    summaries = {m: aggregate_openloop(rows[m], m) for m in methods}
    latencies = {
        m: latency_summary([r["latency_ms"] for r in rows[m]]) for m in methods
    }
    return {
        "kind": "midsize_openloop_s38",
        "provenance": _provenance(),
        "protocol": {
            "source": args.source,
            "copies": int(args.copies),
            "seed": int(args.seed),
            "n_scenarios": len(scenarios),
            "interstep_check": bool(args.interstep),
            "scenario_paths": sorted(
                {str(s.get("path")) for s in scenarios if s.get("path")}
            ),
            "note": (
                "synthetic set is open-loop and derived from ten real "
                "contexts; CommonRoad XML/PB is wired; highD/inD/Fail2Drive "
                "remain stubs"
            ),
        },
        "summaries": summaries,
        "latency": latencies,
        "paired": paired_comparisons(rows, binary_key="final_safe"),
        "rows": rows,
    }


def _md(ledger):
    p = ledger["protocol"]
    lines = [
        "# S38 - Mid-size open-loop benchmark",
        "",
        f"Source: `{p['source']}` · scenarios: {p['n_scenarios']} · "
        f"copies: {p['copies']} · interstep: {p['interstep_check']}",
        "",
        f"_{p['note']}_",
        "",
        "| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | "
        "Oracle | L2 mean | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, s in ledger["summaries"].items():
        succ = s["success"]
        coll = s["collision_proxy"]
        lat = ledger["latency"][method]
        l2 = float(
            np.mean([r["l2"] for r in ledger["rows"][method]])
        ) if ledger["rows"][method] else 0.0
        oracle = (s.get("neutral") or {}).get("mean_oracle_score")
        oracle_txt = "-" if oracle is None else f"{oracle:.1f}"
        lines.append(
            f"| {method} | {succ['n_final_safe']}/{succ['n']} "
            f"| {succ['n_newly_fixed']}/{succ['n_initial_unsafe']} "
            f"| {coll['residual_scenes']}/{coll['n']} | {oracle_txt} "
            f"| {l2:.3f} | {lat['p50'] or 0:.2f} | {lat['p95'] or 0:.2f} |"
        )
    lines += [
        "",
        "## Neutral oracle components",
        "",
        "| Method | Collision | Lane | Speed | Comfort | "
        "Min clearance m | Progress m |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method, s in ledger["summaries"].items():
        n = s.get("neutral") or {}
        if not n or n.get("n", 0) == 0:
            continue
        clear = n.get("mean_min_clearance_m")
        clear_txt = "-" if clear is None else f"{clear:.2f}"
        lines.append(
            f"| {method} | {n['collision_rate']:.2f} "
            f"| {n['lane_violation_rate']:.2f} "
            f"| {n['speed_violation_rate']:.2f} "
            f"| {n['comfort_violation_rate']:.2f} "
            f"| {clear_txt} | {n['mean_progress_m']:.2f} |"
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
        "## Per-rule conformance (each method)",
        "",
        "| Rule | ASP-heur residual | ASP-QP residual | STL residual | "
        "SMT residual | MICP residual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rules = sorted(
        {
            rule
            for s in ledger["summaries"].values()
            for rule in s["rule_conformance"]
        }
    )
    for rule in rules:
        def _res(method):
            rec = (
                ledger["summaries"]
                .get(method, {})
                .get("rule_conformance", {})
                .get(rule)
            )
            return "-" if not rec else rec["residual_scenes"]

        lines.append(
            f"| {rule} | {_res('asp_heuristic')} | {_res('asp_qp')} "
            f"| {_res('stl')} | {_res('smt')} | {_res('micp')} |"
        )
    lines += ["", "## Honest reading", ""]
    if str(ledger["protocol"].get("source", "")).startswith("commonroad"):
        lines += [
            "- CommonRoad source: the ego plan is a route-following Frenet",
            "  plan (official route IDs when available, in-repo fallback",
            "  otherwise); `gt = pred`, so L2 is not meaningful for this source.",
            "- Official scenarios contain signals, right-of-way, and map detail",
            "  the CV adapter does not model; treat this as a shield stress test,",
            "  not a CommonRoad benchmark score.",
            "- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.",
        ]
    else:
        lines += [
            "- The synthetic set changes the surrounding agents, not the ego",
            "  plan, so it measures robustness to context shifts, not new routes.",
            "- CommonRoad XML/PB is wired (`--source commonroad` or",
            "  `--source commonroad-selftest`); highD/inD/Fail2Drive remain stubs.",
            "- DS/SR/HM are closed-loop metrics and are not reported here; the",
            "  closed-loop protocol is experiments/midsize_closed_loop.py.",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="synthetic")
    parser.add_argument("--frame", default=str(FRAME))
    parser.add_argument("--external", default=None)
    parser.add_argument(
        "--planner", default="frenet", choices=["route", "frenet", "cv"]
    )
    parser.add_argument("--copies", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--methods", default="none,asp_heuristic,asp_qp,stl,smt,micp")
    parser.add_argument("--interstep", action="store_true", default=True)
    parser.add_argument("--no-interstep", dest="interstep", action="store_false")
    parser.add_argument("--stl-iters", type=int, default=12)
    parser.add_argument("--stl-step", type=float, default=1.5)
    parser.add_argument("--smt-timeout", type=int, default=2000)
    parser.add_argument("--micp-timeout", type=float, default=3.0)
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--md", default=str(MD))
    args = parser.parse_args()
    try:
        ledger = run(args)
    except NotImplementedError as exc:
        print(f"[midsize] {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )
    Path(args.md).write_text(_md(ledger), encoding="utf-8")
    print(json.dumps(ledger["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
