"""Mid-size closed-loop CARLA protocol (S38, 75 runs).

The frozen S30 matrix is 5 scenarios x 3 engines x 3 seeds = 45 runs.
This wrapper defines and can execute a larger protocol:

    5 scenarios x 3 engines x 5 seeds = 75 runs

It never launches CARLA implicitly. ``--dry-run`` prints the exact matrix
and the command it would run. ``--run --yes`` delegates to the existing
``run_matrix.py`` and ``carla_metrics.py`` and writes new ``*_s38``
artifacts; no frozen artifact is touched.

DS/SR/HM are reported through the documented proxy in
``src/metrics_suite.py`` (route fraction, collisions, give-ups), because
the CARLA runs do not carry the benchmark's native infraction schema.

Writes experiments/carla_metrics_midsize_s38.json and
experiments/midsize_closed_loop_s38.{json,md}.
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from metrics_suite import ds_sr_hm, paired_comparisons  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
OUT_JSON = EXPERIMENTS / "midsize_closed_loop_s38.json"
OUT_MD = EXPERIMENTS / "midsize_closed_loop_s38.md"
METRIC_JSON = EXPERIMENTS / "carla_metrics_midsize_s38.json"


def protocol(seeds, scenarios, engines, log_dir):
    runs = []
    for seed in seeds:
        for scenario in scenarios:
            for engine in engines:
                runs.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "engine": engine,
                        "log_dir": str(log_dir),
                    }
                )
    return runs


def _run_rows(log_dir, seeds, scenarios, engines):
    per_run = []
    for seed in seeds:
        for scenario in scenarios:
            pattern = str(Path(log_dir) / f"{scenario}_{seed}_*.json")
            for path in sorted(glob.glob(pattern)):
                try:
                    run = json.loads(Path(path).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if run.get("engine") not in engines:
                    continue
                per_run.append(
                    {
                        "file": Path(path).name,
                        "scene_idx": f"{run.get('scenario')}_{run.get('seed')}",
                        "scenario": run.get("scenario"),
                        "seed": run.get("seed"),
                        "engine": run.get("engine"),
                        "status": run.get("status"),
                        "collided": run.get("collided"),
                        "sim_km": run.get("sim_km", 0.0),
                        "replans": run.get("replans", 0),
                        "give_ups": run.get("give_ups", 0),
                        "config": run.get("config") or {},
                        "outcome": (
                            "route_completed"
                            if run.get("status") == "distance_reached"
                            and not run.get("collided")
                            else (
                                "collision"
                                if run.get("collided")
                                else run.get("status")
                            )
                        ),
                    }
                )
    return per_run


def _md(ledger):
    p = ledger["protocol"]
    lines = [
        "# S38 - Mid-size closed-loop CARLA protocol",
        "",
        f"Scenarios: {', '.join(p['scenarios'])}",
        f"Engines: {', '.join(p['engines'])}",
        f"Seeds: {', '.join(str(s) for s in p['seeds'])}",
        f"Runs planned: {len(p['runs'])}",
        f"Log dir: `{p['log_dir']}`",
        "",
        "Status: " + ("executed" if ledger.get("executed") else "plan only (dry run)"),
        "",
    ]
    if ledger.get("executed"):
        ds = ledger.get("ds_sr_hm") or {}
        lines += [
            "## Proxy DS/SR/HM",
            "",
            f"- DS: {ds.get('DS')}",
            f"- SR: {ds.get('SR')}",
            f"- HM: {ds.get('HM')}",
            f"- Formula: {ds.get('formula')}",
            "",
            "| Engine | n | DS | SR % | HM |",
            "|---|---:|---:|---:|---:|",
        ]
        for engine, rec in (ds.get("by_engine") or {}).items():
            lines.append(
                f"| {engine} | {rec['n']} | {rec['DS']:.2f} "
                f"| {rec.get('SR_pct', 100 * rec['SR']):.1f} "
                f"| {rec['HM']:.2f} |"
            )
        paired = ledger.get("paired") or []
        if paired:
            lines += [
                "",
                "## Paired tests (matched scenario_seed; A - B)",
                "",
                "| A | B | n | b01/b10 | McNemar p | Δsim_km [95% CI] |",
                "|---|---|---:|---|---:|---|",
            ]
            for pair in paired:
                mcn = pair.get("mcnemar") or {}
                rec = (pair.get("continuous") or {}).get("sim_km")
                diff = (
                    "-"
                    if not rec
                    else (
                        f"{rec['point']:+.3f} "
                        f"[{rec['lo']:+.3f}, {rec['hi']:+.3f}]"
                    )
                )
                lines.append(
                    f"| {pair['a']} | {pair['b']} | {pair['n']} "
                    f"| {mcn.get('b01', '-')}/{mcn.get('b10', '-')} "
                    f"| {float(mcn.get('p_value', 1.0)):.3g} | {diff} |"
                )
    else:
        lines += [
            "No results are claimed. Run `--run --yes` with a provisioned",
            "CARLA server to execute the matrix.",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5")
    parser.add_argument("--engines", default="off,heuristic,qp")
    parser.add_argument("--plan-engine", default="lane")
    parser.add_argument("--max-distance", type=float, default=600)
    parser.add_argument("--max-minutes", type=float, default=6)
    parser.add_argument(
        "--log-dir", default=str(EXPERIMENTS / "runs_midsize_s38")
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    engines = [s.strip() for s in args.engines.split(",") if s.strip()]
    runs = protocol(seeds, scenarios, engines, args.log_dir)
    plan = {
        "protocol": {
            "seeds": seeds,
            "scenarios": scenarios,
            "engines": engines,
            "runs": runs,
            "log_dir": args.log_dir,
            "plan_engine": args.plan_engine,
            "max_distance_m": args.max_distance,
            "max_minutes": args.max_minutes,
        },
        "executed": False,
    }

    cmd = [
        sys.executable,
        str(EXPERIMENTS / "run_matrix.py"),
        "--seeds",
        ",".join(str(s) for s in seeds),
        "--scenarios",
        ",".join(scenarios),
        "--engines",
        ",".join(engines),
        "--plan-engine",
        args.plan_engine,
        "--max-distance",
        str(args.max_distance),
        "--max-minutes",
        str(args.max_minutes),
        "--log-dir",
        args.log_dir,
    ]
    print(f"{len(runs)} runs planned")
    print("command:", " ".join(cmd))

    if args.dry_run or not args.run:
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        OUT_MD.write_text(_md(plan), encoding="utf-8")
        print("dry run: wrote", OUT_JSON.name, "and", OUT_MD.name)
        return 0

    if not args.yes:
        print(
            "refusing to launch CARLA without --yes; this is a long, "
            "resource-heavy run",
            file=sys.stderr,
        )
        return 2

    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"run_matrix failed with exit {result.returncode}", file=sys.stderr)
        return result.returncode

    metric_cmd = [
        sys.executable,
        str(EXPERIMENTS / "carla_metrics.py"),
        "--runs",
        str(Path(args.log_dir) / "*.json"),
        "--out",
        str(METRIC_JSON),
    ]
    result = subprocess.run(metric_cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"carla_metrics failed with exit {result.returncode}", file=sys.stderr)
        return result.returncode

    per_run = _run_rows(args.log_dir, seeds, scenarios, engines)
    plan["executed"] = True
    plan["ds_sr_hm"] = ds_sr_hm(per_run)
    by_engine = {
        engine: [r for r in per_run if r["engine"] == engine]
        for engine in engines
    }
    plan["paired"] = paired_comparisons(
        by_engine, binary_key="collided", continuous=("sim_km",)
    )
    plan["n_parsed_runs"] = len(per_run)
    OUT_JSON.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    OUT_MD.write_text(_md(plan), encoding="utf-8")
    print("wrote", OUT_JSON.name, "and", OUT_MD.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
