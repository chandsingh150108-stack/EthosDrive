#!/usr/bin/env python3
"""Run multi-seed CARLA closed-loop matrix.

Usage: python experiments/run_matrix.py [--seeds 1,2,3]
       [--scenarios S1,S2,S3,S4,S5]
       [--engines off,heuristic,qp,stl,smt,micp]
       [--plan-engine lane] [--nav-cmd right]
       [--resume] [--dry-run]
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
PY = sys.executable

SCENARIOS = ["S1", "S2", "S3", "S4", "S5"]
ENGINES = ["off", "heuristic", "qp", "stl", "smt", "micp"]
PLAN_ENGINES = ["neural", "lane"]
NAV_CMDS = ["right", "left", "straight"]
SEEDS = [1, 2, 3]


def _split_csv(raw):
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    else:
        items = [s.strip() for s in str(raw).split(",")]
    return [s for s in items if s]


def parse_seeds(raw):
    items = _split_csv(raw)
    if not items:
        raise ValueError("seeds list is empty")
    seeds = []
    for item in items:
        try:
            seeds.append(int(item))
        except ValueError:
            raise ValueError(f"invalid seed: {item!r}")
    return seeds


def parse_scenarios(raw):
    scenarios = _split_csv(raw)
    if not scenarios:
        raise ValueError("scenarios list is empty")
    unknown = [s for s in scenarios if s not in SCENARIOS]
    if unknown:
        raise ValueError(
            f"unknown scenario(s): {','.join(unknown)}; "
            f"allowed: {','.join(SCENARIOS)}"
        )
    return scenarios


def parse_engines(raw):
    engines = _split_csv(raw)
    if not engines:
        raise ValueError("engines list is empty")
    unknown = [e for e in engines if e not in ENGINES]
    if unknown:
        raise ValueError(
            f"unknown engine(s): {','.join(unknown)}; "
            f"allowed: {','.join(ENGINES)}"
        )
    return engines


def validate_config(
    seeds,
    scenarios,
    engines,
    plan_engine="lane",
    nav_cmd="right",
    max_distance=600,
    max_minutes=6,
):
    """Validate and normalize a matrix configuration or raise ValueError."""
    seeds = parse_seeds(seeds)
    scenarios = parse_scenarios(scenarios)
    engines = parse_engines(engines)
    if plan_engine not in PLAN_ENGINES:
        raise ValueError(
            f"unknown plan engine: {plan_engine!r}; "
            f"allowed: {','.join(PLAN_ENGINES)}"
        )
    if nav_cmd not in NAV_CMDS:
        raise ValueError(
            f"unknown nav-cmd: {nav_cmd!r}; allowed: {','.join(NAV_CMDS)}"
        )
    try:
        max_distance = float(max_distance)
        max_minutes = float(max_minutes)
    except (TypeError, ValueError):
        raise ValueError("max-distance and max-minutes must be numeric")
    if max_distance <= 0 or max_minutes <= 0:
        raise ValueError("max-distance and max-minutes must be positive")
    return {
        "seeds": seeds,
        "scenarios": scenarios,
        "engines": engines,
        "plan_engine": plan_engine,
        "nav_cmd": nav_cmd,
        "max_distance": max_distance,
        "max_minutes": max_minutes,
    }


def build_run_cmd(
    scenario,
    seed,
    engine,
    plan_engine="lane",
    max_distance=600,
    max_minutes=6,
    log_dir=None,
    nav_cmd="right",
):
    """Build the subprocess command for one closed-loop run."""
    cmd = [
        sys.executable,
        str(ROOT / "run_closed_loop.py"),
        "--scenario",
        scenario,
        "--seed",
        str(seed),
        "--engine",
        engine,
        "--plan-engine",
        plan_engine,
        "--nav-cmd",
        nav_cmd,
        "--max-distance",
        str(max_distance),
        "--max-minutes",
        str(max_minutes),
    ]
    if log_dir:
        cmd.extend(["--log-dir", str(log_dir)])
    return cmd


def run_one(
    scenario,
    seed,
    engine,
    plan_engine="lane",
    max_distance=600,
    max_minutes=6,
    log_dir=None,
    nav_cmd="right",
):
    """Run a single closed-loop experiment via subprocess."""
    cmd = build_run_cmd(
        scenario,
        seed,
        engine,
        plan_engine=plan_engine,
        max_distance=max_distance,
        max_minutes=max_minutes,
        log_dir=log_dir,
        nav_cmd=nav_cmd,
    )

    print(f"  RUN: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=max_minutes * 60 + 120
    )

    if result.returncode != 0:
        print(f"  FAILED (exit {result.returncode}): {result.stderr[:200]}")
        return None

    # Parse the last line for the output path
    for line in result.stdout.strip().split("\n"):
        if line.startswith("[run_closed]"):
            parts = line.split()
            # Extract the JSON filename
            for part in parts:
                if part.endswith(".json"):
                    return part
    return None


def _float_equal(a, b, tol=1e-6):
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def is_completed_run(
    path,
    scenario,
    seed,
    engine,
    plan_engine=None,
    nav_cmd=None,
    max_distance=None,
    max_minutes=None,
):
    """Deterministically check whether ``path`` is a completed run JSON.

    A completed run is a readable JSON object matching scenario/seed/engine
    with a non-empty status string and a rows list. When the run carries a
    config block, execution parameters that were supplied must also match.
    Corrupt, partial, summary, or manifest JSONs are not considered complete.
    """
    path = Path(path)
    if not path.is_file():
        return False
    try:
        with open(path) as f:
            run = json.load(f)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(run, dict):
        return False
    if run.get("scenario") != scenario:
        return False
    if run.get("seed") != seed:
        return False
    if run.get("engine") != engine:
        return False
    status = run.get("status")
    if not isinstance(status, str) or not status:
        return False
    if not isinstance(run.get("rows"), list):
        return False
    cfg = run.get("config")
    if isinstance(cfg, dict):
        if (
            plan_engine is not None
            and cfg.get("plan_engine") is not None
            and cfg.get("plan_engine") != plan_engine
        ):
            return False
        if (
            nav_cmd is not None
            and cfg.get("nav_cmd") is not None
            and cfg.get("nav_cmd") != nav_cmd
        ):
            return False
        if (
            max_distance is not None
            and cfg.get("max_distance_m") is not None
            and not _float_equal(cfg.get("max_distance_m"), max_distance)
        ):
            return False
        if (
            max_minutes is not None
            and cfg.get("max_minutes") is not None
            and not _float_equal(cfg.get("max_minutes"), max_minutes)
        ):
            return False
    return True


def find_completed_run(
    log_dir,
    scenario,
    seed,
    engine,
    plan_engine=None,
    nav_cmd=None,
    max_distance=None,
    max_minutes=None,
):
    """Return the newest completed run JSON for a matrix cell, or None."""
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return None
    stem = f"{scenario}_{seed}_{engine}"
    candidates = []
    for p in log_dir.glob(f"{stem}*.json"):
        if p.name == f"{stem}.json" or p.name.startswith(f"{stem}_"):
            candidates.append(p)
    for p in sorted(candidates, key=lambda item: item.name, reverse=True):
        if is_completed_run(
            p,
            scenario,
            seed,
            engine,
            plan_engine=plan_engine,
            nav_cmd=nav_cmd,
            max_distance=max_distance,
            max_minutes=max_minutes,
        ):
            return p
    return None


def _git_value(args):
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def git_provenance():
    return {
        "git_sha": _git_value(["rev-parse", "HEAD"]),
        "git_branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
    }


def write_manifest(log_dir, config, stamp, resume=False, dry_run=False):
    """Write a concise provenance manifest alongside the run artifacts."""
    provenance = git_provenance()
    manifest = {
        "timestamp": time.time(),
        "git_sha": provenance["git_sha"],
        "git_branch": provenance["git_branch"],
        "config": dict(config),
        "seeds": config["seeds"],
        "scenarios": config["scenarios"],
        "engines": config["engines"],
        "plan_engine": config["plan_engine"],
        "nav_cmd": config["nav_cmd"],
        "resume": bool(resume),
        "dry_run": bool(dry_run),
        "command": list(sys.argv),
        "python": sys.executable,
        "python_version": platform.python_version(),
    }
    manifest_path = Path(log_dir) / f"matrix_manifest_{stamp}.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--scenarios", default="S1,S2,S3,S4,S5")
    parser.add_argument(
        "--engines", default="off,heuristic,qp", help=f"comma list from {ENGINES}"
    )
    parser.add_argument("--plan-engine", default="lane")
    parser.add_argument(
        "--nav-cmd",
        default="right",
        choices=["right", "left", "straight"],
        help="S34: planner nav-command head (neural engine only)",
    )
    parser.add_argument("--max-distance", type=float, default=600)
    parser.add_argument("--max-minutes", type=float, default=6)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip matrix cells that already have a completed run JSON",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print planned commands without creating files or running CARLA",
    )
    args = parser.parse_args(argv)

    try:
        config = validate_config(
            args.seeds,
            args.scenarios,
            args.engines,
            plan_engine=args.plan_engine,
            nav_cmd=args.nav_cmd,
            max_distance=args.max_distance,
            max_minutes=args.max_minutes,
        )
    except ValueError as exc:
        parser.error(str(exc))

    seeds = config["seeds"]
    scenarios = config["scenarios"]
    engines = config["engines"]

    log_dir = Path(args.log_dir) if args.log_dir else ROOT / "runs"
    total = len(seeds) * len(scenarios) * len(engines)
    print(
        f"Running {total} experiments: seeds={seeds}, "
        f"scenarios={scenarios}, engines={engines}"
    )
    print(f"Log dir: {log_dir}")

    if args.dry_run:
        skipped = 0
        for seed in seeds:
            for scenario in scenarios:
                for engine in engines:
                    if args.resume:
                        existing = find_completed_run(
                            log_dir,
                            scenario,
                            seed,
                            engine,
                            plan_engine=config["plan_engine"],
                            nav_cmd=config["nav_cmd"],
                            max_distance=config["max_distance"],
                            max_minutes=config["max_minutes"],
                        )
                        if existing:
                            print(f"  SKIP (existing): {existing}")
                            skipped += 1
                            continue
                    cmd = build_run_cmd(
                        scenario,
                        seed,
                        engine,
                        plan_engine=config["plan_engine"],
                        max_distance=config["max_distance"],
                        max_minutes=config["max_minutes"],
                        log_dir=log_dir,
                        nav_cmd=config["nav_cmd"],
                    )
                    print(f"  RUN: {' '.join(cmd)}")
        print(
            f"Dry run: {total - skipped} to run, {skipped} skipped; "
            "no commands executed"
        )
        return 0

    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = str(int(time.time()))
    manifest_file = write_manifest(
        log_dir, config, stamp, resume=args.resume, dry_run=args.dry_run
    )
    print(f"Manifest saved to {manifest_file}")

    results = []
    for seed in seeds:
        for scenario in scenarios:
            for engine in engines:
                print(
                    f"\n[{len(results)+1}/{total}] {scenario} seed={seed} engine={engine}"
                )
                if args.resume:
                    existing = find_completed_run(
                        log_dir,
                        scenario,
                        seed,
                        engine,
                        plan_engine=config["plan_engine"],
                        nav_cmd=config["nav_cmd"],
                        max_distance=config["max_distance"],
                        max_minutes=config["max_minutes"],
                    )
                    if existing:
                        results.append(
                            {
                                "scenario": scenario,
                                "seed": seed,
                                "engine": engine,
                                "output": existing.name,
                                "status": "skipped",
                            }
                        )
                        print(f"  -> SKIP (existing): {existing.name}")
                        continue
                try:
                    out_file = run_one(
                        scenario,
                        seed,
                        engine,
                        config["plan_engine"],
                        config["max_distance"],
                        config["max_minutes"],
                        log_dir,
                        nav_cmd=config["nav_cmd"],
                    )
                    if out_file:
                        results.append(
                            {
                                "scenario": scenario,
                                "seed": seed,
                                "engine": engine,
                                "output": out_file,
                                "status": "completed",
                            }
                        )
                        print(f"  -> {out_file}")
                    else:
                        results.append(
                            {
                                "scenario": scenario,
                                "seed": seed,
                                "engine": engine,
                                "status": "failed",
                            }
                        )
                        print("  -> FAILED")
                except subprocess.TimeoutExpired:
                    results.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "engine": engine,
                            "status": "timeout",
                        }
                    )
                    print("  -> TIMEOUT")
                except Exception as e:
                    results.append(
                        {
                            "scenario": scenario,
                            "seed": seed,
                            "engine": engine,
                            "status": f"error: {e}",
                        }
                    )
                    print(f"  -> ERROR: {e}")

    # Save summary
    summary_file = log_dir / f"matrix_summary_{stamp}.json"
    with open(summary_file, "w") as f:
        json.dump(
            {
                "seeds": seeds,
                "scenarios": scenarios,
                "engines": engines,
                "results": results,
                "timestamp": time.time(),
            },
            f,
            indent=2,
        )
    print(f"\nSummary saved to {summary_file}")

    # Print summary table
    print("\nSUMMARY:")
    for r in results:
        print(f"  {r['scenario']} seed={r['seed']} engine={r['engine']}: {r['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
