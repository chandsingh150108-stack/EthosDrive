"""CARLA closed-loop metrics aggregator (P25-C).

Parses run JSONs produced by run_closed_loop.py under
experiments/runs/ and emits the frozen metric set (nextstep.md 7.2)

    python experiments/carla_metrics.py [--runs "experiments/runs/*.json"]

Writes experiments/carla_metrics.json and prints a per-run table.

Engines: off (no shield) | heuristic | qp | stl | smt | micp.

Metrics (mean over completed runs unless noted):
  collision_rate_pct   share of runs whose ego collided
  route_completion_pct share with status distance_reached and no collision
  safe_hold_pct        wall_cap runs with no collision (hazard survived)
  violations_per_mile  ASP violations / driven miles (per status; the
                       all-run mean is dominated by tiny hold distances)
  intervention_rate    replans where the shield materially changed the plan
  replan_wall_ms       per-replan wall time (planner+checker+corrector)
  frame_drop_rate      dropped sensor synchros / replans
  by_status / by_outcome / by_scenario_engine / by_seed slices
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MILES_PER_KM = 0.621371
ENGINES = ("off", "heuristic", "qp", "stl", "smt", "micp")


def _rows(run):
    return run.get("rows", [])


def _is_run_record(run):
    """True for a closed-loop run JSON, false for summaries/manifests."""
    return (
        isinstance(run, dict)
        and isinstance(run.get("rows"), list)
        and "scenario" in run
        and "seed" in run
        and "engine" in run
        and "status" in run
    )


def _n_violations(run):
    return sum(len(r.get("violations") or []) for r in _rows(run))


def _n_corrected(run):
    if run.get("engine", "off") == "off":
        return 0
    n = 0
    for r in _rows(run):
        l2 = r.get("safe_vs_plan_l2")
        flags = r.get("fix_flags") or []
        touched = (l2 is not None and l2 > 0.0) or ("revert_to_plan" in flags)
        n += int(touched)
    return n


def _exec_ms_mean(run):
    rows = _rows(run)
    if not rows:
        return None
    vals = [r.get("exec_ms") for r in rows if r.get("exec_ms")]
    return sum(vals) / len(vals) if vals else None


def _outcome(status, collided):
    """Route completion vs safe hazard hold vs collision/stall."""
    if collided:
        return "collision"
    if status == "distance_reached":
        return "route_completed"
    if status == "wall_cap":
        return "safe_hazard_hold"
    if status == "stalled":
        return "stalled"
    return status or "unknown"


def _mean_of(items, key):
    vals = [it[key] for it in items if it.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _group_summary(items):
    """Compact per-group metrics for status/scenario/seed slices."""
    n = len(items)
    return {
        "n_runs": n,
        "collisions": sum(1 for it in items if it["collided"]),
        "collision_rate_pct": (
            100.0 * sum(1 for it in items if it["collided"]) / n if n else None
        ),
        "route_completion_rate_pct": (
            100.0 * sum(1 for it in items if it["outcome"] == "route_completed") / n
            if n
            else None
        ),
        "safe_hold_rate_pct": (
            100.0 * sum(1 for it in items if it["outcome"] == "safe_hazard_hold") / n
            if n
            else None
        ),
        "intervention_rate": _mean_of(items, "intervention_rate"),
        "violations_per_mile": _mean_of(items, "violations_per_mile"),
        "replan_wall_ms_mean": _mean_of(items, "exec_ms_mean"),
        "sim_km_mean": _mean_of(items, "sim_km"),
        "collided_runs": [it["file"] for it in items if it["collided"]],
    }


def _grouped(per_run, key_fn):
    groups = {}
    for it in per_run:
        groups.setdefault(key_fn(it), []).append(it)
    return {k: _group_summary(v) for k, v in sorted(groups.items())}


def aggregate(paths):
    per_run = []
    for p in paths:
        try:
            run = json.load(open(p))
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [skip] {p}: {e}")
            continue
        if not _is_run_record(run):
            print(f"  [skip] {p}: not a run JSON")
            continue
        rows = _rows(run)
        n_rep = max(run.get("replans", 0), len(rows), 1)
        km = run.get("sim_km", 0.0)
        item = {
            "file": os.path.basename(p),
            "scenario": run.get("scenario"),
            "seed": run.get("seed"),
            "engine": run.get("engine"),
            "plan_engine": (run.get("config") or {}).get("plan_engine")
            or run.get("plan_engine"),
            "status": run.get("status"),
            "collided": run.get("collided"),
            "sim_km": km,
            "violations": _n_violations(run),
            "violations_per_mile": (_n_violations(run) / max(km * MILES_PER_KM, 1e-6)),
            "replans": n_rep,
            "corrected_rows": _n_corrected(run),
            "intervention_rate": _n_corrected(run) / n_rep,
            "frame_drops": run.get("frame_drops", 0),
            "exec_ms_mean": _exec_ms_mean(run),
        }
        item["outcome"] = _outcome(item["status"], item["collided"])
        per_run.append(item)

    def _mean(key):
        vals = [it[key] for it in per_run if it[key] is not None]
        return sum(vals) / len(vals) if vals else None

    def _pct(num, den):
        return 100.0 * num / den if den else None

    route = [it for it in per_run if it["outcome"] == "route_completed"]
    safe_hold = [it for it in per_run if it["outcome"] == "safe_hazard_hold"]
    n = len(per_run)
    summary = (
        per_run
        and {
            "n_runs": n,
            "n_collided": sum(1 for it in per_run if it["collided"]),
            "collision_rate_pct": _pct(sum(1 for it in per_run if it["collided"]), n),
            "route_completion_rate_pct": _pct(len(route), n),
            "safe_hold_rate_pct": _pct(len(safe_hold), n),
            "collision_rate_pct_route_completed": _pct(
                sum(1 for it in route if it["collided"]), len(route)
            ),
            "collision_rate_pct_safe_hold": _pct(
                sum(1 for it in safe_hold if it["collided"]), len(safe_hold)
            ),
            "violations_per_mile": _mean("violations_per_mile"),
            "intervention_rate": _mean("intervention_rate"),
            "replan_wall_ms_mean": _mean("exec_ms_mean"),
            "frame_drop_rate": _mean("frame_drops") / max(_mean("replans"), 1.0),
            "by_status": _grouped(per_run, lambda it: it["status"] or "unknown"),
            "by_outcome": _grouped(per_run, lambda it: it["outcome"]),
            "by_engine": _grouped(per_run, lambda it: it["engine"] or "unknown"),
            "by_scenario_engine": _grouped(
                per_run, lambda it: f"{it['scenario']}|{it['engine']}"
            ),
            "by_seed": _grouped(per_run, lambda it: str(it["seed"])),
            "per_run": per_run,
        }
        or {}
    )
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--runs",
        default="experiments/runs/*.json",
        help="glob of run JSON(s); paths relative to repo root",
    )
    ap.add_argument("--out", default=str(ROOT / "experiments" / "carla_metrics.json"))
    args = ap.parse_args(argv)

    pattern = args.runs
    if not os.path.isabs(pattern) and not pattern.startswith("experiments"):
        pattern = str(ROOT / pattern)
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"no runs matched: {pattern}")
        return 1
    print(f"aggregating {len(paths)} run(s)")

    summary = aggregate(paths)
    if not summary:
        print("no valid runs parsed")
        return 1

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)

    def _n(v, fmt):
        return "n/a" if v is None else format(v, fmt)

    print(f"\ncollision_rate_pcnt  " f"{_n(summary['collision_rate_pct'], '.1f')}")
    print(f"route_completion_pct " f"{_n(summary['route_completion_rate_pct'], '.1f')}")
    print(f"safe_hold_pct        " f"{_n(summary['safe_hold_rate_pct'], '.1f')}")
    print(
        f"collision_route_pct  "
        f"{_n(summary['collision_rate_pct_route_completed'], '.1f')}"
    )
    print(
        f"collision_hold_pct   " f"{_n(summary['collision_rate_pct_safe_hold'], '.1f')}"
    )
    print(f"viol_per_mile        " f"{_n(summary['violations_per_mile'], '.2f')}")
    print(f"intervention_rate    " f"{_n(summary['intervention_rate'], '.3f')}")
    print(f"replan_wall_ms_mean  " f"{_n(summary['replan_wall_ms_mean'], '.0f')}")
    print(f"frame_drop_rate      " f"{_n(summary['frame_drop_rate'], '.4f')}")

    print("\nby status:")
    for status, g in summary["by_status"].items():
        print(
            f"  {status:>15} n={g['n_runs']:>2} "
            f"coll={_n(g['collision_rate_pct'], '.1f')}% "
            f"route={_n(g['route_completion_rate_pct'], '.1f')}% "
            f"hold={_n(g['safe_hold_rate_pct'], '.1f')}% "
            f"intv={_n(g['intervention_rate'], '.3f')} "
            f"viol/mi={_n(g['violations_per_mile'], '.1f')}"
        )

    print(
        "\n"
        + "  ".join(
            f"{h:>11}"
            for h in [
                "run",
                "scen",
                "eng",
                "plan",
                "km",
                "viol",
                "intv",
                "ms",
                "col",
                "outcome",
                "status",
            ]
        )
    )
    for it in summary["per_run"]:
        name = it["file"][:24]
        print(
            f"{name[:11]:>11}  {it['scenario'] or '-':>4} "
            f"{(it['engine'] or '-'):>9} {(it['plan_engine'] or '-'):>6} "
            f"{it['sim_km']:>6.2f} {it['violations']:>4} "
            f"{it['intervention_rate']:>6.3f} "
            f"{(it['exec_ms_mean'] or 0):>7.0f} "
            f"{str(it['collided']):>5} {it['outcome']:>16} "
            f"{it['status']}"
        )
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
