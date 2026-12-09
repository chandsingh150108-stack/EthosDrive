"""Paired stats for the frozen CARLA multi-seed matrix (S38).

The 75-run seeds-1-5 matrix could not be executed on this rig: CARLA
crashed at map load on the AMD iGPU and a windowed RTX run froze the
machine. This script therefore reports paired McNemar/bootstrap on the
existing frozen S30 45-run matrix (seeds 1-3, five scenarios, three
engines) under ``experiments/runs_multiseed/``. It never launches CARLA
and never overwrites the frozen aggregate.

Usage:
    python experiments/carla_paired_s38.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from metrics_suite import ds_sr_hm, paired_comparisons  # noqa: E402
from midsize_closed_loop import _run_rows  # noqa: E402

EXPERIMENTS = ROOT / "experiments"
LOG_DIR = EXPERIMENTS / "runs_multiseed"
OUT_JSON = EXPERIMENTS / "carla_paired_s38.json"
OUT_MD = EXPERIMENTS / "carla_paired_s38.md"

SEEDS = [1, 2, 3]
SCENARIOS = ["S1", "S2", "S3", "S4", "S5"]
ENGINES = ["off", "heuristic", "qp"]

NOTE = (
    "Source: frozen S30 45-run CARLA matrix (seeds 1-3). The 75-run "
    "seeds-1-5 matrix was not executed: CARLA crashed at map load on the "
    "AMD iGPU, and a windowed run on the RTX GPU froze the machine. "
    "No 75-run results are claimed."
)


def main() -> int:
    per_run = _run_rows(str(LOG_DIR), SEEDS, SCENARIOS, ENGINES)
    if not per_run:
        print(f"no runs matched in {LOG_DIR}", file=sys.stderr)
        return 1
    by_engine = {
        engine: [r for r in per_run if r["engine"] == engine]
        for engine in ENGINES
    }
    ds = ds_sr_hm(per_run)
    paired = paired_comparisons(
        by_engine, binary_key="collided", continuous=("sim_km",)
    )
    ledger = {
        "kind": "carla_paired_s38",
        "source": str(LOG_DIR),
        "note": NOTE,
        "n_runs": len(per_run),
        "seeds": SEEDS,
        "scenarios": SCENARIOS,
        "engines": ENGINES,
        "ds_sr_hm": ds,
        "paired": paired,
        "per_run": per_run,
    }
    OUT_JSON.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    lines = [
        "# S38 - Paired stats, frozen CARLA matrix",
        "",
        f"Source: `{LOG_DIR}` · runs: {len(per_run)} · seeds: {SEEDS}",
        "",
        f"_{NOTE}_",
        "",
        "McNemar: b01 = A no collision / B collision; b10 = A collision / "
        "B no collision. Continuous: mean A - B, 95% percentile bootstrap.",
        "",
        "## Proxy DS/SR/HM (per engine)",
        "",
        "| Engine | n | Collisions | DS | SR % | HM |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for engine, rec in (ds.get("by_engine") or {}).items():
        group = by_engine.get(engine, [])
        collisions = sum(1 for r in group if r.get("collided"))
        lines.append(
            f"| {engine} | {rec['n']} | {collisions}/{rec['n']} "
            f"| {rec['DS']:.2f} | {rec.get('SR_pct', 100 * rec['SR']):.1f} "
            f"| {rec['HM']:.2f} |"
        )
    lines += [
        "",
        "## Paired tests (matched scenario_seed)",
        "",
        "| A | B | n | b01 | b10 | McNemar p | Δsim_km [95% CI] |",
        "|---|---|---:|---:|---:|---:|---|",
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
            f"| {mcn.get('b01', '-')} | {mcn.get('b10', '-')} "
            f"| {float(mcn.get('p_value', 1.0)):.3g} | {diff} |"
        )
    lines += [
        "",
        "## Collision events (per run)",
        "",
        "| scenario | seed | engine | collided | sim_km | status |",
        "|---|---:|---|---|---:|---|",
    ]
    for run in per_run:
        if run.get("collided"):
            lines.append(
                f"| {run['scenario']} | {run['seed']} | {run['engine']} "
                f"| {run['collided']} | {run['sim_km']:.3f} | {run['status']} |"
            )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name} ({len(per_run)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
