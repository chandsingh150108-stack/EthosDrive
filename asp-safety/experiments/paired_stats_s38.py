"""Compute paired McNemar/bootstrap stats across methods (S38).

Reads the existing S38 artifacts, adds a ``paired`` block to each, and
writes a combined report. No model/corrector rerun is required.

Binary outcome: ``final_safe`` (McNemar b01 = A unsafe/B safe, b10 = A
safe/B unsafe). Continuous: L2 and neutral-oracle score (paired bootstrap
of mean A - B, 95% percentile interval).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from metrics_suite import paired_comparisons  # noqa: E402
from commonroad_benchmark import _benchmark_md  # noqa: E402
from midsize_openloop import _md as openloop_md  # noqa: E402
from stl_baseline import _md as stl_md  # noqa: E402

EXPERIMENTS = ROOT / "experiments"
OUT_JSON = EXPERIMENTS / "paired_stats_s38.json"
OUT_MD = EXPERIMENTS / "paired_stats_s38.md"

ARTIFACTS = {
    "stl_baseline_s38": stl_md,
    "midsize_openloop_s38": openloop_md,
    "commonroad_official_frenet_s38": _benchmark_md,
    "commonroad_benchmark_frenet_s38": _benchmark_md,
}


def _fmt(record):
    if not record:
        return "-"
    return (
        f"{record['point']:+.3f} "
        f"[{record['lo']:+.3f}, {record['hi']:+.3f}]"
    )


def main() -> int:
    combined = {}
    lines = [
        "# S38 - Paired McNemar / bootstrap across methods",
        "",
        "Matched items: scene id (open loop) or scenario_seed (closed loop).",
        "McNemar: b01 = A unsafe / B safe; b10 = A safe / B unsafe.",
        "Continuous: mean A - B with a 95% paired-bootstrap interval.",
        "",
    ]
    for stem, md_fn in ARTIFACTS.items():
        path = EXPERIMENTS / f"{stem}.json"
        if not path.exists():
            continue
        ledger = json.loads(path.read_text(encoding="utf-8"))
        rows = ledger.get("rows") or {}
        paired = paired_comparisons(rows, binary_key="final_safe")
        ledger["paired"] = paired
        path.write_text(
            json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
        )
        (EXPERIMENTS / f"{stem}.md").write_text(
            md_fn(ledger), encoding="utf-8"
        )
        combined[stem] = paired
        lines += [f"## {stem}", ""]
        if not paired:
            lines += ["No matched pairs.", ""]
            continue
        lines += [
            "| A | B | n | b01 | b10 | McNemar p | ΔL2 [95% CI] | "
            "ΔOracle [95% CI] |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ]
        for pair in paired:
            mcn = pair.get("mcnemar") or {}
            cont = pair.get("continuous") or {}
            lines.append(
                f"| {pair['a']} | {pair['b']} | {pair['n']} "
                f"| {mcn.get('b01', '-')} | {mcn.get('b10', '-')} "
                f"| {float(mcn.get('p_value', 1.0)):.3g} "
                f"| {_fmt(cont.get('l2'))} "
                f"| {_fmt(cont.get('oracle_score'))} |"
            )
        lines.append("")
    OUT_JSON.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
