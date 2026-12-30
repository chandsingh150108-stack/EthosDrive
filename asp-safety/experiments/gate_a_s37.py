"""S37 Gate A: frame-corrected L2 and anchor-locked repair baseline.

Runs the CPU-only frozen warm contexts through the checker and both
correctors with the anchor contract enabled.  Reports:

- raw vs lidar->ego frame L2 on the checker grid;
- initial-safe and newly-fixed-of-unsafe rates with explicit
  denominators;
- anchor-valid fixes (T=0 bit-identical to the input);
- start-state uncorrectable counts.

Writes experiments/gate_a_s37.json and .md by default.  Frozen mini
artifacts are not overwritten when explicit --out/--md paths are supplied.

Usage (from asp-safety/):
    python experiments/gate_a_s37.py
"""

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import clingo  # noqa: E402
import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402
from data_loader import context_from_dump  # noqa: E402

ROOT = Path(__file__).parent.parent
RAW = ROOT / "experiments" / "warm_contexts_s34.json"
FRAME = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
OUT = ROOT / "experiments" / "gate_a_s37.json"
MD = ROOT / "experiments" / "gate_a_s37.md"


def _provenance():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except Exception:
        sha = None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "clingo": clingo.__version__,
        "git_sha": sha,
    }


def _l2(pred, gt):
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    diff = np.asarray(pred[:n], float) - np.asarray(gt[:n], float)
    return float(np.mean(np.linalg.norm(diff, axis=1)))


def _engine(name, checker):
    if name == "heuristic":
        return TrajectoryCorrector(checker)
    return CorrectorQP(checker)


def _anchor_stats(corrector):
    stats = getattr(corrector, "last_stats", {}) or {}
    anchor = stats.get("anchor")
    if not anchor:
        anchor = (stats.get("fallback") or {}).get("anchor", {})
    return anchor or {}


def _run_set(path, engine_name, rules_dir, interstep_check=False):
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    rows = []
    for sid, entry in sorted(scenes.items(), key=lambda kv: int(kv[0])):
        ctx = context_from_dump(entry)
        pred = np.asarray(ctx["pred"], dtype=np.float32)
        gt = np.asarray(ctx["gt"], dtype=np.float32)
        kwargs = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        checker = TrajectoryChecker(
            str(rules_dir), interstep_check=bool(interstep_check)
        )
        corrector = _engine(engine_name, checker)
        safe, violations = checker.check(pred, **kwargs)
        error = None
        start_state = False
        anchor_moved = False
        applied = []
        if safe:
            fixed = pred
        else:
            try:
                fixed, applied = corrector.correct(pred, **kwargs)
                anchor_stats = _anchor_stats(corrector)
                start_state = bool(
                    anchor_stats.get("start_state_uncorrectable", False)
                )
                anchor_moved = bool(anchor_stats.get("moved", False))
            except RuntimeError as exc:
                fixed = pred
                error = str(exc)
                anchor_stats = _anchor_stats(corrector)
                start_state = bool(
                    anchor_stats.get("start_state_uncorrectable", False)
                )
                anchor_moved = bool(anchor_stats.get("moved", False))
        final_safe, residual = checker.check(fixed, **kwargs)
        anchor_valid = bool(
            fixed.shape == pred.shape
            and np.allclose(fixed[0], pred[0], atol=1e-9)
        )
        rows.append(
            {
                "scene_idx": int(sid),
                "l2": _l2(pred, gt),
                "initial_safe": bool(safe),
                "initial_violations": sorted(
                    {v["rule"] for v in violations if v.get("type") != "warning"}
                ),
                "final_safe": bool(final_safe),
                "newly_fixed": bool(not safe and final_safe),
                "anchor_valid": anchor_valid,
                "anchor_moved_stat": anchor_moved,
                "start_state_uncorrectable": start_state,
                "residual": sorted(
                    {
                        v["rule"]
                        for v in residual
                        if v.get("type") != "warning"
                    }
                ),
                "corrections": len(applied),
                "error": error,
            }
        )
    return rows


def _summary(rows):
    initial_safe = [r for r in rows if r["initial_safe"]]
    unsafe = [r for r in rows if not r["initial_safe"]]
    newly_fixed = [r for r in unsafe if r["newly_fixed"]]
    anchor_valid = [r for r in newly_fixed if r["anchor_valid"]]
    return {
        "n": len(rows),
        "n_initial_safe": len(initial_safe),
        "n_initial_unsafe": len(unsafe),
        "n_final_safe": sum(1 for r in rows if r["final_safe"]),
        "n_newly_fixed": len(newly_fixed),
        "fixed_of_unsafe": (len(newly_fixed) / len(unsafe)) if unsafe else 0.0,
        "n_anchor_valid_fixed": len(anchor_valid),
        "anchor_valid_fixed_of_unsafe": (
            len(anchor_valid) / len(unsafe) if unsafe else 0.0
        ),
        "n_anchor_moved": sum(1 for r in rows if r["anchor_moved_stat"]),
        "n_start_state_uncorrectable": sum(
            1 for r in rows if r["start_state_uncorrectable"]
        ),
        "n_errors": sum(1 for r in rows if r["error"]),
        "l2_mean": float(np.mean([r["l2"] for r in rows])) if rows else 0.0,
        "l2_median": float(np.median([r["l2"] for r in rows])) if rows else 0.0,
    }


def _md(ledger):
    lines = [
        "# S37 Gate A - Frame-corrected L2 and anchor-locked baseline",
        "",
        "Frozen 10-scene warm contexts; CPU-only; no model re-run.",
        f"Inter-step check: {ledger['interstep_check']}",
        "",
        "| Set | Engine | N | L2 mean | Initial safe | "
        "Newly fixed / unsafe | Anchor-valid fixed / unsafe | "
        "Start-state uncorrectable |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, block in ledger["runs"].items():
        s = block["summary"]
        lines.append(
            f"| {block['contexts']} | {block['engine']} | {s['n']} | "
            f"{s['l2_mean']:.3f} | {s['n_initial_safe']}/{s['n']} | "
            f"{s['n_newly_fixed']}/{s['n_initial_unsafe']} "
            f"({s['fixed_of_unsafe']:.3f}) | "
            f"{s['n_anchor_valid_fixed']}/{s['n_initial_unsafe']} "
            f"({s['anchor_valid_fixed_of_unsafe']:.3f}) | "
            f"{s['n_start_state_uncorrectable']} |"
        )
    lines += [
        "",
        "| Scene | Set | Engine | L2 | Initial | Final | Anchor valid | Residual |",
        "|---:|---|---|---:|---|---|---|---|",
    ]
    for block in ledger["runs"].values():
        for row in block["rows"]:
            lines.append(
                f"| {row['scene_idx']} | {block['contexts']} | "
                f"{block['engine']} | {row['l2']:.3f} | "
                f"{'safe' if row['initial_safe'] else 'unsafe'} | "
                f"{'safe' if row['final_safe'] else 'unsafe'} | "
                f"{row['anchor_valid']} | "
                f"{', '.join(row['residual']) or '-'} |"
            )
    return "\n".join(lines) + "\n"


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rules-dir", default=str(ROOT / "rules"))
    parser.add_argument("--engines", default="heuristic,qp")
    parser.add_argument("--raw", default=str(RAW))
    parser.add_argument("--frame", default=str(FRAME))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--md", default=str(MD))
    parser.add_argument("--interstep", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    runs = {}
    for engine in [e.strip() for e in args.engines.split(",") if e.strip()]:
        for label, path in (("raw", Path(args.raw)), ("frame", Path(args.frame))):
            if not path.exists():
                raise FileNotFoundError(path)
            rows = _run_set(
                path,
                engine,
                args.rules_dir,
                interstep_check=args.interstep,
            )
            runs[f"{label}_{engine}"] = {
                "contexts": label,
                "engine": engine,
                "summary": _summary(rows),
                "rows": rows,
            }
    ledger = {
        "kind": "gate_a_s37",
        "provenance": _provenance(),
        "raw_contexts": str(args.raw),
        "frame_contexts": str(args.frame),
        "interstep_check": bool(args.interstep),
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )
    md_path = Path(args.md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_md(ledger), encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in runs.items()}, indent=2))


if __name__ == "__main__":
    main()
