"""S37 P1: migrate cached warm contexts from lidar to ego frame (CPU-only).

This does not re-run SparseDrive.  It applies the per-sample LIDAR_TOP
calibration to the stored prediction trajectories in:

- experiments/warm_contexts_s34.json
- experiments/warm_windows_s36.json

For an already-anchored 4-point prediction, T=0 remains ``[0, 0]`` and
only ``t > 0`` is transformed.  GT, agents, and map data are already
ego-frame and are left untouched.

Writes new ``*_frame_s37.json`` files and a comparison ledger.  Frozen
S34/S36 artifacts are never overwritten.

Usage (from asp-safety/):
    python experiments/migrate_contexts_s37.py

Defaults preserve the frozen mini paths; pass explicit --contexts/--windows
and --out-* paths for held-out outputs (with --skip-windows/--skip-contexts
as appropriate).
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

from frames import NuScenesCalibrationIndex  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_DATA = Path("C:/data/sets/nuscenes")
CONTEXTS = ROOT / "experiments" / "warm_contexts_s34.json"
WINDOWS = ROOT / "experiments" / "warm_windows_s36.json"
OUT_CONTEXTS = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
OUT_WINDOWS = ROOT / "experiments" / "warm_windows_s36_frame_s37.json"
OUT_LEDGER = ROOT / "experiments" / "frame_migration_s37.json"
OUT_MD = ROOT / "experiments" / "frame_migration_s37.md"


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


def _l2(pred, gt) -> float:
    n = min(len(pred), len(gt))
    if n == 0:
        return 0.0
    diff = np.asarray(pred[:n], dtype=np.float64) - np.asarray(
        gt[:n], dtype=np.float64
    )
    return float(np.mean(np.linalg.norm(diff, axis=1)))


def _transform_anchored(pred, transform):
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
        return arr
    return transform.points(arr, anchored=True)


def _migrate_contexts(index, contexts_path=CONTEXTS, out_contexts_path=OUT_CONTEXTS):
    payload = json.loads(Path(contexts_path).read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    rows = []
    for sid, entry in scenes.items():
        scene_idx = int(sid)
        transform = index.transform_for_scene(scene_idx)
        raw = np.asarray(entry["pred_traj"], dtype=np.float32)
        fixed = _transform_anchored(raw, transform)
        entry["pred_traj"] = fixed.tolist()
        entry["frame"] = "ego"
        entry["frame_migration"] = "lidar_to_ego_s37"
        gt = entry.get("gt_traj", [])
        rows.append(
            {
                "source": "warm_contexts_s34",
                "scene_idx": scene_idx,
                "sample_idx": None,
                "l2_raw": _l2(raw, gt),
                "l2_frame": _l2(fixed, gt),
                "pred_raw_end": raw[-1].tolist(),
                "pred_frame_end": fixed[-1].tolist(),
                "gt_end": list(gt[min(len(fixed), len(gt)) - 1])
                if len(gt)
                else None,
                "calibration": index.provenance(scene_idx),
            }
        )
    payload.setdefault("meta", {})
    payload["meta"]["frame_migrated_s37"] = True
    payload["meta"]["frame_migration"] = "lidar_to_ego_s37"
    out_path = Path(out_contexts_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return rows


def _migrate_windows(index, windows_path=WINDOWS, out_windows_path=OUT_WINDOWS):
    payload = json.loads(Path(windows_path).read_text(encoding="utf-8"))
    scenes = payload.get("scenes", {})
    rows = []
    for key, entry in scenes.items():
        scene_idx = int(entry.get("scene_idx", int(key.split(":")[0])))
        sample_idx = int(entry.get("sample_idx", int(key.split(":")[1])))
        transform = index.transform_for_scene(scene_idx, sample_idx)
        raw = np.asarray(entry["pred_traj"], dtype=np.float32)
        fixed = _transform_anchored(raw, transform)
        entry["pred_traj"] = fixed.tolist()
        entry["frame"] = "ego"
        entry["frame_migration"] = "lidar_to_ego_s37"
        gt = entry.get("gt_traj", [])
        rows.append(
            {
                "source": "warm_windows_s36",
                "window": key,
                "scene_idx": scene_idx,
                "sample_idx": sample_idx,
                "l2_raw": _l2(raw, gt),
                "l2_frame": _l2(fixed, gt),
                "pred_raw_end": raw[-1].tolist(),
                "pred_frame_end": fixed[-1].tolist(),
                "gt_end": list(gt[min(len(fixed), len(gt)) - 1])
                if len(gt)
                else None,
                "calibration": index.provenance(scene_idx, sample_idx),
            }
        )
    payload.setdefault("meta", {})
    payload["meta"]["frame_migrated_s37"] = True
    payload["meta"]["frame_migration"] = "lidar_to_ego_s37"
    out_path = Path(out_windows_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return rows


def _summary(rows):
    raw = [r["l2_raw"] for r in rows]
    frame = [r["l2_frame"] for r in rows]
    return {
        "n": len(rows),
        "l2_raw_mean": float(np.mean(raw)) if raw else 0.0,
        "l2_frame_mean": float(np.mean(frame)) if frame else 0.0,
        "l2_raw_median": float(np.median(raw)) if raw else 0.0,
        "l2_frame_median": float(np.median(frame)) if frame else 0.0,
        "improved": int(sum(1 for a, b in zip(raw, frame) if b < a)),
        "worsened": int(sum(1 for a, b in zip(raw, frame) if b > a)),
    }


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA))
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--contexts", default=str(CONTEXTS))
    parser.add_argument("--windows", default=str(WINDOWS))
    parser.add_argument("--out-contexts", default=str(OUT_CONTEXTS))
    parser.add_argument("--out-windows", default=str(OUT_WINDOWS))
    parser.add_argument(
        "--out-ledger", "--out", dest="out_ledger", default=str(OUT_LEDGER)
    )
    parser.add_argument(
        "--out-md", "--md", dest="out_md", default=str(OUT_MD)
    )
    parser.add_argument("--skip-contexts", action="store_true")
    parser.add_argument("--skip-windows", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    index = NuScenesCalibrationIndex(args.data_dir, args.version)
    context_rows = (
        []
        if args.skip_contexts
        else _migrate_contexts(
            index,
            contexts_path=args.contexts,
            out_contexts_path=args.out_contexts,
        )
    )
    window_rows = (
        []
        if args.skip_windows
        else _migrate_windows(
            index,
            windows_path=args.windows,
            out_windows_path=args.out_windows,
        )
    )
    ledger = {
        "kind": "frame_migration_s37",
        "provenance": _provenance(),
        "data_dir": str(args.data_dir),
        "version": args.version,
        "contexts_input": str(args.contexts),
        "windows_input": str(args.windows),
        "contexts_output": str(args.out_contexts),
        "windows_output": str(args.out_windows),
        "contexts": context_rows,
        "windows": window_rows,
        "summary_contexts": _summary(context_rows),
        "summary_windows": _summary(window_rows) if window_rows else None,
    }
    ledger_path = Path(args.out_ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8"
    )

    lines = [
        "# S37 P1 - Lidar-to-Ego Frame Migration",
        "",
        f"Contexts: {len(context_rows)}  Windows: {len(window_rows)}",
        "",
        "| Set | N | L2 raw mean | L2 frame mean | improved | worsened |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rows in (
        ("warm_contexts_s34", context_rows),
        ("warm_windows_s36", window_rows),
    ):
        if not rows:
            continue
        summary = _summary(rows)
        lines.append(
            f"| {name} | {summary['n']} | {summary['l2_raw_mean']:.3f} | "
            f"{summary['l2_frame_mean']:.3f} | {summary['improved']} | "
            f"{summary['worsened']} |"
        )
    lines += [
        "",
        "| Scene | Sample | L2 raw | L2 frame |",
        "|---:|---:|---:|---:|",
    ]
    for row in context_rows:
        lines.append(
            f"| {row['scene_idx']} | middle | {row['l2_raw']:.3f} | "
            f"{row['l2_frame']:.3f} |"
        )
    md_path = Path(args.out_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "out_contexts": str(args.out_contexts),
        "out_windows": str(args.out_windows),
        "ledger": str(args.out_ledger),
        "md": str(args.out_md),
        "summary_contexts": ledger["summary_contexts"],
        "summary_windows": ledger["summary_windows"],
    }, indent=2))


if __name__ == "__main__":
    main()
