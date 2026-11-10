"""Nav-command sweep (P-13): which cmd head matches which GT geometry?

Warm N-2 by default (same path as run_calibration/replay_eval); --cold
reproduces the original single-frame sweep. For each mini scene the
sweep runs real inference under cmd 0/1/2 and reports L2 vs GT plus the
GT lateral displacement at +3 s. Goals:
  1. Verify the index convention. The upstream converter
     (nuscenes_converter.py) labels
     [1,0,0]=Right, [0,1,0]=Left, [0,0,1]=Straight; the checkpoint
     selects the planning head by argmax (decoder.py).
  2. Measure how much of the L2 baseline is wrong-intent vs motion
     error, and whether warm inference sharpens head selection.

Usage: python experiments/cmd_sweep.py [--scenes 0,1,2] [--cold]
       [--out experiments/cmd_sweep_warm.json]
"""

import sys
import time
import json
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from neural_planner import SparseDrivePlanner  # noqa: E402
from data_loader import NuScenesLoader, estimate_ego_status  # noqa: E402
from evaluation import MetricsCalculator  # noqa: E402
from run_calibration import interp_gt  # noqa: E402

# Converter layout: [1,0,0]=Right, [0,1,0]=Left, [0,0,1]=Straight.
CMDS = (
    np.array([1, 0, 0], dtype=np.float32),
    np.array([0, 1, 0], dtype=np.float32),
    np.array([0, 0, 1], dtype=np.float32),
)
INTENT_TO_CMD = {"right": 0, "left": 1, "straight": 2}


def gt_intent(gt: np.ndarray) -> str:
    """Intent label from GT lateral displacement at +3 s (ego frame, y=left)."""
    y3 = float(gt[min(3, len(gt) - 1), 1])
    if y3 > 2.0:
        return "left"
    if y3 < -2.0:
        return "right"
    return "straight"


def _warm_predict(planner, loader, idx, cmd):
    """One frame prediction with the N-2 temporal queue warm.

    A fresh sequence is used per command so head conditioning cannot
    leak across calls; ego_status follows the calibration path.
    """
    frames = loader.get_scene_frames(idx, n_past=4)
    planner.begin_sequence()
    out = None
    prev_g, prev_t = None, None
    try:
        for fr in frames:
            if prev_g is None:
                status = np.zeros(18, dtype=np.float32)
            else:
                status = estimate_ego_status(
                    prev_g, fr["ego2global"], fr["timestamp"] - prev_t
                )
            out = planner.predict_frame(
                fr["images"].astype(np.float32),
                fr["intrinsics"],
                fr["extrinsics"],
                fr["ego2global"],
                fr["timestamp"],
                nav_cmd=cmd,
                ego_status=status,
            )
            prev_g, prev_t = fr["ego2global"], fr["timestamp"]
    finally:
        planner.end_sequence()
    return out


def run_sweep(data_root, device="cuda", scenes=None, warm=True):
    base = Path(__file__).parent.parent
    loader = NuScenesLoader(data_root, version="v1.0-mini")
    if loader.use_placeholder:
        raise RuntimeError(f"no nuScenes data at {data_root}")
    if scenes is None:
        scenes = list(range(loader.num_scenes))
    planner = SparseDrivePlanner(
        str(base / "SparseDrive" / "ckpt" / "sparsedrive_stage2.pth"), device=device
    )

    rows = []
    print("scene | gt_y3 | intent   | L2(cmd0) L2(cmd1) L2(cmd2) | winner")
    for idx in scenes:
        sample = loader.get_scene_sample(idx)
        gt = loader.get_trajectory(idx)
        intent = gt_intent(gt)
        y3 = float(gt[min(3, len(gt) - 1), 1])
        l2s = []
        for c in CMDS:
            if warm:
                out = _warm_predict(planner, loader, idx, c)
            else:
                out = planner.predict(
                    sample["images"].astype(np.float32),
                    sample["intrinsics"],
                    sample["extrinsics"],
                    sample["ego2global"],
                    sample["timestamp"],
                    nav_cmd=c,
                )
            pred = out["trajectory"]
            pred_times = (np.arange(len(pred)) + 1) * 0.5
            l2s.append(
                float(MetricsCalculator.l2_error(pred, interp_gt(gt, pred_times)))
            )
            time.sleep(0.1)
        winner = int(np.argmin(l2s))
        expected = INTENT_TO_CMD[intent]
        rows.append(
            {
                "scene": int(idx),
                "gt_y3": y3,
                "intent": intent,
                "l2": [round(x, 4) for x in l2s],
                "winner": winner,
                "expected_cmd": expected,
                "match_expected": winner == expected,
            }
        )
        print(
            f"{idx:5d} | {y3:+6.2f} | {intent:8s} | "
            f"{l2s[0]:7.2f} {l2s[1]:7.2f} {l2s[2]:7.2f} | cmd{winner}"
        )

    means = [float(np.mean([r["l2"][k] for r in rows])) for k in range(3)]
    wins = [sum(r["winner"] == k for r in rows) for k in range(3)]
    matches = sum(r["match_expected"] for r in rows)
    summary = {
        "warm_predictions": bool(warm),
        "device": device,
        "scenes": len(rows),
        "command_layout": {"0": "right", "1": "left", "2": "straight"},
        "l2_means": means,
        "win_counts": wins,
        "expected_matches": matches,
        "rows": rows,
    }
    print(
        f"\nmeans: cmd0 {means[0]:.2f} / cmd1 {means[1]:.2f} / "
        f"cmd2 {means[2]:.2f} | wins {wins} | "
        f"expected matches {matches}/{len(rows)}"
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scenes", default=None)
    ap.add_argument(
        "--cold",
        action="store_true",
        help="single-frame cold predictions (default is the " "N-2 warm path)",
    )
    ap.add_argument("--out", default=None, help="JSON summary path")
    args = ap.parse_args()
    scenes = [int(x) for x in args.scenes.split(",")] if args.scenes else None
    summary = run_sweep(
        args.data_root, device=args.device, scenes=scenes, warm=not args.cold
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
