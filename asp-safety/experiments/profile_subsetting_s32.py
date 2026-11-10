"""S32 probe: rule-file subsetting parity + latency (Area 1.2).

Builds reduced catalog blobs (dropping families whose context facts are
absent) and compares them, on the frozen trajs.json dump, against the
full 15-file blob for EXACT (is_safe, violations, constraints) parity.
Timing is best-of-N per scene over both GT and pred trajectories.

This probe never changes the checker: it swaps `_program_blob` for the
duration of the measurement and restores it afterwards. The measured
decision is recorded in experiments/latency_optimization_s32.md.

Usage (from asp-safety/):
    python experiments/profile_subsetting_s32.py [--out FILE] [--repeats 3]
"""

import sys
import json
import time
import argparse
import re
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from checker import TrajectoryChecker  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402


def build_blob(rules_dir: Path, exclude) -> str:
    """Same concatenation contract as TrajectoryChecker._build_blob."""
    basic = (rules_dir / "basic.lp").read_text()
    parts, body = [], []
    for line in basic.splitlines():
        m = re.match(r'\s*#include\s+"([^"]+)"', line)
        if m:
            if m.group(1) in exclude:
                continue
            inc = rules_dir / m.group(1)
            if inc.exists():
                parts.append(inc.read_text())
        else:
            body.append(line)
    parts.append("\n".join(body))
    return "\n".join(parts)


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(
        b, sort_keys=True, default=str
    )


def run_probe(dump_path: str, repeats: int, variants):
    base = Path(__file__).parent.parent
    rules_dir = base / "rules"
    dump = json.loads(Path(dump_path).read_text())
    checker = TrajectoryChecker(str(rules_dir))
    full_blob = checker._program_blob

    scenes = []
    for sid in sorted(dump.keys(), key=int):
        s = dump[sid]
        pred = np.asarray(s["pred_1s"], dtype=np.float32)
        gt = np.asarray(s["gt"], dtype=np.float32)
        map_data = s["map_data"]
        boxes = np.asarray(s["boxes"], dtype=np.float32)
        vels = np.asarray(s.get("velocities", np.zeros((0, 3))), dtype=np.float32)
        scores = np.asarray(s.get("scores", np.zeros((0,))), dtype=np.float32)
        agents = SafetyLayerPipeline._detections_to_trajectories(
            boxes, vels, scores, len(pred)
        )
        kw = dict(
            map_data=map_data,
            other_vehicles=agents or None,
            include_constraints=True,
            include_internal=True,
        )
        scenes.append((sid, pred, kw))
        scenes.append((sid, gt, kw))

    def timed(blob):
        checker._program_blob = blob
        # S32: the probe drives the blob directly, so bypass the live
        # context selector for the duration of the measurement.
        checker._context_exclusions = lambda *a, **k: frozenset()
        results, ms = [], []
        for sid, traj, kw in scenes:
            best = float("inf")
            out = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                out = checker.check(traj, **kw)
                best = min(best, (time.perf_counter() - t0) * 1000.0)
            results.append((sid, out))
            ms.append(best)
        return results, ms

    full_results, full_ms = timed(full_blob)
    report = {
        "dump": str(dump_path),
        "checks": len(scenes),
        "repeats": repeats,
        "full_ms_mean": float(np.mean(full_ms)),
        "variants": {},
    }
    for name, exclude in variants.items():
        blob = build_blob(rules_dir, set(exclude))
        results, ms = timed(blob)
        mismatches = [
            sid
            for (sid, a), (_, b) in zip(full_results, results)
            if not _same(a, b)
        ]
        mean = float(np.mean(ms))
        report["variants"][name] = {
            "excluded": sorted(exclude),
            "ms_mean": mean,
            "delta_pct": (mean - report["full_ms_mean"])
            / report["full_ms_mean"]
            * 100.0,
            "parity": not mismatches,
            "mismatch_scenes": sorted(set(mismatches)),
        }
        print(
            f"  {name}: {mean:.1f} ms vs full {report['full_ms_mean']:.1f} ms "
            f"({report['variants'][name]['delta_pct']:+.1f}%), "
            f"parity={not mismatches}"
        )
        if mismatches:
            print(f"    mismatched scenes: {sorted(set(mismatches))}")
    checker._program_blob = full_blob
    try:
        del checker._context_exclusions
    except AttributeError:
        pass
    print(
        f"full blob: {report['full_ms_mean']:.1f} ms mean over "
        f"{len(scenes)} checks x best-of-{repeats}"
    )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rule-subsetting parity/latency probe")
    ap.add_argument(
        "--dump", default=str(Path(__file__).parent / "trajs.json")
    )
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    variants = {
        # Families whose bodies are fully gated on context absent from
        # the dump (no weather/lights/zones/pedestrians/intent/extras;
        # real maps carry no fixed obstacles).
        "context_gated": [
            "environmental.lp",
            "traffic_control.lp",
            "turning_rules.lp",
            "overtaking.lp",
            "emergency.lp",
            "intersection_behavior.lp",
        ],
        "weather_and_lights": ["environmental.lp", "traffic_control.lp"],
        "environmental_only": ["environmental.lp"],
    }
    report = run_probe(args.dump, args.repeats, variants)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"wrote {args.out}")
