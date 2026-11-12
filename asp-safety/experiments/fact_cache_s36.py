"""S36 Phase 1: ego-delta fact-cache parity and timing.

Runs the legacy monolithic builder and the opt-in split cache on the
40 frozen/warm contexts (10 scenes x GT/pred x 2 dumps), checks exact
verdict/constraint parity, and reports build-facts and check timing.

Usage (from asp-safety/):
    python experiments/fact_cache_s36.py
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_OUT = ROOT / "experiments" / "fact_cache_s36.json"
DEFAULT_MD = ROOT / "experiments" / "fact_cache_s36.md"


def _cases():
    frozen = json.loads((ROOT / "experiments" / "trajs.json").read_text())
    warm = json.loads(
        (ROOT / "experiments" / "warm_contexts_s34.json").read_text()
    )["scenes"]
    cases = []
    for sid, entry in frozen.items():
        pred = np.asarray(entry["pred_1s"], dtype=np.float32)
        gt = np.asarray(entry["gt"], dtype=np.float32)
        boxes = np.asarray(entry["boxes"], dtype=np.float32)
        vels = np.asarray(entry["velocities"], dtype=np.float32)
        scores = np.asarray(entry["scores"], dtype=np.float32)
        agents = SafetyLayerPipeline._detections_to_trajectories(
            boxes, vels, scores, len(pred)
        )
        kwargs = {
            "map_data": entry["map_data"],
            "other_vehicles": agents or None,
        }
        cases.append((f"frozen:{sid}:pred", pred, kwargs))
        cases.append((f"frozen:{sid}:gt", gt, kwargs))
    for sid, entry in warm.items():
        ctx = context_from_dump(entry)
        kwargs = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        cases.append((f"warm:{sid}:pred", ctx["pred"], kwargs))
        cases.append((f"warm:{sid}:gt", ctx["gt"], kwargs))
    return cases


def _canon(result):
    ok, violations = result[0], result[1]
    constraints = result[2] if len(result) > 2 else {}
    return (
        bool(ok),
        sorted(
            tuple(sorted((str(k), str(v)) for k, v in item.items()))
            for item in violations
        ),
        {
            key: sorted(str(value) for value in values)
            for key, values in constraints.items()
        },
    )


def run():
    cases = _cases()
    modes = {}
    for enabled in (False, True):
        checker = TrajectoryChecker(
            "rules", profile=True, fact_cache_enabled=enabled
        )
        build = []
        total = []
        digests = []
        for _name, trajectory, kwargs in cases:
            t0 = time.perf_counter()
            result = checker.check(
                trajectory,
                include_constraints=True,
                include_internal=True,
                **kwargs,
            )
            total.append((time.perf_counter() - t0) * 1000.0)
            build.append(checker.last_profile["build_facts"])
            digests.append(_canon(result))
        modes["legacy" if not enabled else "cache"] = {
            "build_facts_total_ms": float(sum(build)),
            "build_facts_mean_ms": float(statistics.mean(build)),
            "check_total_ms": float(sum(total)),
            "check_mean_ms": float(statistics.mean(total)),
            "digests": digests,
        }
    parity = modes["legacy"]["digests"] == modes["cache"]["digests"]
    payload = {
        "contexts": len(cases),
        "parity": bool(parity),
        "legacy": {
            key: value
            for key, value in modes["legacy"].items()
            if key != "digests"
        },
        "cache": {
            key: value
            for key, value in modes["cache"].items()
            if key != "digests"
        },
        "build_reduction_pct": 100.0
        * (
            1.0
            - modes["cache"]["build_facts_total_ms"]
            / modes["legacy"]["build_facts_total_ms"]
        ),
        "check_reduction_pct": 100.0
        * (
            1.0
            - modes["cache"]["check_total_ms"]
            / modes["legacy"]["check_total_ms"]
        ),
    }
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# S36 Phase 1 — Ego-delta fact cache",
        "",
        f"Contexts: {len(cases)} (10 frozen + 10 warm, GT + pred).",
        f"Parity: **{parity}**.",
        "",
        "| Mode | build total ms | build mean | check total ms | check mean |",
        "|---|---|---|---|---|",
        (
            f"| legacy | {payload['legacy']['build_facts_total_ms']:.1f} "
            f"| {payload['legacy']['build_facts_mean_ms']:.2f} "
            f"| {payload['legacy']['check_total_ms']:.1f} "
            f"| {payload['legacy']['check_mean_ms']:.2f} |"
        ),
        (
            f"| cache | {payload['cache']['build_facts_total_ms']:.1f} "
            f"| {payload['cache']['build_facts_mean_ms']:.2f} "
            f"| {payload['cache']['check_total_ms']:.1f} "
            f"| {payload['cache']['check_mean_ms']:.2f} |"
        ),
        "",
        f"Build reduction: {payload['build_reduction_pct']:.1f}%; "
        f"check reduction: {payload['check_reduction_pct']:.1f}%.",
        "",
        "The cache stays opt-in: the measured 40-context result is",
        "neutral-to-negative because D7 already caches map and agent-lane",
        "text, and the split adds hashing/collector overhead. The exact",
        "fact-text parity oracle is exercised by the unit suite and the",
        "40-context digest comparison here.",
    ]
    DEFAULT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"parity={parity}")
    print(
        f"build reduction={payload['build_reduction_pct']:.1f}% "
        f"check reduction={payload['check_reduction_pct']:.1f}%"
    )
    print(f"wrote {DEFAULT_OUT}")
    print(f"wrote {DEFAULT_MD}")


if __name__ == "__main__":
    run()
