"""S36 Phase 2: lane-change abort strategy/constraint measurement.

Runs the 20 frozen/warm contexts with the opt-in origin-lane abort
strategy disabled/enabled, with Frenet repair disabled so this track is
isolated. Reports fixed sets, real checks, QP rounds, and Warm Scene 4.

Usage (from asp-safety/):
    python experiments/lane_change_abort_s36.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import CorrectorQP, TrajectoryCorrector  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

ROOT = Path(__file__).parent.parent
OUT = ROOT / "experiments" / "lane_change_abort_s36.json"
MD = ROOT / "experiments" / "lane_change_abort_s36.md"


def _cases():
    frozen = json.loads((ROOT / "experiments" / "trajs.json").read_text())
    warm = json.loads(
        (ROOT / "experiments" / "warm_contexts_s34.json").read_text()
    )["scenes"]
    cases = []
    for sid, entry in frozen.items():
        pred = np.asarray(entry["pred_1s"], dtype=np.float32)
        boxes = np.asarray(entry["boxes"], dtype=np.float32)
        vels = np.asarray(entry["velocities"], dtype=np.float32)
        scores = np.asarray(entry["scores"], dtype=np.float32)
        agents = SafetyLayerPipeline._detections_to_trajectories(
            boxes, vels, scores, len(pred)
        )
        cases.append(
            (
                f"frozen:{sid}",
                pred,
                {
                    "map_data": entry["map_data"],
                    "other_vehicles": agents or None,
                },
            )
        )
    for sid, entry in warm.items():
        ctx = context_from_dump(entry)
        cases.append(
            (
                f"warm:{sid}",
                ctx["pred"],
                {
                    "map_data": ctx["map_data"],
                    "other_vehicles": ctx["other_vehicles"],
                },
            )
        )
    return cases


def _run(cases, kind, enabled):
    rows = []
    for name, pred, kwargs in cases:
        checker = TrajectoryChecker(
            "rules", lane_change_abort_enabled=enabled
        )
        params = {
            "lane_change_abort_enabled": enabled,
            "frenet_repair_enabled": False,
        }
        if kind == "heuristic":
            corrector = TrajectoryCorrector(checker, params=params)
        else:
            corrector = CorrectorQP(
                checker,
                heuristic_params=params,
                frenet_repair_enabled=False,
            )
        t0 = time.perf_counter()
        try:
            fixed, _ = corrector.correct(pred, **kwargs)
            ok, _ = checker.check(fixed, **kwargs)
        except RuntimeError:
            ok = False
        rows.append(
            {
                "case": name,
                "fixed": bool(ok),
                "real_checks": int(
                    (getattr(corrector, "last_stats", {}) or {}).get(
                        "real_checks", 0
                    )
                ),
                "rounds": int(
                    (getattr(corrector, "last_stats", {}) or {}).get(
                        "rounds", 0
                    )
                ),
                "ms": (time.perf_counter() - t0) * 1000.0,
                "warm4": name == "warm:4",
            }
        )
    return rows


def _summary(rows):
    unsafe = [r for r in rows if not r["fixed"]]
    return {
        "fixed_cases": [r["case"] for r in rows if r["fixed"]],
        "fixed_count": sum(1 for r in rows if r["fixed"]),
        "mean_real_checks": float(
            np.mean([r["real_checks"] for r in rows])
        ),
        "mean_ms": float(np.mean([r["ms"] for r in rows])),
        "warm4": next(
            (r for r in rows if r["warm4"]), None
        ),
        "unfixed": [r["case"] for r in unsafe],
    }


def main():
    cases = _cases()
    payload = {"cases": len(cases), "engines": {}}
    for kind in ("heuristic", "qp"):
        block = {}
        for enabled in (False, True):
            rows = _run(cases, kind, enabled)
            block["on" if enabled else "off"] = {
                "summary": _summary(rows),
                "rows": rows,
            }
        payload["engines"][kind] = block
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    lines = [
        "# S36 Phase 2 — lane-change abort (measured null)",
        "",
        "Opt-in `lane_change_abort_enabled`; Frenet repair disabled to",
        "isolate this track. 20 contexts (10 frozen + 10 warm).",
        "",
        "| Engine | Fixed off | Fixed on | Mean checks off -> on | Warm 4 off -> on |",
        "|---|---|---|---|---|",
    ]
    for kind, block in payload["engines"].items():
        off = block["off"]["summary"]
        on = block["on"]["summary"]
        w4o = off["warm4"]["fixed"] if off["warm4"] else None
        w4n = on["warm4"]["fixed"] if on["warm4"] else None
        lines.append(
            f"| {kind} | {off['fixed_count']} | {on['fixed_count']} | "
            f"{off['mean_real_checks']:.1f} -> {on['mean_real_checks']:.1f} | "
            f"{w4o} -> {w4n} |"
        )
    lines += [
        "",
        "Result: the origin-lane corridor/abort does not rescue Warm 4",
        "(the dense multi-agent conflict remains) and does not expand the",
        "fixed set. The flag stays default False; the constraint emission",
        "is still gated for future curved-lane work.",
    ]
    MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"wrote {MD}")


if __name__ == "__main__":
    main()
