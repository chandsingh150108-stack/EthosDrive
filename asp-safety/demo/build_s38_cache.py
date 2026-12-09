"""Build the S38 baselines page cache from frozen experiment artifacts.

The page is intentionally static-data first: `cache/s38.json` serves the Flask
API and `static/baselines_data.js` lets the page work from file:// as well.
Only summaries and paired comparisons are copied; raw rows stay in experiments.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_EXPERIMENTS = ROOT / "experiments"
DEFAULT_DEMO = HERE

METHOD_LABELS = {
    "none": "No shield (raw)",
    "off": "No shield (raw)",
    "asp_heuristic": "ASP heuristic",
    "heuristic": "ASP heuristic",
    "asp_qp": "ASP QP",
    "qp": "ASP QP",
    "stl": "STL repair",
    "smt": "SMT (Z3)",
    "micp": "MICP",
}
METHOD_ORDER = ["none", "asp_heuristic", "asp_qp", "stl", "smt", "micp"]

SET_SPECS = [
    {
        "id": "warm10",
        "artifact": "stl_baseline_s38.json",
        "label": "10 warm contexts",
        "short": "Warm 10",
        "subtitle": "Real nuScenes-mini contexts, one plan each",
        "l2_meaningful": True,
        "note": (
            "Ten warm contexts, eight unsafe at entry. These are the same "
            "contexts used to tune the ASP shield, so ASP is scored on "
            "its own metric. The neutral oracle is the cross-method "
            "comparator."
        ),
    },
    {
        "id": "synthetic40",
        "artifact": "midsize_openloop_s38.json",
        "label": "40 synthetic",
        "short": "Synthetic 40",
        "subtitle": "Four copies of each warm context, open-loop",
        "l2_meaningful": True,
        "note": (
            "Four synthetic copies of each of the ten real contexts. The "
            "collision proxy stays flat for ASP while its rule-fix count "
            "rises, which is exactly why the neutral oracle and physical "
            "residuals sit beside the ASP score."
        ),
    },
    {
        "id": "official5",
        "artifact": "commonroad_official_frenet_s38.json",
        "label": "5 CommonRoad (official route)",
        "short": "CommonRoad 5",
        "subtitle": (
            "Official route-planner lanelets where available, Frenet ego"
        ),
        "l2_meaningful": False,
        "note": (
            "Five downloaded CommonRoad scenarios. Four used the official "
            "commonroad-route-planner; one had no official route and used the "
            "in-repo lanelet fallback. Ground truth equals prediction here, "
            "so L2 is not meaningful; use rule residuals and the neutral "
            "oracle."
        ),
    },
]


def _read(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing S38 artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _ci(block: dict | None) -> dict | None:
    if not block:
        return None
    return {
        "point": round(float(block["point"]), 3),
        "lo": round(float(block["lo"]), 3),
        "hi": round(float(block["hi"]), 3),
        "mean_a": round(float(block.get("mean_a", 0.0)), 3),
        "mean_b": round(float(block.get("mean_b", 0.0)), 3),
        "n": int(block.get("n", 0)),
    }


def _pct(value: float, digits: int = 1) -> float:
    return round(100.0 * float(value), digits)


def _mean_l2(rows: list[dict]) -> float | None:
    values = [
        float(row["l2"])
        for row in rows
        if row.get("l2") is not None and row.get("error") is None
    ]
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def _method_entry(
    key: str,
    summary: dict,
    rows: list[dict],
    l2_meaningful: bool,
) -> dict:
    success = summary.get("success", {})
    neutral = summary.get("neutral", {})
    collision = summary.get("collision_proxy", {})
    latency = summary.get("latency_ms", {})
    unsafe = int(success.get("n_initial_unsafe", 0))
    fixed = int(success.get("n_newly_fixed", 0))
    final_safe = int(success.get("n_final_safe", 0))
    n = int(success.get("n", 0))
    residual = int(collision.get("residual_scenes", 0))
    neutral_out = {
        "collision_pct": _pct(neutral.get("collision_rate", 0.0)),
        "lane_pct": _pct(neutral.get("lane_violation_rate", 0.0)),
        "speed_pct": _pct(neutral.get("speed_violation_rate", 0.0)),
        "comfort_pct": _pct(neutral.get("comfort_violation_rate", 0.0)),
        "legality": round(float(neutral.get("mean_legality_score", 0.0)), 1),
        "clearance_m": round(
            float(neutral.get("mean_min_clearance_m", 0.0)), 2
        ),
        "progress_m": round(float(neutral.get("mean_progress_m", 0.0)), 2),
        "safety": round(float(neutral.get("mean_safety_score", 0.0)), 1),
        "oracle": round(float(neutral.get("mean_oracle_score", 0.0)), 2),
    }
    return {
        "key": key,
        "label": METHOD_LABELS.get(key, key.replace("_", " ")),
        "n": n,
        "safe": final_safe,
        "safe_pct": _pct(final_safe / n) if n else 0.0,
        "unsafe": unsafe,
        "fixed": fixed,
        "fixed_pct": _pct(fixed / unsafe) if unsafe else 0.0,
        "collision_residual": residual,
        "collision_residual_pct": round(
            float(collision.get("residual_rate_pct", 0.0)), 1
        ),
        "oracle": neutral_out["oracle"],
        "progress_m": neutral_out["progress_m"],
        "clearance_m": neutral_out["clearance_m"],
        "legality": neutral_out["legality"],
        "mean_l2": _mean_l2(rows) if l2_meaningful else None,
        "p50": round(float(latency.get("p50", 0.0)), 1),
        "p95": round(float(latency.get("p95", 0.0)), 1),
        "neutral": neutral_out,
    }


def _paired_entry(pair: dict, l2_meaningful: bool) -> dict:
    mcnemar = pair.get("mcnemar", {})
    continuous = pair.get("continuous", {})
    l2 = _ci(continuous.get("l2")) if l2_meaningful else None
    oracle = _ci(continuous.get("oracle_score"))
    p_value = round(float(mcnemar.get("p_value", 1.0)), 6)
    return {
        "a": pair["a"],
        "b": pair["b"],
        "a_label": METHOD_LABELS.get(pair["a"], pair["a"]),
        "b_label": METHOD_LABELS.get(pair["b"], pair["b"]),
        "n": int(pair.get("n", 0)),
        "b01": int(mcnemar.get("b01", 0)),
        "b10": int(mcnemar.get("b10", 0)),
        "discordant": int(mcnemar.get("n_discordant", 0)),
        "p": p_value,
        "significant": p_value < 0.05,
        "l2": l2,
        "oracle": oracle,
    }


def _set_payload(spec: dict, artifact: dict) -> dict:
    summaries = artifact.get("summaries", {})
    rows = artifact.get("rows", {})
    methods = [
        _method_entry(
            key, summaries[key], rows.get(key, []), spec["l2_meaningful"]
        )
        for key in METHOD_ORDER
        if key in summaries
    ]
    pairs = [
        _paired_entry(pair, spec["l2_meaningful"])
        for pair in artifact.get("paired", [])
    ]
    protocol = artifact.get("protocol", {})
    return {
        "id": spec["id"],
        "label": spec["label"],
        "short": spec["short"],
        "subtitle": spec["subtitle"],
        "note": spec["note"],
        "l2_meaningful": spec["l2_meaningful"],
        "n": len(rows.get(next(iter(summaries)), [])),
        "protocol": {
            "source": protocol.get("source", "warm"),
            "n_scenarios": protocol.get(
                "n_scenarios", len(rows.get(next(iter(summaries)), []))
            ),
            "copies": protocol.get("copies", 1),
            "seed": protocol.get("seed"),
            "interstep_check": protocol.get("interstep_check"),
        },
        "methods": methods,
        "paired": pairs,
    }


def _closed_loop_payload(carla: dict, protocol: dict) -> dict:
    by_engine = carla.get("ds_sr_hm", {}).get("by_engine", {})
    actual = defaultdict(
        lambda: {"n": 0, "collisions": 0, "sim_km": 0.0, "completed": 0}
    )
    for run in carla.get("per_run", []):
        engine = run.get("engine")
        actual[engine]["n"] += 1
        actual[engine]["collisions"] += int(bool(run.get("collided")))
        actual[engine]["sim_km"] += float(run.get("sim_km", 0.0))
        completed = (
            run.get("outcome") == "route_completed"
            or run.get("status") == "distance_reached"
        )
        actual[engine]["completed"] += int(bool(completed))
    engines = []
    for key, label in (
        ("off", "No shield (raw)"),
        ("heuristic", "ASP heuristic"),
        ("qp", "ASP QP"),
    ):
        stats = actual.get(key, {"n": 0, "collisions": 0, "sim_km": 0.0})
        metrics = by_engine.get(key, {})
        engines.append(
            {
                "key": key,
                "label": label,
                "n": int(stats["n"]),
                "collisions": int(stats["collisions"]),
                "completed": int(stats["completed"]),
                "ds": round(float(metrics.get("DS", 0.0)), 1),
                "sr_pct": round(float(metrics.get("SR_pct", 0.0)), 1),
                "hm": round(float(metrics.get("HM", 0.0)), 1),
                "sim_km_mean": (
                    round(stats["sim_km"] / stats["n"], 3)
                    if stats["n"]
                    else 0.0
                ),
            }
        )
    paired = []
    for pair in carla.get("paired", []):
        mcnemar = pair.get("mcnemar", {})
        p_value = round(float(mcnemar.get("p_value", 1.0)), 6)
        paired.append(
            {
                "a": pair["a"],
                "b": pair["b"],
                "a_label": METHOD_LABELS.get(pair["a"], pair["a"]),
                "b_label": METHOD_LABELS.get(pair["b"], pair["b"]),
                "n": int(pair.get("n", 0)),
                "b01": int(mcnemar.get("b01", 0)),
                "b10": int(mcnemar.get("b10", 0)),
                "discordant": int(mcnemar.get("n_discordant", 0)),
                "p": p_value,
                "significant": p_value < 0.05,
                "sim_km": _ci(pair.get("continuous", {}).get("sim_km")),
            }
        )
    runs = protocol.get("protocol", {}).get("runs", [])
    return {
        "n_runs": int(carla.get("n_runs", 0)),
        "seeds": carla.get("seeds", []),
        "scenarios": carla.get("scenarios", []),
        "engines": engines,
        "paired": paired,
        "note": (
            "Frozen S30 CARLA matrix: 5 scenarios x 3 seeds x 3 engines = 45 "
            "runs. The lane-plan engine and scripted kinematic actors make "
            "this a survival proxy, not a route-completion claim."
        ),
        "source_note": carla.get("note", ""),
        "sr_hm_formula": carla.get("ds_sr_hm", {}).get("formula", ""),
        "proxy": True,
        "protocol75": {
            "runs": len(runs),
            "executed": bool(protocol.get("executed", False)),
            "seeds": protocol.get("protocol", {}).get("seeds", []),
            "scenarios": protocol.get("protocol", {}).get("scenarios", []),
            "engines": protocol.get("protocol", {}).get("engines", []),
            "plan_engine": protocol.get("protocol", {}).get("plan_engine"),
            "max_minutes": protocol.get("protocol", {}).get("max_minutes"),
            "max_distance_m": protocol.get("protocol", {}).get(
                "max_distance_m"
            ),
            "note": (
                "CARLA crashed at map load on the AMD iGPU, and a windowed "
                "run on the RTX GPU froze the host. No 75-run results are "
                "claimed. The protocol is 5 scenarios x 5 seeds x 3 engines "
                "= 75 runs."
            ),
        },
    }


def _source_record(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "name": path.name,
        "sha256": digest[:16],
        "bytes": path.stat().st_size,
    }


def build_payload(experiments_dir: Path = DEFAULT_EXPERIMENTS) -> dict:
    loaded = {}
    sources = []
    for spec in SET_SPECS:
        path = experiments_dir / spec["artifact"]
        loaded[spec["id"]] = _read(path)
        sources.append(_source_record(path))

    carla_path = experiments_dir / "carla_paired_s38.json"
    protocol_path = experiments_dir / "midsize_closed_loop_s38.json"
    carla = _read(carla_path)
    protocol = _read(protocol_path)
    sources.extend([_source_record(carla_path), _source_record(protocol_path)])

    first = loaded["warm10"]
    git_sha = (first.get("provenance") or {}).get("git_sha", "")
    sets = {
        spec["id"]: _set_payload(spec, loaded[spec["id"]])
        for spec in SET_SPECS
    }
    return {
        "kind": "s38_baselines",
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "git_sha": git_sha,
        "sets": sets,
        "set_order": [spec["id"] for spec in SET_SPECS],
        "closed_loop": _closed_loop_payload(carla, protocol),
        "caveats": [
            {
                "title": "ASP is scored on its own rules",
                "text": (
                    "The ASP engine repairs the same 67-rule checker used by "
                    "the ASP success metric. That is useful for debugging, "
                    "but it is circular as a baseline; the neutral oracle "
                    "is the cross-method comparator."
                ),
            },
            {
                "title": "The oracle is a rubric, not a safety certificate",
                "text": (
                    "The neutral oracle weights collision, lane, speed, "
                    "comfort, clearance and progress. A raw plan can score "
                    "high on progress while colliding, so read it with the "
                    "collision, lane and safe-count columns."
                ),
            },
            {
                "title": "CommonRoad L2 is not meaningful",
                "text": (
                    "The downloaded scenarios have ground truth equal to the "
                    "prediction, so L2 is hidden for the official "
                    "sets. Use rule residuals and the neutral oracle "
                    "instead."
                ),
            },
            {
                "title": "MICP is approximate; SMT can time out",
                "text": (
                    "MICP runs a bounded approximate solve. SMT repairs "
                    "that hit the time limit remain residual. No method "
                    "here is a certified global optimum."
                ),
            },
            {
                "title": "Closed loop is a survival proxy",
                "text": (
                    "The 45-run CARLA matrix uses a lane-plan engine and "
                    "scripted kinematic actors. A non-collision is a "
                    "wall-cap survival, not proof that the car completed "
                    "the route."
                ),
            },
            {
                "title": "Small n and wide intervals",
                "text": (
                    "The official set has 5 scenarios. "
                    "Paired McNemar and bootstrap intervals are "
                    "descriptive at this size, not definitive."
                ),
            },
        ],
        "source_artifacts": sources,
    }


def write_outputs(
    payload: dict, demo_dir: Path = DEFAULT_DEMO
) -> tuple[Path, Path]:
    cache_path = demo_dir / "cache" / "s38.json"
    js_path = demo_dir / "static" / "baselines_data.js"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    js_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    js_path.write_text(
        "window.__S38_DATA__ = " + encoded + ";\n", encoding="utf-8"
    )
    return cache_path, js_path


def main() -> int:
    payload = build_payload()
    cache_path, js_path = write_outputs(payload)
    methods = sum(len(s["methods"]) for s in payload["sets"].values())
    print(f"wrote {cache_path} ({cache_path.stat().st_size:,} bytes)")
    print(f"wrote {js_path} ({js_path.stat().st_size:,} bytes)")
    print(
        f"sets={len(payload['sets'])} methods={methods} "
        f"closed_loop_runs={payload['closed_loop']['n_runs']} "
        f"protocol75_runs={payload['closed_loop']['protocol75']['runs']} "
        f"executed={payload['closed_loop']['protocol75']['executed']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
