"""Standard metric suite for open-loop and closed-loop comparisons (S38).

The goal is to put ASP, STL, and the CARLA closed loop on the same
reporting surface:

- per-rule conformance (initial vs residual, fixed rate);
- per-scene collision-proxy rate (open loop) and collision rate (CARLA);
- success rate (final-safe / newly-fixed-of-unsafe);
- latency percentiles (p50/p95/p99) instead of a single mean;
- a clearly labelled DS/SR/HM *proxy* for CARLA route runs.

Nothing here invents benchmark scores: DS/SR/HM are only reported as a
documented proxy when route-level closed-loop rows are supplied, and the
formula is stamped in the output.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, Optional, Sequence

import numpy as np

from evaluation import mcnemar_test, paired_bootstrap_diff
from neutral_oracle import summarize_neutral


COLLISION_FAMILY = {
    "collision_avoidance",
    "lateral_clearance",
    "longitudinal_clearance",
    "cut_in",
    "rear_end_risk",
    "sideswipe_risk",
}


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def latency_summary(values: Sequence[float]) -> Dict:
    """p50/p95/p99/mean/max/n for a latency list (milliseconds)."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return {
            "n": 0,
            "p50": None,
            "p95": None,
            "p99": None,
            "mean": None,
            "max": None,
        }
    return {
        "n": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> Dict:
    """Wilson score interval for a binomial rate."""
    if n <= 0:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return {
        "point": float(p),
        "lo": float(max(0.0, center - margin)),
        "hi": float(min(1.0, center + margin)),
        "n": int(n),
    }


def _rules(row: Dict, key: str) -> set:
    return {str(r) for r in (row.get(key) or [])}


def rule_conformance(rows: Sequence[Dict]) -> Dict:
    """Per-rule initial/residual scene counts and fixed rate."""
    n = len(rows)
    rules = set()
    for row in rows:
        rules.update(_rules(row, "initial_violations"))
        rules.update(_rules(row, "residual"))
    out = {}
    for rule in sorted(rules):
        initial = [r for r in rows if rule in _rules(r, "initial_violations")]
        residual = [r for r in rows if rule in _rules(r, "residual")]
        fixed = [
            r
            for r in initial
            if rule not in _rules(r, "residual")
        ]
        new = [r for r in residual if rule not in _rules(r, "initial_violations")]
        out[rule] = {
            "initial_scenes": len(initial),
            "residual_scenes": len(residual),
            "fixed_scenes": len(fixed),
            "new_scenes": len(new),
            "initial_rate": (len(initial) / n) if n else 0.0,
            "residual_rate": (len(residual) / n) if n else 0.0,
            "fix_rate": (len(fixed) / len(initial)) if initial else None,
        }
    return out


def collision_proxy(rows: Sequence[Dict]) -> Dict:
    """Open-loop collision-family rate (documented proxy).

    A scene counts as a collision-proxy if any collision-family rule is
    present in the initial or residual finding set. This is not a
    physical collision; it is the rule-level proxy used by the ASP layer.
    """
    n = len(rows)
    initial = [r for r in rows if _rules(r, "initial_violations") & COLLISION_FAMILY]
    residual = [r for r in rows if _rules(r, "residual") & COLLISION_FAMILY]
    return {
        "kind": "rule_level_proxy",
        "n": n,
        "initial_scenes": len(initial),
        "residual_scenes": len(residual),
        "initial_rate_pct": (100.0 * len(initial) / n) if n else 0.0,
        "residual_rate_pct": (100.0 * len(residual) / n) if n else 0.0,
        "initial_ci": wilson_ci(len(initial), n),
        "residual_ci": wilson_ci(len(residual), n),
        "scenes_residual": [r.get("scene_idx") for r in residual],
    }


def success_summary(rows: Sequence[Dict]) -> Dict:
    """Final-safe and newly-fixed-of-unsafe rates with denominators."""
    n = len(rows)
    initial_safe = [r for r in rows if r.get("initial_safe")]
    unsafe = [r for r in rows if not r.get("initial_safe")]
    fixed = [r for r in unsafe if r.get("newly_fixed")]
    final_safe = [r for r in rows if r.get("final_safe")]
    return {
        "n": n,
        "n_initial_safe": len(initial_safe),
        "n_initial_unsafe": len(unsafe),
        "n_final_safe": len(final_safe),
        "n_newly_fixed": len(fixed),
        "final_safe_rate": (len(final_safe) / n) if n else 0.0,
        "fixed_of_unsafe": (len(fixed) / len(unsafe)) if unsafe else 0.0,
        "final_safe_ci": wilson_ci(len(final_safe), n),
        "fixed_of_unsafe_ci": wilson_ci(len(fixed), len(unsafe)),
    }


def ds_sr_hm(per_run: Sequence[Dict], target_km: Optional[float] = None) -> Dict:
    """Closed-loop DS/SR/HM *proxy* from CARLA run rows.

    This is explicitly a proxy, not the Fail2Drive/Leaderboard metric.
    DS = 100 * mean(route_fraction * (1 - infraction_rate)), where
    route_fraction = min(1, sim_km / target_km) and infraction_rate is
    (collisions + give-ups) / replans, clipped to [0, 1]. SR = completed
    without collision. HM = harmonic mean of DS and SR (SR on 0-1).
    """
    if not per_run:
        return {
            "available": False,
            "reason": "no closed-loop run rows supplied",
        }
    rows = []
    for run in per_run:
        km = float(run.get("sim_km") or 0.0)
        tgt = target_km
        if tgt is None:
            cfg_km = (run.get("config") or {}).get("max_distance_m")
            tgt = (float(cfg_km) / 1000.0) if cfg_km else 0.6
        replans = max(int(run.get("replans") or 0), 1)
        give_ups = int(run.get("give_ups") or 0)
        collided = bool(run.get("collided"))
        completed = bool(run.get("outcome") == "route_completed") or (
            run.get("status") == "distance_reached" and not collided
        )
        infractions = (1 if collided else 0) + (1 if give_ups > 0 else 0)
        infraction_rate = min(1.0, infractions / replans)
        route_fraction = min(1.0, km / max(tgt, 1e-6))
        ds = 100.0 * route_fraction * (1.0 - infraction_rate)
        rows.append(
            {
                "ds": ds,
                "sr": 1.0 if (completed and not collided) else 0.0,
                "collided": collided,
                "engine": run.get("engine"),
            }
        )
    ds_mean = float(np.mean([r["ds"] for r in rows]))
    sr = float(np.mean([r["sr"] for r in rows]))
    sr_pct = 100.0 * sr
    hm = (2.0 * ds_mean * sr_pct / (ds_mean + sr_pct)) if (ds_mean + sr_pct) > 0 else 0.0
    by_engine = {}
    for engine in sorted({str(r["engine"]) for r in rows}):
        group = [r for r in rows if str(r["engine"]) == engine]
        g_ds = float(np.mean([r["ds"] for r in group]))
        g_sr = float(np.mean([r["sr"] for r in group]))
        g_sr_pct = 100.0 * g_sr
        g_hm = (
            2.0 * g_ds * g_sr_pct / (g_ds + g_sr_pct)
            if (g_ds + g_sr_pct) > 0
            else 0.0
        )
        by_engine[engine] = {
            "n": len(group),
            "DS": g_ds,
            "SR": g_sr,
            "SR_pct": g_sr_pct,
            "HM": g_hm,
        }
    return {
        "available": True,
        "proxy": True,
        "formula": (
            "DS = 100 * mean(min(1, sim_km/target_km) * "
            "(1 - min(1, (collisions+give_ups)/replans))); "
            "SR = completed_without_collision; "
            "HM = harmonic mean(DS, SR_pct)"
        ),
        "n": len(rows),
        "DS": ds_mean,
        "SR": sr,
        "SR_pct": sr_pct,
        "HM": hm,
        "by_engine": by_engine,
    }


def aggregate_openloop(rows: Sequence[Dict], method: str) -> Dict:
    """One method's open-loop summary block."""
    return {
        "method": method,
        "success": success_summary(rows),
        "collision_proxy": collision_proxy(rows),
        "rule_conformance": rule_conformance(rows),
        "latency_ms": latency_summary([r.get("latency_ms") for r in rows]),
        "neutral": summarize_neutral(rows),
    }


def _row_value(row: Dict, key: str):
    if key == "oracle_score":
        return (row.get("neutral") or {}).get("oracle_score")
    return row.get(key)


def paired_comparisons(
    rows_by_method: Dict[str, Sequence[Dict]],
    binary_key: str = "final_safe",
    continuous: Sequence[str] = ("l2", "oracle_score"),
    pair_key: str = "scene_idx",
    min_pairs: int = 2,
) -> list:
    """Paired McNemar + bootstrap for every method pair on matched items.

    ``rows_by_method`` maps a method name to its rows. Rows are matched by
    ``pair_key`` (scene id, or ``scenario_seed`` for closed-loop runs).
    Binary outcomes use exact McNemar; continuous outcomes use a paired
    bootstrap of the mean difference.
    """
    indexed = {}
    for method, rows in rows_by_method.items():
        indexed[method] = {
            str(row.get(pair_key)): row for row in rows if row.get(pair_key) is not None
        }
    results = []
    for a, b in combinations(sorted(indexed), 2):
        keys = sorted(set(indexed[a]) & set(indexed[b]))
        if len(keys) < min_pairs:
            continue
        a_bin = [int(bool(indexed[a][k].get(binary_key))) for k in keys]
        b_bin = [int(bool(indexed[b][k].get(binary_key))) for k in keys]
        entry = {
            "a": a,
            "b": b,
            "n": len(keys),
            "mcnemar": mcnemar_test(a_bin, b_bin),
            "continuous": {},
        }
        for metric in continuous:
            va = [_row_value(indexed[a][k], metric) for k in keys]
            vb = [_row_value(indexed[b][k], metric) for k in keys]
            paired = [
                (x, y)
                for x, y in zip(va, vb)
                if x is not None
                and y is not None
                and np.isfinite(x)
                and np.isfinite(y)
            ]
            if len(paired) < min_pairs:
                continue
            xs = [p[0] for p in paired]
            ys = [p[1] for p in paired]
            entry["continuous"][metric] = paired_bootstrap_diff(xs, ys)
        results.append(entry)
    return results
