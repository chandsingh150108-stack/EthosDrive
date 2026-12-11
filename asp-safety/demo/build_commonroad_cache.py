"""Add CommonRoad scenarios to the dashboard replay cache.

The main demo venv has no ``commonroad`` package, so a compatible interpreter
(``C:\\envs\\cr-route``) dumps the five official scenarios first; this script
then runs the same checker and repair engines used for the nuScenes scenes and
appends the results to ``cache/scenes.json``.

    python demo/build_commonroad_cache.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(ROOT / "src"), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_cache  # noqa: E402
from src.checker import TrajectoryChecker  # noqa: E402

CR_PYTHON = Path(r"C:\envs\cr-route\Scripts\python.exe")
CR_DIR = Path(r"C:\data\commonroad_s38")
METHODS = ("heuristic", "qp", "stl", "smt", "micp")
MAX_MAP_RANGE_M = 120.0

SCENARIO_LABELS = {
    "DEU_Muc-2_1_T-1": (
        "Lane change",
        "Lane change on a two-lane urban road",
    ),
    "DEU_Weimar-71_1_T-4": (
        "Merge at junction",
        "Lane merge at a signalized T-junction",
    ),
    "ESP_Barcelona-37_31_T-1": (
        "Straight through",
        "Straight through an urban junction",
    ),
    "GRC_NeaSmyrni-26_1_T-8": (
        "Roundabout left",
        "Left turn into a roundabout",
    ),
    "USA_Lanker-1_4_T-1": (
        "Right turn",
        "Right turn at a multi-lane intersection",
    ),
}


def _display_name(scenario: dict, index: int) -> tuple[str, str, str]:
    raw = str(scenario.get("id", f"cr_{index}"))
    key = raw[3:] if raw.startswith("cr_") else raw
    code, name = SCENARIO_LABELS.get(
        key, (f"CR{index + 1}", key.replace("_", " "))
    )
    planner = str(scenario.get("planner", "frenet"))
    if planner == "official_frenet":
        planner_label = "official Frenet route"
    elif planner == "inrepo_fallback_frenet":
        planner_label = "in-repo fallback, Frenet"
    else:
        planner_label = planner.replace("_", " ")
    return code, name, f"CommonRoad · {planner_label}"


def _nearby_lanes(map_data: dict, max_range: float) -> list[dict]:
    lanes = []
    widths = (map_data or {}).get("lane_width") or {}
    for lane_id, segments in ((map_data or {}).get("lanes") or {}).items():
        keep = []
        for seg in segments:
            try:
                x1, y1 = float(seg["x1"]), float(seg["y1"])
                x2, y2 = float(seg["x2"]), float(seg["y2"])
            except (KeyError, TypeError, ValueError):
                continue
            if min(
                np.hypot(x1, y1),
                np.hypot(x2, y2),
                np.hypot((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            ) > max_range:
                continue
            keep.append([x1, y1, x2, y2])
        if keep:
            lanes.append(
                {
                    "id": str(lane_id),
                    "width": round(float(widths.get(lane_id, 3.5)), 3),
                    "segments": [
                        [round(v, 3) for v in seg] for seg in keep
                    ],
                }
            )
    return lanes


def _dump_raw(python: Path, out_path: Path, directory: Path) -> None:
    cmd = [
        str(python),
        str(HERE / "_dump_commonroad.py"),
        "--dir",
        str(directory),
        "--out",
        str(out_path),
        "--python",
        str(python),
    ]
    print("[commonroad] " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def _build_scene(scene: dict, index: int, checker) -> dict:
    pred = np.asarray(scene["pred"], dtype=np.float64)
    gt = np.asarray(scene["gt"], dtype=np.float64)
    agents = [np.asarray(a, dtype=np.float64) for a in scene.get("agents", [])]
    map_data = scene["map_data"]
    kwargs = {"other_vehicles": agents or None, "map_data": map_data}
    initial_safe, violations = checker.check(pred, **kwargs)
    engines = {}
    for method in METHODS:
        if method == "smt" and not build_cache.smt_available():
            continue
        if method == "micp" and not build_cache.micp_available():
            continue
        engines[method] = build_cache._engine_result(
            method, checker, pred, gt, agents, map_data, violations
        )
    code, name, subtitle = _display_name(scene, index)
    return {
        "idx": f"cr{index}",
        "code": code,
        "group": "CommonRoad",
        "name": name,
        "subtitle": subtitle,
        "pred": build_cache._round_traj(pred),
        "gt": build_cache._round_traj(gt),
        "agents": [build_cache._round_traj(a) for a in agents],
        "map": {
            "lanes": _nearby_lanes(map_data, MAX_MAP_RANGE_M),
            "intersections": [],
            "crosswalks": [],
            "sidewalks": [],
        },
        "initial_safe": bool(initial_safe),
        "initial_violations": build_cache._violations(violations),
        "l2_before": None,
        "gate": {},
        "engines": engines,
        "source": "commonroad",
        "planner": scene.get("planner"),
        "route_lanelets": scene.get("route_lanelets", []),
        "notes": scene.get("notes"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=CR_PYTHON)
    parser.add_argument("--dir", type=Path, default=CR_DIR)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "cache" / "scenes.json",
    )
    args = parser.parse_args()

    if not args.python.exists():
        raise SystemExit(f"CommonRoad interpreter not found: {args.python}")

    raw_path = HERE / "cache" / "_commonroad_raw.json"
    _dump_raw(args.python, raw_path, args.dir)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    scenarios = raw.get("scenarios", [])[: args.limit]
    if not scenarios:
        raise SystemExit("dump contained no scenarios")

    checker = TrajectoryChecker(
        rules_dir=str(ROOT / "rules"), interstep_check=True
    )
    cr_scenes = []
    for index, scene in enumerate(scenarios):
        print(f"[commonroad] {index + 1}/{len(scenarios)} {scene.get('id')}")
        cr_scenes.append(_build_scene(scene, index, checker))

    cache = json.loads(args.out.read_text(encoding="utf-8"))
    warm = [s for s in cache.get("scenes", []) if isinstance(s.get("idx"), int)]
    for scene in warm:
        scene.setdefault("group", "nuScenes")
        scene.setdefault("code", f"S{scene['idx']}")
        scene.setdefault("name", f"Scene {scene['idx']}")
        scene.setdefault("subtitle", "nuScenes warm context")
    cache["scenes"] = warm + cr_scenes
    meta = cache.setdefault("meta", {})
    meta["engines"] = list(METHODS)
    meta["scenes"] = [s["idx"] for s in cache["scenes"]]
    meta["groups"] = {
        "nuScenes": [s["idx"] for s in warm],
        "CommonRoad": [s["idx"] for s in cr_scenes],
    }
    meta["commonroad"] = {
        "source": str(args.dir),
        "n_scenarios": len(cr_scenes),
        "planner": "frenet",
        "route_provider": "official commonroad-route-planner (isolated venv)",
        "map_range_m": MAX_MAP_RANGE_M,
        "note": (
            "Ground truth equals prediction for CommonRoad, so L2 is hidden; "
            "read rule residuals instead. Routes are the official planner's "
            "lanelets where available."
        ),
    }

    payload = json.dumps(cache, separators=(",", ":"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    static_cache = HERE / "static" / "cache.js"
    static_cache.write_text(
        "window.__DEMO_CACHE__ = " + payload + ";\n", encoding="utf-8"
    )
    print(
        f"[ok] wrote {args.out} "
        f"({args.out.stat().st_size / 1024.0:.1f} KiB, "
        f"{len(warm)} nuScenes + {len(cr_scenes)} CommonRoad)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
