"""Local Flask server for the ASP safety-layer presentation dashboard.

Serves a precomputed replay cache plus the static canvas UI, and exposes a
live `/api/playground` endpoint that runs the real checker/corrector on a
hand-drawn trajectory. The replay works offline; the playground needs this
server (Clingo, no GPU).

Run (from asp-safety/):
    python demo/build_cache.py      # one-time, uses Clingo
    python demo/server.py           # then open http://127.0.0.1:5000
                                    # landing at /, dashboard at /dashboard.html
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checker import TrajectoryChecker  # noqa: E402
from src.corrector import TrajectoryCorrector  # noqa: E402
from src.data_loader import context_from_dump  # noqa: E402

CACHE_PATH = HERE / "cache" / "scenes.json"
S38_CACHE_PATH = HERE / "cache" / "s38.json"
DUMP_PATH = ROOT / "experiments" / "warm_contexts_s34_frame_s37.json"
RULES_DIR = ROOT / "rules"

_runtime = {"scenes": None, "checker": None, "corrector": None}
_play_lock = threading.Lock()

app = Flask(__name__, static_folder=str(HERE / "static"), static_url_path="/static")

_cache = {"mtime": None, "data": None}
_s38_cache = {"mtime": None, "data": None}


def load_cache() -> dict:
    if not CACHE_PATH.exists():
        return {
            "error": "cache missing",
            "hint": "run `python demo/build_cache.py` first",
        }
    mtime = CACHE_PATH.stat().st_mtime
    if _cache["mtime"] != mtime:
        _cache["data"] = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        _cache["mtime"] = mtime
    return _cache["data"]


def load_s38_cache() -> dict:
    if not S38_CACHE_PATH.exists():
        return {
            "error": "S38 cache missing",
            "hint": "run `python demo/build_s38_cache.py` first",
        }
    mtime = S38_CACHE_PATH.stat().st_mtime
    if _s38_cache["mtime"] != mtime:
        _s38_cache["data"] = json.loads(
            S38_CACHE_PATH.read_text(encoding="utf-8")
        )
        _s38_cache["mtime"] = mtime
    return _s38_cache["data"]


def _demo_scenes() -> dict | None:
    if _runtime["scenes"] is None:
        if not DUMP_PATH.exists():
            return None
        data = json.loads(DUMP_PATH.read_text(encoding="utf-8"))
        _runtime["scenes"] = data.get("scenes") or {}
    return _runtime["scenes"]


def _checker() -> TrajectoryChecker:
    if _runtime["checker"] is None:
        _runtime["checker"] = TrajectoryChecker(
            rules_dir=str(RULES_DIR), interstep_check=True
        )
    return _runtime["checker"]


def _corrector() -> TrajectoryCorrector:
    if _runtime["corrector"] is None:
        _runtime["corrector"] = TrajectoryCorrector(
            _checker(), on_failure="brake"
        )
    return _runtime["corrector"]


def _violations(viols: list[dict]) -> list[dict]:
    keys = ("rule", "time", "vehicle", "vehicle2", "type")
    return [{k: v[k] for k in keys if k in v} for v in viols]


def _applied_summary(
    applied: list[dict],
) -> tuple[dict, dict, list[dict], bool]:
    counts: dict[str, int] = {}
    types: dict[str, int] = {}
    grouped: dict[tuple[str, int, str], int] = {}
    held = False
    for entry in applied:
        rule = str(entry.get("rule", ""))
        ctype = str(entry.get("correction_type", ""))
        if rule:
            counts[rule] = counts.get(rule, 0) + 1
        if ctype:
            types[ctype] = types.get(ctype, 0) + 1
        if "emergency_hold" in rule or "emergency_hold" in ctype:
            held = True
        try:
            timestep = int(entry.get("timestep", entry.get("time", 0)))
        except (TypeError, ValueError):
            timestep = 0
        key = (rule or "qp_optimization", timestep, ctype)
        grouped[key] = grouped.get(key, 0) + 1
    timeline = [
        {"rule": rule, "time": timestep, "action": ctype, "count": count}
        for (rule, timestep, ctype), count in sorted(
            grouped.items(), key=lambda item: (item[0][1], item[0][0], item[0][2])
        )
    ]
    return dict(sorted(counts.items())), dict(sorted(types.items())), timeline, held


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/index.html")
def index_html():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/dashboard.html")
def dashboard_page():
    return send_from_directory(app.static_folder, "dashboard.html")


@app.get("/landing.css")
def landing_css():
    return send_from_directory(app.static_folder, "landing.css")


@app.get("/cache.js")
def cache_js():
    return send_from_directory(app.static_folder, "cache.js")


@app.get("/app.js")
def app_js():
    return send_from_directory(app.static_folder, "app.js")


@app.get("/style.css")
def style_css():
    return send_from_directory(app.static_folder, "style.css")


@app.get("/pipeline.html")
def pipeline_page():
    return send_from_directory(app.static_folder, "pipeline.html")


@app.get("/pipeline.css")
def pipeline_css():
    return send_from_directory(app.static_folder, "pipeline.css")


@app.get("/pipeline.js")
def pipeline_js():
    return send_from_directory(app.static_folder, "pipeline.js")


@app.get("/ml_data.js")
def ml_data_js():
    return send_from_directory(app.static_folder, "ml_data.js")


@app.get("/baselines.html")
def baselines_page():
    return send_from_directory(app.static_folder, "baselines.html")


@app.get("/baselines.css")
def baselines_css():
    return send_from_directory(app.static_folder, "baselines.css")


@app.get("/baselines.js")
def baselines_js():
    return send_from_directory(app.static_folder, "baselines.js")


@app.get("/baselines_data.js")
def baselines_data_js():
    return send_from_directory(app.static_folder, "baselines_data.js")


@app.get("/assets/<path:asset_path>")
def demo_assets(asset_path: str):
    return send_from_directory(str(HERE / "assets"), asset_path)


@app.get("/api/cache")
def api_cache():
    response = jsonify(load_cache())
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/baselines")
def api_baselines():
    response = jsonify(load_s38_cache())
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def api_health():
    data = load_cache()
    return jsonify(
        {
            "ok": "error" not in data,
            "cache": str(CACHE_PATH.relative_to(HERE)),
            "scenes": len(data.get("scenes", [])),
            "generated_at": (data.get("meta") or {}).get("generated_at"),
            "playground": DUMP_PATH.exists(),
            "s38_baselines": S38_CACHE_PATH.exists(),
        }
    )


@app.post("/api/playground")
def api_playground():
    scenes = _demo_scenes()
    if not scenes:
        return (
            jsonify(
                {
                    "error": "context dump missing",
                    "hint": "expected experiments/warm_contexts_s34_frame_s37.json",
                }
            ),
            503,
        )
    body = request.get_json(silent=True) or {}
    try:
        scene_idx = int(body.get("scene_idx", 6))
    except (TypeError, ValueError):
        return jsonify({"error": "scene_idx must be an integer"}), 400
    key = str(scene_idx)
    if key not in scenes:
        return jsonify({"error": f"scene {scene_idx} not in dump"}), 400

    raw = body.get("waypoints")
    if not isinstance(raw, list) or not (1 <= len(raw) <= 5):
        return jsonify({"error": "provide 1-5 waypoints"}), 400
    points = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return jsonify({"error": "waypoints must be [x, y] pairs"}), 400
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError):
            return jsonify({"error": "waypoints must be numeric"}), 400
        if not (np.isfinite(x) and np.isfinite(y)):
            return jsonify({"error": "waypoints must be finite"}), 400
        if abs(x) > 200.0 or abs(y) > 200.0:
            return jsonify({"error": "waypoints must stay within 200 m"}), 400
        points.append([x, y])

    trajectory = np.asarray([[0.0, 0.0]] + points, dtype=np.float64)
    context = context_from_dump(scenes[key])
    checker = _checker()
    corrector = _corrector()

    started = time.perf_counter()
    with _play_lock:
        check_start = time.perf_counter()
        initial_safe, violations = checker.check(
            trajectory,
            other_vehicles=context["other_vehicles"],
            map_data=context["map_data"],
        )
        checker_ms = (time.perf_counter() - check_start) * 1000.0
        corr_start = time.perf_counter()
        error = ""
        try:
            corrected, applied = corrector.correct(
                trajectory.copy(),
                other_vehicles=context["other_vehicles"],
                map_data=context["map_data"],
            )
        except Exception as exc:  # fail loud in the response
            corrected = trajectory.copy()
            applied = []
            error = f"{type(exc).__name__}: {exc}"
        corrector_ms = (time.perf_counter() - corr_start) * 1000.0
        post_safe, residual = checker.check(
            corrected,
            other_vehicles=context["other_vehicles"],
            map_data=context["map_data"],
        )
    counts, types, timeline, held = _applied_summary(applied)
    return jsonify(
        {
            "scene_idx": scene_idx,
            "input": np.round(trajectory, 3).tolist(),
            "initial_safe": bool(initial_safe),
            "violations": _violations(violations),
            "corrected": np.round(np.asarray(corrected), 3).tolist(),
            "post_safe": bool(post_safe),
            "residual": _violations(residual),
            "applied": counts,
            "correction_types": types,
            "timeline": timeline,
            "applied_n": len(applied),
            "held": held,
            "error": error,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "checker_ms": round(checker_ms, 1),
            "corrector_ms": round(corrector_ms, 1),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    data = load_cache()
    if "error" in data:
        print(data["hint"])
    else:
        meta = data.get("meta", {})
        print(f"cache   : {CACHE_PATH}")
        print(f"source  : {meta.get('source')}")
        print(f"scenes  : {len(data.get('scenes', []))}")
    app.run(host=args.host, port=args.port, debug=False)
