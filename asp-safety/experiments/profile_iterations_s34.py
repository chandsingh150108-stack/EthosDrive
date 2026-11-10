"""S34 Phase 0: per-iteration profiling and trace.

Frozen mode (default, CPU-only): replay `experiments/trajs.json`
scenes 6/7 through the heuristic and QP correctors with tracing on,
then write `experiments/iteration_trace_s34.json` and
`experiments/latency_breakdown_s34.md`.

Warm mode (`--warm`, GPU): call the replay harness for the requested
scenes with tracing on. When `--dump-contexts` is set, the heuristic
pass also evaluates all scenes and writes the 10-scene
`experiments/warm_contexts_s34.json` used by CPU-only gate/LaneIndex
calibration.

No frozen artifact is overwritten.

Usage (from asp-safety/):
    python experiments/profile_iterations_s34.py
    python experiments/profile_iterations_s34.py --warm \
        --dump-contexts experiments/warm_contexts_s34.json
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))

import numpy as np  # noqa: E402

from checker import TrajectoryChecker  # noqa: E402
from corrector import TrajectoryCorrector, CorrectorQP  # noqa: E402
from data_loader import context_from_dump  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_DUMP = ROOT / "experiments" / "trajs.json"
DEFAULT_TRACE = ROOT / "experiments" / "iteration_trace_s34.json"
DEFAULT_BREAKDOWN = ROOT / "experiments" / "latency_breakdown_s34.md"
_PROFILE_KEYS = ("parse_load", "build_facts", "ground", "solve", "shown_scan")


def _scene_kwargs(entry):
    """Build checker kwargs from one frozen dump entry."""
    map_data = entry["map_data"]
    boxes = np.asarray(entry["boxes"], dtype=np.float32)
    vels = np.asarray(
        entry.get("velocities", np.zeros((0, 3))), dtype=np.float32
    )
    scores = np.asarray(entry.get("scores", np.zeros((0,))), dtype=np.float32)
    pred = np.asarray(entry["pred_1s"], dtype=np.float32)
    agents = SafetyLayerPipeline._detections_to_trajectories(
        boxes, vels, scores, len(pred)
    )
    return pred, dict(map_data=map_data, other_vehicles=agents or None)


def _trace_engines(cases, label):
    """Trace both engines over (scene_id, pred, kwargs) cases."""
    checker = TrajectoryChecker(str(ROOT / "rules"), profile=True)
    engines = {
        "heuristic": TrajectoryCorrector(checker, record_trace=True),
        "qp": CorrectorQP(checker, record_trace=True),
    }
    traces = {}
    for sid, pred, kw in cases:
        for name, engine in engines.items():
            t0 = time.perf_counter()
            try:
                fixed, entries = engine.correct(pred, **kw)
                ok, _ = checker.check(fixed, **kw)
                record = {
                    "fixed": bool(ok),
                    "entries": len(entries),
                    "wall_ms": (time.perf_counter() - t0) * 1000.0,
                    "stats": getattr(engine, "last_stats", {}),
                    "trace": getattr(engine, "last_trace", []),
                }
            except RuntimeError as exc:
                record = {
                    "fixed": False,
                    "entries": 0,
                    "wall_ms": (time.perf_counter() - t0) * 1000.0,
                    "stats": getattr(engine, "last_stats", {}),
                    "trace": getattr(engine, "last_trace", []),
                    "error": str(exc),
                }
            traces.setdefault(name, {})[sid] = record
            print(
                f"  {label} scene {sid} {name}: fixed={record['fixed']} "
                f"entries={record['entries']} "
                f"({record['wall_ms']:.0f} ms)"
            )
    return traces


def run_frozen(dump_path, scenes):
    """Trace the heuristic and QP engines on frozen dump scenes."""
    dump = json.loads(Path(dump_path).read_text())
    cases = []
    for sid in [str(i) for i in scenes]:
        if sid not in dump:
            print(f"  scene {sid}: absent from {dump_path}, skipped")
            continue
        pred, kw = _scene_kwargs(dump[sid])
        cases.append((sid, pred, kw))
    return _trace_engines(cases, "frozen")


def run_contexts(dump_path, scenes):
    """Trace both engines CPU-only from a warm context dump (S34)."""
    payload = json.loads(Path(dump_path).read_text())
    scene_map = payload.get("scenes", payload)
    cases = []
    for sid in [str(i) for i in scenes]:
        if sid not in scene_map:
            print(f"  scene {sid}: absent from {dump_path}, skipped")
            continue
        ctx = context_from_dump(scene_map[sid])
        kw = {
            "map_data": ctx["map_data"],
            "other_vehicles": ctx["other_vehicles"],
        }
        cases.append((sid, ctx["pred"], kw))
    return _trace_engines(cases, "contexts")


def run_warm(data_root, scenes, dump_contexts, device):
    """Trace warm replay runs (GPU) and optionally dump contexts."""
    from replay_eval import run_replay

    eval_scenes = list(scenes)
    dump_scenes = None if dump_contexts else eval_scenes
    traces = {}
    with tempfile.TemporaryDirectory() as tmp:
        h_path = str(Path(tmp) / "heuristic.json")
        summary_h = run_replay(
            data_root,
            device=device,
            scenes=dump_scenes,
            warm=True,
            corrector_mode="heuristic",
            trace_out=h_path,
            dump_contexts=dump_contexts,
        )
        h_traces = json.loads(Path(h_path).read_text())
        h_per = {str(r["scene"]): r for r in summary_h["per_scene"]}
        # The heuristic pass may evaluate all scenes to build the
        # context dump; keep only the requested trace scenes.
        traces["heuristic"] = {}
        for s in eval_scenes:
            sid = str(s)
            if sid in h_traces:
                rec = h_per.get(sid, {})
                traces["heuristic"][sid] = {
                    "fixed": rec.get("fixed"),
                    "entries": 0,
                    "stats": rec.get("corrector_stats", {}),
                    "trace": h_traces[sid],
                }

        q_path = str(Path(tmp) / "qp.json")
        summary_q = run_replay(
            data_root,
            device=device,
            scenes=eval_scenes,
            warm=True,
            corrector_mode="qp",
            trace_out=q_path,
        )
        q_traces = json.loads(Path(q_path).read_text())
        q_per = {str(r["scene"]): r for r in summary_q["per_scene"]}
        traces["qp"] = {}
        for s in eval_scenes:
            sid = str(s)
            if sid in q_traces:
                rec = q_per.get(sid, {})
                traces["qp"][sid] = {
                    "fixed": rec.get("fixed"),
                    "entries": 0,
                    "stats": rec.get("corrector_stats", {}),
                    "trace": q_traces[sid],
                }
    return traces


def _summarize_scene(record):
    """Aggregate one scene trace into check/profile/group totals."""
    trace = record.get("trace", [])
    real = [e for e in trace if not e.get("memo")]
    groups = {}
    dirty_resets = 0
    for entry in real:
        if entry.get("dirty_from") is not None:
            dirty_resets += 1
        for g in entry.get("groups", []):
            key = (g.get("group", ""), g.get("rule", ""))
            acc = groups.setdefault(key, {"count": 0, "delta_m": 0.0})
            acc["count"] += 1
            acc["delta_m"] += float(g.get("delta_m", 0.0))
    profile = {k: 0.0 for k in _PROFILE_KEYS}
    counts = {"n_facts": 0, "n_shown": 0}
    for entry in real:
        for key in _PROFILE_KEYS:
            profile[key] += float(entry.get("profile", {}).get(key, 0.0))
        counts["n_facts"] += int(entry.get("profile", {}).get("n_facts", 0))
        counts["n_shown"] += int(entry.get("profile", {}).get("n_shown", 0))
    check_ms = [
        float(e.get("check_ms", e.get("revalidate_ms", 0.0))) for e in real
    ]
    return {
        "fixed": bool(record.get("fixed")),
        "entries": int(record.get("entries", 0)),
        "error": record.get("error"),
        "trace_entries": len(trace),
        "real_checks": len(real),
        "memo_hits": sum(1 for e in trace if e.get("memo")),
        "final_entries": sum(1 for e in trace if e.get("final")),
        "check_ms_mean": float(np.mean(check_ms)) if check_ms else 0.0,
        "check_ms_total": float(np.sum(check_ms)),
        "profile_ms": profile,
        "counts": counts,
        "dirty_resets": dirty_resets,
        "groups": [
            {"group": k[0], "rule": k[1], **v}
            for k, v in sorted(
                groups.items(), key=lambda item: -item[1]["count"]
            )
        ],
        "stats": record.get("stats", {}),
        "wall_ms": record.get("wall_ms"),
    }


def summarize(traces):
    """Aggregate all scenes per engine."""
    out = {}
    for name, scene_map in traces.items():
        scenes = {
            sid: _summarize_scene(rec) for sid, rec in scene_map.items()
        }
        profile = {k: 0.0 for k in _PROFILE_KEYS}
        counts = {"n_facts": 0, "n_shown": 0}
        groups = {}
        for rec in scenes.values():
            for key in _PROFILE_KEYS:
                profile[key] += rec["profile_ms"].get(key, 0.0)
            for key in counts:
                counts[key] += int(rec["counts"].get(key, 0))
            for g in rec["groups"]:
                key = (g["group"], g["rule"])
                acc = groups.setdefault(key, {"count": 0, "delta_m": 0.0})
                acc["count"] += g["count"]
                acc["delta_m"] += g["delta_m"]
        out[name] = {
            "scenes": scenes,
            "profile_ms_total": profile,
            "counts_total": counts,
            "top_groups": [
                {"group": k[0], "rule": k[1], **v}
                for k, v in sorted(
                    groups.items(), key=lambda item: -item[1]["count"]
                )[:3]
            ],
        }
    return out


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return lines


def write_breakdown(path, mode, scenes, aggregates):
    """Write the latency breakdown markdown artifact."""
    lines = [
        "# S34 Phase 0 - Latency Breakdown",
        "",
        f"Mode: `{mode}`; scenes: {', '.join(str(s) for s in scenes)}.",
        "Generated by `experiments/profile_iterations_s34.py`.",
        "",
    ]
    for engine, agg in aggregates.items():
        lines.append(f"## {engine}")
        rows = []
        for sid, rec in agg["scenes"].items():
            rows.append(
                [
                    sid,
                    rec["fixed"],
                    rec["real_checks"],
                    rec["memo_hits"],
                    f"{rec['check_ms_mean']:.1f}",
                    f"{rec['dirty_resets']}",
                    (
                        f"{rec['wall_ms']:.0f}"
                        if rec.get("wall_ms") is not None
                        else "-"
                    ),
                ]
            )
        lines += _md_table(
            [
                "scene",
                "fixed",
                "real checks",
                "memo hits",
                "check mean ms",
                "dirty resets",
                "wall ms",
            ],
            rows,
        )
        lines.append("")
        prof = agg["profile_ms_total"]
        lines += _md_table(
            ["span", "total ms"],
            [[k, f"{v:.1f}"] for k, v in prof.items()],
        )
        lines.append("")
        lines += _md_table(
            ["count", "total"],
            [[k, v] for k, v in agg.get("counts_total", {}).items()],
        )
        lines.append("")
        lines += _md_table(
            ["group", "rule", "applied", "cumulative delta m"],
            [
                [
                    g["group"],
                    g["rule"],
                    g["count"],
                    f"{g['delta_m']:.3f}",
                ]
                for g in agg["top_groups"]
            ],
        )
        lines.append("")
    Path(path).write_text("\n".join(lines))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description="S34 Phase 0 iteration profiler")
    ap.add_argument("--warm", action="store_true", help="use warm replay (GPU)")
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--scenes",
        default="6,7",
        help="comma-separated scene indices (default 6,7)",
    )
    ap.add_argument("--dump", default=str(DEFAULT_DUMP))
    ap.add_argument("--trace-out", default=str(DEFAULT_TRACE))
    ap.add_argument("--breakdown-out", default=str(DEFAULT_BREAKDOWN))
    ap.add_argument(
        "--dump-contexts",
        default=None,
        help="warm mode only: write the replay context dump for the "
        "evaluated scenes (pass a path such as "
        "experiments/warm_contexts_s34.json)",
    )
    ap.add_argument(
        "--from-contexts",
        default=None,
        help="CPU-only: trace both engines from a warm context dump "
        "(e.g. experiments/warm_contexts_s34.json)",
    )
    args = ap.parse_args()
    scenes = [int(x) for x in args.scenes.split(",") if x.strip()]

    if args.from_contexts:
        traces = run_contexts(args.from_contexts, scenes)
        mode = "warm-contexts"
    elif args.warm:
        traces = run_warm(
            args.data_root, scenes, args.dump_contexts, args.device
        )
        mode = "warm"
    else:
        traces = run_frozen(args.dump, scenes)
        mode = "frozen"

    aggregates = summarize(traces)
    payload = {
        "mode": mode,
        "scenes": scenes,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "aggregates": aggregates,
        "traces": traces,
    }
    Path(args.trace_out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.trace_out}")
    write_breakdown(args.breakdown_out, mode, scenes, aggregates)


if __name__ == "__main__":
    main()
