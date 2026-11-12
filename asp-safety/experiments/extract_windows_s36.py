"""S36 Phase 4: extract strided sub-scene windows (one GPU pass).

For each scene and anchor, run the N-2 warm path (5 frames) and dump a
JSON-safe context: predicted 4-point checked grid, 4-point GT, tracked
agents, map data, and provenance. Writes
`experiments/warm_windows_s36.json`.

Usage (from asp-safety/):
    python experiments/extract_windows_s36.py --stride 4
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from data_loader import (  # noqa: E402
    NuScenesLoader,
    build_context_dump,
    estimate_ego_status,
    infer_controls_approach,
    infer_traffic_lights,
)
from neural_planner import SparseDrivePlanner  # noqa: E402
from pipeline import SafetyLayerPipeline  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_OUT = ROOT / "experiments" / "warm_windows_s36.json"


def _pred_4pt(native):
    native = np.asarray(native, dtype=np.float32)
    return np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            native[1::2][:3],
        ]
    )


def extract(
    data_root,
    device,
    stride,
    max_windows,
    n_past,
    horizon_steps,
    out,
    data_version,
    infer_map,
    infer_lights,
):
    loader = NuScenesLoader(data_root, version=data_version)
    if loader.use_placeholder:
        raise RuntimeError(f"no nuScenes data at {data_root}")
    planner = SparseDrivePlanner(
        str(ROOT / "SparseDrive" / "ckpt" / "sparsedrive_stage2.pth"),
        device=device,
    )
    payload = {
        "meta": {
            "kind": "warm_windows_s36",
            "data_version": data_version,
            "device": device,
            "stride": int(stride),
            "n_past": int(n_past),
            "horizon_steps": int(horizon_steps),
            "inferred_map_attributes": bool(infer_map),
            "inferred_traffic_lights": bool(infer_lights),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "scenes": {},
    }
    for scene_idx in range(loader.num_scenes):
        anchors = loader.get_scene_windows(
            scene_idx,
            sample_stride=stride,
            n_past=n_past,
            horizon_steps=horizon_steps,
            max_windows=max_windows,
        )
        print(f"scene {scene_idx}: {len(anchors)} windows")
        for anchor in anchors:
            ctx = loader.get_window_context(
                scene_idx,
                anchor,
                n_past=n_past,
                horizon_steps=horizon_steps,
                infer_map_attributes=infer_map,
            )
            map_data = ctx["map_data"]
            traffic_lights = None
            if infer_lights:
                traffic_lights = infer_traffic_lights(
                    map_data, ctx["agents"], ctx["gt"]
                )
                if traffic_lights:
                    controls = infer_controls_approach(
                        map_data, ctx["gt"], traffic_lights.keys()
                    )
                    if controls:
                        map_data = dict(map_data)
                        map_data["controls_approach"] = {
                            **map_data.get("controls_approach", {}),
                            **controls,
                        }
            t0 = time.perf_counter()
            planner.reset_temporal()
            planner.begin_sequence()
            out_frame = None
            prev_g, prev_t = None, None
            for frame in ctx["frames"]:
                status = (
                    np.zeros(18, dtype=np.float32)
                    if prev_g is None
                    else estimate_ego_status(
                        prev_g,
                        frame["ego2global"],
                        frame["timestamp"] - prev_t,
                    )
                )
                out_frame = planner.predict_frame(
                    frame["images"].astype(np.float32),
                    frame["intrinsics"],
                    frame["extrinsics"],
                    frame["ego2global"],
                    frame["timestamp"],
                    ego_status=status,
                )
                prev_g, prev_t = frame["ego2global"], frame["timestamp"]
            planner.end_sequence()
            pred = _pred_4pt(out_frame["trajectory"])
            pred_agent_trajs = (
                SafetyLayerPipeline._detections_to_trajectories(
                    out_frame.get("boxes"),
                    out_frame.get("velocities"),
                    out_frame.get("scores"),
                    len(pred),
                )
            )
            key = f"{scene_idx}:{anchor}"
            payload["scenes"][key] = build_context_dump(
                pred,
                ctx["gt"],
                ctx["agents"],
                map_data,
                inferred_map_attributes=infer_map,
                inferred_traffic_lights=traffic_lights is not None,
            )
            payload["scenes"][key].update(
                {
                    "scene_idx": int(scene_idx),
                    "sample_idx": int(anchor),
                    "pred_agents": [
                        np.asarray(a, dtype=np.float32).tolist()
                        for a in pred_agent_trajs
                    ],
                    "infer_ms": (time.perf_counter() - t0) * 1000.0,
                }
            )
            print(
                f"  anchor {anchor}: agents={len(ctx['agents'])} "
                f"({payload['scenes'][key]['infer_ms']:.0f} ms)"
            )
    Path(out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max-windows-per-scene", type=int, default=None)
    ap.add_argument("--n-past", type=int, default=4)
    ap.add_argument("--horizon-steps", type=int, default=4)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--infer-map", action="store_true")
    ap.add_argument("--infer-lights", action="store_true")
    args = ap.parse_args()
    extract(
        args.data_root,
        args.device,
        args.stride,
        args.max_windows_per_scene,
        args.n_past,
        args.horizon_steps,
        args.out,
        args.version,
        args.infer_map,
        args.infer_lights,
    )


if __name__ == "__main__":
    main()
