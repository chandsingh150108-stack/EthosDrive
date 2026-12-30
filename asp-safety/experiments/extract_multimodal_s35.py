"""S35 Phase 3: extract warm K=6 multimodal modes (one GPU pass).

Writes `experiments/warm_multimodal_s35.json` with, per scene:
selected-command modes (6,6,2) + scores (6,), all three command heads
(3,6,6,2) + scores (3,6) for the optional K=18 diagnostic, the current
single plan, GT, tracked agents, map data, and inference flags.

Usage (from asp-safety/):
    python experiments/extract_multimodal_s35.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np  # noqa: E402

from data_loader import (  # noqa: E402
    AGENT_RANK_MODES,
    NuScenesLoader,
    estimate_ego_status,
    infer_controls_approach,
    infer_traffic_lights,
)
from neural_planner import SparseDrivePlanner  # noqa: E402

ROOT = Path(__file__).parent.parent
DEFAULT_OUT = ROOT / "experiments" / "warm_multimodal_s35.json"


def _resample(native):
    return np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(native, dtype=np.float32)[1::2][:3],
        ]
    )


def _agent_list(agents):
    return [
        np.asarray(entry["trajectory"], dtype=np.float32)
        for entry in agents.values()
    ]


def extract(
    data_root,
    device,
    scenes,
    out,
    data_version,
    infer_map,
    infer_lights,
    agent_rank="insertion",
    max_agents=20,
):
    if agent_rank not in AGENT_RANK_MODES:
        raise ValueError(
            f"Invalid agent_rank: {agent_rank!r}. "
            f"Must be one of {AGENT_RANK_MODES}"
        )
    loader = NuScenesLoader(data_root, version=data_version)
    if loader.use_placeholder:
        raise RuntimeError(f"no nuScenes data at {data_root}")
    planner = SparseDrivePlanner(
        str(ROOT / "SparseDrive" / "ckpt" / "sparsedrive_stage2.pth"),
        device=device,
    )
    payload = {
        "meta": {
            "kind": "warm_multimodal_s35",
            "data_version": data_version,
            "device": device,
            "inferred_map_attributes": bool(infer_map),
            "inferred_traffic_lights": bool(infer_lights),
            "agent_rank": agent_rank,
            "max_agents": int(max_agents),
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "scenes": {},
    }
    for idx in scenes:
        t0 = time.perf_counter()
        planner.reset_temporal()
        frames = loader.get_scene_frames(idx, n_past=4)
        planner.begin_sequence()
        out_frame = None
        prev_g, prev_t = None, None
        for frame in frames:
            status = (
                np.zeros(18, dtype=np.float32)
                if prev_g is None
                else estimate_ego_status(
                    prev_g,
                    frame["ego2global"],
                    frame["timestamp"] - prev_t,
                )
            )
            out_frame = planner.predict_frame_multimodal(
                frame["images"].astype(np.float32),
                frame["intrinsics"],
                frame["extrinsics"],
                frame["ego2global"],
                frame["timestamp"],
                ego_status=status,
            )
            prev_g, prev_t = frame["ego2global"], frame["timestamp"]
        planner.end_sequence()
        gt = loader.get_trajectory(idx)
        agents = loader.get_tracked_agents(
            idx,
            max_agents=max_agents,
            agent_rank=agent_rank,
            ego_trajectory=gt,
        )
        map_data = loader.get_map_data(
            idx, infer_map_attributes=infer_map
        )
        traffic_lights = None
        if infer_lights:
            traffic_lights = infer_traffic_lights(map_data, agents, gt)
            if traffic_lights:
                controls = infer_controls_approach(
                    map_data, gt, traffic_lights.keys()
                )
                if controls:
                    map_data = dict(map_data)
                    map_data["controls_approach"] = {
                        **map_data.get("controls_approach", {}),
                        **controls,
                    }
        selected = int(out_frame["selected_mode_idx"])
        mode_trajectories = np.asarray(
            out_frame["mode_trajectories"], dtype=np.float32
        )
        payload["scenes"][str(idx)] = {
            "mode_trajectories": mode_trajectories.tolist(),
            "mode_scores": np.asarray(
                out_frame["mode_scores"], dtype=np.float32
            ).tolist(),
            "selected_mode_idx": selected,
            "cmd_idx": int(out_frame["cmd_idx"]),
            "mode_trajectories_all": np.asarray(
                out_frame["mode_trajectories_all"], dtype=np.float32
            ).tolist(),
            "mode_scores_all": np.asarray(
                out_frame["mode_scores_all"], dtype=np.float32
            ).tolist(),
            "selected_native": mode_trajectories[selected].tolist(),
            "pred_1s": _resample(mode_trajectories[selected]).tolist(),
            "gt_traj": np.asarray(gt, dtype=np.float32).tolist(),
            "agents": [a.tolist() for a in _agent_list(agents)],
            "map_data": map_data,
            "traffic_lights": traffic_lights,
            "inferred_map_attributes": bool(infer_map),
            "inferred_traffic_lights": traffic_lights is not None,
            "infer_ms": (time.perf_counter() - t0) * 1000.0,
        }
        print(
            f"  scene {idx}: modes {mode_trajectories.shape}, "
            f"selected {selected}, "
            f"{payload['scenes'][str(idx)]['infer_ms']:.0f} ms"
        )
    Path(out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scenes", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--infer-map", action="store_true")
    ap.add_argument("--infer-lights", action="store_true")
    ap.add_argument(
        "--agent-rank",
        default="insertion",
        choices=list(AGENT_RANK_MODES),
        help="Stage 2 tracked-agent ordering before max-agents cap "
        "(default insertion preserves frozen mini comparability)",
    )
    ap.add_argument(
        "--max-agents",
        type=int,
        default=20,
        help="tracked-agent cap (default 20)",
    )
    args = ap.parse_args()
    scenes = [int(s) for s in args.scenes.split(",") if s.strip()]
    extract(
        args.data_root,
        args.device,
        scenes,
        args.out,
        args.version,
        args.infer_map,
        args.infer_lights,
        args.agent_rank,
        args.max_agents,
    )


if __name__ == "__main__":
    main()
