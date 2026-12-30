"""S36 Phase 4: extract strided sub-scene windows (one GPU pass).

For each scene and anchor, run the N-2 warm path (5 frames) and dump a
JSON-safe context: predicted 4-point checked grid, 4-point GT, tracked
agents, map data, and provenance. Writes
`experiments/warm_windows_s36.json`.

Usage (from asp-safety/):
    python experiments/extract_windows_s36.py --stride 4
    python experiments/extract_windows_s36.py --version v1.0-trainval \
        --manifest experiments/val_holdout/manifest.json --stride 4 \
        --agent-rank risk --out experiments/val_holdout/.../windows_raw.json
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


def parse_scene_indices(spec):
    """Parse comma-separated scene indices into sorted unique integers."""
    if isinstance(spec, (list, tuple)):
        parts = list(spec)
    else:
        parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("scene selection is empty")
    out = []
    for part in parts:
        try:
            idx = int(part)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid scene index: {part!r}") from exc
        if idx < 0:
            raise ValueError(f"scene index must be >= 0, got {idx}")
        out.append(idx)
    return sorted(set(out))


def load_scene_indices_from_manifest(manifest_path, metadata_scene_path=None):
    """Select scene indices deterministically from a heldout or source manifest."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    metadata_by_name = None

    def _metadata_lookup():
        nonlocal metadata_by_name
        if metadata_by_name is None:
            if metadata_scene_path is None:
                raise ValueError(
                    "metadata scene.json path required to resolve scene names"
                )
            rows = json.loads(
                Path(metadata_scene_path).read_text(encoding="utf-8")
            )
            metadata_by_name = {
                row.get("name"): idx
                for idx, row in enumerate(rows)
                if isinstance(row, dict) and row.get("name")
            }
        return metadata_by_name

    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict) and isinstance(payload.get("scenes"), list):
        entries = payload["scenes"]
    elif isinstance(payload, dict) and isinstance(
        payload.get("official_val"), dict
    ):
        official = payload["official_val"]
        entries = []
        if isinstance(official.get("complete_scenes"), list):
            for entry in official["complete_scenes"]:
                if not isinstance(entry, dict):
                    continue
                if entry.get("complete", True) is False:
                    continue
                entries.append(entry)
        elif isinstance(official.get("complete_scene_names"), list):
            entries = [
                {"scene_name": name}
                for name in official["complete_scene_names"]
            ]
        else:
            raise ValueError(
                "source manifest has no complete official val scene list"
            )
    else:
        raise ValueError(
            "manifest must contain a scenes list or official_val complete list"
        )
    indices = []
    for entry in entries:
        if isinstance(entry, int):
            indices.append(int(entry))
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"invalid manifest scene entry: {entry!r}")
        if entry.get("complete", True) is False:
            continue
        idx = entry.get("scene_idx", entry.get("index"))
        if idx is not None:
            indices.append(int(idx))
            continue
        name = entry.get("scene_name") or entry.get("name")
        if not name:
            raise ValueError(f"manifest scene entry missing idx/name: {entry!r}")
        lookup = _metadata_lookup()
        if name not in lookup:
            raise ValueError(f"scene name not found in metadata: {name}")
        indices.append(int(lookup[name]))
    if not indices:
        raise ValueError("manifest selected no scenes")
    return sorted(set(indices))


def select_extract_scenes(
    loader,
    scenes=None,
    manifest=None,
    metadata_scene_path=None,
):
    """Resolve explicit --scenes or --manifest selection against loader."""
    if scenes is not None and manifest is not None:
        raise ValueError("--scenes and --manifest are mutually exclusive")
    if manifest is not None:
        indices = load_scene_indices_from_manifest(
            manifest, metadata_scene_path=metadata_scene_path
        )
    elif scenes is not None:
        indices = parse_scene_indices(scenes)
    else:
        indices = list(range(loader.num_scenes))
    for idx in indices:
        if idx < 0 or idx >= loader.num_scenes:
            raise ValueError(
                f"scene_idx {idx} out of range [0, {loader.num_scenes})"
            )
    return indices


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
    agent_rank="insertion",
    max_agents=20,
    scenes=None,
    manifest=None,
):
    if agent_rank not in AGENT_RANK_MODES:
        raise ValueError(
            f"Invalid agent_rank: {agent_rank!r}. "
            f"Must be one of {AGENT_RANK_MODES}"
        )
    loader = NuScenesLoader(data_root, version=data_version)
    if loader.use_placeholder:
        raise RuntimeError(f"no nuScenes data at {data_root}")
    selected_scenes = select_extract_scenes(
        loader,
        scenes=scenes,
        manifest=manifest,
        metadata_scene_path=Path(data_root) / data_version / "scene.json",
    )
    selection_kind = (
        "manifest"
        if manifest is not None
        else ("explicit" if scenes is not None else "all")
    )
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
            "agent_rank": agent_rank,
            "max_agents": int(max_agents),
            "scene_selection": selection_kind,
            "selected_scene_indices": [int(i) for i in selected_scenes],
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "scenes": {},
    }
    for scene_idx in selected_scenes:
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
                agent_rank=agent_rank,
                max_agents=max_agents,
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


def build_parser():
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
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument(
        "--scenes",
        default=None,
        help="comma-separated nuScenes scene indices (default all loader scenes)",
    )
    selection.add_argument(
        "--manifest",
        default=None,
        help="heldout/source manifest selecting scene_idx values deterministically",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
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
        args.agent_rank,
        args.max_agents,
        scenes=args.scenes,
        manifest=args.manifest,
    )


if __name__ == "__main__":
    main()
