#!/usr/bin/env python3
"""CPU-only merge/aggregation helper for the 150-scene held-out nuScenes eval.

Combines the completed 82-scene run (/data/eval/val_holdout_82_v2) with the
future 68-scene complement run (/data/eval/val_holdout_rest68) into a final
150-scene output directory (/data/eval/val_holdout_150).

Subcommands:
  make-rest-source
      Read the all-150 source manifest and the v2 manifest, then emit a
      source manifest with exactly the official val scenes absent from v2
      (complete entries, schema preserved, sorted order).
  merge
      Validate disjoint scene coverage and union == all-150, merge keyed
      context/window payloads and calibration/replay summaries plus
      manifests/preflight, then recompute the CPU-only aggregate outputs via
      existing scripts in subprocesses using the canonical env python.
      Never writes into the v2 or rest directories.
  verify
      Re-check an existing merged output directory against the manifest,
      source manifest, expected counts, and protected mini hashes.

No GPU, CARLA, or nuScenes planner inference is performed here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"
SRC = ROOT / "src"
for _path in (EXPERIMENTS, SRC):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402

import heldout_val_harness as hv  # noqa: E402
from evaluation import bootstrap_ci  # noqa: E402
from scaleout_utils import leave_one_out  # noqa: E402

DEFAULT_ALL_SOURCE_MANIFEST = EXPERIMENTS / "nuscenes_val_manifest.json"
DEFAULT_V2_DIR = Path("/data/eval/val_holdout_82_v2")
DEFAULT_REST_DIR = Path("/data/eval/val_holdout_rest68")
DEFAULT_OUT_DIR = Path("/data/eval/val_holdout_150")
DEFAULT_REST_SOURCE_MANIFEST = (
    DEFAULT_REST_DIR / "source_manifest_missing68.json"
)
DEFAULT_DATA_ROOT = Path("/data/nuscenes")
DEFAULT_VERSION = "v1.0-trainval"
DEFAULT_EXPECTED_SCENES = 150
DEFAULT_EXPECTED_WINDOWS = 300
CANONICAL_PYTHON = Path(
    "/home/chand/.local/share/micromamba/envs/asp-safety/bin/python"
)
PROFILE_DIRS = ("primary_risk", "sensitivity_insertion")

SCENE_KEYED_FILES = (
    "cold_contexts_raw.json",
    "warm_contexts_raw.json",
    "warm_contexts_frame.json",
    "replay_contexts_raw.json",
)
WINDOWED_FILES = ("windows_raw.json",)
CALIBRATION_FILES = (
    "cold_calibration.json",
    "warm_calibration.json",
)
REPLAY_FILES = ("replay_warm.json",)
REQUIRED_PROFILE_FILES = (
    SCENE_KEYED_FILES
    + WINDOWED_FILES
    + CALIBRATION_FILES
    + REPLAY_FILES
    + ("frame_migration.json",)
)
OPTIONAL_SOURCE_FILES = (
    "windows_frame.json",
    "windows_frame_migration.json",
    "windows_frame_migration.md",
    "frame_migration.md",
    "gate_a.json",
    "gate_a.md",
    "windowed_eval.json",
    "windowed_eval.md",
    "latency_distribution.json",
    "latency_distribution.md",
)
OPTIONAL_TOP_LEVEL_FILES = ("commands.json", "run_log.json")

VOLATILE_META_KEYS = {
    "generated_at",
    "generated_at_utc",
    "created_at",
    "timestamp",
}
SCENE_LIST_META_KEYS = {"scenes", "selected_scene_indices"}

CALIBRATION_SHARED_KEYS = (
    "data_version",
    "extrapolated",
    "warm_predictions",
    "corrector_mode",
    "multimodal",
    "top_k",
    "max_repair_modes",
    "inferred_map_attributes",
    "inferred_traffic_lights",
    "agent_rank",
    "max_agents",
    "horizon_s",
    "horizon_steps_pred",
)
CALIBRATION_COMPUTED_KEYS = (
    "scenes",
    "scene_ids",
    "shard",
    "start_scene",
    "max_scenes",
    "resume_file",
    "l2_mean",
    "l2_values",
    "l2_ci95",
    "l2_leave_one_out",
    "gt_safe_rate",
    "gt_safe_rate_ci95",
    "pred_safe_rate",
    "pred_safe_rate_ci95",
    "pred_fixed_rate",
    "pred_fixed_rate_ci95",
    "per_scene",
    "gt_rule_counts",
    "pred_rule_counts",
    "pred_rule_counts_measured_Tle3",
    "pred_rule_counts_extrapolated_Tge4",
    "ms_planner_mean",
    "ms_checker_mean",
    "ms_corrector_mean",
    "context_dump",
)
REPLAY_SHARED_KEYS = (
    "data_version",
    "horizon_s",
    "horizon_steps_pred",
    "gt_checked_points",
    "interstep_check",
    "agents",
    "warm_predictions",
    "corrector_mode",
    "multimodal",
    "top_k",
    "max_repair_modes",
    "inferred_map_attributes",
    "inferred_traffic_lights",
    "agent_rank",
    "max_agents",
    "group_cap",
)
REPLAY_COMPUTED_KEYS = (
    "scenes",
    "scene_ids",
    "shard",
    "start_scene",
    "max_scenes",
    "resume_file",
    "n_tracked_total",
    "n_moving",
    "n_parked",
    "l2_mean",
    "l2_values",
    "l2_ci95",
    "l2_leave_one_out",
    "gt_safe_rate",
    "gt_safe_rate_6pt",
    "gt_safe_rate_ci95",
    "gt_safe_rate_4pt",
    "gt_safe_rate_4pt_ci95",
    "pred_safe_rate",
    "pred_safe_rate_ci95",
    "pred_fixed_rate",
    "pred_fixed_rate_ci95",
    "n_initial_safe",
    "n_initial_unsafe",
    "n_final_safe",
    "n_newly_fixed",
    "newly_fixed_of_unsafe",
    "newly_fixed_of_unsafe_ci95",
    "n_anchor_valid_fixed",
    "anchor_valid_fixed_of_unsafe",
    "anchor_valid_fixed_of_unsafe_ci95",
    "n_start_state_uncorrectable",
    "start_state_uncorrectable_rate_ci95",
    "per_scene",
    "gt_rule_counts",
    "gt_rule_counts_moving_only",
    "pred_rule_counts",
    "pred_rule_counts_moving_only",
    "ms_planner_mean",
    "ms_checker_mean",
    "ms_corrector_mean",
    "context_dump",
)


class MergeError(ValueError):
    """Raised when merge inputs are inconsistent or unsafe."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_names(names) -> str:
    return sha256_text("\n".join(names) + "\n")


def _read_json(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing JSON file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return sha256_file(path)


def _write_text(path: Path, text: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def _is_within(path: Path, parent: Path) -> bool:
    path = Path(path).resolve()
    parent = Path(parent).resolve()
    return path == parent or parent in path.parents


def _guard_out_path(path: Path, out_dir: Path, repo_root: Path = ROOT) -> Path:
    """Resolve a merged output path, confined to out_dir and off protected files."""
    out_resolved = Path(out_dir).resolve()
    resolved = hv.guard_output_path(Path(path).resolve(), repo_root)
    if not _is_within(resolved, out_resolved):
        raise MergeError(
            f"refusing to write outside out-dir ({out_resolved}): {resolved}"
        )
    return resolved


def _load_complete_source_entries(source: dict) -> list[dict]:
    if not isinstance(source, dict):
        raise MergeError("source manifest must be a JSON object")
    official = source.get("official_val")
    container = official if isinstance(official, dict) else source
    entries = container.get("complete_scenes")
    if not isinstance(entries, list) or not entries:
        names = container.get("complete_scene_names")
        if isinstance(names, list) and names:
            entries = [
                {"scene_name": str(name), "complete": True} for name in names
            ]
        else:
            raise MergeError(
                "source manifest has no complete official val scenes "
                "(expected official_val.complete_scenes or complete_scene_names)"
            )
    out: list[dict] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise MergeError("source complete_scenes entries must be objects")
        if entry.get("complete", True) is False:
            continue
        name = entry.get("scene_name") or entry.get("name")
        if not name:
            raise MergeError("source complete scene entry missing scene_name")
        if name in seen:
            raise MergeError(f"duplicate complete scene in source: {name}")
        seen.add(name)
        out.append(copy.deepcopy(entry))
    if not out:
        raise MergeError("source manifest has zero complete scenes")
    names = container.get("complete_scene_names")
    if isinstance(names, list) and names:
        if len(names) != len(set(names)):
            raise MergeError("source complete_scene_names contains duplicates")
        if set(names) != seen:
            raise MergeError(
                "source official_val.complete_scene_names does not match "
                "official_val.complete_scenes"
            )
    return out


def _manifest_scene_entries(manifest: dict, label: str) -> list[dict]:
    if not isinstance(manifest, dict):
        raise MergeError(f"{label} manifest must be a JSON object")
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise MergeError(f"{label} manifest has no scenes")
    out: list[dict] = []
    seen_idx: set[int] = set()
    seen_name: set[str] = set()
    for entry in scenes:
        if not isinstance(entry, dict):
            raise MergeError(f"{label} manifest scene entries must objects")
        if entry.get("complete", True) is False:
            raise MergeError(f"{label} manifest contains incomplete scene")
        idx = entry.get("scene_idx")
        name = entry.get("scene_name") or entry.get("name")
        if idx is None or not isinstance(idx, int):
            raise MergeError(f"{label} manifest entry missing integer scene_idx")
        if not name:
            raise MergeError(f"{label} manifest entry missing scene_name")
        if idx in seen_idx:
            raise MergeError(f"{label} manifest duplicate scene_idx: {idx}")
        if name in seen_name:
            raise MergeError(f"{label} manifest duplicate scene_name: {name}")
        seen_idx.add(idx)
        seen_name.add(name)
        out.append(entry)
    out.sort(key=lambda e: (int(e["scene_idx"]), str(e["scene_name"])))
    return out


def make_rest_source(
    all_source_manifest=DEFAULT_ALL_SOURCE_MANIFEST,
    v2_manifest=DEFAULT_V2_DIR / "manifest.json",
    out=DEFAULT_REST_SOURCE_MANIFEST,
) -> dict:
    """Emit the missing-scene source manifest (all-150 minus v2 scenes)."""
    all_path = Path(all_source_manifest).resolve()
    v2_path = Path(v2_manifest).resolve()
    out_path = Path(out).resolve()
    if not all_path.is_file():
        raise FileNotFoundError(f"all-source manifest not found: {all_path}")
    if not v2_path.is_file():
        raise FileNotFoundError(f"v2 manifest not found: {v2_path}")
    if out_path == all_path or out_path == v2_path:
        raise MergeError("refusing to overwrite a source/v2 manifest")
    if _is_within(out_path, v2_path.parent):
        raise MergeError(
            f"refusing to write source subset inside v2 directory: {out_path}"
        )

    source = _read_json(all_path)
    v2 = _read_json(v2_path)
    all_entries = _load_complete_source_entries(source)
    v2_entries = _manifest_scene_entries(v2, "v2")
    source_by_name = {
        (e.get("scene_name") or e.get("name")): e for e in all_entries
    }
    v2_names = {e["scene_name"] for e in v2_entries}
    unknown = sorted(v2_names - set(source_by_name))
    if unknown:
        raise MergeError(
            "v2 manifest contains scenes absent from all-source manifest: "
            f"{unknown[:10]}"
        )
    for entry in v2_entries:
        src = source_by_name[entry["scene_name"]]
        src_token = src.get("scene_token") or src.get("token")
        v2_token = entry.get("scene_token") or entry.get("token")
        if src_token and v2_token and src_token != v2_token:
            raise MergeError(
                f"token mismatch for {entry['scene_name']}: "
                f"v2={v2_token} source={src_token}"
            )
    missing = [
        e
        for e in all_entries
        if (e.get("scene_name") or e.get("name")) not in v2_names
    ]
    if not missing:
        raise MergeError(
            "v2 manifest already contains every complete source scene; "
            "no complement to emit"
        )
    missing.sort(key=lambda e: str(e.get("scene_name") or e.get("name")))
    selected_names = [str(e.get("scene_name") or e.get("name")) for e in missing]
    if len(v2_entries) + len(missing) != len(all_entries):
        raise MergeError(
            "subset arithmetic mismatch: "
            f"v2={len(v2_entries)} missing={len(missing)} "
            f"all={len(all_entries)}"
        )

    out_manifest = copy.deepcopy(source)
    official = out_manifest.setdefault("official_val", {})
    official["complete_scenes"] = copy.deepcopy(missing)
    official["complete_scene_names"] = list(selected_names)
    official["complete_scene_count"] = len(missing)

    coverage = official.get("coverage_by_part")
    if isinstance(coverage, dict) and all(
        isinstance(e.get("parts_with_members"), list) for e in missing
    ):
        for part_key, block in list(coverage.items()):
            if not isinstance(block, dict):
                continue
            try:
                part = int(part_key)
            except (TypeError, ValueError):
                continue
            present = [
                e
                for e in missing
                if part in [int(p) for p in e.get("parts_with_members", [])]
            ]
            block["val_scenes_present"] = len(present)
            if not present:
                block["val_camera_members"] = 0
            elif all("provided_by_selected_parts" in e for e in present):
                block["val_camera_members"] = int(
                    sum(int(e["provided_by_selected_parts"]) for e in present)
                )
            elif all("expected_camera_images" in e for e in present):
                block["val_camera_members"] = int(
                    sum(int(e["expected_camera_images"]) for e in present)
                )

    all_sha = sha256_file(all_path)
    v2_sha = sha256_file(v2_path)
    excluded_names = sorted(v2_names)
    derivation = {
        "kind": "heldout_val_source_subset",
        "generated_at_utc": _now_utc(),
        "all_source_manifest": {"path": str(all_path), "sha256": all_sha},
        "v2_manifest": {"path": str(v2_path), "sha256": v2_sha},
        "excluded_scene_count": len(v2_entries),
        "excluded_scene_names": excluded_names,
        "selected_scene_count": len(missing),
        "selected_scene_names": selected_names,
        "selected_scene_names_sha256": _sha256_names(selected_names),
    }
    out_manifest["subset_derivation"] = derivation

    out_path = Path(hv.guard_output_path(out_path, ROOT))
    out_sha = _write_json(out_path, out_manifest)
    return {
        "kind": "heldout_val_source_subset_written",
        "out": str(out_path),
        "out_sha256": out_sha,
        "all_source_manifest": str(all_path),
        "all_source_manifest_sha256": all_sha,
        "v2_manifest": str(v2_path),
        "v2_manifest_sha256": v2_sha,
        "source_scene_count": len(all_entries),
        "v2_scene_count": len(v2_entries),
        "selected_scene_count": len(missing),
        "selected_scene_names": selected_names,
        "excluded_scene_count": len(v2_entries),
        "selected_scene_names_sha256": derivation[
            "selected_scene_names_sha256"
        ],
    }


def validate_manifests(
    v2_manifest: dict,
    rest_manifest: dict,
    all_source_manifest: dict,
    *,
    expected_scenes: int = DEFAULT_EXPECTED_SCENES,
) -> dict:
    source_entries = _load_complete_source_entries(all_source_manifest)
    source_names = sorted(
        str(e.get("scene_name") or e.get("name")) for e in source_entries
    )
    if len(source_names) != expected_scenes:
        raise MergeError(
            f"all-source manifest has {len(source_names)} complete scenes; "
            f"expected {expected_scenes}"
        )
    source_by_name = {
        str(e.get("scene_name") or e.get("name")): e for e in source_entries
    }
    v2_entries = _manifest_scene_entries(v2_manifest, "v2")
    rest_entries = _manifest_scene_entries(rest_manifest, "rest")
    v2_idx = {int(e["scene_idx"]) for e in v2_entries}
    rest_idx = {int(e["scene_idx"]) for e in rest_entries}
    v2_names = {e["scene_name"] for e in v2_entries}
    rest_names = {e["scene_name"] for e in rest_entries}
    overlap_idx = sorted(v2_idx & rest_idx)
    overlap_names = sorted(v2_names & rest_names)
    if overlap_idx or overlap_names:
        raise MergeError(
            "scene sets overlap: "
            f"idx={overlap_idx[:10]} names={overlap_names[:10]}"
        )
    union_idx = v2_idx | rest_idx
    union_names = v2_names | rest_names
    if len(union_idx) != expected_scenes:
        raise MergeError(
            f"scene_idx union has {len(union_idx)}; expected {expected_scenes}"
        )
    if len(union_names) != expected_scenes:
        raise MergeError(
            f"scene_name union has {len(union_names)}; expected {expected_scenes}"
        )
    if union_names != set(source_names):
        missing = sorted(set(source_names) - union_names)
        extra = sorted(union_names - set(source_names))
        raise MergeError(
            "union of v2+rest scene names does not match all-source manifest: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )
    merged_entries = sorted(
        [copy.deepcopy(e) for e in v2_entries]
        + [copy.deepcopy(e) for e in rest_entries],
        key=lambda e: (int(e["scene_idx"]), str(e["scene_name"])),
    )
    for entry in merged_entries:
        src = source_by_name[entry["scene_name"]]
        src_token = src.get("scene_token") or src.get("token")
        entry_token = entry.get("scene_token") or entry.get("token")
        if src_token and entry_token and src_token != entry_token:
            raise MergeError(
                f"token mismatch for {entry['scene_name']}: "
                f"manifest={entry_token} source={src_token}"
            )

    for key in (
        "data_root",
        "version",
        "split",
        "split_source",
        "agent_rank",
        "window_policy",
        "selection_order",
    ):
        if key in v2_manifest and key in rest_manifest:
            if v2_manifest[key] != rest_manifest[key]:
                raise MergeError(
                    f"manifest config mismatch for {key}: "
                    f"{v2_manifest[key]!r} vs {rest_manifest[key]!r}"
                )

    data_root = (
        v2_manifest.get("data_root")
        or rest_manifest.get("data_root")
        or all_source_manifest.get("dataroot")
    )
    version = v2_manifest.get("version") or rest_manifest.get("version")
    metadata_checked = False
    if data_root and version:
        metadata_path = Path(str(data_root)) / str(version) / "scene.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            name_to_idx = {
                row.get("name"): idx
                for idx, row in enumerate(metadata)
                if isinstance(row, dict) and row.get("name")
            }
            for entry in merged_entries:
                got = name_to_idx.get(entry["scene_name"])
                if got is None:
                    raise MergeError(
                        f"scene missing from metadata scene.json: "
                        f"{entry['scene_name']}"
                    )
                if int(entry["scene_idx"]) != int(got):
                    raise MergeError(
                        f"scene_idx mismatch for {entry['scene_name']}: "
                        f"manifest={entry['scene_idx']} metadata={got}"
                    )
            expected_val_idx = {
                int(name_to_idx[name])
                for name in source_names
                if name in name_to_idx
            }
            if len(expected_val_idx) != expected_scenes:
                raise MergeError(
                    "metadata scene.json missing official val scenes: "
                    f"found {len(expected_val_idx)} of {expected_scenes}"
                )
            if union_idx != expected_val_idx:
                raise MergeError(
                    "union scene_idx does not equal all-source official val "
                    f"scene_idx: missing={sorted(expected_val_idx - union_idx)[:10]} "
                    f"extra={sorted(union_idx - expected_val_idx)[:10]}"
                )
            metadata_checked = True

    return {
        "v2_entries": v2_entries,
        "rest_entries": rest_entries,
        "merged_entries": merged_entries,
        "v2_idx": sorted(v2_idx),
        "rest_idx": sorted(rest_idx),
        "merged_idx": sorted(union_idx),
        "merged_names": sorted(union_names),
        "source_names": source_names,
        "source_entries": source_entries,
        "metadata_checked": metadata_checked,
    }


def merge_manifest_payloads(
    v2_manifest: dict,
    rest_manifest: dict,
    all_source_manifest: dict,
    validation: dict,
    *,
    v2_path: Path,
    rest_path: Path,
    all_source_path: Path,
    protected_snapshot: dict,
    merge_time: str,
) -> dict:
    merged = copy.deepcopy(v2_manifest)
    merged["generated_at_utc"] = merge_time
    git = hv._git_provenance(ROOT)
    merged.update(git)
    merged["source_manifest"] = {
        "path": str(Path(all_source_path).resolve()),
        "sha256": sha256_file(all_source_path),
    }
    official = all_source_manifest.get("official_val")
    if isinstance(official, dict) and isinstance(
        official.get("total_val_scenes"), int
    ):
        merged["official_val_count"] = official["total_val_scenes"]
    merged["complete_scene_count_available"] = len(validation["merged_entries"])
    merged["selected_scene_count"] = len(validation["merged_entries"])
    max_scenes = {
        v2_manifest.get("max_scenes"),
        rest_manifest.get("max_scenes"),
    }
    if len(max_scenes) > 1:
        raise MergeError(
            "manifest max_scenes differs across sources: "
            f"{sorted(max_scenes, key=str)}"
        )
    merged["max_scenes"] = v2_manifest.get("max_scenes")
    merged["scenes"] = copy.deepcopy(validation["merged_entries"])
    merged["protected_mini_artifacts"] = dict(sorted(protected_snapshot.items()))
    merged["protected_mini_artifact_count"] = len(protected_snapshot)
    merged["merge_provenance"] = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "component_manifests": {
            "v2": {
                "path": str(Path(v2_path).resolve()),
                "sha256": sha256_file(v2_path),
                "selected_scene_count": len(validation["v2_entries"]),
            },
            "rest": {
                "path": str(Path(rest_path).resolve()),
                "sha256": sha256_file(rest_path),
                "selected_scene_count": len(validation["rest_entries"]),
            },
        },
        "all_source_manifest": {
            "path": str(Path(all_source_path).resolve()),
            "sha256": sha256_file(all_source_path),
        },
        "metadata_scene_indices_checked": bool(validation["metadata_checked"]),
    }
    return merged


def merge_preflight_payloads(
    v2_preflight: dict,
    rest_preflight: dict,
    *,
    merged_manifest: dict,
    merged_manifest_path: Path,
    merged_manifest_sha256: str,
    v2_path: Path,
    rest_path: Path,
    source_provenance: dict,
    merge_time: str,
) -> dict:
    if not isinstance(v2_preflight, dict) or not isinstance(
        rest_preflight, dict
    ):
        raise MergeError("preflight reports must be JSON objects")
    if v2_preflight.get("kind") != rest_preflight.get("kind"):
        raise MergeError("preflight kind mismatch across sources")
    for key in ("data_root", "version", "metadata_dir"):
        if (
            key in v2_preflight
            and key in rest_preflight
            and v2_preflight[key] != rest_preflight[key]
        ):
            raise MergeError(f"preflight {key} mismatch across sources")
    v2_names = set(v2_preflight.get("scene_names") or [])
    rest_names = set(rest_preflight.get("scene_names") or [])
    if v2_names & rest_names:
        raise MergeError("preflight scene_names overlap across sources")
    union_names = v2_names | rest_names
    manifest_names = {e["scene_name"] for e in merged_manifest["scenes"]}
    if union_names != manifest_names:
        raise MergeError(
            "preflight scene_names union does not match merged manifest"
        )
    if int(v2_preflight.get("n_scenes", len(v2_names))) != len(v2_names):
        raise MergeError("v2 preflight n_scenes disagrees with scene_names")
    if int(rest_preflight.get("n_scenes", len(rest_names))) != len(
        rest_names
    ):
        raise MergeError("rest preflight n_scenes disagrees with scene_names")

    merged = copy.deepcopy(v2_preflight)
    merged["checked_at_utc"] = merge_time
    merged["manifest"] = {
        "path": str(Path(merged_manifest_path).resolve()),
        "sha256": merged_manifest_sha256,
    }
    merged["n_scenes"] = len(union_names)
    merged["scene_names"] = sorted(union_names)
    for key in (
        "missing_metadata_files",
        "missing_map_files",
        "scene_errors",
        "missing_camera_files",
        "missing_files",
        "incomplete_scenes",
    ):
        combined = list(v2_preflight.get(key) or []) + list(
            rest_preflight.get(key) or []
        )
        if combined or key in v2_preflight or key in rest_preflight:
            merged[key] = combined
    for key in (
        "n_samples_checked",
        "n_camera_files_expected",
        "n_camera_files_missing",
    ):
        if key in v2_preflight or key in rest_preflight:
            merged[key] = int(v2_preflight.get(key, 0)) + int(
                rest_preflight.get(key, 0)
            )
    for key in ("ok", "metadata_ok", "maps_ok", "scenes_ok"):
        if key in v2_preflight or key in rest_preflight:
            merged[key] = bool(v2_preflight.get(key, True)) and bool(
                rest_preflight.get(key, True)
            )
    merged["merge_provenance"] = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "v2_preflight": {
            "path": str(Path(v2_path).resolve()),
            "sha256": sha256_file(v2_path),
            "n_scenes": len(v2_names),
        },
        "rest_preflight": {
            "path": str(Path(rest_path).resolve()),
            "sha256": sha256_file(rest_path),
            "n_scenes": len(rest_names),
        },
        "sources": source_provenance,
    }
    return merged


def _parse_scene_key(key: str) -> int:
    if not isinstance(key, str) or not key:
        raise MergeError(f"invalid scene key: {key!r}")
    try:
        value = int(key)
    except ValueError as exc:
        raise MergeError(f"invalid scene key: {key!r}") from exc
    if str(value) != key:
        raise MergeError(f"non-canonical scene key: {key!r}")
    if value < 0:
        raise MergeError(f"negative scene key: {key!r}")
    return value


def _parse_window_key(key: str) -> tuple[int, int]:
    if not isinstance(key, str) or key.count(":") != 1:
        raise MergeError(f"invalid window key: {key!r}")
    s_part, sample_part = key.split(":")
    scene = _parse_scene_key(s_part)
    if not sample_part:
        raise MergeError(f"invalid window sample key: {key!r}")
    try:
        sample = int(sample_part)
    except ValueError as exc:
        raise MergeError(f"invalid window sample key: {key!r}") from exc
    if str(sample) != sample_part or sample < 0:
        raise MergeError(f"invalid window sample key: {key!r}")
    return scene, sample


def _merge_meta(
    meta_v2: dict,
    meta_rest: dict,
    *,
    merge_time: str,
    source_provenance: dict,
    extra: dict | None = None,
) -> dict:
    if meta_v2 is None:
        meta_v2 = {}
    if meta_rest is None:
        meta_rest = {}
    if not isinstance(meta_v2, dict) or not isinstance(meta_rest, dict):
        raise MergeError("payload meta must be JSON objects")
    merged = copy.deepcopy(meta_v2)
    conflicts: dict = {}
    for key, rest_value in meta_rest.items():
        if key not in merged:
            merged[key] = copy.deepcopy(rest_value)
            continue
        v2_value = merged[key]
        if v2_value == rest_value:
            continue
        if (
            key in SCENE_LIST_META_KEYS
            and isinstance(v2_value, list)
            and isinstance(rest_value, list)
        ):
            merged[key] = sorted(
                {int(x) for x in v2_value} | {int(x) for x in rest_value}
            )
        elif key in VOLATILE_META_KEYS:
            conflicts[key] = {"v2": v2_value, "rest": rest_value}
            merged[key] = merge_time
        else:
            raise MergeError(
                f"metadata conflict for {key!r}: "
                f"v2={v2_value!r} rest={rest_value!r}"
            )
    for key in VOLATILE_META_KEYS:
        if key in merged and key not in conflicts:
            source_value = merged[key]
            conflicts[key] = {
                "source": source_value,
                "merged": merge_time,
            }
            merged[key] = merge_time
    provenance = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "sources": copy.deepcopy(source_provenance),
        "metadata_conflicts": conflicts,
    }
    if extra:
        provenance.update(copy.deepcopy(extra))
    merged["merge_provenance"] = provenance
    return merged


def _check_key_union(union_keys: set[str], expected_keys: set[str], label: str):
    if not expected_keys:
        return
    missing = sorted(expected_keys - union_keys)
    extra = sorted(union_keys - expected_keys)
    if missing or extra:
        raise MergeError(
            f"{label} key union mismatch vs manifest: "
            f"missing={missing[:10]} extra={extra[:10]}"
        )


def _validate_payload_structure(payload, label: str) -> dict:
    if not isinstance(payload, dict):
        raise MergeError(f"{label} payload must be a JSON object")
    scenes = payload.get("scenes")
    if not isinstance(scenes, dict) or not scenes:
        raise MergeError(f"{label} payload missing non-empty scenes object")
    return scenes


def merge_scene_payload(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    source_provenance: dict | None = None,
    merge_time: str | None = None,
) -> dict:
    """Merge two scene-index-keyed payloads with disjoint-key validation."""
    merge_time = merge_time or _now_utc()
    source_provenance = source_provenance or {}
    v2_scenes = _validate_payload_structure(v2_payload, "v2")
    rest_scenes = _validate_payload_structure(rest_payload, "rest")
    for label, payload in (("v2", v2_payload), ("rest", rest_payload)):
        meta = payload.get("meta")
        if isinstance(meta, dict) and isinstance(meta.get("scenes"), list):
            meta_ids = sorted({int(x) for x in meta["scenes"]})
            key_ids = sorted(
                {_parse_scene_key(k) for k in payload["scenes"]}
            )
            if meta_ids != key_ids:
                raise MergeError(
                    f"{label} meta.scenes does not match scene keys"
                )
    v2_ids = {_parse_scene_key(k) for k in v2_scenes}
    rest_ids = {_parse_scene_key(k) for k in rest_scenes}
    overlap = sorted(v2_ids & rest_ids)
    if overlap:
        raise MergeError(
            f"scene key overlap between v2 and rest: {overlap[:10]}"
        )
    union_ids = v2_ids | rest_ids
    expected_keys = (
        {str(int(i)) for i in expected_scene_ids}
        if expected_scene_ids is not None
        else set()
    )
    _check_key_union(
        {str(i) for i in union_ids}, expected_keys, label="context scene"
    )
    merged_scenes = {}
    for key in sorted(
        set(v2_scenes) | set(rest_scenes), key=lambda k: _parse_scene_key(k)
    ):
        entry = v2_scenes.get(key, rest_scenes.get(key))
        if not isinstance(entry, dict):
            raise MergeError(f"scene entry {key!r} is not a JSON object")
        merged_scenes[key] = entry
    merged_meta = _merge_meta(
        v2_payload.get("meta"),
        rest_payload.get("meta"),
        merge_time=merge_time,
        source_provenance=source_provenance,
        extra={
            "n_scenes": len(merged_scenes),
            "n_v2_scenes": len(v2_ids),
            "n_rest_scenes": len(rest_ids),
        },
    )
    if isinstance(merged_meta.get("scenes"), list) and expected_keys:
        if sorted(int(x) for x in merged_meta["scenes"]) != sorted(
            int(x) for x in expected_keys
        ):
            raise MergeError("merged meta.scenes does not match manifest ids")
    merged = {
        k: copy.deepcopy(v)
        for k, v in v2_payload.items()
        if k not in ("meta", "scenes")
    }
    for k, v in rest_payload.items():
        if k in ("meta", "scenes") or k in merged:
            continue
        merged[k] = copy.deepcopy(v)
    merged["meta"] = merged_meta
    merged["scenes"] = merged_scenes
    return merged


def merge_window_payload(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    expected_windows: int | None = DEFAULT_EXPECTED_WINDOWS,
    max_windows_per_scene: int | None = None,
    source_provenance: dict | None = None,
    merge_time: str | None = None,
) -> dict:
    """Merge two scene:sample-keyed window payloads."""
    merge_time = merge_time or _now_utc()
    source_provenance = source_provenance or {}
    v2_scenes = _validate_payload_structure(v2_payload, "v2")
    rest_scenes = _validate_payload_structure(rest_payload, "rest")
    for label, payload in (("v2", v2_payload), ("rest", rest_payload)):
        meta = payload.get("meta")
        if isinstance(meta, dict) and isinstance(
            meta.get("selected_scene_indices"), list
        ):
            meta_ids = sorted(
                {int(x) for x in meta["selected_scene_indices"]}
            )
            key_ids = sorted(
                {_parse_window_key(k)[0] for k in payload["scenes"]}
            )
            if meta_ids != key_ids:
                raise MergeError(
                    f"{label} meta.selected_scene_indices does not match keys"
                )
    v2_keys = set(v2_scenes)
    rest_keys = set(rest_scenes)
    for key in v2_keys | rest_keys:
        _parse_window_key(key)
    overlap = sorted(v2_keys & rest_keys)
    if overlap:
        raise MergeError(
            f"window key overlap between v2 and rest: {overlap[:10]}"
        )
    merged_keys = v2_keys | rest_keys
    if expected_scene_ids is not None:
        expected_scene_keys = {str(int(i)) for i in expected_scene_ids}
        window_scene_ids = {
            str(_parse_window_key(k)[0]) for k in merged_keys
        }
        _check_key_union(
            window_scene_ids, expected_scene_keys, label="window scene"
        )
    if expected_windows is not None:
        if len(merged_keys) != int(expected_windows):
            raise MergeError(
                f"merged windows count {len(merged_keys)} != "
                f"expected {expected_windows}"
            )
    per_scene = Counter(_parse_window_key(k)[0] for k in merged_keys)
    if max_windows_per_scene is not None:
        too_many = {
            s: c
            for s, c in per_scene.items()
            if c > int(max_windows_per_scene)
        }
        if too_many:
            raise MergeError(
                f"windows per scene exceed policy max "
                f"{max_windows_per_scene}: {too_many}"
            )
    merged_scenes = {}
    for key in sorted(merged_keys, key=lambda k: _parse_window_key(k)):
        entry = v2_scenes.get(key, rest_scenes.get(key))
        if not isinstance(entry, dict):
            raise MergeError(f"window entry {key!r} is not a JSON object")
        scene_idx, sample_idx = _parse_window_key(key)
        if "scene_idx" in entry and int(entry["scene_idx"]) != scene_idx:
            raise MergeError(
                f"window {key} entry scene_idx={entry['scene_idx']} mismatch"
            )
        if "sample_idx" in entry and int(entry["sample_idx"]) != sample_idx:
            raise MergeError(
                f"window {key} entry sample_idx={entry['sample_idx']} mismatch"
            )
        merged_scenes[key] = entry
    merged_meta = _merge_meta(
        v2_payload.get("meta"),
        rest_payload.get("meta"),
        merge_time=merge_time,
        source_provenance=source_provenance,
        extra={
            "n_windows": len(merged_scenes),
            "n_scenes": len(per_scene),
            "n_v2_windows": len(v2_keys),
            "n_rest_windows": len(rest_keys),
        },
    )
    if isinstance(merged_meta.get("selected_scene_indices"), list) and (
        expected_scene_ids is not None
    ):
        if sorted(int(x) for x in merged_meta["selected_scene_indices"]) != sorted(
            int(x) for x in expected_scene_ids
        ):
            raise MergeError(
                "merged meta.selected_scene_indices does not match manifest"
            )
    merged = {
        k: copy.deepcopy(v)
        for k, v in v2_payload.items()
        if k not in ("meta", "scenes")
    }
    for k, v in rest_payload.items():
        if k in ("meta", "scenes") or k in merged:
            continue
        merged[k] = copy.deepcopy(v)
    merged["meta"] = merged_meta
    merged["scenes"] = merged_scenes
    return merged


def _validate_per_scene_rows(payload, label: str) -> list[dict]:
    if not isinstance(payload, dict):
        raise MergeError(f"{label} summary must be a JSON object")
    rows = payload.get("per_scene")
    if not isinstance(rows, list) or not rows:
        raise MergeError(f"{label} summary missing per_scene list")
    seen: set[int] = set()
    out = []
    for row in rows:
        if not isinstance(row, dict) or "scene" not in row:
            raise MergeError(f"{label} per_scene row missing scene id")
        sid = int(row["scene"])
        if sid in seen:
            raise MergeError(f"{label} duplicate per_scene scene {sid}")
        seen.add(sid)
        out.append(row)
    return out


def _merge_per_scene_rows(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    label: str,
):
    v2_rows = _validate_per_scene_rows(v2_payload, "v2 " + label)
    rest_rows = _validate_per_scene_rows(rest_payload, "rest " + label)
    v2_ids = {int(r["scene"]) for r in v2_rows}
    rest_ids = {int(r["scene"]) for r in rest_rows}
    overlap = sorted(v2_ids & rest_ids)
    if overlap:
        raise MergeError(
            f"{label} per_scene overlap between v2 and rest: {overlap[:10]}"
        )
    union_ids = v2_ids | rest_ids
    if expected_scene_ids is not None:
        expected = {int(i) for i in expected_scene_ids}
        missing = sorted(expected - union_ids)
        extra = sorted(union_ids - expected)
        if missing or extra:
            raise MergeError(
                f"{label} per_scene union mismatch: "
                f"missing={missing[:10]} extra={extra[:10]}"
            )
    merged_rows = sorted(
        [copy.deepcopy(r) for r in v2_rows]
        + [copy.deepcopy(r) for r in rest_rows],
        key=lambda r: int(r["scene"]),
    )
    return merged_rows, sorted(v2_ids), sorted(rest_ids)


def _validate_shared_keys(
    v2_payload: dict, rest_payload: dict, keys, label: str
):
    for key in keys:
        if key in v2_payload and key in rest_payload:
            if v2_payload[key] != rest_payload[key]:
                raise MergeError(
                    f"{label} config mismatch for {key!r}: "
                    f"v2={v2_payload[key]!r} rest={rest_payload[key]!r}"
                )


def _rate(count: int, total: int) -> float:
    return float(count) / total if total else 0.0


def _sum_rule_counts(rows: list[dict], key: str) -> dict:
    counts: Counter = Counter()
    for row in rows:
        for rule, count in (row.get(key) or {}).items():
            counts[rule] += int(count)
    return dict(sorted(counts.items()))


def _mean_field(rows: list[dict], key: str) -> float:
    values = [float(r.get(key, 0.0)) for r in rows]
    return float(np.mean(values)) if values else 0.0


def merge_calibration_payload(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    context_dump=None,
    source_provenance: dict | None = None,
    merge_time: str | None = None,
) -> dict:
    merge_time = merge_time or _now_utc()
    source_provenance = source_provenance or {}
    _validate_shared_keys(
        v2_payload, rest_payload, CALIBRATION_SHARED_KEYS, "calibration"
    )
    rows, v2_ids, rest_ids = _merge_per_scene_rows(
        v2_payload,
        rest_payload,
        expected_scene_ids=expected_scene_ids,
        label="calibration",
    )
    n = len(rows)
    l2_values = [float(r["l2"]) for r in rows]
    gt_safe = [bool(r.get("gt_safe")) for r in rows]
    pred_safe = [bool(r.get("pred_safe")) for r in rows]
    pred_fixed = [bool(r.get("fixed")) for r in rows]
    merged = copy.deepcopy(v2_payload)
    merged.update(
        {
            "scenes": n,
            "scene_ids": [int(r["scene"]) for r in rows],
            "shard": None,
            "start_scene": 0,
            "max_scenes": None,
            "resume_file": None,
            "l2_mean": float(np.mean(l2_values)) if l2_values else 0.0,
            "l2_values": l2_values,
            "l2_ci95": bootstrap_ci(l2_values),
            "l2_leave_one_out": leave_one_out(l2_values),
            "gt_safe_rate": _rate(sum(gt_safe), n),
            "gt_safe_rate_ci95": bootstrap_ci(gt_safe),
            "pred_safe_rate": _rate(sum(pred_safe), n),
            "pred_safe_rate_ci95": bootstrap_ci(pred_safe),
            "pred_fixed_rate": _rate(sum(pred_fixed), n),
            "pred_fixed_rate_ci95": bootstrap_ci(pred_fixed),
            "per_scene": rows,
            "gt_rule_counts": _sum_rule_counts(rows, "gt_rules"),
            "pred_rule_counts": _sum_rule_counts(rows, "pred_rules_counts"),
            "pred_rule_counts_measured_Tle3": _sum_rule_counts(
                rows, "pred_rules_measured_counts"
            ),
            "pred_rule_counts_extrapolated_Tge4": _sum_rule_counts(
                rows, "pred_rules_extrapolated_counts"
            ),
            "ms_planner_mean": _mean_field(rows, "ms_planner"),
            "ms_checker_mean": _mean_field(rows, "ms_checker"),
            "ms_corrector_mean": _mean_field(rows, "ms_corrector"),
        }
    )
    if context_dump is not None:
        merged["context_dump"] = str(Path(context_dump).resolve())
    merged["merge_provenance"] = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "sources": copy.deepcopy(source_provenance),
        "n_scenes": n,
        "n_v2_scenes": len(v2_ids),
        "n_rest_scenes": len(rest_ids),
        "recomputed_from_per_scene": True,
    }
    return merged


def merge_replay_payload(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    context_dump=None,
    source_provenance: dict | None = None,
    merge_time: str | None = None,
) -> dict:
    merge_time = merge_time or _now_utc()
    source_provenance = source_provenance or {}
    _validate_shared_keys(
        v2_payload, rest_payload, REPLAY_SHARED_KEYS, "replay"
    )
    rows, v2_ids, rest_ids = _merge_per_scene_rows(
        v2_payload,
        rest_payload,
        expected_scene_ids=expected_scene_ids,
        label="replay",
    )
    n = len(rows)
    l2_values = [float(r["l2"]) for r in rows]
    gt_safe = [bool(r.get("gt_safe")) for r in rows]
    gt_safe_4pt = [
        bool(r.get("gt_safe_4pt", r.get("gt_safe", False))) for r in rows
    ]
    pred_safe = [bool(r.get("pred_safe")) for r in rows]
    pred_fixed = [bool(r.get("fixed")) for r in rows]
    newly_fixed = [
        bool(
            r.get(
                "newly_fixed",
                (not bool(r.get("pred_safe"))) and bool(r.get("fixed")),
            )
        )
        for r in rows
    ]
    anchor_valid = [bool(r.get("anchor_valid", False)) for r in rows]
    anchor_fixed = [
        bool(new and anchor)
        for new, anchor in zip(newly_fixed, anchor_valid)
    ]
    start_uncorrectable = [
        bool(r.get("start_state_uncorrectable", False)) for r in rows
    ]
    n_initial_safe = sum(pred_safe)
    n_initial_unsafe = n - n_initial_safe
    n_final_safe = sum(pred_fixed)
    n_newly_fixed = sum(newly_fixed)
    n_anchor_valid_fixed = sum(anchor_fixed)
    n_start_uncorrectable = sum(start_uncorrectable)
    unsafe_idx = [i for i, safe in enumerate(pred_safe) if not safe]
    n_moving = sum(int(r.get("n_moving", 0)) for r in rows)
    n_parked = sum(int(r.get("n_parked", 0)) for r in rows)
    merged = copy.deepcopy(v2_payload)
    merged.update(
        {
            "scenes": n,
            "scene_ids": [int(r["scene"]) for r in rows],
            "shard": None,
            "start_scene": 0,
            "max_scenes": None,
            "resume_file": None,
            "n_tracked_total": n_moving + n_parked,
            "n_moving": n_moving,
            "n_parked": n_parked,
            "l2_mean": float(np.mean(l2_values)) if l2_values else 0.0,
            "l2_values": l2_values,
            "l2_ci95": bootstrap_ci(l2_values),
            "l2_leave_one_out": leave_one_out(l2_values),
            "gt_safe_rate": _rate(sum(gt_safe), n),
            "gt_safe_rate_6pt": _rate(sum(gt_safe), n),
            "gt_safe_rate_ci95": bootstrap_ci(gt_safe),
            "gt_safe_rate_4pt": _rate(sum(gt_safe_4pt), n),
            "gt_safe_rate_4pt_ci95": bootstrap_ci(gt_safe_4pt),
            "pred_safe_rate": _rate(n_initial_safe, n),
            "pred_safe_rate_ci95": bootstrap_ci(pred_safe),
            "pred_fixed_rate": _rate(n_final_safe, n),
            "pred_fixed_rate_ci95": bootstrap_ci(pred_fixed),
            "n_initial_safe": n_initial_safe,
            "n_initial_unsafe": n_initial_unsafe,
            "n_final_safe": n_final_safe,
            "n_newly_fixed": n_newly_fixed,
            "newly_fixed_of_unsafe": _rate(
                n_newly_fixed, n_initial_unsafe
            ),
            "newly_fixed_of_unsafe_ci95": bootstrap_ci(
                [newly_fixed[i] for i in unsafe_idx]
            ),
            "n_anchor_valid_fixed": n_anchor_valid_fixed,
            "anchor_valid_fixed_of_unsafe": _rate(
                n_anchor_valid_fixed, n_initial_unsafe
            ),
            "anchor_valid_fixed_of_unsafe_ci95": bootstrap_ci(
                [anchor_fixed[i] for i in unsafe_idx]
            ),
            "n_start_state_uncorrectable": n_start_uncorrectable,
            "start_state_uncorrectable_rate_ci95": bootstrap_ci(
                start_uncorrectable
            ),
            "per_scene": rows,
            "gt_rule_counts": _sum_rule_counts(rows, "gt_rules"),
            "gt_rule_counts_moving_only": _sum_rule_counts(
                rows, "gt_rules_moving"
            ),
            "pred_rule_counts": _sum_rule_counts(rows, "pred_rules_counts"),
            "pred_rule_counts_moving_only": _sum_rule_counts(
                rows, "pred_rules_moving_counts"
            ),
            "ms_planner_mean": _mean_field(rows, "ms_planner"),
            "ms_checker_mean": _mean_field(rows, "ms_checker"),
            "ms_corrector_mean": _mean_field(rows, "ms_corrector"),
        }
    )
    if context_dump is not None:
        merged["context_dump"] = str(Path(context_dump).resolve())
    merged["merge_provenance"] = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "sources": copy.deepcopy(source_provenance),
        "n_scenes": n,
        "n_v2_scenes": len(v2_ids),
        "n_rest_scenes": len(rest_ids),
        "recomputed_from_per_scene": True,
    }
    return merged


def _frame_migration_summary(rows: list[dict]) -> dict:
    raw = [float(r["l2_raw"]) for r in rows]
    frame = [float(r["l2_frame"]) for r in rows]
    if not rows:
        return {
            "n": 0,
            "l2_raw_mean": 0.0,
            "l2_frame_mean": 0.0,
            "l2_raw_median": 0.0,
            "l2_frame_median": 0.0,
            "improved": 0,
            "worsened": 0,
        }
    return {
        "n": len(rows),
        "l2_raw_mean": float(np.mean(raw)),
        "l2_frame_mean": float(np.mean(frame)),
        "l2_raw_median": float(np.median(raw)),
        "l2_frame_median": float(np.median(frame)),
        "improved": int(sum(1 for a, b in zip(raw, frame) if b < a)),
        "worsened": int(sum(1 for a, b in zip(raw, frame) if b > a)),
    }


def merge_frame_ledger(
    v2_payload: dict,
    rest_payload: dict,
    *,
    expected_scene_ids=None,
    contexts_input=None,
    contexts_output=None,
    windows_input=None,
    windows_output=None,
    source_provenance: dict | None = None,
    merge_time: str | None = None,
) -> dict:
    merge_time = merge_time or _now_utc()
    source_provenance = source_provenance or {}
    if not isinstance(v2_payload, dict) or not isinstance(
        rest_payload, dict
    ):
        raise MergeError("frame migration ledger must be JSON objects")
    v2_rows = v2_payload.get("contexts") or []
    rest_rows = rest_payload.get("contexts") or []
    if not isinstance(v2_rows, list) or not isinstance(rest_rows, list):
        raise MergeError("frame migration contexts must be lists")
    seen_v2 = {int(r["scene_idx"]) for r in v2_rows}
    seen_rest = {int(r["scene_idx"]) for r in rest_rows}
    overlap = sorted(seen_v2 & seen_rest)
    if overlap:
        raise MergeError(
            f"frame migration ledger scene overlap: {overlap[:10]}"
        )
    union = seen_v2 | seen_rest
    if expected_scene_ids is not None:
        expected = {int(i) for i in expected_scene_ids}
        missing = sorted(expected - union)
        extra = sorted(union - expected)
        if missing or extra:
            raise MergeError(
                f"frame migration ledger union mismatch: "
                f"missing={missing[:10]} extra={extra[:10]}"
            )
    rows = sorted(
        [copy.deepcopy(r) for r in v2_rows]
        + [copy.deepcopy(r) for r in rest_rows],
        key=lambda r: int(r["scene_idx"]),
    )
    merged = copy.deepcopy(v2_payload)
    merged["kind"] = v2_payload.get("kind", "frame_migration_s37")
    merged["contexts"] = rows
    merged["windows"] = []
    merged["summary_contexts"] = _frame_migration_summary(rows)
    merged["summary_windows"] = None
    if contexts_input is not None:
        merged["contexts_input"] = str(Path(contexts_input).resolve())
    if contexts_output is not None:
        merged["contexts_output"] = str(Path(contexts_output).resolve())
    if windows_input is not None:
        merged["windows_input"] = str(Path(windows_input).resolve())
    if windows_output is not None:
        merged["windows_output"] = str(Path(windows_output).resolve())
    merged["merge_provenance"] = {
        "kind": "merge_heldout_results",
        "generated_at_utc": merge_time,
        "sources": copy.deepcopy(source_provenance),
        "n_contexts": len(rows),
        "n_v2_contexts": len(seen_v2),
        "n_rest_contexts": len(seen_rest),
        "note": "warm_contexts_frame merged from source ledgers; windows recomputed",
    }
    return merged


def frame_ledger_markdown(ledger: dict) -> str:
    rows = ledger.get("contexts") or []
    summary = ledger.get("summary_contexts") or {}
    lines = [
        "# S37 P1 - Lidar-to-Ego Frame Migration",
        "",
        f"Contexts: {len(rows)}  Windows: 0",
        "",
        "| Set | N | L2 raw mean | L2 frame mean | improved | worsened |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if rows:
        lines.append(
            f"| warm_contexts_s34 | {summary.get('n', len(rows))} | "
            f"{summary.get('l2_raw_mean', 0.0):.3f} | "
            f"{summary.get('l2_frame_mean', 0.0):.3f} | "
            f"{summary.get('improved', 0)} | "
            f"{summary.get('worsened', 0)} |"
        )
    lines += [
        "",
        "| Scene | Sample | L2 raw | L2 frame |",
        "|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['scene_idx']} | middle | "
            f"{float(row['l2_raw']):.3f} | "
            f"{float(row['l2_frame']):.3f} |"
        )
    return "\n".join(lines) + "\n"


def resolve_python(python_executable=None) -> str:
    if python_executable:
        return str(python_executable)
    if CANONICAL_PYTHON.is_file():
        return str(CANONICAL_PYTHON)
    return sys.executable


def build_recompute_commands(
    out_dir: Path,
    *,
    data_root: str = str(DEFAULT_DATA_ROOT),
    version: str = DEFAULT_VERSION,
    python_executable=None,
) -> list[dict]:
    python = resolve_python(python_executable)
    out_dir = Path(out_dir)
    commands: list[dict] = []

    def add(stage: str, script: str, args: list, outputs: list[Path]):
        argv = [
            python,
            str((EXPERIMENTS / script).resolve()),
            *[str(a) for a in args],
        ]
        commands.append(
            {
                "stage": stage,
                "argv": argv,
                "outputs": [str(Path(p).resolve()) for p in outputs],
            }
        )

    for profile in PROFILE_DIRS:
        p = out_dir / profile
        add(
            f"{profile}_migrate_windows",
            "migrate_contexts_s37.py",
            [
                "--data-dir",
                str(data_root),
                "--version",
                str(version),
                "--contexts",
                p / "warm_contexts_raw.json",
                "--out-contexts",
                p / "warm_contexts_frame.json",
                "--windows",
                p / "windows_raw.json",
                "--out-windows",
                p / "windows_frame.json",
                "--out-ledger",
                p / "windows_frame_migration.json",
                "--out-md",
                p / "windows_frame_migration.md",
                "--skip-contexts",
            ],
            [
                p / "windows_frame.json",
                p / "windows_frame_migration.json",
                p / "windows_frame_migration.md",
            ],
        )
        add(
            f"{profile}_windowed_eval",
            "windowed_eval_s37.py",
            [
                "--in",
                p / "windows_frame.json",
                "--out",
                p / "windowed_eval.json",
                "--md",
                p / "windowed_eval.md",
            ],
            [p / "windowed_eval.json", p / "windowed_eval.md"],
        )
        add(
            f"{profile}_gate_a",
            "gate_a_s37.py",
            [
                "--raw",
                p / "warm_contexts_raw.json",
                "--frame",
                p / "warm_contexts_frame.json",
                "--out",
                p / "gate_a.json",
                "--md",
                p / "gate_a.md",
                "--interstep",
            ],
            [p / "gate_a.json", p / "gate_a.md"],
        )
        add(
            f"{profile}_latency_distribution",
            "latency_distribution.py",
            [
                "--frame",
                p / "warm_contexts_frame.json",
                "--out",
                p / "latency_distribution.json",
                "--md",
                p / "latency_distribution.md",
            ],
            [
                p / "latency_distribution.json",
                p / "latency_distribution.md",
            ],
        )
    add(
        "same_code_stl_smt_micp_baseline",
        "stl_baseline.py",
        [
            "--frame",
            out_dir / "primary_risk" / "warm_contexts_frame.json",
            "--out",
            out_dir / "baselines" / "stl_baseline.json",
            "--md",
            out_dir / "baselines" / "stl_baseline.md",
        ],
        [
            out_dir / "baselines" / "stl_baseline.json",
            out_dir / "baselines" / "stl_baseline.md",
        ],
    )
    return commands


def _run_recompute_command(cmd: dict, logs_dir: Path) -> dict:
    log_path = Path(logs_dir) / f"{cmd['stage']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.run(
        cmd["argv"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    log_text = (
        f"$ {' '.join(str(a) for a in cmd['argv'])}\n"
        f"exit_code={proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout}\n"
        f"--- stderr ---\n{proc.stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")
    record = dict(cmd)
    record["returncode"] = proc.returncode
    record["log"] = str(log_path.resolve())
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(
            f"recompute stage {cmd['stage']} failed rc={proc.returncode}; "
            f"see {log_path}\n{tail}"
        )
    return record


def verify_outputs(
    out_dir,
    *,
    expected_scenes: int = DEFAULT_EXPECTED_SCENES,
    expected_windows: int = DEFAULT_EXPECTED_WINDOWS,
    all_source_manifest=DEFAULT_ALL_SOURCE_MANIFEST,
    repo_root: Path = ROOT,
    require_summary: bool = False,
) -> dict:
    out_dir = Path(out_dir).resolve()
    errors: list[str] = []
    checks: dict = {}

    def check(name: str, condition: bool, message: str) -> bool:
        checks[name] = bool(condition)
        if not condition:
            errors.append(message)
        return bool(condition)

    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "errors": [f"missing merged manifest: {manifest_path}"],
            "checks": {"manifest_exists": False},
        }
    manifest = _read_json(manifest_path)
    try:
        entries = _manifest_scene_entries(manifest, "merged")
    except MergeError as exc:
        errors.append(str(exc))
        entries = []
    expected_keys = {str(int(e["scene_idx"])) for e in entries}
    expected_ids = {int(e["scene_idx"]) for e in entries}
    check(
        "n_scenes",
        len(entries) == expected_scenes,
        f"manifest has {len(entries)} scenes; expected {expected_scenes}",
    )
    source_names = set(
        str(x.get("scene_name") or x.get("name"))
        for x in _load_complete_source_entries(_read_json(all_source_manifest))
    )
    check(
        "scene_union_matches_all_source",
        {e["scene_name"] for e in entries} == source_names,
        "merged scene names do not match all-source manifest",
    )

    data_root = manifest.get("data_root")
    version = manifest.get("version")
    metadata_path = (
        Path(str(data_root)) / str(version) / "scene.json"
        if data_root and version
        else None
    )
    if metadata_path and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        idx_by_name = {
            row.get("name"): i
            for i, row in enumerate(metadata)
            if isinstance(row, dict) and row.get("name")
        }
        idx_ok = all(
            idx_by_name.get(e["scene_name"]) == int(e["scene_idx"])
            for e in entries
        )
        check(
            "scene_idx_matches_metadata",
            idx_ok,
            "merged manifest scene_idx disagrees with metadata scene.json",
        )

    preflight_path = out_dir / "preflight.json"
    if preflight_path.is_file():
        pre = _read_json(preflight_path)
        check(
            "preflight_n_scenes",
            int(pre.get("n_scenes", -1)) == expected_scenes,
            f"preflight n_scenes={pre.get('n_scenes')} != {expected_scenes}",
        )
        check(
            "preflight_scene_names",
            set(pre.get("scene_names") or [])
            == {e["scene_name"] for e in entries},
            "preflight scene_names do not match merged manifest",
        )
        check(
            "preflight_ok",
            bool(pre.get("ok")),
            "merged preflight ok is false",
        )
    else:
        check("preflight_exists", False, f"missing preflight: {preflight_path}")

    current_protected = hv.protected_mini_snapshot(repo_root)
    manifest_protected = manifest.get("protected_mini_artifacts")
    check(
        "protected_mini_hashes_match",
        isinstance(manifest_protected, dict)
        and manifest_protected == current_protected,
        "merged manifest protected_mini_artifacts != current repo snapshot",
    )

    policy = manifest.get("window_policy") or {}
    max_per_scene = policy.get("max_windows_per_scene")

    for profile in PROFILE_DIRS:
        pdir = out_dir / profile
        for fname in SCENE_KEYED_FILES + CALIBRATION_FILES + REPLAY_FILES:
            fpath = pdir / fname
            if not fpath.is_file():
                check(
                    f"{profile}_{fname}_exists",
                    False,
                    f"missing {fpath}",
                )
                continue
            payload = _read_json(fpath)
            if "scenes" in payload and isinstance(payload["scenes"], dict):
                keys = set(payload["scenes"])
            elif "per_scene" in payload and isinstance(
                payload["per_scene"], list
            ):
                keys = {str(int(r["scene"])) for r in payload["per_scene"]}
            else:
                keys = set()
            check(
                f"{profile}_{fname}_scene_keys",
                keys == expected_keys,
                f"{profile}/{fname} keys mismatch: "
                f"missing={sorted(expected_keys - keys)[:5]} "
                f"extra={sorted(keys - expected_keys)[:5]}",
            )
        for fname in ("windows_raw.json", "windows_frame.json"):
            fpath = pdir / fname
            if not fpath.is_file():
                check(
                    f"{profile}_{fname}_exists",
                    False,
                    f"missing {fpath}",
                )
                continue
            payload = _read_json(fpath)
            scenes = payload.get("scenes") if isinstance(payload, dict) else None
            if not isinstance(scenes, dict):
                check(
                    f"{profile}_{fname}_keys",
                    False,
                    f"{profile}/{fname} missing scenes dict",
                )
                continue
            check(
                f"{profile}_{fname}_n_windows",
                len(scenes) == expected_windows,
                f"{profile}/{fname} has {len(scenes)} windows; "
                f"expected {expected_windows}",
            )
            try:
                win_scene_keys = {
                    str(_parse_window_key(k)[0]) for k in scenes
                }
            except MergeError as exc:
                check(
                    f"{profile}_{fname}_key_format",
                    False,
                    f"{profile}/{fname}: {exc}",
                )
                win_scene_keys = set()
            check(
                f"{profile}_{fname}_scene_coverage",
                win_scene_keys == expected_keys,
                f"{profile}/{fname} window scene keys mismatch",
            )
            if max_per_scene is not None:
                counts = Counter(_parse_window_key(k)[0] for k in scenes)
                check(
                    f"{profile}_{fname}_max_per_scene",
                    all(int(c) <= int(max_per_scene) for c in counts.values()),
                    f"{profile}/{fname} exceeds max_windows_per_scene",
                )
            if fname == "windows_frame.json":
                check(
                    f"{profile}_windows_frame_migrated",
                    all(
                        isinstance(e, dict)
                        and e.get("frame") == "ego"
                        and e.get("frame_migration") == "lidar_to_ego_s37"
                        for e in scenes.values()
                    ),
                    f"{profile} windows_frame lacks ego migration markers",
                )

        ledger_path = pdir / "frame_migration.json"
        if ledger_path.is_file():
            ledger = _read_json(ledger_path)
            rows = ledger.get("contexts") or []
            check(
                f"{profile}_frame_ledger_scenes",
                {str(int(r["scene_idx"])) for r in rows} == expected_keys,
                f"{profile} frame_migration contexts keys mismatch",
            )
        else:
            check(
                f"{profile}_frame_ledger_exists",
                False,
                f"missing {ledger_path}",
            )

        we_path = pdir / "windowed_eval.json"
        if we_path.is_file():
            we = _read_json(we_path)
            for engine in ("heuristic", "qp"):
                block = (we.get("engines") or {}).get(engine) or {}
                check(
                    f"{profile}_windowed_eval_{engine}",
                    int(block.get("n_windows", -1)) == expected_windows
                    and len(block.get("rows") or []) == expected_windows,
                    f"{profile} windowed_eval {engine} n_windows="
                    f"{block.get('n_windows')} expected {expected_windows}",
                )
        else:
            check(
                f"{profile}_windowed_eval_exists",
                False,
                f"missing {we_path}",
            )

        gate_path = pdir / "gate_a.json"
        if gate_path.is_file():
            gate = _read_json(gate_path)
            runs = gate.get("runs") or {}
            for run_name in (
                "frame_heuristic",
                "frame_qp",
                "raw_heuristic",
                "raw_qp",
            ):
                block = runs.get(run_name) or {}
                summary = block.get("summary") or {}
                check(
                    f"{profile}_gate_a_{run_name}",
                    int(summary.get("n", -1)) == expected_scenes
                    and len(block.get("rows") or []) == expected_scenes,
                    f"{profile} gate_a {run_name} n={summary.get('n')} "
                    f"expected {expected_scenes}",
                )
        else:
            check(
                f"{profile}_gate_a_exists",
                False,
                f"missing {gate_path}",
            )

        lat_path = pdir / "latency_distribution.json"
        if lat_path.is_file():
            lat = _read_json(lat_path)
            rows = lat.get("rows") or []
            check(
                f"{profile}_latency_rows",
                len(rows) == expected_scenes
                and {str(int(r["scene_idx"])) for r in rows}
                == expected_keys,
                f"{profile} latency rows mismatch "
                f"(n={len(rows)}, expected {expected_scenes})",
            )
        else:
            check(
                f"{profile}_latency_exists",
                False,
                f"missing {lat_path}",
            )

    stl_path = out_dir / "baselines" / "stl_baseline.json"
    if stl_path.is_file():
        stl = _read_json(stl_path)
        rows = stl.get("rows") or {}
        for method in ("asp_heuristic", "asp_qp", "micp", "smt", "stl"):
            m_rows = rows.get(method) or []
            check(
                f"baselines_stl_{method}_rows",
                len(m_rows) == expected_scenes
                and {str(int(r["scene_idx"])) for r in m_rows}
                == expected_keys,
                f"stl_baseline {method} rows mismatch "
                f"(n={len(m_rows)}, expected {expected_scenes})",
            )
        rob = stl.get("stl_robustness") or []
        check(
            "baselines_stl_robustness_rows",
            len(rob) == expected_scenes
            and {str(int(r["scene_idx"])) for r in rob} == expected_keys,
            f"stl_baseline stl_robustness rows mismatch "
            f"(n={len(rob)}, expected {expected_scenes})",
        )
    else:
        check(
            "baselines_stl_exists", False, f"missing baseline: {stl_path}"
        )

    summary_path = out_dir / "FINAL_SUMMARY.json"
    if require_summary:
        check(
            "final_summary_exists",
            summary_path.is_file(),
            f"missing {summary_path}",
        )
    elif summary_path.is_file():
        checks["final_summary_exists"] = True

    checks["expected_scene_count"] = len(expected_ids)
    checks["expected_windows"] = expected_windows
    return {
        "ok": not errors,
        "errors": errors,
        "checks": checks,
    }


def _source_file_hashes(base_dir: Path, profile_dirs=PROFILE_DIRS) -> dict:
    hashes: dict = {}
    top_files = ["manifest.json", "preflight.json"] + list(
        OPTIONAL_TOP_LEVEL_FILES
    )
    for name in top_files:
        path = base_dir / name
        if path.is_file():
            hashes[name] = sha256_file(path)
    for profile in profile_dirs:
        for name in REQUIRED_PROFILE_FILES + OPTIONAL_SOURCE_FILES:
            path = base_dir / profile / name
            if path.is_file():
                hashes[f"{profile}/{name}"] = sha256_file(path)
    for name in ("stl_baseline.json", "stl_baseline.md"):
        path = base_dir / "baselines" / name
        if path.is_file():
            hashes[f"baselines/{name}"] = sha256_file(path)
    return hashes


def _pre_rest_dry_run(
    *,
    v2_dir: Path,
    rest_dir: Path,
    all_source_manifest: Path,
    v2_manifest: dict,
    all_source: dict,
    rest_source_path: Path,
) -> dict:
    """Validate v2 + complement source manifest while rest run is pending."""
    source_entries = _load_complete_source_entries(all_source)
    source_names = sorted(
        str(e.get("scene_name") or e.get("name")) for e in source_entries
    )
    v2_entries = _manifest_scene_entries(v2_manifest, "v2")
    v2_names = {e["scene_name"] for e in v2_entries}
    unknown = sorted(v2_names - set(source_names))
    if unknown:
        raise MergeError(
            f"v2 manifest scenes absent from all-source: {unknown[:10]}"
        )
    missing_names = sorted(set(source_names) - v2_names)
    rest_source = _read_json(rest_source_path)
    rest_entries = _load_complete_source_entries(rest_source)
    rest_names = sorted(
        str(e.get("scene_name") or e.get("name")) for e in rest_entries
    )
    if rest_names != missing_names:
        raise MergeError(
            "rest source manifest selected scenes != all-source minus v2: "
            f"missing_from_rest={sorted(set(missing_names) - set(rest_names))[:5]} "
            f"extra_in_rest={sorted(set(rest_names) - set(missing_names))[:5]}"
        )
    derivation = rest_source.get("subset_derivation") or {}
    v2_sha = sha256_file(v2_dir / "manifest.json")
    all_sha = sha256_file(all_source_manifest)
    if derivation.get("v2_manifest", {}).get("sha256") != v2_sha:
        raise MergeError(
            "rest source derivation v2 manifest sha does not match "
            f"{v2_dir / 'manifest.json'}"
        )
    if derivation.get("all_source_manifest", {}).get("sha256") != all_sha:
        raise MergeError(
            "rest source derivation all-source sha does not match "
            f"{all_source_manifest}"
        )
    protected = hv.protected_mini_snapshot(ROOT)
    v2_protected = v2_manifest.get("protected_mini_artifacts")
    protected_match = v2_protected == protected
    if not protected_match:
        raise MergeError(
            "v2 manifest protected_mini_artifacts do not match current repo"
        )
    expected_rest_files = ["manifest.json", "preflight.json"]
    for profile in PROFILE_DIRS:
        for name in REQUIRED_PROFILE_FILES:
            expected_rest_files.append(f"{profile}/{name}")
    missing_rest = [
        rel for rel in expected_rest_files if not (rest_dir / rel).is_file()
    ]
    return {
        "kind": "merge_heldout_results_dry_run",
        "generated_at_utc": _now_utc(),
        "dry_run": True,
        "rest_ready": False,
        "note": (
            "rest68 run outputs are not present yet; validated v2 and the "
            "complement source manifest only. No files were written."
        ),
        "v2_dir": str(v2_dir.resolve()),
        "rest_dir": str(rest_dir.resolve()),
        "all_source_manifest": {
            "path": str(all_source_manifest.resolve()),
            "sha256": all_sha,
        },
        "v2_manifest": {
            "path": str((v2_dir / "manifest.json").resolve()),
            "sha256": v2_sha,
            "n_scenes": len(v2_entries),
            "protected_mini_hashes_match": protected_match,
        },
        "rest_source_manifest": {
            "path": str(rest_source_path.resolve()),
            "sha256": sha256_file(rest_source_path),
            "n_scenes": len(rest_entries),
            "selected_scene_names_sha256": _sha256_names(rest_names),
        },
        "source_scene_count": len(source_names),
        "complement_scene_count": len(missing_names),
        "disjoint": not bool(v2_names & set(rest_names)),
        "complement_matches_minus_v2": True,
        "rest_expected_files": expected_rest_files,
        "rest_missing_files": missing_rest,
    }


def merge_all(
    v2_dir=DEFAULT_V2_DIR,
    rest_dir=DEFAULT_REST_DIR,
    all_source_manifest=DEFAULT_ALL_SOURCE_MANIFEST,
    out_dir=DEFAULT_OUT_DIR,
    *,
    expected_scenes: int = DEFAULT_EXPECTED_SCENES,
    expected_windows: int = DEFAULT_EXPECTED_WINDOWS,
    python_executable=None,
    dry_run: bool = False,
    force: bool = False,
    repo_root: Path = ROOT,
) -> dict:
    v2_dir = Path(v2_dir).resolve()
    rest_dir = Path(rest_dir).resolve()
    all_source_path = Path(all_source_manifest).resolve()
    out_dir = Path(out_dir).resolve()
    if not v2_dir.is_dir():
        raise FileNotFoundError(f"v2 directory not found: {v2_dir}")
    if not rest_dir.is_dir():
        raise FileNotFoundError(f"rest directory not found: {rest_dir}")
    if not all_source_path.is_file():
        raise FileNotFoundError(
            f"all-source manifest not found: {all_source_path}"
        )
    if v2_dir == rest_dir:
        raise MergeError("--v2-dir and --rest-dir must differ")
    if _is_within(v2_dir, rest_dir) or _is_within(rest_dir, v2_dir):
        raise MergeError("--v2-dir and --rest-dir must not overlap")
    for label, src in (("v2", v2_dir), ("rest", rest_dir)):
        if _is_within(out_dir, src) or _is_within(src, out_dir):
            raise MergeError(
                f"refusing out-dir overlapping {label} dir: {out_dir} vs {src}"
            )
    if not dry_run and out_dir.exists():
        existing = list(out_dir.iterdir()) if out_dir.is_dir() else []
        if existing and not force:
            raise MergeError(
                f"out-dir exists and is non-empty: {out_dir} "
                "(pass --force to overwrite merged outputs)"
            )

    merge_time = _now_utc()
    protected_before = hv.protected_mini_snapshot(repo_root)
    all_source = _read_json(all_source_path)
    v2_manifest_path = v2_dir / "manifest.json"
    rest_manifest_path = rest_dir / "manifest.json"
    if not v2_manifest_path.is_file():
        raise FileNotFoundError(f"missing v2 manifest: {v2_manifest_path}")
    v2_manifest = _read_json(v2_manifest_path)
    if not rest_manifest_path.is_file():
        rest_source_path = rest_dir / "source_manifest_missing68.json"
        if dry_run and rest_source_path.is_file():
            return _pre_rest_dry_run(
                v2_dir=v2_dir,
                rest_dir=rest_dir,
                all_source_manifest=all_source_path,
                v2_manifest=v2_manifest,
                all_source=all_source,
                rest_source_path=rest_source_path,
            )
        raise FileNotFoundError(f"missing rest manifest: {rest_manifest_path}")
    rest_manifest = _read_json(rest_manifest_path)

    validation = validate_manifests(
        v2_manifest,
        rest_manifest,
        all_source,
        expected_scenes=expected_scenes,
    )
    expected_ids = validation["merged_idx"]

    for label, manifest in (("v2", v2_manifest), ("rest", rest_manifest)):
        pm = manifest.get("protected_mini_artifacts")
        if pm is not None and pm != protected_before:
            raise MergeError(
                f"{label} manifest protected_mini_artifacts do not match "
                "current repo snapshot"
            )

    required_rel = ["manifest.json", "preflight.json"]
    for profile in PROFILE_DIRS:
        for name in REQUIRED_PROFILE_FILES:
            required_rel.append(f"{profile}/{name}")
    missing_required = []
    for label, base in (("v2", v2_dir), ("rest", rest_dir)):
        for rel in required_rel:
            if not (base / rel).is_file():
                missing_required.append(f"{label}:{rel}")
    if missing_required:
        raise FileNotFoundError(
            "missing required source files: " + ", ".join(missing_required)
        )

    v2_preflight_path = v2_dir / "preflight.json"
    rest_preflight_path = rest_dir / "preflight.json"
    v2_preflight = _read_json(v2_preflight_path)
    rest_preflight = _read_json(rest_preflight_path)
    if set(v2_preflight.get("scene_names") or []) != {
        e["scene_name"] for e in validation["v2_entries"]
    }:
        raise MergeError("v2 preflight scene_names != v2 manifest scenes")
    if set(rest_preflight.get("scene_names") or []) != {
        e["scene_name"] for e in validation["rest_entries"]
    }:
        raise MergeError("rest preflight scene_names != rest manifest scenes")

    source_hashes = {
        "v2": _source_file_hashes(v2_dir),
        "rest": _source_file_hashes(rest_dir),
    }
    other_top_files = {}
    for label, base in (("v2", v2_dir), ("rest", rest_dir)):
        other = {}
        logs_dir = base / "logs"
        if logs_dir.is_dir():
            logs = sorted(p.name for p in logs_dir.iterdir() if p.is_file())
            other["logs_dir"] = str(logs_dir.resolve())
            other["logs_file_count"] = len(logs)
        other_top_files[label] = other

    merged_outputs: dict = {"profiles": {}, "files": {}}
    policy = v2_manifest.get("window_policy") or {}
    max_per_scene = policy.get("max_windows_per_scene")

    def write_out(path: Path, payload, *, json_format=True):
        target = _guard_out_path(path, out_dir, repo_root)
        if dry_run:
            return None
        if json_format:
            return _write_json(target, payload)
        return _write_text(target, payload)

    for profile in PROFILE_DIRS:
        p_v2 = v2_dir / profile
        p_rest = rest_dir / profile
        p_out = out_dir / profile
        merged_outputs["profiles"][profile] = {}
        for fname in SCENE_KEYED_FILES:
            pv = _read_json(p_v2 / fname)
            pr = _read_json(p_rest / fname)
            sp = {
                "v2": {
                    "dir": str(v2_dir),
                    "file": str((p_v2 / fname).resolve()),
                    "sha256": sha256_file(p_v2 / fname),
                    "n_entries": len(pv.get("scenes") or {}),
                },
                "rest": {
                    "dir": str(rest_dir),
                    "file": str((p_rest / fname).resolve()),
                    "sha256": sha256_file(p_rest / fname),
                    "n_entries": len(pr.get("scenes") or {}),
                },
            }
            merged_payload = merge_scene_payload(
                pv,
                pr,
                expected_scene_ids=expected_ids,
                source_provenance=sp,
                merge_time=merge_time,
            )
            out_sha = write_out(p_out / fname, merged_payload)
            merged_outputs["profiles"][profile][fname] = {
                "n_entries": len(merged_payload["scenes"]),
                "sha256": out_sha,
            }
            del pv, pr, merged_payload

        pv = _read_json(p_v2 / "windows_raw.json")
        pr = _read_json(p_rest / "windows_raw.json")
        sp = {
            "v2": {
                "dir": str(v2_dir),
                "file": str((p_v2 / "windows_raw.json").resolve()),
                "sha256": sha256_file(p_v2 / "windows_raw.json"),
                "n_entries": len(pv.get("scenes") or {}),
            },
            "rest": {
                "dir": str(rest_dir),
                "file": str((p_rest / "windows_raw.json").resolve()),
                "sha256": sha256_file(p_rest / "windows_raw.json"),
                "n_entries": len(pr.get("scenes") or {}),
            },
        }
        merged_windows = merge_window_payload(
            pv,
            pr,
            expected_scene_ids=expected_ids,
            expected_windows=expected_windows,
            max_windows_per_scene=max_per_scene,
            source_provenance=sp,
            merge_time=merge_time,
        )
        out_sha = write_out(p_out / "windows_raw.json", merged_windows)
        merged_outputs["profiles"][profile]["windows_raw.json"] = {
            "n_entries": len(merged_windows["scenes"]),
            "sha256": out_sha,
        }
        n_windows_merged = len(merged_windows["scenes"])
        del pv, pr, merged_windows

        for fname, merger in (
            ("cold_calibration.json", merge_calibration_payload),
            ("warm_calibration.json", merge_calibration_payload),
        ):
            pv = _read_json(p_v2 / fname)
            pr = _read_json(p_rest / fname)
            sp = {
                "v2": {
                    "dir": str(v2_dir),
                    "file": str((p_v2 / fname).resolve()),
                    "sha256": sha256_file(p_v2 / fname),
                    "n_entries": len(pv.get("per_scene") or []),
                },
                "rest": {
                    "dir": str(rest_dir),
                    "file": str((p_rest / fname).resolve()),
                    "sha256": sha256_file(p_rest / fname),
                    "n_entries": len(pr.get("per_scene") or []),
                },
            }
            context_name = (
                "cold_contexts_raw.json"
                if fname.startswith("cold")
                else "warm_contexts_raw.json"
            )
            merged_payload = merger(
                pv,
                pr,
                expected_scene_ids=expected_ids,
                context_dump=p_out / context_name,
                source_provenance=sp,
                merge_time=merge_time,
            )
            out_sha = write_out(p_out / fname, merged_payload)
            merged_outputs["profiles"][profile][fname] = {
                "n_entries": len(merged_payload["per_scene"]),
                "sha256": out_sha,
            }
            del pv, pr, merged_payload

        pv = _read_json(p_v2 / "replay_warm.json")
        pr = _read_json(p_rest / "replay_warm.json")
        sp = {
            "v2": {
                "dir": str(v2_dir),
                "file": str((p_v2 / "replay_warm.json").resolve()),
                "sha256": sha256_file(p_v2 / "replay_warm.json"),
                "n_entries": len(pv.get("per_scene") or []),
            },
            "rest": {
                "dir": str(rest_dir),
                "file": str((p_rest / "replay_warm.json").resolve()),
                "sha256": sha256_file(p_rest / "replay_warm.json"),
                "n_entries": len(pr.get("per_scene") or []),
            },
        }
        merged_replay = merge_replay_payload(
            pv,
            pr,
            expected_scene_ids=expected_ids,
            context_dump=p_out / "replay_contexts_raw.json",
            source_provenance=sp,
            merge_time=merge_time,
        )
        out_sha = write_out(p_out / "replay_warm.json", merged_replay)
        merged_outputs["profiles"][profile]["replay_warm.json"] = {
            "n_entries": len(merged_replay["per_scene"]),
            "sha256": out_sha,
        }
        del pv, pr, merged_replay

        pv = _read_json(p_v2 / "frame_migration.json")
        pr = _read_json(p_rest / "frame_migration.json")
        sp = {
            "v2": {
                "dir": str(v2_dir),
                "file": str((p_v2 / "frame_migration.json").resolve()),
                "sha256": sha256_file(p_v2 / "frame_migration.json"),
                "n_entries": len(pv.get("contexts") or []),
            },
            "rest": {
                "dir": str(rest_dir),
                "file": str((p_rest / "frame_migration.json").resolve()),
                "sha256": sha256_file(p_rest / "frame_migration.json"),
                "n_entries": len(pr.get("contexts") or []),
            },
        }
        merged_ledger = merge_frame_ledger(
            pv,
            pr,
            expected_scene_ids=expected_ids,
            contexts_input=p_out / "warm_contexts_raw.json",
            contexts_output=p_out / "warm_contexts_frame.json",
            windows_input=p_out / "windows_raw.json",
            windows_output=p_out / "windows_frame.json",
            source_provenance=sp,
            merge_time=merge_time,
        )
        out_sha = write_out(p_out / "frame_migration.json", merged_ledger)
        md_sha = write_out(
            p_out / "frame_migration.md",
            frame_ledger_markdown(merged_ledger),
            json_format=False,
        )
        merged_outputs["profiles"][profile]["frame_migration.json"] = {
            "n_entries": len(merged_ledger["contexts"]),
            "sha256": out_sha,
        }
        merged_outputs["profiles"][profile]["frame_migration.md"] = {
            "sha256": md_sha,
        }
        merged_outputs["profiles"][profile]["n_windows_raw"] = n_windows_merged

    commands = build_recompute_commands(
        out_dir,
        data_root=v2_manifest.get("data_root") or str(DEFAULT_DATA_ROOT),
        version=v2_manifest.get("version") or DEFAULT_VERSION,
        python_executable=python_executable,
    )

    if dry_run:
        return {
            "kind": "merge_heldout_results_dry_run",
            "generated_at_utc": merge_time,
            "dry_run": True,
            "rest_ready": True,
            "out_dir": str(out_dir),
            "n_scenes": len(expected_ids),
            "n_windows_expected": expected_windows,
            "validation": {
                "v2_scenes": len(validation["v2_idx"]),
                "rest_scenes": len(validation["rest_idx"]),
                "union_scenes": len(validation["merged_idx"]),
                "disjoint": True,
                "metadata_scene_indices_checked": validation[
                    "metadata_checked"
                ],
                "scene_names_sha256": _sha256_names(
                    validation["merged_names"]
                ),
            },
            "planned_outputs": merged_outputs,
            "planned_commands": commands,
            "protected_mini_artifact_count": len(protected_before),
            "wrote_files": False,
        }

    merged_manifest = merge_manifest_payloads(
        v2_manifest,
        rest_manifest,
        all_source,
        validation,
        v2_path=v2_manifest_path,
        rest_path=rest_manifest_path,
        all_source_path=all_source_path,
        protected_snapshot=protected_before,
        merge_time=merge_time,
    )
    manifest_out_path = _guard_out_path(
        out_dir / "manifest.json", out_dir, repo_root
    )
    manifest_sha = _write_json(manifest_out_path, merged_manifest)
    merged_preflight = merge_preflight_payloads(
        v2_preflight,
        rest_preflight,
        merged_manifest=merged_manifest,
        merged_manifest_path=manifest_out_path,
        merged_manifest_sha256=manifest_sha,
        v2_path=v2_preflight_path,
        rest_path=rest_preflight_path,
        source_provenance={"v2": str(v2_dir), "rest": str(rest_dir)},
        merge_time=merge_time,
    )
    preflight_out_path = _guard_out_path(
        out_dir / "preflight.json", out_dir, repo_root
    )
    preflight_sha = _write_json(preflight_out_path, merged_preflight)

    for cmd in commands:
        for output in cmd["outputs"]:
            _guard_out_path(
                Path(output), out_dir, repo_root
            ).parent.mkdir(parents=True, exist_ok=True)
    logs_dir = _guard_out_path(
        out_dir / "logs" / ".keep", out_dir, repo_root
    ).parent
    logs_dir.mkdir(parents=True, exist_ok=True)
    command_records = []
    for cmd in commands:
        command_records.append(_run_recompute_command(cmd, logs_dir))

    checks = verify_outputs(
        out_dir,
        expected_scenes=expected_scenes,
        expected_windows=expected_windows,
        all_source_manifest=all_source_path,
        repo_root=repo_root,
        require_summary=False,
    )
    if not checks["ok"]:
        raise RuntimeError(
            "merged output verification failed: "
            + "; ".join(checks["errors"])
        )
    protected_after = hv.protected_mini_snapshot(repo_root)
    protected_unchanged = protected_after == protected_before
    if not protected_unchanged:
        raise RuntimeError("protected mini artifact snapshot changed during merge")
    checks["checks"]["protected_mini_unchanged"] = protected_unchanged

    commands_record = {
        "kind": "heldout_val_merge_commands",
        "generated_at_utc": merge_time,
        "sources": {
            "v2": {
                "dir": str(v2_dir),
                "manifest_sha256": sha256_file(v2_manifest_path),
                "commands_sha256": (
                    sha256_file(v2_dir / "commands.json")
                    if (v2_dir / "commands.json").is_file()
                    else None
                ),
            },
            "rest": {
                "dir": str(rest_dir),
                "manifest_sha256": sha256_file(rest_manifest_path),
                "commands_sha256": (
                    sha256_file(rest_dir / "commands.json")
                    if (rest_dir / "commands.json").is_file()
                    else None
                ),
            },
        },
        "recompute_commands": command_records,
    }
    commands_sha = _write_json(
        _guard_out_path(out_dir / "commands.json", out_dir, repo_root),
        commands_record,
    )

    final_summary = _build_final_summary(
        out_dir=out_dir,
        v2_dir=v2_dir,
        rest_dir=rest_dir,
        all_source_path=all_source_path,
        merge_time=merge_time,
        expected_scenes=expected_scenes,
        expected_windows=expected_windows,
        validation=validation,
        source_hashes=source_hashes,
        other_top_files=other_top_files,
        merged_files=merged_outputs,
        manifest_sha=manifest_sha,
        preflight_sha=preflight_sha,
        commands_sha=commands_sha,
        command_records=command_records,
        checks=checks,
        protected_before=protected_before,
        protected_after=protected_after,
        protected_unchanged=protected_unchanged,
    )
    summary_json_sha = _write_json(
        _guard_out_path(out_dir / "FINAL_SUMMARY.json", out_dir, repo_root),
        final_summary,
    )
    _write_text(
        _guard_out_path(out_dir / "FINAL_SUMMARY.md", out_dir, repo_root),
        _final_summary_markdown(final_summary),
    )
    final_verify = verify_outputs(
        out_dir,
        expected_scenes=expected_scenes,
        expected_windows=expected_windows,
        all_source_manifest=all_source_path,
        repo_root=repo_root,
        require_summary=True,
    )
    if not final_verify["ok"]:
        raise RuntimeError(
            "post-summary verification failed: "
            + "; ".join(final_verify["errors"])
        )
    return {
        "kind": "merge_heldout_results_complete",
        "out_dir": str(out_dir),
        "manifest_sha256": manifest_sha,
        "preflight_sha256": preflight_sha,
        "commands_sha256": commands_sha,
        "final_summary_json": str((out_dir / "FINAL_SUMMARY.json").resolve()),
        "final_summary_json_sha256": summary_json_sha,
        "final_summary_md": str((out_dir / "FINAL_SUMMARY.md").resolve()),
        "checks_ok": True,
        "n_scenes": len(validation["merged_idx"]),
        "n_windows_expected": expected_windows,
    }


def _headline_calibration(payload: dict) -> dict:
    keys = (
        "scenes",
        "data_version",
        "extrapolated",
        "warm_predictions",
        "corrector_mode",
        "agent_rank",
        "l2_mean",
        "l2_ci95",
        "gt_safe_rate",
        "pred_safe_rate",
        "pred_fixed_rate",
        "ms_planner_mean",
        "ms_checker_mean",
        "ms_corrector_mean",
        "context_dump",
    )
    return {k: payload.get(k) for k in keys if k in payload}


def _headline_replay(payload: dict) -> dict:
    keys = (
        "scenes",
        "data_version",
        "agent_rank",
        "n_tracked_total",
        "n_moving",
        "n_parked",
        "l2_mean",
        "l2_ci95",
        "gt_safe_rate_6pt",
        "gt_safe_rate_4pt",
        "pred_safe_rate",
        "pred_fixed_rate",
        "n_initial_safe",
        "n_initial_unsafe",
        "n_final_safe",
        "n_newly_fixed",
        "newly_fixed_of_unsafe",
        "n_anchor_valid_fixed",
        "anchor_valid_fixed_of_unsafe",
        "n_start_state_uncorrectable",
        "ms_planner_mean",
        "ms_checker_mean",
        "ms_corrector_mean",
        "context_dump",
    )
    return {k: payload.get(k) for k in keys if k in payload}


def _build_final_summary(
    *,
    out_dir: Path,
    v2_dir: Path,
    rest_dir: Path,
    all_source_path: Path,
    merge_time: str,
    expected_scenes: int,
    expected_windows: int,
    validation: dict,
    source_hashes: dict,
    other_top_files: dict,
    merged_files: dict,
    manifest_sha: str,
    preflight_sha: str,
    commands_sha: str,
    command_records: list,
    checks: dict,
    protected_before: dict,
    protected_after: dict,
    protected_unchanged: bool,
) -> dict:
    profiles = {}
    for profile in PROFILE_DIRS:
        pdir = out_dir / profile
        we = _read_json(pdir / "windowed_eval.json")
        gate = _read_json(pdir / "gate_a.json")
        lat = _read_json(pdir / "latency_distribution.json")
        cold = _read_json(pdir / "cold_calibration.json")
        warm = _read_json(pdir / "warm_calibration.json")
        replay = _read_json(pdir / "replay_warm.json")
        ledger = _read_json(pdir / "frame_migration.json")
        engines = {
            name: {k: v for k, v in block.items() if k != "rows"}
            for name, block in (we.get("engines") or {}).items()
        }
        agent = {
            name: {k: v for k, v in block.items() if k != "rows"}
            for name, block in (we.get("agent") or {}).items()
        }
        gate_summaries = {
            name: block.get("summary") or {}
            for name, block in (gate.get("runs") or {}).items()
        }
        profiles[profile] = {
            "n_scenes": int(warm.get("scenes", 0)),
            "n_windows": len(
                _read_json(pdir / "windows_raw.json").get("scenes") or {}
            ),
            "windowed_eval": {
                "input": we.get("input"),
                "interstep_check": we.get("interstep_check"),
                "engines": engines,
                "agent": agent,
                "paired": we.get("paired"),
            },
            "gate_a": {
                "interstep_check": gate.get("interstep_check"),
                "runs": gate_summaries,
            },
            "latency_distribution": {
                "frame_contexts": lat.get("frame_contexts"),
                "repeats": lat.get("repeats"),
                "stl_iters": lat.get("stl_iters"),
                "reference_latency_ms": lat.get("reference_latency_ms"),
                "n_rows": len(lat.get("rows") or []),
                "summaries": lat.get("summaries"),
            },
            "calibration": {
                "cold": _headline_calibration(cold),
                "warm": _headline_calibration(warm),
            },
            "replay_warm": _headline_replay(replay),
            "frame_migration_summary": ledger.get("summary_contexts"),
        }

    stl = _read_json(out_dir / "baselines" / "stl_baseline.json")
    baselines = {
        "stl_baseline": {
            "frame_contexts": stl.get("frame_contexts"),
            "interstep_check": stl.get("interstep_check"),
            "n_rows": {
                k: len(v) for k, v in (stl.get("rows") or {}).items()
            },
            "n_stl_robustness": len(stl.get("stl_robustness") or []),
            "summaries": stl.get("summaries"),
            "latency": stl.get("latency"),
            "paired": stl.get("paired"),
        }
    }

    return {
        "kind": "heldout_val_150_final_summary",
        "schema_version": 1,
        "generated_at_utc": merge_time,
        "git": hv._git_provenance(ROOT),
        "out_dir": str(out_dir.resolve()),
        "n_scenes": len(validation["merged_idx"]),
        "expected_scenes": expected_scenes,
        "n_windows_per_profile_expected": expected_windows,
        "scene_names_sha256": _sha256_names(validation["merged_names"]),
        "sources": {
            "v2": {
                "dir": str(v2_dir.resolve()),
                "manifest_path": str((v2_dir / "manifest.json").resolve()),
                "manifest_sha256": sha256_file(v2_dir / "manifest.json"),
                "preflight_sha256": sha256_file(v2_dir / "preflight.json"),
                "n_scenes": len(validation["v2_idx"]),
                "files": source_hashes["v2"],
                "other": other_top_files["v2"],
            },
            "rest": {
                "dir": str(rest_dir.resolve()),
                "manifest_path": str((rest_dir / "manifest.json").resolve()),
                "manifest_sha256": sha256_file(rest_dir / "manifest.json"),
                "preflight_sha256": sha256_file(rest_dir / "preflight.json"),
                "n_scenes": len(validation["rest_idx"]),
                "files": source_hashes["rest"],
                "other": other_top_files["rest"],
            },
            "all_source_manifest": {
                "path": str(all_source_path.resolve()),
                "sha256": sha256_file(all_source_path),
            },
            "merged": {
                "dir": str(out_dir.resolve()),
                "manifest_path": str((out_dir / "manifest.json").resolve()),
                "manifest_sha256": manifest_sha,
                "preflight_sha256": preflight_sha,
                "commands_sha256": commands_sha,
                "files": merged_files.get("files", {}),
                "profiles": merged_files.get("profiles", {}),
            },
        },
        "profiles": profiles,
        "baselines": baselines,
        "verification": {
            "ok": bool(checks.get("ok")),
            "errors": checks.get("errors", []),
            "checks": checks.get("checks", {}),
            "validation": {
                "v2_scene_count": len(validation["v2_idx"]),
                "rest_scene_count": len(validation["rest_idx"]),
                "union_scene_count": len(validation["merged_idx"]),
                "disjoint_scene_keys": True,
                "union_matches_all_source": True,
                "metadata_scene_indices_checked": validation[
                    "metadata_checked"
                ],
                "scene_names_sha256": _sha256_names(
                    validation["merged_names"]
                ),
            },
            "protected_mini_artifact_count": len(protected_before),
            "protected_mini_hashes_match": (
                protected_after == protected_before
            ),
            "protected_mini_unchanged": protected_unchanged,
            "n_windows_per_profile": {
                p: profiles[p]["n_windows"] for p in PROFILE_DIRS
            },
        },
        "recompute_commands": command_records,
        "limitations": [
            "CPU-only merge: no SparseDrive planner inference, GPU, or CARLA.",
            "cold/warm calibration and replay_warm summaries are recomputed "
            "from merged per_scene rows (bootstrap CIs with the project's "
            "deterministic bootstrap helper); they were not re-run with the "
            "planner.",
            "Merged warm_contexts_frame comes from the two component frame "
            "migrations; only windows_frame is recomputed via "
            "migrate_contexts_s37 on the merged windows_raw.",
            "Sensitivity insertion latency is recomputed via "
            "latency_distribution.py alongside primary, although only "
            "primary_risk has same-code baselines.",
            "Source latency/STL timings were measured on the original hosts; "
            "merged primary latency and same-code baselines were re-measured "
            "on the current CPU host and are not directly comparable to the "
            "component-run logs.",
        ],
    }


def _fmt(x, digits=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _final_summary_markdown(summary: dict) -> str:
    lines = [
        "# Held-out 150-scene final summary",
        "",
        f"- Generated: {summary.get('generated_at_utc')}",
        f"- Scenes: {summary.get('n_scenes')} "
        f"(expected {summary.get('expected_scenes')})",
        f"- Windows/profile expected: "
        f"{summary.get('n_windows_per_profile_expected')}",
        f"- Scene names sha256: `{summary.get('scene_names_sha256')}`",
        "",
        "## Sources",
        "",
        "| Source | Path | Manifest sha256 | Scenes |",
        "|---|---|---|---:|",
    ]
    src = summary.get("sources", {})
    for label in ("v2", "rest"):
        block = src.get(label, {})
        lines.append(
            f"| {label} | `{block.get('dir')}` | "
            f"`{block.get('manifest_sha256')}` | {block.get('n_scenes')} |"
        )
    all_src = src.get("all_source_manifest", {})
    lines.append(
        f"| all-source | `{all_src.get('path')}` | "
        f"`{all_src.get('sha256')}` | {summary.get('expected_scenes')} |"
    )
    merged = src.get("merged", {})
    lines.append(
        f"| merged | `{merged.get('dir')}` | "
        f"`{merged.get('manifest_sha256')}` | "
        f"{summary.get('n_scenes')} |"
    )
    lines += [
        "",
        f"Merged preflight sha256: `{merged.get('preflight_sha256')}`",
        "",
        "## Verification",
        "",
        f"- ok: {summary.get('verification', {}).get('ok')}",
        f"- protected mini hashes match: "
        f"{summary.get('verification', {}).get('protected_mini_hashes_match')} "
        f"({summary.get('verification', {}).get('protected_mini_artifact_count')} artifacts)",
        f"- windows per profile: "
        f"{summary.get('verification', {}).get('n_windows_per_profile')}",
        "",
    ]
    for profile in PROFILE_DIRS:
        p = summary.get("profiles", {}).get(profile, {})
        lines += [
            f"## {profile}",
            "",
            f"- scenes={p.get('n_scenes')} windows={p.get('n_windows')}",
            "",
            "### Windowed eval (heuristic)",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        h = ((p.get("windowed_eval") or {}).get("engines") or {}).get(
            "heuristic", {}
        )
        for key in (
            "n_windows",
            "n_scenes",
            "n_initial_safe",
            "n_initial_unsafe",
            "n_final_safe",
            "n_newly_fixed",
            "newly_fixed_of_unsafe",
            "anchor_valid_fixed_of_unsafe",
            "n_start_state_uncorrectable",
            "fix_rate",
            "l2_mean",
            "ms_mean",
        ):
            lines.append(f"| {key} | {_fmt(h.get(key))} |")
        lines += [
            "",
            "### Windowed eval agent-bearing (heuristic)",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        ah = ((p.get("windowed_eval") or {}).get("agent") or {}).get(
            "heuristic", {}
        )
        for key in (
            "n_windows",
            "n_scenes",
            "n_initial_safe",
            "n_initial_unsafe",
            "n_final_safe",
            "n_newly_fixed",
            "newly_fixed_of_unsafe",
            "fix_rate",
            "l2_mean",
            "ms_mean",
        ):
            lines.append(f"| {key} | {_fmt(ah.get(key))} |")
        lines += [
            "",
            "### Gate A",
            "",
            "| Run | n | initial_safe | final_safe | fixed_of_unsafe | l2_mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, block in ((p.get("gate_a") or {}).get("runs") or {}).items():
            lines.append(
                f"| {name} | {_fmt(block.get('n'))} | "
                f"{_fmt(block.get('n_initial_safe'))} | "
                f"{_fmt(block.get('n_final_safe'))} | "
                f"{_fmt(block.get('fixed_of_unsafe'))} | "
                f"{_fmt(block.get('l2_mean'))} |"
            )
        lines += [
            "",
            "### Latency distribution",
            "",
            "| Series | n | p50 | p95 | p99 | mean | max |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, block in (
            (p.get("latency_distribution") or {}).get("summaries") or {}
        ).items():
            lines.append(
                f"| {name} | {_fmt(block.get('n'))} | "
                f"{_fmt(block.get('p50'))} | {_fmt(block.get('p95'))} | "
                f"{_fmt(block.get('p99'))} | {_fmt(block.get('mean'))} | "
                f"{_fmt(block.get('max'))} |"
            )
        lines += [
            "",
            "### Calibration / replay headline",
            "",
            "| Run | n | l2_mean | pred_safe_rate | pred_fixed_rate |",
            "|---|---:|---:|---:|---:|",
        ]
        cal = p.get("calibration") or {}
        for label in ("cold", "warm"):
            b = cal.get(label, {})
            lines.append(
                f"| {label} | {_fmt(b.get('scenes'))} | "
                f"{_fmt(b.get('l2_mean'))} | "
                f"{_fmt(b.get('pred_safe_rate'))} | "
                f"{_fmt(b.get('pred_fixed_rate'))} |"
            )
        rep = p.get("replay_warm") or {}
        lines.append(
            f"| replay_warm | {_fmt(rep.get('scenes'))} | "
            f"{_fmt(rep.get('l2_mean'))} | "
            f"{_fmt(rep.get('pred_safe_rate'))} | "
            f"{_fmt(rep.get('pred_fixed_rate'))} |"
        )
        lines.append("")
    lines += [
        "## Same-code baselines (primary_risk)",
        "",
        "| Method | n | final_safe_rate | fixed_of_unsafe |",
        "|---|---:|---:|---:|",
    ]
    stl = summary.get("baselines", {}).get("stl_baseline", {})
    for method, block in (stl.get("summaries") or {}).items():
        success = block.get("success") or {}
        lines.append(
            f"| {method} | {_fmt(success.get('n'))} | "
            f"{_fmt(success.get('final_safe_rate'))} | "
            f"{_fmt(success.get('fixed_of_unsafe'))} |"
        )
    lines += ["", "## Limitations", ""]
    for item in summary.get("limitations", []):
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_src = sub.add_parser(
        "make-rest-source",
        help="write the missing-68 source manifest from all-150 minus v2",
    )
    p_src.add_argument(
        "--all-source-manifest",
        default=str(DEFAULT_ALL_SOURCE_MANIFEST),
    )
    p_src.add_argument(
        "--v2-manifest",
        default=str(DEFAULT_V2_DIR / "manifest.json"),
    )
    p_src.add_argument("--out", default=str(DEFAULT_REST_SOURCE_MANIFEST))

    p_merge = sub.add_parser(
        "merge",
        help="validate + merge v2 and rest68 into the final 150 output dir",
    )
    p_merge.add_argument("--v2-dir", default=str(DEFAULT_V2_DIR))
    p_merge.add_argument("--rest-dir", default=str(DEFAULT_REST_DIR))
    p_merge.add_argument(
        "--all-source-manifest",
        default=str(DEFAULT_ALL_SOURCE_MANIFEST),
    )
    p_merge.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_merge.add_argument(
        "--python",
        dest="python_executable",
        default=None,
        help="python executable for recompute subprocesses "
        "(default: canonical asp-safety env if present)",
    )
    p_merge.add_argument(
        "--expected-scenes",
        type=int,
        default=DEFAULT_EXPECTED_SCENES,
    )
    p_merge.add_argument(
        "--expected-windows",
        type=int,
        default=DEFAULT_EXPECTED_WINDOWS,
    )
    p_merge.add_argument("--dry-run", action="store_true")
    p_merge.add_argument(
        "--force",
        action="store_true",
        help="allow overwriting an existing non-empty out-dir",
    )

    p_verify = sub.add_parser(
        "verify", help="verify an existing merged output directory"
    )
    p_verify.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_verify.add_argument(
        "--all-source-manifest",
        default=str(DEFAULT_ALL_SOURCE_MANIFEST),
    )
    p_verify.add_argument(
        "--expected-scenes",
        type=int,
        default=DEFAULT_EXPECTED_SCENES,
    )
    p_verify.add_argument(
        "--expected-windows",
        type=int,
        default=DEFAULT_EXPECTED_WINDOWS,
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "make-rest-source":
        try:
            summary = make_rest_source(
                all_source_manifest=args.all_source_manifest,
                v2_manifest=args.v2_manifest,
                out=args.out,
            )
        except (MergeError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "merge":
        try:
            result = merge_all(
                v2_dir=args.v2_dir,
                rest_dir=args.rest_dir,
                all_source_manifest=args.all_source_manifest,
                out_dir=args.out_dir,
                expected_scenes=args.expected_scenes,
                expected_windows=args.expected_windows,
                python_executable=args.python_executable,
                dry_run=args.dry_run,
                force=args.force,
            )
        except (MergeError, FileNotFoundError, RuntimeError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "verify":
        try:
            result = verify_outputs(
                args.out_dir,
                expected_scenes=args.expected_scenes,
                expected_windows=args.expected_windows,
                all_source_manifest=args.all_source_manifest,
                require_summary=True,
            )
        except (MergeError, FileNotFoundError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    raise ValueError(f"unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
