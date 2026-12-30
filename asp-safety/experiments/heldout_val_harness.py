#!/usr/bin/env python3
"""Held-out nuScenes validation harness (Stage 3).

Subcommands:
  manifest / prepare
      Select complete official nuScenes validation scenes from
      ``experiments/nuscenes_val_manifest.json`` (cross-checked against
      ``<data_root>/<version>/scene.json``) and write a deterministic
      held-out manifest (default: ``experiments/val_holdout/manifest.json``).
  preflight
      Check metadata tables, map files, and all six camera keyframes for
      every selected scene.  Read-only by default; fails with a non-zero
      exit status and lists missing files.  Optional ``--report`` writes
      a report to an explicit path (never the manifest).
  commands
      Emit parameterized Stage-3 stage commands whose outputs live under
      ``experiments/val_holdout/`` (primary risk-ranked, insertion
      sensitivity, and same-code baseline stages).
  run
      Execute the emitted stage commands sequentially (``--dry-run``
      prints them only).  Protected frozen mini artifacts are hashed
      before/after and any change is a hard failure.

All relative paths are resolved against the repository root (the parent
of ``experiments/``), so commands work regardless of current directory.
No work is done on frozen mini outputs: output paths are rejected by a
path guard if they collide with protected mini artifacts.

Usage (from asp-safety/):
    python experiments/heldout_val_harness.py manifest --data-root /data/nuscenes \\
        --version v1.0-trainval --out experiments/val_holdout/manifest.json
    python experiments/heldout_val_harness.py preflight \\
        --manifest experiments/val_holdout/manifest.json
    python experiments/heldout_val_harness.py commands \\
        --manifest experiments/val_holdout/manifest.json
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"
DEFAULT_DATA_ROOT = Path("/data/nuscenes")
DEFAULT_VERSION = "v1.0-trainval"
DEFAULT_SOURCE_MANIFEST = EXPERIMENTS / "nuscenes_val_manifest.json"
DEFAULT_OUT_DIR = EXPERIMENTS / "val_holdout"
DEFAULT_MANIFEST = DEFAULT_OUT_DIR / "manifest.json"

CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
METADATA_TABLES = [
    "attribute",
    "calibrated_sensor",
    "category",
    "ego_pose",
    "instance",
    "log",
    "map",
    "sample",
    "sample_annotation",
    "sample_data",
    "scene",
    "sensor",
    "visibility",
]
MAP_NAMES = [
    "boston-seaport",
    "singapore-hollandvillage",
    "singapore-onenorth",
    "singapore-queenstown",
]
DEFAULT_ROOT_MASK_PNGS = [
    "36092f0b03a857c6a3403e25b4b7aab3.png",
    "37819e65e09e5547b8a3ceaefba56bb2.png",
    "53992ee3023e5494b90c316c183be829.png",
    "93406b464a165eaba6d9de76ca09f5da.png",
]
REQUIRED_MAP_FILES = (
    [f"maps/basemap/{name}.png" for name in MAP_NAMES]
    + [f"maps/expansion/{name}.json" for name in MAP_NAMES]
    + ["maps/prediction/prediction_scenes.json"]
    + [f"maps/{png}" for png in DEFAULT_ROOT_MASK_PNGS]
)
AGENT_RANK_CHOICES = ("insertion", "risk")
DEFAULT_WINDOW_STRIDE = 16
DEFAULT_WINDOW_MAX_PER_SCENE = 2
WINDOW_POLICY_RATIONALE = (
    "anchor 4 then next >=16 keyframes later > 5-frame history so windows "
    "don't overlap"
)

# Frozen mini artifact filename patterns.  These are never output targets.
PROTECTED_MINI_BASENAME_GLOBS = (
    "warm_contexts_s34*.json",
    "warm_windows_s36*.json",
    "warm_multimodal_s35.json",
    "gate_a_s37.*",
    "frame_migration_s37.*",
    "replay_warm_windowed_s37.*",
    "windowed_eval_s36.*",
    "windowed_eval_s37.*",
    "stl_baseline_s38.*",
    "latency_distribution_s38.*",
    "midsize_*_s38.*",
    "calibration_*.json",
    "early_gate_calibration_s34.*",
    "carla_*.json",
    "carla_*_s34.md",
    "carla_paired_s38.*",
    "commonroad_*_s38.*",
)


class ProtectedPathError(ValueError):
    """Raised when an output path collides with a frozen mini artifact."""


def resolve_path(path, base: Path = ROOT) -> Path:
    """Resolve a CLI path, treating relative paths as repository-relative."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (Path(base) / p).resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_provenance(repo_root: Path = ROOT) -> dict:
    sha = None
    branch = None
    dirty = False
    status_sha = None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True
        ).strip()
    except Exception:
        sha = None
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root),
            text=True,
        ).strip()
    except Exception:
        branch = None
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            text=True,
        )
        dirty = bool(status.strip())
        status_sha = _sha256_text(status)
    except Exception:
        status = ""
        dirty = False
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
        "git_status_sha256": status_sha,
    }


def _protected_candidates(repo_root: Path = ROOT) -> list[Path]:
    """Return existing frozen mini artifacts under repo_root/experiments."""
    exp = Path(repo_root) / "experiments"
    if not exp.is_dir():
        return []
    found: set[Path] = set()
    for path in exp.glob("warm_*"):
        if path.is_file():
            found.add(path)
    for pattern in PROTECTED_MINI_BASENAME_GLOBS:
        for path in exp.glob(pattern):
            if path.is_file():
                found.add(path)
    archived = exp / "archived_results"
    if archived.is_dir():
        for path in archived.rglob("*"):
            if path.is_file():
                found.add(path)
    return sorted(found)


def protected_mini_snapshot(repo_root: Path = ROOT) -> dict[str, str]:
    """Hash all protected frozen mini artifacts for provenance/guard."""
    root = Path(repo_root).resolve()
    snapshot: dict[str, str] = {}
    for path in _protected_candidates(root):
        try:
            rel = path.resolve().relative_to(root).as_posix()
        except ValueError:
            rel = str(path)
        snapshot[rel] = _sha256_file(path)
    return dict(sorted(snapshot.items()))


def guard_output_path(path, repo_root: Path = ROOT) -> Path:
    """Reject output paths that could overwrite frozen mini artifacts."""
    root = Path(repo_root).resolve()
    resolved = resolve_path(path, root)
    exp = (root / "experiments").resolve()
    try:
        rel = resolved.relative_to(exp)
    except ValueError:
        rel = None
    if rel is not None:
        if rel.parts and rel.parts[0] == "archived_results":
            raise ProtectedPathError(
                f"refusing to write protected archived artifact: {resolved}"
            )
        if len(rel.parts) == 1 and rel.parts[0].startswith("warm_"):
            raise ProtectedPathError(
                f"refusing to write protected mini artifact: {resolved}"
            )
    name = resolved.name
    for pattern in PROTECTED_MINI_BASENAME_GLOBS:
        if fnmatch.fnmatch(name, pattern):
            raise ProtectedPathError(
                f"refusing to write protected mini artifact ({pattern}): {resolved}"
            )
    protected = {p.resolve() for p in _protected_candidates(root)}
    if resolved in protected:
        raise ProtectedPathError(
            f"refusing to write protected mini artifact: {resolved}"
        )
    return resolved


def _write_text_guarded(path, text: str, repo_root: Path = ROOT) -> Path:
    resolved = guard_output_path(path, repo_root)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(text, encoding="utf-8")
    return resolved


def _load_json(path, repo_root: Path = ROOT) -> dict:
    return json.loads(resolve_path(path, repo_root).read_text(encoding="utf-8"))


def load_metadata_scenes(metadata_dir: Path) -> list[dict]:
    path = Path(metadata_dir) / "scene.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing nuScenes scene metadata: {path}")
    scenes = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scenes, list):
        raise ValueError(f"scene.json must contain a list: {path}")
    return scenes


def _source_complete_entries(source: dict) -> tuple[list[dict], dict]:
    """Extract complete scene entries/name dict from a source manifest."""
    source_by_name: dict[str, dict] = {}
    if isinstance(source.get("scenes"), list):
        entries = []
        for entry in source["scenes"]:
            if not isinstance(entry, dict):
                raise ValueError("source manifest scenes must be objects")
            if entry.get("complete", True) is False:
                continue
            name = entry.get("scene_name") or entry.get("name")
            if name:
                entries.append({"scene_name": name, **entry})
                source_by_name[name] = entry
        if entries:
            return entries, source_by_name
    official = source.get("official_val")
    container = official if isinstance(official, dict) else source
    if isinstance(official, list) and official:
        if all(isinstance(x, str) for x in official):
            entries = [{"scene_name": name} for name in official]
            return entries, source_by_name
        container = {"complete_scenes": official}
    if not isinstance(container, dict):
        raise ValueError(
            "source manifest missing official_val complete scene selection"
        )
    complete_scenes = container.get("complete_scenes")
    if isinstance(complete_scenes, list) and complete_scenes:
        entries = []
        for entry in complete_scenes:
            if not isinstance(entry, dict):
                continue
            if entry.get("complete", True) is False:
                continue
            name = entry.get("scene_name") or entry.get("name")
            if not name:
                continue
            entries.append(entry)
            source_by_name[name] = entry
        if entries:
            return entries, source_by_name
    complete_names = container.get("complete_scene_names")
    if isinstance(complete_names, list) and complete_names:
        entries = [{"scene_name": name} for name in complete_names]
        return entries, source_by_name
    raise ValueError(
        "source manifest has no complete official val scenes "
        "(expected official_val.complete_scenes or complete_scene_names)"
    )


def build_window_policy(
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    window_max_per_scene: int = DEFAULT_WINDOW_MAX_PER_SCENE,
) -> dict:
    """Validate and describe the predeclared non-overlapping window policy."""
    try:
        stride = int(window_stride)
        max_windows = int(window_max_per_scene)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "window_stride and window_max_per_scene must be integers"
        ) from exc
    if stride < 1:
        raise ValueError("window_stride must be >= 1")
    if max_windows < 1:
        raise ValueError("window_max_per_scene must be >= 1")
    return {
        "sample_stride": stride,
        "max_windows_per_scene": max_windows,
        "rationale": WINDOW_POLICY_RATIONALE,
    }


def _official_val_count(source: dict, complete_count: int) -> int:
    for container in (source.get("official_val"), source):
        if isinstance(container, dict):
            total = container.get("total_val_scenes")
            if isinstance(total, int) and total > 0:
                return total
    try:
        from nuscenes.utils.splits import val as val_names

        return len(val_names)
    except Exception:
        return complete_count


def build_heldout_manifest(
    data_root,
    version: str = DEFAULT_VERSION,
    source_manifest=DEFAULT_SOURCE_MANIFEST,
    max_scenes: int | None = None,
    agent_rank: str = "risk",
    repo_root: Path = ROOT,
    window_stride: int = DEFAULT_WINDOW_STRIDE,
    window_max_per_scene: int = DEFAULT_WINDOW_MAX_PER_SCENE,
) -> dict:
    """Build deterministic held-out manifest from metadata + source manifest."""
    if agent_rank not in AGENT_RANK_CHOICES:
        raise ValueError(
            f"Invalid agent_rank: {agent_rank!r}. "
            f"Must be one of {AGENT_RANK_CHOICES}"
        )
    if max_scenes is not None and int(max_scenes) < 1:
        raise ValueError("max_scenes must be >= 1 when provided")
    window_policy = build_window_policy(window_stride, window_max_per_scene)
    data_root_path = resolve_path(data_root, repo_root)
    source_path = resolve_path(source_manifest, repo_root)
    if not source_path.is_file():
        raise FileNotFoundError(f"source manifest not found: {source_path}")
    source = json.loads(source_path.read_text(encoding="utf-8"))
    metadata_dir = data_root_path / str(version)
    metadata_scenes = load_metadata_scenes(metadata_dir)
    name_to_meta = {}
    for idx, scene in enumerate(metadata_scenes):
        name = scene.get("name")
        if name:
            name_to_meta[name] = (idx, scene)

    entries, source_by_name = _source_complete_entries(source)
    seen_names: set[str] = set()
    selected: list[dict] = []
    missing_metadata: list[str] = []
    for entry in entries:
        name = entry.get("scene_name") or entry.get("name")
        if not name or name in seen_names:
            continue
        seen_names.add(name)
        if name not in name_to_meta:
            missing_metadata.append(name)
            continue
        idx, meta = name_to_meta[name]
        src = source_by_name.get(name, {})
        nbr_samples = int(
            meta.get("nbr_samples", src.get("nbr_samples", 0)) or 0
        )
        selected.append(
            {
                "scene_idx": int(idx),
                "scene_name": name,
                "name": name,
                "scene_token": meta.get("token"),
                "token": meta.get("token"),
                "nbr_samples": nbr_samples,
                "scene_description": meta.get("description", ""),
                "log_token": meta.get("log_token"),
                "first_sample_token": meta.get("first_sample_token"),
                "last_sample_token": meta.get("last_sample_token"),
                "complete": True,
                "expected_camera_images": nbr_samples * len(CAMERAS),
                "valid_on_disk": src.get("valid_on_disk"),
                "parts_with_members": list(src.get("parts_with_members", [])),
            }
        )
    if missing_metadata:
        raise ValueError(
            "complete scenes missing from metadata scene.json: "
            + ", ".join(sorted(missing_metadata))
        )
    selected.sort(key=lambda e: (e["scene_idx"], e["scene_name"]))
    total_complete = len(selected)
    if max_scenes is not None:
        selected = selected[: int(max_scenes)]
    if not selected:
        raise ValueError("no complete official val scenes selected")
    protected = protected_mini_snapshot(repo_root)
    git = _git_provenance(repo_root)
    manifest = {
        "kind": "heldout_val_manifest",
        "schema_version": 1,
        "generated_at_utc": _now_utc(),
        "git_sha": git["git_sha"],
        "git_dirty": git["git_dirty"],
        "git_branch": git["git_branch"],
        "git_status_sha256": git["git_status_sha256"],
        "data_root": str(data_root_path),
        "version": str(version),
        "split": "val",
        "split_source": (
            source.get("official_val", {}).get("split_source")
            if isinstance(source.get("official_val"), dict)
            else "nuscenes.utils.splits.val"
        ),
        "source_manifest": {
            "path": str(source_path),
            "sha256": _sha256_file(source_path),
        },
        "official_val_count": _official_val_count(source, total_complete),
        "complete_scene_count_available": total_complete,
        "selected_scene_count": len(selected),
        "max_scenes": None if max_scenes is None else int(max_scenes),
        "agent_rank": agent_rank,
        "window_policy": window_policy,
        "selection_order": "scene_idx_ascending",
        "scenes": selected,
        "protected_mini_artifacts": protected,
        "protected_mini_artifact_count": len(protected),
    }
    return manifest


def write_manifest(
    manifest: dict, out_path=DEFAULT_MANIFEST, repo_root: Path = ROOT
) -> Path:
    return _write_text_guarded(
        out_path,
        json.dumps(manifest, indent=2, sort_keys=False) + "\n",
        repo_root,
    )


def expected_camera_files_for_scenes(
    metadata_dir: Path, scenes: list[dict]
) -> tuple[list[tuple[dict, list[str]]], dict[str, dict[str, str]], list[dict]]:
    """Resolve expected keyframe camera filenames for selected scenes."""
    metadata_dir = Path(metadata_dir)
    sample_path = metadata_dir / "sample.json"
    sample_data_path = metadata_dir / "sample_data.json"
    if not sample_path.is_file():
        raise FileNotFoundError(f"missing metadata table: {sample_path}")
    if not sample_data_path.is_file():
        raise FileNotFoundError(f"missing metadata table: {sample_data_path}")
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    sample_by_token = {
        row["token"]: row
        for row in samples
        if isinstance(row, dict) and "token" in row
    }
    scene_tokens: list[tuple[dict, list[str]]] = []
    scene_errors: list[dict] = []
    selected_tokens: set[str] = set()
    for scene in scenes:
        name = scene.get("scene_name") or scene.get("name")
        first = scene.get("first_sample_token")
        tokens: list[str] = []
        if not first:
            scene_errors.append(
                {
                    "scene_name": name,
                    "error": "missing_first_sample_token",
                }
            )
            scene_tokens.append((scene, tokens))
            continue
        cur = first
        seen: set[str] = set()
        while cur:
            if cur in seen:
                scene_errors.append(
                    {"scene_name": name, "error": "sample_chain_cycle"}
                )
                break
            seen.add(cur)
            row = sample_by_token.get(cur)
            if row is None:
                scene_errors.append(
                    {
                        "scene_name": name,
                        "error": "sample_token_missing_from_sample_json",
                        "sample_token": cur,
                    }
                )
                break
            tokens.append(cur)
            cur = row.get("next") or ""
        expected_nbr = int(scene.get("nbr_samples", 0) or 0)
        if expected_nbr and len(tokens) != expected_nbr:
            scene_errors.append(
                {
                    "scene_name": name,
                    "error": "sample_chain_length_mismatch",
                    "expected_nbr_samples": expected_nbr,
                    "chain_length": len(tokens),
                }
            )
        selected_tokens.update(tokens)
        scene_tokens.append((scene, tokens))

    sample_data = json.loads(sample_data_path.read_text(encoding="utf-8"))
    camera_by_sample: dict[str, dict[str, str]] = {}
    for row in sample_data:
        if not isinstance(row, dict):
            continue
        token = row.get("sample_token")
        if token not in selected_tokens:
            continue
        if row.get("is_key_frame") is False:
            continue
        filename = str(row.get("filename", ""))
        parts = filename.split("/")
        if (
            len(parts) >= 3
            and parts[0] == "samples"
            and parts[1] in CAMERAS
        ):
            camera_by_sample.setdefault(token, {}).setdefault(
                parts[1], filename
            )
    return scene_tokens, camera_by_sample, scene_errors


def run_preflight(
    manifest_path=DEFAULT_MANIFEST,
    data_root=None,
    version=None,
    report_path=None,
    repo_root: Path = ROOT,
) -> dict:
    """Validate metadata, maps, and all six camera files for selected scenes."""
    root = Path(repo_root).resolve()
    manifest_abs = resolve_path(manifest_path, root)
    if not manifest_abs.is_file():
        raise FileNotFoundError(f"held-out manifest not found: {manifest_abs}")
    manifest = json.loads(manifest_abs.read_text(encoding="utf-8"))
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("held-out manifest must contain a scenes list")
    chosen_root = (
        resolve_path(data_root, root)
        if data_root is not None
        else resolve_path(manifest.get("data_root", DEFAULT_DATA_ROOT), root)
    )
    chosen_version = str(version or manifest.get("version") or DEFAULT_VERSION)
    metadata_dir = chosen_root / chosen_version
    scene_names = [
        entry.get("scene_name") or entry.get("name") for entry in scenes
    ]

    missing_metadata_files: list[str] = []
    for table in METADATA_TABLES:
        path = metadata_dir / f"{table}.json"
        if not path.is_file() or path.stat().st_size == 0:
            missing_metadata_files.append(str(path))

    missing_map_files: list[str] = []
    for rel in REQUIRED_MAP_FILES:
        path = chosen_root / rel
        if not path.is_file() or path.stat().st_size == 0:
            missing_map_files.append(rel)

    scene_errors: list[dict] = []
    resolved_scenes = [dict(entry) for entry in scenes]
    scene_json = metadata_dir / "scene.json"
    if scene_json.is_file():
        try:
            metadata_scenes = json.loads(
                scene_json.read_text(encoding="utf-8")
            )
            if not isinstance(metadata_scenes, list):
                raise ValueError("scene.json is not a list")
            by_name = {
                row.get("name"): (idx, row)
                for idx, row in enumerate(metadata_scenes)
                if isinstance(row, dict)
            }
            for entry, resolved in zip(scenes, resolved_scenes):
                name = entry.get("scene_name") or entry.get("name")
                if name not in by_name:
                    scene_errors.append(
                        {
                            "scene_name": name,
                            "error": "scene_missing_from_metadata",
                        }
                    )
                    continue
                idx, row = by_name[name]
                if "scene_idx" in entry and int(entry["scene_idx"]) != idx:
                    scene_errors.append(
                        {
                            "scene_name": name,
                            "error": "scene_idx_mismatch",
                            "manifest_scene_idx": int(entry["scene_idx"]),
                            "metadata_scene_idx": idx,
                        }
                    )
                token = entry.get("token") or entry.get("scene_token")
                if token and row.get("token") and token != row.get("token"):
                    scene_errors.append(
                        {
                            "scene_name": name,
                            "error": "scene_token_mismatch",
                            "manifest_token": token,
                            "metadata_token": row.get("token"),
                        }
                    )
                resolved.setdefault("scene_name", name)
                resolved.setdefault("scene_idx", idx)
                if not resolved.get("first_sample_token"):
                    resolved["first_sample_token"] = row.get(
                        "first_sample_token"
                    )
                if not resolved.get("nbr_samples"):
                    resolved["nbr_samples"] = row.get("nbr_samples", 0)
        except Exception as exc:
            scene_errors.append({"error": f"scene_json_load_failed: {exc}"})

    missing_camera_files: list[dict] = []
    missing_files: list[str] = []
    missing_files.extend(missing_metadata_files)
    missing_files.extend(missing_map_files)
    n_samples_checked = 0
    n_camera_expected = 0
    if not missing_metadata_files:
        try:
            scene_tokens, camera_by_sample, chain_errors = (
                expected_camera_files_for_scenes(
                    metadata_dir, resolved_scenes
                )
            )
            scene_errors.extend(chain_errors)
            for entry, tokens in scene_tokens:
                name = entry.get("scene_name") or entry.get("name")
                for sample_token in tokens:
                    n_samples_checked += 1
                    cam_map = camera_by_sample.get(sample_token, {})
                    for cam in CAMERAS:
                        n_camera_expected += 1
                        filename = cam_map.get(cam)
                        if not filename:
                            detail = {
                                "scene_name": name,
                                "scene_idx": entry.get("scene_idx"),
                                "sample_token": sample_token,
                                "camera": cam,
                                "path": None,
                                "reason": "camera_missing_from_sample_data_metadata",
                            }
                            missing_camera_files.append(detail)
                            missing_files.append(
                                f"samples/{cam}/<missing:{sample_token}>"
                            )
                            continue
                        path = chosen_root / filename
                        if not path.is_file() or path.stat().st_size == 0:
                            detail = {
                                "scene_name": name,
                                "scene_idx": entry.get("scene_idx"),
                                "sample_token": sample_token,
                                "camera": cam,
                                "path": filename,
                                "reason": "missing_or_empty_camera_file",
                            }
                            missing_camera_files.append(detail)
                            missing_files.append(filename)
        except Exception as exc:
            scene_errors.append(
                {"error": f"camera_metadata_resolve_failed: {exc}"}
            )

    incomplete_scenes = sorted(
        {
            item.get("scene_name")
            for item in missing_camera_files
            if item.get("scene_name")
        }
        | {
            item.get("scene_name")
            for item in scene_errors
            if item.get("scene_name")
        }
    )
    ok = not (
        missing_metadata_files
        or missing_map_files
        or missing_camera_files
        or scene_errors
    )
    report = {
        "kind": "heldout_val_preflight",
        "ok": bool(ok),
        "checked_at_utc": _now_utc(),
        "data_root": str(chosen_root),
        "version": chosen_version,
        "manifest": {
            "path": str(manifest_abs),
            "sha256": _sha256_file(manifest_abs),
        },
        "n_scenes": len(scenes),
        "scene_names": scene_names,
        "metadata_dir": str(metadata_dir),
        "metadata_ok": not missing_metadata_files and not scene_errors,
        "missing_metadata_files": missing_metadata_files,
        "maps_ok": not missing_map_files,
        "missing_map_files": missing_map_files,
        "scenes_ok": not missing_camera_files and not scene_errors,
        "scene_errors": scene_errors,
        "n_samples_checked": n_samples_checked,
        "n_camera_files_expected": n_camera_expected,
        "n_camera_files_missing": len(missing_camera_files),
        "missing_camera_files": missing_camera_files,
        "missing_files": sorted(set(missing_files)),
        "incomplete_scenes": incomplete_scenes,
    }
    if report_path is not None:
        report_abs = resolve_path(report_path, root)
        if report_abs == manifest_abs:
            raise ProtectedPathError(
                "preflight report path must not overwrite the held-out manifest"
            )
        _write_text_guarded(
            report_abs,
            json.dumps(report, indent=2) + "\n",
            root,
        )
    return report


def _load_manifest_scene_indices(
    manifest_path, repo_root: Path = ROOT
) -> list[int]:
    manifest = _load_json(manifest_path, repo_root)
    scenes = manifest.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("manifest has no scenes")
    indices: set[int] = set()
    for entry in scenes:
        if isinstance(entry, int):
            indices.add(int(entry))
        elif isinstance(entry, dict):
            idx = entry.get("scene_idx", entry.get("index"))
            if idx is None:
                raise ValueError(
                    "manifest scene entry missing scene_idx: "
                    f"{entry.get('scene_name') or entry.get('name')}"
                )
            indices.add(int(idx))
        else:
            raise ValueError(f"invalid manifest scene entry: {entry!r}")
    if not indices:
        raise ValueError("manifest selected no scenes")
    return sorted(indices)


def _shell_join(argv: list[str]) -> str:
    return " ".join(shlex.quote(str(a)) for a in argv)


def build_stage_commands(
    manifest_path=DEFAULT_MANIFEST,
    out_dir=DEFAULT_OUT_DIR,
    python_executable: str | None = None,
    groups: list[str] | None = None,
    repo_root: Path = ROOT,
    window_stride: int | None = None,
    window_max_per_scene: int | None = None,
) -> dict:
    """Build guarded parameterized Stage-3 held-out command list."""
    root = Path(repo_root).resolve()
    manifest_abs = resolve_path(manifest_path, root)
    manifest = _load_json(manifest_abs, root)
    scene_indices = _load_manifest_scene_indices(manifest_abs, root)
    manifest_policy = manifest.get("window_policy")
    if not isinstance(manifest_policy, dict):
        manifest_policy = {}
    if window_stride is None:
        window_stride = manifest_policy.get(
            "sample_stride", DEFAULT_WINDOW_STRIDE
        )
    if window_max_per_scene is None:
        window_max_per_scene = manifest_policy.get(
            "max_windows_per_scene", DEFAULT_WINDOW_MAX_PER_SCENE
        )
    window_policy = build_window_policy(window_stride, window_max_per_scene)
    scene_arg = ",".join(str(i) for i in scene_indices)
    data_root = str(manifest.get("data_root") or DEFAULT_DATA_ROOT)
    version = str(manifest.get("version") or DEFAULT_VERSION)
    out_root = resolve_path(out_dir, root)
    python = python_executable or sys.executable
    all_groups = ["primary", "insertion", "baseline"]
    if groups is None:
        selected_groups = all_groups
    else:
        selected_groups = [g for g in groups if g]
        unknown = [g for g in selected_groups if g not in all_groups]
        if unknown:
            raise ValueError(
                f"unknown group(s): {unknown}; choices are {all_groups}"
            )
        if not selected_groups:
            raise ValueError("at least one group is required")

    commands: list[dict] = []

    def add_command(
        group: str,
        name: str,
        script: str,
        args: list,
        outputs: list[Path],
        agent_rank: str | None = None,
    ) -> None:
        guarded_outputs = [str(guard_output_path(o, root)) for o in outputs]
        argv = [
            str(python),
            str((root / "experiments" / script).resolve()),
            *[str(a) for a in args],
        ]
        commands.append(
            {
                "group": group,
                "name": name,
                "agent_rank": agent_rank,
                "argv": argv,
                "command": _shell_join(argv),
                "outputs": guarded_outputs,
            }
        )

    preflight_report = out_root / "preflight.json"
    add_command(
        "preflight",
        "preflight",
        "heldout_val_harness.py",
        [
            "preflight",
            "--manifest",
            manifest_abs,
            "--data-root",
            data_root,
            "--version",
            version,
            "--report",
            preflight_report,
        ],
        [preflight_report],
    )

    profiles = [
        ("primary", "primary_risk", "risk"),
        ("insertion", "sensitivity_insertion", "insertion"),
    ]
    profile_dirs: dict[str, Path] = {}
    for group, dirname, agent_rank in profiles:
        profile_dir = out_root / dirname
        profile_dirs[group] = profile_dir
        if group not in selected_groups:
            continue
        cold_cal = profile_dir / "cold_calibration.json"
        cold_ctx = profile_dir / "cold_contexts_raw.json"
        warm_cal = profile_dir / "warm_calibration.json"
        warm_ctx = profile_dir / "warm_contexts_raw.json"
        warm_ctx_frame = profile_dir / "warm_contexts_frame.json"
        frame_ledger = profile_dir / "frame_migration.json"
        frame_md = profile_dir / "frame_migration.md"
        gate_out = profile_dir / "gate_a.json"
        gate_md = profile_dir / "gate_a.md"
        replay_out = profile_dir / "replay_warm.json"
        replay_ctx = profile_dir / "replay_contexts_raw.json"
        windows_raw = profile_dir / "windows_raw.json"
        windows_frame = profile_dir / "windows_frame.json"
        windows_ledger = profile_dir / "windows_frame_migration.json"
        windows_md = profile_dir / "windows_frame_migration.md"
        windowed_eval = profile_dir / "windowed_eval.json"
        windowed_eval_md = profile_dir / "windowed_eval.md"
        latency_out = profile_dir / "latency_distribution.json"
        latency_md = profile_dir / "latency_distribution.md"

        add_command(
            group,
            f"{group}_cold_calibration",
            "run_calibration.py",
            [
                "--data-root",
                data_root,
                "--version",
                version,
                "--scenes",
                scene_arg,
                "--cold",
                "--agent-rank",
                agent_rank,
                "--max-agents",
                "20",
                "--out",
                cold_cal,
                "--dump-contexts",
                cold_ctx,
            ],
            [cold_cal, cold_ctx],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_warm_calibration",
            "run_calibration.py",
            [
                "--data-root",
                data_root,
                "--version",
                version,
                "--scenes",
                scene_arg,
                "--agent-rank",
                agent_rank,
                "--max-agents",
                "20",
                "--out",
                warm_cal,
                "--dump-contexts",
                warm_ctx,
            ],
            [warm_cal, warm_ctx],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_migrate_warm_contexts",
            "migrate_contexts_s37.py",
            [
                "--data-dir",
                data_root,
                "--version",
                version,
                "--contexts",
                warm_ctx,
                "--out-contexts",
                warm_ctx_frame,
                "--out-ledger",
                frame_ledger,
                "--out-md",
                frame_md,
                "--skip-windows",
            ],
            [warm_ctx_frame, frame_ledger, frame_md],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_gate_a",
            "gate_a_s37.py",
            [
                "--raw",
                warm_ctx,
                "--frame",
                warm_ctx_frame,
                "--out",
                gate_out,
                "--md",
                gate_md,
                "--interstep",
            ],
            [gate_out, gate_md],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_replay_warm",
            "replay_eval.py",
            [
                "--data-root",
                data_root,
                "--version",
                version,
                "--scenes",
                scene_arg,
                "--agent-rank",
                agent_rank,
                "--max-agents",
                "20",
                "--interstep",
                "--out",
                replay_out,
                "--dump-contexts",
                replay_ctx,
            ],
            [replay_out, replay_ctx],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_extract_windows",
            "extract_windows_s36.py",
            [
                "--data-root",
                data_root,
                "--version",
                version,
                "--manifest",
                manifest_abs,
                "--stride",
                str(window_policy["sample_stride"]),
                "--max-windows-per-scene",
                str(window_policy["max_windows_per_scene"]),
                "--agent-rank",
                agent_rank,
                "--max-agents",
                "20",
                "--out",
                windows_raw,
            ],
            [windows_raw],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_migrate_windows",
            "migrate_contexts_s37.py",
            [
                "--data-dir",
                data_root,
                "--version",
                version,
                "--windows",
                windows_raw,
                "--out-windows",
                windows_frame,
                "--out-ledger",
                windows_ledger,
                "--out-md",
                windows_md,
                "--skip-contexts",
            ],
            [windows_frame, windows_ledger, windows_md],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_windowed_eval",
            "windowed_eval_s37.py",
            [
                "--in",
                windows_frame,
                "--out",
                windowed_eval,
                "--md",
                windowed_eval_md,
            ],
            [windowed_eval, windowed_eval_md],
            agent_rank,
        )
        add_command(
            group,
            f"{group}_latency_distribution",
            "latency_distribution.py",
            [
                "--frame",
                warm_ctx_frame,
                "--out",
                latency_out,
                "--md",
                latency_md,
            ],
            [latency_out, latency_md],
            agent_rank,
        )

    if "baseline" in selected_groups:
        baseline_dir = out_root / "baselines"
        primary_frame = profile_dirs["primary"] / "warm_contexts_frame.json"
        stl_out = baseline_dir / "stl_baseline.json"
        stl_md = baseline_dir / "stl_baseline.md"
        add_command(
            "baseline",
            "same_code_stl_smt_micp_baseline",
            "stl_baseline.py",
            [
                "--frame",
                primary_frame,
                "--out",
                stl_out,
                "--md",
                stl_md,
            ],
            [stl_out, stl_md],
        )

    return {
        "kind": "heldout_val_stage3_commands",
        "generated_at_utc": _now_utc(),
        "manifest": {
            "path": str(manifest_abs),
            "sha256": _sha256_file(manifest_abs),
        },
        "data_root": data_root,
        "version": version,
        "scene_count": len(scene_indices),
        "scene_indices": scene_indices,
        "groups": selected_groups,
        "window_policy": window_policy,
        "commands": commands,
    }


def execute_commands(
    stage_payload: dict,
    dry_run: bool = False,
    repo_root: Path = ROOT,
) -> dict:
    """Execute stage commands after dry-run/guard checks; verify mini hashes."""
    root = Path(repo_root).resolve()
    commands = stage_payload.get("commands", [])
    if dry_run:
        return {
            "kind": "heldout_val_run",
            "dry_run": True,
            "n_commands": len(commands),
            "commands": commands,
        }
    before = protected_mini_snapshot(root)
    results = []
    try:
        for entry in commands:
            for out in entry.get("outputs", []):
                guarded = guard_output_path(out, root)
                guarded.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(entry["argv"])
            results.append(
                {
                    "name": entry.get("name"),
                    "group": entry.get("group"),
                    "returncode": proc.returncode,
                }
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"stage command failed ({proc.returncode}): "
                    f"{entry.get('name')}"
                )
    finally:
        after = protected_mini_snapshot(root)
        if before != after:
            changed = sorted(set(before) | set(after))
            diff = [p for p in changed if before.get(p) != after.get(p)]
            raise RuntimeError(
                "protected mini artifacts changed during held-out run: "
                + ", ".join(diff)
            )
    return {
        "kind": "heldout_val_run",
        "dry_run": False,
        "generated_at_utc": _now_utc(),
        "manifest": stage_payload.get("manifest"),
        "n_commands": len(commands),
        "results": results,
        "protected_mini_artifacts_before": before,
        "protected_mini_artifacts_after": after,
        "protected_mini_unchanged": before == after,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    mp = sub.add_parser(
        "manifest",
        aliases=["prepare"],
        help="build deterministic held-out manifest",
    )
    mp.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    mp.add_argument("--version", default=DEFAULT_VERSION)
    mp.add_argument("--source-manifest", default=str(DEFAULT_SOURCE_MANIFEST))
    mp.add_argument("--out", default=str(DEFAULT_MANIFEST))
    mp.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="diagnostic/smoke prefix cap only; default selects all complete scenes",
    )
    mp.add_argument(
        "--agent-rank",
        default="risk",
        choices=list(AGENT_RANK_CHOICES),
        help="agent ranking recorded for primary held-out plan (default risk)",
    )
    mp.add_argument(
        "--window-stride",
        type=int,
        default=DEFAULT_WINDOW_STRIDE,
        help=(
            "keyframe stride between evaluation window anchors "
            f"(default {DEFAULT_WINDOW_STRIDE})"
        ),
    )
    mp.add_argument(
        "--window-max-per-scene",
        type=int,
        default=DEFAULT_WINDOW_MAX_PER_SCENE,
        help=(
            "maximum evaluation windows per scene "
            f"(default {DEFAULT_WINDOW_MAX_PER_SCENE})"
        ),
    )

    pp = sub.add_parser(
        "preflight", help="validate metadata, maps, and six camera keyframes"
    )
    pp.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    pp.add_argument("--data-root", default=None)
    pp.add_argument("--version", default=None)
    pp.add_argument(
        "--report",
        default=None,
        help="optional explicit preflight report output path",
    )

    cp = sub.add_parser(
        "commands", help="emit parameterized Stage-3 held-out commands"
    )
    cp.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    cp.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    cp.add_argument("--python", dest="python_executable", default=None)
    cp.add_argument(
        "--groups",
        default="primary,insertion,baseline",
        help="comma-separated subset of primary,insertion,baseline",
    )
    cp.add_argument(
        "--window-stride",
        type=int,
        default=DEFAULT_WINDOW_STRIDE,
        help=(
            "keyframe stride between evaluation window anchors "
            f"(default {DEFAULT_WINDOW_STRIDE})"
        ),
    )
    cp.add_argument(
        "--window-max-per-scene",
        type=int,
        default=DEFAULT_WINDOW_MAX_PER_SCENE,
        help=(
            "maximum evaluation windows per scene "
            f"(default {DEFAULT_WINDOW_MAX_PER_SCENE})"
        ),
    )
    cp.add_argument("--out", default=None, help="optional JSON output path")

    rp = sub.add_parser(
        "run", help="execute parameterized Stage-3 held-out commands"
    )
    rp.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    rp.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    rp.add_argument("--python", dest="python_executable", default=None)
    rp.add_argument(
        "--groups",
        default="primary,insertion,baseline",
        help="comma-separated subset of primary,insertion,baseline",
    )
    rp.add_argument(
        "--window-stride",
        type=int,
        default=DEFAULT_WINDOW_STRIDE,
        help=(
            "keyframe stride between evaluation window anchors "
            f"(default {DEFAULT_WINDOW_STRIDE})"
        ),
    )
    rp.add_argument(
        "--window-max-per-scene",
        type=int,
        default=DEFAULT_WINDOW_MAX_PER_SCENE,
        help=(
            "maximum evaluation windows per scene "
            f"(default {DEFAULT_WINDOW_MAX_PER_SCENE})"
        ),
    )
    rp.add_argument("--dry-run", action="store_true")
    rp.add_argument(
        "--log-out",
        default=None,
        help="optional run log path (default <out-dir>/run_log.json)",
    )
    return ap


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_root = ROOT
    if args.command in ("manifest", "prepare"):
        manifest = build_heldout_manifest(
            args.data_root,
            version=args.version,
            source_manifest=args.source_manifest,
            max_scenes=args.max_scenes,
            agent_rank=args.agent_rank,
            repo_root=repo_root,
            window_stride=args.window_stride,
            window_max_per_scene=args.window_max_per_scene,
        )
        out_path = write_manifest(manifest, args.out, repo_root)
        print(
            json.dumps(
                {
                    "manifest": str(out_path),
                    "selected_scene_count": manifest["selected_scene_count"],
                    "official_val_count": manifest["official_val_count"],
                    "complete_scene_count_available": manifest[
                        "complete_scene_count_available"
                    ],
                    "max_scenes": manifest["max_scenes"],
                    "agent_rank": manifest["agent_rank"],
                    "window_policy": manifest["window_policy"],
                    "scene_names": [
                        s["scene_name"] for s in manifest["scenes"]
                    ],
                },
                indent=2,
            )
        )
        return 0
    if args.command == "preflight":
        report = run_preflight(
            args.manifest,
            data_root=args.data_root,
            version=args.version,
            report_path=args.report,
            repo_root=repo_root,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    if args.command == "commands":
        groups = [g.strip() for g in args.groups.split(",") if g.strip()]
        payload = build_stage_commands(
            args.manifest,
            out_dir=args.out_dir,
            python_executable=args.python_executable,
            groups=groups,
            repo_root=repo_root,
            window_stride=args.window_stride,
            window_max_per_scene=args.window_max_per_scene,
        )
        text = json.dumps(payload, indent=2)
        if args.out:
            out_path = _write_text_guarded(args.out, text + "\n", repo_root)
            print(f"wrote {out_path}")
        print(text)
        return 0
    if args.command == "run":
        groups = [g.strip() for g in args.groups.split(",") if g.strip()]
        out_root = resolve_path(args.out_dir, repo_root)
        payload = build_stage_commands(
            args.manifest,
            out_dir=args.out_dir,
            python_executable=args.python_executable,
            groups=groups,
            repo_root=repo_root,
            window_stride=args.window_stride,
            window_max_per_scene=args.window_max_per_scene,
        )
        if args.dry_run:
            print(
                json.dumps(
                    execute_commands(payload, dry_run=True, repo_root=repo_root),
                    indent=2,
                )
            )
            return 0
        result = execute_commands(payload, dry_run=False, repo_root=repo_root)
        log_path = (
            resolve_path(args.log_out, repo_root)
            if args.log_out
            else out_root / "run_log.json"
        )
        _write_text_guarded(
            log_path, json.dumps(result, indent=2) + "\n", repo_root
        )
        print(json.dumps(result, indent=2))
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
