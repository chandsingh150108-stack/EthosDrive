#!/usr/bin/env python3
"""Prepare Stage-1 nuScenes trainval data under a destination root (/data/nuscenes).

Handles:
  1. Metadata extraction (v1.0-trainval_meta.tgz) and devkit load check.
  2. Map extraction/verification (nuScenes-map-expansion-v1.3.zip) plus the
     root map mask PNGs that ship in the metadata archive, and NuScenesMap
     load checks for all four nuScenes maps.
  3. Camera-keyframe-only extraction from
     v1.0-trainval[0-9][0-9]_keyframes.tgz archives (six cameras only; no
     LIDAR/RADAR/sweeps). Skips *.crdownload / partial files.
  4. Writes experiments/nuscenes_val_manifest.json with official validation
     scenes (nuscenes.utils.splits.val), their metadata tokens/sample counts,
     which scenes are complete from the selected keyframe archives, missing
     scenes, per-part coverage, counts and verification results.

Idempotent: existing valid files are left in place; only missing/invalid
camera JPEGs are (re-)extracted. Re-run after parts 7-10 finish to extend
coverage (use auto-detect or --parts 1-10).

Usage:
    python experiments/prepare_nuscenes_data.py                 # auto-detect parts
    python experiments/prepare_nuscenes_data.py --parts 1-6
    python experiments/prepare_nuscenes_data.py --parts 1-6 --skip-extract
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

META_ARCHIVE = "v1.0-trainval_meta.tgz"
META_VERSION_DIR = "v1.0-trainval"
MAP_ZIP = "nuScenes-map-expansion-v1.3.zip"
MAP_NAMES = [
    "boston-seaport",
    "singapore-hollandvillage",
    "singapore-onenorth",
    "singapore-queenstown",
]
EXPECTED_META_TABLES = [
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
PART_RE = re.compile(r"^v1\.0-trainval(\d{2})_keyframes\.tgz$")

DEFAULT_RAW_DIR = Path("/data")
DEFAULT_DEST = Path("/data/nuscenes")
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "nuscenes_val_manifest.json"
DEFAULT_REFERENCE_MAPS = Path("/home/chand/data/sets/nuscenes/maps")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_valid_jpeg_file(path: Path) -> bool:
    """Cheap completeness check: exists, non-trivial size, JPEG SOI/EOI."""
    try:
        size = path.stat().st_size
        if size < 4:
            return False
        with open(path, "rb") as f:
            head = f.read(2)
            f.seek(-2, os.SEEK_END)
            tail = f.read(2)
        return head == b"\xff\xd8" and tail == b"\xff\xd9"
    except OSError:
        return False


def parse_parts(spec: str) -> list[int]:
    """Parse '1-6' / '1,3,5' / '1-3,7-10' into sorted part numbers."""
    parts: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo_s, hi_s = chunk.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"invalid parts range: {chunk}")
            parts.update(range(lo, hi + 1))
        else:
            parts.add(int(chunk))
    if not parts or any(p <= 0 or p > 99 for p in parts):
        raise ValueError(f"invalid parts spec: {spec}")
    return sorted(parts)


def discover_keyframe_archives(raw_dir: Path):
    """Return (complete_archives: {part: Path}, ignored_names: [str]).

    Only exact v1.0-trainvalNN_keyframes.tgz names are considered. Partials
    (*.crdownload etc.) are recorded by name only and never opened or stat'd.
    """
    archives: dict[int, Path] = {}
    ignored: list[str] = []
    for entry in sorted(raw_dir.iterdir()):
        name = entry.name
        m = PART_RE.match(name)
        if m:
            try:
                if entry.is_file() and entry.stat().st_size > 0:
                    archives[int(m.group(1))] = entry
                    continue
            except OSError:
                pass
            ignored.append(name)
        elif "keyframes" in name or "crdownload" in name.lower():
            ignored.append(name)
    return archives, ignored


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def extract_meta(raw_dir: Path, dest: Path) -> Path:
    archive = raw_dir / META_ARCHIVE
    if not archive.is_file():
        raise FileNotFoundError(f"missing metadata archive: {archive}")
    dest.mkdir(parents=True, exist_ok=True)
    run(
        [
            "tar",
            "-xzf",
            str(archive),
            "-C",
            str(dest),
            "--no-same-owner",
            "--skip-old-files",
        ]
    )

    version_dir = dest / META_VERSION_DIR

    def tables_ok() -> bool:
        for table in EXPECTED_META_TABLES:
            path = version_dir / f"{table}.json"
            if not path.is_file():
                return False
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    return False
            except Exception:
                return False
        return True

    if not tables_ok():
        # Self-heal: overwrite existing metadata files from the archive.
        run(
            [
                "tar",
                "-xzf",
                str(archive),
                "-C",
                str(dest),
                "--no-same-owner",
            ]
        )
        if not tables_ok():
            raise RuntimeError("metadata tables failed to extract/validate")
    return version_dir


def extract_maps(raw_dir: Path, dest: Path) -> Path:
    zpath = raw_dir / MAP_ZIP
    if not zpath.is_file():
        raise FileNotFoundError(f"missing map archive: {zpath}")
    maps_dir = dest / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"corrupt member in {zpath}: {bad}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError(f"unsafe zip member path: {info.filename}")
            out = maps_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.is_file() and out.stat().st_size == info.file_size:
                continue
            with zf.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return maps_dir


def list_camera_members(archive: Path) -> tuple[list[str], dict[str, int]]:
    """List only six-camera keyframe JPEG members from a keyframe archive."""
    proc = subprocess.run(
        ["tar", "-tzf", str(archive)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to list {archive.name} (rc={proc.returncode}): "
            f"{proc.stderr[-1000:]}"
        )
    cam_set = set(CAMERAS)
    counts = {c: 0 for c in CAMERAS}
    members: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.endswith(".jpg"):
            continue
        pieces = line.split("/")
        if len(pieces) == 3 and pieces[0] == "samples" and pieces[1] in cam_set:
            counts[pieces[1]] += 1
            members.append(line)
    return members, counts


def tar_extract_cameras(archive: Path, dest: Path) -> None:
    patterns = [f"samples/{c}/*.jpg" for c in CAMERAS]
    for cam in CAMERAS:
        (dest / "samples" / cam).mkdir(parents=True, exist_ok=True)
    run(
        [
            "tar",
            "-xzf",
            str(archive),
            "-C",
            str(dest),
            "--no-same-owner",
            "--skip-old-files",
            "--wildcards",
            *patterns,
        ]
    )


def verify_extracted_members(dest: Path, members: list[str]) -> tuple[list[str], list[str]]:
    missing: list[str] = []
    invalid: list[str] = []
    for rel in members:
        p = dest / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(rel)
        elif not is_valid_jpeg_file(p):
            invalid.append(rel)
    return missing, invalid


def build_metadata_structures(nusc):
    """Build filename->scene map and official val expected camera file lists."""
    from nuscenes.utils import splits as ns_splits

    val_names = sorted(ns_splits.val)
    val_set = set(val_names)
    filename_to_scene: dict[str, str] = {}
    scene_by_name: dict[str, dict] = {}
    scene_nbr: dict[str, int] = {}

    val_expected: dict[str, list[tuple[str, str, str]]] = {}
    for scene in nusc.scene:
        name = scene["name"]
        scene_by_name[name] = scene
        scene_nbr[name] = int(scene["nbr_samples"])
        is_val = name in val_set
        expected: list[tuple[str, str, str]] = []
        tok = scene["first_sample_token"]
        while tok:
            sample = nusc.get("sample", tok)
            for cam in CAMERAS:
                sd = nusc.get("sample_data", sample["data"][cam])
                fname = sd["filename"]
                filename_to_scene[fname] = name
                if is_val:
                    expected.append((tok, cam, fname))
            tok = sample["next"]
        if is_val:
            val_expected[name] = expected
    return {
        "val_names": val_names,
        "val_set": val_set,
        "scene_by_name": scene_by_name,
        "scene_nbr": scene_nbr,
        "filename_to_scene": filename_to_scene,
        "val_expected": val_expected,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument(
        "--parts",
        type=str,
        default=None,
        help="Part spec e.g. '1-6'. Omit to auto-detect complete archives.",
    )
    ap.add_argument(
        "--skip-extract",
        action="store_true",
        help="Do not extract anything; only verify existing data and write manifest.",
    )
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--reference-maps", type=Path, default=DEFAULT_REFERENCE_MAPS)
    ap.add_argument(
        "--no-map-load-verify",
        action="store_true",
        help="Skip NuScenesMap instantiation (not recommended).",
    )
    args = ap.parse_args()

    raw_dir: Path = args.raw_dir
    dest: Path = args.dest
    manifest_path: Path = args.manifest

    checks: list[dict] = []

    def add_check(name: str, passed: bool, details=None):
        checks.append({"name": name, "passed": bool(passed), "details": details})

    started = time.time()
    available, ignored = discover_keyframe_archives(raw_dir)

    if args.parts is not None:
        requested = parse_parts(args.parts)
        selection_mode = f"explicit --parts {args.parts}"
        missing_requested = [p for p in requested if p not in available]
        if missing_requested:
            raise SystemExit(
                f"requested keyframe parts not found as complete archives: "
                f"{missing_requested}; available={sorted(available)}"
            )
        selected = requested
    else:
        selection_mode = "auto-detect complete archives"
        selected = sorted(available)

    print(f"[info] raw_dir={raw_dir} dest={dest} selected_parts={selected} mode={selection_mode}")
    print(f"[info] ignored partial/unrelated files (not opened): {ignored}")

    # --- 1. Metadata ---
    if not args.skip_extract:
        print("[step 1] extracting metadata ...")
        extract_meta(raw_dir, dest)
    meta_dir = dest / META_VERSION_DIR
    table_counts: dict[str, int] = {}
    meta_json_ok = meta_dir.is_dir()
    if meta_json_ok:
        for table in EXPECTED_META_TABLES:
            p = meta_dir / f"{table}.json"
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                table_counts[f"{table}.json"] = len(data)
            except Exception as exc:
                meta_json_ok = False
                table_counts[f"{table}.json"] = -1
                print(f"[error] metadata table {p}: {exc}")
    add_check("metadata_tables_present_and_json_valid", meta_json_ok, table_counts)
    if not meta_json_ok:
        raise SystemExit("metadata tables missing/invalid; cannot continue")

    # --- 2. Maps extraction ---
    if not args.skip_extract:
        print("[step 2] extracting map expansion zip ...")
        extract_maps(raw_dir, dest)
    maps_dir = dest / "maps"

    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=META_VERSION_DIR, dataroot=str(dest), verbose=False)
    print(
        f"[devkit] NuScenes loaded: scenes={len(nusc.scene)} samples={len(nusc.sample)} "
        f"sample_data={len(nusc.sample_data)}"
    )

    # Hash maps zip + extracted map files; compare to verified reference tree.
    map_zip_path = raw_dir / MAP_ZIP
    zip_sha = sha256_file(map_zip_path)
    map_files = []
    for p in sorted(maps_dir.rglob("*")):
        if p.is_file():
            map_files.append(
                {
                    "path": str(p.relative_to(dest)),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )

    reference_check = {
        "reference": str(args.reference_maps),
        "exists": args.reference_maps.is_dir(),
        "checked": False,
        "all_match": None,
        "mismatches": [],
    }
    if args.reference_maps.is_dir():
        reference_check["checked"] = True
        mismatches = []
        for rp in sorted(args.reference_maps.rglob("*")):
            if not rp.is_file():
                continue
            rel = rp.relative_to(args.reference_maps)
            dp = maps_dir / rel
            if not dp.is_file():
                mismatches.append({"path": str(rel), "reason": "missing_in_dest"})
                continue
            rsha = sha256_file(rp)
            dsha = sha256_file(dp)
            if rsha != dsha:
                mismatches.append(
                    {"path": str(rel), "reason": "sha256_mismatch", "ref": rsha, "dest": dsha}
                )
        reference_check["all_match"] = len(mismatches) == 0
        reference_check["mismatches"] = mismatches

    map_results: dict[str, dict] = {}
    if not args.no_map_load_verify:
        from nuscenes.map_expansion.map_api import NuScenesMap

        for map_name in MAP_NAMES:
            try:
                nm = NuScenesMap(dataroot=str(dest), map_name=map_name)
                map_results[map_name] = {
                    "loaded": True,
                    "lane": len(nm.lane),
                    "lane_connector": len(nm.lane_connector),
                    "road_segment": len(nm.road_segment),
                    "road_block": len(nm.road_block),
                    "drivable_area": len(nm.drivable_area),
                    "ped_crossing": len(nm.ped_crossing),
                    "walkway": len(nm.walkway),
                    "stop_line": len(nm.stop_line),
                    "carpark_area": len(nm.carpark_area),
                    "road_divider": len(nm.road_divider),
                    "lane_divider": len(nm.lane_divider),
                }
                del nm
            except Exception as exc:
                map_results[map_name] = {"loaded": False, "error": repr(exc)}
        all_maps_loaded = all(r.get("loaded") for r in map_results.values())
    else:
        all_maps_loaded = None

    required_map_paths = [
        "basemap/boston-seaport.png",
        "basemap/singapore-hollandvillage.png",
        "basemap/singapore-onenorth.png",
        "basemap/singapore-queenstown.png",
        "expansion/boston-seaport.json",
        "expansion/singapore-hollandvillage.json",
        "expansion/singapore-onenorth.json",
        "expansion/singapore-queenstown.json",
    ]
    map_files_present = all((maps_dir / rel).is_file() for rel in required_map_paths)
    root_mask_pngs = sorted(p.name for p in maps_dir.glob("*.png"))
    root_png_ok = len(root_mask_pngs) >= 4

    add_check(
        "maps_files_present",
        map_files_present and root_png_ok,
        {"required": required_map_paths, "root_mask_pngs": root_mask_pngs},
    )
    if all_maps_loaded is not None:
        add_check("maps_load_with_NuScenesMap", all_maps_loaded, map_results)
    if reference_check["checked"]:
        add_check(
            "maps_match_verified_reference_tree",
            reference_check["all_match"],
            reference_check["mismatches"],
        )

    # --- 3. Metadata structures + official val split ---
    structures = build_metadata_structures(nusc)
    val_names = structures["val_names"]
    val_set = structures["val_set"]
    scene_by_name = structures["scene_by_name"]
    scene_nbr = structures["scene_nbr"]
    filename_to_scene = structures["filename_to_scene"]
    val_expected = structures["val_expected"]

    val_all_exist_in_meta = sorted(set(val_names) - set(scene_by_name))
    add_check(
        "official_val_scenes_in_metadata",
        len(val_names) == 150 and len(val_all_exist_in_meta) == 0,
        {"total_val": len(val_names), "missing_from_metadata": val_all_exist_in_meta},
    )

    val_expected_filenames = {
        fname for expected in val_expected.values() for (_, _, fname) in expected
    }

    # --- 4. Keyframe archives: list members (parallel), extract/verify ---
    print(f"[step 3] listing camera members of selected parts {selected} ...")
    listing_errors: dict[int, str] = {}
    listed: dict[int, tuple[list[str], dict[str, int]]] = {}
    with ThreadPoolExecutor(max_workers=min(3, max(1, len(selected)))) as ex:
        futures = {p: ex.submit(list_camera_members, available[p]) for p in selected}
        for p, fut in futures.items():
            try:
                listed[p] = fut.result()
            except Exception as exc:
                listing_errors[p] = repr(exc)

    parts_info: list[dict] = []
    selected_val_members: set[str] = set()

    for p in selected:
        if p in listing_errors:
            parts_info.append(
                {
                    "part": p,
                    "archive": available[p].name,
                    "archive_size_bytes": available[p].stat().st_size,
                    "listed_ok": False,
                    "error": listing_errors[p],
                    "extracted_verified": False,
                }
            )
            add_check(
                f"part_{p:02d}_camera_keyframes_extracted_verified",
                False,
                {"error": listing_errors[p]},
            )
            continue
        print(f"[step 3] processing part {p:02d}: {available[p].name} ...")
        members, counts = listed[p]
        if not args.skip_extract:
            tar_extract_cameras(available[p], dest)
            missing, invalid = verify_extracted_members(dest, members)
            if missing or invalid:
                # Self-heal invalid/partial files: remove only those bad camera
                # files inside dest, then re-extract with --skip-old-files.
                for rel in missing + invalid:
                    fp = dest / rel
                    if fp.exists():
                        fp.unlink()
                tar_extract_cameras(available[p], dest)
                missing, invalid = verify_extracted_members(dest, members)
        else:
            missing, invalid = verify_extracted_members(dest, members)

        bad_set = set(missing) | set(invalid)
        scene_member_counts: dict[str, int] = {}
        unmapped = 0
        val_members: set[str] = set()
        for rel in members:
            scene_name = filename_to_scene.get(rel)
            if scene_name is None:
                unmapped += 1
                continue
            scene_member_counts[scene_name] = scene_member_counts.get(scene_name, 0) + 1
            if rel in val_expected_filenames:
                val_members.add(rel)
        val_members_present = {rel for rel in val_members if rel not in bad_set}
        selected_val_members.update(val_members_present)

        scenes_present = sorted(scene_member_counts)
        val_scenes_present = sorted(s for s in scenes_present if s in val_set)
        scenes_complete_within_part = sorted(
            s
            for s, cnt in scene_member_counts.items()
            if scene_nbr.get(s) is not None and cnt == scene_nbr[s] * len(CAMERAS)
        )
        info = {
            "part": p,
            "archive": available[p].name,
            "archive_size_bytes": available[p].stat().st_size,
            "listed_ok": True,
            "camera_member_counts": counts,
            "camera_members_total": len(members),
            "camera_member_list_sha256": sha256_text("\n".join(sorted(members))),
            "unmapped_camera_members": unmapped,
            "num_scenes_present": len(scenes_present),
            "scenes_present": scenes_present,
            "num_val_scenes_present": len(val_scenes_present),
            "val_scenes_present": val_scenes_present,
            "val_camera_members": len(val_members),
            "num_scenes_complete_within_part": len(scenes_complete_within_part),
            "scenes_complete_within_part": scenes_complete_within_part,
            "extraction_skipped": bool(args.skip_extract),
            "missing_files_count": len(missing),
            "invalid_jpeg_count": len(invalid),
            "missing_files_sample": missing[:20],
            "invalid_jpeg_sample": invalid[:20],
            "extracted_verified": len(missing) == 0 and len(invalid) == 0,
        }
        parts_info.append(info)
        print(
            f"       part {p:02d}: cam_files={len(members)} scenes={len(scenes_present)} "
            f"val_scenes={len(val_scenes_present)} verified={info['extracted_verified']}"
        )
        add_check(
            f"part_{p:02d}_camera_keyframes_extracted_verified",
            info["extracted_verified"],
            {
                "camera_members_total": len(members),
                "missing": len(missing),
                "invalid": len(invalid),
            },
        )

    # --- 5. Official val completeness ---
    complete_scenes = []
    incomplete_scenes = []
    missing_val_nodes = []

    for name in val_names:
        scene = scene_by_name.get(name)
        if scene is None:
            incomplete_scenes.append({"scene_name": name, "error": "missing_from_metadata"})
            missing_val_nodes.append(name)
            continue
        expected = val_expected.get(name, [])
        expected_names = [fname for (_, _, fname) in expected]
        provided = [f for f in expected_names if f in selected_val_members]
        valid_on_disk = [f for f in expected_names if is_valid_jpeg_file(dest / f)]
        valid_set = set(valid_on_disk)
        provided_and_valid = [f for f in provided if f in valid_set]
        n_expected = len(expected_names)
        n_samples = int(scene["nbr_samples"])
        parts_with_members = sorted(
            info["part"]
            for info in parts_info
            if info.get("listed_ok") and name in info.get("val_scenes_present", [])
        )
        is_complete = n_expected > 0 and len(provided_and_valid) == n_expected
        entry = {
            "scene_name": name,
            "scene_token": scene["token"],
            "scene_description": scene.get("description", ""),
            "log_token": scene.get("log_token"),
            "nbr_samples": n_samples,
            "first_sample_token": scene.get("first_sample_token"),
            "last_sample_token": scene.get("last_sample_token"),
            "expected_camera_images": n_expected,
            "provided_by_selected_parts": len(provided),
            "valid_on_disk": len(valid_on_disk),
            "present_and_covered_by_selected_parts": len(provided_and_valid),
            "missing_camera_images": n_expected - len(provided_and_valid),
            "parts_with_members": parts_with_members,
            "complete": bool(is_complete),
        }
        if is_complete:
            complete_scenes.append(entry)
        else:
            incomplete_scenes.append(entry)
            missing_val_nodes.append(name)

    complete_scenes.sort(key=lambda e: e["scene_name"])
    incomplete_scenes.sort(key=lambda e: e["scene_name"])
    missing_val_nodes.sort()

    # Sample / window estimates.
    complete_samples = [e["nbr_samples"] for e in complete_scenes]
    total_complete_samples = sum(complete_samples)
    n_past = 4
    sliding_windows = sum(max(0, n - n_past) for n in complete_samples)
    estimates = {
        "complete_val_scenes": len(complete_scenes),
        "total_val_scenes": len(val_names),
        "complete_val_keyframe_samples": total_complete_samples,
        "complete_val_camera_images": total_complete_samples * len(CAMERAS),
        "mean_samples_per_complete_scene": (
            round(total_complete_samples / len(complete_samples), 3)
            if complete_samples
            else 0.0
        ),
        "min_samples_per_complete_scene": min(complete_samples) if complete_samples else 0,
        "max_samples_per_complete_scene": max(complete_samples) if complete_samples else 0,
        "repo_n_past": n_past,
        "sliding_windows_with_n_past4": sliding_windows,
        "window_definition": (
            "sliding sequences of n_past+1=5 consecutive keyframes within a complete "
            "scene: sum(max(0, nbr_samples - 4))"
        ),
        "canonical_middle_sample_windows": len(complete_scenes),
    }

    parts_by_number = {info["part"]: info for info in parts_info if info.get("listed_ok")}
    coverage_by_part_val = {
        str(p): {
            "val_scenes_present": len(info["val_scenes_present"]),
            "val_camera_members": info["val_camera_members"],
        }
        for p, info in sorted(parts_by_number.items())
    }

    manifest = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "dataroot": str(dest),
        "devkit": {
            "nuscenes_devkit_version": importlib.metadata.version("nuscenes-devkit"),
            "dataset_version": META_VERSION_DIR,
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "val_split_source": "nuscenes.utils.splits.val",
        },
        "metadata": {
            "archive": META_ARCHIVE,
            "archive_size_bytes": (raw_dir / META_ARCHIVE).stat().st_size,
            "version_dir": str(meta_dir),
            "table_record_counts": table_counts,
            "devkit_counts": {
                "scenes": len(nusc.scene),
                "samples": len(nusc.sample),
                "sample_data": len(nusc.sample_data),
                "sample_annotations": len(nusc.sample_annotation),
                "logs": len(nusc.log),
                "maps": len(nusc.map),
            },
            "verified": meta_json_ok,
        },
        "maps": {
            "zip": MAP_ZIP,
            "zip_size_bytes": map_zip_path.stat().st_size,
            "zip_sha256": zip_sha,
            "maps_dir": str(maps_dir),
            "required_files_present": bool(map_files_present and root_png_ok),
            "root_mask_pngs": root_mask_pngs,
            "loaded_maps": map_results,
            "all_maps_loaded": all_maps_loaded,
            "files": map_files,
            "reference_tree_comparison": reference_check,
        },
        "keyframe_parts": {
            "selection_mode": selection_mode,
            "selected_parts": selected,
            "available_complete_parts": sorted(available),
            "available_not_selected": sorted(set(available) - set(selected)),
            "ignored_partial_or_unrelated_files": ignored,
            "parts": parts_info,
            "selected_camera_members_total": sum(
                info.get("camera_members_total", 0) for info in parts_info
            ),
        },
        "official_val": {
            "split_source": "nuscenes.utils.splits.val",
            "total_val_scenes": len(val_names),
            "complete_scene_count": len(complete_scenes),
            "incomplete_scene_count": len(incomplete_scenes),
            "complete_scenes": complete_scenes,
            "incomplete_scenes": incomplete_scenes,
            "complete_scene_names": [e["scene_name"] for e in complete_scenes],
            "missing_scene_names": missing_val_nodes,
            "coverage_by_part": coverage_by_part_val,
            "remaining_parts_expected": sorted(set(range(1, 11)) - set(selected)),
        },
        "estimates": estimates,
        "verification": {
            "all_checks_passed": all(c["passed"] for c in checks),
            "checks": checks,
        },
        "runtime_seconds": round(time.time() - started, 2),
    }

    if all_maps_loaded is None:
        manifest["verification"]["all_checks_passed"] = (
            manifest["verification"]["all_checks_passed"] and map_files_present and root_png_ok
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=False)
        f.write("\n")
    os.replace(tmp_path, manifest_path)

    print(
        f"[done] complete official val scenes from selected parts {selected}: "
        f"{len(complete_scenes)}/{len(val_names)} "
        f"(missing={len(missing_val_nodes)}); manifest={manifest_path}"
    )
    print(f"[done] verification all_checks_passed={manifest['verification']['all_checks_passed']}")
    return 0 if manifest["verification"]["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
