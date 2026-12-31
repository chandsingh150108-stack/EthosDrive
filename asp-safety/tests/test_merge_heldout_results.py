"""CPU-only synthetic tests for the held-out merge helper."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import merge_heldout_results as mr  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _source_manifest(names, *, parts=None):
    entries = []
    for i, name in enumerate(names, start=1):
        part = (parts or {}).get(name, 1)
        entries.append(
            {
                "scene_name": name,
                "scene_token": f"tok-{i:04d}",
                "scene_description": f"fake {name}",
                "nbr_samples": 40,
                "first_sample_token": f"first-{name}",
                "last_sample_token": f"last-{name}",
                "expected_camera_images": 240,
                "provided_by_selected_parts": 240,
                "valid_on_disk": 240,
                "parts_with_members": [part],
                "complete": True,
            }
        )
    coverage = {}
    for part in sorted({e["parts_with_members"][0] for e in entries}):
        present = [
            e for e in entries if part in e["parts_with_members"]
        ]
        coverage[str(part)] = {
            "val_scenes_present": len(present),
            "val_camera_members": 240 * len(present),
        }
    return {
        "schema_version": 1,
        "generated_at_utc": "2026-12-31T00:00:00+00:00",
        "dataroot": "/data/nuscenes",
        "official_val": {
            "split_source": "nuscenes.utils.splits.val",
            "total_val_scenes": len(entries),
            "complete_scene_count": len(entries),
            "incomplete_scene_count": 0,
            "complete_scenes": entries,
            "incomplete_scenes": [],
            "complete_scene_names": [e["scene_name"] for e in entries],
            "missing_scene_names": [],
            "coverage_by_part": coverage,
            "remaining_parts_expected": [],
        },
        "verification": {"all_checks_passed": True, "checks": []},
    }


def _v2_manifest(source, selected_names, idx_by_name):
    by_name = {
        e["scene_name"]: e for e in source["official_val"]["complete_scenes"]
    }
    scenes = []
    for name in selected_names:
        src = by_name[name]
        scenes.append(
            {
                "scene_idx": idx_by_name[name],
                "scene_name": name,
                "name": name,
                "scene_token": src["scene_token"],
                "token": src["scene_token"],
                "nbr_samples": src["nbr_samples"],
                "complete": True,
            }
        )
    scenes.sort(key=lambda e: e["scene_idx"])
    return {
        "kind": "heldout_val_manifest",
        "schema_version": 1,
        "data_root": "/nonexistent-nuscenes-test",
        "version": "v1.0-trainval",
        "split": "val",
        "split_source": "nuscenes.utils.splits.val",
        "agent_rank": "risk",
        "window_policy": {
            "sample_stride": 16,
            "max_windows_per_scene": 2,
            "rationale": "test",
        },
        "selection_order": "scene_idx_ascending",
        "max_scenes": None,
        "official_val_count": 150,
        "protected_mini_artifacts": {},
        "scenes": scenes,
    }


def _scene_payload(ids, *, agent_rank="risk", generated_at="t"):
    return {
        "meta": {
            "scenes": list(ids),
            "agent_rank": agent_rank,
            "max_agents": 20,
            "data_version": "v1.0-trainval",
            "generated_at": generated_at,
        },
        "scenes": {
            str(i): {"pred_traj": [[0.0, 0.0]], "marker": i}
            for i in ids
        },
    }


def _window_payload(scene_ids, *, per_scene=2, agent_rank="risk"):
    samples = (4, 20)[:per_scene]
    scenes = {}
    for sid in scene_ids:
        for sample in samples:
            scenes[f"{sid}:{sample}"] = {
                "scene_idx": sid,
                "sample_idx": sample,
                "pred_traj": [[0.0, 0.0]],
                "gt_traj": [[0.0, 0.0]],
            }
    return {
        "meta": {
            "kind": "warm_windows_s36",
            "data_version": "v1.0-trainval",
            "stride": 16,
            "n_past": 4,
            "horizon_steps": 4,
            "agent_rank": agent_rank,
            "max_agents": 20,
            "selected_scene_indices": sorted(scene_ids),
            "generated_at": "t",
        },
        "scenes": scenes,
    }


def _cal_payload(scene_rows, *, agent_rank="risk"):
    return {
        "scenes": len(scene_rows),
        "scene_ids": [r["scene"] for r in scene_rows],
        "data_version": "v1.0-trainval",
        "extrapolated": False,
        "warm_predictions": False,
        "corrector_mode": "heuristic",
        "multimodal": False,
        "top_k": 1,
        "max_repair_modes": 2,
        "inferred_map_attributes": False,
        "inferred_traffic_lights": False,
        "agent_rank": agent_rank,
        "max_agents": 20,
        "horizon_s": 3,
        "horizon_steps_pred": 4,
        "per_scene": scene_rows,
    }


def _replay_payload(scene_rows, *, agent_rank="risk"):
    return {
        "scenes": len(scene_rows),
        "scene_ids": [r["scene"] for r in scene_rows],
        "data_version": "v1.0-trainval",
        "horizon_s": 3,
        "horizon_steps_pred": 4,
        "gt_checked_points": [6, 4],
        "interstep_check": True,
        "agents": "tracked-annotations",
        "warm_predictions": True,
        "corrector_mode": "heuristic",
        "multimodal": False,
        "top_k": 1,
        "max_repair_modes": 2,
        "inferred_map_attributes": False,
        "inferred_traffic_lights": False,
        "agent_rank": agent_rank,
        "max_agents": 20,
        "group_cap": None,
        "per_scene": scene_rows,
    }


def test_make_rest_source_disjoint_selection_schema_and_v2_hash(tmp_path):
    names = [f"scene-{i:04d}" for i in range(1, 7)]
    source = _source_manifest(
        names,
        parts={
            "scene-0001": 4,
            "scene-0002": 1,
            "scene-0003": 2,
            "scene-0004": 2,
            "scene-0005": 3,
            "scene-0006": 3,
        },
    )
    all_path = tmp_path / "nuscenes_val_manifest.json"
    _write_json(all_path, source)
    idx_by_name = {
        "scene-0001": 0,
        "scene-0002": 1,
        "scene-0003": 2,
        "scene-0004": 3,
        "scene-0005": 4,
        "scene-0006": 5,
    }
    v2 = _v2_manifest(source, ["scene-0001", "scene-0003", "scene-0005"], idx_by_name)
    v2_path = tmp_path / "v2" / "manifest.json"
    _write_json(v2_path, v2)
    out_path = tmp_path / "rest68" / "source_manifest_missing68.json"

    summary = mr.make_rest_source(all_path, v2_path, out_path)
    assert out_path.is_file()
    assert summary["selected_scene_count"] == 3
    assert summary["v2_manifest_sha256"] == _sha(v2_path)
    assert summary["selected_scene_names"] == [
        "scene-0002",
        "scene-0004",
        "scene-0006",
    ]

    out = json.loads(out_path.read_text(encoding="utf-8"))
    # Preserves the source manifest schema plus the selected subset.
    for key in source:
        assert key in out
    assert out["schema_version"] == 1
    assert out["dataroot"] == "/data/nuscenes"
    official = out["official_val"]
    assert official["complete_scene_count"] == 3
    assert official["complete_scene_names"] == [
        "scene-0002",
        "scene-0004",
        "scene-0006",
    ]
    assert [
        e["scene_name"] for e in official["complete_scenes"]
    ] == ["scene-0002", "scene-0004", "scene-0006"]
    by_name = {
        e["scene_name"]: e
        for e in source["official_val"]["complete_scenes"]
    }
    for entry in official["complete_scenes"]:
        assert entry == by_name[entry["scene_name"]]
        assert entry["complete"] is True
    # Coverage counts recomputed for the selected subset.
    assert official["coverage_by_part"]["1"]["val_scenes_present"] == 1
    assert official["coverage_by_part"]["2"]["val_scenes_present"] == 1
    assert official["coverage_by_part"]["3"]["val_scenes_present"] == 1
    assert official["coverage_by_part"]["1"]["val_camera_members"] == 240
    assert official["coverage_by_part"]["4"]["val_scenes_present"] == 0
    assert official["coverage_by_part"]["4"]["val_camera_members"] == 0
    deriv = out["subset_derivation"]
    assert deriv["v2_manifest"]["sha256"] == _sha(v2_path)
    assert deriv["all_source_manifest"]["sha256"] == _sha(all_path)
    assert deriv["selected_scene_count"] == 3
    assert deriv["excluded_scene_count"] == 3
    assert deriv["excluded_scene_names"] == [
        "scene-0001",
        "scene-0003",
        "scene-0005",
    ]
    assert deriv["selected_scene_names_sha256"] == mr._sha256_names(
        ["scene-0002", "scene-0004", "scene-0006"]
    )
    assert summary["out_sha256"] == _sha(out_path)

    # CLI dispatch also works and stays inside the requested out path.
    out_path2 = tmp_path / "rest68_cli" / "source_manifest_missing68.json"
    rc = mr.main(
        [
            "make-rest-source",
            "--all-source-manifest",
            str(all_path),
            "--v2-manifest",
            str(v2_path),
            "--out",
            str(out_path2),
        ]
    )
    assert rc == 0
    assert out_path2.is_file()

    # Unknown v2 scene is rejected.
    bad_v2 = dict(v2)
    bad_v2["scenes"] = list(v2["scenes"]) + [
        {
            "scene_idx": 99,
            "scene_name": "scene-9999",
            "complete": True,
        }
    ]
    bad_path = tmp_path / "bad_v2" / "manifest.json"
    _write_json(bad_path, bad_v2)
    with pytest.raises(mr.MergeError):
        mr.make_rest_source(all_path, bad_path, tmp_path / "x.json")

    # Refuses to write inside the v2 directory.
    with pytest.raises(mr.MergeError):
        mr.make_rest_source(all_path, v2_path, v2_path.parent / "x.json")


def test_merge_scene_payload_disjoint_union_and_metadata():
    p_v2 = _scene_payload([2, 11], generated_at="t1")
    p_rest = _scene_payload([34, 35], generated_at="t2")
    prov = {
        "v2": {"dir": "/data/v2", "sha256": "aaa"},
        "rest": {"dir": "/data/rest", "sha256": "bbb"},
    }
    merged = mr.merge_scene_payload(
        p_v2,
        p_rest,
        expected_scene_ids={2, 11, 34, 35},
        source_provenance=prov,
        merge_time="2026-12-31T00:00:00+00:00",
    )
    assert list(merged["scenes"]) == ["2", "11", "34", "35"]
    assert set(merged["scenes"]) == {"2", "11", "34", "35"}
    assert merged["scenes"]["2"]["marker"] == 2
    assert merged["scenes"]["35"]["marker"] == 35
    meta = merged["meta"]
    assert meta["scenes"] == [2, 11, 34, 35]
    assert meta["agent_rank"] == "risk"
    assert meta["max_agents"] == 20
    assert meta["generated_at"] == "2026-12-31T00:00:00+00:00"
    mp = meta["merge_provenance"]
    assert mp["sources"] == prov
    assert mp["n_scenes"] == 4
    assert mp["metadata_conflicts"]["generated_at"]["v2"] == "t1"
    assert mp["metadata_conflicts"]["generated_at"]["rest"] == "t2"

    # Disjoint validation rejects overlap.
    overlap_rest = _scene_payload([11, 35])
    with pytest.raises(mr.MergeError, match="overlap"):
        mr.merge_scene_payload(p_v2, overlap_rest, expected_scene_ids={2, 11, 35})

    # Union validation rejects missing/extra expected scene keys.
    with pytest.raises(mr.MergeError, match="missing"):
        mr.merge_scene_payload(
            p_v2, p_rest, expected_scene_ids={2, 11, 34, 35, 99}
        )

    # Config metadata conflicts are rejected; volatile timestamps are merged.
    conflicting = _scene_payload([34, 35], agent_rank="insertion")
    with pytest.raises(mr.MergeError, match="metadata conflict"):
        mr.merge_scene_payload(
            p_v2, conflicting, expected_scene_ids={2, 11, 34, 35}
        )

    # meta.scenes must agree with the payload scene keys.
    bad_meta = _scene_payload([34, 35])
    bad_meta["meta"]["scenes"] = [34]
    with pytest.raises(mr.MergeError):
        mr.merge_scene_payload(p_v2, bad_meta)


def test_merge_window_payload_key_union_and_validation():
    p_v2 = _window_payload([2, 11])
    p_rest = _window_payload([34, 35])
    merged = mr.merge_window_payload(
        p_v2,
        p_rest,
        expected_scene_ids={2, 11, 34, 35},
        expected_windows=8,
        max_windows_per_scene=2,
        source_provenance={"v2": {"dir": "/v2"}, "rest": {"dir": "/rest"}},
        merge_time="T",
    )
    assert list(merged["scenes"]) == [
        "2:4",
        "2:20",
        "11:4",
        "11:20",
        "34:4",
        "34:20",
        "35:4",
        "35:20",
    ]
    assert merged["meta"]["selected_scene_indices"] == [2, 11, 34, 35]
    assert merged["meta"]["generated_at"] == "T"
    prov = merged["meta"]["merge_provenance"]
    assert prov["n_windows"] == 8
    assert prov["n_scenes"] == 4
    assert prov["sources"]["v2"]["dir"] == "/v2"

    # Key overlap.
    with pytest.raises(mr.MergeError, match="overlap"):
        mr.merge_window_payload(
            p_v2,
            _window_payload([2, 35]),
            expected_scene_ids={2, 11, 35},
            expected_windows=8,
        )

    # Bad key format.
    bad_key = _window_payload([34, 35])
    bad_key["scenes"]["34-4"] = bad_key["scenes"].pop("34:4")
    with pytest.raises(mr.MergeError, match="invalid window key"):
        mr.merge_window_payload(
            p_v2, bad_key, expected_windows=8
        )

    # Entry scene_idx/sample_idx mismatch against key.
    bad_entry = _window_payload([34, 35])
    bad_entry["scenes"]["34:4"]["scene_idx"] = 99
    with pytest.raises(mr.MergeError, match="mismatch"):
        mr.merge_window_payload(p_v2, bad_entry, expected_windows=8)

    # Expected window count mismatch.
    with pytest.raises(mr.MergeError, match="merged windows count"):
        mr.merge_window_payload(
            p_v2, p_rest, expected_scene_ids={2, 11, 34, 35},
            expected_windows=300,
        )

    # Missing expected scene in window coverage.
    with pytest.raises(mr.MergeError, match="missing"):
        mr.merge_window_payload(
            p_v2, _window_payload([34, 35]),
            expected_scene_ids={2, 11, 34, 35, 50},
            expected_windows=8,
        )

    # Per-scene max policy violation.
    with pytest.raises(mr.MergeError, match="exceed policy max"):
        mr.merge_window_payload(
            p_v2, p_rest, expected_scene_ids={2, 11, 34, 35},
            expected_windows=8, max_windows_per_scene=1,
        )


def test_merge_calibration_replay_and_frame_ledger():
    def cal_row(scene, *, fixed, unsafe=False):
        return {
            "scene": scene,
            "l2": float(scene),
            "gt_safe": True,
            "pred_safe": not unsafe,
            "fixed": fixed,
            "gt_rules": {"cut_in": 1},
            "pred_rules_counts": {"cut_in": 1},
            "pred_rules_measured_counts": {"cut_in": 1},
            "pred_rules_extrapolated_counts": {},
            "ms_planner": 10.0,
            "ms_checker": 2.0,
            "ms_corrector": 3.0,
        }

    v2_cal = _cal_payload([cal_row(2, fixed=True), cal_row(11, fixed=False)])
    rest_cal = _cal_payload(
        [cal_row(34, fixed=True, unsafe=True), cal_row(35, fixed=False)]
    )
    merged_cal = mr.merge_calibration_payload(
        v2_cal,
        rest_cal,
        expected_scene_ids={2, 11, 34, 35},
        context_dump="/out/cold_contexts_raw.json",
        merge_time="T",
    )
    assert merged_cal["scenes"] == 4
    assert merged_cal["scene_ids"] == [2, 11, 34, 35]
    assert merged_cal["pred_fixed_rate"] == pytest.approx(0.5)
    assert merged_cal["pred_safe_rate"] == pytest.approx(0.75)
    assert merged_cal["gt_rule_counts"] == {"cut_in": 4}
    assert merged_cal["context_dump"] == str(Path("/out/cold_contexts_raw.json"))
    assert len(merged_cal["per_scene"]) == 4
    assert merged_cal["l2_ci95"]["n"] == 4
    assert merged_cal["merge_provenance"]["n_v2_scenes"] == 2
    with pytest.raises(mr.MergeError, match="overlap"):
        mr.merge_calibration_payload(v2_cal, v2_cal, expected_scene_ids={2, 11})
    conflict = _cal_payload([cal_row(34, fixed=True)], agent_rank="insertion")
    with pytest.raises(mr.MergeError, match="config mismatch"):
        mr.merge_calibration_payload(
            v2_cal, conflict, expected_scene_ids={2, 11, 34}
        )

    def replay_row(scene, *, unsafe, fixed, anchor=True):
        return {
            "scene": scene,
            "l2": float(scene),
            "gt_safe": True,
            "gt_safe_4pt": True,
            "pred_safe": not unsafe,
            "pred_rules": [],
            "pred_rules_counts": {"cut_in": 1},
            "pred_rules_moving_counts": {"cut_in": 1},
            "gt_rules": {"cut_in": 1},
            "gt_rules_4pt": {"cut_in": 1},
            "gt_rules_moving": {"cut_in": 1},
            "fixed": fixed,
            "newly_fixed": unsafe and fixed,
            "anchor_valid": anchor,
            "start_state_uncorrectable": False,
            "n_agents": 2,
            "n_moving": 1,
            "n_parked": 1,
            "ms_planner": 5.0,
            "ms_checker": 1.0,
            "ms_corrector": 2.0,
        }

    v2_replay = _replay_payload(
        [
            replay_row(2, unsafe=True, fixed=True),
            replay_row(11, unsafe=False, fixed=False),
        ]
    )
    rest_replay = _replay_payload(
        [
            replay_row(34, unsafe=True, fixed=True, anchor=False),
            replay_row(35, unsafe=True, fixed=False),
        ]
    )
    merged_replay = mr.merge_replay_payload(
        v2_replay,
        rest_replay,
        expected_scene_ids={2, 11, 34, 35},
        context_dump="/out/replay_contexts_raw.json",
        merge_time="T",
    )
    assert merged_replay["scenes"] == 4
    assert merged_replay["n_initial_safe"] == 1
    assert merged_replay["n_initial_unsafe"] == 3
    assert merged_replay["n_newly_fixed"] == 2
    assert merged_replay["newly_fixed_of_unsafe"] == pytest.approx(2 / 3)
    assert merged_replay["n_anchor_valid_fixed"] == 1
    assert merged_replay["anchor_valid_fixed_of_unsafe"] == pytest.approx(1 / 3)
    assert merged_replay["n_tracked_total"] == 8
    assert merged_replay["pred_rule_counts"] == {"cut_in": 4}
    assert merged_replay["context_dump"] == str(
        Path("/out/replay_contexts_raw.json")
    )

    v2_ledger = {
        "kind": "frame_migration_s37",
        "contexts": [
            {"scene_idx": 2, "l2_raw": 1.0, "l2_frame": 2.0},
            {"scene_idx": 11, "l2_raw": 2.0, "l2_frame": 1.0},
        ],
        "windows": [],
        "summary_contexts": {},
        "summary_windows": None,
    }
    rest_ledger = {
        "kind": "frame_migration_s37",
        "contexts": [{"scene_idx": 34, "l2_raw": 3.0, "l2_frame": 3.0}],
        "windows": [],
        "summary_contexts": {},
        "summary_windows": None,
    }
    merged_ledger = mr.merge_frame_ledger(
        v2_ledger,
        rest_ledger,
        expected_scene_ids={2, 11, 34},
        merge_time="T",
    )
    assert [r["scene_idx"] for r in merged_ledger["contexts"]] == [2, 11, 34]
    summary = merged_ledger["summary_contexts"]
    assert summary["n"] == 3
    assert summary["l2_raw_mean"] == pytest.approx(2.0)
    assert summary["l2_frame_mean"] == pytest.approx(2.0)
    assert summary["improved"] == 1
    assert summary["worsened"] == 1
    assert "S37 P1" in mr.frame_ledger_markdown(merged_ledger)
    with pytest.raises(mr.MergeError, match="overlap"):
        mr.merge_frame_ledger(
            v2_ledger, v2_ledger, expected_scene_ids={2, 11}
        )


def test_manifest_and_preflight_merge_validation(tmp_path):
    names = [f"scene-{i:04d}" for i in range(1, 5)]
    source = _source_manifest(names)
    idx_by_name = {name: i for i, name in enumerate(names)}
    v2_manifest = _v2_manifest(
        source, ["scene-0001", "scene-0002"], idx_by_name
    )
    rest_manifest = _v2_manifest(
        source, ["scene-0003", "scene-0004"], idx_by_name
    )
    validation = mr.validate_manifests(
        v2_manifest, rest_manifest, source, expected_scenes=4
    )
    assert validation["merged_idx"] == [0, 1, 2, 3]
    assert len(validation["merged_entries"]) == 4
    assert validation["metadata_checked"] is False

    # When metadata scene.json exists, union scene_idx is checked against it.
    meta_root = tmp_path / "data"
    _write_json(
        meta_root / "v1.0-trainval" / "scene.json",
        [
            {"name": "scene-0001", "token": "tok-0001"},
            {"name": "scene-0003", "token": "tok-0003"},
            {"name": "scene-0004", "token": "tok-0004"},
            {"name": "scene-0002", "token": "tok-0002"},
        ],
    )
    meta_v2 = _v2_manifest(
        source, ["scene-0001", "scene-0002"], idx_by_name
    )
    meta_rest = _v2_manifest(
        source, ["scene-0003", "scene-0004"], idx_by_name
    )
    meta_v2["data_root"] = str(meta_root)
    meta_rest["data_root"] = str(meta_root)
    # scene-0002 is idx 3 in this metadata, not idx 1.
    meta_v2["scenes"] = [
        dict(e, scene_idx=({"scene-0001": 0, "scene-0002": 3}[e["scene_name"]]))
        for e in meta_v2["scenes"]
    ]
    meta_rest["scenes"] = [
        dict(e, scene_idx=({"scene-0003": 1, "scene-0004": 2}[e["scene_name"]]))
        for e in meta_rest["scenes"]
    ]
    meta_validation = mr.validate_manifests(
        meta_v2, meta_rest, source, expected_scenes=4
    )
    assert meta_validation["metadata_checked"] is True
    assert meta_validation["merged_idx"] == [0, 1, 2, 3]
    bad_meta_v2 = json.loads(json.dumps(meta_v2))
    bad_meta_v2["scenes"][0]["scene_idx"] = 2
    with pytest.raises(mr.MergeError, match="mismatch|duplicate|overlap|union"):
        mr.validate_manifests(
            bad_meta_v2, meta_rest, source, expected_scenes=4
        )

    # Overlap rejected.
    overlap = _v2_manifest(source, ["scene-0002", "scene-0003"], idx_by_name)
    with pytest.raises(mr.MergeError, match="overlap"):
        mr.validate_manifests(
            v2_manifest, overlap, source, expected_scenes=4
        )
    # Union must match all-source names.
    short = _v2_manifest(source, ["scene-0004"], idx_by_name)
    with pytest.raises(mr.MergeError, match="union"):
        mr.validate_manifests(
            v2_manifest, short, source, expected_scenes=4
        )

    v2_path = tmp_path / "v2" / "manifest.json"
    rest_path = tmp_path / "rest" / "manifest.json"
    all_path = tmp_path / "source.json"
    _write_json(v2_path, v2_manifest)
    _write_json(rest_path, rest_manifest)
    _write_json(all_path, source)
    merged_manifest = mr.merge_manifest_payloads(
        v2_manifest,
        rest_manifest,
        source,
        validation,
        v2_path=v2_path,
        rest_path=rest_path,
        all_source_path=all_path,
        protected_snapshot={"experiments/x.json": "abc"},
        merge_time="T",
    )
    assert [e["scene_idx"] for e in merged_manifest["scenes"]] == [0, 1, 2, 3]
    assert merged_manifest["selected_scene_count"] == 4
    assert merged_manifest["source_manifest"]["sha256"] == _sha(all_path)
    assert merged_manifest["protected_mini_artifacts"] == {
        "experiments/x.json": "abc"
    }
    assert merged_manifest["merge_provenance"]["component_manifests"][
        "v2"
    ]["sha256"] == _sha(v2_path)

    v2_pre = {
        "kind": "heldout_val_preflight",
        "ok": True,
        "data_root": "/nonexistent-nuscenes-test",
        "version": "v1.0-trainval",
        "metadata_dir": "/data/nuscenes/v1.0-trainval",
        "n_scenes": 2,
        "scene_names": ["scene-0001", "scene-0002"],
        "metadata_ok": True,
        "maps_ok": True,
        "scenes_ok": True,
        "missing_metadata_files": [],
        "missing_map_files": [],
        "scene_errors": [],
        "missing_camera_files": [],
        "missing_files": [],
        "incomplete_scenes": [],
        "n_samples_checked": 10,
        "n_camera_files_expected": 60,
        "n_camera_files_missing": 0,
    }
    rest_pre = dict(v2_pre)
    rest_pre = json.loads(json.dumps(v2_pre))
    rest_pre["scene_names"] = ["scene-0003", "scene-0004"]
    rest_pre["n_samples_checked"] = 20
    rest_pre["n_camera_files_expected"] = 120
    pre_path = tmp_path / "merged_preflight.json"
    _write_json(tmp_path / "v2" / "preflight.json", v2_pre)
    _write_json(tmp_path / "rest" / "preflight.json", rest_pre)
    merged_pre = mr.merge_preflight_payloads(
        v2_pre,
        rest_pre,
        merged_manifest=merged_manifest,
        merged_manifest_path=pre_path,
        merged_manifest_sha256="deadbeef",
        v2_path=tmp_path / "v2" / "preflight.json",
        rest_path=tmp_path / "rest" / "preflight.json",
        source_provenance={},
        merge_time="T",
    )
    # The helper hashes preflight source files; provide them for this unit test.
    assert merged_pre["n_scenes"] == 4
    assert merged_pre["scene_names"] == names
    assert merged_pre["n_samples_checked"] == 30
    assert merged_pre["n_camera_files_expected"] == 180
    assert merged_pre["manifest"]["sha256"] == "deadbeef"


def test_merge_safe_path_guards(tmp_path):
    v2 = tmp_path / "v2"
    rest = tmp_path / "rest"
    (v2 / "primary_risk").mkdir(parents=True)
    (rest / "primary_risk").mkdir(parents=True)
    _write_json(v2 / "manifest.json", {})
    _write_json(rest / "manifest.json", {})
    source_path = tmp_path / "source.json"
    _write_json(source_path, _source_manifest(["scene-0001"]))
    with pytest.raises(mr.MergeError, match="overlapping"):
        mr.merge_all(
            v2_dir=v2,
            rest_dir=rest,
            all_source_manifest=source_path,
            out_dir=v2 / "out",
            dry_run=True,
        )
    # Missing all-source is reported before writing.
    with pytest.raises(FileNotFoundError):
        mr.merge_all(
            v2_dir=v2,
            rest_dir=rest,
            all_source_manifest=tmp_path / "missing.json",
            out_dir=tmp_path / "out150",
            dry_run=True,
        )
