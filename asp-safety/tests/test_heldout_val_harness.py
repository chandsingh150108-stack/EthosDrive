"""CPU-only tests for the Stage-3 held-out nuScenes validation harness."""

import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import extract_windows_s36 as ew  # noqa: E402
import gate_a_s37 as gate  # noqa: E402
import heldout_val_harness as hv  # noqa: E402
import migrate_contexts_s37 as mig  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _make_fake_dataset(tmp_path: Path):
    data_root = tmp_path / "data"
    version = "v1.0-trainval"
    metadata_dir = data_root / version
    metadata_dir.mkdir(parents=True)

    # Deliberately order metadata by idx different from scene-name sorting.
    scene_order = [
        ("scene-0003", "tok-0003"),
        ("scene-0001", "tok-0001"),
        ("scene-0002", "tok-0002"),
        ("scene-0004", "tok-0004"),
    ]
    scenes_meta = []
    samples = []
    sample_data = []
    for idx, (name, token) in enumerate(scene_order):
        sample_token = f"sample-{name}"
        scenes_meta.append(
            {
                "token": token,
                "log_token": f"log-{idx}",
                "nbr_samples": 1,
                "first_sample_token": sample_token,
                "last_sample_token": sample_token,
                "name": name,
                "description": f"fake {name}",
            }
        )
        samples.append(
            {
                "token": sample_token,
                "timestamp": 1000 + idx,
                "prev": "",
                "next": "",
                "scene_token": token,
            }
        )
        for cam in hv.CAMERAS:
            rel = f"samples/{cam}/{name}_{cam}.jpg"
            cam_path = data_root / rel
            cam_path.parent.mkdir(parents=True, exist_ok=True)
            cam_path.write_bytes(b"fake-jpeg-bytes")
            sample_data.append(
                {
                    "token": f"sd-{name}-{cam}",
                    "sample_token": sample_token,
                    "is_key_frame": True,
                    "filename": rel,
                    "calibrated_sensor_token": "cal",
                }
            )
    for table in hv.METADATA_TABLES:
        if table == "scene":
            _write_json(metadata_dir / "scene.json", scenes_meta)
        elif table == "sample":
            _write_json(metadata_dir / "sample.json", samples)
        elif table == "sample_data":
            _write_json(metadata_dir / "sample_data.json", sample_data)
        else:
            _write_json(metadata_dir / f"{table}.json", [])

    for rel in hv.REQUIRED_MAP_FILES:
        map_path = data_root / rel
        map_path.parent.mkdir(parents=True, exist_ok=True)
        map_path.write_bytes(b"map-bytes")

    # Complete set intentionally shuffled; deterministic output must sort by idx.
    complete_names = ["scene-0002", "scene-0003"]
    source_manifest = tmp_path / "nuscenes_val_manifest.json"
    _write_json(
        source_manifest,
        {
            "schema_version": 1,
            "official_val": {
                "split_source": "nuscenes.utils.splits.val",
                "total_val_scenes": 150,
                "complete_scene_count": len(complete_names),
                "incomplete_scene_count": 2,
                "complete_scenes": [
                    {
                        "scene_name": name,
                        "complete": True,
                        "valid_on_disk": 6,
                        "parts_with_members": [1],
                    }
                    for name in complete_names
                ],
                "complete_scene_names": complete_names,
            },
        },
    )
    return {
        "data_root": data_root,
        "version": version,
        "metadata_dir": metadata_dir,
        "source_manifest": source_manifest,
        "complete_names_by_idx": ["scene-0003", "scene-0002"],
    }


def _write_fake_manifest(tmp_path: Path, dataset: dict, name="manifest.json") -> Path:
    manifest = hv.build_heldout_manifest(
        dataset["data_root"],
        version=dataset["version"],
        source_manifest=dataset["source_manifest"],
    )
    out = tmp_path / "val_holdout" / name
    hv.write_manifest(manifest, out)
    return out


def test_manifest_selection_order_and_determinism(tmp_path):
    ds = _make_fake_dataset(tmp_path)
    manifest = hv.build_heldout_manifest(
        ds["data_root"],
        version=ds["version"],
        source_manifest=ds["source_manifest"],
        agent_rank="risk",
    )
    names = [s["scene_name"] for s in manifest["scenes"]]
    assert names == ds["complete_names_by_idx"]
    assert [s["scene_idx"] for s in manifest["scenes"]] == [0, 2]
    assert [s["scene_token"] for s in manifest["scenes"]] == [
        "tok-0003",
        "tok-0002",
    ]
    assert all(s["complete"] is True for s in manifest["scenes"])
    assert all(s["nbr_samples"] == 1 for s in manifest["scenes"])
    assert all(
        s["expected_camera_images"] == 6 for s in manifest["scenes"]
    )
    assert manifest["official_val_count"] == 150
    assert manifest["complete_scene_count_available"] == 2
    assert manifest["selected_scene_count"] == 2
    assert manifest["agent_rank"] == "risk"
    assert manifest["window_policy"] == {
        "sample_stride": 16,
        "max_windows_per_scene": 2,
        "rationale": hv.WINDOW_POLICY_RATIONALE,
    }
    assert "anchor 4" in manifest["window_policy"]["rationale"]
    assert "overlap" in manifest["window_policy"]["rationale"]
    assert manifest["data_root"] == str(ds["data_root"].resolve())
    assert manifest["version"] == ds["version"]
    assert manifest["git_sha"] is not None
    assert isinstance(manifest["git_dirty"], bool)
    assert manifest["protected_mini_artifacts"]
    assert any(
        key == "experiments/warm_windows_s36.json"
        for key in manifest["protected_mini_artifacts"]
    )

    again = hv.build_heldout_manifest(
        ds["data_root"],
        version=ds["version"],
        source_manifest=ds["source_manifest"],
        agent_rank="risk",
    )
    assert again["scenes"] == manifest["scenes"]

    capped = hv.build_heldout_manifest(
        ds["data_root"],
        version=ds["version"],
        source_manifest=ds["source_manifest"],
        max_scenes=1,
    )
    assert [s["scene_name"] for s in capped["scenes"]] == ["scene-0003"]
    assert capped["complete_scene_count_available"] == 2
    assert capped["selected_scene_count"] == 1
    assert capped["max_scenes"] == 1
    with pytest.raises(ValueError):
        hv.build_heldout_manifest(
            ds["data_root"],
            version=ds["version"],
            source_manifest=ds["source_manifest"],
            max_scenes=0,
        )

    # Simulate a regenerated manifest with all four scenes complete (150 later).
    source = json.loads(ds["source_manifest"].read_text(encoding="utf-8"))
    all_names = ["scene-0001", "scene-0002", "scene-0003", "scene-0004"]
    source["official_val"]["complete_scenes"] = [
        {"scene_name": name, "complete": True} for name in all_names
    ]
    source["official_val"]["complete_scene_names"] = all_names
    _write_json(ds["source_manifest"], source)
    all_manifest = hv.build_heldout_manifest(
        ds["data_root"],
        version=ds["version"],
        source_manifest=ds["source_manifest"],
    )
    assert [s["scene_name"] for s in all_manifest["scenes"]] == [
        "scene-0003",
        "scene-0001",
        "scene-0002",
        "scene-0004",
    ]
    assert all_manifest["complete_scene_count_available"] == 4

    out = tmp_path / "cli_out" / "manifest.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = hv.main(
            [
                "manifest",
                "--data-root",
                str(ds["data_root"]),
                "--version",
                ds["version"],
                "--source-manifest",
                str(ds["source_manifest"]),
                "--out",
                str(out),
                "--max-scenes",
                "2",
                "--agent-rank",
                "risk",
            ]
        )
    assert rc == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert len(written["scenes"]) == 2
    assert written["max_scenes"] == 2


def test_preflight_fake_metadata_files_and_missing_report(tmp_path):
    ds = _make_fake_dataset(tmp_path)
    manifest_path = _write_fake_manifest(tmp_path, ds)
    manifest_bytes = manifest_path.read_bytes()

    report = hv.run_preflight(manifest_path, repo_root=ROOT)
    assert report["ok"] is True
    assert report["n_scenes"] == 2
    assert report["scene_names"] == ["scene-0003", "scene-0002"]
    assert report["metadata_ok"] is True
    assert report["maps_ok"] is True
    assert report["scenes_ok"] is True
    assert report["n_samples_checked"] == 2
    assert report["n_camera_files_expected"] == 12
    assert report["n_camera_files_missing"] == 0
    assert report["missing_files"] == []
    assert report["incomplete_scenes"] == []
    # Preflight is read-only by default (does not overwrite manifest/outputs).
    assert manifest_path.read_bytes() == manifest_bytes

    missing_rel = "samples/CAM_FRONT/scene-0003_CAM_FRONT.jpg"
    (ds["data_root"] / missing_rel).unlink()
    report2 = hv.run_preflight(manifest_path, repo_root=ROOT)
    assert report2["ok"] is False
    assert report2["scenes_ok"] is False
    assert report2["n_camera_files_missing"] == 1
    assert missing_rel in report2["missing_files"]
    assert report2["incomplete_scenes"] == ["scene-0003"]
    assert manifest_path.read_bytes() == manifest_bytes

    report_path = tmp_path / "preflight_report.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = hv.main(
            [
                "preflight",
                "--manifest",
                str(manifest_path),
                "--data-root",
                str(ds["data_root"]),
                "--version",
                ds["version"],
                "--report",
                str(report_path),
            ]
        )
    assert rc == 1
    assert json.loads(report_path.read_text(encoding="utf-8"))["ok"] is False
    assert manifest_path.read_bytes() == manifest_bytes

    # Missing metadata/maps are reported too, and report cannot overwrite manifest.
    with pytest.raises(hv.ProtectedPathError):
        hv.run_preflight(
            manifest_path, repo_root=ROOT, report_path=manifest_path
        )


def test_path_guard_refuses_protected_mini_outputs(tmp_path):
    protected = [
        "experiments/warm_windows_s36.json",
        "experiments/warm_windows_s36_frame_s37.json",
        "experiments/warm_contexts_s34.json",
        "experiments/warm_contexts_s34_frame_s37.json",
        "experiments/warm_multimodal_s35.json",
        "experiments/gate_a_s37.json",
        "experiments/gate_a_s37.md",
        "experiments/frame_migration_s37.json",
        "experiments/frame_migration_s37.md",
        "experiments/windowed_eval_s37.md",
        "experiments/stl_baseline_s38.json",
        "experiments/latency_distribution_s38.json",
        "experiments/replay_warm_windowed_s37.json",
    ]
    for rel in protected:
        with pytest.raises(hv.ProtectedPathError):
            hv.guard_output_path(ROOT / rel)
        with pytest.raises(hv.ProtectedPathError):
            hv.guard_output_path(rel)
    with pytest.raises(hv.ProtectedPathError):
        hv.guard_output_path("experiments/archived_results/any.json")

    # Held-out outputs, including warm_* names inside val_holdout, are allowed.
    allowed = [
        tmp_path / "val_holdout" / "warm_contexts_raw.json",
        "experiments/val_holdout/primary_risk/warm_calibration.json",
        "experiments/val_holdout/baselines/stl_baseline.json",
    ]
    for path in allowed:
        resolved = hv.guard_output_path(path)
        assert isinstance(resolved, Path)

    snapshot = hv.protected_mini_snapshot()
    assert "experiments/warm_windows_s36.json" in snapshot
    assert (
        snapshot["experiments/warm_windows_s36.json"]
        == _sha(ROOT / "experiments/warm_windows_s36.json")
    )

    # Guard also works on a fake repo root with a protected warm_* file.
    fake_root = tmp_path / "repo"
    exp = fake_root / "experiments"
    exp.mkdir(parents=True)
    protected_file = exp / "warm_windows_s36.json"
    protected_file.write_text("{}", encoding="utf-8")
    with pytest.raises(hv.ProtectedPathError):
        hv.guard_output_path(
            "experiments/warm_windows_s36.json", repo_root=fake_root
        )
    with pytest.raises(hv.ProtectedPathError):
        hv.guard_output_path(
            "experiments/warm_anything.json", repo_root=fake_root
        )


def test_extract_scene_name_index_selection(tmp_path):
    ds = _make_fake_dataset(tmp_path)
    heldout_manifest = _write_fake_manifest(tmp_path, ds)

    assert ew.parse_scene_indices("3, 1, 1") == [1, 3]
    for bad in ("", "x", "-1"):
        with pytest.raises(ValueError):
            ew.parse_scene_indices(bad)

    assert ew.load_scene_indices_from_manifest(heldout_manifest) == [0, 2]
    assert (
        ew.load_scene_indices_from_manifest(
            ds["source_manifest"],
            metadata_scene_path=ds["metadata_dir"] / "scene.json",
        )
        == [0, 2]
    )

    class _FakeLoader:
        num_scenes = 4

    loader = _FakeLoader()
    assert ew.select_extract_scenes(loader) == [0, 1, 2, 3]
    assert ew.select_extract_scenes(loader, scenes="3,1") == [1, 3]
    assert ew.select_extract_scenes(loader, manifest=heldout_manifest) == [0, 2]
    with pytest.raises(ValueError):
        ew.select_extract_scenes(loader, scenes="9")
    with pytest.raises(ValueError):
        ew.select_extract_scenes(
            loader, scenes="1", manifest=heldout_manifest
        )


def test_cli_parameterization_defaults_and_explicit_outputs(tmp_path):
    # migrate_contexts_s37 defaults preserved.
    mp = mig.build_parser().parse_args([])
    assert mp.contexts == str(mig.CONTEXTS)
    assert mp.windows == str(mig.WINDOWS)
    assert mp.out_contexts == str(mig.OUT_CONTEXTS)
    assert mp.out_windows == str(mig.OUT_WINDOWS)
    assert mp.out_ledger == str(mig.OUT_LEDGER)
    assert mp.out_md == str(mig.OUT_MD)
    assert mp.data_dir == str(mig.DEFAULT_DATA)
    assert mp.version == "v1.0-mini"
    assert mp.skip_contexts is False
    assert mp.skip_windows is False
    explicit = mig.build_parser().parse_args(
        [
            "--contexts",
            "a.json",
            "--windows",
            "b.json",
            "--out-contexts",
            "c.json",
            "--out-windows",
            "d.json",
            "--out-ledger",
            "e.json",
            "--out-md",
            "f.md",
            "--skip-contexts",
            "--skip-windows",
        ]
    )
    assert explicit.out_contexts == "c.json"
    assert explicit.out_windows == "d.json"
    assert explicit.skip_contexts and explicit.skip_windows

    # Explicit migrate CLI writes only to the supplied paths.
    fake_data = tmp_path / "mini_meta"
    meta_dir = fake_data / "v1.0-trainval"
    meta_dir.mkdir(parents=True)
    _write_json(
        meta_dir / "scene.json",
        [
            {
                "token": "scene-tok",
                "name": "scene-0001",
                "nbr_samples": 1,
                "first_sample_token": "s1",
                "last_sample_token": "s1",
            }
        ],
    )
    _write_json(meta_dir / "sample.json", [{"token": "s1", "next": ""}])
    _write_json(
        meta_dir / "sample_data.json",
        [
            {
                "token": "sd1",
                "sample_token": "s1",
                "calibrated_sensor_token": "cal1",
                "is_key_frame": True,
                "filename": "samples/LIDAR_TOP/s1.pcd",
            }
        ],
    )
    _write_json(
        meta_dir / "calibrated_sensor.json",
        [
            {
                "token": "cal1",
                "translation": [0.5, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
            }
        ],
    )
    contexts_in = tmp_path / "contexts_raw.json"
    _write_json(
        contexts_in,
        {
            "meta": {},
            "scenes": {
                "0": {
                    "pred_traj": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                    "gt_traj": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                }
            },
        },
    )
    ctx_before = contexts_in.read_bytes()
    out_ctx = tmp_path / "holdout" / "ctx_frame.json"
    out_ledger = tmp_path / "holdout" / "migration.json"
    out_md = tmp_path / "holdout" / "migration.md"
    with contextlib.redirect_stdout(io.StringIO()):
        mig.main(
            [
                "--data-dir",
                str(fake_data),
                "--version",
                "v1.0-trainval",
                "--contexts",
                str(contexts_in),
                "--out-contexts",
                str(out_ctx),
                "--out-ledger",
                str(out_ledger),
                "--out-md",
                str(out_md),
                "--skip-windows",
            ]
        )
    assert out_ctx.is_file()
    assert out_ledger.is_file()
    assert out_md.is_file()
    assert contexts_in.read_bytes() == ctx_before
    migrated = json.loads(out_ctx.read_text(encoding="utf-8"))
    assert migrated["scenes"]["0"]["pred_traj"][0] == [0.0, 0.0]

    # gate_a_s37 defaults preserved.
    gp = gate.build_parser().parse_args([])
    assert gp.raw == str(gate.RAW)
    assert gp.frame == str(gate.FRAME)
    assert gp.out == str(gate.OUT)
    assert gp.md == str(gate.MD)
    gp_explicit = gate.build_parser().parse_args(
        ["--out", "a.json", "--md", "b.md"]
    )
    assert gp_explicit.out == "a.json" and gp_explicit.md == "b.md"

    # Explicit gate CLI writes only to supplied output paths.
    import numpy as np
    from data_loader import build_context_dump

    pred = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        dtype=np.float32,
    )
    context = build_context_dump(pred, pred, {}, {"lanes": {}})
    gate_raw = tmp_path / "gate_raw.json"
    gate_frame = tmp_path / "gate_frame.json"
    gate_payload = {"meta": {}, "scenes": {"0": context}}
    _write_json(gate_raw, gate_payload)
    _write_json(gate_frame, gate_payload)
    gate_out = tmp_path / "gate_holdout" / "gate_a.json"
    gate_md = tmp_path / "gate_holdout" / "gate_a.md"
    with contextlib.redirect_stdout(io.StringIO()):
        gate.main(
            [
                "--raw",
                str(gate_raw),
                "--frame",
                str(gate_frame),
                "--out",
                str(gate_out),
                "--md",
                str(gate_md),
                "--engines",
                "heuristic",
                "--rules-dir",
                str(ROOT / "rules"),
            ]
        )
    assert gate_out.is_file() and gate_md.is_file()
    assert "gate_a_s37" in json.loads(
        gate_out.read_text(encoding="utf-8")
    )["kind"]

    # extract_windows_s36 defaults and flags preserved/added.
    ep = ew.build_parser().parse_args([])
    assert ep.out == str(ew.DEFAULT_OUT)
    assert ep.version == "v1.0-mini"
    assert ep.agent_rank == "insertion"
    assert ep.max_agents == 20
    assert ep.scenes is None and ep.manifest is None
    ep_explicit = ew.build_parser().parse_args(
        [
            "--agent-rank",
            "risk",
            "--max-agents",
            "12",
            "--manifest",
            "m.json",
            "--out",
            "o.json",
        ]
    )
    assert ep_explicit.agent_rank == "risk"
    assert ep_explicit.max_agents == 12
    assert ep_explicit.manifest == "m.json"
    assert ep_explicit.scenes is None


def test_stage_commands_profiles_and_path_guard(tmp_path):
    ds = _make_fake_dataset(tmp_path)
    manifest_path = _write_fake_manifest(tmp_path, ds)
    out_dir = tmp_path / "stage_out"
    payload = hv.build_stage_commands(
        manifest_path,
        out_dir=out_dir,
        python_executable="/tmp/env/python",
        groups=["primary", "insertion", "baseline"],
        repo_root=ROOT,
    )
    assert payload["scene_indices"] == [0, 2]
    assert payload["scene_count"] == 2
    assert payload["window_policy"] == {
        "sample_stride": 16,
        "max_windows_per_scene": 2,
        "rationale": hv.WINDOW_POLICY_RATIONALE,
    }
    names = {c["name"] for c in payload["commands"]}
    assert "preflight" in names
    assert "primary_warm_calibration" in names
    assert "insertion_warm_calibration" in names
    assert "same_code_stl_smt_micp_baseline" in names

    out_root = str(out_dir.resolve())
    for cmd in payload["commands"]:
        for out in cmd["outputs"]:
            assert out.startswith(out_root)
            assert Path(out).name not in {
                "warm_windows_s36.json",
                "warm_contexts_s34.json",
            }
        assert cmd["argv"][0] == "/tmp/env/python"

    primary = [c for c in payload["commands"] if c["group"] == "primary"]
    insertion = [
        c for c in payload["commands"] if c["group"] == "insertion"
    ]
    assert all(c["agent_rank"] == "risk" for c in primary)
    assert all(c["agent_rank"] == "insertion" for c in insertion)

    extract_primary = next(
        c for c in primary if c["name"] == "primary_extract_windows"
    )
    assert "--manifest" in extract_primary["argv"]
    assert "--agent-rank" in extract_primary["argv"]
    assert extract_primary["argv"][
        extract_primary["argv"].index("--agent-rank") + 1
    ] == "risk"
    assert extract_primary["argv"][
        extract_primary["argv"].index("--stride") + 1
    ] == "16"
    assert extract_primary["argv"][
        extract_primary["argv"].index("--max-windows-per-scene") + 1
    ] == "2"

    migrate_ctx = next(
        c
        for c in primary
        if c["name"] == "primary_migrate_warm_contexts"
    )
    assert "--skip-windows" in migrate_ctx["argv"]
    assert "--out-contexts" in migrate_ctx["argv"]
    assert "--out-ledger" in migrate_ctx["argv"]
    assert "--out-md" in migrate_ctx["argv"]
    migrate_win = next(
        c for c in primary if c["name"] == "primary_migrate_windows"
    )
    assert "--skip-contexts" in migrate_win["argv"]
    gate_cmd = next(c for c in primary if c["name"] == "primary_gate_a")
    assert "--out" in gate_cmd["argv"] and "--md" in gate_cmd["argv"]

    baseline = [
        c for c in payload["commands"] if c["group"] == "baseline"
    ]
    assert len(baseline) == 1
    assert baseline[0]["argv"][1].endswith("stl_baseline.py")
    assert "--frame" in baseline[0]["argv"]

    # Dry-run executes nothing and creates no output directories.
    dry = hv.execute_commands(payload, dry_run=True, repo_root=ROOT)
    assert dry["dry_run"] is True
    assert dry["n_commands"] == len(payload["commands"])
    assert not out_dir.exists()

    # Commands --out writes guarded JSON; protected target is refused.
    commands_out = tmp_path / "commands.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = hv.main(
            [
                "commands",
                "--manifest",
                str(manifest_path),
                "--out-dir",
                str(out_dir),
                "--python",
                "/tmp/env/python",
                "--out",
                str(commands_out),
            ]
        )
    assert rc == 0
    assert json.loads(commands_out.read_text(encoding="utf-8"))["kind"] == (
        "heldout_val_stage3_commands"
    )
    with pytest.raises(hv.ProtectedPathError):
        hv._write_text_guarded(
            ROOT / "experiments" / "warm_windows_s36.json",
            "{}",
            repo_root=ROOT,
        )


def test_window_policy_cli_defaults_and_overrides(tmp_path):
    parser = hv.build_parser()
    for argv in (
        ["manifest"],
        ["commands"],
        ["run"],
    ):
        args = parser.parse_args(argv)
        assert args.window_stride == 16
        assert args.window_max_per_scene == 2

    ds = _make_fake_dataset(tmp_path)
    manifest_overridden = hv.build_heldout_manifest(
        ds["data_root"],
        version=ds["version"],
        source_manifest=ds["source_manifest"],
        window_stride=12,
        window_max_per_scene=4,
    )
    assert manifest_overridden["window_policy"] == {
        "sample_stride": 12,
        "max_windows_per_scene": 4,
        "rationale": hv.WINDOW_POLICY_RATIONALE,
    }
    with pytest.raises(ValueError):
        hv.build_heldout_manifest(
            ds["data_root"],
            version=ds["version"],
            source_manifest=ds["source_manifest"],
            window_stride=0,
        )
    with pytest.raises(ValueError):
        hv.build_heldout_manifest(
            ds["data_root"],
            version=ds["version"],
            source_manifest=ds["source_manifest"],
            window_max_per_scene=0,
        )

    # Manifest CLI override is recorded in the manifest window_policy.
    manifest_out = tmp_path / "override_manifest.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = hv.main(
            [
                "manifest",
                "--data-root",
                str(ds["data_root"]),
                "--version",
                ds["version"],
                "--source-manifest",
                str(ds["source_manifest"]),
                "--out",
                str(manifest_out),
                "--window-stride",
                "24",
                "--window-max-per-scene",
                "3",
            ]
        )
    assert rc == 0
    written = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert written["window_policy"]["sample_stride"] == 24
    assert written["window_policy"]["max_windows_per_scene"] == 3

    out_dir = tmp_path / "stage_out"
    # build_stage_commands picks up manifest window_policy when not overridden.
    from_manifest = hv.build_stage_commands(
        manifest_out,
        out_dir=out_dir,
        python_executable="/tmp/env/python",
        groups=["primary"],
        repo_root=ROOT,
    )
    assert from_manifest["window_policy"]["sample_stride"] == 24
    assert from_manifest["window_policy"]["max_windows_per_scene"] == 3
    extract_manifest = next(
        c for c in from_manifest["commands"]
        if c["name"] == "primary_extract_windows"
    )
    assert extract_manifest["argv"][
        extract_manifest["argv"].index("--stride") + 1
    ] == "24"
    assert extract_manifest["argv"][
        extract_manifest["argv"].index("--max-windows-per-scene") + 1
    ] == "3"

    # Explicit build_stage_commands overrides take precedence.
    explicit = hv.build_stage_commands(
        manifest_out,
        out_dir=out_dir,
        python_executable="/tmp/env/python",
        groups=["insertion"],
        repo_root=ROOT,
        window_stride=8,
        window_max_per_scene=1,
    )
    assert explicit["window_policy"]["sample_stride"] == 8
    assert explicit["window_policy"]["max_windows_per_scene"] == 1
    extract_explicit = next(
        c for c in explicit["commands"]
        if c["name"] == "insertion_extract_windows"
    )
    assert extract_explicit["argv"][
        extract_explicit["argv"].index("--stride") + 1
    ] == "8"
    assert extract_explicit["argv"][
        extract_explicit["argv"].index("--max-windows-per-scene") + 1
    ] == "1"

    # Commands CLI overrides propagate to commands metadata and argv.
    commands_out = tmp_path / "override_commands.json"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = hv.main(
            [
                "commands",
                "--manifest",
                str(manifest_out),
                "--out-dir",
                str(out_dir),
                "--python",
                "/tmp/env/python",
                "--groups",
                "primary",
                "--out",
                str(commands_out),
                "--window-stride",
                "20",
                "--window-max-per-scene",
                "5",
            ]
        )
    assert rc == 0
    payload = json.loads(commands_out.read_text(encoding="utf-8"))
    assert payload["window_policy"]["sample_stride"] == 20
    assert payload["window_policy"]["max_windows_per_scene"] == 5
    extract_cli = next(
        c for c in payload["commands"]
        if c["name"] == "primary_extract_windows"
    )
    assert extract_cli["argv"][extract_cli["argv"].index("--stride") + 1] == "20"
    assert extract_cli["argv"][
        extract_cli["argv"].index("--max-windows-per-scene") + 1
    ] == "5"

    # Run CLI dry-run accepts overrides without executing anything.
    run_out = tmp_path / "dry_run_out"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = hv.main(
            [
                "run",
                "--manifest",
                str(manifest_out),
                "--out-dir",
                str(run_out),
                "--groups",
                "primary",
                "--dry-run",
                "--window-stride",
                "20",
                "--window-max-per-scene",
                "5",
            ]
        )
    assert rc == 0
    dry = json.loads(buf.getvalue())
    assert dry["dry_run"] is True
    extract_run = next(
        c for c in dry["commands"]
        if c["name"] == "primary_extract_windows"
    )
    assert extract_run["argv"][extract_run["argv"].index("--stride") + 1] == "20"
    assert extract_run["argv"][
        extract_run["argv"].index("--max-windows-per-scene") + 1
    ] == "5"
    assert not run_out.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
