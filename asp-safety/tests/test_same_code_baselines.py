"""CPU-only tests for Stage 2 same-code baseline matrix plumbing.

Covers:
- STL/SMT/MICP baseline imports and bridge adapter behavior (no CARLA/GPU)
- six-engine CLI choices and lane plan-engine support
- matrix config validation, dry-run, resume, and provenance manifest
- carla_metrics aggregation across all six engines including no-shield off
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXPERIMENTS = ROOT / "experiments"
for _p in (str(SRC), str(EXPERIMENTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # CARLA bindings are optional for CPU-only tests.
    import carla  # noqa: F401
except ImportError:
    sys.modules["carla"] = types.ModuleType("carla")

import carla_bridge  # noqa: E402
import carla_metrics  # noqa: E402
import run_closed_loop  # noqa: E402
import run_matrix  # noqa: E402
from carla_bridge import (  # noqa: E402
    BASELINE_ENGINES,
    BaselineCorrectorAdapter,
    BridgeConfig,
    CarlaBridge,
    _baseline_meta,
)
from micp import MICPRepairer, micp_available  # noqa: E402
from smt import SMTRepairer, smt_available  # noqa: E402
from stl import STLRepairer  # noqa: E402

SIX_ENGINES = ["off", "heuristic", "qp", "stl", "smt", "micp"]


class _DummyChecker:
    def check(self, *args, **kwargs):
        return True, []

    def get_safe_trajectory(self, *args, **kwargs):
        return None


class _FakeRepairer:
    def __init__(self, delta=1.0, shape=None):
        self.delta = delta
        self.shape = shape
        self.calls = []

    def repair(self, points, agents=None, map_data=None):
        self.calls.append((np.asarray(points).copy(), agents, map_data))
        pts = np.asarray(points, dtype=float)
        if self.shape is not None:
            out = np.zeros(self.shape, dtype=float)
        else:
            out = pts.copy()
            out[1:, 1] += self.delta
        return {
            "points": out,
            "status": "sat",
            "iterations": 1,
            "solve_ms": 0.5,
            "fixed": True,
            "nested": {"ignored": 1},
        }


def test_baseline_repairer_imports_and_availability_flags():
    assert STLRepairer is not None
    assert SMTRepairer is not None
    assert MICPRepairer is not None
    assert isinstance(smt_available(), bool)
    assert isinstance(micp_available(), bool)
    assert set(BASELINE_ENGINES) == {"stl", "smt", "micp"}


def test_baseline_adapter_reports_result_metadata_and_changes():
    traj = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]], dtype=float)
    repairer = _FakeRepairer(delta=1.0)
    adapter = BaselineCorrectorAdapter("fake", repairer)

    out, applied = adapter.correct(
        traj, other_vehicles=[], map_data={"lanes": {}}
    )
    assert out.shape == traj.shape
    assert np.allclose(out[1:, 1], 1.0)
    assert applied == [{"rule": "fake_repair"}]
    assert len(repairer.calls) == 1
    assert adapter.last_result is not None
    meta = _baseline_meta(adapter.last_result)
    assert meta == {
        "status": "sat",
        "iterations": 1,
        "solve_ms": 0.5,
        "fixed": True,
    }
    json.dumps(meta)

    unchanged = BaselineCorrectorAdapter("fake", _FakeRepairer(delta=0.0))
    out2, applied2 = unchanged.correct(traj, other_vehicles=[], map_data={})
    assert np.allclose(out2, traj)
    assert applied2 == []


def test_baseline_adapter_rejects_shape_mismatch():
    traj = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=float)
    adapter = BaselineCorrectorAdapter(
        "fake", _FakeRepairer(shape=(3, 2))
    )
    with pytest.raises(RuntimeError, match="returned shape"):
        adapter.correct(traj, other_vehicles=[], map_data={})


def test_baseline_adapter_with_real_stl_repairer():
    traj = np.array([[0.0, 0.0], [15.0, 0.0], [30.0, 0.0], [45.0, 0.0]])
    adapter = BaselineCorrectorAdapter(
        "stl", STLRepairer(max_iters=2, step_m=1.0)
    )
    out, applied = adapter.correct(traj, other_vehicles=[], map_data={})
    assert out.shape == traj.shape
    assert adapter.last_result is not None
    assert "points" in adapter.last_result
    meta = _baseline_meta(adapter.last_result)
    assert meta is not None
    assert "points" not in meta
    json.dumps(meta)
    assert applied in ([], [{"rule": "stl_repair"}])


def test_bridge_builds_all_baseline_correctors_without_carla():
    bridge = CarlaBridge(BridgeConfig(device="cpu"))
    bridge.checker = _DummyChecker()
    correctors = bridge._build_correctors()
    for engine in BASELINE_ENGINES:
        assert engine in correctors
        assert isinstance(correctors[engine], BaselineCorrectorAdapter)
        assert correctors[engine].name == engine


def test_run_closed_loop_parser_supports_six_engines_and_lane_plan():
    parser = run_closed_loop.build_parser()
    assert list(run_closed_loop.ENGINES) == SIX_ENGINES
    for engine in SIX_ENGINES:
        args = parser.parse_args(
            ["--engine", engine, "--plan-engine", "lane", "--scenario", "S1"]
        )
        assert args.engine == engine
        assert args.plan_engine == "lane"
    args = parser.parse_args([])
    assert args.engine == "off"
    assert args.plan_engine == "neural"
    with pytest.raises(SystemExit):
        parser.parse_args(["--engine", "bogus"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--plan-engine", "bogus"])


def test_matrix_engine_and_config_validation():
    assert list(run_matrix.ENGINES) == SIX_ENGINES
    assert run_matrix.parse_engines(",".join(SIX_ENGINES)) == SIX_ENGINES
    assert run_matrix.parse_seeds("4,5,6") == [4, 5, 6]
    assert run_matrix.parse_scenarios("S1,S2,S3,S4,S5") == [
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
    ]
    with pytest.raises(ValueError, match="unknown engine"):
        run_matrix.parse_engines("off,bogus")
    with pytest.raises(ValueError, match="empty"):
        run_matrix.parse_engines(" , ")
    with pytest.raises(ValueError, match="unknown scenario"):
        run_matrix.parse_scenarios("S1,S9")
    with pytest.raises(ValueError, match="invalid seed"):
        run_matrix.parse_seeds("4,x")

    cfg = run_matrix.validate_config(
        [4, 5, 6],
        ["S1", "S2"],
        SIX_ENGINES,
        plan_engine="lane",
        nav_cmd="right",
        max_distance=600,
        max_minutes=6,
    )
    assert cfg["seeds"] == [4, 5, 6]
    assert cfg["engines"] == SIX_ENGINES
    assert cfg["plan_engine"] == "lane"
    with pytest.raises(ValueError, match="unknown plan engine"):
        run_matrix.validate_config([1], ["S1"], ["off"], plan_engine="bad")
    with pytest.raises(ValueError, match="positive"):
        run_matrix.validate_config([1], ["S1"], ["off"], max_minutes=0)


def test_matrix_dry_run_prints_commands_without_writes(tmp_path, capsys):
    log_dir = tmp_path / "dry_runs"
    rc = run_matrix.main(
        [
            "--seeds",
            "4",
            "--scenarios",
            "S1,S2",
            "--engines",
            "off,stl,smt,micp",
            "--plan-engine",
            "lane",
            "--log-dir",
            str(log_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Running 8 experiments" in out
    assert out.count("RUN:") == 8
    assert "--engine stl" in out
    assert "--plan-engine lane" in out
    assert not log_dir.exists()


def test_matrix_dry_run_rejects_invalid_engine(tmp_path):
    with pytest.raises(SystemExit) as exc:
        run_matrix.main(
            [
                "--engines",
                "off,not_an_engine",
                "--log-dir",
                str(tmp_path / "x"),
                "--dry-run",
            ]
        )
    assert exc.value.code == 2


def _write_run_json(
    directory: Path,
    scenario,
    seed,
    engine,
    status="distance_reached",
    *,
    name=None,
    rows=None,
    config=None,
):
    payload = {
        "scenario": scenario,
        "seed": seed,
        "engine": engine,
        "status": status,
        "collided": False,
        "sim_km": 0.5,
        "replans": len(rows or []),
        "frame_drops": 0,
        "rows": rows if rows is not None else [],
        "config": config
        if config is not None
        else {
            "plan_engine": "lane",
            "nav_cmd": "right",
            "max_distance_m": 600.0,
            "max_minutes": 6.0,
        },
    }
    path = directory / (
        name or f"{scenario}_{seed}_{engine}_20260101_000000.json"
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_matrix_resume_detection_and_validation(tmp_path):
    log_dir = tmp_path / "runs"
    log_dir.mkdir()
    valid = _write_run_json(log_dir, "S1", 4, "off")
    _write_run_json(
        log_dir,
        "S1",
        4,
        "stl",
        config={
            "plan_engine": "neural",
            "nav_cmd": "right",
            "max_distance_m": 600.0,
            "max_minutes": 6.0,
        },
    )
    (log_dir / "S1_4_qp_20260101_000000.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    (log_dir / "matrix_summary_123.json").write_text(
        json.dumps(
            {
                "seeds": [4],
                "scenarios": ["S1"],
                "engines": ["off"],
                "results": [],
            }
        ),
        encoding="utf-8",
    )

    found = run_matrix.find_completed_run(
        log_dir,
        "S1",
        4,
        "off",
        plan_engine="lane",
        nav_cmd="right",
        max_distance=600,
        max_minutes=6,
    )
    assert found == valid
    assert (
        run_matrix.find_completed_run(
            log_dir,
            "S1",
            4,
            "stl",
            plan_engine="lane",
            nav_cmd="right",
            max_distance=600,
            max_minutes=6,
        )
        is None
    )
    assert run_matrix.find_completed_run(log_dir, "S1", 4, "qp") is None
    assert run_matrix.is_completed_run(
        log_dir / "matrix_summary_123.json", "S1", 4, "off"
    ) is False


def test_matrix_resume_skips_existing_and_writes_manifest(
    tmp_path, monkeypatch, capsys
):
    log_dir = tmp_path / "runs"
    log_dir.mkdir()
    existing = _write_run_json(log_dir, "S1", 4, "off")
    calls = []

    def fake_run_one(*args, **kwargs):
        calls.append((args, kwargs))
        return "S1_4_stl_new.json"

    monkeypatch.setattr(run_matrix, "run_one", fake_run_one)
    rc = run_matrix.main(
        [
            "--seeds",
            "4",
            "--scenarios",
            "S1",
            "--engines",
            "off,stl",
            "--plan-engine",
            "lane",
            "--log-dir",
            str(log_dir),
            "--resume",
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0][0][:3] == ("S1", 4, "stl")
    assert calls[0][0][3] == "lane"

    summaries = sorted(log_dir.glob("matrix_summary_*.json"))
    manifests = sorted(log_dir.glob("matrix_manifest_*.json"))
    assert len(summaries) == 1
    assert len(manifests) == 1

    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["seeds"] == [4]
    assert summary["scenarios"] == ["S1"]
    assert summary["engines"] == ["off", "stl"]
    statuses = {(r["scenario"], r["seed"], r["engine"]): r for r in summary["results"]}
    assert statuses[("S1", 4, "off")]["status"] == "skipped"
    assert statuses[("S1", 4, "off")]["output"] == existing.name
    assert statuses[("S1", 4, "stl")]["status"] == "completed"

    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    provenance = run_matrix.git_provenance()
    assert manifest["git_sha"] == provenance["git_sha"]
    assert manifest["git_branch"] == provenance["git_branch"]
    assert manifest["seeds"] == [4]
    assert manifest["engines"] == ["off", "stl"]
    assert manifest["config"]["plan_engine"] == "lane"
    assert manifest["resume"] is True
    assert manifest["dry_run"] is False
    out = capsys.readouterr().out
    assert "SKIP (existing)" in out
    assert "S1 seed=4 engine=stl: completed" in out


def test_matrix_default_behavior_does_not_skip_without_resume(
    tmp_path, monkeypatch
):
    log_dir = tmp_path / "runs"
    log_dir.mkdir()
    _write_run_json(log_dir, "S1", 4, "off")
    calls = []

    def fake_run_one(*args, **kwargs):
        calls.append(args)
        return "S1_4_off_new.json"

    monkeypatch.setattr(run_matrix, "run_one", fake_run_one)
    rc = run_matrix.main(
        [
            "--seeds",
            "4",
            "--scenarios",
            "S1",
            "--engines",
            "off",
            "--log-dir",
            str(log_dir),
        ]
    )
    assert rc == 0
    assert len(calls) == 1


def _metrics_run(
    scenario,
    seed,
    engine,
    status="distance_reached",
    collided=False,
    rows=None,
):
    if rows is None:
        if engine == "off":
            rows = [
                {
                    "safe_vs_plan_l2": 1.0,
                    "fix_flags": ["revert_to_plan"],
                    "violations": [],
                }
            ]
        else:
            rows = [
                {
                    "safe_vs_plan_l2": 0.5,
                    "fix_flags": [],
                    "violations": [{"rule": "speed"}],
                },
                {
                    "safe_vs_plan_l2": 0.0,
                    "fix_flags": ["already_safe_corrector_skipped"],
                    "violations": [],
                },
            ]
    return {
        "scenario": scenario,
        "seed": seed,
        "engine": engine,
        "status": status,
        "collided": collided,
        "sim_km": 0.5,
        "replans": len(rows),
        "frame_drops": 0,
        "rows": rows,
        "config": {"plan_engine": "lane"},
    }


def test_carla_metrics_aggregates_six_engines_and_off_zero_intervention(
    tmp_path, capsys
):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    statuses = {
        "off": ("stalled", True),
        "heuristic": ("distance_reached", False),
        "qp": ("wall_cap", False),
        "stl": ("distance_reached", False),
        "smt": ("wall_cap", False),
        "micp": ("distance_reached", False),
    }
    for i, engine in enumerate(SIX_ENGINES):
        status, collided = statuses[engine]
        payload = _metrics_run(
            f"S{i + 1}", 4, engine, status=status, collided=collided
        )
        path = runs_dir / f"S{i + 1}_4_{engine}_20260101_000000.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

    # Non-run JSONs and corrupt files must be ignored.
    (runs_dir / "matrix_summary_1.json").write_text(
        json.dumps({"seeds": [4], "results": []}), encoding="utf-8"
    )
    (runs_dir / "matrix_manifest_1.json").write_text(
        json.dumps({"git_sha": "abc", "config": {}}), encoding="utf-8"
    )
    (runs_dir / "broken.json").write_text("{bad", encoding="utf-8")

    out_path = tmp_path / "metrics.json"
    rc = carla_metrics.main(
        ["--runs", str(runs_dir / "*.json"), "--out", str(out_path)]
    )
    assert rc == 0
    summary = json.loads(out_path.read_text(encoding="utf-8"))
    assert summary["n_runs"] == 6
    assert set(summary["by_engine"]) == set(SIX_ENGINES)
    assert summary["by_engine"]["off"]["intervention_rate"] == 0.0
    for engine in SIX_ENGINES:
        if engine != "off":
            assert summary["by_engine"][engine]["intervention_rate"] == 0.5
    off_row = next(r for r in summary["per_run"] if r["engine"] == "off")
    assert off_row["intervention_rate"] == 0.0
    assert off_row["corrected_rows"] == 0
    assert summary["collision_rate_pct"] == pytest.approx(100.0 / 6.0)
    assert summary["route_completion_rate_pct"] == pytest.approx(50.0)
    assert summary["safe_hold_rate_pct"] == pytest.approx(200.0 / 6.0)
    assert "not a run JSON" in capsys.readouterr().out
