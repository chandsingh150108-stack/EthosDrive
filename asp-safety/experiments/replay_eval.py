"""Annotation-replay evaluation (forward plan item 1).

Same schema as run_calibration.py, but agent context comes from
TRACKED annotation histories (loader.get_tracked_agents) instead of
CV-projected single-frame detections. Parked agents (displacement
< 0.5 m) are reported separately and excluded from the moving-only
pass, which answers the parked-vs-live question without box classes.

Predictions: warm multi-frame walk by default (`--cold` reproduces the
old single-frame behavior). Corrector engine selectable (`--corrector
heuristic|qp`) for the P-22 warm tracked-replay ablation.

Usage: python experiments/replay_eval.py [--scenes 0,1] [--out JSON]
"""

import sys
import time
import json
import argparse
import numpy as np
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from neural_planner import SparseDrivePlanner  # noqa: E402
from checker import TrajectoryChecker, STEP_DT  # noqa: E402
from corrector import TrajectoryCorrector, CorrectorQP  # noqa: E402
from data_loader import (  # noqa: E402
    AGENT_RANK_MODES,
    NuScenesLoader,
    build_context_dump,
    infer_controls_approach,
    infer_traffic_lights,
)
from evaluation import MetricsCalculator, bootstrap_ci  # noqa: E402
from mode_selector import MultimodalShield  # noqa: E402
from run_calibration import interp_gt  # noqa: E402
from scaleout_utils import (  # noqa: E402
    append_resume,
    leave_one_out,
    load_resume,
    parse_shard,
    select_scenes,
)


def _count(violations, counts):
    for v in violations:
        if v.get("type", "violation") != "warning":
            counts[v["rule"]] += 1


def _rule_dict(violations):
    """Per-scene hard-rule counts for the resume checkpoint."""
    counts = Counter()
    _count(violations, counts)
    return dict(counts)


def _rate(count, total):
    return float(count) / total if total else 0.0


def _anchor_stats(corrector):
    stats = getattr(corrector, "last_stats", {}) or {}
    anchor = stats.get("anchor")
    if not anchor:
        anchor = (stats.get("fallback") or {}).get("anchor", {})
    return anchor or {}


def _resample_native(native):
    return np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(native, dtype=np.float32)[1::2][:3],
        ]
    )


def _multimodal_select(
    shield, planner_out, map_data, traffic_lights, agents
):
    modes = np.asarray(
        planner_out["mode_trajectories"], dtype=np.float32
    )
    checked = np.stack([_resample_native(mode) for mode in modes])
    try:
        return shield.select(
            checked,
            planner_out["mode_scores"],
            {
                "map_data": map_data,
                "other_vehicles": agents or None,
                "traffic_lights": traffic_lights,
            },
            top_k=len(checked),
        )
    except RuntimeError:
        selection = (
            getattr(shield.corrector, "last_stats", {}) or {}
        ).get("mode_selection", {})
        return {
            "trajectory": checked[0],
            "is_safe": False,
            "violations": [],
            "selected_mode_idx": int(
                selection.get("selected_mode_idx", 0)
            ),
            "modes_checked": int(selection.get("modes_checked", 0)),
            "native_safe_mode_found": False,
            "mode_hop_triggered": False,
            "gate_blocked_modes": selection.get(
                "gate_blocked_modes", []
            ),
            "mode_diversity": float(
                selection.get("mode_diversity", 0.0)
            ),
            "selection_ms": 0.0,
        }


def run_replay(
    data_root,
    device="cuda",
    scenes=None,
    rules_dir=None,
    model_path=None,
    warm=True,
    corrector_mode="heuristic",
    group_cap=None,
    interstep=False,
    infer_map=False,
    infer_lights=False,
    trace_out=None,
    dump_contexts=None,
    data_version="v1.0-mini",
    start_scene=0,
    max_scenes=None,
    shard=None,
    resume=None,
    multimodal=False,
    top_k=1,
    max_repair_modes=2,
    agent_rank="insertion",
    max_agents=20,
):
    if agent_rank not in AGENT_RANK_MODES:
        raise ValueError(
            f"Invalid agent_rank: {agent_rank!r}. "
            f"Must be one of {AGENT_RANK_MODES}"
        )
    base_dir = Path(__file__).parent.parent
    if rules_dir is None:
        rules_dir = str(base_dir / "rules")
    if model_path is None:
        model_path = str(base_dir / "SparseDrive" / "ckpt" / "sparsedrive_stage2.pth")

    loader = NuScenesLoader(data_root, version=data_version)
    if loader.use_placeholder:
        raise RuntimeError(f"no nuScenes data at {data_root}")
    scenes = select_scenes(
        loader.num_scenes,
        scenes=scenes,
        start_scene=start_scene,
        max_scenes=max_scenes,
        shard=shard,
    )

    planner = SparseDrivePlanner(model_path, device=device)
    checker = TrajectoryChecker(
        rules_dir,
        profile=bool(trace_out),
        interstep_check=bool(interstep),
    )
    if corrector_mode == "qp":
        corrector = CorrectorQP(checker, record_trace=bool(trace_out))
    elif corrector_mode == "heuristic":
        heur_params = None if group_cap is None else {"group_cap": int(group_cap)}
        corrector = TrajectoryCorrector(
            checker, params=heur_params, record_trace=bool(trace_out)
        )
    else:
        raise ValueError("corrector_mode must be 'heuristic' or 'qp'")
    shield = None
    if multimodal and int(top_k) > 1:
        shield = MultimodalShield(
            checker, corrector, max_repair_modes=int(max_repair_modes)
        )

    assert abs(STEP_DT - 1.0) < 1e-9, "thresholds assume STEP_DT=1.0"

    gt_counts = Counter()
    gt_counts_moving = Counter()
    pred_counts = Counter()
    pred_counts_moving = Counter()
    l2_errors = []
    t_plan, t_check, t_correct = [], [], []
    n_gt_safe = n_gt4_safe = 0
    n_pred_safe = n_pred_fixed = 0
    n_pred_newly_fixed = 0
    n_anchor_valid_fixed = 0
    n_start_state_uncorrectable = 0
    n_parked = n_moving = 0
    per_scene = []
    traces = {}
    contexts = {}
    gt_safe_values, gt4_safe_values = [], []
    pred_safe_values, pred_fixed_values = [], []
    newly_fixed_values, anchor_valid_values = [], []
    start_state_values = []
    selected = set(scenes)
    resumed = {
        sid: row
        for sid, row in load_resume(resume).items()
        if sid in selected
    }
    for sid in sorted(resumed):
        row = resumed[sid]
        l2_errors.append(float(row["l2"]))
        t_plan.append(float(row.get("ms_planner", 0.0)))
        t_check.append(float(row.get("ms_checker", 0.0)))
        t_correct.append(float(row.get("ms_corrector", 0.0)))
        n_gt_safe += bool(row.get("gt_safe"))
        n_gt4_safe += bool(
            row.get("gt_safe_4pt", row.get("gt_safe", False))
        )
        n_pred_safe += bool(row.get("pred_safe"))
        n_pred_fixed += bool(row.get("fixed"))
        newly = bool(
            row.get(
                "newly_fixed",
                (not row.get("pred_safe")) and row.get("fixed"),
            )
        )
        anchor_ok = bool(row.get("anchor_valid", False))
        n_pred_newly_fixed += newly
        n_anchor_valid_fixed += bool(newly and anchor_ok)
        n_start_state_uncorrectable += bool(
            row.get("start_state_uncorrectable", False)
        )
        n_moving += int(row.get("n_moving", 0))
        n_parked += int(row.get("n_parked", 0))
        gt_counts.update(row.get("gt_rules", {}))
        gt_counts_moving.update(row.get("gt_rules_moving", {}))
        pred_counts.update(row.get("pred_rules_counts", {}))
        pred_counts_moving.update(row.get("pred_rules_moving_counts", {}))
        gt_safe_values.append(bool(row.get("gt_safe")))
        gt4_safe_values.append(
            bool(row.get("gt_safe_4pt", row.get("gt_safe", False)))
        )
        pred_safe_values.append(bool(row.get("pred_safe")))
        pred_fixed_values.append(bool(row.get("fixed")))
        newly_fixed_values.append(newly)
        anchor_valid_values.append(bool(newly and anchor_ok))
        start_state_values.append(
            bool(row.get("start_state_uncorrectable", False))
        )
        per_scene.append(row)

    print(
        f"Replay eval on {len(scenes)} scenes (device={device}, "
        f"{'warm' if warm else 'cold'} predictions, "
        f"corrector={corrector_mode}, version={data_version}"
        f"{f', resume={len(resumed)} done' if resumed else ''})..."
    )
    for idx in scenes:
        if idx in resumed:
            print(f"  scene {idx}: resumed (skipped)")
            continue
        planner.reset_temporal()
        sample = loader.get_scene_sample(idx)
        gt = loader.get_trajectory(idx)
        map_data = loader.get_map_data(idx, infer_map_attributes=infer_map)
        agents = loader.get_tracked_agents(
            idx,
            max_agents=max_agents,
            agent_rank=agent_rank,
            ego_trajectory=gt,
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
        moving = [a["trajectory"] for a in agents.values() if not a["parked"]]
        parked = [a["trajectory"] for a in agents.values() if a["parked"]]
        n_moving += len(moving)
        n_parked += len(parked)
        all_agents = moving + parked

        t0 = time.perf_counter()
        if warm:
            # N-2 warm path (same as run_calibration): walk 4 history
            # frames + eval frame with pose-derived ego status.
            from data_loader import estimate_ego_status

            frames = loader.get_scene_frames(idx, n_past=4)
            planner.begin_sequence()
            out = None
            prev_g, prev_t = None, None
            for fr in frames:
                status = (
                    np.zeros(18, dtype=np.float32)
                    if prev_g is None
                    else estimate_ego_status(
                        prev_g, fr["ego2global"], fr["timestamp"] - prev_t
                    )
                )
                if shield is not None:
                    out = planner.predict_frame_multimodal(
                        fr["images"].astype(np.float32),
                        fr["intrinsics"],
                        fr["extrinsics"],
                        fr["ego2global"],
                        fr["timestamp"],
                        ego_status=status,
                        ego_T_lidar=fr.get("ego_T_lidar"),
                    )
                else:
                    out = planner.predict_frame(
                        fr["images"].astype(np.float32),
                        fr["intrinsics"],
                        fr["extrinsics"],
                        fr["ego2global"],
                        fr["timestamp"],
                        ego_status=status,
                        ego_T_lidar=fr.get("ego_T_lidar"),
                    )
                prev_g, prev_t = fr["ego2global"], fr["timestamp"]
            planner.end_sequence()
        else:
            if shield is not None:
                out = planner.predict_multimodal(
                    sample["images"].astype(np.float32),
                    sample["intrinsics"],
                    sample["extrinsics"],
                    sample["ego2global"],
                    sample["timestamp"],
                    ego_T_lidar=sample.get("ego_T_lidar"),
                )
            else:
                out = planner.predict(
                    sample["images"].astype(np.float32),
                    sample["intrinsics"],
                    sample["extrinsics"],
                    sample["ego2global"],
                    sample["timestamp"],
                    ego_T_lidar=sample.get("ego_T_lidar"),
                )
        plan_ms = (time.perf_counter() - t0) * 1000.0
        t_plan.append(plan_ms)
        mm_selection = None
        if shield is not None:
            mm_selection = _multimodal_select(
                shield, out, map_data, traffic_lights, all_agents
            )
            pred = out["mode_trajectories"][
                mm_selection["selected_mode_idx"]
            ]
        else:
            pred = out["trajectory"]

        pred_times = (np.arange(len(pred)) + 1) * 0.5
        l2_errors.append(MetricsCalculator.l2_error(pred, interp_gt(gt, pred_times)))

        t0 = time.perf_counter()
        ok_gt, v_gt = checker.check(
            gt,
            map_data=map_data,
            other_vehicles=all_agents or None,
            traffic_lights=traffic_lights,
        )
        t_gt6 = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        ok_gt4, v_gt4 = checker.check(
            gt[:4],
            map_data=map_data,
            other_vehicles=all_agents or None,
            traffic_lights=traffic_lights,
        )
        t_gt4 = (time.perf_counter() - t0) * 1000.0
        check_ms_gt = (t_gt6 + t_gt4) / 2.0
        n_gt_safe += ok_gt
        n_gt4_safe += ok_gt4
        _count(v_gt, gt_counts)
        _, v_gtm = checker.check(
            gt,
            map_data=map_data,
            other_vehicles=moving or None,
            traffic_lights=traffic_lights,
        )
        _count(v_gtm, gt_counts_moving)

        pred_1s = np.vstack(
            [
                np.zeros((1, 2), dtype=np.float32),
                pred[1::2][:3],
            ]
        )
        if mm_selection is not None:
            pred_1s = mm_selection["trajectory"]
        if dump_contexts:
            contexts[str(idx)] = build_context_dump(
                pred_1s,
                gt,
                agents,
                map_data,
                inferred_map_attributes=infer_map,
                inferred_traffic_lights=infer_lights,
            )
        t0 = time.perf_counter()
        if mm_selection is not None:
            ok_p = bool(mm_selection["is_safe"])
            v_p = mm_selection["violations"]
            check_ms_pred = float(mm_selection["selection_ms"])
        else:
            ok_p, v_p = checker.check(
                pred_1s,
                map_data=map_data,
                other_vehicles=all_agents or None,
                traffic_lights=traffic_lights,
            )
            check_ms_pred = (time.perf_counter() - t0) * 1000.0
        # One mean per scene keeps the aggregate identical to the
        # historical two-append form (every scene has two checks).
        t_check.append((check_ms_gt + check_ms_pred) / 2.0)
        n_pred_safe += ok_p
        _count(v_p, pred_counts)
        _, v_pm = checker.check(
            pred_1s,
            map_data=map_data,
            other_vehicles=moving or None,
            traffic_lights=traffic_lights,
        )
        _count(v_pm, pred_counts_moving)

        if mm_selection is not None:
            fixed = pred_1s
            correct_ms = float(mm_selection["selection_ms"])
            ok_f = ok_p
        else:
            t0 = time.perf_counter()
            try:
                fixed, _ = corrector.correct(
                    pred_1s,
                    map_data=map_data,
                    other_vehicles=all_agents or None,
                    traffic_lights=traffic_lights,
                )
                correct_ms = (time.perf_counter() - t0) * 1000.0
                ok_f, _ = checker.check(
                    fixed,
                    map_data=map_data,
                    other_vehicles=all_agents or None,
                    traffic_lights=traffic_lights,
                )
            except RuntimeError as e:
                correct_ms = (time.perf_counter() - t0) * 1000.0
                ok_f = False
                fixed = pred_1s
                print(f"    corrector gave up: {e}")
        t_correct.append(correct_ms)
        if trace_out:
            traces[str(idx)] = getattr(corrector, "last_trace", [])
        anchor = _anchor_stats(corrector)
        anchor_valid = bool(
            fixed.shape == pred_1s.shape
            and np.allclose(fixed[0], pred_1s[0], atol=1e-9)
        )
        start_state_uncorrectable = bool(
            anchor.get("start_state_uncorrectable", False)
        )
        newly_fixed = bool((not bool(ok_p)) and bool(ok_f))
        n_pred_fixed += ok_f
        n_pred_newly_fixed += newly_fixed
        n_anchor_valid_fixed += bool(newly_fixed and anchor_valid)
        n_start_state_uncorrectable += start_state_uncorrectable
        gt_safe_values.append(bool(ok_gt))
        gt4_safe_values.append(bool(ok_gt4))
        pred_safe_values.append(bool(ok_p))
        pred_fixed_values.append(bool(ok_f))
        newly_fixed_values.append(newly_fixed)
        anchor_valid_values.append(bool(newly_fixed and anchor_valid))
        start_state_values.append(start_state_uncorrectable)
        row = {
            "scene": int(idx),
            "l2": float(l2_errors[-1]),
            "gt_safe": bool(ok_gt),
            "gt_safe_4pt": bool(ok_gt4),
            "pred_safe": bool(ok_p),
            "pred_rules": sorted({v["rule"] for v in v_p}),
            "pred_rules_counts": _rule_dict(v_p),
            "pred_rules_moving_counts": _rule_dict(v_pm),
            "gt_rules": _rule_dict(v_gt),
            "gt_rules_4pt": _rule_dict(v_gt4),
            "gt_rules_moving": _rule_dict(v_gtm),
            "fixed": bool(ok_f),
            "newly_fixed": newly_fixed,
            "anchor_valid": anchor_valid,
            "start_state_uncorrectable": start_state_uncorrectable,
            "interstep_check": bool(interstep),
            "n_agents": len(all_agents),
            "n_moving": len(moving),
            "n_parked": len(parked),
            "ms_planner": float(plan_ms),
            "ms_checker": float((check_ms_gt + check_ms_pred) / 2.0),
            "ms_corrector": float(correct_ms),
            "corrector_stats": getattr(corrector, "last_stats", {}),
            "multimodal": bool(shield is not None),
            "mode_selection": (
                None
                if mm_selection is None
                else {
                    key: mm_selection.get(key)
                    for key in (
                        "selected_mode_idx",
                        "modes_checked",
                        "native_safe_mode_found",
                        "mode_hop_triggered",
                        "gate_blocked_modes",
                        "mode_diversity",
                    )
                }
            ),
        }
        append_resume(resume, row)
        per_scene.append(row)
        print(
            f"  scene {idx}: L2={l2_errors[-1]:.2f}m "
            f"agents={len(all_agents)} (moving {len(moving)}) "
            f"gt_safe={ok_gt} pred_safe={ok_p} fixed={ok_f}"
        )

    summary = {
        "scenes": len(scenes),
        "scene_ids": [int(s) for s in scenes],
        "data_version": data_version,
        "shard": None if shard is None else f"{shard[0]}/{shard[1]}",
        "start_scene": int(start_scene),
        "max_scenes": max_scenes,
        "resume_file": None if resume is None else str(resume),
        "horizon_s": 3,
        "horizon_steps_pred": 4,
        "gt_checked_points": [6, 4],
        "interstep_check": bool(interstep),
        "agents": "tracked-annotations",
        "warm_predictions": bool(warm),
        "corrector_mode": corrector_mode,
        "multimodal": bool(multimodal),
        "top_k": int(top_k),
        "max_repair_modes": int(max_repair_modes),
        "inferred_map_attributes": bool(infer_map),
        "inferred_traffic_lights": bool(infer_lights),
        "agent_rank": agent_rank,
        "max_agents": int(max_agents),
        "n_tracked_total": n_moving + n_parked,
        "n_moving": n_moving,
        "n_parked": n_parked,
        "l2_mean": float(np.mean(l2_errors)) if l2_errors else 0.0,
        "l2_values": [float(x) for x in l2_errors],
        "l2_ci95": bootstrap_ci(l2_errors),
        "l2_leave_one_out": leave_one_out(l2_errors),
        "gt_safe_rate": _rate(n_gt_safe, len(scenes)),
        "gt_safe_rate_6pt": _rate(n_gt_safe, len(scenes)),
        "gt_safe_rate_ci95": bootstrap_ci(gt_safe_values),
        "gt_safe_rate_4pt": _rate(n_gt4_safe, len(scenes)),
        "gt_safe_rate_4pt_ci95": bootstrap_ci(gt4_safe_values),
        "pred_safe_rate": _rate(n_pred_safe, len(scenes)),
        "pred_safe_rate_ci95": bootstrap_ci(pred_safe_values),
        "pred_fixed_rate": _rate(n_pred_fixed, len(scenes)),
        "pred_fixed_rate_ci95": bootstrap_ci(pred_fixed_values),
        "n_initial_safe": n_pred_safe,
        "n_initial_unsafe": len(scenes) - n_pred_safe,
        "n_final_safe": n_pred_fixed,
        "n_newly_fixed": n_pred_newly_fixed,
        "newly_fixed_of_unsafe": _rate(
            n_pred_newly_fixed, len(scenes) - n_pred_safe
        ),
        "newly_fixed_of_unsafe_ci95": bootstrap_ci(
            [v for v, s in zip(newly_fixed_values, pred_safe_values) if not s]
        ),
        "n_anchor_valid_fixed": n_anchor_valid_fixed,
        "anchor_valid_fixed_of_unsafe": _rate(
            n_anchor_valid_fixed, len(scenes) - n_pred_safe
        ),
        "anchor_valid_fixed_of_unsafe_ci95": bootstrap_ci(
            [
                v
                for v, s in zip(anchor_valid_values, pred_safe_values)
                if not s
            ]
        ),
        "n_start_state_uncorrectable": n_start_state_uncorrectable,
        "start_state_uncorrectable_rate_ci95": bootstrap_ci(
            start_state_values
        ),
        "group_cap": group_cap,
        "per_scene": per_scene,
        "gt_rule_counts": dict(gt_counts),
        "gt_rule_counts_moving_only": dict(gt_counts_moving),
        "pred_rule_counts": dict(pred_counts),
        "pred_rule_counts_moving_only": dict(pred_counts_moving),
        "ms_planner_mean": float(np.mean(t_plan)) if t_plan else 0.0,
        "ms_checker_mean": float(np.mean(t_check)) if t_check else 0.0,
        "ms_corrector_mean": float(np.mean(t_correct)) if t_correct else 0.0,
    }
    print("\n=== Replay baseline (tracked agents) ===")
    print(
        f"  agents: {n_moving + n_parked} tracked "
        f"({n_moving} moving, {n_parked} parked)"
    )
    print(f"  L2 mean: {summary['l2_mean']:.2f} m "
          f"(95% CI {summary['l2_ci95']['lo']:.2f}-"
          f"{summary['l2_ci95']['hi']:.2f})")
    print(f"  GT safe rate (6pt): {summary['gt_safe_rate_6pt']:.2f} "
          f"(95% CI {summary['gt_safe_rate_ci95']['lo']:.2f}-"
          f"{summary['gt_safe_rate_ci95']['hi']:.2f})")
    print(f"  GT safe rate (4pt): {summary['gt_safe_rate_4pt']:.2f} "
          f"(95% CI {summary['gt_safe_rate_4pt_ci95']['lo']:.2f}-"
          f"{summary['gt_safe_rate_4pt_ci95']['hi']:.2f})")
    print(f"  pred safe rate: {summary['pred_safe_rate']:.2f} "
          f"(95% CI {summary['pred_safe_rate_ci95']['lo']:.2f}-"
          f"{summary['pred_safe_rate_ci95']['hi']:.2f})")
    print(f"  pred fixed rate: {summary['pred_fixed_rate']:.2f} "
          f"(95% CI {summary['pred_fixed_rate_ci95']['lo']:.2f}-"
          f"{summary['pred_fixed_rate_ci95']['hi']:.2f})")
    print(
        f"  newly fixed/unsafe: {summary['n_newly_fixed']}/"
        f"{summary['n_initial_unsafe']} "
        f"({summary['newly_fixed_of_unsafe']:.2f}); "
        f"anchor-valid: {summary['n_anchor_valid_fixed']}/"
        f"{summary['n_initial_unsafe']} "
        f"({summary['anchor_valid_fixed_of_unsafe']:.2f}); "
        f"start-state uncorrectable: "
        f"{summary['n_start_state_uncorrectable']}"
    )
    print("  GT rule hits:")
    for rule, cnt in gt_counts.most_common():
        print(f"    {rule}: {cnt}")
    print("  GT rule hits (moving agents only):")
    for rule, cnt in gt_counts_moving.most_common():
        print(f"    {rule}: {cnt}")
    print("  pred rule hits (all agents):")
    for rule, cnt in pred_counts.most_common():
        print(f"    {rule}: {cnt}")
    print("  pred rule hits (moving agents only):")
    for rule, cnt in pred_counts_moving.most_common():
        print(f"    {rule}: {cnt}")
    print(
        f"  timing ms planner/checker/corrector: "
        f"{summary['ms_planner_mean']:.1f} / "
        f"{summary['ms_checker_mean']:.1f} / "
        f"{summary['ms_corrector_mean']:.1f}"
    )
    if trace_out:
        Path(trace_out).write_text(json.dumps(traces, indent=2))
        summary["trace_file"] = str(trace_out)
        print(f"  wrote per-scene corrector traces: {trace_out}")
    if dump_contexts:
        payload = {
            "meta": {
                "scenes": [int(i) for i in scenes],
                "warm_predictions": bool(warm),
                "corrector_mode": corrector_mode,
                "inferred_map_attributes": bool(infer_map),
                "inferred_traffic_lights": bool(infer_lights),
                "agent_rank": agent_rank,
                "max_agents": int(max_agents),
                "interstep_check": bool(interstep),
            },
            "scenes": contexts,
        }
        Path(dump_contexts).write_text(json.dumps(payload, indent=2))
        summary["context_dump"] = str(dump_contexts)
        print(f"  wrote replay contexts: {dump_contexts}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Annotation-replay evaluation")
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--scenes", default=None, help="comma-separated scene indices, default all"
    )
    ap.add_argument("--out", default=None, help="JSON summary path")
    ap.add_argument(
        "--cold",
        action="store_true",
        help="single-frame cold predictions (default is the " "N-2 warm path)",
    )
    ap.add_argument(
        "--corrector",
        default="heuristic",
        choices=["heuristic", "qp"],
        help="correction engine: heuristic fixpoint or "
        "CorrectorQP constrained solve + re-validation",
    )
    ap.add_argument(
        "--group-cap",
        type=int,
        default=None,
        help="override per-group correction cap (default: 40)",
    )
    ap.add_argument(
        "--interstep",
        action="store_true",
        help="S37: enable the 0.5 s inter-step swept-clearance check",
    )
    ap.add_argument(
        "--infer-map",
        action="store_true",
        help="S32: opt-in heuristic road_type/speed_limit inference "
        "(default off preserves the N-1 no-knowledge contract)",
    )
    ap.add_argument(
        "--infer-lights",
        action="store_true",
        help="S32: opt-in stop-behavior red-light inference "
        "(default off keeps nuScenes lights empty)",
    )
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
    ap.add_argument(
        "--trace-out",
        default=None,
        help="S34 Phase 0: write per-scene corrector iteration traces "
        "(enables checker profiling + corrector record_trace)",
    )
    ap.add_argument(
        "--dump-contexts",
        default=None,
        help="S34 Phase 0: write CPU-only replay contexts for every "
        "evaluated scene (pred/gt/agents/map + inference flags)",
    )
    ap.add_argument(
        "--multimodal",
        action="store_true",
        help="S35: select among the planner's K modes before checking",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=1,
        help="S35: modes to screen (default 1 = S34 path; 6 = benchmark)",
    )
    ap.add_argument(
        "--max-repair-modes",
        type=int,
        default=2,
        help="S35: corrector attempts across gate-feasible modes",
    )
    ap.add_argument(
        "--version",
        default="v1.0-mini",
        help="nuScenes version (default v1.0-mini; trainval is "
        "data-blocked)",
    )
    ap.add_argument(
        "--start-scene", type=int, default=0, help="first scene index"
    )
    ap.add_argument(
        "--max-scenes", type=int, default=None, help="cap scene count"
    )
    ap.add_argument(
        "--shard",
        default=None,
        help="i/n shard selector (scene index modulo n)",
    )
    ap.add_argument(
        "--resume",
        default=None,
        help="per-scene JSONL checkpoint: skip completed scenes and "
        "append new rows",
    )
    args = ap.parse_args()
    scenes = [int(x) for x in args.scenes.split(",")] if args.scenes else None
    summary = run_replay(
        args.data_root,
        args.device,
        scenes,
        warm=not args.cold,
        corrector_mode=args.corrector,
        group_cap=args.group_cap,
        interstep=args.interstep,
        infer_map=args.infer_map,
        infer_lights=args.infer_lights,
        trace_out=args.trace_out,
        dump_contexts=args.dump_contexts,
        data_version=args.version,
        start_scene=args.start_scene,
        max_scenes=args.max_scenes,
        shard=parse_shard(args.shard),
        resume=args.resume,
        multimodal=args.multimodal,
        top_k=args.top_k,
        max_repair_modes=args.max_repair_modes,
        agent_rank=args.agent_rank,
        max_agents=args.max_agents,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")
