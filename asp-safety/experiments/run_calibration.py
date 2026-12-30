"""Open-loop calibration harness (P-5 option b, v1 baseline).

For each nuScenes mini scene this script measures, on REAL data:
  - L2(pred, GT): pred is 6x0.5 s waypoints; GT is interpolated to the
    same 0.5 s grid for comparison.
  - Rule findings on GT (6x1.0 s waypoints, T=0 is now): a proxy for the
    FALSE-POSITIVE rate, since log trajectories are assumed safe-ish.
  - Rule findings on pred RESAMPLED to the checker grid: T=0 is the
    current ego pose ([0, 0] in ego frame) plus pred indices 1,3,5 as
    T=1,2,3 (N-3a anchor). The checker contract is STEP_DT=1.0 s (see
    checker.STEP_DT); feeding raw 0.5 s waypoints would halve every
    computed speed (P-1). Without the T=0 anchor, pred[1] (true +1.0 s)
    would be asserted as T=0 ("now"), shifting every speed/braking/TTC
    computation by a second.
  - Horizon: the resampled pred path spans true 0..3 s (4 points), not
    0..5 s -- a product limitation surfaced here, not hidden: blind
    beyond 3 s. Every summary carries horizon_s=3 so GT-vs-pred
    comparisons stay honest.
  - Timing split: planner (GPU) vs checker vs corrector.

Output: per-rule finding table + JSON summary for threshold tuning.
GT findings point at over-sensitive thresholds; pred findings point at
planner behavior. Neither is ground truth -- both are inputs to the
calibration decision, not conclusions.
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
from pipeline import SafetyLayerPipeline  # noqa: E402
from mode_selector import MultimodalShield  # noqa: E402
from scaleout_utils import (  # noqa: E402
    append_resume,
    leave_one_out,
    load_resume,
    parse_shard,
    select_scenes,
)


def interp_gt(gt: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Linear-interpolate GT (1 s grid from t=0) to query times."""
    gt_t = np.arange(len(gt), dtype=float)
    x = np.interp(times, gt_t, gt[:, 0].astype(float))
    y = np.interp(times, gt_t, gt[:, 1].astype(float))
    return np.column_stack([x, y]).astype(np.float32)


def _rule_dict(violations):
    """Per-scene hard-rule counts for the resume checkpoint."""
    counts = Counter()
    for v in violations:
        if v.get("type", "violation") != "warning":
            counts[v["rule"]] += 1
    return dict(counts)


def _rate(count, total):
    return float(count) / total if total else 0.0


def _resample_native(native):
    return np.vstack(
        [
            np.zeros((1, 2), dtype=np.float32),
            np.asarray(native, dtype=np.float32)[1::2][:3],
        ]
    )


def _multimodal_select(shield, planner_out, map_data, traffic_lights):
    modes = np.asarray(
        planner_out["mode_trajectories"], dtype=np.float32
    )
    checked = np.stack([_resample_native(mode) for mode in modes])
    agents = SafetyLayerPipeline._detections_to_trajectories(
        planner_out.get("boxes"),
        planner_out.get("velocities"),
        planner_out.get("scores"),
        len(checked[0]),
    )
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


def run_calibration(
    data_root,
    device="cuda",
    scenes=None,
    rules_dir=None,
    model_path=None,
    extrapolate=False,
    dump_trajs=None,
    warm=True,
    corrector_mode="heuristic",
    infer_map=False,
    infer_lights=False,
    data_version="v1.0-mini",
    start_scene=0,
    max_scenes=None,
    shard=None,
    resume=None,
    dump_contexts=None,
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
    checker = TrajectoryChecker(rules_dir)
    if corrector_mode == "qp":
        corrector = CorrectorQP(checker)
    elif corrector_mode == "heuristic":
        corrector = TrajectoryCorrector(checker)
    else:
        raise ValueError("corrector_mode must be 'heuristic' or 'qp'")
    shield = None
    if multimodal and int(top_k) > 1:
        shield = MultimodalShield(
            checker, corrector, max_repair_modes=int(max_repair_modes)
        )

    assert abs(STEP_DT - 1.0) < 1e-9, "thresholds assume STEP_DT=1.0"

    gt_rule_counts = Counter()
    pred_rule_counts = Counter()
    pred_rule_counts_meas = Counter()  # N-3(b): violations at T<=3
    pred_rule_counts_extrap = Counter()  # N-3(b): violations at T>=4
    l2_errors = []
    t_plan, t_check, t_correct = [], [], []
    n_gt_safe = n_pred_safe = n_pred_fixed = 0
    gt_safe_values, pred_safe_values, pred_fixed_values = [], [], []
    per_scene = []
    contexts = {}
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
        n_pred_safe += bool(row.get("pred_safe"))
        n_pred_fixed += bool(row.get("fixed"))
        gt_rule_counts.update(row.get("gt_rules", {}))
        pred_rule_counts.update(row.get("pred_rules_counts", {}))
        pred_rule_counts_meas.update(
            row.get("pred_rules_measured_counts", {})
        )
        pred_rule_counts_extrap.update(
            row.get("pred_rules_extrapolated_counts", {})
        )
        gt_safe_values.append(bool(row.get("gt_safe")))
        pred_safe_values.append(bool(row.get("pred_safe")))
        pred_fixed_values.append(bool(row.get("fixed")))
        per_scene.append(row)

    print(
        f"Calibrating on {len(scenes)} scenes (device={device}, "
        f"{'warm' if warm else 'cold'} predictions, "
        f"corrector={corrector_mode}, version={data_version}"
        f"{f', resume={len(resumed)} done' if resumed else ''})..."
    )
    for idx in scenes:
        if idx in resumed:
            print(f"  scene {idx}: resumed (skipped)")
            continue
        planner.reset_temporal()  # scenes are independent; no carryover
        sample = loader.get_scene_sample(idx)
        gt = loader.get_trajectory(idx)
        map_data = loader.get_map_data(idx, infer_map_attributes=infer_map)
        traffic_lights = None
        if infer_lights:
            tracked = loader.get_tracked_agents(
                idx,
                max_agents=max_agents,
                agent_rank=agent_rank,
                ego_trajectory=gt,
            )
            traffic_lights = infer_traffic_lights(map_data, tracked, gt)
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

        t0 = time.perf_counter()
        if warm:
            # N-2 warm path: walk 4 history frames + eval frame with
            # pose-derived ego status; evaluate the last output.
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
                shield, out, map_data, traffic_lights
            )
            pred = out["mode_trajectories"][
                mm_selection["selected_mode_idx"]
            ]
        else:
            pred = out["trajectory"]

        # L2 on the model's native 0.5 s grid (GT interpolated).
        pred_times = (np.arange(len(pred)) + 1) * 0.5
        l2_errors.append(MetricsCalculator.l2_error(pred, interp_gt(gt, pred_times)))

        # GT check at native 1 s steps. Agent context included: the log
        # ego should not collide with detected traffic either (R4 FP
        # check). Detections are single-frame; project them over the GT
        # horizon the same way.
        gt_agents = SafetyLayerPipeline._detections_to_trajectories(
            out.get("boxes"), out.get("velocities"), out.get("scores"), len(gt)
        )
        t0 = time.perf_counter()
        ok_gt, v_gt = checker.check(
            gt,
            map_data=map_data,
            other_vehicles=gt_agents or None,
            traffic_lights=traffic_lights,
        )
        check_ms_gt = (time.perf_counter() - t0) * 1000.0
        n_gt_safe += ok_gt
        for v in v_gt:
            if v.get("type", "violation") != "warning":
                gt_rule_counts[v["rule"]] += 1

        # Pred check resampled to the checker grid (N-3a): T=0 is the
        # current ego pose, then pred indices 1,3,5 (true +1/+2/+3 s)
        # as T=1,2,3. Native 6x0.5 s schema is asserted, not assumed.
        assert (
            len(pred) == 6 and pred.shape[1] == 2
        ), f"native pred schema drifted: {pred.shape}"
        pred_1s = np.vstack(
            [
                np.zeros((1, 2), dtype=np.float32),  # T=0: ego pose, now
                pred[1::2][:3],  # T=1,2,3: true +1/+2/+3 s
            ]
        )
        if extrapolate:
            # N-3(b) LABELED experiment: constant-velocity extension to
            # T=4,5 from the last two measured seconds. Invented physics
            # for the blind half -- every summary stamps horizon_s=6 and
            # the report splits violations by measured (T<=3) vs
            # extrapolated (T>=4) timesteps. Keep only if signal > noise.
            vel = pred_1s[3] - pred_1s[2]
            extra = np.array([pred_1s[3] + vel, pred_1s[3] + 2 * vel], dtype=np.float32)
            pred_1s = np.vstack([pred_1s, extra])
        if mm_selection is not None:
            pred_1s = mm_selection["trajectory"]
        t0 = time.perf_counter()
        # Tracked agents from planner detections (P-18): without these,
        # R3/R4/R13 never see real traffic. Same projection as
        # pipeline.run (score-filtered, capped, checker-culled).
        agent_trajs = SafetyLayerPipeline._detections_to_trajectories(
            out.get("boxes"), out.get("velocities"), out.get("scores"), len(pred_1s)
        )
        if mm_selection is not None:
            ok_p = bool(mm_selection["is_safe"])
            v_p = mm_selection["violations"]
            check_ms_pred = float(mm_selection["selection_ms"])
        else:
            ok_p, v_p = checker.check(
                pred_1s,
                map_data=map_data,
                other_vehicles=agent_trajs or None,
                traffic_lights=traffic_lights,
            )
            check_ms_pred = (time.perf_counter() - t0) * 1000.0
        t_check.append((check_ms_gt + check_ms_pred) / 2.0)
        n_pred_safe += ok_p
        meas_counts, extrap_counts = Counter(), Counter()
        for v in v_p:
            if v.get("type", "violation") != "warning":
                pred_rule_counts[v["rule"]] += 1
                if extrapolate and v.get("time", 0) >= 4:
                    pred_rule_counts_extrap[v["rule"]] += 1
                    extrap_counts[v["rule"]] += 1
                else:
                    pred_rule_counts_meas[v["rule"]] += 1
                    meas_counts[v["rule"]] += 1

        if dump_contexts:
            contexts[str(idx)] = build_context_dump(
                pred_1s,
                gt,
                agent_trajs,
                map_data,
                inferred_map_attributes=infer_map,
                inferred_traffic_lights=infer_lights,
            )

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
                    other_vehicles=agent_trajs or None,
                    traffic_lights=traffic_lights,
                )
                correct_ms = (time.perf_counter() - t0) * 1000.0
                ok_f, _ = checker.check(
                    fixed,
                    map_data=map_data,
                    other_vehicles=agent_trajs or None,
                    traffic_lights=traffic_lights,
                )
            except RuntimeError as e:
                # Uncorrectable within budget (common on extrapolated
                # horizons): record the failure, don't crash the sweep.
                correct_ms = (time.perf_counter() - t0) * 1000.0
                ok_f = False
                print(f"    corrector gave up: {e}")
        t_correct.append(correct_ms)
        n_pred_fixed += ok_f
        gt_safe_values.append(bool(ok_gt))
        pred_safe_values.append(bool(ok_p))
        pred_fixed_values.append(bool(ok_f))
        row = {
            "scene": int(idx),
            "l2": float(l2_errors[-1]),
            "gt_safe": bool(ok_gt),
            "pred_safe": bool(ok_p),
            "fixed": bool(ok_f),
            "gt_rules": _rule_dict(v_gt),
            "pred_rules_counts": _rule_dict(v_p),
            "pred_rules_measured_counts": dict(meas_counts),
            "pred_rules_extrapolated_counts": dict(extrap_counts),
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
        if dump_trajs is not None:
            dump_trajs[str(idx)] = {
                "gt": gt.tolist(),
                "pred_1s": pred_1s.tolist(),
                "map_data": map_data,
                "boxes": np.asarray(out.get("boxes", np.zeros((0, 7)))).tolist(),
                "velocities": np.asarray(
                    out.get("velocities", np.zeros((0, 3)))
                ).tolist(),
                "scores": np.asarray(out.get("scores", np.zeros((0,)))).tolist(),
            }
        print(
            f"  scene {idx}: L2={l2_errors[-1]:.2f}m "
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
        "extrapolated": bool(extrapolate),
        "warm_predictions": bool(warm),
        "corrector_mode": corrector_mode,
        "multimodal": bool(multimodal),
        "top_k": int(top_k),
        "max_repair_modes": int(max_repair_modes),
        "inferred_map_attributes": bool(infer_map),
        "inferred_traffic_lights": bool(infer_lights),
        "agent_rank": agent_rank,
        "max_agents": int(max_agents),
        "horizon_s": 6 if extrapolate else 3,
        "horizon_steps_pred": 6 if extrapolate else 4,
        "l2_mean": float(np.mean(l2_errors)) if l2_errors else 0.0,
        "l2_values": [float(x) for x in l2_errors],
        "l2_ci95": bootstrap_ci(l2_errors),
        "l2_leave_one_out": leave_one_out(l2_errors),
        "gt_safe_rate": _rate(n_gt_safe, len(scenes)),
        "gt_safe_rate_ci95": bootstrap_ci(gt_safe_values),
        "pred_safe_rate": _rate(n_pred_safe, len(scenes)),
        "pred_safe_rate_ci95": bootstrap_ci(pred_safe_values),
        "pred_fixed_rate": _rate(n_pred_fixed, len(scenes)),
        "pred_fixed_rate_ci95": bootstrap_ci(pred_fixed_values),
        "per_scene": per_scene,
        "gt_rule_counts": dict(gt_rule_counts),
        "pred_rule_counts": dict(pred_rule_counts),
        "pred_rule_counts_measured_Tle3": dict(pred_rule_counts_meas),
        "pred_rule_counts_extrapolated_Tge4": dict(pred_rule_counts_extrap),
        "ms_planner_mean": float(np.mean(t_plan)) if t_plan else 0.0,
        "ms_checker_mean": float(np.mean(t_check)) if t_check else 0.0,
        "ms_corrector_mean": float(np.mean(t_correct)) if t_correct else 0.0,
    }
    print("\n=== Calibration baseline ===")
    print(
        f"  horizon: {summary['horizon_s']} s pred "
        f"({summary['horizon_steps_pred']} steps, T=0 anchored)"
    )
    print(f"  L2 mean: {summary['l2_mean']:.2f} m "
          f"(95% CI {summary['l2_ci95']['lo']:.2f}-"
          f"{summary['l2_ci95']['hi']:.2f})")
    print(f"  GT safe rate (want ~1.0): {summary['gt_safe_rate']:.2f} "
          f"(95% CI {summary['gt_safe_rate_ci95']['lo']:.2f}-"
          f"{summary['gt_safe_rate_ci95']['hi']:.2f})")
    print(f"  pred safe rate: {summary['pred_safe_rate']:.2f} "
          f"(95% CI {summary['pred_safe_rate_ci95']['lo']:.2f}-"
          f"{summary['pred_safe_rate_ci95']['hi']:.2f})")
    print(f"  pred fixed rate: {summary['pred_fixed_rate']:.2f} "
          f"(95% CI {summary['pred_fixed_rate_ci95']['lo']:.2f}-"
          f"{summary['pred_fixed_rate_ci95']['hi']:.2f})")
    print("  GT rule hits (false-positive suspects):")
    for rule, cnt in gt_rule_counts.most_common():
        print(f"    {rule}: {cnt}")
    print("  pred rule hits:")
    for rule, cnt in pred_rule_counts.most_common():
        print(f"    {rule}: {cnt}")
    if extrapolate:
        print("  pred hits at measured T<=3:")
        for rule, cnt in pred_rule_counts_meas.most_common():
            print(f"    {rule}: {cnt}")
        print("  pred hits at EXTRAPOLATED T>=4 (invented physics):")
        for rule, cnt in pred_rule_counts_extrap.most_common():
            print(f"    {rule}: {cnt}")
    print(
        f"  timing ms planner/checker/corrector: "
        f"{summary['ms_planner_mean']:.1f} / "
        f"{summary['ms_checker_mean']:.1f} / "
        f"{summary['ms_corrector_mean']:.1f}"
    )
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
                "data_version": data_version,
            },
            "scenes": contexts,
        }
        Path(dump_contexts).write_text(json.dumps(payload, indent=2))
        summary["context_dump"] = str(dump_contexts)
        print(f"  wrote calibration contexts: {dump_contexts}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Open-loop calibration baseline")
    ap.add_argument("--data-root", default="C:/data/sets/nuscenes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--scenes", default=None, help="comma-separated scene indices, default all"
    )
    ap.add_argument("--out", default=None, help="JSON summary path")
    ap.add_argument(
        "--extrapolate",
        action="store_true",
        help="N-3(b): extend pred to T=4,5 by constant velocity "
        "(labeled experiment; see summary 'extrapolated')",
    )
    ap.add_argument(
        "--cold",
        action="store_true",
        help="single-frame cold predictions (default is the " "N-2 warm path)",
    )
    ap.add_argument(
        "--corrector",
        default="heuristic",
        choices=["heuristic", "qp"],
        help="correction engine: heuristic fixpoint (default) "
        "or CorrectorQP constrained solve + re-validation",
    )
    ap.add_argument(
        "--dump-trajs",
        default=None,
        help="P-5: save per-scene {gt, pred_1s, map_data} JSON "
        "for GPU-free threshold sweeps",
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
    ap.add_argument(
        "--dump-contexts",
        default=None,
        help="S34 Phase 2: write CPU-only replay contexts "
        "(pred/gt/agents/map + inference flags)",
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
    args = ap.parse_args()
    scenes = [int(x) for x in args.scenes.split(",")] if args.scenes else None
    dump = {} if args.dump_trajs else None
    summary = run_calibration(
        args.data_root,
        args.device,
        scenes,
        extrapolate=args.extrapolate,
        dump_trajs=dump,
        warm=not args.cold,
        corrector_mode=args.corrector,
        infer_map=args.infer_map,
        infer_lights=args.infer_lights,
        data_version=args.version,
        start_scene=args.start_scene,
        max_scenes=args.max_scenes,
        shard=parse_shard(args.shard),
        resume=args.resume,
        dump_contexts=args.dump_contexts,
        multimodal=args.multimodal,
        top_k=args.top_k,
        max_repair_modes=args.max_repair_modes,
        agent_rank=args.agent_rank,
        max_agents=args.max_agents,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")
    if args.dump_trajs and dump is not None:
        Path(args.dump_trajs).write_text(json.dumps(dump))
        print(f"wrote {args.dump_trajs} " f"({len(dump)} scenes for threshold sweeps)")
