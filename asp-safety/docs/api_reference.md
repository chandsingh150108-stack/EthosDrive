# API Reference

Conventions: `docs/conventions.md`. All coordinates meters in code,
integer centimeters (x100) in ASP. Box layout `[x,y,z,w,l,h,yaw]`.

---

## SparseDrivePlanner (`src/neural_planner.py`)

### __init__(model_path: str, device: str = "cuda")
Missing/unloadable weights fall back to the placeholder planner
(`use_placeholder=True`); they do NOT raise.

### predict(images, intrinsics, extrinsics, ego2global, timestamp, nav_cmd=None, ego_status=None, ego_T_lidar=None) -> Dict
- `images` (6,3,256,704); `intrinsics` (6,3,3); `extrinsics` (6,4,4)
  lidar-to-camera; `ego2global` (4,4); `timestamp` float.
- `nav_cmd`: optional one-hot (3,) in the upstream converter layout
  `[1,0,0]=Right`, `[0,1,0]=Left`, `[0,0,1]=Straight`
  (`nuscenes_converter.py`); the checkpoint selects the planning head
  by argmax. The default `[1,0,0]` is retained for baseline provenance;
  cold evidence in `experiments/cmd_sweep_results.md`, warm N-2 evidence
  in `experiments/cmd_sweep_warm_results.md`.
- `ego_status`: optional (18,) upstream-layout state
  `[ax,ay,az,wx,wy,wz,vx,vy,vz,steer,0*8]`; ignored by cold
  single-frame inference (temporal queue only).
- `ego_T_lidar` (4,4): S37 per-sample LIDAR_TOP-to-ego transform.
  When supplied, `trajectory`, `boxes`, `velocities`, and multimodal
  modes are converted to ego frame and the output carries
  `frame="ego"`; without it the model output remains lidar-frame
  (`frame="lidar"`). The pipeline/harnesses pass the loader value.
- Returns `trajectory` (6,2) t=0.5..3.0s ego-frame, `boxes` (N,7),
  `scores` (N,), `velocities` (N,3) planar `[vx,vy,vz]`.
- Cold-resets temporal banks every call (consecutive warm calls
  would crash on missing `img_metas`). Raises `ValueError` on bad
  image shape; fail-loud `KeyError`/`ValueError` on bad model output.

### begin_sequence() / predict_frame(...) / end_sequence()
N-2 warm-queue API: `predict_frame` takes the same args as `predict`
but preserves temporal banks and builds `img_metas` (per-frame
`T_global`) internally. Caller supplies per-frame `ego_status`
(see `data_loader.estimate_ego_status`). Always bracket with
begin/end per scene; never carry state across scenes.

### predict_multimodal(...) / predict_frame_multimodal(...) — S35
Same args as `predict`/`predict_frame`; require the model's
`planning` (3, 6, 6, 2) and `planning_score` (3, 6) keys. Returns the
standard dict plus `mode_trajectories` (6, 6, 2), `mode_scores` (6,),
`selected_mode_idx` (always 0 after score sorting; the top mode is
`final_planning`), `mode_trajectories_all` (3, 6, 6, 2),
`mode_scores_all` (3, 6), `cmd_idx`. Missing keys or an argmax
mismatch raise. Placeholder mode returns K deterministic copies with
descending scores. `predict`/`predict_frame` are unchanged.

### reset_temporal()
Clears instance banks/queues (cold state).

---

## TrajectoryChecker (`src/checker.py`)

### __init__(rules_dir: str = "rules", max_agent_range_m: float = 150.0, timeout_s: Optional[float] = None, profile: bool = False, fact_cache_enabled: bool = False, fact_cache_entries: int = 4, lane_change_abort_enabled: bool = False, interstep_check: bool = False, interstep_threshold_m: float = 2.0, interstep_samples: int = 12)
Pre-concatenates the catalog blob once. Raises `FileNotFoundError`
/ `RuntimeError` for bad/empty rules dir. `timeout_s` bounds
`solve()` only (not `ground()`); on timeout the verdict is unsafe with
a `solver_timeout` sentinel. `None` (default) is unbounded and keeps
frozen artifacts reproducible. `profile=True` (S34, default off)
records `last_profile` per `check()`: `parse_load`, `build_facts`,
`ground`, `solve`, `shown_scan` (ms; `solve` excludes the scan),
`n_facts`, `n_shown`. Default path has no timing overhead and
`last_profile` stays `{}`. `interstep_check=True` (S37) adds a
continuous 0.5 s swept-clearance check between 1 s grid points and
appends a `collision_avoidance` finding tagged `source="interstep"`;
`SafetyLayerPipeline` enables it by default, raw `TrajectoryChecker`
defaults to off for frozen-result compatibility.

### check(trajectory, other_vehicles=None, map_data=None, traffic_lights=None, zones=None, pedestrians=None, weather=None, ego_intent=None, extras=None, include_internal=False, include_constraints=False) -> Tuple[bool, List[Dict]]
- `trajectory` (T,2), T <= 6, meters, ego-frame at `STEP_DT=1.0 s`
  (resample model output first; see N-3a).
- Extended inputs: `zones` (school/construction, explicit
  `active_times` honored), `pedestrians` (`positions` per T),
  `weather` (condition/confidence/severity + caps), `ego_intent`
  (turn/maneuver/lead/platoon/blind-spots/occupancy + durations),
  `extras` (`{'facts': [...]}` raw ASP).
- Returns `(is_safe, violations)`. Shapes: violation/3
  `{rule,vehicle,time}`; violation/4 adds `vehicle2`; hazard/warning/
  insufficient carry `type`. Warnings never count toward unsafe.
- `include_internal=True` appends solver-internal atoms (never
  unsafe): `ttc` (`band`), `threat` (`level`), `comfort` (`score`),
  `future` (`time`), `any`.
- `include_constraints=True` (S13/P1) appends a third tuple element:
  ASP-emitted correction bounds grouped by family
  `{v_max, v_min, x_bounds, y_bounds, x_bounds_range,`
  `y_bounds_range, a_max, lane_center}` with
  integer-cm entries `(t, ...)`. Constraints never count toward
  unsafe and never appear in `violations`; default `False` keeps the
  legacy 2-tuple.
- Agents beyond range are culled (distance + conflict-aware);
  malformed entries skipped. Never mutates inputs.
- A timed-out solve appends `{'rule': 'solver_timeout', 'time': 1,
  'type': 'violation'}` so `is_safe` is `False` (never a silent safe
  result); `include_constraints=True` still returns the 3-tuple.

### get_safe_trajectory(trajectory, **kwargs) -> np.ndarray
Delegates to `TrajectoryCorrector`. Safe input returns the
IDENTICAL object (pinned); unsafe returns a new array.

### lane_index_for(map_data) -> Optional[LaneIndex]
S34: content-keyed `LaneIndex` for the given map (cached on the
checker; rebuilt only when lane geometry or widths change). Used by
`_add_lane_membership_to` and the early gate.

---

## LaneIndex (`src/lane_index.py`) — S34 Phase 1

### LaneIndex(map_data)
Flattens lanes into NumPy arrays (`x1/y1/x2/y2`, `half`, `width`,
lane ids). `content_key(map_data)` hashes geometry + widths;
`n_segments` is the flattened count. Lanes without a numeric width are
skipped (mirrors the historical membership loop).

### in_lane_facts(vehicle_id, trajectory) -> List[str]
One `in_lane_fact(vid,t,lane).` per membership, vectorized with the
same segment-line distance and past-the-end tolerance as
`_add_lane_membership_loop` (the parity oracle).

### nearest_centerline_distance(point) -> (d_min, lane_width)
Clamped point-to-segment distance over all indexed lanes and the width
of the nearest lane; `(inf, None)` when the index is empty. Drives the
off-road gate ratio.

---

## TrajectoryCorrector (`src/corrector.py`)

### __init__(checker, max_iterations=100, params=None, params_file=None, on_failure='raise', record_trace=False)
- `checker` accepted by type or interface (dual-identity tolerant).
- `params` override `configs/correction_strategies.yaml` (7 keys +
  `group_cap` + S34 gate knobs `early_gate_enabled`, `off_road_ratio`,
  `boxed_in_tol_cm`), which override built-ins.
- `on_failure`: `'raise'` (RuntimeError) or `'brake'` (flagged
  `emergency_hold_uncorrectable` hold for upstream takeover).
- `record_trace=True` (S34, default off) writes `last_trace` per
  `correct()`: an iteration-0 state entry, one entry per loop
  iteration (1-based), and a `final=True` verification entry when the
  loop exits. Entries carry `phase`, `iteration`, `check_ms`, `memo`,
  `profile` (empty on a memo hit), `rules`, `times`, `drift_m`,
  `dirty_from`, and `groups` (`{group, rule, time, delta_m}`). S35
  adds `axis`, `sign`, `dx`, `dy` to group entries.
- S35 damping params: `convergence_damping_enabled` (default True; False
  reproduces S34), `conflict_window`, `step_accel_gain`,
  `step_accel_max`, `conflict_damping`, `progress_window`,
  `noop_break_after`, `max_step_m`, and the
  `damping_*_enabled` sub-switches. `last_stats` adds `real_checks`
  and `damping` counters. See `docs/conventions.md` for the exact
  triangle/closed-lane conditions.

### correct(trajectory, **kwargs) -> Tuple[np.ndarray, List[Dict]]
Fixpoint: per-timestep batching with dirty-set guards, per-group
caps, stagnation break (3 identical sets). Advisory findings
(`late_signal`/warnings) pass through as `advisory_no_change`.
Returns `(corrected, applied)` with
`{rule, timestep, correction_type, original_value, corrected_value}`.
After each call, `last_stats` holds
`{iterations, checks, group_counts, elapsed_ms}` (additive profiling).
A `solver_timeout` finding short-circuits to `on_failure`:
`'brake'` returns a flagged `emergency_hold_uncorrectable` hold;
`'raise'` raises `SolverTimeoutError` (a `RuntimeError` subclass).
S34: the initial check requests constraints and runs
`early_gate(...)`; when either proof pattern fires, the fixpoint is
skipped and `on_failure` is applied after one check.

### early_gate(trajectory, violations, constraints, **kwargs) -> Dict
S34: public wrapper over `early_gate_decision` using this corrector's
params. Returns the diagnostics dict (`triggered`, `pattern`,
`reason`, inputs). Disable with `params={'early_gate_enabled': False}`
to reproduce S33 behavior.

---

## CorrectorQP (`src/corrector.py`) — S14/S15, opt-in

### __init__(checker, optimizer=None, optimizer_params=None, max_rounds=3, on_failure='raise', heuristic_fallback=True, bounds='full', revalidate=True, record_trace=False, early_gate_enabled=True, off_road_ratio=1.0, boxed_in_tol_cm=1.0)
- Constrained alternative to the heuristic fixpoint: calls
  `check(include_constraints=True)`, projects the trajectory with
  `ConstraintOptimizer`, then re-validates symbolically each round.
- `bounds`: `'full'` (all emitted bounds), `'caps'`
  (`v_max`/`v_min`/`a_max`), or `'boxes'` (`x_bounds`/`y_bounds`/
  `x_bounds_range`/`y_bounds_range`/`lane_center`) for the P-6 family
  ablation.
- `revalidate`: default `True`. `False` skips the symbolic re-check
  after each solve and returns the raw result; this is the A4
  no-revalidation ablation only, not a production mode.
- `heuristic_fallback=True` delegates unresolved scenes to
  `TrajectoryCorrector` (same `on_failure` contract). **Default
  production corrector remains the heuristic**; QP measured at parity
  on mini (fix rate 0.375 both, `experiments/qp_ablation.json`) and is
  not yet GPU-calibrated (P-21).
- `record_trace=True` (S34, default off) writes `qp_round` entries
  (`round`, `solve_ms`, `status`, `constraint_counts`,
  `revalidate_ms`, `memo`, `profile`, `residual_rules`) and merges the
  heuristic fallback's entries into the same `last_trace` tagged
  `phase='fallback'` (`original_phase` preserved), including the
  `on_failure='brake'` terminal path.
- `early_gate_enabled=True` (S34): after the initial check, skip solve
  rounds and fallback when the two-pattern gate proves infeasibility
  (`pattern='boxed_in'` or `'off_road_start'`). `off_road_ratio=1.0`
  is the calibrated knee; `boxed_in_tol_cm=1.0`. `False` restores S33.
- `heuristic_params` (S35): params forwarded to the internal heuristic
  fallback (e.g. `convergence_damping_enabled`). Defaults to the
  built-in corrector params.

### early_gate_decision(checker, trajectory, violations, constraints, params, map_data=None) -> Dict
Module-level gate proof (S34). Disjunction of Pattern A (boxed-in) and
Pattern B (off-road start); returns `{enabled, triggered, pattern,
reason, ...inputs}`. A solver timeout never triggers. See
`docs/conventions.md` for the exact conditions.

### correct(trajectory, **kwargs) -> Tuple[np.ndarray, List[Dict]]
Same return schema as `TrajectoryCorrector.correct`. `include_*`
kwargs are managed internally and never forwarded to the fallback.
A `solver_timeout` short-circuits before round 1 (rounds=0) to the same
`on_failure` contract; `last_stats` holds `{rounds, status,
elapsed_ms}`.

---

## MultimodalShield (`src/mode_selector.py`) — S35

### __init__(checker, corrector, max_repair_modes=2, gate_params=None)
Selects among K planner modes. Gate params default from the
corrector's params (heuristic) or `gate_params` (QP); pass
`gate_params={'early_gate_enabled': False}` to disable screening.

### select(mode_trajectories, mode_scores, check_kwargs, top_k=None) -> Dict
`mode_trajectories` is `(K, T, 2)` on the checker grid. Stage 1 checks
mode 0, then the rest by score; the first natively safe mode returns
after one check. Otherwise the S34 gate blocks proven-infeasible
modes and the corrector is run on at most `max_repair_modes`
gate-feasible modes (mode hop on failure). Returns
`trajectory`, `is_safe`, `violations`, `selected_mode_idx`,
`modes_checked`, `native_safe_mode_found`, `mode_hop_triggered`,
`gate_blocked_modes`, `mode_diversity`, `selection_ms`,
`repair_attempts`. The same provenance is written to
`corrector.last_stats['mode_selection']` and, when tracing, a
`phase='mode_selection'` entry.

---

## ConstraintOptimizer (`src/constraint_optimizer.py`) — S14

### __init__(params=None)
Knobs: `lr` (0.2), `steps` (50), `tol_cm` (1.0), `lane_pull` (0.05).

### solve(trajectory, constraints, params=None) -> Tuple[np.ndarray, Dict]
Projected-gradient projection of a (T,2) trajectory onto the grouped
ASP bounds, keeping T=0 pinned and staying close to the original.
Returns `(corrected_m, info)` with `status`, `iterations`,
`solve_time_ms`, `pinned_t0`. Pure NumPy (no scipy/GPU); validates
shape/finiteness and raises `ValueError` on bad input. The projection
is per-timestep — horizon-joint solving is P-23.

---

## correction_strategies (`src/correction_strategies.py`)

Single dispatch table: `strategy_for(rule) -> (group, method)`.
Groups: speed/collision/lane/stop/follow/comfort/min_speed (+
`ADVISORY_RULES={'late_signal'}`). `all_known_rules()` feeds the
P-9 registry test. `checker.py` must not duplicate this table.

---

## NuScenesLoader (`src/data_loader.py`)

### __init__(data_dir: str, version: str = "v1.0-mini")
`use_placeholder=True` when the path is missing. Real path uses the
devkit + map expansion (`maps/expansion/*.json`, see
`docs/environment.md`).

### get_scene_sample(scene_idx) -> Dict
`images` (6,3,256,704) uint8, `intrinsics` (6,3,3), `extrinsics`
(6,4,4) cam_T_lidar, `ego2global` (4,4), `timestamp` float.
Middle sample; token cached per scene.

### get_scene_frames(scene_idx, n_past=4) -> list
Consecutive oldest->newest sample dicts ending at the canonical
sample (walks `prev`; repeats at scene start). Powers N-2 warm runs.

### get_trajectory(scene_idx) -> np.ndarray
GT ego poses every 2nd sample (1 s grid), ego-local frame.

### get_map_data(scene_idx) -> Dict
Real extraction around the ego pose (40 m): discretized
lanes+connectors (segments/widths/directions/bike types),
`is_intersection` polygons, tiled crossings/walkways — all in
ego frame. `road_type`/`speed_limit` OMITTED when unposted
(unknown); signal phases are `{}` (honest no-knowledge).
Placeholder: two urban/13.4 lanes + reachable red + scene-9
obstacle (T-9 hostile design).

### get_traffic_lights(scene_idx) -> Dict
`{id: {color, time/times, x, y, radius, arrows}}`; `{}` on real data.

### estimate_ego_status(prev_ego2global, ego2global, dt) -> np.ndarray
(18,) upstream-layout state with pose-derived planar velocity at
indices 6,7; zeros elsewhere (mini has no CAN bus).

### build_context_dump(pred, gt, agents, map_data, inferred_map_attributes=False, inferred_traffic_lights=False) -> Dict
S34: JSON-safe per-scene replay context (`pred_traj`, `gt_traj`,
`agents`, `map_data`, inference flags). Used by
`replay_eval.py --dump-contexts` and
`experiments/profile_iterations_s34.py`.

### context_from_dump(entry) -> Dict
S34: inverse of `build_context_dump`; returns `pred`, `gt`,
`other_vehicles`, `map_data` and the inference flags. CPU-only, so
gate/LaneIndex calibration can re-check frozen contexts without CUDA.

---

## SafetyLayerPipeline (`src/pipeline.py`)

### __init__(planner_path, rules_dir="rules", device="cuda", on_failure="raise", corrector_mode="heuristic", optimizer_params=None, multimodal=False, top_k=1, max_repair_modes=2)
- `corrector_mode`: `'heuristic'` (default `TrajectoryCorrector`
  fixpoint) or `'qp'` (`CorrectorQP` constrained solve + re-validation,
  heuristic fallback on failure).
- `optimizer_params`: forwarded to `CorrectorQP` (`lr`, `steps`,
  `tol_cm`, `lane_pull`); ignored in heuristic mode.
- S35: `multimodal=True` with `top_k>1` screens the planner's K modes
  before correction; `top_k=1` (default) is byte-identical to S34.
  `max_repair_modes` caps corrector attempts across gate-feasible
  modes. The multimodal result adds `mode_selection` and a
  `selection` timing entry.

### run(..., nav_cmd=None, map_data=None, ...) -> Dict
`nav_cmd` (3,) is forwarded to the planner. The multimodal branch
returns `original_trajectory` = selected native `(6,2)`,
`safe_trajectory` = selected/corrected checked `(4,2)`, and
`mode_selection` provenance. K=1 keeps the S34 result schema.

### run(images, intrinsics, extrinsics, ego2global, timestamp, map_data=None, traffic_lights=None, zones=None, pedestrians=None, weather=None, ego_intent=None, extras=None) -> Dict
Predict (6,2 native @0.5 s) -> resample to the checker grid (T=0
anchor + true +1/+2/+3 s, same N-3a grid as calibration) ->
detections to CV agent trajectories (score>=0.5, cap 20, dt=STEP_DT)
-> check -> correct. Returns the native `original_trajectory`
(6,2), the checked `safe_trajectory` (4,2), `horizon_s` (3),
violations, `is_safe`, `inference_time_ms` (+ alias
`pipeline_time_ms`), per-stage `timing_ms`
`{planner,checker,corrector}`, `corrector_mode`, boxes/scores.

### run_batch(data_loader, scene_indices, zones=None, pedestrians=None, weather=None, ego_intent=None, extras=None) -> List[Dict]
Per-scene (or broadcast) context; stable error dicts (same keys,
Nones) instead of raising; `corrector` RuntimeError propagates
from `run()` (pinned).

---

## MetricsCalculator (`src/evaluation.py`)

- `collision_rate(trajs, gt_boxes, pred_boxes)` — yaw-aware
  footprints over static boxes; mismatched batch lengths raise.
- `l2_error(pred, gt)` — validated (T,2) finite inputs; empty -> 0.0.
- `violation_detection_rate` / `false_discovery_rate` (alias kept:
  `false_positive_rate`) — rule+time match, vehicle/vehicle2/type
  compared when both sides carry them.
- `average_inference_time(ms_list)`.

### S34 Phase 2 statistics (module-level)
- `bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0,
  statistic=None) -> {point, lo, hi, n, n_boot, alpha}` — percentile
  bootstrap; empty input -> zeros; one value -> degenerate interval.
- `paired_bootstrap_diff(a, b, ...) -> {..., mean_a, mean_b}` —
  matched-scene mean difference CI; raises on length mismatch.
- `mcnemar_test(a, b) -> {b01, b10, n_discordant, p_value}` — exact
  two-sided McNemar for paired binary outcomes.

---

## S36 additions

### TrajectoryChecker
`__init__(..., fact_cache_enabled=False, fact_cache_entries=4,
lane_change_abort_enabled=False)`. The fact cache is content-keyed and
off by default; `lane_change_abort_enabled` emits the ASP flag that
activates the origin-lane abort corridor. `last_fact_cache_hit` records
the last lookup.

### LaneIndex
`polyline_for(lane_id)`, `reference_polyline(point)`,
`nearest_centerline_point(point) -> (cx, cy, dist, width, lane_id,
tx, ty)`, `cartesian_to_frenet(points, polyline) -> (s, d, theta)`,
`frenet_to_cartesian(s, d, polyline)`. Points beyond the polyline ends
clamp to the endpoint; callers should reject large round-trip errors.

### TrajectoryCorrector / CorrectorQP
- `lane_change_abort_enabled` (default False) routes
  `unsafe_lane_change_gap` / `illegal_lane_change` to the origin-lane
  abort strategy.
- `frenet_repair_enabled` (corrector default True; QP constructor
  default True but forced off when `revalidate=False`),
  `frenet_lane_enabled`, `frenet_longitudinal_enabled`,
  `frenet_collision_enabled`, `frenet_lane_damping`,
  `frenet_max_iterations` (heuristic 4). QP `frenet_max_rounds`
  defaults to 2. False restores S35 Cartesian behavior.

### NuScenesLoader
`get_scene_tokens(scene_idx)`, `get_sample_at(scene_idx, sample_idx)`,
`get_scene_frames_at(..., n_past=4)`,
`get_trajectory_window(..., horizon_steps=4)`,
`get_tracked_agents_window(..., horizon_steps=4)`,
`get_map_data_at(scene_idx, sample_idx)`,
`get_scene_windows(..., sample_stride=4, n_past=4, horizon_steps=4,
max_windows=None)`, `get_window_context(...)`.

### evaluation.py
`cluster_bootstrap_ci(values, clusters, n_boot=10000, alpha=0.05,
seed=0)` and `paired_cluster_bootstrap_diff(a, b, clusters, ...)`
resample whole scene clusters; values and clusters must align.
