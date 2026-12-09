# Conventions — ASP Safety Layer (DC-2)

Single reference for the units and contracts every rule, builder,
and test assumes. AGENTS.md Subdivision 3's original float-based
schema is superseded by this + `asp_traffic_rules.md`.

## Units and frames

- Positions are meters in code, **integer centimeters (x100)** in ASP.
  `checker.SCALE_FACTOR = 100`. All ASP arithmetic is integer-only:
  no floats, no `sqrt()`; squared distances replace Euclidean ones.
- Timesteps `T` are `0..5` (6 total). `checker.STEP_DT = 1.0 s` is the
  canonical step every speed/gap threshold is derived for (pinned by
  `test_step_dt_contract`). Model-native 0.5 s outputs MUST be
  resampled before `check()`; calibration and `pipeline.run()` both
  anchor T=0 at the ego pose and stamp `horizon_s` (3 s pred, blind
  beyond).
- Trajectories are ego-frame `(T, 2)`, x = forward, y = left.
  Map layers are global in nuScenes data and converted to ego frame
  by the loader (`_map_to_ego_frame`) before checking.
- S37 frame contract: SparseDrive emits cumulative waypoints in the
  LIDAR_TOP frame. `frames.LidarEgoTransform` applies the per-sample
  `ego_T_lidar` calibration once at the planner boundary (predictions,
  detections, velocities, and multimodal modes). The checker, map,
  agents, and GT remain ego-frame. A plan that already carries a T=0
  anchor keeps `trajectory[0] == [0, 0]`; only `t > 0` is transformed.
- S37 anchor contract: T=0 is the current ego pose and is never moved
  by a correction. A T=0 finding that depends on the `0 -> 1` segment
  (heading / swept clearance) may be repaired by editing T=1; a purely
  positional T=0 finding is reported `start_state_uncorrectable`.
  `TrajectoryCorrector.last_stats['anchor']` records the evidence.
- Clingo integers are 32-bit: keep every product below ~2e9
  (decimeter units, sign-split abs forms, banded lookups).

## Speed semantics (GAP-3/GAP-9)

- `speed(V,T,S)` / `speed2(V,T,S)` / `velocity_sq(V,T,S)` are SQUARED
  speeds in (cm/step)^2. Limit/cap facts (`speed_limit`,
  `zone_speed_limit`, `vru_speed_cap`, `min_speed_limit`,
  `confidence_speed_cap`) stay LINEAR (cm/step); rule bodies square
  them at comparison (`S2 > Limit*Limit`).
- 50 km/h default cap = 1389 cm/step, squared = 1929321. It applies
  ONLY to bare trajectories (no mapped lanes); mapped-but-unposted
  roads stay silent (N-1).

## Fact naming

- `pos(V,T,X,Y)` + `vehicle(V)` are the only required inputs.
  `point/4` aliases `pos/4`.
- `gap_dist` = Euclidean total separation (cm). True along-track is
  `longitudinal_gap` (signed, + = ahead). `following_gap` mirrors
  `gap_dist` from the follower perspective. `closing_rate` =
  instantaneous velocity-projection closing speed (cm/step, >= 0).
- `about_to_enter` = approach band + motion toward center
  (`approaching_zone`) or holding at the stop line. `approaching/3`
  with a vehicle second arg is vehicle-vehicle convergence (R6.4);
  with a numeric second arg, a merge endpoint (R15.3).
- `stopped_before` = stopped NEAR the feature (not anywhere);
  `yielding_maneuver` = stopped anywhere (intentional, R6.4).
- `stopped(V,0)` holds via zero heading (velocity needs T-1).
- Agent vehicles are `vehicle_{i}` in array order. `emergency_vehicle`
  facts must reuse those ids. Planner boxes are `[x,y,z,w,l,h,yaw]`
  with planar `[vx,vy,vz]` kept separately as `velocities`.
- Internal arbitration atoms (`ttc_band`, `threat_level`,
  `comfort_score`, `future_violation`, `any_violation`) surface only
  via `check(include_internal=True)` and never count toward unsafe.

## Correction contract

- `TrajectoryCorrector` owns all strategies (single dispatch table in
  `correction_strategies.py`). `checker.get_safe_trajectory`
  delegates; safe input returns the IDENTICAL object.
- Fixpoint: per-timestep batching with dirty-set guards, per-group
  caps (`group_cap`), stagnation break on period-1 repeats and on
  period-2/3 cycles measured by **cycle-maximum drift** at stride `p`
  (`stagnation_cycles=3`, `max_stagnation_drift_m=10.0`). Period-2
  bounded/divergent cycles break; period-3 bounded cycles are allowed
  to keep resolving (scene-8 evidence). Lane keeping is tail-rigid.
  Terminal failure is `RuntimeError` ('raise') or a flagged
  `emergency_hold_uncorrectable` ('brake').
- `TrajectoryChecker(timeout_s=...)` bounds `solve()` only. A timeout
  appends the `solver_timeout` sentinel (`time=1`, `type=violation`) so
  the verdict is unsafe; correctors short-circuit to `on_failure`
  (`raise` -> `SolverTimeoutError(RuntimeError)`, `brake` -> hold).
  Default `None` keeps frozen results.

## Per-call memoization (S33, `s32` artifacts)

- Both correctors keep a **per-call** memo keyed by the exact
  integer-centimeter ego trajectory the checker flat-maps
  (`int(round(coord * 100))`) plus the `include_constraints` /
  `include_internal` flags. Context (map/agents/lights) is invariant
  within one `correct()` call by contract.
- Hits return deep copies; `last_stats['memo_hits']` records them.
  Cached verdicts are bit-identical to a fresh `check()` because the
  checker itself rounds coordinates to centimeters before grounding.

## Context-gated catalog subsetting (S33)

- `check()` may omit a rule family only when **every** body in that
  file requires a context fact group that is absent: environmental
  (no `weather`), traffic_control (no `traffic_lights`), turning and
  overtaking (no `ego_intent`), emergency (no `zones` and no
  `fixed_obstacles`), intersection_behavior (no lights, intent, or
  pedestrians).
- `extras` disables subsetting entirely (raw ASP can name any
  predicate). The full 15-file blob remains the fallback, and
  `helpers.lp` (with the `#show` block) plus comfort arbitration are
  never dropped.
- Parity is exact and tested: the subsetted path must return the same
  `(is_safe, violations, constraints)` tuple as the full blob on all
  GT/pred dump scenes and on the 8-context edge battery.

## Opt-in map/signal inference (S33; default OFF)

- `NuScenesLoader.get_map_data(..., infer_map_attributes=False)`:
  when enabled, a lane is `highway` iff width >= 3.8 m, chord/arc >=
  0.97, arc >= 40 m, and no intersection overlap; otherwise `urban`.
  Limits are stored in **m/s** (22.35 highway, 13.4 urban) and the
  ASP builder scales them x100. This is a geometry proxy, not posted
  law; the N-1 default omits both keys.
- `infer_traffic_lights(map_data, agents, ego_trajectory)` emits a red
  state (`times: [0..5]`) only when the ego is closing on an
  extracted intersection and a stopped lead agent sits 0-25 m ahead,
  within 3.5 m lateral, before the center. `infer_controls_approach`
  maps the iid to the nearest ego lane. Default off.
- Harness summaries stamp `inferred_map_attributes` and
  `inferred_traffic_lights`; inferred runs must never be confused
  with raw-annotation baselines.

## Constraint atoms (P1, 2026-10-03)

- Emitted alongside violation/hazard heads, collected only via
  `check(include_constraints=True)`; `#show` block lives in
  `helpers.lp`. Units are cm / cm-step integers like all ASP facts.
- `constraint_v_max(V,T,Limit)` / `constraint_v_min(V,T,Limit)`:
  linear cm/step caps/floors (rules square at comparison).
- `constraint_x_bounds(V,T,Min,Max)` /
  `constraint_y_bounds(V,T,Min,Max)`: allowed-region boxes in cm.
- `constraint_x_bounds_range(V,T0,T1,Min,Max)` /
  `constraint_y_bounds_range(V,T0,T1,Min,Max)`: coupled corridor
  over `[T0,T1]` in cm (P-23; one shared lateral offset).
- `constraint_a_max(V,T,Limit)`: cm/step^2 accel bound (comfort).
- `constraint_lane_center(V,T,Y)`: preferred lateral position, cm.
- Python shape: `{'v_max': [(t, limit), ...], 'v_min': [...],
  'x_bounds': [(t, min, max), ...], 'y_bounds': [...],
  'x_bounds_range': [(t0, t1, min, max), ...],
  'y_bounds_range': [(t0, t1, min, max), ...],
  'a_max': [...], 'lane_center': [(t, y), ...]}` (see
  `TrajectoryChecker._group_constraints`). Rules without a natural
  bound document their exemption in-file ('documented exemption').

## QP solver contract (P3/P4, 2026-10-03)

- `ConstraintOptimizer.solve(traj_m, constraints_dict)` -> (corrected
  meters, info {status, iterations, solve_time_ms, pinned_t0}).
  Pure NumPy; defaults lr 0.2 / 50 steps / 1 cm tol / 0.05 lane pull.
- T=0 (ego pose) is never moved. Overlapping bounds: tightest box
  and minimum cap win; a disjoint intersection (max(lo) > min(hi))
  collapses to the midpoint so feasibility cannot lock permanently.
  v_min skips directionless (stopped) segments.
- `CorrectorQP.correct()` returns the heuristic 5-key applied-entry
  schema with `rule='qp_optimization'` (plus fallback entries when
  the heuristic finishes the fix). Safe input returns a copy and [].

## Corrector selection (2026-10-03)

- `SafetyLayerPipeline(corrector_mode='heuristic'|'qp')`, default
  heuristic. `run()` stamps `corrector_mode`; error dicts carry it
  too (schema parity). `run_calibration.py --corrector` mirrors the
  flag and stamps `corrector_mode` in the JSON summary.
- P6-lite reading: on frozen cold preds QP matches the heuristic fix
  rate with lower mean latency, but both fail the same re-route
  cases -- constrained nudging is not re-routing. Closed-loop and
  warm-data numbers stay open.

## Bound families (P6 ablation, 2026-10-03)

- `CorrectorQP(bounds='full'|'caps'|'boxes')`. caps = limit-type
  bounds (v_max/v_min/a_max); boxes = region-type bounds
  (x_bounds/y_bounds/range families plus the lane_center preference).
  Filtering is
  applied to the initial constraints AND every rounds-loop
  re-check. Subset runs disable heuristic fallback so fix rates
  measure the family, not the fallback.

## Hold-back boxes (S17 fix, 2026-10-03)

- Following/longitudinal/platoon AND threat/clearance bounds are
  ONE-SIDED: an ahead threat caps ego at (threat - gap) with the far
  side open at +-1000000 cm; a behind/beside threat mirrors. Centered
  boxes are forbidden for these rules (they attract closest-point
  optimizers). Side comes from the signed gap (R4.2) or X/Y ordering
  in ego frame (R3.2/R15.2, R4.1/R4.5/default, R8.4, R11.4, R13.1).
- Known limit: static boxes are per-timestep; against moving
  threats with tail coupling, rounds can still hit
  `projection_cycle` (scene-8 class). The measured P-23 ceiling is
  emission coverage; do not raise max_rounds to compensate.

## Profiling and iteration trace (S34 Phase 0, 2026-11-09)

- All instrumentation is opt-in and default-off; timing calls are
  guarded, so frozen results and the production paths are unchanged.
- `TrajectoryChecker(profile=True)` writes `last_profile` per
  `check()`: `parse_load`, `build_facts`, `ground`, `solve`,
  `shown_scan` (ms; `solve` excludes the scan so the spans are
  additive), plus `n_facts` (non-empty fact lines) and `n_shown`.
- `TrajectoryCorrector(record_trace=True)` writes `last_trace` per
  `correct()`: one iteration-0 state entry, one entry per loop
  iteration (1-based), and a `final=True` verification entry when the
  loop exits. Each entry carries `phase`, `iteration`, `check_ms`,
  `memo`, `profile` (empty on a content-memo hit), `rules`, `times`,
  `drift_m`, `dirty_from`, and `groups`
  (`{group, rule, time, delta_m}` per applied correction).
- `CorrectorQP(record_trace=True)` writes `qp_round` entries
  (`round`, `solve_ms`, `status`, `constraint_counts`,
  `revalidate_ms`, `memo`, `profile`, `residual_rules`) and merges the
  heuristic fallback's entries into the same `last_trace`, tagged
  `phase='fallback'` with `original_phase` preserved. The merge runs
  on the success, brake and raise paths.
- Replay artifacts: `replay_eval.py --trace-out FILE` enables both
  flags and writes per-scene traces; `--dump-contexts FILE` writes
  JSON-safe `(pred_traj, gt_traj, agents, map_data)` contexts
  (`build_context_dump` / `context_from_dump` in `data_loader.py`) so
  gate/LaneIndex calibration can run CPU-only. The warm 10-scene dump
  lives at `experiments/warm_contexts_s34.json`;
  `profile_iterations_s34.py --from-contexts <dump>` re-traces without
  CUDA.
- Phase 0 decision gate (frozen scenes 6/7): `build_facts` 29.8% >
  25% (33.9% warm) -> LaneIndex is Phase 1; `ground+solve` 53.1% <
  60% (54.5% warm) -> multi-shot is expected null; iteration count on
  the fixed scenes is the secondary lever.

## LaneIndex (S34 Phase 1, 2026-11-09)

- `src/lane_index.py` flattens `(lanes, lane_width)` into contiguous
  NumPy arrays (`x1/y1/x2/y2`, `half`, `width`, lane ids) and is
  content-keyed by `content_key(map_data)` (geometry + widths only).
  Lanes without a finite numeric width are skipped, exactly like the
  historical membership loop.
- `in_lane_facts(vid, trajectory)` mirrors
  `_add_lane_membership_loop`: perpendicular distance to the segment
  LINE within half-width, with the past-the-end tolerance
  `e*(e+seg_len) <= width^2`; one fact per `(vid, t, lane)` (duplicates
  are collapsed; ASP semantics are unchanged). The checker caches one
  index via `lane_index_for(map_data)`; the loop remains the parity
  oracle.
- `nearest_centerline_distance(point)` returns the clamped
  point-to-segment distance and the width of the nearest lane, over
  all indexed lanes.
- Calibration benchmark (ego + agents, best-of-3, 20 pred contexts):
  the loop takes 22.3 ms vs 7.3 ms for LaneIndex (2.7x on the
  membership slice). Parity is 40/40 contexts; see
  `experiments/early_gate_calibration_s34.md`.

## Early uncorrectable gate (S34 Phase 1)

- `early_gate_decision(checker, trajectory, violations, constraints,
  params, map_data=None)` returns a diagnostics dict
  (`triggered`, `pattern`, `reason`, inputs). It is a **disjunction**
  of two proof patterns (amended 2026-11-09; the original conjunction
  was vacuously inert):
  - **boxed_in**: at some `t ∈ {1,2,3}`, a lower-open X bound holds
    ego behind its planned position (`hi < ego_x(t) - tol`) or forces
    reverse (`hi < ego_x(0) - tol`), the merged Y interval at `t` is
    empty or narrower than 1 m, and residual collision/lane/follow
    findings at `t` include `lane_keeping`.
  - **off_road_start**: `lane_keeping` at `t=0` and `t=1`, and
    `d_min / width_nearest > off_road_ratio` at t=0 (or the minimum
    over t=0/1).
- Defaults: `early_gate_enabled=True`, `off_road_ratio=1.0`
  (calibrated knee: fixed scenes ≤ 0.09, the off-road give-up 1.14),
  `boxed_in_tol_cm=1.0`. `early_gate_enabled=False` reproduces S33.
- Both correctors run the gate after the initial check and
  short-circuit to `on_failure` (heuristic: one check; QP: zero
  rounds, no fallback). The heuristic's initial check requests
  constraints and seeds the plain 2-tuple memo entry, preserving the
  S33 first-iteration memo hit. `last_trace` gets a
  `phase='early_gate'` entry.

## Statistics and scale-out (S34 Phase 2, 2026-11-09)

- `src/evaluation.py` exposes `bootstrap_ci(values, n_boot=10000,
  alpha=0.05, seed=0)` (percentile interval; empty -> zeros, single
  value -> degenerate), `paired_bootstrap_diff(a, b, ...)` (matched
  scenes; raises on length mismatch), and `mcnemar_test(a, b)` (exact
  two-sided binomial on the discordant pairs). Binary values give
  rate CIs.
- `experiments/scaleout_utils.py`: `select_scenes(total, scenes,
  start_scene, max_scenes, shard)` (explicit > range > `i/n` shard),
  `parse_shard`, `load_resume`/`append_resume` (per-scene JSONL keyed
  by scene id), and `leave_one_out` (full mean, LOO min/max/spread,
  most influential scene).
- Both harnesses accept `--version`, `--start-scene`,
  `--max-scenes`, `--shard i/n`, `--resume FILE`, and
  `--dump-contexts`; summaries stamp `scene_ids`, `data_version`,
  `shard`, `start_scene`, `max_scenes`, `resume_file`, plus CI and
  LOO blocks. Resume skips completed scene ids and appends one JSONL
  row per finished scene; the aggregates are reconstructed from
  those rows.
- The 10-scene mini split is the only on-disk data; the 50-100 scene
  / `v1.0-trainval` run is data-blocked. CIs on 10 scenes are wide
  and must not be read as population estimates.

## Configuration files (S34 housekeeping, 2026-11-10)

- `configs/default.yaml` is a **human-readable reference schema**;
  no loader reads it. Runtime defaults live on the constructors
  (`TrajectoryChecker`, `TrajectoryCorrector`, `CorrectorQP`,
  `SafetyLayerPipeline`), and the only loaded YAML is
  `configs/correction_strategies.yaml` (filtered to `DEFAULT_PARAMS`).
  The reference mirrors the S34 values (`group_cap: 40`,
  `early_gate_enabled: true`, `off_road_ratio: 1.0`,
  `nav_cmd: [1, 0, 0]`) plus S35 damping (`convergence_damping_enabled:
  true`, `top_k: 1`) and S36 Frenet (`frenet_repair_enabled:
  true`, `frenet_max_iterations: 4`) but is not a contract.

## Convergence damping (S35, default ON)

- `TrajectoryCorrector` params: `convergence_damping_enabled` (True),
  `conflict_window` (3), `step_accel_gain` (0.5), `step_accel_max`
  (2.0), `conflict_damping` (0.5), `progress_window` (8),
  `noop_break_after` (2), `max_step_m` (6.0). Sub-switches
  `damping_joint_enabled`, `damping_two_cycle_enabled` (False after
  the measured frozen-0 regression), `damping_accel_enabled`,
  `damping_noop_guard_enabled`, `damping_progress_cap_enabled`.
- `last_stats` adds `real_checks = checks - memo_hits` and a `damping`
  dict (`joint_steps`, `conflict_damped`, `accelerated`,
  `noop_breaks`, `progress_breaks`). Trace group entries add `axis`
  (`x`/`y`), `sign`, `dx`, `dy`; `drift_m` is filled per iteration.
- Cycle-2 triangle (two `longitudinal_clearance`/follow steps plus
  one `lane_keeping`, same t +/- 1, opposite signs, growing drift) is
  replaced by one tail-rigid joint step toward the lane center plus a
  bounded escape offset, clipped by emitted Y bounds and
  `max_step_m`. A closed-lane residual (`sidewalk_encroachment`,
  `bike_lane_encroachment`, `restricted_lane`) exempts the frozen
  scene-8 bounded period-3 class. `max_step_m` applies to the lane
  group only.
- `convergence_damping_enabled=False` reproduces S34 behavior.
  Measured calibration: `experiments/convergence_damping_s35.json`
  (frozen 0.375, warm 0.600, A4 1.00; warm real checks 257 -> 172).

## Multimodal K-best (S35, default OFF / top_k=1)

- `SparseDrivePlanner.predict_multimodal` /
  `predict_frame_multimodal` require `planning` (3, 6, 6, 2) and
  `planning_score` (3, 6); the selected command's modes are sorted by
  score (mode 0 = `final_planning`) and returned with
  `mode_trajectories`, `mode_scores`, `selected_mode_idx`,
  `mode_trajectories_all` (3,6,6,2), `mode_scores_all` (3,6),
  `cmd_idx`. Missing keys or an argmax mismatch raise.
- `MultimodalShield` (`src/mode_selector.py`) screens mode 0, then the
  rest by score with the S34 gate; native-safe returns immediately,
  otherwise it repairs at most `max_repair_modes` gate-feasible modes
  and hops on failure. Provenance lives in
  `corrector.last_stats['mode_selection']` and a
  `phase='mode_selection'` trace entry.
- `SafetyLayerPipeline(multimodal=False, top_k=1,
  max_repair_modes=2)`; `top_k=1` is byte-identical to S34. K=6/K=18
  measured null (`experiments/multimodal_shielding_s35.md`); default
  stays K=1.

## S36 fact cache (opt-in)

- `TrajectoryChecker(fact_cache_enabled=False)` is the default. When on,
  invariant map/agent/context facts are cached by content (map/agent D7
  keys + small context payload) and ego-delta facts are rebuilt per
  check. `extras` is re-emitted in the delta layer; the culled agent
  set remains ego-dependent. The 40-context fact-text/verdict/constraint
  parity is exact; build/check timing regressed (-5.0% / -3.2%), so
  the default stays False.

## S36 lane-change abort (opt-in)

- `lane_change_abort_enabled=False` default. When on, the checker emits
  `lane_change_abort_enabled.`; `lane_discipline.lp` adds the guarded
  origin-lane `constraint_y_bounds`/`constraint_lane_center` and
  `x/y_bounds_range` atoms. The corrector maps `unsafe_lane_change_gap`
  and `illegal_lane_change` to the origin-lane abort strategy. Measured
  null on Warm 4; flag stays off.

## S36 Frenet repair (default ON)

- `LaneIndex` builds ordered per-lane polylines and exposes
  `nearest_centerline_point`, `cartesian_to_frenet`,
  `frenet_to_cartesian`, and `reference_polyline`. `s` is arc length,
  `d` is signed left-normal offset.
- `frenet_repair_enabled=True`; heuristic longitudinal/lane/collision
  strategies use (s,d), with a 4-iteration budget before Cartesian
  fallback. QP post-projects solved candidates for the first 2 rounds.
  Sub-switches `frenet_lane_enabled`, `frenet_longitudinal_enabled`,
  `frenet_collision_enabled`, `frenet_lane_damping`,
  `frenet_max_iterations`; False restores S35.

## S36 strided windows

- `NuScenesLoader.get_scene_tokens/get_sample_at/get_scene_frames_at/
  get_trajectory_window/get_tracked_agents_window/get_map_data_at/
  get_scene_windows/get_window_context`. A window is a 4-point / 3 s
  checker grid at an anchor with 4 history and 6 future keyframes at
  2 Hz. Default single-anchor path is unchanged. `cluster_bootstrap_ci`
  resamples whole scenes; do not treat windows as independent.
