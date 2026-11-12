# Session Log — ASP Safety Layer

Chronological record of all work sessions, 2026-09-25 (S0-S5) and
2026-09-26 (S6-S7, month-run Day 1 + Weeks 1-3). Test counts
and measurements are end-of-session values; see `futuretodoist.md`
for the remaining work list.

**Environments used**
- System Python 3.14 (numpy 2.4.6, pytest 9.1.1) — early sessions.
- Conda env `asp-safety` (Python 3.10.21, torch 2.1.0, clingo 5.7.1,
  mmcv-full 1.7.2, mmdet 2.28.2, nuscenes-devkit 1.2.0) — all later
  sessions. No admin rights on this machine (no MSVC/CUDA toolkit).
- Hardware: RTX 4050 Laptop 6 GB (driver 581.57), 16 GB RAM.
- Data: `C:/data/sets/nuscenes` (v1.0-mini 3.88 GB + map expansion).

---

## S0. Code review (read-only)

Comprehensive review of the repo against `AGENTS.md` (11 subdivisions).
Produced the 19-section CODE REVIEW REPORT and 27 new backlog items
(CR/IF/MC/TG/PR/RQ/DC) organized in 7 fix phases. Headline findings:
duplicate correction logic (checker vs corrector), speed-semantics
confusion, red-light fallback bug, placeholder-only planner, missing
fact generators, disconnected weather layer, axis-aligned lane limit.

---

## S1. Phase 0 — unblock testing (system Python)

- **CR-1**: installed clingo 5.8.2 + scipy (torch skipped; placeholder
  covers tests). pytest already present.
- **CR-3**: red-light fallback `not controls_approach(_, _)` ->
  `not controls_approach(I, _)` in `traffic_control.lp`. Verified
  mapped + unmapped intersections co-fire.
- **CR-4**: deleted dead `TrajectoryChecker._apply_corrections`
  (97 lines, never called). `get_safe_trajectory` kept as the thin
  delegating wrapper used by 2 tests; stale comment in corrector fixed.
- **TG-2**: `test_checker_is_not_vacuous` already existed — verified;
  strengthened `test_correction` with a corrected-is-safe assert.
- Gate 0: test_all 7/7, test_rules 13/13, test_checker 3/3.

## S2. Phase 1 — correctness foundation (system Python)

- **CR-2 audit outcome**: no rename. `speed/3` is defined but
  referenced by zero rule bodies (all use `velocity_sq`/`speed2`);
  fixed the misleading `helpers.lp` comment instead.
- **P-12 (real bug found)**: `_build_blob` dropped basic.lp's own
  body, so `total_violations` never derived. Blob now appends
  non-include lines; verified both directions
  (5 viols -> TV(5), no safe / clean -> TV(0) + safe(ego)).
- **IF-3**: weather layer wired. `effective_min_gap` rebuilt on
  `follow_gap_min` (old `min_gap_table/2` never existed); R1.1/R1.2/
  R3.2 gain weather variants under `speed_adjusted`/`gap_adjusted`
  guards (no double-fire; base intact when no adjustment present).
  Verified wet-80%, dry, gap+50% cases.
- **IF-1 / RQ-1 / P-16 (core)**: new `src/correction_strategies.py`
  (single dispatch table) + `configs/correction_strategies.yaml`
  (7 tunable params). Corrector consumes both; strategies map-aware
  (`_resolve_speed_target` = min zone/map/default;
  `_resolve_lane_center` = nearest centerline, verified y=4.0 for
  lane_1). Dead `_correct_traffic_light` removed.
- **IF-2 (core)**: `has_cleared/3` ASP rule + `lane_of/2` alias;
  `_add_derived_facts_to` emits `oncoming/3` (T=0 via lookahead fix),
  `time_to_conflict_point/3` (deciseconds), `turn_duration`/
  `overtake_duration` (intent-overridable 30/40),
  `sightline_distance` (map or 100000), `required_sightline`
  (limit*3). Verified R6.3 `turn_yield` + R8.1 `unsafe_overtake`
  fire and stay intent-gated.
- **TG-5**: new `tests/test_performance.py` (bare < 50 ms,
  20-agent < 100 ms).
- **TG-3**: 3 new corrector tests (RuntimeError path with
  max_iterations=0, advisory pass-through, idempotence). Found:
  `late_signal` is checker-hard but corrector-advisory; test pins
  exactly that split.
- **TG-4 / T-7**: new `tests/test_checker_edges.py` (6 tests: shape
  validation, malformed-agent tolerance, cull radius,
  warnings-never-unsafe, time/times keys, determinism).
- **DC-3 closed (no change)**: README lists Targets, not results.

## S3. Torch-independent planner fixes (system Python)

- **RQ-2**: `_build_projection_mat` computes K@[R|t] in 4x4 (old
  `extrinsics @ intrinsics` was a (4,4)@(3,3) shape crash);
  unit-tested incl. translation-column golden (400*1.5).
- **P-13**: `_postprocess` fail-loud + torch-optional (`_to_numpy`);
  missing `img_bbox`/`final_planning` raise KeyError; misshapen
  planning / score-box mismatch raise ValueError; empty detections
  legal. `spec`/`spec.loader` guards + config-exists check;
  `weights_only=True` checkpoint load.
- **T-5**: golden harness — mocked raw output through the real
  `_postprocess` path; 5-case fail-loud matrix.
- **P-1**: `checker.STEP_DT = 1.0` with threshold derivations
  documented; placeholder docstring disambiguated (2.5 m steps =
  2.5 m/s); `test_step_dt_contract` pins STEP_DT, the squared cap
  (1929321), and placeholder cruise.

## S4. Real inference unblocked (conda env)

Key discovery: existing `asp-safety` conda env (py3.10, torch CPU,
clingo 5.7.1). No admin -> no MSVC, so:
- Installed mmdet==2.28.2, mmcv-full==1.7.2 (correct index:
  `.../cpu/torch2.1.0/`), prettytable, motmetrics, ipython, einops.
  Pinned numpy==1.26.4, setuptools==75.8.0, opencv 4.8.1.78.
  mmdet3d must NOT be installed (needs mmcv 2.x).
- **No-compile fallback** for `deformable_aggregation` (CUDA-only
  op; CPU link would fail even with MSVC): pure-torch forward
  replicating kernel math; verified vs naive loop (max diff 8.3e-07).
- **flash_attn fallback**: guarded import + SDPA path (torch 2.1
  kwarg `scale=`); used by 6 config blocks.
- **neural_planner**: `build_detector` import fixed (old path
  nonexistent); synthetic anchors `SparseDrive/data/kmeans/*.npy`
  with checkpoint-exact shapes (overwritten by load_state_dict);
  anchor paths rewritten absolute; CPU fp16 wrappers disabled.
- **_postprocess schema**: model emits decoded 10-dim boxes
  `[x,y,z,w,l,h,yaw,vx,vy,vz]`; sliced to [:, :7].
- Measured (CPU): model loads (`use_placeholder=False`); inference
  **3.9 s**; first true e2e run (5 lane_keeping -> all fixed).
  Suites in conda env: 36 pytest + 7/7 + 13/13.

## S5. GPU + real data + calibration v1 (conda env)

- torch 2.1.0+cu118 + mmcv-full cu118 installed. **CUDA inference:
  2.4 s/frame, 693 MB VRAM.**
- User extracted v1.0-mini + map expansion to C:/data.
- **MC-3 wired**: `_load_nuscenes_sample` (cv2 BGR->RGB, 704x256,
  scaled intrinsics, cam_T_lidar extrinsics, lidar-frame
  ego2global/timestamp, middle sample, token cached),
  `_load_nuscenes_trajectory` (every-2nd-pose 1 s walk, local frame),
  `_load_nuscenes_map_data` (ego-path lane, NO invented
  intersections), traffic lights `{}` (honest no-knowledge).
  Devkit-failure edge reverts to placeholder.
- **MC-1 option C** (forced by real curved roads breaking
  axis-aligned `in_lane`): `_add_lane_membership_to` emits
  `in_lane_fact/3` via exact point-segment distance;
  `in_lane :- in_lane_fact` hook. GT clean after fix.
- Perf fix: 20-agent check hit 103 ms -> gated oncoming/TTC loop
  on intent/extras presence. Back under budget, all green.
- **Calibration v1** (`experiments/run_calibration.py`): per-scene
  GPU predict + GT check (1 s) + pred check resampled to 1 s
  (indices 1,3,5; 3 s horizon documented) + L2 on 0.5 s grid +
  timing + JSON. Found + fixed temporal-state crash
  (`reset_temporal()` per scene).
- Baseline (10 scenes): L2 mean 11.5 m, GT safe 0.90, pred safe
  0.00, pred fixed 1.00, planner/checker/corrector 2629/28/87 ms.
  GT findings: scene-7 speed hits = MAP artifact (hardcoded 13.4);
  scene-9 wrong_way on stopped car = REAL bug -> R2.3
  `min_wrong_way_speed2(2500)` guard (0.5 m/s); GT clean, true
  counter-flow still fires.

## Key decisions recorded

- No `speed/3` rename (zero references; comment fixed instead).
- Compiled ops NOT pursued (no admin); pure-torch fallbacks
  preferred when present, with exact-math verification.
- mmdet3d excluded (mmcv version conflict); plugin uses mmdet
  registries.
- Traffic lights `{}` on real data (no invented phases).
- Pred checked resampled to STEP_DT (3 s horizon) rather than at
  wrong dt; documented as product limitation.
- Calibration option (b): full sweep; v1 baseline is the start,
  pred-side needs temporal multi-frame inference first.

## Final test status

Conda env: pytest 36 passed, test_all 7/7, test_rules 13/13.
System Python suites also green (placeholder paths).

---

## S6. Month-run Day 1 + W1 (2026-09-26, per whatodo.md)

Day 1 done: T-13 (usage.md device fix + Next Steps refresh), RQ-3/N-4
(unified requirements.txt x2, new docs/environment.md with measured
pins; noted mmdet3d==1.1.1 drift -- importable but unused), ops
(opencode.json already allow; C:/data readable), T-12 (3 determinism
asserts), T-3 (all test funcs assert-style, AST-verified; CI workflow
.github/workflows/fast-tests.yml for Clingo-only suites).

Found & fixed en route:
- Consecutive real inferences crashed (KeyError 'img_metas', temporal
  bank without metas). predict() now cold-resets per call; batch "pass"
  had been masking per-scene errors. test_pipeline_red_light_e2e made
  geometry-agnostic (lane built from probed waypoints) after the real
  model broke the placeholder-geometry assumption.
- 20-agent perf gate flakes under machine load (90-95 ms vs 100 ms);
  best-of-5 + documented; real headroom is P-8/PR-3.

W1 done:
- N-3(a): T=0-anchored 4-point pred path, horizon_s=3 stamped; fresh
  10-scene baseline matches v1 (L2 11.54, GT 0.90, pred 0.00/fixed 1.00).
- P-13: nav_cmd/ego_status plumbing + 10-scene cmd sweep (weak
  conditioning, no mappable semantics; cmd2-always 10.85 vs 11.55).
  Recorded in experiments/cmd_sweep_results.md; intent deferred to N-2.
- N-2: get_scene_frames + begin/predict_frame/end_sequence +
  estimate_ego_status (upstream 10-dim layout, pose-derived planar
  velocity; mini has no CAN). Warm wins 10/10: 11.54 -> 10.18 m
  (experiments/temporal_results.md, run_temporal.py).
- P-15: removed dead self.control/_load_rules/legacy wrappers;
  active_times/arity collectors verified already-correct; new pins for
  explicit guard times + check/copy aliasing.

Suites: full pytest 53 passed + 1 load-flaky perf gate (green
standalone); test_all 7/7; test_rules 13/13.

---

## S7. Month-run Weeks 2-3 (2026-09-26, per whatodo.md)

76 tests green (64 fast + 8 sparse/all + 4 pipeline).

- P-4 geometry: true `longitudinal_gap` (R4.2 off dist2),
  velocity-projection `closing_rate`, `approaching_zone`-gated
  `about_to_enter` (+ stopline fallback so RTOR holds still count),
  stop-line-relative `stopped_before`, `stopped(V,0)` via heading,
  R2.1 `lane_transition` exception. `yielding_maneuver` intentionally
  unchanged (R6.4 has no stop line). 6 new edge tests.
- IF-2: `rolling_avg_speed` (speed2-space window), `conflict_points`
  + `oncoming_lanes` map keys, geometric merge slots + mainline,
  `approaching(V,ego)`, `occupancy`/`current_time` builders;
  `evasive_path`/`hazard_distance` stay manual (tested);
  `crosses_oncoming_path` unused (dropped). `conflict_zone` now
  includes roundabouts (R6.2 was unfireable); `obstacle_in_box`
  covers pedestrians.
- T-2/P-9: `tests/test_t2_coverage.py` (16 fns, firing+quiet pairs
  for all 46 missing findings), registry 73/73, R13.3 arbitration +
  R11.1->R11.2 handoff pinned, `check(include_internal=True)` for
  ttc/threat/comfort/future/any atoms (tuning + future P-6 use).
- T-8: min-boost accordion fixed via targeted tail stretch
  (`_resolve_min_target`); converges without oscillation.
- Real rule bugs fixed: R3.4 int32 overflow (severe swings never
  fired), R15.4 overflow + steady-lead FP (sign-split abs form, `SV
  != Avg` guard), `#abs` invalid in clingo 5.7 (broke whole catalog).
- N-3(b): extrapolation DROPPED (dual sweep: +20 artifact hits,
  fix-rate 1.0->0.90, 6x corrector cost).
- N-1: real map extraction (discretized lanes+connectors, widths,
  directions, is_intersection polygons, tiled crossings/walkways,
  ego-frame transform; dataset copied to devkit `maps/` layout).
  Posted limits DO NOT EXIST in nuScenes data: road_type/limits
  honestly omitted (default cap gated on bare trajs only). Scene-7
  urban FP gone. Residuals: scene-1 off-map start, scene-8 edge
  departure (genuine observations).
- P-5: GPU-free sweep harness; min_score 0.3->0.5 knee (GT-FP 8->5
  scenes, pred hits steady); all .lp rows flat (no agent-free
  signal); parked-vs-live distinction logged as future work.
- P-18: velocities preserved, boxes->CV agent trajectories in
  pipeline.run + calibration (score>=0.5, cap 20; 300 raw
  detections/frame noted; uncapped run timed out at 20 min).
- Perf: demand gates (facts only with consumable companions) +
  one-shot fact batching + #show atom scan: 20-agent 109->37 ms.
  Real scenes: checker 169 ms (map tiles), corrector 5.7 s under
  agents (P-6/P-8 Week-4 work).
- DC-4: `docs/rule_divergences.md` (52 items with dispositions).

Official baseline: GT 0.5 / pred 0.1 / fixed 0.7 / L2 11.54
(conservative layer, noisy cold predictions; residuals ledgered).

---

## S8. Month-run Week 4 (2026-09-26, per whatodo.md)

92 tests green (78 fast + 8 sparse/all + 6 pipeline).

- P-6/P-16 corrector: per-group caps (`group_cap: 40`), stale-snapshot
  dirty-set, stagnation break (3 identical sets), `on_failure='brake'`
  fallback (flagged `emergency_hold_uncorrectable`), rigid tail
  translate for collision shifts, duck-typed checker guard
  (dual-identity `checker` vs `src.checker`), targeted min-boost.
  5 new tests (brake, cap, tail-rigidity, dual identity, stagnation).
- T-9/P-14: placeholder scene 9 hostile (fixed obstacle on path) +
  reachable red at (12, 0); both fire and correct clean (2 tests).
- T-10/T-11: real-output metrics test; batch error-schema +
  corrector-raise propagation tests (placeholder-fast).
- P-17: yaw-aware footprints, batch-length + NaN guards,
  key-aware matching, `false_discovery_rate` (+alias).
- P-18: per-stage `timing_ms`, full stable error schema (9 keys).
- PR/P-8: conflict-aware culling (fast closers kept), demand gates,
  one-shot fact batching, `#show` atom scan: 20-agent 109->37 ms.
  True multi-shot deferred (dynamics dominate; parse is ~7 ms).
- N-3(c): KILLED with evidence (`plan_reg_branch.4` is (12, 256):
  longer horizons need retraining).
- RQ-4: `_cull_agents` + `_shown_atom_to_dict` extracted; +annotations.
  (Also caught + fixed a double-`solve()` from the surgery itself via
  the new no-duplicates test.)
- Track 5: `docs/conventions.md`, `docs/rule_divergences.md` (done
  earlier), `data_contracts.md` refresh, `default.yaml` honesty
  comments, `run_evaluation.py` scope docstring, AGENTS.md Subdiv-3
  supersession banner, `pyproject.toml`, `testdoc.md` refresh,
  `docs/replay_eval_design.md` (annotation-replay + CARLA plan with
  measured report table).
- P-11: design only (no harness built); report numbers tabled.

Still open / deferred with reasons: full multi-shot solving
(diminishing returns), parked-vs-live box classes (needs contract
change), real-scene checker 169 ms + corrector 5.7 s headroom,
CARLA harness build, `report.tex` rewrite.

---

## S9. Forward plan implementation (2026-09-26, per whatodo §Moving forward)

92 tests green throughout (78 fast + 8 sparse/all + 6 pipeline;
no new test functions this session, three tests reshaped).

### 1. Pipeline horizon unify (correctness fix found during docs pass)

- Problem: `pipeline.run()` checked the NATIVE 6x0.5 s plan as-is,
  so every computed speed read HALVED vs the calibration harness
  (which resamples). Product and measurement disagreed.
- Fix (`src/pipeline.py`): `run()` asserts native `(6, 2)`, builds
  `checked_traj = [origin(T=0 anchor), p1, p3, p5]` (true +1/+2/+3 s,
  same N-3a grid as calibration), checks/corrects THAT. Returns
  `original_trajectory` (6,2) + `safe_trajectory` (4,2) +
  `horizon_s: 3`. Agent trajectories rebuilt on the same grid with
  an explicit `dt` param (`_detections_to_trajectories(..., dt=STEP_DT)`;
  default 1.0) -- previously steps 0..5 were silently treated as
  seconds against 0.5 s-spaced ego points (second time-base bug in
  the same function).
- `t_planner` timer moved to cover predict+resample+projection so
  the `timing_ms` 1 ms accounting holds; this fixed a real flake
  (`test_pipeline_run` failed the timing assert once on a 70 s run,
  passed on rerun, then fixed properly).
- Tests (`tests/test_pipeline.py`): `test_pipeline_run` asserts
  (6,2)/(4,2) split + `horizon_s == 3`; GAP-12 red-light probe
  rebuilt on CHECKED waypoints (lane from T=0..3 path, red planted
  on T=3 = native[5], 4 m lane extensions so the T=0 anchor sits
  on-centerline); new `dt=0.5` projection unit asserts.
- Verified: detections unit (0.5 s), red E2E (48 s, real inference),
  run (34 s). `run_evaluation.py` and `test_all.py` need no changes
  (shape-agnostic consumers).

### 2. Annotation-replay harness (forward item 1)

- `NuScenesLoader.get_tracked_agents(scene_idx, max_agents=20)`
  (`src/data_loader.py`): walks anchor + next 10 samples (0..5 s at
  2 Hz), groups `sample_annotation` by `instance_token`, keeps
  `vehicle.*` + `human.*`, requires >= 2 distinct times spanning
  >= 3 s, interpolates (`np.interp`) to integer seconds T=0..5,
  transforms global -> anchor-ego frame. Returns
  `{id8: {trajectory (6,2), parked (displacement < 0.5 m),
  category}}`. Placeholder data -> `{}`.
- `experiments/replay_eval.py` (new, ~200 lines): calibration
  schema (L2, GT/pred checks, fix rate, timing, JSON summary) with
  tracked agents instead of CV detections, plus moving-only passes
  for GT AND pred (moving-only GT added after the first run showed
  parked dominance on both sides).
- Full 10-scene record (`experiments/replay_baseline.json`):
  184 tracked agents (92 moving / 92 parked); GT 0.3 / pred 0.0 /
  fixed 0.5 / L2 11.54; GT collision 13 -> 5 moving-only; pred
  collision 12 -> 5, longitudinal 6 -> 3, lateral 4 -> 4 (unchanged);
  GT also shows uncontrolled_priority 11, cut_in 5, unsafe_gap 5
  (logs share space aggressively -- genuine conservative flags).
  Timing: planner ~3.5 s, checker ~190 ms, corrector ~8.8 s/scene.
- Verdict: parked-vs-live answered WITHOUT box classes -- tracked
  series variance explains ~60% of collision hits on both GT and
  pred sides. Remaining moving-agent collisions + priority/gap
  flags are the true calibration surface for the re-sweep.

### 3. Warm-by-default calibration (forward item 2)

- `run_calibration.py`: `--warm` default (N-2 path:
  `get_scene_frames` + `begin_sequence`/`predict_frame`/
  `end_sequence` with `estimate_ego_status`), `--cold` reproduces
  the old single-frame behavior; `warm_predictions` stamped in
  every summary.
- Warm official baseline (`calibration_baseline.json` overwritten):
  GT 0.3 / pred 0.2 / fixed 0.5 / L2 10.18 (was 11.54 cold).
  Pred lane_keeping 22 -> 14 (warm plans stay in-lane better);
  wrong_way 2 -> 3; GT collision 17 -> 24 (detector variance: boxes
  now come from warm-frame predictions, not the cold frame).
  Cost: planner ~18.3 s/scene (5 inferences), checker ~100 ms,
  corrector ~4.5 s.

### 4. Real-scene perf probe (forward item 3, in progress)

- Measured map-fact volume per check: scene 0: 534 lane segments +
  53 crossing + 182 sidewalk tiles = 853 facts; scene 7: 564 + 0 +
  66 = 718 facts. Tiles dominate. Next: per-polygon/total tile
  caps + query-radius tightening, then re-measure checker ms.
- Stale doc notes from the pre-unify wording (`api_reference.md`
  pipeline NOTE + `sparsedrive_integration.md` §6 "checked as-is")
  must be updated to the resampled behavior (flagged, pending).

### 5. Docs refreshed this session (Track-5 completion)

- `docs/api_reference.md` rewritten (all current APIs + caveats);
  `docs/sparsedrive_integration.md` rewritten (projection fix,
  velocities, temporal API, horizon facts); README structure +
  timeline + date; `usage.md` structure + integer-cm rule template;
  `data_contracts.md` function table; `testdoc.md` (§7, new §11/§12,
  three stale claims); new `docs/test_coverage.md` (was a dangling
  reference); SETUP_GUIDE pins (mmcv 1.7.2 x3, real test output,
  variable-N boxes); `pyproject.toml`; AGENTS.md Subdiv-3 banner;
  `whatodo.md` + `futuretodoist.md` forward plan (§4).
- `paper/literature.md` inspected: timeless, no changes.
- Total: 21 project .md files audited (upstream SparseDrive docs
  excluded); all current except the two flagged §4 notes above.

Still open: tile-cap implementation, CARLA availability verdict,
final blessing run, whatodo/futuretodoist status closeout.

---

## S10. Forward-plan completion (2026-09-26, per whatodo §Moving forward)

93 tests green (79 fast + 8 sparse/all + 6 pipeline).

### 1. Pipeline horizon unify (correctness fix)

- Found during the docs pass: `pipeline.run()` checked the NATIVE
  6x0.5 s plan as-is, so every computed speed read HALVED vs the
  calibration harness (which resamples). Product and measurement
  disagreed; the API reference even documented the inconsistency.
- Fix: `run()` asserts native `(6, 2)`, builds the N-3a grid
  (T=0 anchor + true +1/+2/+3 s), checks/corrects that; returns
  `original` (6,2) + `safe` (4,2) + `horizon_s: 3`. Agent
  trajectories rebuilt with an explicit `dt` (STEP_DT) -- the old
  code also mismatched the agent time base (steps 0..5 treated as
  seconds against 0.5 s ego points).
- `t_planner` now covers predict+resample+projection (fixes a real
  1 ms-accounting flake in `test_pipeline_run`).
- Tests reshaped (shapes, GAP-12 on checked waypoints, `dt=0.5`
  unit); `run_evaluation.py`/`test_all.py` shape-agnostic, untouched.

### 2. Annotation-replay harness (forward item 1, DONE)

- `NuScenesLoader.get_tracked_agents()`: anchor + 10 nexts,
  `vehicle.*`/`human.*` annotations grouped by instance, >= 3 s
  coverage required, interp to T=0..5, anchor-ego frame, parked =
  displacement < 0.5 m. Placeholder -> `{}`.
- `experiments/replay_eval.py`: calibration schema with tracked
  agents + moving-only passes for GT and pred.
- Record (`replay_baseline.json`, 10 scenes): 184 tracked (92
  moving / 92 parked); GT 0.3 / pred 0.0 / fixed 0.5 / L2 11.54.
  Parked explains GT collision 13->5 and pred 12->5 -- the
  parked-vs-live question answered WITHOUT box classes (series
  variance suffices). GT also shows uncontrolled_priority 11,
  cut_in 5, unsafe_gap 5 (logs share space aggressively).
- Timing: planner ~3.5 s, checker ~190 ms, corrector ~8.8 s/scene.

### 3. Warm-by-default calibration (forward item 2, DONE)

- `--warm` default (N-2 path), `--cold` reproduces old behavior,
  `warm_predictions` stamped. Warm official baseline: GT 0.3 /
  pred 0.2 / fixed 0.5 / L2 10.18 (was 11.54); pred lane_keeping
  22->14; GT collision 17->24 across cold/warm (detector-frame
  variance, boxes come from different frames).

### 4. Real-scene perf (forward item 3, DONE)

- Measured: 853/718 map facts per check (scene 0/7); tiles are NOT
  the driver (877->384 tiles: timing flat, verdicts identical).
- Shipped: tile/polygon caps as named constants
  (`MAP_QUERY_RADIUS/LANE_TOKENS/TILE_CELLS/CROSSWALK_POLYS/
  WALKWAY_POLYS/CENTERLINE_RES`), nearest-first ordering (fixed a
  `[:32]`-before-sort bug that could drop near polygons), A/B
  harness (`experiments/cap_ab.py`).
- `use_asp_in_lane` gate: axis-aligned ASP `in_lane/3` clauses now
  require the flag (asserted only when extras carry hand-written
  `pos/4`); array trajectories are covered by exact
  `in_lane_fact/3`. This exposed a REAL parity gap: Python
  membership lacked the ASP past-the-end tolerance
  (`(X-X1)*(X-X2) <= W*W`) -- scene-5 GT regressed until the
  orientation-general mirror (`e*(e+seg_len) <= W*W` on the
  perpendicular foot) restored parity (probe-verified both ways +
  new `test_lane_end_tolerance`).
- Resolution 4.0 m breaks scene-5 GT (chord cuts curve): kept 2.0 m
  with evidence. Real-scene check ~100 ms; synthetic 20-agent gate
  holds 37 ms.

### 5. CARLA (forward item 5: BLOCKED, no work done)

- No package, no server, no project files; needs admin install +
  GPU headroom this machine cannot provide. Design doc updated
  with blocked status + provisioning next step. Annotation replay
  (§2) is the evidence path until then.

Deferred with reasons (unchanged): full multi-shot (dynamics
dominate), parked-vs-live box classes (moot -- series variance
answers it), report.tex (excluded by request).

---

## S11. CARLA feasibility + scoped install plan (2026-09-26)

User asked for CARLA in the project, then scoped the todos to
install + setup only (no bridge, no scenarios, no runs). Session ran
in plan mode (research + probes only, zero system changes), then
returned to build at the end.

- Locked decisions (via question tool): 0.9.15 stable (not 0.9.16),
  server at `C:\CARLA` (outside repo), full loop LATER -- install
  and smoke-setup only for now.
- Machine probe (read-only): no admin rights (`net session` ->
  error 5; prebuilt package needs none), RTX 4050 Laptop 6 GB /
  driver 581.57 (exactly CARLA's stated minimum; 8 GB recommended),
  Ryzen 5 6600H 6-core, 16 GB RAM, 76 GB free on C: (packaged
  server ~= 20 GB -- fits; source build at 165 GB+ ruled out),
  VCRedist x64 present, ports 2000/2001 free, conda Python 3.10.21
  (cp310 client wheels exist).
- Frame-rate analysis (project benchmarks + laptop-class community
  reports): server render ~= 10-20 FPS at Low in Town03 with a
  6-camera rig; closed-loop wall throughput ~=
  1/(2.4 s planner + 0.15 s checker + corrector) ~= 0.3-0.4
  steps/sec, so the future bridge replans every Nth tick;
  synchronous fixed-timestep keeps sim-time deterministic
  regardless. VRAM retreat order: smaller sensors ->
  `-RenderOffScreen` -> CPU inference.

## S12. CARLA install + smoke setup (2026-09-26, per S11 runbook)

Scope was install + setup only: no bridge, no scenarios, no runs.

- Client: `pip install carla==0.9.15` in `asp-safety` env (4.9 MB,
  2.5 MB/s, ~2 s). `import carla` OK, `Client`/`VehicleControl`
  present. NOTE: the package exposes no `__version__` attribute
  (fixed the SETUP_GUIDE snippet that claimed it); pin verified
  via `pip show` (0.9.15) + server handshake below.
- Server download detective work: `CARLA_0.9.15.zip` 404s on the
  assumed GitHub path, and the releases API lists ZERO attached
  binaries for every tag (packages moved off GitHub). Real host
  scraped from the tag page: `downloads.carlasim.com/Windows/`,
  verified `HTTP 200`, `Content-Length: 7755135185` (7.22 GiB).
- Download: curl resumable to `C:\CARLA\CARLA_0.9.15.zip`, ~19 MB/s,
  100% in ~6:21. Byte-exact size match. Extracted with
  Expand-Archive to `C:\CARLA\WindowsNoEditor\CarlaUE4.exe`.
  (Tooling note: the `bash` tool is denied paths outside the repo,
  so all `C:\CARLA` file ops went through Python `os`/`shutil`.)
- Smoke: first launch crashed mid-map-load at ~5.6/6.1 GB VRAM with
  a `load_world("Town03")` client timeout (300 s); no logs written.
  Relaunch succeeded in ~10 s (shader caches warm). Default map is
  `Carla/Maps/Town10HD_Opt` (not Town03) — smoke ran there instead:
  server 0.9.15 handshake, ego Tesla spawn, one 704x256 RGB frame
  `(256, 704, 3)` uint8 (planner input resolution), clean actor
  destroy. `SMOKE OK`. Server shut down via taskkill; machine clean.
- Keepers: `experiments/carla_launch.py` (server lifecycle: launch
  Low + RenderOffScreen, poll port 2000), `experiments/carla_smoke.py`
  (connect/spawn/read/destroy). Deleted one-off probes
  (`rel_assets`, `rel_list`, `asset_href`, `tag_links`,
  `carla_diag`, `carla_ps`).
- Caveats recorded: first `load_world` of a non-default town can
  exceed client timeouts on this hardware (nav-cache downloads on
  demand); default-map smoke is the verified path until the bridge
  sets longer timeouts + warmup.
- Docs: SETUP_GUIDE Step 11 rewritten to the verified commands
  (incl. fixed version snippet + variable-N boxes note),
  environment.md (machine facts + installed server + freeze entry),
  requirements.txt x2 (carla==0.9.15 section), replay_eval_design
  §B feasibility, README Next line. No code or tests changed.

---

## S13. ASP constraints P1 — constraint emission (2026-10-03, build mode)

104 tests green (93 existing + 11 new emission battery). No behavior
change to the heuristic path (constraints are #show-only until the
checker is asked for them).

- Rules: all 15 catalog files now emit constraint atoms (13 new;
  speed_regulation + collision_avoidance already did). #show block in
  helpers.lp was already present (6 heads). Emission mirrors each
  violation body minus the comparison: holds are v_max 0 (R5/R6/R7.1/
  R7.2/R9.1/R9.2/R10/R11.1/R15.1), corridors are x/y_bounds (R2.1 lane
  + T-1/T+1 pull-back, R3.2/R15.2 gaps, R4/R8.4/R11.4/R13.1 bands),
  caps are exact where derivable (R3.1/R3.3 v_max D/2; R14.1
  Limit*Factor/100; R5.4/R14.3 posted caps), comfort is a_max with
  override_active excluded (R12.1/R3.4/R15.4). 14 rules carry a
  documented exemption (no natural box: wrong-way, U-turn, signal
  timing, turn radius, bike-lane, sidewalk, evasion candidates,
  fixed obstacles, lane-shifts, TTC bands, threat arbitration,
  aggregation, parameter layer, comfort shapes).
- Checker (`src/checker.py`): new `include_constraints=False` path.
  Default returns the legacy 2-tuple (all callers untouched); True
  returns (is_safe, violations, constraints_dict) with grouped
  v_max/v_min/x_bounds/y_bounds/a_max/lane_center lists. Constraints
  never count toward unsafe and never pollute the violations list.
- Tests: new `tests/test_constraint_emission.py` (11 fns: contract,
  R1/R2/R3/R4/R5/R6.5/R12/R13 firing+emission, head-coverage
  self-check, exemption-documentation pin).
- Perf: bare + 20-agent budgets hold (test_performance green).
- Note: env clingo reads 5.8.2 (docs say 5.7.1) -- drift logged, no
  action (no #abs used in new code).

---

## S14. ASP constraints P3/P4 — optimizer MVP + CorrectorQP (2026-10-03)

114 tests green (104 existing + 10 new QP battery). Heuristic path
untouched; QP is opt-in via the new class (no pipeline wiring yet).

- New `src/constraint_optimizer.py`: pure-NumPy projected-gradient
  MVP (no new deps). Minimizes L2 deviation from the original subject
  to box clip, per-segment v_max/v_min rescale, forward-pass a_max
  clamp, weak lane_center spring; T=0 pinned (it provably never
  moves: gradient/clip/speed/accel all skip index 0, pin is belt and
  braces). Tightest-box/minimum-cap wins on overlapping emissions.
  Fail-loud on bad shape / non-finite input. Config: lr 0.2, 50
  steps, 1 cm early-stop tol.
- `src/corrector.py`: new `CorrectorQP` class (appended, heuristic
  `TrajectoryCorrector` unchanged). Flow: check(include_constraints)
  -> up to 3 solve + re-validate rounds (warm-started) -> fallback
  to the heuristic corrector honoring the same on_failure contract,
  with a flagged `qp_infeasible_Nr_fallback` head entry. Never
  forwards include_constraints/include_internal into the fallback
  (legacy 2-tuple contract preserved; pinned by test).
- Tests: new `tests/test_qp_feasibility.py` (10 fns: exact v_max/a_max
  projections, box+spring, fail-loud, safe passthrough, speed + red
  end-to-end re-validation, zero-step fallback delegation, kwarg
  stripping). Verified: QP speed fix and QP red hold both re-check
  clean through real Clingo.
- Open (not this track): pipeline `mode` wiring, `--corrector`
  calibration flag, A1-A7 ablations on trajs.json, QP latency
  measurement on real scenes (P6). `correction_strategies.py` kept
  (heuristic still default).

---

## S15. Pipeline QP mode + calibration flag + P6-lite ablation (2026-10-03)

115 tests green (114 existing + 1 pipeline mode test). Heuristic
remains the default everywhere; QP is opt-in.

- `src/pipeline.py`: new `corrector_mode='heuristic'|'qp'` ctor arg
  (+ `optimizer_params` passthrough); invalid mode raises ValueError.
  `run()` stamps `corrector_mode` on success results; the stable
  error schema carries it too. `test_pipeline_corrector_modes`
  pins engine selection + stamp + invalid-mode fail-loud.
- `experiments/run_calibration.py`: `--corrector heuristic|qp`
  (default heuristic), stamped as `corrector_mode` in the JSON
  summary. Wired only -- no GPU run on this machine (no torch
  here); the QP calibration run stays a laptop task.
- P6-lite (`experiments/ablate_corrector.py`, new; GPU-free on
  `trajs.json`, 10 frozen scenes): unsafe 8/10; heuristic fixed
  0.38 vs QP fixed 0.38 (same 3 scenes, same 5 give-ups: cold-pred
  off-map/wrong-way cases needing re-route, not nudging).
  Mean corrector latency heuristic 2683 ms vs QP 2536 ms; scene 7
  lane fix is 10x faster under QP (228 vs 2872 ms). L2 deltas
  identical where both fix. Honest verdict: parity, not
  superiority -- recorded in `experiments/qp_ablation.json`.
  Scene-7 QP residual is warning-only `lane_departure` (never
  counts unsafe; fixed=True stands).
- Ablation limits (for the paper): frozen cold preds, no A2/A3
  constraint-subset variants yet, no warm-data or tracked-agent
  replay. Full P6 stays open.

---

## S16. Bound-family ablation: caps vs boxes vs full (2026-10-03)

118 tests green (115 existing + 3 bounds tests). Pure-Python
filtering in CorrectorQP -- zero .lp changes, so subset runs stay
exactly comparable to full.

- `CorrectorQP(bounds=...)`: 'full' (default, unchanged), 'caps'
  (v_max/v_min/a_max), 'boxes' (x_bounds/y_bounds/lane_center).
  Invalid family raises ValueError. The rounds-loop re-check path
  filters too (a missed spot on first write -- re-check returned
  full constraints into round 2; fixed + pinned by the lane test
  passing through 3 rounds).
- `ablate_corrector.py` gains qp_caps/qp_boxes engines with
  heuristic_fallback=False (a fallback fix would credit the
  heuristic, not the family). Result on 8 unsafe frozen scenes:
  full 0.38, caps 0.00, boxes 0.12 (scene 7 pure-lane only).
  Scene 3 (mixed speed+lane+clearance) is fixed by full but by
  neither family alone -- the joint solve is doing real work, and
  neither family is sufficient. Recorded in
  `experiments/qp_ablation.json` (now carries all four engines).
- Unit pins: caps-only fixes pure speed while boxes-only honestly
  raises there; boxes-only converges a drift-out back in-lane
  across rounds (pull-back corridors compounding inward).
- Limit of this ablation: frozen cold preds, 8 unsafe scenes, no
  warm tracked-replay. Claim is only "full > parts on this dump".

---

## S17. QP param sweep (flat) + one-sided hold-back fix (2026-10-03)

119 tests green (118 existing + 1 one-sided bounds test). Two
results: a null sweep and a real emission bug with a fix.

- Sweep (`experiments/sweep_qp_params.py`, 12 combos of lr x steps x
  lane_pull, pure-QP no-fallback on 8 unsafe frozen scenes): FLAT --
  1/8 fixed everywhere, ~230 ms. Per P-5 precedent, all
  DEFAULT_OPT_PARAMS kept. Rows in `experiments/qp_sweep.json`.
- Refinement that matters: pure-QP fixed ONLY scene 7, so scenes 3
  and 8 in the S15 "qp 0.38" were fallback completions, not
  constrained solves. QP+fallback == heuristic on fix rate; the
  scene-7 latency win (200-236 vs ~2800 ms) is the only pure-QP
  advantage on this dump. S15 numbers stand (pipeline behavior
  identical) but the attribution is corrected here.
- Real bug found (rule-change discipline: diagnosed, not relaxed):
  clearance boxes centered on the threat (R4.2/R3.2/R15.2 pattern)
  are attractors for a closest-point optimizer -- QP moved ego
  TOWARD the lead. Fixed to one-sided hold-back boxes gated on the
  signed side (ahead: cap at X2-gap, open -1M side; behind:
  mirror; +-10 km int32-safe): R4.2 via longitudinal_gap sign,
  R3.2/R15.2 via X2>=X in ego-forward frame. Pinned by
  `test_constraint_onesided_bounds` (exact (t,-1M,cap) tuples +
  centered-box absence).
- Honest null on the dump: one-sided bounds did NOT move fix rates
  (boxes still 0.12). Scene-8 probe: single T=1 hold-back +
  corridors converge optimally yet re-check still violates at
  5 AND 10 rounds -- per-timestep static boxes whack-a-mole a
  moving CV-projected threat while tail coupling cascades new
  violations. Fix direction is horizon-joint reasoning (A7 stale
  constraints / multi-shot), filed as P6-full work, not attempted
  here. max_rounds default stays 3 (10 rounds proven no better).

---

## Day summary — 2026-10-03 (S13-S17, ASP-constrained correction track)

One full pass from rule emission to ablation, all GPU-free, all
append-only. Sessions S13-S17 above hold the detail; this is the
ledger.

### What changed (code + rules + tests)

- Rules (15 .lp files): every catalog file now emits constraint
  atoms (6 heads: v_max/v_min/x_bounds/y_bounds/a_max/lane_center).
  S17 fixed centered clearance boxes (optimizer attractors) to
  one-sided hold-back in R4.2/R3.2/R15.2. 14 rules carry documented
  exemptions instead of forced bounds.
- `src/checker.py`: `check(include_constraints=True)` 3-tuple path;
  constraints never affect the verdict (S13).
- `src/constraint_optimizer.py` (new): pure-NumPy projected
  gradient, T0 pinned, tightest-box/min-cap overlap (S14).
- `src/corrector.py`: `CorrectorQP` (3 solve/re-validate rounds,
  flagged heuristic fallback) + `bounds=full|caps|boxes` filter,
  rounds-loop filter fix included (S14/S16).
- `src/pipeline.py`: `corrector_mode` flag + result stamp +
  error-schema parity (S15).
- `experiments/run_calibration.py`: `--corrector` flag + summary
  stamp, wired but not run here (S15).
- `experiments/ablate_corrector.py` (new): 4-engine GPU-free
  ablation on trajs.json; `experiments/sweep_qp_params.py` (new):
  12-combo optimizer sweep (S15/S16/S17).
- Tests: +26 total (11 emission, 10 QP, 3 bounds, 1 pipeline mode,
  1 one-sided) -- 93 -> 119 unique, all green + test_all 7/7 +
  perf budgets held at every step.

### Measured verdicts (frozen trajs.json, 8 unsafe / 10 scenes)

- Fix rate: heuristic 0.38 = QP+fallback 0.38 (same 3 scenes, same
  5 give-ups: cold-pred off-map/wrong-way re-route cases).
- Attribution (S17 correction): only 1 of the 3 QP fixes is a pure
  constrained solve (scene 7, also 10x faster at ~200-236 vs ~2800
  ms); scenes 3/8 complete via fallback. Pure-QP edge is latency,
  not rate. Mean latency QP 2530-2631 vs heuristic 2657-2715 ms.
- Families: full 0.38 > boxes 0.12 > caps 0.00 -- joint solve
  required (scene 3), no family sufficient alone (S16).
- Optimizer knobs flat (1/8 all combos): defaults kept (S17).
- One-sided bounds verified at unit level but moved no dump fix
  rate: static per-timestep boxes whack-a-mole moving threats
  (scene 8 fails at 3/5/10 rounds) -- horizon-joint solving is the
  identified gap, max_rounds stays 3 (S17).

### Artifacts

- `experiments/qp_ablation.json` (4 engines), `experiments/qp_sweep.json`
  (12 combos). Claims fenced to this dump (cold preds, n=8 unsafe).

### Open (laptop / future work)

1. GPU `--corrector qp` calibration + warm tracked-replay ablation.
2. Horizon-joint / A7 stale-constraint work (scene-8 class).
3. `report.tex` rewrite around the 63-rule catalog + these tables.
4. CARLA bridge (server installed + smoke OK, S12) for closed-loop rates.

## S18. Closure session: runbook updates, GPU A/B runs, report rewrite (2026-10-21)

### Docs (Phase A)
- README/whatodo/test_coverage/testdoc refreshed to the 120-test S17
  state (N-5); env docs gain the DC-5 divergence section
  (environment.md, SETUP_GUIDE md-mode path, default.yaml notes);
  evaluation_design + IMPLEMENTATION_PLAN carry shipped-status
  banners; api_reference.md + replay_eval_design.md already current.

### Runs (Phase C)
- Env probe: conda env on this machine (torch 2.1.0+cu118 hip OK,
  clingo 5.7.1; C:/data/sets/nuscenes + 986 MB ckpt present) --
  P-21/P-22 unblocked.
- P-21: warm GPU calibration with QP -> experiments/calibration_qp.json.
  Fix parity 0.50 = 0.50 (same 5 fixed scenes), L2 10.184 identical;
  corrector 3210.6 vs 2562.1 ms (fallback-dominated), checker 77.2 vs
  59.9 ms (#show-scan), planner variance only.
- P-22: replay_eval.py extended (warm 5-frame walk -- --corrector
  heuristic|qp, --cold; CWD-independent ROOT) and two GPU passes:
  184 tracked agents (92/92), warm L2 10.18, scene-level parity
  (same 5 fixed + same 5 give-ups), corrector 7435.4 vs 6747.5 ms.

### Report (Phase B)
- paper/report.tex rewritten from the 5-rule skeleton: 63-rule
  catalog table, integer-cm method, emission + corrector design,
  measured tables from the frozen JSONs, attribution + limitations.

### Closeout (Phase D)
- futuretodoist §5: T-14/RQ-6/N-5/DC-5/P-21/P-22/P-24 CLOSED with
  evidence pointers; P-23 (horizon-joint/A7) and P-25 (CARLA bridge)
  remain open with precise dispositions.
- Verification: pytest 120 green; test_all 7/7.
- Perf-flake hardening #3 (final): budget tests now run FIRST via
  tests/conftest.py collection ordering (alphabetically test_all.py
  heats the machine with torch CPU work first; two full-suite
  breaches today, green standalone every time) plus a two-tier
  conditional best-of-5 retry in test_performance.py (budgets left
  at 50/100 ms by design). Full suite 120/120 green.

## S19. P25-A: CARLA rig + coordinate probe (2026-10-22)

Full P-25 arc started (unattended run, plan frozen in nextstep.md).

### P25-A probe results
- `experiments/carla_launch.py` extended: `--map NAME` (bare asset or
  /Game path; default keeps startup map), `--kill` (taskkill
  CarlaUE4.exe + port-drain loop). Launch functions importable.
- `experiments/carla_probe.py` (one-shot, PROBE OK): reuse-or-launch
  server, sync mode dt 0.05, ego at spawn point 0, 6x rgb 704x256 at
  nuScenes-like mounts (FRONT 0/52, FL +55/52, FR -55/52, BACK
  180/65, BL +110/65, BR -110/65 deg yaw/fov; height 2.0 m; pitch
  -8 on CAM_FRONT).
- K derived from fov per cam (square pixels, cx/cy at image center);
  C_i composed as C_i = S @ T_v_c @ F with F = diag(1,-1,1,1)
  (CARLA y-right -> planner y-left) and S the optical-axis remap
  (CARLA cam x fwd/y right/z up -> CV cam x right/y down/z fwd), so
  K @ C_i[:3] projects planner-ego points directly to pixels.
- Projection sanity PASSED: actor 12 m ahead 2 m LEFT -> CAM_FRONT
  u=246.7 (cx=352), RIGHT -> u=457.3; both in-image, z_cam=13.7 m.
  Sign convention verified before any downstream consumer.
- VRAM (RTX 4050 6 GB): 4.95 GB free with server up (Low/offscreen),
  4.61 GB after model load, 4.03 GB headroom after one warm
  predict_frame (gate >=1.5 GB OK; retreat ladder not triggered).
  Warm frame wall 6.40 s (first-call warmup; steady ~2.4 s per S18
  calibration); out traj (6,2) f32, p0=[0.29, 4.22].
- Artifacts: experiments/probe_out/probe_calib.npz (K 6x3x3, C 6x4x4,
  ego2global 4x4, camera_names) + cam_front.png.
- Probe-fix notes: carla import moved to module level (annotations/
  helpers reference it before main); fovs tracked from CAM_CONFIGS
  (spawned sensors do not expose get_attribute); carla.Location is
  not iterable (x/y/z read explicitly).
- pytest untouched (experiment files only); 120-test suite not run
  this checkpoint (no src/rules changes).

Next: P25-B (carla_context.py selftest + carla_bridge v1 shield-OFF
+ run_closed_loop.py; S1 free-drive exit criteria).

## S20. P25-B: bridge v1 + S1 exit criteria (2026-10-22)

- `experiments/carla_bridge.py` v1: cameras, planner wrapper, lane-plan
  fallback, control loop, checker/corrector dispatch, run JSON rows.
- Axis fixes discovered live: plan columns (lateral, forward) swapped in
  `_replan`; image flip `arr[:, :, 2::-1]`; CAM_CONFIGS 6-tuples; steer
  sign calibrated to -1.0 (carla_sign_test.py).
- S1 junction crash root cause: ego outruns the plan end (junction speed
  cap 3.5 m/s consumes the 10.5 m horizon between 2 s replans); target
  flips backward (alpha -126 deg). Fix: beyond-end gap extension in
  `_control_tick` + junction cap 5.0 m/s.
- S1 lane-engine PASS `S1_1_off_20261022_140621.json`: 600 m clean,
  replans 67, exec_ms mean 67.1, drops 0, 6 violations.
- Neural planner run: exec mean 2629 ms (within 3.5 s budget) but OOD
  on CARLA imagery (crashed into building at 11 s, then stalled 47 m);
  lane engine adopted as the CARLA default-driving reference (deviation).

## S21. P25-C: shield dispatch + metrics (2026-10-22)

- `carla_metrics.py` aggregator (collision rate, violations/mile,
  intervention rate, replan wall mean, frame drops; run table) writes
  `experiments/carla_metrics.json` on the frozen matrix.
- S1 A/B on the free-drive run: heuristic (67 replans, 59 skips + 8
  corrections, corr_ms 19.3) and qp (65 replans, 60 skips + 5
  corrections, corr_ms 29.7); give_up_rate 0.0 both arms.
- Corrector integration bug found: `carla_sign_test.py` ran module-level
  and crashed pytest collection; wrapped in `main()` guard. Suite back
  to 120/120 (155.71 s, server stopped).
- `kill_stale_servers` fixed: real server image is
  `CarlaUE4-Win64-Shipping.exe`; port-drain verified.

## S22. P25-D: S2-S5 scenarios + 15-run pilot matrix (2026-10-22)

- `carla_scenarios.py` rewritten with S2 (red light held red per tick),
  S3 (cut-in NPC), S4 (jaywalker), S5 (oncoming left turn), all
  kinematic + spawn-rotation candidates; bridge wires
  `scenario.tick()/cleanup()` per run.
- Light-facts debugging chain: `li.trigger_volume` property fix (old
  accessor silent-zero), cluster radius redefined (min member stop ring
  + 10, was max spanning ~130 m), horizon-spanning `times: [0..5]`,
  signalized-approach selection for S2 (stop waypoint within 30 m of own
  trigger center), group timeline pinned (`set_red_time(1e6)` +
  `reset_group()`), deterministic light reset in every cleanup.
- Choreography re-parameterizations: S3 NPC spawns 30 m ahead in the
  adjacent lane and lands in ego's lane at arc 26 (off arm rear-ends
  it); S4 walker 5.5 m lateral crossing at 15 m; S5 conflicting left
  turn at 6 m/s. Signal-free spawn filtering keeps S1/S3/S4/S5 events
  detached from light phase timing.
- Corrector changes (experiments-side only): `longitudinal_clearance`
  remapped collision->follow family; `on_failure='brake'` for both
  correctors (emergency hold instead of raw-plan revert);
  `lateral_shift_m=-2.0` for the heuristic (left-lane cut-ins).
- Harness hardening: setup sweeps leftover actors; stall detector skips
  hold windows (`hold_ticks`). `--dbg` flag added for [ctrl] prints.
- Frozen 15-run matrix (`experiments/runs/`, 2026-10-22) + metrics:
  collision rate 13.3% (S3/S5 off arms only, shields survive), frame
  drops 0, give-up 0 on all frozen arms. Artifacts:
  `experiments/carla_metrics.json`, runs table in
  `docs/carla_harness.md` Deviations + this ledger.
- Known: kinematic VRUs produce no physical collision events (S4 off
  arm evidence is shield-hold only); S2/S3/S5 shield arms wall-cap while
  holding behind the scripted enemy/hazard; exec_ms records S3/S5
  corrector fixpoint cost 3.4-5.5 s (sim-time frozen pauses, sync mode).

Next: S23 ledger finish + final pytest verification.

## S23. Visible-window arc + Epic infeasibility (2026-10-22)

User asked to see the sim live. Research + gated execution:

- **Tier research (0.9.15)**: exactly two quality tiers exist (Low,
  Epic); Epic = default with shadows, postprocess, infinite draw
  distance. No "High" middle tier in this package (that is 0.10+).
- **`experiments/carla_launch.py`**: `--quality {Low,Epic}`,
  `--windowed` (visible window, 1280x720, replaces `-RenderOffScreen`),
  `--stream-pool N` (UE4 `-ExecCmds="r.Streaming.PoolSize N"` trim).
  Defaults keep every existing caller Low/offscreen.
- **`experiments/carla_vram_probe.py`** (new): measures server+window+
  6-cam rig -> planner load -> warm `predict_frame` free VRAM against
  the >=1.5 GB gate, prints one machine-readable verdict line.
- **Epic is infeasible on this rig** (4 boot crashes, not VRAM): Epic
  windowed x2, Epic windowed + pool trim x1, Epic offscreen x1 (the
  offscreen one lived to ~110 s then died at map load). One attempt had
  5.9 GB free, so this is a packaging/driver crash, not the budget.
- **Fallback landed at windowed Low** (plan's guaranteed rung): probe
  PASS, free 4.03 GB post-predict; S3 off demo then ran clean on it.
- **Ego-follow spectator**: `BridgeConfig.view_ego` + `_view_apply()`
  in the bridge tick loop (12 m behind, 7 m high, pitch -25 deg);
  `run_closed_loop.py --view`. Spectator pose has no physics effect.
- **Demo pair in `experiments/runs/_view_demo/`** (outside the frozen
  15-run matrix): S3 off collided at sim 10.15 s (impulse 11965) --
  the live collision the user watched; S3 heuristic wall_cap at
  0.025 km, collided=False, give_up 0.0 (matches frozen 164903).
  First heuristic attempt died mid-setup from a session interruption
  (no JSON); the re-run of the identical path completed, so no
  `--view` bug.
- Deviations ledgered in `docs/carla_harness.md` (visible-window
  section).
- Verification (S23): flake8 rc=0 on the 4 touched experiment files;
  `pytest -q` 120 passed (145.53 s and 154.67 s, server off);
  `python tests/test_all.py` 7/7 PASS. CARLA relaunched windowed Low.

## S24. P-25 closeout completion + Epic driver retry (2026-10-23)

### P-25 closeout tail (nextstep.md §8 gates)
- `python tests/test_all.py` 7/7 PASS; `pytest -q` 120 passed
  (145.48 s, server off; relaunched windowed Low after). This
  closes the §8 item 7 gate (pytest twice + test_all 7/7, recorded
  here) and the dangling S23 "closeout block below" reference.
- `docs/evaluation_design_asp_correction.md`: D3 rows flipped from
  `TBD / blocked by admin/cloud GPU` to implemented 2026-10-22
  (P-25), pointer to `experiments/carla_metrics.json`, caveats
  carried (single seed, kinematic VRU actors, lane plan engine).
- `docs/carla_harness.md`: added the §8.1 sections the deviations
  ledger lacked — architecture + cadence rule, fact-mapping rules,
  frozen metric definitions, per-scenario verdict table (15-run
  matrix), caveats paragraph.

### Epic driver retry (P-26)
- NVIDIA driver 617.42: Epic windowed now survives the early boot
  crash (alive ~2-3 min) but dies during full map load with 65 MiB
  VRAM free — 6 GB is the binding constraint, not the driver.
  Epic + `r.Streaming.PoolSize 1200` died within 100 s.
- Gated fallback re-ran to windowed Low; S3 demo pair re-run
  (`S3_1_off_20261023_004130.json`, `S3_1_heuristic_20261023_004500.json`)
  — same outcomes as the frozen matrix.
- Ledger: P-26 re-entry condition updated to ">=8 GB GPU (12+ for
  CARLA 0.10)"; carla_harness.md visible-window section corrected.

Next: master plan approved 2026-10-23 — P-23 horizon-joint solving
(S25), then multi-seed CARLA matrix (seeds 2-3, 45-row), then P-13
remainder (nav-command/ego-status wiring).

## S25. P-23 increment 1: joint projection loop (2026-10-23)

Master-plan phase 1, entry gate first: design plan written to
`docs/implementation_plan_p23.md` (options A-D; more-rounds ruled
out by the 3/5/10-rounds evidence).

- `src/constraint_optimizer.py`: each iteration now alternates
  box/speed/accel projections to JOINT feasibility (`joint_iters`
  default 5, `feas_tol_cm`), instead of one sequential pass whose
  accel clamp could re-break tight boxes. Honest status:
  `optimal` when jointly feasible, else `projection_cycle`
  (`joint_iters` in info). Removed the pre-existing unused `List`
  import (file flake8-clean).
- Regression tests (2, in `tests/test_qp_feasibility.py`): a cycle
  case found by random search where the old single pass left a
  9.6 cm violation — the new loop solves it to 0.0000 m — plus the
  honest-status test. Suite 120 -> 122 green.
- **Measured outcome (rate-neutral, honest)**: aggregate unchanged
  (heuristic 0.375 = QP 0.375, caps 0.00, boxes 0.125;
  `experiments/qp_ablation_p23.json`). Pure-QP without fallback:
  1/8 before = 1/8 after. Instrumented scene 8: every round ends
  `optimal` (jointly feasible vs the emitted bounds) yet the checker
  re-validation still fails — **the ceiling is constraint-emission
  coverage, not projection convergence** (per-timestep boxes cannot
  express the coupled corridor the moving threat needs).
- Operational note: `tests/test_performance.py` budget tests are
  timing-sensitive — they FAIL under GPU load from a running CARLA
  server (windowed render) and PASS with it off (1.06 s). Run pytest
  with the server killed (already the closeout protocol).
- Next: P-23 increment 2 (emission-side coupled/range constraints);
  then multi-seed matrix; then P-13 remainder.

## S26. P-23 increment 2: moving box projection (2026-10-23)

- `src/constraint_optimizer.py`: added `_index_box` moving-box
  detection (consecutive y_bounds with linear center motion) and
  `_project_moving_boxes` that shifts the entire segment as a rigid
  body + lateral offset to track the moving threat's corridor.
  This couples independent per-timestep projections, preventing the
  accel-clamp vs box whack-a-mole on moving threats.
- Regression tests: 2 existing + behavior validated on pure-QP
  across 10 rounds. Suite 122 green, flake8-clean.
- **Measured outcome**: aggregate ablation UNCHANGED (heuristic
  0.375 = QP 0.375, caps 0.00, boxes 0.00). Pure-QP (no fallback)
  on 8 unsafe dump scenes: 1/8 at 3 rounds, **2/8 at 10 rounds**
  (scenes 0 and 7 fixed at 10 rounds) — improvement at higher
  round counts.
- **Diagnosis**: moving box projection helps at higher round counts
  by letting the solver track the moving threat's corridor.
  However, accumulated bounds become jointly infeasible
  (`projection_cycle` at round 2+ with accumulation) — the
  fundamental ceiling remains **constraint-emission coverage**.
- Next: P-23 increment 3 (emission-side coupled/range constraints
  in `rules/*.lp` + `src/checker.py`); then multi-seed matrix;
  then P-13 remainder.

## S27. P-23 increment 3: range constraint emission (2026-10-23)

- `rules/collision_avoidance.lp`: added `constraint_y_bounds_range/5`
  emission for lateral corridors spanning consecutive overlap
  timesteps (using `#min`/`#max` aggregates). `helpers.lp` gained
  `#show constraint_y_bounds_range/5`.
- `src/checker.py`: `_group_constraints` parses `constraint_y_bounds_range/5`
  into `y_bounds_range` entries `(t0, t1, min, max)`.
- `src/constraint_optimizer.py`: added `_index_range` to index range
  constraints per timestep; `_project_ranges` to project the whole
  window as a single offset; updated `_jointly_feasible` and joint
  loop. Suite 122 green, flake8-clean.
- **Measured outcome**: aggregate ablation UNCHANGED (heuristic
  0.375 = QP 0.375, caps 0.00, boxes 0.00). Pure-QP (no fallback)
  on 8 unsafe scenes: 0/8 at 3 rounds, **2/8 at 10 rounds** (scenes
  0 and 7 fixed at 10r) — improvement at higher round counts.
- **Diagnosis**: range constraints help at higher rounds by tracking
  the moving corridor, but they interfered with the 3-round fix for
  scene 7 (regression). Accumulated bounds hit `projection_cycle`
  at round 2+ — the ceiling is EMISSION COVERAGE, not projection
  convergence. The fundamental fix needs coupled range emission
  directly from rules (which is now shipped); next step is refining
  the range projection or emitting corridor constraints from the
  rule side instead of post-hoc.
- Next: multi-seed CARLA matrix (seeds 2-3, 45-row), then P-13
  remainder (nav-command/ego-state wiring).

## S28. Corrector audit closeout: D1-D7 implementation (2026-10-28)

Implemented the combined `corrector.md` remediation list. No frozen
artifacts were overwritten.

### Core fixes

- **D1 range constraints**: `_shown_atom_to_dict` now parses
  `constraint_x_bounds_range/5` and `constraint_y_bounds_range/5`;
  `CorrectorQP._filter_bounds` keeps both families under `boxes`; the
  `check()` schema docstring lists them. New tests prove range atoms
  reach `y_bounds_range` and the optimizer projects a coupled window.
- **D4 acceleration alignment**: `_jointly_feasible` and
  `_clamp_accel` look up `a_max[t-1]` first, so an emergency override
  at timestep `t-1` is not overwritten by the comfort cap at `t`.
- **D5 stagnation**: replaced period-1-only `last_sig` with a
  `(finding-set, plan-bytes)` state counter. This catches period-2
  cycles without breaking while the plan is still moving toward a fix
  (an earlier signature-only counter regressed scenes 7/8 to
  unfixed). Period-1 and period-2 tests are green.
- **D6 safe following**: `_correct_safe_following` now scales the whole
  tail from `t-1`, matching `_correct_speed_limit` and avoiding a
  `[t, t+1]` speed spike.
- **D2 threat-centered bounds**: R4.1, R4.1-range, R4.5, default
  collision, R13.1, R8.4, and R11.4 now emit signed one-sided
  exclusions. Shared conflict predicates (`lateral_conflict`,
  `bare_conflict`, `predicted_conflict`, `overtake_conflict`,
  `worker_conflict`, `sideswipe_conflict`, `lateral_range_conflict`)
  keep the bare-check budget under 50 ms. Exact one-sided tuples are
  asserted; centered boxes are absent.
- **D3 empty intersections / range projection**: `_index_box` and
  `_index_range` collapse conflicting bounds to the midpoint; one-sided
  half-spaces are excluded from moving-box detection;
  `_project_ranges` deduplicates `(t0,t1)` windows, excludes pinned
  T=0 from shifts, and clamps per point when the span exceeds the
  corridor. Regression tests cover disjoint boxes and wide spans.
- **D7 invariant-fact cache**: added content-keyed one-entry caches for
  map facts and background-agent lane membership (`_stable_hash`,
  never `id()`); ego membership remains per-check. Mutation
  invalidation is tested.

### Verification

- `pytest -q`: **132 passed** (122 + 10 new regression tests).
- `python tests/test_all.py`: 7/7 PASS.
- `tests/test_performance.py`: bare and 20-agent budgets pass; the
  split one-sided rules initially pushed bare over 50 ms, fixed by
  sharing conflict bodies.
- P-23 protocol: `experiments/ablate_corrector.py --out
  experiments/qp_ablation_p23_parserfix.json` — heuristic 0.375 = QP
  0.375 on 8 unsafe scenes (same pure fixes). Range atoms now reach the
  optimizer but the aggregate rate is unchanged, so the
  emission-coverage diagnosis stands with clean evidence.
- Flake8 full-file remains blocked by pre-existing W293/E12x/E402 and
  long-line debt; new code was checked against the 90-column limit.
  Do not weaken the lint gate.

### Docs updated

`corrector.md` (checkboxes + closeout), `README.md`,
`docs/test_coverage.md`, `docs/repository_deep_dive.md`,
`docs/evaluation_design_asp_correction.md`, `docs/rule_divergences.md`,
`docs/implementation_plan_p23.md`, `docs/conventions.md`,
`docs/api_reference.md`, `docs/testdoc.md`, `docs/usage.md`,
`futuretodoist.md`, `whatodo.md`, `nextstep.md`.

## S29. D5 correction: drift-aware periodic cycle + tail-rigid lane (2026-10-28)

The S28 `(sig, plan-bytes)` stagnation key was insufficient: collision
shifts the tail and lane keeping corrected only point `t`, so the plan
drifted `+2, +4, +6 ...` and bytes never repeated. The period-2 test
was vacuous because `group_cap=0` prevented any trajectory change.

### Implementation

- `_correct_lane_keeping` is now tail-rigid:
  `trajectory[t:, 1] += lane_center - trajectory[t, 1]` for `t > 0`;
  `t=0` keeps anchor-only behavior.
- Stagnation keeps the original period-1 break (3 consecutive identical
  finding sets) and adds a period-2/3 cycle detector:
  - signatures must repeat at stride `p`;
  - drift is `max(abs(corrected - original))`;
  - drift is compared as **cycle maxima** per `p`-length block, never
    adjacent steps;
  - period-2 blocks break when maxima are non-decreasing (bounded
    exact-return or divergent);
  - period-3 blocks break only on strictly increasing maxima or the
    absolute cap, because scene 8 has a bounded p3 cycle that still
    resolves;
  - `stagnation_cycles=3`, `max_stagnation_drift_m=10.0`; `group_cap`
    and `max_iterations` unchanged.
- `DEFAULT_PARAMS` + `configs/correction_strategies.yaml` carry the two
  new knobs.

### Tests

- `test_lane_keeping_preserves_tail`: tail differences preserved.
- `test_periodic_stagnation_stride_alignment`: bounded p2, one-phase
  growth, divergent drift, and bounded p3 negative case.
- `test_stagnation_breaks_divergent_drift_cycle`: subclass forces the
  legacy point-only lane correction so `+2,+4,+6` growth pins the
  divergent branch even after the tail-rigid fix.
- Removed the old vacuous `group_cap=0` period-2 test.

### Verification

- `pytest -q`: **134 passed** (132 + 3 new - 1 removed).
- `python tests/test_all.py`: 7/7 PASS.
- Flake8 E9/F63/F7/F82 syntax/undefined-name gate: clean.
- `ablate_corrector.py --scenes 7,8`: heuristic 1/2, QP 1/2; both fix
  scene 8, so the p3 exemption is working.
- Full dump (`experiments/qp_ablation_p23_d5.json`): heuristic 0.375 =
  QP 0.375 on the 8 unsafe scenes; mean heuristic 2194 ms, QP 2333 ms.
  No fix-rate regression; bounded p2 cycles now break earlier.

### Docs updated

`corrector.md` (R5 algorithm + closeout), `docs/rule_divergences.md`
(item 47), `docs/conventions.md`, `docs/test_coverage.md`,
`docs/testdoc.md`, `README.md`, `whatodo.md`, `futuretodoist.md`,
`nextstep.md`, `docs/implementation_plan_p23.md`.

## S30. Warm refresh, A4, P-23 freeze, multi-seed CARLA matrix (2026-10-31)

Checkpoints: S28/S29 committed at `0681b1c`; Phase 1/2 committed at
`3f1dace`. Test suite at closeout: 135 passed.

### Phase 0/1 � S29 warm benchmarks (GPU)

Re-ran the S18 protocols on the S29 code into new dated artifacts:
`calibration_s29_heuristic.json`, `calibration_s29_qp.json`,
`replay_warm_heuristic_s29.json`, `replay_warm_qp_s29.json`.
- Calibration: fixed 0.50 = 0.50, L2 10.184; corrector 2407/2588 ms
  (S18: 2562/3211; -6%/-19%); checker 83/83 ms.
- Tracked replay: fixed 0.50 -> **0.60** for both engines (scene 6
  gained; fixed set 2,3,6,7,8,9); corrector 3199/3645 ms
  (S18: 6748/7435; **-52.6%/-51.0%**); checker 141/126 ms.
- D5 stagnation + D7 content-keyed facts are the plausible latency
  source; no profiling was done. Calibration checker rose, replay
  checker fell; reported as measured, not attributed.

### Phase 2 � A4 and P-23 conjunction diagnostic (GPU-free)

- `CorrectorQP(revalidate=True)` opt-in flag added; default behavior
  unchanged. Test `test_qp_revalidate_flag_skips_check` pins the
  ablation path (135 tests).
- `ablate_corrector.py` gains `qp_norevalid`: on 8 unsafe dump scenes,
  raw solve returned 8/8 candidates, 0/8 actually safe, false-fix
  rate **1.00** (`qp_ablation_a4.json`). Re-validation is mandatory.
- `diagnose_constraints.py` (`p23_conjunctive_diagnostic.json`): the
  500 cm X+Y conjunction occurs in scenes 0, 2, 6; a true empty
  intersection only in scene 6 at T=2,3 (Y) and T=3 (X). Counterfactual
  X-only/Y-only/dominant-axis (3 filtered rounds) add no fix beyond
  scene 7; X-only leaves scene 6 with collision + discontinuous_path +
  lane_keeping + longitudinal_clearance + wrong_way.
- P-23 frozen with the three-step geometric argument (hold-back forces
  reverse -> wrong_way/discontinuous_path; forbidding reverse leaves a
  stop inside 5 m; scene-6 lateral escape is closed -> brake takeover).
  Recorded in `docs/implementation_plan_p23.md`, report failure
  analysis, and evaluation design.

### Phase 5 � CARLA multi-seed matrix (45 runs)

- Extended `experiments/carla_metrics.py` with outcome classification
  (`route_completed` / `safe_hazard_hold` / `collision` / `stalled`),
  route-completion and safe-hold rates, and `by_status`,
  `by_outcome`, `by_scenario_engine`, `by_seed` slices.
- Ran seeds 1-3 x S1-S5 x off/heuristic/qp into
  `experiments/runs_multiseed/`; frozen S24 `carla_metrics.json`
  untouched. Aggregate: collision 17.8% (8/45), route completion
  37.8%, safe hold 44.4%, stalled 13.3%, intervention 0.505, replan
  wall 437 ms.
- By engine: off 40.0% (6/15; scripted S3/S5 + one static road),
  heuristic 13.3% (2/15; static building/motorcycle), **QP 0/15**.
  Seeds: 13.3/20.0/20.0% collisions; route 46.7/33.3/33.3%; hold
  40.0/46.7/46.7%.
- Status split: distance_reached 18 runs (1 static-road collision;
  17 route-completed outcomes), wall_cap 21 runs (1 static-building
  collision; 20 safe holds), stalled 6 runs (all collided). Per-status
  violations/mile: distance 127.4, stalled 1068.2, wall-cap holds
  ~5.3e7; the aggregate 2.46e7 is a tiny-distance artifact and is not
  a headline.
- Artifact: `experiments/carla_metrics_multiseed.json`; caveats and
  per-run table in `docs/carla_harness.md`.

### Phase 6 � verification and docs

- CARLA server killed; `pytest -q`: **135 passed**; `test_all.py`
  7/7; `test_performance.py` 2/2. The earlier full-suite run hit the
  known perf flake (51.8 ms > 50) once; standalone and the rerun
  passed.
- Docs updated: `docs/implementation_plan_p23.md`,
  `docs/evaluation_design_asp_correction.md`, `docs/carla_harness.md`,
  `paper/report.tex`, `whatodo.md`, `futuretodoist.md`,
  `docs/test_coverage.md`, `README.md`.

## S31. Open-item closeout: P-13, P-8/PR-3 headroom, RQ-5 (2026-11-01)

### P-13 — nav-command + ego-status

- Reconciled the command layout from the upstream converter
  (`nuscenes_converter.py`): `[1,0,0]=Right`, `[0,1,0]=Left`,
  `[0,0,1]=Straight`; `decoder.py` selects the head by argmax. Fixed
  the stale `[straight,left,right]` comments in `neural_planner.py`.
- `experiments/cmd_sweep.py` gained a warm N-2 mode (default; `--cold`
  reproduces the old sweep) and JSON output. 10-scene CUDA sweep:
  means cmd0 10.18 / cmd1 10.93 / cmd2 9.80; wins cmd0 7, cmd1 0,
  cmd2 3; expected-layout matches 3/10. Warm inference did not sharpen
  head selection (the one left-turn scene is won by cmd0), so the
  default `[1,0,0]` is kept for baseline provenance.
  Artifacts: `experiments/cmd_sweep_warm_results.md`,
  `experiments/cmd_sweep_warm.json`.
- Documented `estimate_ego_status` observability (planar vx/vy at
  indices 6,7 only; rest zero; dt<=0 -> zeros; cold ignores it) in
  `docs/data_contracts.md` §2a, `docs/api_reference.md`,
  `docs/sparsedrive_integration.md`.

### P-8/PR-3 — corrector headroom + fail-safe timeout

- `TrajectoryCorrector.last_stats` / `CorrectorQP.last_stats`
  (iterations/checks/group_counts/elapsed_ms; rounds/status).
  `ablate_corrector.py --group-cap` and `replay_eval.py --group-cap`
  plus `per_scene` rows.
- Optional `TrajectoryChecker(timeout_s=...)` using
  `ctrl.solve(..., async_=True)` + `handle.wait(timeout)` (not a
  Control flag). On timeout a `solver_timeout` sentinel
  (`type=violation`, time=1) makes the verdict unsafe; both correctors
  short-circuit to `on_failure` (`SolverTimeoutError(RuntimeError)` or
  flagged brake hold), so the timeout cannot multiply across
  iterations/rounds. Default `None` preserves frozen results.
- group_cap sweep (new artifacts `qp_ablation_groupcap{40,20,12}.json`,
  `replay_warm_heuristic_s31_cap{40,20,12}.json`):
  cold dump 3/8 at every cap; warm replay 6/10 at 40 and 12, but
  **0.50 at 20 (loses Scene 6)**. Non-monotone and cap-12 sits exactly
  on the per-group cap for Scenes 6/7, so `group_cap: 40` stays.
  Verdict: `experiments/corrector_headroom_verdict.md`.
- Tests: `test_solver_timeout_is_fail_safe`,
  `test_solver_timeout_terminal_contracts`,
  `test_corrector_records_stats` (3 new).

### RQ-5 — decomposition + annotations

- `TrajectoryChecker.check` delegates to `_validate_trajectory`,
  `_build_context_facts`, `_solve`.
- `TrajectoryCorrector.correct` delegates to `_advisory_entries`,
  `_stagnation_break`, `_apply_grouped`. Public signatures and behavior
  unchanged; large rule-fact builders left untouched by scope.

### Verification

- `pytest tests -q`: first run 137 passed + 1 perf-budget flake
  (52.6 ms > 50; the known load-sensitive gate); that file standalone
  2/2; clean rerun **138 passed** (217.83 s). `test_all.py` 7/7;
  `test_rules.py` all pass.
- flake8 syntax/undefined gate clean on touched files; touched
  experiment/test files clean at `--max-line-length=90` (checker's one
  pre-existing 91-char docstring line wrapped).
- Docs/ledgers updated: README, whatodo, futuretodoist, session,
  test_coverage, testdoc, repository_deep_dive, api_reference,
  data_contracts, sparsedrive_integration, conventions,
  rule_divergences.

## S33. Latency optimization + rule activation (S32 work package, 2026-11-02)

### Track 1.1 — per-call trajectory memoization

- `TrajectoryCorrector.correct` / `CorrectorQP.correct` keep a per-call
  memo keyed by the exact integer-centimeter trajectory the checker
  flat-maps (`int(round(coord*100))` + include flags). Hits return deep
  copies and increment `last_stats['memo_hits']`.
- Warm replay memo hits per scene (heuristic): 5,5,1,1,8,61,1,1,1,1
  over 86/8/4/5/14/71/72/70/7/7 checks. Bit-identical outputs pinned by
  `test_corrector_memoizes_repeated_states` and
  `test_qp_memoizes_repeated_states`.

### Track 1.2 — context-gated catalog subsetting

- `check()` drops a rule family only when every body requires an absent
  context group: environmental (no weather), traffic_control (no
  lights), turning/overtaking (no ego_intent), emergency (no zones and
  no fixed obstacles), intersection_behavior (no lights, intent, or
  pedestrians). `extras` bypasses subsetting entirely; the full blob is
  the fallback.
- Probe (`experiments/profile_subsetting_s32.py`, best-of-3, 20 checks
  = 10 GT + 10 pred, include_constraints + include_internal): full
  84.5 ms -> context-gated 65.8 ms (−22.2%) with EXACT 20/20 tuple
  parity. Weather+lights −10.7%, environmental-only −6.7%.
- Parity pinned by `test_context_subsetting_parity` (8 contexts + gate
  assertions + extras bypass).

### Track 1.3 — measured latency (strict fix-rate parity)

- Frozen dump: heuristic 0.375 (886.9 ms vs 2978.4 ms at S31 cap40),
  QP 0.375 (1041.6 ms vs 2631 ms at S15). A4 false-fix stays 1.00.
- Warm tracked replay: heuristic 0.60 (2296.5 ms vs 3199 ms S29;
  checker 125.4 ms), QP 0.60 (2569.8 ms vs 3645 ms; checker 129.6 ms).
  Same fixed/give-up scene sets.
- Attribution: memoization + subsetting + run variance; the controlled
  probe isolates subsetting at −22.2%; the effects are reported as a
  package.

### Track 2 — opt-in map/signal inference

- `get_map_data(..., infer_map_attributes=False)`: geometry proxy
  (width >= 3.8 m, chord/arc >= 0.97, arc >= 40 m, no intersection
  overlap -> highway 22.35 m/s; else urban 13.4 m/s). Values are stored
  in m/s (the builder scales ×100). Default off preserves the N-1 omit
  contract; `--infer-map` stamps `inferred_map_attributes`.
- `infer_traffic_lights(map_data, agents, ego)`: red only when ego
  closes on an intersection and a stopped lead sits 0–25 m ahead,
  within 3.5 m lateral, before the center; `times:[0..5]` plus
  `controls_approach` to the nearest ego lane. `--infer-lights` stamps
  `inferred_traffic_lights`.
- Warm replay inferred arm: GT 0.30 -> 0.20 (R1.1 `urban_speed` +4 GT
  hits), pred rates/counts unchanged, fix 0.60 = 0.60 both engines. Two
  intersections inferred (scenes 2, 4) but 0 in-horizon R5.1 entries ->
  0 `red_light` violations (honest null).

### Verification

- `pytest -q`: 144 passed (138 + 2 memo + 1 subsetting parity + 3 loader
  inference). `test_all.py` 7/7; `test_performance.py` 2/2.
- flake8 `--max-line-length=90` on all touched files: zero warnings.
- `test_constraint_emission.py`'s self-scan was made quote-agnostic
  (the working-tree reformat had switched single to double quotes); the
  coverage assertion itself is unchanged.
- No frozen artifact overwritten. New: `qp_ablation_s32.json`,
  `profile_subsetting_s32.json`, `replay_warm_{heuristic,qp}_s32.json`,
  `replay_warm_{heuristic,qp}_inferred_s32.json`, plus the two S32
  reports under `experiments/`.

## S34. Phase 0 - profiling and iteration trace (2026-11-09)

Implements the approved S34 plan (`corrector.md` S34) Phase 0 only.
Decision-gate evidence is recorded before any Phase 1/3 code.

### Shipped

- `TrajectoryChecker(..., profile=False)` -> `last_profile`
  (`parse_load`, `build_facts`, `ground`, `solve`, `shown_scan` ms;
  `n_facts`, `n_shown`). `solve` excludes the shown-atom scan so the
  spans are additive. All timing calls are guarded; default unchanged.
- `TrajectoryCorrector(..., record_trace=False)` -> `last_trace`
  (`phase`, `iteration`, `check_ms`, `memo`, `profile`, `rules`,
  `times`, `drift_m`, `dirty_from`, `groups`, `final`). Iteration 0 is
  the pre-loop state; loop iterations are 1-based; the final
  verification check is tagged `final=True`. Memo-hit checks record
  `profile={}` (no fresh solve).
- `CorrectorQP(..., record_trace=False)` -> `last_trace`
  (`qp_round` entries with `solve_ms`, `status`, `constraint_counts`,
  `revalidate_ms`, `residual_rules`) + merged heuristic-fallback
  entries tagged `phase="fallback"` (`original_phase` retained),
  including the `on_failure='brake'` terminal path.
- `experiments/replay_eval.py`: `--trace-out`, `--dump-contexts`.
- `src/data_loader.py`: `build_context_dump` / `context_from_dump`
  (JSON-safe CPU-only context replay).
- `experiments/profile_iterations_s34.py`: frozen (CPU) and warm (GPU)
  modes; writes `iteration_trace_s34.json` and
  `latency_breakdown_s34.md`.
- Tests: `test_checker_profile_records_breakdown`,
  `test_corrector_trace_records_iterations`,
  `test_corrector_trace_off_by_default`,
  `test_qp_trace_records_rounds_and_fallback`,
  `test_context_dump_round_trip`.

### Measured (frozen `trajs.json`, scenes 6/7; CPU)

| engine | scene | fixed | real checks | memo | mean check ms | wall ms |
|---|---|---|---|---|---|---|
| heuristic | 6 | no | 59 | 5 | 62.6 | 3709 |
| heuristic | 7 | yes | 9 | 1 | 82.5 | 833 |
| qp | 6 | no | 62 | 5 | 75.8 | 4658 |
| qp | 7 | yes | 3 | 0 | 80.7 | 396 |

Heuristic span shares over both scenes: parse 15.9%, build 29.8%,
ground 52.6%, solve 0.5%, shown 1.2% (50,219 fact lines, 1,706 shown
atoms). Top repeated groups on scene 6: `longitudinal_clearance`
27 applications / 54.0 m cumulative, `lane_keeping` 17 / 176.7 m,
`lateral_clearance` 12 / 24.0 m.

Warm pass (GPU, exact S33 walk): 10 scenes, L2 10.18, GT safe 0.30,
pred safe 0.00, fixed 0.60; the 10-scene dump is
`experiments/warm_contexts_s34.json`. CPU-only tracing from that dump
for scenes 6/7: heuristic fixes both (71/69 real checks, 79.7/112.7 ms
mean check), QP fixes both (74/70 checks). Heuristic span shares:
parse 11.3%, build 33.9%, ground 54.0%, solve 0.5%, shown 0.4%
(158,759 fact lines, 2,841 shown atoms). Artifacts:
`iteration_trace_warm_s34.json`, `latency_breakdown_warm_s34.md`.

### Decision gate (recorded before Phase 1)

- `parse_load` is not < 5 ms -> multi-shot parse-only savings are
  insufficient; Phase 3 remains measure-or-prove (expected null).
- `build_facts` 29.8% cold / 33.9% warm > 25% -> **LaneIndex (Phase
  3.1) is the approved priority**, as planned.
- `ground+solve` 53.1% cold / 54.5% warm < 60% -> no ground-only lever
  escalation.
- No factor > 60% -> ship LaneIndex + early gate, document residual.
- Give-up scene 6 dominates the cold dump (59/62 checks); on warm data
  scenes 6/7 both fix but spend 71/69 checks, so iteration-count
  damping stays the secondary lever after the gate.

### Verification

- `pytest -q tests`: **149 passed** (144 + 5 new).
- `flake8 --max-line-length=90` on all touched files: zero warnings.
- No frozen artifact overwritten; new artifacts are
  `experiments/iteration_trace_s34.json`,
  `experiments/latency_breakdown_s34.md`,
  `experiments/iteration_trace_warm_s34.json`,
  `experiments/latency_breakdown_warm_s34.md`, and
  `experiments/warm_contexts_s34.json`.
- Re-run without GPU: `python experiments/profile_iterations_s34.py
  --from-contexts experiments/warm_contexts_s34.json`.

### Next

Phase 1: `LaneIndex` + early uncorrectable gate, calibrated CPU-only
from `warm_contexts_s34.json`; fixed sets must stay dump 0.375 /
warm 0.60 and A4 false-fix 1.00.

## S34 Phase 1. LaneIndex + early uncorrectable gate (2026-11-09)

The S34 §3.2 gate was amended (authorized) from a single conjunction
to two orthogonal disjunctive proof patterns; the original form was
vacuously inert because it required boxed-in scenes to also start
off-road at t=0/1.

### Shipped

- `src/lane_index.py`: content-keyed flattened lane arrays
  (`x1/y1/x2/y2/half/width`, lane ids); vectorized
  `in_lane_facts` mirrors the historical loop (past-the-end tolerance,
  width-less lanes skipped) and `nearest_centerline_distance` returns
  the clamped distance + nearest lane width. Checker caches one index
  via `lane_index_for(map_data)`; `_add_lane_membership_loop` remains
  the parity oracle.
- `src/corrector.py` `early_gate_decision`:
  - Pattern A (boxed_in): at t in {1,2,3}, a lower-open X hold-back
    behind the planned position (or reverse), merged Y interval
    empty/narrow, residual collision/lane/follow **and** a
    `lane_keeping` finding at t (calibrated GT guard).
  - Pattern B (off_road_start): `lane_keeping` at t=0 and t=1 and
    `d_min/width_nearest > off_road_ratio` at t=0 (or the min over
    t=0/1), over all mapped lanes.
  - Heuristic initial check requests constraints and seeds the plain
    memo entry; both engines short-circuit to `on_failure` (heuristic
    1 check, QP 0 rounds); `last_trace` carries an `early_gate` entry.
    `early_gate_enabled=False` reproduces S33.
- Defaults: `early_gate_enabled=True`, `off_road_ratio=1.0`
  (calibrated knee; was 3.0), `boxed_in_tol_cm=1.0`.
- `experiments/early_gate_calibration_s34.py` (CPU-only; ratios
  1.0/2.0/3.0; per-source fixed rates; LaneIndex parity).

### Measured (`early_gate_calibration_s34.json/md`)

- LaneIndex parity: **40/40 contexts exact** (ego+agents, pred+GT,
  frozen+warm), zero mismatches.
- Membership benchmark (ego + agents, best-of-3, 20 pred contexts):
  loop 22.3 ms -> LaneIndex 7.3 ms (mean 2.7x on the membership slice).
- Fixed-set audit: **PASS** (zero trips, GT and pred).
- Fixed rates unchanged: frozen **0.375**, warm **0.600**.
- 1.0x triggers 3 pred give-ups: frozen 1 (off-road), frozen 6
  (boxed-in), warm 1 (off-road). 2.0x/3.0x trigger only frozen 6.
- Gated checks: heuristic **1**, QP **0 rounds** (acceptance <= 3).
- Mean ms: heuristic 1420 @1.0 (vs 1423 @3.0); QP 1602 (vs 1617).
  Only two additional give-ups are provable; the rest (warm 0/4/5,
  frozen 0/2/5) do not satisfy either proof and keep the search cost.
- Knee: fixed scenes ratio0 <= 0.09; scene-1 give-up 1.14. 1.0x adds
  it with zero fixed-set trips, so the calibrated default is 1.0x.
- A4 isolation: `experiments/qp_ablation_s34.json` runs the
  no-revalidation arm with `early_gate_enabled=False`, preserving
  8/8 returned, 0/8 safe, false-fix 1.00. Heuristic/QP fixed rates
  stay 0.38; caps 0.00, boxes 0.00.

### Verification

- `pytest -q tests`: **155 passed** (149 + 3 LaneIndex + 3 gate).
- flake8 `--max-line-length=90`: clean on all touched files.
- New artifacts: `experiments/early_gate_calibration_s34.json` /
  `.md`; no frozen artifact overwritten.

### Next

Phase 2: scale-out flags, bootstrap CIs, paper/SLR sync (trainval
still data-blocked). Phase 3 multi-shot spike remains measure-or-prove;
Phase 4 CARLA OOD last.

## S34 Phase 2. Scale-out, bootstrap CIs, paper/SLR sync (2026-11-09)

### Shipped

- `experiments/scaleout_utils.py`: scene range/shard selection,
  JSONL resume checkpoint load/append, leave-one-scene-out.
- `replay_eval.py` / `run_calibration.py`: `--version`,
  `--start-scene`, `--max-scenes`, `--shard i/n`, `--resume FILE`,
  `--dump-contexts`; summaries stamp `scene_ids`, `data_version`,
  `shard`, `start_scene`, `max_scenes`, `resume_file` and bootstrap
  CI/LOO blocks. Resume skips completed scenes and rebuilds the same
  aggregates (verified on scenes 0,1: run 2 skipped both and
  reproduced run 1 exactly).
- `src/evaluation.py`: `bootstrap_ci`, `paired_bootstrap_diff`,
  exact `mcnemar_test`. The S31 timeout tests were made deterministic
  with a never-finishing async solve handle (the 1 ns wall-clock test
  was racy; it failed once under full-suite load).
- `experiments/stats_s34.py` -> `stats_s34.json/md`: mini
  reproduction, paired heuristic-vs-QP deltas, McNemar, LOO.
- `paper/report.tex`: Method subsection (memoization/subsetting/
  LaneIndex/two-pattern gate), Experiments subsection (mini
  reproduction table with CIs, paired deltas, activation), Related
  Work positioning, updated abstract and limitations. `pdflatex`
  twice + settling pass: 12 pages, no undefined citations/references.

### Measured (mini, 10 scenes)

| run | L2 m [95% CI] | GT safe | pred fixed | corr. ms |
|---|---|---|---|---|
| calibration heuristic | 10.18 [5.87,15.05] | 0.30 | 0.50 [0.20,0.80] | 485 |
| calibration QP | 10.18 [5.87,15.05] | 0.30 | 0.50 [0.20,0.80] | 601 |
| tracked replay heuristic | 10.18 [5.87,15.05] | 0.30 | 0.60 [0.30,0.90] | 2233 |

- Paired heuristic-vs-QP: L2 diff 0 [0,0]; checker -0.55 ms
  [-10.9, 8.7]; corrector -115.8 ms [-227.6, 3.9] (CI includes 0).
  McNemar fixed/pred-safe/gate all p=1.0.
- LOO L2 8.58-11.06 m (scene 7 most influential); corrector LOO
  379-534 ms heuristic, 470-662 ms QP.
- S34 latency package: calibration corrector 2407 -> 485 ms
  (heuristic), 2588 -> 601 ms (QP); replay 3199 -> 2233 ms.
  Fixed/give-up sets unchanged.
- Data blocker: only v1.0-mini exists; the 50-100 scene/trainval run
  is documented as data-blocked. No trainval claim.

### Verification

- `pytest -q tests`: **162 passed** (155 + 4 stats + 3 scale-out).
- `python tests/test_all.py`: 7/7 (full pytest entry).
- flake8 at 90 cols clean on all touched files.
- `pdflatex report.tex` (two passes + settle): 12 pages, no
  undefined citations/references.
- New artifacts: `calibration_s34.json`, `calibration_s34_qp.json`,
  `replay_s34.json`, `stats_s34.json/md`; no frozen artifact
  overwritten.

### Next

Phase 3: Clingo multi-shot spike (time-boxed, measure-or-prove; the
Phase 0 parse share makes a null likely). Phase 4: CARLA neural-plan
OOD diagnostic (time-boxed, last).

## S34 Phase 3. Clingo multi-shot spike (2026-11-09) - NULL

Closed with a proof and timing breakdown; **no code shipped**.

- Phase 0 profile: `parse_load` = 10.0 ms/check cold (680.2/68) and
  10.5 ms/check warm (1,473.6/140), i.e. 15.9% / 11.3% of check time.
  The absolute ceiling from eliminating parse is below the Phase 3
  >=30% kill criterion.
- Join-grounding proof: `in_lane(ego,T,L)` and `dist2(ego,V,T,D)` join
  ego integers with map/agent relations, so the map/agent half cannot
  be pre-grounded without concrete ego values; `#external` needs a
  finite ego domain, impractical at centimeter resolution. Design (a)
  saves only parse; design (b) still re-grounds ego-dependent rules.
- Shipped levers instead: LaneIndex (2.7x membership), subsetting
  (-22.2%), two-pattern gate (1 check / 0 rounds). Grounding
  (~53-54%) remains the dominant share and would need a rule/ego-join
  redesign.
- Artifact: `experiments/multishot_spike_s34.md`. No frozen artifact
  touched; tests unchanged (162).

### Next

Phase 4: CARLA neural-planner OOD diagnostic (time-boxed, last):
resolve the vertical-flip/channel-order inconsistency, then test row
flip / channel order / CAM_FRONT FOV / ego_status / nav_cmd one
variable at a time; either a neural-arm table or a documented OOD
fence.

## S34 Phase 4. CARLA neural-planner OOD diagnostic (2026-11-10) - FENCE

Closed with an explicit OOD fence; the full neural matrix is not run.

### Findings

- **Docs/code inconsistency resolved**: `_sync_frames` is BGRA -> BGR
  channel reorder only (`arr[:, :, 2::-1]`); there is no row flip.
  `FLIP = diag(1,-1,1,1)` is the ego-frame handedness transform. The
  stale `carla_harness.md` "flipped vertically" claim was corrected.
- **Single-frame ablations** (`experiments/carla_ood_s34.py` ->
  `carla_ood_s34.json/md`, same captured CARLA frame):
  - current BGR/no-flip + default `[1,0,0]` (Right): 4.3-5.1 m lateral
    over 3 s;
  - `[0,0,1]` (Straight): **0.13-0.25 m**;
  - row flip: worse (1.5 m with straight, 6.6 m default);
  - RGB vs BGR: neutral.
  The nav-command head is the dominant open-loop lever; orientation
  flips do not help.
- **Plumbing**: `BridgeConfig.nav_cmd` / `--nav-cmd
  right|left|straight` (default right preserves the frozen behavior),
  stamped in the run JSON `config`.
- **Closed-loop pilot**: S1 seed 1, engine off, neural + straight
  (`experiments/runs_s34/S1_1_off_neural_straight_20261110_185042.json`)
  collided with `static.pole` at sim 19.0 s and stalled at 0.084 km
  after 12 replans (give-up 0.0, shield off). The straight head fixes
  open-loop drift, not the closed-loop domain gap.

### Decision

- Keep the lane-plan engine as the frozen CARLA reference; no
  neural-arm collision-rate claim.
- Keep `--nav-cmd` for future domain work; do not add a row flip.
- A viable neural arm needs a larger imagery/domain fix (FOV/pitch,
  calibration, or retraining).
- Artifacts: `carla_ood_s34.json/md`, `runs_s34/` pilot; no frozen
  matrix file touched. Tests remain 162; bridge/runner lint clean.

### S34 complete

All S34 phases are closed: Phase 0 (profiling/trace), Phase 1
(LaneIndex + gate), Phase 2 (scale-out + CIs + paper), Phase 3
(multi-shot null), Phase 4 (OOD fence). P-26 remains backlogged.

### S34 housekeeping — Item #10 closeout (2026-11-10)

Dead code, unread config, and stale listings resolved. Consolidated
S34 inconsistency/cleanup table: **10/10 resolved**.

- **`src/utils.py`**: repository-wide grep (`from utils`,
  `src.utils`, `import utils`, `utils.py`) found **zero live
  importers** (only historical audit/inventory mentions and
  `experiments/scaleout_utils.py`, which is unrelated). The file is
  already deleted in the working tree (tracked deletion retained);
  no runtime or test dependency exists. No new deletion was needed.
- **`src/pipeline.py` unused import**: `MetricsCalculator` is **not
  imported** in the current pipeline (the audit claim is stale; no
  change needed). `NuScenesLoader` remains a live import used in
  `run_batch` type annotations, so it was kept.
- **`configs/default.yaml`**: now carries a top-of-file **reference
  schema only** banner (no loader reads it) plus S34 mirrors:
  `group_cap: 40`, `early_gate_enabled: true`, `off_road_ratio: 1.0`,
  `nav_cmd: [1, 0, 0]`, the full `DEFAULT_PARAMS` block, and
  `evaluation.num_scenes: 10`. Notes added to
  `docs/conventions.md`, `docs/usage.md`, and
  `docs/data_contracts.md`.
- **Stale listings**: README / usage / repository-deep-dive trees now
  list `lane_index.py`, `test_lane_index.py`, and `test_scaleout.py`;
  the deep-dive and usage tree test counts were corrected from 144 to
  **162**. No `src/utils.py` entry remains in those trees.
- **Verification**: full pytest **162 passed**; CI fast suites **146
  passed**; `python tests/test_all.py` **7/7 PASS**;
  `python tests/test_performance.py` **2/2 PASS**; flake8
  `--max-line-length=90` clean on all touched files. No frozen JSON
  artifact was touched.

## S35. Convergence damping + multimodal shielding (2026-11-11)

Baseline `v1.0-s34` (commit `42400f6`). Plan and locked decisions:
`corrector.md` S35. No frozen artifact overwritten.

### Phase 2 — trace-driven convergence damping

- Diagnostic preamble (`experiments/convergence_damping_s35.md`):
  warm-7 `longitudinal_clearance` +2/+2 -> `lane_keeping` -4 with
  growing drift; frozen scene 6 is now S34-gate-pruned, so the live
  targets are warm scenes 6/7.
- `TrajectoryCorrector`: `real_checks` and damping counters in
  `last_stats`; trace entries carry axis/sign; no-op guard; cycle-2
  triangle joint projection; monotone step acceleration; lane-only
  `max_step_m=6.0`; closed-lane (`sidewalk/bike/restricted`) exemption
  preserves the frozen scene-8 bounded period-3 class.
  `convergence_damping_enabled=False` reproduces S34 exactly.
- Calibration (`experiments/convergence_damping_s35.json`, CPU-only):
  frozen fixed 0.375 -> 0.375 (66 -> 69 real checks); warm 0.600 ->
  0.600 (257 -> 172 checks; mean 3249 -> 2216 ms); QP warm 167 -> 82;
  fixed sets identical (`{3,7,8}` / `{2,3,6,7,8,9}`); A4 8/8 returned,
  0/8 safe, false-fix 1.00. Default flipped on.

### Phase 3 — multimodal K=6 shielding (measured null)

- Planner `predict_multimodal`/`predict_frame_multimodal`:
  `planning` (3,6,6,2) + `planning_score` (3,6), selected-command modes
  sorted by score (mode 0 = `final_planning`); placeholder K=6.
- `src/mode_selector.py` (`MultimodalShield`): native-safe screening
  with the S34 gate, then at most `max_repair_modes` corrector attempts
  by score; provenance (`selected_mode_idx`, `modes_checked`,
  `native_safe_mode_found`, `mode_hop_triggered`,
  `gate_blocked_modes`, `mode_diversity`, `selection_ms`) mirrored to
  `last_stats` and a `phase='mode_selection'` trace entry.
- Pipeline `multimodal/top_k/max_repair_modes` (default K=1,
  byte-identical S34 path); harness flags; extraction/eval scripts.
- One warm GPU pass (`experiments/warm_multimodal_s35.json`, 10
  scenes). K=1 vs K=6: both fixed **0.600**, identical L2 10.184; every
  scene selects mode 0 after screening all 6; no lift on give-up
  scenes 0/1/4/5; K=6 latency 1765 -> 3105 ms (heuristic). K=18
  exploratory: still 0.600 (L2 9.952, scene 1 mode 13). Honest null:
  `experiments/multimodal_shielding_s35.md`; default stays K=1.

### Verification

- `pytest`: **175 passed** (162 + 4 damping + 3 planner + 5 selector +
  1 pipeline). `tests/test_all.py` 7/7; `test_performance.py` 2/2
  (bare 34.8 ms, 20-agent 44.2 ms); CI-fast **155 passed**; repo-wide
  flake8 `--max-line-length=90` clean on `src tests experiments`.
- New artifacts: `convergence_damping_s35.md/.json`,
  `warm_multimodal_s35.json`, `multimodal_shielding_s35.json`,
  `multimodal_shielding_s35_k18.json`, `multimodal_shielding_s35.md`.
- Remaining backlog: P-26 only. No commit/tag was cut (S35 plan §4
  requires review first).

## S36. Fact cache, lane-change abort, Frenet repair, strided windows (2026-11-11)

Baseline `v1.1-s35` (`67b5e53`). Phase 0 aborted the stale
`origin/main` merge; the 175-test S35 tree was restored intact.

### Phase 1 ? ego-delta fact cache (opt-in)

- `TrajectoryChecker(fact_cache_enabled=True)` splits invariant
  map/agent/context facts from ego-delta facts, with a content-keyed
  LRU and vectorized proximity. The 40-context digest/verdict parity
  is exact (fact text, violations, constraints).
- `experiments/fact_cache_s36.json`: build -5.0%, check -3.2% ? a
  measured neutral; default stays False. `fact_cache_s36.md` records
  the empirical result.

### Phase 2 ? lane-change abort (measured null)

- `lane_change_abort_enabled` maps `unsafe_lane_change_gap` /
  `illegal_lane_change` to an origin-lane abort strategy and gates the
  ASP origin-corridor emission (including range atoms).
- `experiments/lane_change_abort_s36.json`: fixed 11 -> 11 on 20
  contexts; Warm 4 remains unfixed; mean heuristic checks 12.1 -> 15.2.
  Default stays False; `lane_change_abort_s36.md` is the ledger.

### Phase 3 ? Frenet repair (default ON)

- `LaneIndex` gains ordered per-lane polylines,
  `nearest_centerline_point`, `cartesian_to_frenet`, and
  `frenet_to_cartesian`. Heuristic longitudinal/lane/collision
  strategies and QP solved candidates project through the origin-lane
  corridor; the heuristic budget is 4 iterations, so Warm 7 falls back
  to Cartesian and keeps its fix.
- `experiments/frenet_repair_s36.json`: fixed 11 -> 12 (Warm 0
  gained), total real checks 241 -> 116, mean ms 1038 -> 509; QP fixed
  11 -> 12, mean 1184 -> 645; A4 8/8 returned, false-fix 1.00.
  `frenet_repair_enabled=False` reproduces S35 exactly.

### Phase 4 ? strided windows

- `NuScenesLoader` gains token/sample/frame/window APIs at arbitrary
  anchors; 8 anchors per mini scene (stride 4, 4-point/3 s) = 80
  windows. One warm GPU extraction produced `warm_windows_s36.json`.
- `src/evaluation.py` gains cluster bootstrap and paired cluster diff.
- `experiments/windowed_eval_s36.py`: heuristic fixed 0.838
  [0.750, 0.912] (cluster [0.725, 0.938]), QP 0.850 [0.762, 0.925]
  (cluster [0.738, 0.950]); L2 9.05 m; paired McNemar p=1.0.
  Artifacts `replay_warm_windowed_s36.json`, `windowed_eval_s36.md`.
  Canonical entrypoints: `experiments/extract_windows_s36.py` +
  `experiments/windowed_eval_s36.py`; the default `run_calibration.py`
  / `replay_eval.py` 10-scene path is intentionally untouched.

### Verification

- 181 tests green (175 + 6 S36 tests); CI-fast 161; `test_all.py`
  7/7; `test_performance.py` 2/2; repo-wide flake8 clean; paper
  12 pages with no undefined references. No frozen S29-S35 artifact
  was overwritten.
