# Test Coverage — ASP Safety Layer

Generated 2026-09-26 from `experiments/coverage_probe.py` (72/72),
refreshed 2026-10-21 (S13-S17 suites), 2026-10-28 (P-23
regression tests), 2026-11-02 (S33 memo/subsetting/inference),
2026-11-09 (S34 Phase 0 profiling/trace + Phase 1 LaneIndex/gate), and
2026-11-11 (S35 damping + multimodal; S36 cache/Frenet/windows).
The P-9 registry test (`test_rule_registry`) fails the suite if any
catalog `violation/`/`hazard`/`warning` head lacks a quoted firing
assertion under `tests/`.

## Headline

- **181 tests green (collected 2026-11-11)**: S35's 175 plus 6 S36
  tests (fact-cache parity, lane-change corridor/strategy, Frenet
  round-trip, cluster bootstrap, strided windows). S34's 162 plus 4
  damping (`test_convergence_damping_default_and_disable_path`,
  `test_triangle_damping_terminates_oscillation`,
  `test_noop_guard_breaks_unknown_group_churn`,
  `test_step_accel_scale_caps_and_resets`), 3 planner multimodal
  (`test_postprocess_multimodal_golden`,
  `test_postprocess_multimodal_fail_loud`,
  `test_placeholder_multimodal`), 5 selector
  (`tests/test_mode_selector.py`), and 1 pipeline multimodal
  (`test_pipeline_multimodal_placeholder`).
- S34 baseline: 162 tests green (collected 2026-11-09): 144 fast (Clingo, no GPU;
  104 baseline + 10 S28 + 2 S29 + 1 A4 + 3 S31 timeout/stats + 2 S33
  memo + 1 S33 subsetting parity + 3 S33 loader inference + 1 S34
  checker profile + 3 S34 corrector/QP trace + 1 S34 context-dump
  round-trip + 3 S34 LaneIndex + 3 S34 early gate + 4 S34 statistics
  + 3 S34 scale-out helpers) + 8 sparse_drive + 7 pipeline +
  1 `test_all_components()` (RQ-6 pytest entry) + 2 P-23 regression
  tests in `test_qp_feasibility.py`.
  S31 added the fail-safe timeout contract, terminal-contract and
  `last_stats` tests. S13-S17 contributed 26:
  `test_constraint_emission.py` (12), `test_qp_feasibility.py`
  (13, incl. bound-family + one-sided pins),
  `test_pipeline_corrector_modes` (1, in pipeline file). S30 added the
  `revalidate=False` A4 pin (`test_qp_revalidate_flag_skips_check`).
  S33 added `test_corrector_memoizes_repeated_states`,
  `test_qp_memoizes_repeated_states`,
  `test_context_subsetting_parity`, and the three
  `test_data_loader.py` inference tests. S34 added
  `test_checker_profile_records_breakdown`,
  `test_corrector_trace_records_iterations`,
  `test_corrector_trace_off_by_default`,
  `test_qp_trace_records_rounds_and_fallback`, and
  `test_context_dump_round_trip`. S34 Phase 1 added the LaneIndex
  parity/distance/cache tests (`tests/test_lane_index.py`) and the
  early-gate decision/heuristic-terminal/QP-round-skip tests
  (`tests/test_corrector.py`). S34 Phase 2 added bootstrap/McNemar
  tests (`tests/test_evaluation.py`) and scene-selection/resume/LOO
  helper tests (`tests/test_scaleout.py`); the S31 timeout tests are
  now deterministic via a never-finishing async solve handle.
- 72/72 catalog findings fire on demand; every family has firing +
  quiet pairs except where noted.
- Solver-internal atoms (`ttc_band`, `threat_level`,
  `comfort_score`, `future_violation`, `any_violation`) are covered
  via `check(include_internal=True)` in `test_t2_coverage.py`.
- New S13-S17 coverage: constraint emission (head-coverage
  self-check, firing+emission per family, exemption pin), QP exact
  projections (v_max/a_max/box/spring), safe passthrough, speed +
  red end-to-end re-validation through real Clingo, bound-family
  caps/boxes routing, one-sided hold-back exact tuples.

## Per-family status

| Family | Firing tests | Notes |
|---|---|---|
| R1 speed | urban/hwy/zone/min/VRU/default | min-band feasibility assumed |
| R2 lanes | keeping/transition, illegal, gap, wrong-way, HOV, departure warning | transition exception tested |
| R3 following | time floor, tailgating, queue oscillation | R3.4 overflow fixed |
| R4 collision | lateral/longitudinal, bubble, cut-in, rear-end, sideswipe | R4.2 now along-track |
| R5 signals | red, yellow zone, green+obstacle, flashing red/yellow, arrow | RTOR 3 gates |
| R6 priority | uncontrolled (+tie/clear), roundabout, turn yield, emergency, crosswalk | R6.2 needed conflict-zone fix |
| R7 turns | RTOR x3, left-across, U-turn (sign + sightline), signal, radius | radius needs `min_turning_radius` extra |
| R8 overtake | solid, oncoming, zone, sightline, right-side, clearance | `overtaken_type` via extras |
| R9 VRU | unmarked corner, school guard, bike lane, blind spot, sidewalk | blind-spot stale clause via extras |
| R10 intersection | queue cut, box blocking, protected lane, right-turn ped | queue facts via extras |
| R11 emergency | brake feasibility, evasion bounds, guardrail, construction x2 | evasive/hazard via extras (no generator yet) |
| R12 comfort | accel/decel, lat accel/jerk, reversal, score | advisory-only score via internal atoms |
| R13 predictive | collisionecast, 3 TTC bands, arbitration cascade, horizon agg | cascade pinned single-label |
| R14 environment | wet, headlights, visibility (+weather variants) | caps via weather dict |
| R15 complex | platoon x2, merge, wave, multiway | merge order is a labeled heuristic |
| Checker | shape/cull/warnings/times/determinism/aliasing/duplicates/conflict-cull/static-cache invalidation | edges file |
| Corrector | converge/no-op/raise/advisory/idempotent/min-boost/brake/cap/tail/dual-id/stagnation/drift, lane tail, safe-following tail, solver-timeout fail-safe + terminal contracts, `last_stats`, S35 damping triangle/no-op/accel/disable parity, S36 lane abort/Frenet fallback | 30 tests |
| Constraints | contract, head-coverage self-check, R1-R5/R6.5/R12/R13 firing+emission, exemption pin | emission file (S13) |
| QP corrector | exact v_max/a_max/box/spring projections, fail-loud, safe passthrough, speed+red re-validation, bounds families (full/caps/boxes), one-sided hold-back, joint-feasibility cycle, range corridor, disjoint/wide range, t-1 accel lookup, boxes-range filter | test_qp_feasibility.py (S14-S17 + P-23 + S28) |
| Loader | placeholder schema/determinism/hostile-9/reachable-red | real path via calibration |
| Metrics | formulas + yaw/validation/FDR/keys + real outputs | T-10 |
| Planner | shapes/golden/fail-loud/STEP_DT/determinism/temporal/status | GPU paths via harnesses |
| Pipeline | run/batch/red-E2E/detections/errors/raise/timing/modes | real inference (slow); `corrector_mode` pin S15 |
| Perf | bare <50 ms (best-of-5 min, two-tier breach retry; runs FIRST via tests/conftest.py cold-machine ordering) | 3 hardenings; full-suite flake fixed 2026-10-21 |

## S31 open-item closeout

- P-13 warm nav-command sweep: `experiments/cmd_sweep_warm_results.md`
  (no consistent physical mapping; default `[1,0,0]` kept).
- P-8/PR-3: fail-safe `solver_timeout` + `SolverTimeoutError`; no
  robust lower `group_cap` (`experiments/corrector_headroom_verdict.md`).
- RQ-5: `check()`/`correct()` decomposed into annotated private helpers.

## N-1 rule-silence coverage (real nuScenes-mini)

Source: `NuScenesLoader._load_nuscenes_map_data` deliberately emits only
`lanes`, `lane_width`, `lane_direction`, `intersections`, `lane_type`
(bicycle), `crosswalks` and `sidewalks`; it omits `road_type`,
`speed_limit`, `min_speed_limit`, lane boundaries, lane restrictions,
signal phases, stop-line roles, merge/conflict/oncoming-lane keys and
fixed obstacles. `get_traffic_lights` returns `{}` on real data.
Calibration/replay also pass no zones, pedestrians, weather,
`ego_intent` or `extras`.

| Status | Rules | Reason |
|---|---|---|
| Active on N-1 | R2.1, R2.3, R2.5, R3.1-R3.4, R4.1-R4.5, R9.3*, R9.5, R12.1-R12.4, R13.1-R13.4 | lanes/widths/directions, tracked agents, mapped intersections/crossings/sidewalks |
| Permanently silent | R1.1-R1.5, R2.2, R2.4, R5.1-R5.5, R6.1-R6.5, R7.1-R7.5, R8.1-R8.4, R9.1, R9.2, R9.4, R10.1-R10.4, R11.1-R11.4, R14.1-R14.4, R15.1-R15.3 | no posted limits/`road_type`, lights `{}`, no lane boundary/restriction, no intent/maneuver facts, no pedestrians/zones/workers, no weather, no sightline/no-passing/merge/conflict/platoon/fixed-obstacle inputs |
| Context-gated | R6.4, R8.4, R9.4, R10.2, R11.1-R11.2, R15.1, R15.3, R15.4 | only fire when the caller supplies `extras`/`ego_intent` (CAL/CARLA do not) |

\*R9.3 only where the map expansion marks a `BIKE` lane. Synthetic
placeholder scenes supply urban/13.4 limits, a red light and an
obstacle, so speed/signal rules fire there; CARLA supplies lights,
lanes and an urban route, so R5.x is active while posted-limit rules
remain silent (no `speed_limit`/`road_type` facts unless supplied).

## Known gaps (not coverage debt)

- `evasive_path` has no generator (corrector holds instead) — P-6
  convergence guards shipped; a full generator remains future work
  (`evasive_path`/`hazard_distance` stay manual-extras, tested).
- Parked-vs-live distinction — answered without box classes (S10:
  tracked-series variance explains ~60% of collision hits on both
  GT and pred sides).
- Real-scene perf headroom — tile caps shipped (S10, real-scene
  checks ~100 ms); corrector latency under heavy agent load stays
  open (multi-shot deferred with reasons, S7/S8).
- Horizon-joint QP solving — P-23 is FROZEN (S30): increments 1-3 plus
  the conjunction diagnostic show the 0.375 ceiling is a maneuver
  boundary (hold-back forces reverse -> wrong_way), not an emission
  bug; no further bound family is planned.

## S35 damping + multimodal (2026-11-11)

- Damping: default-on/disable parity, triangle oscillation termination,
  no-op guard, monotone acceleration cap, and `real_checks`
  accounting (`tests/test_corrector.py`). Calibration is CPU-only from
  `experiments/trajs.json` + `warm_contexts_s34.json`.
- Planner: multimodal `_postprocess` shapes/order/argmax contract,
  fail-loud missing keys, placeholder K=6 determinism
  (`tests/test_sparse_drive.py`).
- Selector: native-safe short-circuit, native mode hop, gate-blocked
  repair, `max_repair_modes` cap, diversity and trace/provenance
  (`tests/test_mode_selector.py`).
- Pipeline: K=6 placeholder selection + invalid `top_k` guard
  (`tests/test_pipeline.py`). K=6/K=18 measured null:
  `experiments/multimodal_shielding_s35.md`.

## S36 cache, Frenet, windows (2026-11-11)

- Fact cache: 40-context fact-text/verdict/constraint parity and
  in-place invalidation (`test_fact_cache_parity_and_invalidation`).
- Lane abort: origin-corridor emission with the guarded flag
  (`test_constraint_lane_change_abort`) and tail pull-back
  (`test_lane_change_abort_strategy`).
- Frenet: `(s,d)` round-trip and reference-lane selection
  (`test_lane_index_frenet_round_trip`).
- Windows: anchor selection at stride 4 and placeholder window APIs
  (`test_window_anchor_selection_and_placeholder`); cluster CIs and
  paired diff (`test_cluster_bootstrap_ci`).
- CI-fast: 161 passed (the 181 total minus GPU/pipeline/torch
  suites). Measured ledgers: `fact_cache_s36.md`,
  `lane_change_abort_s36.md`, `frenet_repair_s36.md`,
  `windowed_eval_s36.md`.
