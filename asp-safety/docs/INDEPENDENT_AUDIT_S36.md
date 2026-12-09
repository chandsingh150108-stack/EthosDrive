# Independent Zero-Trust Audit — ASP Safety Layer (S36+)

**Audit date:** 2026-11-12  
**Scope:** `asp-safety/` (rules, `src/`, `tests/`, `experiments/`, frozen JSON artifacts, docs, paper) and the modified `asp-safety/SparseDrive` submodule. Paths below are relative to `asp-safety/` unless explicitly prefixed.  
**Method:** read-only inspection; CPU-only diagnostic probes against frozen contexts; `pytest`; no source, test, or frozen artifact was modified. The only new file is this report.  
**Environment used for verification:** Python 3.14.0, `clingo 5.8.2`, `numpy 2.4.6`; no `torch`, no `nuscenes` devkit installed in this shell. The declared pins are `clingo==5.7.1`, `numpy==1.26.4` (`pyproject.toml`), and CI uses Python 3.10. Model inference and live nuScenes extraction were therefore **not** re-run; the audit used the frozen `pred_traj`/`gt_traj`/agents/maps and the upstream SparseDrive converter as ground truth.

---

## 0. Executive Verdict

### 0.1 What is genuinely strong

- The symbolic catalog is real and unusually well instrumented: 15 rule files, integer-centimeter facts, exhaustive firing/quiet tests, anti-vacuity checks, explicit divergence ledger, and a solver-timeout fail-safe (`solver_timeout` becomes unsafe).
- The checker has genuine engineering work: demand-gated fact emission, agent culling, one-shot fact batching, content-keyed map/agent caches, S32 context subsetting, and a vectorized LaneIndex with an exact loop oracle.
- The test suite is real and fast: **181 tests collected and 181 passed** in this audit (161 in the CI-fast subset, 18.36 s; 20 additional local tests). The tests cover rule firing, constraints, corrector contracts, QP projections, evaluation statistics, and window APIs.
- The project culture is unusually honest about measured nulls: fact cache, lane-change abort, multimodal K=6/K=18, extrapolation, and neural CARLA OOD are all reported as nulls rather than hidden.
- `CorrectorQP` re-validates symbolically by default, and the A4 no-revalidation ablation is correctly used to show that local projection alone is unsafe.

### 0.2 Where the evidence overstates the system

The blunt verdict: **the catalog is substantially real; the continuous optimizer is not a QP; the production heuristic corrector violates the T=0 anchor; and the open-loop evaluation compares a lidar-frame plan against ego-frame maps, agents, and GT.** These are not cosmetic. They invalidate the headline L2, the warm fix rates, the S36 window rate, and much of the "Warm 1/4/5 geometric boundary" narrative. The CARLA matrix is real but uses the analytic lane plan, not the neural planner, and the checker cannot see static obstacles.

| Headline claim | Ground truth in code/artifacts | Verdict |
|---|---|---|
| "63-rule catalog" (`README.md`, `paper/report.tex:21`, `rules/basic.lp:1`) | **67 distinct rule IDs**, 68 `violation` heads, 3 `hazard`, 1 `warning`; the paper's own family table sums to **67**, and its priority counts (32+20+9+6) sum to **67** | Overstated/incorrect count |
| "73/73 firing heads pinned" (`paper/report.tex:144-146`; `tests/test_t2_coverage.py:958-983`) | The registry regex counts **73**, but one counted "finding" is the literal string `ego` matched inside `any_violation(ego)` (`rules/predictive_safety.lp:46-49`); the real set is 72 heads (68 violation + 3 hazard + 1 warning), with `emergency_brake` excluded as an `insufficient` payload | Registry is unsound; 73 is a false positive |
| "ASP-constrained Quadratic-Program corrector" (`paper/report.tex:24-26, 298-309`) | `ConstraintOptimizer` is proximal gradient descent + alternating projections; no Hessian, no objective matrix, no kinematic state, no coupled dynamics; the "joint" loop is a projection alternation (`src/constraint_optimizer.py:53-160, 343-489`) | QP only in name |
| "0.50 fix rate warm calibration" (`paper/report.tex:31-32, 396-398`) | `calibration_s34.json` has 2 already-safe scenes (4,9) and 5 final-safe scenes; **new repairs = 3/8 unsafe = 0.375**, not 0.50. The summary divides by all 10 scenes (`experiments/run_calibration.py:519-520`) | Denominator is wrong; inflated |
| "0.60 tracked-replay fix rate" | All 10 replay scenes are initially unsafe, so 0.60 is a true final-safe rate; however, in the frozen warm contexts, **4 of the 6 fixes (scenes 2,3,7,9) only work by moving T=0**; restoring the anchored pose makes them unsafe. Warm0 is also T=0 dependent | Rate is not anchor-feasible |
| "0.838/0.850 80-window fix rate" (`paper/report.tex:50-54, 567-581`) | **42/80 windows have 0 tracked agents**; all 42 are "fixed" (14 already safe + 28 lane/wrong-way only). Agent-bearing windows: heuristic **25/38=0.658**, QP **26/38=0.684**. The 0.85 is final-safe/all windows, not repair-of-unsafe | Severely inflated |
| "Warm L2 11.54 → 10.18 m" (`paper/report.tex:27-29, 360-374`) | SparseDrive is trained with future trajectories transformed **ego→lidar** (`SparseDrive/tools/data_converter/nuscenes_converter.py:378-385`); the stored model plans move almost perpendicular to GT (e.g. warm0 pred end `[-0.27, 7.33]` vs GT end `[8.14, 1.73]`). LIDAR_TOP yaw is ~-89.9° with translation ~[0.94,0,1.84]. A lidar→ego transform reduces per-scene 4-point L2 from 6.16→1.43 m (scene 0), 15.63→8.86 (scene 5), 17.69→9.42 (scene 7) | L2 is measuring a frame error; absolute L2 invalid |
| "every emittable rule also produces a bound" (`paper/report.tex:94-97`) | 12 hard rule IDs (13 if R11.4's lane-shift variant is counted separately) have no same-rule constraint; 18 rule IDs if advisory/internal IDs are included. Lane corridors are emitted only for exactly axis-aligned lanes; **0/32,765 real-map segments in the 80 windows are float-axis-aligned; only 1,387 (4.2%) round to axis-aligned at cm** | Coverage claim is false in practice |
| "QP 0/15 collisions in CARLA" (`paper/report.tex:653-666`) | True for the **lane-plan** matrix (`carla_metrics_multiseed.json`: all 45 runs `plan_engine=lane`); the neural pilot hit a static pole at 19.0 s; static props are not in `build_map_context`, so the shield cannot see them | Evidence is lane-plan, not neural; static-blind |
| "Frenet raises warm fixed rate to 0.700" | The warm0 gain is partly a T=0 teleport; warm7 only survives because Frenet is capped at 4 iterations and falls back to Cartesian; unbounded Frenet fails warm7. `lane_change_abort` emits no corridor at all on warm4 because its origin lane is not axis-aligned | Gain is fragile/partly invalid |

---

## 1. Layer-by-Layer Ground Truth

### 1.1 Layer 1 — ASP rule catalog (`rules/*.lp`)

**Actual cardinality.**

| Metric | Count | Evidence |
|---|---|---|
| Distinct rule IDs (`R*.*`) | **67** | `rg`/regex over all 15 family files; IDs R1.1–R1.5, R2.1–R2.5, R3.1–R3.4, R4.1–R4.5, R5.1–R5.5, R6.1–R6.5, R7.1–R7.5, R8.1–R8.4, R9.1–R9.5, R10.1–R10.4, R11.1–R11.4, R12.1–R12.4, R13.1–R13.4, R14.1–R14.4, R15.1–R15.4 |
| `violation` heads | **68** | e.g. R2.2 has two heads, R7.1 has three, R9.4 has two |
| `hazard` heads | 3 | `cut_in`, `rear_end_risk`, `sideswipe_risk` |
| `warning` heads | 1 | `lane_departure` |
| `insufficient` payload | 1 | `emergency_brake` |
| Constraint heads | **8** | `constraint_v_max`, `constraint_v_min`, `constraint_a_max`, `constraint_x_bounds`, `constraint_y_bounds`, `constraint_x_bounds_range`, `constraint_y_bounds_range`, `constraint_lane_center` |

The paper's Table 1 (`paper/report.tex:231-256`) lists family ranges that sum to **67**, while the "Total" row says **63**; the priority distribution "32 Critical, 20 High, 9 Medium, 6 Low" sums to **67**. The 63 figure is repeated in `README.md` and `rules/basic.lp:1`, but not supported by the rule IDs.

The audited filenames are `speed_regulation.lp`, `lane_discipline.lp`, `following_behavior.lp`, `collision_avoidance.lp`, `traffic_control.lp`, `right_of_way.lp`, `turning_rules.lp`, `overtaking.lp`, `vru_safety.lp`, `intersection_behavior.lp`, `emergency.lp`, `comfort_quality.lp`, `predictive_safety.lp`, `environmental.lp`, `complex_interactions.lp`, plus `helpers.lp`/`basic.lp`. The names `speed_limits.lp`, `pedestrian_safety.lp`, and `vehicle_dynamics.lp` used in the audit brief do not exist in the repository; the corresponding content lives in the files above.

**Integer arithmetic.** The catalog is genuinely integer and mostly careful about scaling:

- Positions are `cm` (`SCALE_FACTOR=100`, `src/checker.py:25`).
- `speed2/3` is squared `cm/step` (`rules/helpers.lp:35-42`), limits are linear and squared at comparison time (`rules/speed_regulation.lp:8-17`).
- Sign-split absolute forms are used in R3.4/R15.4 to avoid squaring overflow (`rules/following_behavior.lp:29-50`, `rules/complex_interactions.lp:43-73`).
- R4.1/R8.4 use decimeter units to avoid 32-bit products (`rules/collision_avoidance.lp:1-20`, `rules/overtaking.lp:32-44`).

**But the "Clingo uses 32-bit integers" premise is wrong** (`rules/helpers.lp:3-4`): clingo uses 64-bit signed integers. The guards are therefore over-conservative in some places; conversely, claims that every product stays below 2e9 are not enforced (R15.4 multiplies a squared-speed difference by 100; R3.1 has `4*S2` which can exceed 2^31 for large squared speeds). No test asserts the 2e9 invariant.

**Functional constraint coverage is the real weakness.** The catalog has eight constraint heads, but only a subset of rules emit them; more importantly, lane corridor emission is gated on exact axis alignment:

```prolog
constraint_y_bounds(ego, T, Y1-W/2, Y1+W/2) :-
    in_lane(ego, T, L), lane(L, X1, Y1, X2, Y2), Y1 == Y2, ...
```
(`rules/lane_discipline.lp:59-78`; vertical variant at 68-76.)

Real nuScenes lane centerlines are discretized arclines; after the ego-frame transform they are essentially never exactly `Y1==Y2` or `X1==X2`. The audit measured **0 float-axis-aligned segments out of 32,765** in the 80 frozen windows, and only **1,387 (4.2%)** segments round to axis-aligned at centimeter resolution. Consequently the "lane corridor" constraint is vacuous or accidental on real maps; the QP gets almost no lane guidance. This is admitted indirectly in `docs/implementation_plan_p23.md:239-242` ("lane_discipline.lp only emits corridors for axis-aligned lanes and the mini-map lanes are curved arclines"), but the consequence is not carried into the paper's "constraint emission" claim.

**Rules with no same-rule constraint.** The `.lp` exemption comments enumerate:

- R2.3 wrong_way, R2.4 restricted_lane, R2.5 lane_departure (`rules/lane_discipline.lp:126-130`)
- R7.3 U-turn, R7.4 late signal, R7.5 turn radius (`rules/turning_rules.lp:72-76`)
- R9.3 bike lane, R9.5 sidewalk (`rules/vru_safety.lp:77-80`)
- R11.2 unsafe evasion, R11.3 fixed obstacle, R11.4 construction lane-shift (`rules/emergency.lp:72-77`)
- R12.2 lateral accel/jerk, R12.3 discontinuous path, R12.4 comfort score (`rules/comfort_quality.lp:85-88`)
- R13.2 TTC, R13.3 threat, R13.4 aggregation (`rules/predictive_safety.lp:67-71`)
- R14.4 weather parameter layer (`rules/environmental.lp:65-67`)

Of these, **12 are hard violation rule IDs** (13 if R11.4's lane-shift variant is counted separately); the rest are advisory/internal/parameter IDs. The paper's "14 rules" (`paper/report.tex:286-290`; `docs/rule_divergences.md:66`) cannot be reproduced from the enumeration: the count is 12 hard IDs, or 18 total IDs. `tests/test_constraint_emission.py:337-356` only checks that the phrase "documented exemption" appears in seven files; it does not enumerate or test per-rule coverage.

### 1.2 Layer 2 — Checker and LaneIndex

**Checker strengths.**

- One-shot fact batching (`_FactBatcher`, `src/checker.py:33-58`), one solve per check, `#show`-only scan (`src/checker.py:684-718`), and a timeout sentinel that flips the verdict unsafe (`src/checker.py:700-712`).
- Context-gated subsetting (`_context_exclusions`, `src/checker.py:218-250`) is sound for the families it drops, with the documented caveat that `extras` disables subsetting.
- D7 content caches for map/agent-lane facts (`src/checker.py:986-1012`) and the S36 invariant/ego-delta split (`src/checker.py:449-659`).
- Lane membership is exact point-to-segment distance, not the axis-aligned ASP fallback (`src/lane_index.py:206-249`), and the vectorized path is parity-tested against the loop oracle (`tests/test_lane_index.py:75-92`).

**Checker bugs and gaps.**

1. **Empty trajectory is accepted as safe.** `_validate_trajectory` checks only `ndim`, `shape[1]`, and `shape[0] > 6` (`src/checker.py:440-447`). `check(np.zeros((0,2)))` returns `(True, [])`; a caller that loses all waypoints gets a fail-open verdict. This violates the safety premise of the shield.
2. **T=0 dynamics are unchecked.** `velocity/3` requires `T > 0` (`rules/helpers.lp:30-33`), so `speed2`, R1 speed rules, R3 following rules, and R4.4 rear-end risk cannot fire at T=0. `heading/4` is forward-difference and undefined at T=5. The first/last grid points are therefore weakly checked; T=0 is the anchored current pose, which is exactly where a red-light/speed/queue violation matters.
3. **T=0 is not actually a hard boundary for the heuristic corrector.** See finding C2: `_correct_collision` and `_correct_lane_keeping` can move the first waypoint.
4. **`following_gap/4` has no follower direction.** `_add_proximity_to` emits `following_gap(vehicle_i, ego, t, d)` for every agent (`src/checker.py:1484-1485`) using the same Euclidean distance as `gap_dist`. R4.4 then treats any close vehicle at all as a follower endangering ego (`rules/collision_avoidance.lp:110-122`). A lead vehicle can therefore raise `rear_end_risk` and `constraint_a_max` on ego. This is a semantic bug, not just conservatism.
5. **`_add_proximity_to` uses central-difference velocities while ASP `velocity/3` uses backward differences** (`src/checker.py:1452-1462`; `rules/helpers.lp:30-33`). Closing-rate facts and acceleration facts use different discretizations of the same motion. No test pins parity.
6. **`_add_ego_derived_facts_to` uses a central-difference ego heading for `oncoming` classification** (`src/checker.py:1622-1663`). At a turn/intersection, a lead or crossing agent can be misclassified as oncoming; R6.3/R7.2 then fire or stay silent incorrectly.
7. **Map subsetting can silently omit families.** `_build_blob` skips a missing include (`src/checker.py:203-210`); a renamed/missing `.lp` family would not raise. No test asserts all 15 includes exist.
8. **`comm_link_active` is emitted only at T=0** (`src/checker.py:1405-1408`), while R15.2 tests it at every T (`rules/complex_interactions.lp:25-32`); with a platoon, T>0 falls into the "comm lost" standard-gap branch. This is dormant in the current real-data protocols (no platoon intent) but wrong.
9. **`_add_traffic_lights_to` can duplicate `light_state` facts** when both `time` and `times` are supplied (`src/checker.py:1180-1189`); harmless to sets, but avoidable.
10. **`_add_ego_intent_to` emits `planned_maneuver` at one time only** (`src/checker.py:1359-1361`); rules that ask for `planned_maneuver(ego, Type, T)` at other T stay silent. Intent modeling is therefore a single-timestep gate, not a maneuver interval.

**LaneIndex issues.**

- `nearest_centerline_point` documents a **tangent** but computes `tx = dx / seg_len2`, i.e. `|t| = 1/seg_len`, not unit length (`src/lane_index.py:260-299`). The lane-change-abort strategy uses this tuple as a unit tangent (`src/corrector.py:1697-1711`). On the synthetic 80 m lane in `tests/test_corrector.py:952-968`, the abort moves the tail by **0.00047 m instead of ~3 m**; the test only asserts `abs(y)` decreased, so it passes. This single bug explains much of the S36 lane-change-abort null.
- `_build_polylines` concatenates segment end points with only a 1e-3 gap check and no orientation/continuity validation (`src/lane_index.py:99-123`); unordered or reversed lane segments become a zig-zag "polyline" and are treated as a valid Frenet reference.
- `cartesian_to_frenet` picks the nearest segment globally and does not enforce monotone `s` or continuity across a vertex/self-intersection (`src/lane_index.py:140-175`). At an intersection, a point can project to a different segment than its neighbors, flipping the sign of `d`.
- `frenet_to_cartesian` clips `s` to `[0,total]` (`src/lane_index.py:190-204`). If a tail point is behind the polyline start or beyond its end, it collapses onto the endpoint; a whole tail can be squeezed into a short connector stub.
- `reference_polyline` selects the nearest lane at `trajectory[0]` only (`src/lane_index.py:129-138`; `src/corrector.py:1608-1625`). There is no successor stitching and no check that the origin lane is the ego's through-lane. At a junction, the nearest centerline is often a **lane connector stub** (warm4: a 4.3 m polyline while the plan extends to s=3.4 and d=4.46; see §4).
- `in_lane_facts`/`_add_lane_membership_loop` are exact and parity-tested; no issue there.

### 1.3 Layer 3 — Corrector, constraint optimizer, mode selector

**Heuristic corrector: a real fixpoint, but with a broken anchor contract.**

`TrajectoryCorrector.correct` (`src/corrector.py:885-1261`) is a genuine per-timestep fixpoint with a dispatch table, dirty-tail guard, group caps, period-1/2/3 stagnation, S35 damping, and a final re-check. Its T=0 behavior is not consistent with the rest of the system:

- `ConstraintOptimizer.solve` explicitly pins `work[0] = orig[0]` (`src/constraint_optimizer.py:145`).
- `docs/conventions.md:9-20` and the pipeline's `T=0 anchor` story say the current pose is never moved.
- But `_correct_collision` shifts `trajectory[t:,1]` (`src/corrector.py:1597-1606`); at `t=0` this moves the anchor.
- `_correct_lane_keeping` sets `trajectory[0,1] = lane_center` at `t=0` (`src/corrector.py:1736-1741`).
- `_joint_damping_step` shifts all points including T=0 when `t==0` (`src/corrector.py:873-879`).
- `_apply_grouped` applies the first violation at t=0 with no anchor guard (`src/corrector.py:1382-1422`).

**A concrete proof.** Warm0: the corrector returns `fixed[0] = [0.0056, -0.5523]` while the original `pred[0] = [0,0]`. The reported fixed trajectory is "safe" only in that moved-anchor form; restoring `fixed[0]` to `pred[0]` makes it unsafe again with `collision_avoidance`, `uncontrolled_priority`, `wrong_way`. The same post-hoc re-anchoring test fails for warm2 (shift `[0,2.0]`, residual `longitudinal_clearance`), warm3 (`[0,4.0]`, `longitudinal_clearance`), warm7 (`[-0.045,1.36]`, `lane_departure`/`longitudinal_clearance`), and warm9 (`[0,2.0]`, `excess_decel`). Warm6 and warm8 have zero T0 shift and remain safe. This is a **false-fix class**: the heuristic can "repair" a plan by teleporting the vehicle's current pose, which no real controller can execute.

Warm1 is the gate case (it cannot move T0 because the gate fires first), warm4/5 fail, and warm0/2/3/7/9 are the T=0-dependent "fixes". In the frozen warm contexts, the only anchor-valid heuristic fixes are warm6 and warm8.

**`CorrectorQP` is a wrapper around the same heuristic when it fails, and that fallback is not labeled in the headline QP rates.** `CorrectorQP.correct` uses the optimizer for up to 3 rounds, then delegates to `TrajectoryCorrector` when `heuristic_fallback=True` (`src/corrector.py:2154-2182`). With `heuristic_fallback=False, on_failure='raise'` on the 10 warm contexts, the pure optimizer fixes only warm2 and warm3; warm0/4/5/6/7/8/9 raise `projection_cycle` (or `optimal` but still unsafe) and warm1 is gate-blocked. The 0.5/0.6 "QP parity" is therefore mostly heuristic-fallback parity, including the T=0 teleports.

**`ConstraintOptimizer` is not a QP.**

- Objective/update: `work += lr * (orig - work)` is a proximal gradient step toward the original, not a quadratic program with decision variables, dynamics, and a Hessian (`src/constraint_optimizer.py:114-120`).
- "Joint" iteration: `_clip_boxes` → `_project_moving_boxes` → `_project_ranges` → `_project_speeds` → `_clamp_accel` is Gauss–Seidel alternating projection onto separate sets, not a coupled solve (`src/constraint_optimizer.py:127-144`).
- State: only positions `(T,2)`; no heading, yaw rate, curvature, velocity state, or bicycle model. Speed is the Euclidean segment norm; acceleration is the norm of the second difference; there is no jerk term and no lateral-dynamics term.
- Lane guidance: a weak `lane_pull=0.05` spring (`src/constraint_optimizer.py:30, 118-120`) plus `constraint_lane_center` atoms. On real maps those atoms are almost absent because of the axis-alignment gate.
- Moving obstacles: `_project_moving_boxes` applies a **constant lateral offset** over a run of linearly moving y-bounds (`src/constraint_optimizer.py:381-413`); it does not solve a time-varying corridor, and it only handles y-bound runs of length ≥3 with exact linear centers. x-bound moving threats are not coupled.
- Range corridors: `_project_ranges` applies one constant offset across the window if feasible, otherwise clamps each point independently (`src/constraint_optimizer.py:415-470`). This is a heuristic, not a projection onto a coupled corridor.
- Acceleration clamp: a single forward pass (`src/constraint_optimizer.py:472-489`), which can be undone by the next box clip; the inner alternation is capped at 5.
- Status: `optimal` means the optimizer's own collapsed intervals hold, not a KKT/dual certificate.

**Numerical and feasibility bugs in the optimizer.**

- **Zero division in `_project_speeds`.** If a timestep has `v_max=0` (red light, crosswalk hold, priority hold, etc.) and a positive `v_min` (R1.4 highway minimum), a nonzero incoming segment is capped to zero and then the v_min branch divides by zero. Reproduced with a highway lane + red light: `ZeroDivisionError` at `src/constraint_optimizer.py:379`. The corrector's public path does not catch this; `replay_eval`/`windowed_eval` only catch `RuntimeError`, so a run can abort.
- **Disjoint bounds collapse to a point and are reported `optimal`.** `_index_box` intersects same-t bounds; if the intersection is empty it stores the midpoint (`src/constraint_optimizer.py:186-196`); `_index_range` does the same (`:265-273`). `_jointly_feasible` then tests against the collapsed interval, so it returns true at a point that satisfies neither original constraint. `tests/test_qp_feasibility.py:323-340` **blesses this as `status="optimal"` at the 4.5 m midpoint of forbidden [0,4] and [5,7]**. Symbolic re-validation usually catches the resulting plan, but the status is false, and the A4/no-revalidation path can return it.
- **Constraint accumulation is not monotone.** `CorrectorQP._merge_constraints` unions old and new bounds (`src/corrector.py:2107-2113, 2287-2301`). The bounds are state-dependent: R4.1/R4.5/R13.1 choose a side from `Y >= Y2` (or `X <= X2`), so when ego crosses the threat the new bound is on the opposite side. Unioning the old lower bound with the new upper bound can create an empty interval, which then collapses to a midpoint. The code comment "merging is sound: it only ever tightens" is not true for side-gated constraints.
- **`_project_moving_boxes` can move t=0**, although `solve` resets `work[0]` after the inner loop (`src/constraint_optimizer.py:145, 381-413`). It is not the main T0 bug (the heuristic is), but it means the optimizer's T0 pin is not structurally enforced by every projection.
- **`_jointly_feasible` skips `v_min` for zero segments** (`src/constraint_optimizer.py:329-333`) and does not detect `v_max < v_min` conflicts. A red-light hold plus a highway minimum is feasible by fiat (stop), but the projection code can crash; see above.

**`CorrectorQP` and Frenet.**

- `CorrectorQP.__init__` forces `frenet_repair_enabled = ... and revalidate` (`src/corrector.py:1984-1988`). The A4 no-revalidation artifact therefore has Frenet **off**, so its "A4 false-fix 1.00" is not a statement about the S36 production path.
- `_frenet_project_candidate` projects solved points `1:` onto the origin-lane polyline, with a damping factor (`src/corrector.py:2012-2036`); it inherits the single-nearest-lane/reference problem and has no lane-change exception.
- The heuristic Frenet budget is 4 iterations (`src/correction_strategies.py:189`, `configs/correction_strategies.yaml:74`); after that `_frenet_disabled=True` (`src/corrector.py:1079-1083`). This is a damage-control cap, not a principled projection.

**Mode selector.**

`MultimodalShield` stages are reasonable but under-powered for the claim:

- Stage 1 checks mode 0 first, then the rest by score; if none safe, it gates them (`src/mode_selector.py:157-190`).
- Stage 2 repairs only `max_repair_modes` (default 2) gate-feasible candidates (`src/mode_selector.py:192-204`).
- The K=6 modes all come from the selected command head; the K=18 diagnostic spans three commands but still uses the same frame/context and only 2 repair attempts per command.
- The reviewed artifacts show every scene selected mode 0; no mode was native-safe and no repair hop occurred (`experiments/multimodal_shielding_s35.md`). This is a valid null **for the tested modes**, not proof that a safe alternative does not exist, especially under the frame/agent defects.

### 1.4 Layer 4 — Neural planner, data loader, pipeline

**The central defect: the planner's native output is lidar-frame, while all checker context is ego-frame.**

SparseDrive's upstream converter constructs the planning target by taking global future ego poses, converting them to the ego vehicle frame, and then applying the inverse lidar calibration (`SparseDrive/tools/data_converter/nuscenes_converter.py:368-385`). The model is trained to emit that lidar-frame trajectory. The nuScenes LIDAR_TOP calibration is not identity: for the mini split, translation is about `[0.94, 0.0, 1.84]` and the quaternion yields yaw about **-89.9°** (we read the raw `calibrated_sensor.json`; the same rig values recur across scenes 0,5,6,7,8,9 and a slightly different x for 1-4).

The local stack never applies the inverse transform:

- `pipeline.run` resamples `original_trajectory[1::2][:3]` and checks it directly (`src/pipeline.py:165-178`).
- `replay_eval` does the same (`experiments/replay_eval.py:313-339`).
- `run_calibration` does the same (`experiments/run_calibration.py:348-359`).
- GT and agents are built in the ego frame: `get_trajectory` uses the ego pose (`src/data_loader.py:770-804`), tracked agents use global annotations transformed by `inv(ego_pose)` (`src/data_loader.py:806-890`), and the map is transformed to ego frame (`src/data_loader.py:1176-1239`).
- Detection boxes/velocities from `final_planning` are also lidar-frame in the model output; `_detections_to_trajectories` does not transform them (`src/pipeline.py:301-347`).

The CARLA bridge discovered this empirically and swaps plan columns (`experiments/carla_bridge.py:495-504`; `docs/carla_harness.md:109-114`), but the swap is an ad-hoc reflection, not the lidar→ego calibration rotation+translation; the open-loop pipeline does no swap at all.

**Numerical proof from frozen trajectories.** Using the per-scene LIDAR_TOP calibration and the 4-point warm contexts (GT interpolated to 0.5..3.0 s), the audit computed:

| scene | raw L2 (4-pt) | lidar→ego L2 | pred end (lidar) | GT end (ego) |
|---|---:|---:|---|---|
| 0 | 6.16 | **1.43** | (-0.27, 7.33) | (8.14, 1.73) |
| 1 | 4.80 | **1.43** | (2.80, 8.08) | (6.33, -0.05) |
| 2 | 2.13 | 3.07 | (2.48, 4.17) | (0.00, 0.00) |
| 3 | 8.08 | **5.41** | (1.90, 4.72) | (13.16, 0.17) |
| 4 | 2.05 | 2.98 | (2.75, 3.79) | (0.00, 0.00) |
| 5 | 15.63 | **8.86** | (1.46, 11.72) | (24.02, 0.02) |
| 6 | 6.87 | **2.48** | (4.83, 9.97) | (10.34, -0.31) |
| 7 | 17.69 | **9.42** | (2.08, 13.09) | (27.27, -0.06) |
| 8 | 9.80 | **5.63** | (1.10, 7.13) | (15.82, 0.20) |
| 9 | 2.53 | 3.19 | (4.25, 4.42) | (0.77, -0.05) |

For scenes with real forward motion, the transform reduces L2 by 50-75%; for the nearly stationary GT scenes (2,4,9), raw L2 is already small and the moving prediction remains the dominant error. The reported 10.18 m native-grid L2 is therefore not a planner-quality metric; it is dominated by a ~90° frame rotation. The cold-vs-warm direction may survive because both arms share the defect, but the absolute values and any comparison to published planners are invalid.

This also explains many "violations" in warm data: a forward plan expressed in lidar coordinates appears as a near-perpendicular lane crossing in ego coordinates, firing `lane_keeping`, `wrong_way`, `sidewalk`, and spurious `cut_in`/collision findings. Warm1's "off-road start", warm5's lateral departure, and warm2/3/7/9's T=0 corrections are all sensitive to this.

**Navigation command default is a right-turn head.** `nav_cmd` defaults to `[1,0,0]` (`src/neural_planner.py:429-435`), and the converter layout is `[1,0,0]=Right`, `[0,1,0]=Left`, `[0,0,1]=Straight` (`SparseDrive/tools/data_converter/nuscenes_converter.py:386-397`; `docs/cmd_sweep_warm_results.md`). The open-loop harnesses never pass a command: `replay_eval` calls `predict_frame(...)` without `nav_cmd` (`experiments/replay_eval.py:263-280`), and `run_calibration` does the same (`experiments/run_calibration.py` warm path). Every headline warm prediction is therefore conditioned on a right turn, including straight and left-turn scenes. The warm command sweep reports straight-head L2 9.80 vs default 10.18, and straight removes 4.8 m of CARLA lateral drift (`experiments/carla_ood_s34.md`). The paper discloses that commands are "defaulted" but not that the default is Right and that the correct command is known to be better for straight scenes.

**Other neural/data issues.**

- `_load_model` uses `load_state_dict(..., strict=False)` (`src/neural_planner.py:143-150`). A key mismatch leaves randomly initialized/zero parameters in place and silently degrades inference; there is no missing/unexpected-key assertion or checkpoint hash.
- `estimate_ego_status` is correct for the upstream 18-dim layout (`import` path: status[6]=vx, status[7]=vy; `src/data_loader.py:115-141`), but the `neural_planner` docstring describes `[vx, vy, ...]` (`src/neural_planner.py:199-204`), which is stale. The warm path uses this state, cold path zeros; fine.
- `_build_projection_mat` is K @ extrinsics[:3] (`src/neural_planner.py:474-514`); the data loader emits `cam_T_lidar` (`src/data_loader.py:743-744`), which is the right convention, but the loader docstring says "camera-to-vehicle" (`src/data_loader.py:340`). A caller following the doc will build a wrong projection.
- `_load_nuscenes_map_data` truncates lane tokens to the first 32 in devkit record order, **not nearest-first** (`src/data_loader.py:27-32, 1062-1064`). **50/80 windows hit exactly 32 lanes**, and all 10 warm contexts hit 32 (or fewer). The ego's own lane can be omitted; the LaneIndex then finds a 4 m-off centerline and the early gate declares "off-road". Crossings are nearest-first (`_nearest`, `:1119-1132`); lanes are not.
- `_load_nuscenes_map_data` emits lanes, widths, directions, intersections, crosswalks, sidewalks; it does **not** emit `fixed_obstacles`, `no_passing_zones`, `merge_lanes`, `conflict_points`, `oncoming_lanes`, `lane_boundary`, `lane_restriction`, `controls_approach`, or zone polygons (`src/data_loader.py:1155-1173`). R11.3 (fixed obstacle), R8.2 (no passing), R15.1 (conflict points), R15.3 (merge), R7.2 (oncoming lanes), R2.2 (solid boundary), R2.4 (restriction), R5.1 mapped approach, etc. are therefore permanently silent on real data. CARLA's `build_map_context` emits only the current lane centerline, no static props (`experiments/carla_context.py:273-356`).
- `get_tracked_agents`/`get_tracked_agents_window` require a track to span at least 3.0 s (`src/data_loader.py:612, 876`) and then interpolate with `np.interp`, which clamps outside the observed times. A cut-in agent that appears at t=1.0 or leaves at t=2.5 is dropped rather than retained with a validity mask. Agent selection is insertion order, capped at 20 (`:626-627`), not risk/distance order; in dense scenes the most imminent agent can be outside the cap.
- `get_trajectory` returns up to **6** points at 1 s (`src/data_loader.py:770-804`); `replay_eval`/`run_calibration` check the GT on all 6 but the pred on only 4 (`experiments/replay_eval.py:317-339`, `experiments/run_calibration.py:328-359`). GT-safe and pred-safe are therefore different-horizon quantities.
- The window API is otherwise coherent: `get_scene_windows` reserves 4 history + 6 future keyframes, and `get_window_context` returns 4-point GT/agents in the anchor ego frame (`src/data_loader.py:650-697`). The frame defect remains in `pred`/`gt`.

**Pipeline/horizon semantics.**

- Native 6 waypoints at 0.5 s are resampled to `T=0` + 1/2/3 s (`src/pipeline.py:165-178`). This indexing is correct for the 1 s damage model; the T=0 zero is the current pose.
- The 0.5 s intermediate waypoints (0.5, 1.5, 2.5 s) are **discarded** before the checker; there is no swept-volume or inter-step check. At 10-15 m/s an agent moves 5-7.5 m between checked states; a collision can occur and clear between two 1 s samples. The paper's "3 s horizon" is not a continuous 3 s safety claim.
- `velocity/3` is backward-difference and undefined at T=0; `heading/4` is forward-difference and undefined at T=5. This is a checker-layer horizon defect, not just a data issue.
- GT/pred horizon mismatch is a protocol defect: GT 0..5 s, pred 0..3 s in the 10-scene runs; the 80-window runs use 4-point GT, so they are at least horizon-matched.
- CARLA replans every 2 s but feeds `ego_status` derived over 2 s (`experiments/carla_bridge.py:470-475`); the model's temporal banks were trained at 0.5 s. The bridge documents the coarser cadence but not the mismatch between `ego_status` averaging and the queue's learned cadence.

### 1.5 Layer 5 — Experiments and frozen artifacts

**What the artifacts actually show.**

- `calibration_s34.json`: 10 scenes, pred safe 2/10 (scenes 4,9), final safe 5/10 (3,4,7,8,9). New repairs = 3/8 unsafe = **0.375**. The summary's `pred_fixed_rate=0.5` divides by 10 (`experiments/run_calibration.py:519-520`), not by unsafe scenes.
- `replay_s34.json`: pred safe 0/10, final safe 6/10 (2,3,6,7,8,9), so 0.60 is a true final-safe rate for 10 unsafe scenes; but 4 of those 6 fixes move T0 in the frozen warm contexts.
- `qp_*`: calibration QP final safe 5/10 (3,4,7,8,9), new repairs 3/8 = 0.375; the 4/9 "fixes" are already safe. Pure QP with fallback disabled is much weaker; see §3 Q1.
- `frenet_repair_s36.json`: heuristic fixed 11→12 of 20 contexts; the warm rate 0.7 is 7/10 (all warm contexts initially unsafe); frozen counts include already-safe contexts. `A4` is 8/8 returned, 0 safe, false-fix 1.00, but Frenet is forced off in that arm.
- `lane_change_abort_s36.json`: fixed 11→11; warm4 remains false; mean checks rise 12.1→15.2. The audit probe shows the abort shifts warm4 by ~1.0-1.7 m (not the intended 2.1 m) and the ASP abort corridor is not emitted on warm4 at all because its origin lane is not axis-aligned.
- `replay_warm_windowed_s36.json`: 80 windows; 67/80 final safe (heuristic), 68/80 (QP); but 42 windows have zero tracked agents and 14 windows were already safe. Agent-bearing 38 windows: 25 fixed (heuristic), 26 (QP); 13 unfixed, all agent-bearing. The 80-window "fix rate" is a final-safe/all-window rate, not repair-of-unsafe.
- `carla_metrics_multiseed.json`: all 45 runs use `plan_engine=lane`; collisions: off 6/15, heuristic 2/15, QP 0/15; route completion 60/20/33.3%; safe hazard hold 0/66.7/66.7%; wall caps 21/45. This is a lane-plan, kinematic-actor, hold-heavy matrix, not a neural-planner benchmark. The neural pilot in `runs_s34/S1_1_off_neural_straight_20261110_185042.json` collided with `static.pole` at 19.0 s and stalled at 25 s.
- `frenet_repair_s36.json` contains summary keys `frozen_fixed_unsafe_rate` and `warm_fixed_rate` that no committed experiment script emits (grep across `experiments/*.py`); the committed `_summary` emits only `fixed_cases`, `fixed_count`, `total_real_checks`, `mean_ms` (`experiments/frenet_repair_s36.py:112-120`). The artifact is not reproducible from the checked-in harness.
- The paper's bound-family table uses `qp_ablation.json` boxes=0.125, while the latest `qp_ablation_s34.json` / `qp_ablation_a4.json` / `qp_ablation_p23_final.json` all say boxes=0.0. The paper should cite the latest artifact or label the version.

**Artifact/provenance gaps.**

- The parent repo has a modified `SparseDrive` submodule (`git status`: `m asp-safety/SparseDrive`; local modifications in `attention.py` and `ops/__init__.py`). No parent-level patch/diff or submodule SHA is stamped in artifacts.
- Frozen JSONs do not carry git SHA, checkpoint hash, `clingo`/`numpy` versions, or a dataset hash. The current environment has `clingo 5.8.2` / `numpy 2.4.6` vs the declared `5.7.1` / `1.26.4`.
- `warm_windows_s36.json` has a `generated_at` and device but no model hash; it also has `inferred_traffic_lights: false` and stores `pred_agents` that the evaluator never reads.

### 1.6 Layer 6 — Tests and verification coverage

**What passes.** All 181 tests pass in this audit; the fast CI subset (161) passes in 18.36 s. `test_performance` passes, `test_qp_feasibility` passes, and all rule/constraint/mode/data-loader tests pass.

**What the tests do not guarantee.**

- No test exercises a real nuScenes map through the checker; `test_data_loader` uses placeholder maps unless a dataset path is present, and the real-data path is excluded from CI.
- No test exercises the real SparseDrive output frame; the postprocess golden test uses synthetic `[x,y]` plans (`tests/test_sparse_drive.py:84-122`), and the placeholder outputs are ego-style cruise. The CARLA axis swap is an experiment-side workaround, not a tested contract.
- No test asserts T=0 is unchanged by the heuristic; T=0 is only pinned in the optimizer tests and in `ConstraintOptimizer.solve`.
- `test_rule_registry` is unsound: the regex `(?:violation|hazard|warning)\(\s*([a-z][a-z_0-9]*)` matches the substring `violation(ego` inside `any_violation(ego)` and `future_violation(ego,...)`, adding the literal `ego` as a "finding"; it reports **73** (`tests/test_t2_coverage.py:958-983`; `rules/predictive_safety.lp:46-49`). It also only checks that a quoted string appears somewhere under `tests/`, not that a test actually fires the rule.
- `test_constraint_emission.test_constraint_coverage` only checks the eight constraint head names, not per-rule emission. `test_exemptions_documented` checks for the phrase "documented exemption" in seven files, not the enumerated rule list (`tests/test_constraint_emission.py:316-356`).
- `test_lane_change_abort_strategy` asserts only that `abs(corrected[2,1]) < abs(trajectory[2,1])` (`tests/test_corrector.py:945-968`); it passes with the 0.00047 m bug because the assertion is one-sided.
- `test_optimizer_disjoint_intersection_collapses` asserts `status == "optimal"` at a point outside both forbidden intervals (`tests/test_qp_feasibility.py:323-340`); the test enshrines false feasibility.
- No test covers `v_max=0` + `v_min>0`, empty trajectories, native 0.5 s inter-step collisions, GT/pred horizon mismatch, zero-agent windows, or the 32-lane cap.
- `test_all.py` swallows exceptions into PASS/FAIL strings and exits 0; `test_performance` is retried to mitigate load flake, which can mask a regression rather than remove it.

---

## 2. Finding Ledger

### CRITICAL

#### C1. The model plan is in the lidar frame; the checker context is in the ego frame
**Files:** `SparseDrive/tools/data_converter/nuscenes_converter.py:368-385`; `src/pipeline.py:165-178`; `experiments/replay_eval.py:313-339`; `experiments/run_calibration.py:348-359`; `src/data_loader.py:770-804, 806-890, 1176-1239`; `experiments/carla_bridge.py:495-504`; `docs/carla_harness.md:109-114`; `docs/sparsedrive_integration.md:80`; `docs/data_contracts.md:14`.

**Proof:** SparseDrive's training target is ego→lidar; LIDAR_TOP yaw ≈ -89.9°, translation ≈ [0.94,0,1.84]. The stored warm predictions move mostly along `+y` while GT moves along `+x` (e.g. warm0 `[-0.27,7.33]` vs `[8.14,1.73]`; warm5 `[1.46,11.72]` vs `[24.02,0.02]`). Applying the lidar→ego transform reduces 4-point L2 from 6.16→1.43 (scene 0), 15.63→8.86 (scene 5), 17.69→9.42 (scene 7). CARLA independently discovered the swap and patched only the bridge; the open-loop harnesses never did. The CARLA patch is `[:, ::-1]`, a reflection, not the calibration rotation+translation.

**Impact:** The reported L2 is not planner quality; checker violations are partly frame artifacts; warm1's "off-road start", warm5's lateral departure, and the warm2/3/7/9 corrections are all sensitive. Every open-loop verdict and the paper's absolute L2 claim must be recomputed after transforming the plan (and detections) into the ego frame, or by transforming all context into the lidar frame consistently.

#### C2. The heuristic corrector moves T=0; many "fixes" are pose teleports
**Files:** `src/corrector.py:1597-1606` (`_correct_collision` at t=0), `:1736-1741` (`_correct_lane_keeping` at t=0), `:873-879` (`_joint_damping_step`), `:1382-1422` (`_apply_grouped` with no anchor guard); `src/constraint_optimizer.py:145` (QP pins T0); `docs/conventions.md:9-20`.

**Proof:** Warm0 fixed T0 `[0.0056,-0.5523]` vs original `[0,0]`; restoring T0 makes it unsafe (`collision_avoidance`, `uncontrolled_priority`, `wrong_way`). The same re-anchoring test fails for warm2 (`[0,2.0]`, `longitudinal_clearance`), warm3 (`[0,4.0]`, `longitudinal_clearance`), warm7 (`[-0.045,1.36]`, `lane_departure`/`longitudinal_clearance`), warm9 (`[0,2.0]`, `excess_decel`). Only warm6 and warm8 survive unchanged T0. The heuristic's F-curve "fix" for warm0 is therefore a teleport; `CorrectorQP` also returns these via its heuristic fallback.

**Impact:** The 0.5/0.6 warm rates and S36 Warm0 gain are not executable by a real vehicle. The T=0 contract must be enforced in every heuristic step (skip/reject t=0 or re-anchor and re-check), and all rates must be recomputed. The QP-vs-heuristic comparison is currently unfair: QP pins T0, heuristic does not.

#### C3. Lane corridor constraints are effectively absent on real maps
**Files:** `rules/lane_discipline.lp:59-78`; `src/lane_index.py:129-138`; `src/checker.py:1765-1780`; `src/data_loader.py:27-32, 1062-1064, 1155-1173`; `docs/implementation_plan_p23.md:239-242`.

**Proof:** Constraint emission requires exact integer equality `Y1==Y2` or `X1==X2`. In the 80 frozen windows there are **0/32,765 float-axis-aligned lane segments** and only **1,387 (4.2%)** that round to axis-aligned at cm. The 50/80 windows that hit the 32-lane cap also risk omitting the ego's lane. Warm4 emits **no** lane bounds even with `lane_change_abort_enabled=True`; warm4's own reference lane is a 4.3 m connector stub and its tail has `d` up to 4.46 m. Warm1's nearest lane is 3.98 m from T0, width 3.5 (ratio 1.14), so the gate declares off-road; the ego's real lane may be beyond the cap.

**Impact:** The QP receives almost no lane guidance and cannot produce a smooth curved lane repair; the most common real-data violation (`lane_keeping`, 30/38 agent-bearing windows) has no usable bound. The S36 lane-change abort corridor is vacuous on real maps. The paper's "constraint emission" contribution is not supported for lane corridors.

#### C4. Warm fix rates are inflated by denominator, T=0 teleports, and already-safe scenes
**Files:** `experiments/run_calibration.py:519-520`; `experiments/replay_eval.py:480-481`; `experiments/windowed_eval_s36.py:85-103`; `experiments/frenet_repair_s36.py:112-120`; `src/corrector.py:1597-1606, 1736-1741`; artifact `calibration_s34.json`; warm contexts.

**Proof:** Calibration has 2 already-safe scenes; "0.50 fixed" is 5/10 final-safe, but new repairs are 3/8 unsafe = 0.375. Replay has 0 initially safe; 0.60 is a true final-safe rate, but 4 of its 6 fixes move T0. The 80-window 0.838/0.850 includes 14 already-safe windows and 42 zero-agent windows; agent-bearing repair is 25/38 = 0.658 (heuristic), 26/38 = 0.684 (QP). `frenet_repair_s36` counts safe contexts in `fixed_count` and contains rate keys not emitted by the committed script.

**Impact:** The headline "0.50 → 0.60 → 0.70 → 0.838/0.850" is not a monotone repair-rate story. The paper should report `fixed_of_unsafe`, `fixed_of_agent_unsafe`, and `anchor_valid_fixed` separately, with the denominator in every table.

#### C5. The catalog/registry/coverage claims are numerically wrong
**Files:** `rules/basic.lp:1`; `README.md`; `paper/report.tex:21, 144-146, 231-256`; `tests/test_t2_coverage.py:958-983`; `rules/predictive_safety.lp:46-49`.

**Proof:** 67 distinct rule IDs; 72 hard/other finding heads (68 violation + 3 hazard + 1 warning); the registry reports 73 only because its regex matches `violation(ego` inside `any_violation(ego)` and adds `ego` as a pseudo-rule. The paper's family table and priority distribution both sum to 67, contradicting its 63 total. Twelve hard rule IDs have no same-rule constraint; 18 IDs if advisory/internal IDs are included. On real data, only 9 hard rules ever fire in the 80 windows and 9 in the 10-scene replay/calibration union.

**Impact:** Reviewers will reject "63 rules" and "73/73" as inaccurate. The paper should state 67 IDs / 72 heads, fix the registry regex, enumerate the 12/18 no-bound IDs, and report measured rule activation (9 of 72) rather than catalog size.

#### C6. The 80-window "0.85" benchmark is mostly a zero-agent benchmark
**Files:** `experiments/extract_windows_s36.py:138-164`; `experiments/windowed_eval_s36.py:45-66, 85-103`; `src/data_loader.py:607-628`; `experiments/warm_windows_s36.json`; `experiments/replay_warm_windowed_s36.json`.

**Proof:** 42/80 windows have 0 tracked agents; 38/80 have ≥8 agents; 26 are capped at 20. All 42 zero-agent windows are final-safe (14 already safe, 28 lane_keeping/wrong_way only); all 13 unfixed windows are agent-bearing. The evaluator ignores `pred_agents` stored in the dump and uses only tracked agents; it passes only `map_data`/`other_vehicles` to the checker (`experiments/windowed_eval_s36.py:49-52`), dropping lights/zones/weather/intent even if present. `fixed` is set to true for initially safe plans (`:57-58`).

**Impact:** The 0.85 is not the probability of repairing an unsafe interactive window. The agent-bearing window rate is ~0.66-0.68 with wide cluster CIs; this must be the primary metric. The partial-horizon filter and 20-agent insertion-order cap should be reported and fixed.

### HIGH

#### H1. `ConstraintOptimizer` is not a QP and cannot find a coupled curved evasion
**Files:** `src/constraint_optimizer.py:53-160, 343-489`; `paper/report.tex:24-26, 298-309`.

The objective is proximal (push toward original), the "joint" loop is alternating projection, and there is no velocity/yaw/curvature state or Hessian. It cannot trade longitudinal and lateral motion over the horizon; it can only clip positions and rescale Euclidean segments. The "QP full bounds" and "QP parity" language is a category error. A true coupled bicycle/MPC QP is proposed in §6 (S37 Track 2).

#### H2. Disjoint constraint intersections are reported `optimal` at a forbidden midpoint
**Files:** `src/constraint_optimizer.py:186-196, 265-273, 294-341`; `tests/test_qp_feasibility.py:323-340`.

`_index_box` collapses `[0,4] ∩ [5,7]` to the midpoint 4.5, and `_jointly_feasible` then accepts 4.5. The regression test asserts this as `status="optimal"`. Symbolic revalidation catches most cases, but the status is false and A4/no-revalidation can return it. Fix: return `infeasible`/`projection_cycle` and preserve the dual/certificate, never a fabricated midpoint.

#### H3. `v_max=0` + `v_min>0` crashes the optimizer with division by zero
**Files:** `src/constraint_optimizer.py:360-379`; `rules/speed_regulation.lp:75-79`; `rules/traffic_control.lp:55-62`.

Reproduced: highway lane with `min_speed_limit=10 m/s` and a red light at the ego box; `_project_speeds` caps a nonzero segment to zero and then divides by zero in the v_min branch. The corrector's public path does not catch `ZeroDivisionError`; `replay_eval`/`windowed_eval` catch only `RuntimeError`, so a run can abort. Even without the crash, near-zero segments can produce enormous boosts. Add a finite/zero guard and a conflicting-cap check.

#### H4. The heuristic lane/collision strategies are direction-blind and can undo each other
**Files:** `src/corrector.py:1586-1606` (`_correct_collision` always `+lateral_shift_m`), `:1479-1508` (`_resolve_speed_target`), `:1510-1538` (`_resolve_lane_center` only horizontal lanes, fallback y=0), `:1714-1745`; `rules/collision_avoidance.lp:46-49`.

The ASP bounds are one-sided and side-gated; the heuristic collision correction ignores the sign and always shifts `+y` (CARLA flips it to `-2`). If the threat is on the right, it shifts into it. For cut-in, the rule emits a 5 m/s cap, but the strategy is a lateral shift, not a slowdown. On real maps `_resolve_lane_center` only matches horizontal lanes and falls back to `y=0`; after the 4-iteration Frenet budget, lane corrections can pull to an arbitrary y=0. This is a direct cause of warm4/5 oscillation.

#### H5. The Frenet reference is one nearest lane, with no successor stitching; over-projection is masked by a 4-iteration cap
**Files:** `src/lane_index.py:99-138, 140-175, 190-204`; `src/corrector.py:1608-1672, 2012-2036`; `src/correction_strategies.py:189`.

Warm7: with `frenet_max_iterations=4` it fixes; with 100 it fails after 65 iterations. Warm4: reference lane is a 4.3 m stub; tail `d` up to 4.46 m; nearest lane ID changes across the tail (`f9e770e0` → `fe355783` → `2c6cffdf`), but projection uses only the first. Warm0: Frenet fixes in 3-4 checks; without Frenet it fails after 82 iterations, but the fix also moves T0 (C2). At intersections/forks the nearest polyline can be a crossing lane/connector; a legal lane change is projected back to the origin lane. `cartesian_to_frenet` can flip `d` at a vertex; `frenet_to_cartesian` collapses a tail beyond the polyline end. This is over-projection, not a solver bug; the 4-iteration cap is damage control, not a principled lane-graph solution.

#### H6. The lane-change abort strategy is a near-no-op due to unnormalized tangent
**Files:** `src/lane_index.py:260-299`; `src/corrector.py:1674-1712`; `tests/test_corrector.py:945-968`.

`nearest_centerline_point` returns `tx=dx/seg_len2`, not a unit tangent. The abort computes a lateral displacement with that non-unit vector and applies it again, so the correction scales as `|t|²` (1/seg_len²). On the 80 m synthetic lane, the shift is 0.00047 m instead of ~3 m; the test passes only because it checks a one-sided decrease. On warm4 the shift is ~1.0-1.7 m (segments ~2 m) while the lane target is ~2.1 m, and the ASP abort corridor is not emitted because the origin lane is not axis-aligned. The S36 "measured null" is therefore not a valid geometric null.

#### H7. Static obstacles are not represented; the CARLA pole is invisible to the shield
**Files:** `src/data_loader.py:1155-1173` (real map has no `fixed_obstacles`); `experiments/carla_context.py:273-356` (CARLA map has only the current lane); `rules/emergency.lp:39-43`; `experiments/carla_ood_s34.md`; `experiments/runs_s34/S1_1_off_neural_straight_20261110_185042.json`.

R11.3 requires `fixed_obstacle/5` facts; no real/CARLA context builder emits them. The neural CARLA pilot hit `static.pole` at 19.0 s and stalled at 25 s; the shield was off in that arm, but even shield-on would not see the pole. The lane engine matrix also has no static props. Any claim that the shield "survives static hazards" is unsupported.

#### H8. CARLA matrix is lane-plan, hold-heavy, and not a neural benchmark
**Files:** `experiments/carla_metrics_multiseed.json`; `docs/carla_harness.md:132-164, 248-300`; `paper/report.tex:637-687`.

All 45 runs are `plan_engine=lane`; `safe_hold_rate` is 66.7% for both shielded engines; 21/45 are wall caps. The QP's 0/15 collisions are real for that protocol, but the shield is often holding rather than driving; violations/mile is 24 million because sim_km is ~0.07. The neural arm is fenced out after the 19 s pole. The paper's limitation paragraph says this; the abstract should not imply neural-planner closed-loop safety.

#### H9. The 0.5 s native grid is discarded; inter-step collisions are unchecked
**Files:** `src/checker.py:87-96`; `src/pipeline.py:165-178`; `experiments/replay_eval.py:334-339`; `rules/helpers.lp:13-14`.

The checker sees T=0,1,2,3 only (or 0..5 for GT); the native 0.5,1.5,2.5 s waypoints are never checked. At 10-15 m/s an agent moves 5-7.5 m between samples. A collision that starts and clears between 1 s grid points can be missed. The paper's "3 s horizon" is not a continuous safety guarantee. Add a swept/interval check or a 0.5 s enlarged checker grid.

#### H10. GT and pred are checked on different horizons
**Files:** `src/data_loader.py:770-804`; `experiments/replay_eval.py:317-339`; `experiments/run_calibration.py:328-359`; `paper/report.tex:389-404`.

GT is 6 points (0..5 s); pred is 4 points (0..3 s). The paper compares GT-safe 0.30 with pred-safe 0.00/0.20 and pred-fixed 0.50/0.60. These rates are not horizon-comparable. The 80-window protocol uses 4-point GT, but the 10-scene headline does not. Recheck GT on the same 4 points or extend the pred.

#### H11. The nav command is a right-turn head in every open-loop run
**Files:** `src/neural_planner.py:40-53, 429-435`; `experiments/replay_eval.py:263-280`; `experiments/run_calibration.py` warm path; `experiments/cmd_sweep_warm_results.md`.

Default `[1,0,0]` is Right. The warm sweep shows straight-head L2 9.80 vs 10.18 and straight removes 4.8 m of CARLA lateral drift; the open-loop harnesses never pass a command. All headline L2/fix numbers are conditioned on a turn head. Derive a GT command or pass straight explicitly, and state it in every table.

#### H12. The checker's precision on logged human trajectories is unmeasured
**Files:** `experiments/replay_s34.json`; `paper/report.tex:395-412`.

GT-safe is 0.30; the GT rule counts are collision 13, uncontrolled_priority 11, cut_in 14, longitudinal 7, unsafe lane 5, lane 5, lateral 1. The paper calls these "detector-frame artifacts" but does not decompose them into true log violations vs map/agent construction artifacts. A checker that rejects 70% of expert trajectories needs a precision audit (manual or map-ground-truth) before its rates are used as safety evidence.

#### H13. The tests cannot catch the critical defects
**Files:** `tests/test_t2_coverage.py:958-983`; `tests/test_corrector.py:945-968`; `tests/test_qp_feasibility.py:323-340`; `tests/test_sparse_drive.py:84-122`; `tests/conftest.py`; `.github/workflows/fast-tests.yml`.

The registry is unsound; the abort test is one-sided; the disjoint test blesses false feasibility; no test uses real-map lanes, the lidar frame, empty plans, v_min/v_max conflicts, inter-step collisions, or T=0 anchor preservation. CI excludes the torch suites, so the real model/data path is not covered.

#### H14. Frozen-artifact provenance is incomplete/non-reproducible
**Files:** `experiments/frenet_repair_s36.py:112-120` vs `experiments/frenet_repair_s36.json`; `experiments/*.json`; `git status`; `pyproject.toml`.

`frenet_repair_s36.json` has rate keys not emitted by the committed script; no JSON records git SHA/checkpoint hash/dependency versions; the SparseDrive submodule is locally modified; the environment uses clingo 5.8.2/numpy 2.4.6 vs pinned 5.7.1/1.26.4. Results are not independently reproducible from the checked-in code.

### MEDIUM / LOW (compact ledger)

| ID | Severity | Finding | Refs | Impact |
|---|---|---|---|---|
| M1 | MEDIUM | `_project_moving_boxes` is a constant lateral offset over a y-only run; no x moving threats | `src/constraint_optimizer.py:381-413` | Moving-threat coupling remains unsolved; paper's inc2 mechanism is weak |
| M2 | MEDIUM | `_resolve_lane_center` only matches horizontal lanes and falls back to y=0 on real maps | `src/corrector.py:1510-1538` | Post-Frenet lane corrections can pull to an arbitrary y=0 |
| M3 | MEDIUM | Heuristic collision correction ignores the side; always +lateral shift | `src/corrector.py:1586-1606` | Can shift into a right-side threat; CARLA only flips globally |
| M4 | MEDIUM | Restricted/bike lanes route to lane-center projection, which keeps ego in the restricted/bike lane | `correction_strategies.py:42-49`; `src/corrector.py:1714-1745` | Wrong correction direction for R2.4/R9.3 |
| M5 | MEDIUM | R4.4 `following_gap` has no follower/behind test | `src/checker.py:1484-1485`; `rules/collision_avoidance.lp:110-122` | Lead vehicles can trigger rear-end risk/accel caps |
| M6 | MEDIUM | R2.3 wrong_way uses only `Dot<0`, no angle/alignment threshold | `rules/lane_discipline.lp:33-36` | Perpendicular/crossing motion can fire wrong-way; frame defect amplifies |
| M7 | MEDIUM | R3.2 constraint uses raw `X2` rather than signed longitudinal gap | `rules/following_behavior.lp:62-81` | Curved lanes/adjacent lanes can get wrong hold-back X |
| M8 | MEDIUM | R13.1 predicted_collision needs `predicted_pos` facts that the pipeline/replay never derive from detections; only an externally supplied `ego_intent.predicted_positions` can emit them | `src/checker.py:1377-1383`; `rules/predictive_safety.lp:12-17` | Predictive collision is not active in the measured real-data protocols |
| M9 | MEDIUM | Real-data active rule set is 9 of 72; speed/following/signal/ped/zone/merge families are structurally silent | `experiments/replay_s34.json`, `replay_warm_windowed_s36.json`; `src/data_loader.py:1155-1173` | The 63/67-rule catalog is a specification, not measured coverage |
| M10 | MEDIUM | Window evaluator ignores `pred_agents`, lights, zones, weather, intent | `experiments/windowed_eval_s36.py:45-66`; `experiments/extract_windows_s36.py:138-164` | S36 numbers are not full-pipeline numbers |
| M11 | MEDIUM | `get_tracked_agents_window` hard 3 s span filter drops partial cut-in/out tracks; 20-agent insertion-order cap | `src/data_loader.py:607-628`; `:869-890` | 42/80 zero-agent windows; imminent agents can be omitted |
| M12 | MEDIUM | 32-lane cap is record-order, not nearest-first | `src/data_loader.py:27-32, 1062-1064` | 50/80 windows hit cap; ego lane can be dropped; off-road false gate |
| M13 | MEDIUM | `early_gate` off-road pattern uses T0 nearest-lane ratio; with frame/map defects it can prove "off-road" for a valid plan | `src/corrector.py:88-313`; warm1 | Warm1 is gated after 1 check; gate is a false-uncorrectable risk |
| M14 | MEDIUM | Heuristic T=0 moves also enable false fixes in the S36 window run | `src/corrector.py:1597-1606, 1736-1741` | Window "fixes" need anchor validation |
| M15 | MEDIUM | `CorrectorQP` fallback is not separated in headline QP rates; pure QP warm fixes only 2/10 | `src/corrector.py:2154-2182`; probe | "QP parity" is mostly heuristic fallback |
| M16 | MEDIUM | `CorrectorQP` accumulation of side-gated bounds can create conflicts | `src/corrector.py:2107-2113, 2287-2301` | Projection cycles/fallback; "only tightens" claim false |
| M17 | MEDIUM | `neural_planner._load_model` uses `strict=False` | `src/neural_planner.py:143-150` | Silent checkpoint/head mismatch |
| M18 | MEDIUM | `_build_projection_mat` doc/loader doc says camera-to-vehicle, code is cam_T_lidar | `src/data_loader.py:340`; `src/neural_planner.py:474-514` | Wrong matrix if a caller follows docs |
| M19 | MEDIUM | T=0 speed/accel dynamics undefined in ASP | `rules/helpers.lp:30-36`; `rules/comfort_quality.lp:24-33` | Missed start-state violations |
| M20 | MEDIUM | Paper's boxes-only fix rate is 0.125 from an older artifact; latest S34 artifacts say 0.0 | `paper/report.tex:43, 434-441`; `qp_ablation_s34.json` | Version mismatch in a headline ablation |
| M21 | MEDIUM | `calibration_s34`/`stats_s34` label final-safe as "fixed"; denominator all scenes | `experiments/run_calibration.py:519-520`; `experiments/stats_s34.py` | 0.50 vs 0.375 |
| M22 | MEDIUM | `frenet_repair_s36` JSON has keys not emitted by the committed script | `experiments/frenet_repair_s36.py:112-120`; JSON | Non-reproducible artifact |
| M23 | MEDIUM | `carla_metrics` `violations_per_mile` is 24 million due to ~0.07 km runs | `carla_metrics_multiseed.json` | Do not cite the aggregate; use per-run |
| M24 | MEDIUM | `get_trajectory`/`_load_nuscenes_trajectory` walks backward from the middle; some scenes have stationary GT | `src/data_loader.py:770-804`; warm2/4/9 | L2 and GT-safe rates are affected by GT selection |
| L1 | LOW | `fixed_windows` in the window summary stores scene IDs, not window keys | `experiments/windowed_eval_s36.py:93` | Misleading summary field |
| L2 | LOW | `windowed_eval` creates a fresh checker per window | `experiments/windowed_eval_s36.py:45-52` | Latency includes avoidable parse/ground cost |
| L3 | LOW | R15.4 products can exceed the claimed 2e9 bound; clingo is 64-bit anyway | `rules/complex_interactions.lp:43-73`; `rules/helpers.lp:3-4` | Documentation/invariant, not observed runtime failure |
| L4 | LOW | R5.2 at T=5 lacks `decelerating` (rule only derives T<5) | `rules/helpers.lp:144-146`; `rules/traffic_control.lp:21-24` | Potential last-step yellow false positive |
| L5 | LOW | R11.4 lane-shift has no constraint; worker has a y bound only | `rules/emergency.lp:45-71` | Partial exemption |
| L6 | LOW | `override_active` is a hand list; no test enforces new critical rules extend it | `rules/comfort_quality.lp:10-19`; `docs/rule_divergences.md:52-54` | Future safety regression risk |
| L7 | LOW | `SparseDrive` submodule has local modifications with no parent diff stamp | `git status`; `git -C asp-safety/SparseDrive status` | Reproducibility |
| L8 | LOW | Paper date is 2026-10-22 though it reports 2026-11-11 S36 results | `paper/report.tex:12` | Stale metadata |
| L9 | LOW | `neural_planner` docstring says ego-status `[vx,vy,...]`; actual layout is `[accel,rot,vel,...]` | `src/neural_planner.py:199-204`; `src/data_loader.py:115-141` | Doc/contract drift |
| L10 | LOW | `test_all.py` swallows exceptions into PASS/FAIL strings | `tests/test_all.py` | CI can report green on a broken component |
| L11 | LOW | `windowed_eval` QP/heuristic rows share the same L2 (9.05); the metric is computed before correction | `experiments/windowed_eval_s36.py:72` | L2 does not measure correction quality |

---

## 3. Answers to the Seven Adversarial Questions

### Q1. Is `ConstraintOptimizer` a true coupled QP?

**No.** It is a **proximal gradient / alternating projection** method on positions only:

- The update `work += lr * (orig - work)` (`src/constraint_optimizer.py:114-120`) is gradient descent on a proximity objective, not a QP with a Hessian/decision vector.
- The "joint" inner loop is a Gauss–Seidel sequence of projections: box clip, moving boxes, ranges, speeds, accel (`:127-144`). There is no coupling between the x/y decision variables except the Euclidean speed/accel norms.
- There is no state `[x,y,θ,v,a,κ]`, no bicycle model, no jerk term, no curvature/lane heading constraint, no linearized obstacle duals, and no OSQP/ADMM.
- The "moving box" projection is a constant lateral offset (`:381-413`), and range projection is a constant offset or per-point clamp (`:415-470`); neither is a true coupled corridor projection.
- `status="optimal"` is self-reported from the collapsed intervals, not a KKT/dual certificate. The disjoint-collapse test proves `optimal` can be false (`tests/test_qp_feasibility.py:323-340`).

**Consequence:** It can fix simple lane/speed cases when the Cartesian halfspaces happen to align, but it cannot synthesize a smooth curved evasion. A true receding-horizon Frenet QP/OSQP is required (S37 Track 2), with coupled dynamics, jerk objective, lane-graph bounds, and feasible/dual certificates.

### Q2. Why did S36 Frenet + lane-change abort still fail on Warm 1/4/5?

**Warm 1 — gate false-uncorrectable.** T0 is 3.98 m from the nearest lane centerline (lane width 3.5, half 1.75); sustained `lane_keeping` at T=0/1 triggers the off-road gate (ratio 1.14 > 1.0). The corrector returns the on-failure hold after one check. The anchored pose cannot be moved; the plan is also lidar-frame rotated, and the map has 32 lanes (cap likely omits the ego lane). This is a combined frame/map/early-gate failure, not a proof of geometric infeasibility.

**Warm 4 — conflicting halfspaces with no lane corridor.** Initial findings: 13 hard (collision_avoidance T0,2,3; cut_in T1,2,3; longitudinal T0-3; uncontrolled_priority T3; unsafe_lane_change_gap T1,2). Constraints: 4 v_max, 7 x_bounds, 3 y_bounds, **no lane bounds**. The origin lane `lane_f9e770e0` is a **4.3 m connector stub**; the tail reaches s=3.4 and d=4.46, and the nearest lane changes across the tail (`f9e770e0`→`fe355783`→`2c6cffdf`). Frenet projects the whole tail onto the stub; the `unsafe_lane_change_gap` rule is not in a default strategy group (unknown → hold) unless `lane_change_abort_enabled` is set; with it set, the abort still emits no corridor because the lane is not axis-aligned and the tangent bug scales the shift down. The heuristic alternates lane −3.6 m and collision +2 m at T=2; 11 iterations/6 real checks; final hard residuals remain (collision T2,3; cut_in T2,3; longitudinal T2,3; unsafe lane T1,2). A brake hold at y=4 still collides. This is a genuine multi-agent maneuver boundary **on a wrong frame and a wrong reference lane**, not a valid no-escape proof.

**Warm 5 — lateral projection vs cut-in/collision.** Initial findings: cut_in T1; lane_keeping T2,3. Constraints: 1 v_max=500, 6 y_bounds, 2 a_max, 4 lane_center. The pred moves 2.62→4.08→5.02 m per step mostly in y, leaving the lane to d=11.45 m. The cut-in strategy is a lateral +2 m shift (the rule's 5 m/s cap is already above the current 2.6 m/s, so it has no effect); lane projection pulls −4.28/−4.0 m; collision pushes +2 m; `excess_decel`/`rear_end_risk` appear; 14 iterations/8 real checks; final residual collision/cut_in. There is no longitudinal slowdown or lane-change decision; the wide lane (6.9 m) and frame rotation make the lateral geometry ambiguous. Again, not a valid geometric no-escape proof.

**Controls.** Warm0 is fixed by Frenet (3-4 checks) but by moving T0; without Frenet it fails after 82 iterations. Warm7 is fixed only with the 4-iteration Frenet cap; with 100 iterations it fails after 65. Warm6/8 are anchor-valid fixes. This confirms that the Frenet policy is a fragile damage-control heuristic, not a robust repair.

### Q3. Are the 0.5 s vs 1.0 s grids silently distorted?

The main resampling is correct, but there are five real time-grid defects:

| Location | What happens | Verdict |
|---|---|---|
| `src/pipeline.py:165-178`; `experiments/replay_eval.py:334-339`; `experiments/run_calibration.py:348-359` | Native `(6,2)` at 0.5..3.0 s → `[0] + [1,3,5]` = 0,1,2,3 s | Correct indices and correct 1 s damage model |
| `src/data_loader.py:770-804, 503-542` | GT is every 2nd 2 Hz keyframe = 1 s; window GT every 2nd = 1 s | Correct 1 s spacing |
| `src/data_loader.py:544-628` | Agents interpolated to `arange(4)` 1 s; 3 s span filter | Correct 1 s targets, but partial tracks are dropped |
| `src/checker.py:87-96`; `rules/helpers.lp` | All thresholds assume `STEP_DT=1.0`; `velocity` backward, `heading` forward | Correct for 1 s, but T=0/T=5 edges unchecked |
| `src/pipeline.py:301-347` | Detections become CV rollouts at `dt=1.0` | Correct for the checker grid; boxes/velocities remain lidar-frame |
| `experiments/carla_bridge.py:484-504` | Native rows 1,3,5, then `[:, ::-1]`; replan every 2 s | Cadence correct; column swap is not the lidar calibration transform; `ego_status` is 2 s average vs 0.5 s training |

No hidden factor-of-0.5 in the main resampling. The **silent distortions** are:
1. **Inter-step collisions are not checked** (0.5/1.5/2.5 s discarded).
2. **GT is 6 points vs pred 4 points** in the 10-scene protocols; not horizon-comparable.
3. **T=0 speed is undefined** in ASP, so the first grid step is not checked.
4. **CARLA's 2 s replan interval** feeds 2 s-average ego status into a model trained on 0.5 s temporal queues; the bridge documents the coarser cadence but not the status averaging mismatch.
5. **CARLA plan-column swap** is an axis transform, not a time-grid issue, but it is a coordinate distortion (see C1).

### Q4. How many of the 67 rules emit a hard violation without a corresponding constraint?

- **Hard rule IDs with no same-rule constraint: 12** (13 if R11.4's lane-shift variant is counted separately):
  R2.3, R2.4, R7.3, R7.4, R7.5, R9.3, R9.5, R11.2, R11.3, R11.4, R12.2, R12.3.
- **18 rule IDs if advisory/internal/parameter IDs are included:** the 12 above plus R2.5 (warning), R12.4 (score), R13.2, R13.3, R13.4, R14.4.
- The paper's "14 rules" cannot be reproduced from the `.lp` exemption blocks or from a test. `tests/test_constraint_emission.py:337-356` checks only the presence of the phrase, not the set.
- **Functional asymmetry is larger than the ID count:** the most active real-data rule, `lane_keeping`, has a corridor only for axis-aligned lanes; 0/32,765 real segments are float-axis-aligned. The QP therefore often has no lane gradient at all, and `wrong_way` (12/80 residual sets) has no bound.

**What fires without a gradient:** when `wrong_way`, `fixed_obstacle_contact`, `bike_lane_encroachment`, `sidewalk_encroachment`, `turn_radius`, `lateral_accel/jerk`, `discontinuous_path`, `u_turn_*`, or `late_signal` is the only finding, the QP has no same-rule corridor; it can only use co-firing families (e.g. `lane_keeping` if the ego is outside all lanes) or fall back to the heuristic. For `wrong_way`, the heuristic is a hold (`STOP_RULES`), not a heading repair; for `turn_radius`/`lateral_jerk` it is a smoothing nudge; for `fixed_obstacle` it is a hold. These are not coupled safety repairs.

### Q5. Why did full Frenet lose Warm 7 until capped, and why is Frenet disabled when `revalidate=False`?

**Warm 7:** The origin-lane polyline is 89.4 m; the plan's `d` grows to 12.85 m at T3. Unbounded Frenet projects every tail point back onto the origin lane; the collision/agent constraints that made the Cartesian fix work are undone. With `frenet_max_iterations=4`, the corrector falls back to Cartesian after four iterations (`src/corrector.py:1079-1083`), and the later collision shifts persist. Our probe: `frenet_max_iterations=4` → fixed in 73 iterations/22 real checks; `100` → fails after 65 iterations/64 real checks; `frenet_repair_enabled=False` → fixed in 73/22 (Cartesian). This is **over-projection by a single-origin-lane reference**, not a solver bug. It also means the "Warm 6/7 retain fixes" statement is really "the budget disables the projection before it destroys the Cartesian fix."

**Warm 4:** The reference polyline is a 4.3 m stub; Frenet has no chance. **Warm 5:** The reference lane is long (42.7 m) but the plan is 11.45 m off it; projection is a large lateral move that fights the cut-in agent.

**`revalidate=False`:** `CorrectorQP.__init__` forces `frenet_repair_enabled = bool(frenet_repair_enabled) and bool(revalidate)` (`src/corrector.py:1984-1988`). The A4 arm is intended to measure the raw projected candidate without a symbolic recheck; if Frenet were on, it would add a second, unvalidated projection after the solve and change the A4 false-fix number. Disabling it makes A4 reproducible against the pre-S36 artifact, but it also means **A4 does not validate the S36 production path**. This is a protocol inconsistency, not evidence that Frenet is safe. The over-projection at forks is real (Warm7); the fix is a lane-graph target lane + no projection when `|d|` exceeds the lane width or the plan is a signaled lane change.

### Q6. Why does SparseDrive stall/hit a static pole at 19.0 s in CARLA?

The record (`experiments/runs_s34/S1_1_off_neural_straight_20261110_185042.json`): status `stalled`, 12 replans, collision `static.pole` at sim 19.0 s, 0.084 km, wall 1.08 min. The plan at 18-20 s is a nearly straight 29-31 m, 3 s path with v_target rising 9.6→10.2 m/s; the ego is at `(-33.0, 144.2)` when it hits the pole. The causes are layered:

1. **Planner OOD/route curvature:** the neural plan is trained on nuScenes imagery and does not follow the CARLA road's curvature; the straight head removes lateral drift in the static probe (4.8 m → 0.25 m) but not route curvature. At 18 s the lane is `carla_r516_l2` and `lane_keeping` fires at 18-24 s; the shield was off in the pilot.
2. **Controller tracks the plan, not the road:** `_control_tick` uses a pure-pursuit lookahead 0.6·v (2-6 m) to the nearest point on the executed plan, end-anchors speed from the last segment, and has no road-curvature feedforward or lane-boundary avoidance (`experiments/carla_bridge.py:743-833`). At 9-10 m/s and a 2 s replan gap, a straight plan drives off a curve; the pole is simply the first static geometry.
3. **Static obstacles are invisible to the checker:** `build_map_context` emits only the current lane centerline (`experiments/carla_context.py:273-356`); no `fixed_obstacles`; R11.3 cannot fire. A shield-on run would still not see the pole.
4. **Camera/projection calibration is approximate, not calibrated:** `K` is FOV-derived with square pixels and a center principal point (`experiments/carla_probe.py:178-194`; `carla_bridge.py:240-249`); `C = S @ t_v_c @ FLIP` is correct in principle (`carla_probe.py:80-83`) and the probe only checks left/right ordering and in-image, not reprojection error. CARLA FOV 52°/65° vs nuScenes and different image statistics are a domain gap; the model is OOD.
5. **Temporal/ego-status mismatch:** the bridge replans every 2 s but derives `ego_status` over 2 s (`carla_bridge.py:470-475`), while the model's queues are trained at 0.5 s; the status is a coarse average, not the 0.5 s signal the checkpoint expects.
6. **Axes:** the plan is swapped with `[:, ::-1]`, not the lidar/vehicle rotation; this is an empirical reflection and is absorbed into `steer_sign=-1.0`. It can hide a left/right sign error in the plan geometry.

The 19 s pole is therefore not a lidar2img matrix error in the narrow sense (the projection probe would likely catch a gross sign flip); it is a **planner/controller route-following failure on OOD imagery, with a static object the shield cannot represent**. The 25 s stall is the post-collision wedge. The 15-run neural matrix was correctly not run, but the abstract should state that the 45-run matrix is lane-plan and static-obstacle-blind.

### Q7. How many 80-window contexts are truly dense, and does dropping partial-horizon agents inflate the 0.850?

- **42/80 windows have 0 tracked agents.** 38/80 have ≥8 agents; 26 are exactly at the 20-agent cap; there are **no** windows with 1-7 agents. The bimodality is consistent with the hard `times[-1]-times[0] >= 3.0` filter (`src/data_loader.py:612`) dropping partial cut-in/out tracks and with annotation sparsity near window edges.
- **All 13 unfixed windows are agent-bearing.** The zero-agent 42 are all final-safe: 14 were already safe, 28 were lane_keeping/wrong_way only.
- **Rates:** heuristic final-safe 67/80 = 0.838; agent-bearing 25/38 = **0.658** (window CI [0.500,0.816], cluster CI [0.468,0.850]). QP: 68/80 = 0.850; agent-bearing 26/38 = **0.684** (window CI [0.526,0.842], cluster CI [0.479,0.889]). All-unsafe denominator (including the 28 zero-agent unsafe) is 53/66 = 0.803 heuristic, 54/66 = 0.818 QP. The 0.850 is a final-safe/all-window number.
- **Additional inflation:** 14 windows were already safe; `fixed` is set true for them (`experiments/windowed_eval_s36.py:57-58`). The evaluator ignores the stored `pred_agents` (`experiments/extract_windows_s36.py:156-164`) and any inferred lights, so the "windowed pipeline" is map + tracked agents only.
- **Partial-horizon retention fix (S37):** keep tracks with `T_available < 4`, add a validity mask, and feed a per-timestep agent presence to the checker (or only evaluate the overlap window); do not silently drop. Agent cap should be risk/distance ordered, not insertion order.

**Answer:** 38 windows (47.5%) have dense multi-agent interaction; 42 are agent-free. The reported 0.850 is inflated from the interactive 0.658/0.684 by (a) 42 zero-agent windows, (b) 14 already-safe windows, (c) the all-window denominator, and (d) the lidar/ego frame artifacts that generate lane_keeping/wrong_way in the first place.

---

## 4. Unfixed-Scene Post-Mortem

### 4.1 Warm 1, 4, 5 (S36 20-context set)

| Case | Initial hard findings | Constraints | Repair trace | Residual / result | Exact root cause |
|---|---|---|---|---|---|
| warm:1 | lane_keeping T0,1,3; wrong_way T2 (4 hard) | 6 y_bounds (lane/collision), 2 a_max, 2 lane_center | Early gate off_road_start; 1 check; on_failure hold | lane_keeping T0-3; no anchor-valid repair | T0 is 3.98 m from nearest lane centerline (width 3.5; half 1.75); `d0/w=1.14` > 1.0; sustained lane_keeping T0/1; T0 pinned; map has 32 lanes (cap) and the plan is lidar-rotated; the gate turns a data/frame defect into "provably infeasible" |
| warm:4 | collision T0,2,3; cut_in T1,2,3; longitudinal T0-3; uncontrolled T3; unsafe lane T1,2 (13 hard) | 4 v_max, 7 x_bounds, 3 y_bounds, **0 lane bounds** | 11 iterations/6 real checks; lane −3.57 y at T2; collision +2 y at T0/T3; unknown hold/no-op at T1/T2; 12 unknown-group steps | collision T2,3; cut_in T2,3; longitudinal T2,3; unsafe lane T1,2; brake hold at y=4 still collides | Dense intersection with overlapping connector lanes; origin reference is a **4.3 m stub** (`lane_f9e770e0`) while tail s=3.4/d=4.46 and nearest ID changes; no lane bounds because no axis-aligned segment; `unsafe_lane_change_gap` defaults to unknown hold; abort emits no corridor on this lane; static per-timestep agent halfspaces cannot coordinate a tail |
| warm:5 | cut_in T1; lane_keeping T2,3 (3 hard) | 1 v_max=500, 6 y_bounds, 2 a_max, 4 lane_center | 14 iterations/8 real checks; cut_in +2 y, lane −4.28/−4.0 y, collision +2 y; excess_decel/rear_end appear | collision T1,2; cut_in T1,2; brake hold at (0,0) still collides | Plan leaves lane to d=11.45 m; cut-in correction is lateral (rule cap 5 m/s is above the current 2.6 m/s, so no slowdown); lane projection and collision halfspace fight; no longitudinal/lane-change decision; wide lane (6.9 m) and frame rotation make geometry ambiguous |

**Controls.** Warm0: Frenet on fixes in 3-4 checks, off fails after 82; but the fix moves T0 by 0.55 m. Warm6: fixed in 3-4 checks, T0 unchanged (anchor-valid). Warm7: fixed with Frenet budget 4 (73 iterations/22 real checks); fails with budget 100 (65/64); fixed with Frenet off (73/22). Warm8: fixed, T0 unchanged. Warm9: fixed with T0 +2 m (anchor-invalid). Warm2/3/7/9 are T0-dependent; only warm6/8 are anchor-valid heuristic fixes.

### 4.2 The 13 unfixed 80-window cases

| Window | Agents | Initial residual | Error | Category |
|---|---:|---|---|---|
| 0:20 | 20 | collision_avoidance, lane_keeping, wrong_way | give-up after 100 | frame/lane + dense |
| 1:16 | 20 | lane_keeping, wrong_way | early gate off-road | T0 off-road/map/frame |
| 1:20 | 20 | lane_keeping, wrong_way | early gate off-road | T0 off-road/map/frame |
| 4:12 | 10 | lane_keeping, longitudinal_clearance | give-up after 100 | lane vs agent box |
| 4:32 | 9 | collision, cut_in, lateral, longitudinal, uncontrolled, unsafe lane | give-up after 100 | dense intersection, no lane graph |
| 5:8 | 16 | lane_keeping | give-up after 100 | lane/frame |
| 5:20 | 12 | cut_in, lane_keeping | give-up after 100 | lateral conflict |
| 5:28 | 8 | lane_keeping, uncontrolled_priority | give-up after 100 | lane/priority |
| 7:24 | 11 | lane_keeping, longitudinal_clearance | heuristic give-up; **QP fixes in 204.8 ms** | mixed lane + clearance; QP-only win |
| 8:4 | 20 | lane_keeping, longitudinal, sidewalk | give-up after 100 | lane/curb |
| 8:8 | 20 | collision, lane_keeping, longitudinal, sidewalk | give-up after 100 | dense + curb |
| 8:12 | 20 | collision, lane_keeping, lateral, sidewalk, wrong_way | give-up after 100 | dense + curb + frame |
| 8:32 | 10 | collision, lane_keeping, lateral, longitudinal, unsafe lane | early gate off-road | dense + gate |

All 13 are agent-bearing; all zero-agent windows are "fixed". Window 7:24 is the only QP-only win (heuristic fails, QP fixes). The dominant residuals are lane_keeping (present in 12/13), wrong_way, collision/longitudinal, and sidewalk; the common causes are the lane corridor absence, the lidar/ego frame, the origin-lane stub/over-projection, and one-sided static agent boxes against moving agents.

### 4.3 Frozen give-ups (context)

`calibration_s34` give-ups are 0,1,2,5,6; fixed (new) are 3,7,8. `replay_s34` give-ups are 0,1,4,5; fixed are 2,3,6,7,8,9. The paper's three-step geometric proof is for frozen scene 6 (`docs/implementation_plan_p23.md:249-267`); the audit did not re-run the frozen ablations from scratch, but the proof relies on collision halfspaces that are emitted in scene 6 at T=2,3. The warm 1/4/5 failures are not equivalent to scene 6: warm1 is a T0/map/frame gate, and warm4/5 are dense/multi-agent/lane-projection conflicts.

---

## 5. Statistical and Benchmark Blind Spots

1. **Denominator:** `pred_fixed_rate` is final-safe/scenes, not repaired/unsafe. Calibration 5/10 = 0.50 but new repairs 3/8 = 0.375; window 67/80 = 0.838 but agent-bearing 25/38 = 0.658. Every rate table needs the denominator in the header.
2. **Zero-agent windows:** 42/80; all fixed; no dense-light distribution (0 or ≥8 agents, 26 at cap). Report dense-only and all-window rates separately.
3. **Already-safe windows:** 14/80 counted as fixed. Report `newly_fixed_of_unsafe`.
4. **T0 anchor:** 4/6 replay fixes and warm0/2/3/7/9 are T0-dependent; report `anchor_valid_fixed`.
5. **Frame:** L2 and lane/wrong-way/collision findings are lidar-vs-ego; report a frame-corrected rerun before any planner comparison.
6. **Horizon:** GT 6 vs pred 4 in the 10-scene protocols; do not compare GT-safe with pred-safe.
7. **Agent cap:** 20 insertion-order; 26/80 windows at cap; report the missed-agent count and risk ordering.
8. **Lane cap:** 32 record-order; 50/80 windows at cap; test whether the ego lane is present; nearest-first or ego-first.
9. **CARLA:** all 45 matrix runs lane-plan; 21 wall caps; safe holds 66.7%; no static props; violations/mile 24M; do not cite as neural or route-completion evidence. The neural pilot is one seed and collided.
10. **Multiple comparisons / small n:** 10 scenes, 80 windows, 10 clusters; bootstrap CIs are wide; McNemar QP-vs-heuristic has b01=1, b10=0, p=1.0; no evidence of QP superiority. The QP-only window 7:24 is one discordant case.
11. **Model variance:** warm predictions are deterministic; no seed/run variance for inference; the bootstrap only resamples contexts.
12. **Artifact provenance:** no git SHA/checkpoint hash/dependency versions; clingo 5.8.2 vs 5.7.1; local SparseDrive modifications; `frenet_repair_s36.json` keys not emitted by the current script.
13. **GT precision:** GT-safe 0.30 on 6 points; the rule hits are not manually validated (collision 13, uncontrolled 11, cut_in 14); a precision audit is required before treating GT as ground truth.
14. **L2 frame:** the absolute 10.18 m is not comparable to published planners; after the frame transform the reported values should drop sharply (the 4-point probe shows 50-75% on moving scenes).

---

## 6. Prioritized S37+ Improvement Roadmap

Ranked by expected effect on truthful fix rate, latency, and reviewer credibility. Estimates are engineering targets, not measured claims; each track has an acceptance gate.

### Track 1 (P0 prerequisite) — Unify frames, anchors, and horizons; re-baseline all metrics

**Why:** C1/C2/C4/C10. No optimizer or rule change can be trusted until the plan is in the same frame as the map/agents/GT and the current pose is a hard anchor.

**Work:**
- Add a single `frames.py` with `lidar_to_ego(calibration)` and `ego_to_lidar`; apply it once to `final_planning`, detection boxes, and velocities. Use the per-sample `LIDAR_TOP` calibration, not a global constant. Unit-test with the known mini calibration (yaw ≈ -89.9°, translation ≈ [0.94,0,1.84]) and a synthetic point.
- Replace CARLA's `[:, ::-1]` with the same transform + explicit sign convention; delete `steer_sign` calibration as a hidden frame correction after verifying.
- Enforce `trajectory[0] == ego pose` in every heuristic strategy and in `_apply_grouped`; if a strategy would move T0, reject/skip or re-anchor and re-check. Add a test that warm0/2/3/7/9 fail when re-anchored, then a pinned rerun.
- Require `len(trajectory) >= 4` (or at least 2) and finite values in `_validate_trajectory`; an empty plan must raise, never return safe.
- Check GT and pred on the same 4-point horizon; report `T_checked` in every JSON. Add a 0.5 s inter-step collision check or a 0.5 s checker grid.
- Re-run calibration/replay/window/CARLA with corrected rates:
  `fixed_of_unsafe`, `fixed_of_agent_unsafe`, `anchor_valid_fixed`, `final_safe`, and `frame_corrected_L2`.

**Expected effect:** Corrects the metric baseline; removes the 0.5/0.6/0.7/0.85 inflation; reveals the true repair rate (likely much lower than reported). Latency neutral. Reviewer impact: critical; without this the paper's numbers are not defensible.

**Acceptance:** frame round-trip error <1 cm; T0 unchanged on 100% of corrected outputs; no empty/NaN plan returns safe; every table has a denominator; the frame-corrected L2 and the anchor-valid fix rate are reported.

### Track 2 — Replace the projection loop with a kinematically coupled Frenet MPC/QP

**Why:** Q1, H1-H5, warm4/5. The current optimizer has no state/dynamics and cannot trade lateral/longitudinal motion.

**Work:**
- State per step: `[s, ṡ, s̈, d, ḋ, d̈]` (or `[x,y,θ,v,a,κ]`), with a bicycle/curvature model and a jerk term in the objective.
- Decision variables over the 3 s horizon; objective: tracking + lane/center + speed target + jerk/accel comfort; constraints: lane boundaries, speed/accel/jerk, lane-change envelope, moving obstacle halfspaces, signal/priority holds.
- Use OSQP/ADMM (or a small active-set QP) with warm start; return a dual/feasibility certificate. Re-linearize obstacle halfspaces each round (SQP/SCP).
- Keep the heuristic as a fallback, but label fallback separately in stats; do not report fallback as QP.
- Re-validate the solved trajectory with ASP; if infeasible, return `infeasible` with the certificate, not a collapsed midpoint.

**Expected effect:** Genuine coupled curve/lane repairs; likely +0.10-0.20 on agent-bearing windows; latency 5-20 ms per solve vs 0.5-8 s fallback; credible QP claim. Reviewer impact: high.

**Acceptance:** no `projection_cycle` for feasible scenes; infeasibility certificate for genuinely impossible scenes; fix-rate lift on agent-bearing windows; p95 solve under the declared budget; pure-QP (fallback disabled) rate reported.

### Track 3 — Build a lane-successor graph and a real corridor compiler

**Why:** C3, H5, H6, warm4. The single-nearest-lane reference and axis-aligned emission are the direct cause of lane/wrong-way failures.

**Work:**
- Stitch `lane` + `lane_connector` into a directed successor graph with heading continuity; select the target lane by route/intent and support lane changes/turns.
- Emit corridors in a local Frenet/rotated frame (or two boundary lines with a side predicate), not exact axis-aligned boxes; cover curved and diagonal lanes. The ASP can consume Python-emitted `lane_corridor(T, dmin, dmax)` facts with integer centimeter values.
- Fix the unit tangent in `nearest_centerline_point`; fix the abort target to the lane center at each t (or Frenet projection) and test a 3 m shift.
- Do not project when `|d| > lane_width/2` or a signaled lane change is active; use the target-lane graph.
- Cap/order map lanes nearest-first or ego-first; include the ego lane unconditionally.

**Expected effect:** Fixes the majority of lane_keeping/wrong_way residuals; likely +0.08-0.15 on agent-bearing windows; latency neutral. Reviewer impact: high (the current lane claim is the weakest).

**Acceptance:** warm4 emits a lane corridor; warm7 is fixed without the 4-iteration cap; lateral abort test moves ~3 m; all real-map lane segments produce a corridor; no legal lane change is over-projected.

### Track 4 — Complete violation-to-constraint coverage and numeric correctness

**Why:** C3/C5, H2/H3, R2.3/R2.4/R9.3/R9.5/R11.2/R11.3/R12.2/R12.3/R7.3-R7.5.

**Work:**
- Enumerate the 12 hard no-bound IDs; for each add a bound or an explicit, tested fallback that is not a blind hold. At minimum: wrong_way (heading/lane re-alignment), fixed obstacle (static halfspaces once extraction exists), sidewalk/bike (exit corridor), turn radius (curvature bound), lateral jerk (jerk bound), U-turn/signal (route/maneuver).
- Add `fixed_obstacle` extraction for nuScenes/CARLA and a test with a pole.
- Add a side/angle threshold to wrong_way; fix `following_gap` direction; add a follower predicate.
- Guard `_project_speeds` against zero/near-zero segments and v_max/v_min conflicts; make disjoint bound intersections return infeasible, not midpoint-optimal.
- Make constraint accumulation re-derive from the current state only (do not union side-gated old bounds).
- Add a per-rule constraint coverage manifest and a test that every hard violation has either a bound or a tested fallback.
- Re-evaluate `override_active` as a tested invariant.

**Expected effect:** Remaining residual safety; removes crashes and false feasibility; supports the "ASP as a bound compiler" claim. Latency neutral. Reviewer impact: high for safety correctness.

**Acceptance:** no `ZeroDivisionError`; no false `optimal` for disjoint bounds; 100% hard rule IDs have a bound or a documented, tested fallback; fixed obstacles fire in CARLA; side-aware correction.

### Track 5 — Honest agent/map/benchmark and CARLA protocol

**Why:** C6, H7-H12, Q7, Test gaps.

**Work:**
- Retain partial-horizon agents with validity masks; risk-order the 20-agent cap; use nearest-first 32 lanes; report missed agents/lanes.
- Use `pred_agents` in window evaluation or explicitly label the evaluation as tracked-agent-only; pass lights/zones/intent when available.
- Report `newly_fixed_of_unsafe` and agent-bearing/dense rates; add cluster CIs; disclose zero-agent windows.
- Add a 0.5 s swept/interval collision check; report inter-step risk.
- Build a neural CARLA arm with static props, curvature-aware controller/feedforward, lidar2img calibration reprojection test, and a proper 2 s/0.5 s status handling; or keep the explicit lane-plan/OOD fence in the abstract.
- Report CARLA per-run, not `violations_per_mile` aggregate; separate wall-cap holds from route completion.
- Add git SHA/checkpoint hash/dependency versions to every JSON; pin the environment.

**Expected effect:** Metric credibility; no direct fix-rate lift; prevents the 0.85/0.60/0.50 overstatements. Reviewer impact: high.

**Acceptance:** every headline table has an agent-present denominator; zero-agent windows disclosed; dense-interaction window rate; CARLA static pole included or the claim fenced; artifacts reproducible from a stamped SHA.

### Suggested execution order

1. Track 1 (frames/anchors/horizon) — re-baseline before any optimization.
2. Track 3 (lane graph/corridor) — make the bounds real.
3. Track 2 (true Frenet QP) — solve with real bounds.
4. Track 4 (coverage/numerics) — close the residual classes.
5. Track 5 (agents/benchmark/CARLA) — report honestly and validate behavior.

Track 2 before Track 3 is tempting, but without real lane bounds/anchors the QP will keep solving the wrong geometry; the lane graph is the constraint foundation.

---

## 7. Verification Appendix

### 7.1 Commands executed (read-only)

```text
python -m pytest tests/test_checker.py tests/test_checker_edges.py \
  tests/test_constraint_emission.py tests/test_corrector.py \
  tests/test_evaluation.py tests/test_lane_index.py \
  tests/test_mode_selector.py tests/test_qp_feasibility.py \
  tests/test_rules.py tests/test_t2_coverage.py \
  tests/test_data_loader.py tests/test_performance.py \
  tests/test_scaleout.py -q
# 161 passed in 18.36 s

python -m pytest --collect-only -q
# 181 tests collected

python -m pytest tests/test_all.py tests/test_pipeline.py \
  tests/test_sparse_drive.py -q
# 20 passed
```

CPU-only probes (not committed): warm context checker/corrector traces, lidar→ego transform with per-scene calibration, lane axis-alignment census, zero-agent/window statistics, T0 re-anchoring checks, pure-QP-vs-fallback checks, v_max/v_min zero-division reproduction, abort-strategy shift measurement, Frenet budget sweep (4 vs 100 vs off).

### 7.2 What was not verified

- No live model inference (no `torch`); the SparseDrive frame conclusion uses the upstream converter, the raw LIDAR calibration, the stored warm predictions vs GT, and the CARLA axis documentation.
- No live nuScenes extraction (no devkit); map/agent counts come from the frozen dumps. The exact effect of the 32-lane cap on the specific ego lane could not be re-extracted, but 50/80 windows at the cap and warm1's 3.98 m nearest-centerline distance are strong evidence.
- No CARLA server; CARLA findings use the frozen run JSON and code inspection.
- No frozen artifact was overwritten; the only new file is this report.

### 7.3 Artifact/ledger note

The audit found the repository's documentation generally candid about limitations (mini-only, lane-engine CARLA, no road-type limits, no signal facts), but the abstraction/naming layer overstates maturity in four places: "QP", "63 rules", "73/73", and "fix rate". Those four are the ones a reviewer will check first; they should be corrected before any new optimization work is presented.

---

*End of report.*
