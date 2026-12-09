# Corrector Stack — Combined Audit, Remediation, and TODO

> Single combined record of the two prior audits:
> `corrector.md` (descriptive audit) and
> `comprehensive_corrector_bug_audit_and_remediation.md` (audit +
> proposed remediation). The descriptive claims are preserved; the
> remediation material is merged into the same defect sections.
>
> The original documents used different bug numbering. The mapping is:
>
> | Unified ID | `corrector.md` | `comprehensive_...md` |
> |---|---|---|
> | D1 range constraints dropped | Bug 1 | Bug 1 |
> | D2 threat-centered bounds | Bug 2 | Bug 2 |
> | D3 disjoint intersections / range projection | Bug 3 | Bug 3 |
> | D4 acceleration timestep off-by-one | — | Bug 4 |
> | D5 period-1-only stagnation | Bug 4 | Bug 5 (part A) |
> | D6 non-rigid safe-following tail | — | Bug 5 (part B) |
> | D7 redundant per-iteration map/agent work | Bug 5 | Bug 5 (part C) |
>
> Status: this document proposes changes only. None of the fixes below
> have been applied. No tests, simulations, training, or CARLA runs were
> executed for the original audits.

## Scope and conventions

- Target files: `src/checker.py`, `src/constraint_optimizer.py`,
  `src/corrector.py`, and the rule files named per defect.
- Positions are meters in Python and integer centimeters (x100) in ASP
  (`checker.SCALE_FACTOR = 100`).
- Timesteps are `T = 0..5` at `STEP_DT = 1.0 s`.
- Trajectories are ego-frame `(T, 2)`, x forward, y left.
- Evidence labels: **VERIFIED** = confirmed by direct code inspection
  with file/line citations; **INFERRED** = logical consequence of
  verified mechanics; **UNVERIFIED** = magnitude or frequency not
  measured in the audit.

## Executive summary

Across the four evaluation protocols (`qp_ablation.json`,
`qp_sweep.json`, `calibration_qp.json`, `replay_warm_qp.json`), the
ASP-constrained projected-gradient corrector (`CorrectorQP`) is stuck
at fix-rate parity with the heuristic corrector:

- `0.375 = 0.375` on the frozen 8-unsafe-scene dump;
- `0.50 = 0.50` on warm calibration and warm tracked replay;
- pure-QP edge is latency on lane cases, not fix rate;
- corrector latency is 2.5-8.7 s.

The audits attribute this ceiling to seven interacting defects. The
first one is load-bearing: P-23 Increment 3 emits range constraints
that never reach the optimizer, so the recorded "emission coverage"
conclusion is not trustworthy until the parser path is fixed.

---

# Part I — Combined defect documentation

## D1. Range constraints emitted by Clingo are silently discarded

### What it is

`TrajectoryChecker._shown_atom_to_dict` handles the constraint families
`constraint_v_max` / `constraint_v_min` / `constraint_a_max` (arity 3),
`constraint_x_bounds` / `constraint_y_bounds` (arity 4), and
`constraint_lane_center` (arity 3), but has no branch for
`constraint_x_bounds_range` or `constraint_y_bounds_range` (arity 5).
Range atoms fall through every branch and reach the terminal
`return None`, so they never become constraint dicts and never reach
`_group_constraints`, `_filter_bounds`, or `ConstraintOptimizer.solve`.

The downstream consumer already expects ranges:
`_group_constraints` initializes `x_bounds_range` and `y_bounds_range`
and parses them into `(t0, t1, min, max)`. The solver-side `#show` block
declares both families. The parser between them does not implement the
5-argument shape.

### How it affects the system

- Every range constraint emitted by any rule is lost before
  optimization. The only current range emitter is R4.1-range in
  `rules/collision_avoidance.lp`.
- P-23 Increment 3 added range emission, range grouping, range indexing,
  and range projection, but the live `check(include_constraints=True)`
  path delivers no range entries to any of that code.
- The ablation filter compounds the loss: `CorrectorQP._filter_bounds`
  with `bounds='caps'` keeps only `{v_max, v_min, a_max}` and with
  `bounds='boxes'` keeps only `{x_bounds, y_bounds, lane_center}`. Range
  keys are dropped in ablation modes even independently of the parser.
- The `check()` docstring documents only the six non-range families, so
  the documented contract, the `#show` block, and `_group_constraints`
  disagree.

### Where it lives

- Parser gap: `src/checker.py:331-433`
  (`_shown_atom_to_dict`); constraint branches at `:347-371`; terminal
  fallthrough at `:433`.
- Consumer expecting ranges: `src/checker.py:436-471`
  (`_group_constraints`); range branch at `:464-468`; grouped keys at
  `:447-451`.
- Ablation filter dropping ranges: `src/corrector.py:655-667`
  (`_filter_bounds`); keep-sets at `:665-666`.
- Live call path depending on the parser:
  `src/corrector.py:694-695` (`check(..., include_constraints=True)`).
- Sole range emitter: `rules/collision_avoidance.lp:45-56`
  (`constraint_y_bounds_range/5` with `#min`/`#max`).
- Solver declarations: `rules/helpers.lp:266-267`.
- Stale contract documentation: `src/checker.py:178-190`.

### Evidence and analysis

VERIFIED: producer (`rules` + `#show`) and consumer (`_group_constraints`
+ `_index_range`) agree on the 5-argument shape; only the intermediary
parser implements the 3- and 4-argument shapes.

VERIFIED by repository-wide grep: `constraint_x_bounds_range/5` is
declared and consumable but no rule emits it. Only
`constraint_y_bounds_range` has an emitter. The y-family is
emitted-but-dropped; the x-family is declared-and-consumable-but-
unemitted.

INFERRED: P-23 Increment 3 measurements exercised the range optimizer
only if ranges arrived by another path; no such path exists in the live
`check(include_constraints=True)` path. Whether the parser gap existed
when the frozen P-23 artifacts were produced is a version-history
question, not a current-code question; current code cannot deliver
ranges through the live path.

---

## D2. Threat-centered bounds combined with inside-clip projection

### What it is

Several ASP rules emit `constraint_x_bounds` / `constraint_y_bounds`
boxes centered on the threat or obstacle, e.g. `[Y2 - MinL, Y2 + MinL]`
or `[X2 - 500, X2 + 500]`. `ConstraintOptimizer._clip_boxes` treats a
bound as an allowed inclusion region and clips the ego point *inside*
`[lo, hi]`. A bound centered on a threat therefore defines the threat's
own neighborhood as allowed.

Separately, `_index_box` detects any run of three or more consecutive
`y_bounds` with linearly moving centers as a "moving box", and
`_project_moving_boxes` rigid-shifts the ego segment to stay within
`half_width` of that moving center. When the centers track a moving
threat, the projection follows the threat's corridor.

### How it affects the system

- INFERRED: on scenes where a threat-centered bound is active, the QP
  step moves ego toward, not away from, the threat's lateral or
  longitudinal neighborhood, because the feasible set names that
  neighborhood as allowed.
- INFERRED: the moving-box coupling amplifies the effect across time;
  instead of one timestep's misdirected clip, the rigid-segment
  projection carries the threat-tracking offset across the whole
  `[t0, t1]` window.
- VERIFIED: rules already converted to one-sided hold-back form are not
  subject to this defect. Lane-corridor bounds centered on the lane are
  correct usage.
- The repository's own S17 record documents the attractor phenomenon for
  the already-converted rules: the comment at
  `rules/collision_avoidance.lp:66-72` states that a box centered on the
  threat is an attractor for a closest-point optimizer, not a repeller.

### Threat-centered emitters (VERIFIED by reading each rule body)

| # | Location | Bound shape | Midpoint tracks | Defect instance? |
|---|---|---|---|---|
| 1 | `collision_avoidance.lp:34` (R4.1) | `[Y2-MinL, Y2+MinL]` | threat lateral `Y2` | Yes |
| 2 | `collision_avoidance.lp:45-56` (R4.1 range) | `[YMin-MinL, YMax+MinL]` over `[T0,T1]` | threat y-range envelope | Range-family; lost by D1 |
| 3 | `collision_avoidance.lp:73-82` (R4.2) | one-sided `+/-1000000` half-spaces | threat side via signed gap | No (converted precedent) |
| 4 | `collision_avoidance.lp:120` (R4.5) | `[Y2-150, Y2+150]` | converging agent `Y2` | Yes |
| 5 | `collision_avoidance.lp:133-138` (default) | `[X2+/-500]`, `[Y2+/-500]` | any agent within 5 m | Yes |
| 6 | `predictive_safety.lp:55-62` (R13.1) | `[X2+/-500]`, `[Y2+/-500]` | predicted agent position | Yes |
| 7 | `overtaking.lp:75` (R8.4) | `[Y2-MinL, Y2+MinL]` | overtaken party `Y2` | Yes |
| 8 | `emergency.lp:64` (R11.4) | `[Y-300, Y+300]` | worker position `Y` | Yes (worker-centered) |
| 9 | `lane_discipline.lp:59-85` (R2.x) | lane-width boxes | lane geometry | No (corridor-centered) |

Naming subtlety: in `emergency.lp:64-67` the variables are
`worker(W, T, X, Y)` and `pos(ego, T, Xe, Ye)`, so `Y` is the worker
position and ego is `Ye`. The bound is worker-centered, structurally
the same defect class even though the variable is spelled `Y` rather
than `Y2`.

### Where it lives

- Projection semantics: `src/constraint_optimizer.py:316-329`
  (`_clip_boxes`; inside-clip at `:324-325` and `:328-329`);
  `:156-227` (`_index_box`; moving-box detection at `:184-227`);
  `:352-384` (`_project_moving_boxes`; feasible-offset interval at
  `:379-380`, rigid application at `:384`).
- Emitters listed in the table above.
- Pinning tests: `tests/test_constraint_emission.py:126`
  (`test_constraint_collision_default`) and `:193`
  (`test_constraint_predicted_collision`).

### Evidence and analysis

VERIFIED: `_clip_boxes` uses `min(max(work[t], lo), hi)` for both axes,
each guarded by `if lo <= hi`. `_index_box` stores raw per-timestep
boxes and separately detects exact linear center motion over
consecutive timesteps (tolerance `1e-6`). `_project_moving_boxes`
computes offsets from interpolated centers, intersects the feasible
constant-shift interval, and applies its midpoint.

The defect is an interaction between two individually coherent layers:
rules that name the threat neighborhood, and a projector that treats
named neighborhoods as feasible. With lane geometry this is corridor
tracking; with linearly moving threat clearances it is threat tracking.

The S17 one-sided conversion is documented in-tree at
`collision_avoidance.lp:66-72` and mirrored in `following_behavior.lp`
and `complex_interactions.lp`. The R13.2/R13.3/R13.4 exemption comment
at `predictive_safety.lp:63-67` shows the project is aware that
emitting a second bound from the same geometry double-constrains a
timestep. The unconverted threat-centered bounds are the inconsistent
remainder.

---

## D3. Conflicting-bound accumulation produces empty intersections

### What it is

`_index_box` and `_index_range` merge multiple bounds covering the same
timestep by intersection (`max` of lower bounds, `min` of upper bounds)
with no emptiness check. When two bounds conflict, the merged entry
satisfies `lo > hi`.

Downstream:

- `_clip_boxes` skips `lo > hi` entries (no-op);
- `_jointly_feasible` tests the point against both `lo` and `hi`; when
  `lo > hi + 2 * tol_m`, no real number can satisfy both inequalities,
  so it returns `False` unconditionally.

The optimizer then runs all inner/outer iterations and reports
`status = 'projection_cycle'`.

`_project_ranges` has three additional flaws:

1. It includes pinned `T=0` in the window when `t0 = 0` computes the
   shift, even though only `range(max(1, t0), ...)` is shifted.
2. `_index_range` stores the same `(t0, t1, lo, hi)` under every key in
   the window, so the projection loop re-applies the same window
   `(t1 - t0 + 1)` times per inner loop.
3. If the trajectory span across `[t0, t1]` is wider than `hi - lo`,
   `_project_ranges` does nothing instead of clamping individual points
   into `[lo, hi]`, so `_jointly_feasible` still fails.

### How it affects the system

- INFERRED: any scene that accumulates conflicting bounds across
  `CorrectorQP` rounds can enter a state where the inner joint loop
  cannot report success regardless of iteration count. The session
  record for scene 8 (fails at 3, 5, and 10 rounds) is consistent with
  this mechanism; the correspondence is INFERRED, not re-measured.
- The failure is silent in the sense that the optimizer returns an
  honest `projection_cycle` status, but the cause (empty intersection
  of named bounds versus genuine scene infeasibility) is not
  distinguished in the returned info.
- D2 and D3 interact: threat-centered bounds that disagree with
  lane-corridor bounds at the same timestep are a natural source of
  conflicting pairs.

### Where it lives

- Merge without emptiness check (box):
  `constraint_optimizer.py:178-182` — `out[t] = (max(plo, lo_m),
  min(phi, hi_m))`.
- Merge without emptiness check (range):
  `constraint_optimizer.py:246-250`.
- Skip-on-empty: `constraint_optimizer.py:322-329` (`_clip_boxes`;
  `if lo <= hi` guards at `:324` and `:328`).
- Unconditional-false-on-empty: `constraint_optimizer.py:268-301`
  (`_jointly_feasible`; x-bounds at `:286-289`, y-bounds at `:290-293`,
  y-ranges at `:294-297`, x-ranges at `:298-301`).
- Status reporting: `constraint_optimizer.py:70` and `:147`.
- Accumulation source: `src/corrector.py:703-709`.
- Adjacent harmless duplicate swap: `constraint_optimizer.py:171-177`.

### Evidence and analysis

VERIFIED minimal construction: at timestep `t`, a lane corridor
`(0.0, 4.0)` and a threat-clearance bound `(5.0, 7.0)` intersect to
`(5.0, 4.0)`, i.e. `lo > hi`.

- `_clip_boxes` leaves `work[t, 1]` untouched.
- `_jointly_feasible` evaluates `work[t,1] < 5.0 - tol` or
  `work[t,1] > 4.0 + tol`; at least one disjunct holds for every real
  number when `lo > hi + 2*tol`, so it returns `False` forever.
- The joint loop (default 5) and outer loop (50) repeat the verdict;
  `status = projection_cycle`.
- Increasing `max_rounds` cannot escape because the merged entry
  persists in `accum` across rounds.

VERIFIED asymmetry: the clip layer treats an empty intersection as "no
constraint" (skip), while the feasibility layer treats it as
"unsatisfiable" (unconditional `False`). Either behavior alone would be
defensible; their combination guarantees non-convergence.

Tolerance interaction: feasibility admits `tol_m` slack on each side.
Empty intersections with `hi < lo <= hi + 2*tol_m` remain satisfiable.
The unconditional-failure regime begins strictly at
`lo > hi + 2*tol_m`, so the trigger threshold is a function of
`feas_tol_cm`.

Accumulation context: `corrector.py:703-709` unions per-round bounds
(tightest box / minimum cap) to cure the "whack-a-mole" regression where
replacing bounds let a later round undo an earlier fix. Tightening by
intersection is sound only while intersections are non-empty; the
defect is the missing non-emptiness guard.

---

## D4. Acceleration timestep off-by-one defeats `override_active`

### What it is

In `rules/helpers.lp`, `velocity(V, T)` is
`pos(V, T) - pos(V, T-1)`. In `rules/comfort_quality.lp`,
`constraint_a_max(ego, T, Limit)` bounds the velocity change between
`T` and `T+1`, i.e. `||v(T+1) - v(T)||`.

`_clamp_accel` and `_jointly_feasible` compute
`dv = (work[t] - work[t-1]) - (work[t-1] - work[t-2])`, which is the
acceleration at ASP timestep `t-1`, not `t`. They then look up
`cap = a_max.get(t, a_max.get(t-1, None))`. Preferring key `t` applies
timestep `t`'s comfort limit to timestep `t-1`'s maneuver.

### How it affects the system

- If a critical rule fires at `T = 1` and activates
  `override_active(ego, 1)`, ASP suppresses `constraint_a_max` at
  `T = 1`, allowing hard emergency braking between `v(1)` and `v(2)`
  (loop index `t = 2`).
- If no critical violation fires at `T = 2`, ASP emits
  `constraint_a_max(ego, 2, 300)`.
- At loop index `t = 2`, `a_max.get(2, ...)` retrieves `a_max[2]` and
  clamps `dv = v(2) - v(1)` to the comfort bound, nullifying
  `override_active(ego, 1)` and preventing the emergency stop.

### Where it lives

- `rules/helpers.lp:28-30` (`velocity/4`).
- `rules/comfort_quality.lp:11-18` (`override_active/2`), `:24-34`
  (`excess_accel` / `excess_decel`), `:74-82`
  (`constraint_a_max/3`).
- `src/constraint_optimizer.py:311` (`_jointly_feasible`) and `:431`
  (`_clamp_accel`).

---

## D5. Stagnation detection recognizes only period-1 repetition

### What it is

`TrajectoryCorrector.correct` detects stagnation by comparing the
current iteration's hard-violation signature against the single
immediately preceding signature (`sig == last_sig`, counting to
`stagnant >= 3`). This recognizes only period-1 repetition (iteration
`k` reproducing iteration `k-1`'s exact violation set). A period-2
oscillation (`A -> B -> A -> B`) never satisfies the equality, so the
counter resets every iteration and the break never fires.

### How it affects the system

- In multi-agent scenes the heuristic can alternate between two
  incompatible repairs. For example, iteration 1 reports
  `collision_avoidance` and `_correct_collision` shifts the tail
  laterally, pushing ego out of lane; iteration 2 reports
  `lane_keeping` and `_correct_lane_keeping` snaps the plan back to the
  centerline, recreating the collision finding.
- Because the violation sets strictly alternate, `sig == last_sig` is
  `False` on every step. The loop runs until per-group caps
  (`group_cap`, default 40) are exhausted: on the order of dozens of
  iterations, each performing a full `checker.check` (fresh
  `clingo.Control`, full fact build, ground, solve).
- Worst-case latency is consistent with, but not proven equal to, the
  measured corrector means in the frozen artifacts (heuristic 2562 ms
  on warm calibration, 6747-8714 ms on tracked replay).
- The defect is bounded, not unbounded: `max_iterations` (default 100),
  per-group `group_cap`, the dirty-set snapshot guard, and the terminal
  `on_failure` contract still apply. It converts an early-exit
  opportunity into cap-exhaustion latency; it does not cause
  non-termination.

### Where it lives

- Loop state and signature: `src/corrector.py:163-169`
  (`group_counts`, `group_cap` default 40, `stagnant = 0`,
  `last_sig = None`).
- Period-1-only comparison: `src/corrector.py:192-201`.
- Per-iteration solve: `src/corrector.py:171-173`.
- Churn bounds: `src/corrector.py:203-228`.
- Terminal contract: `src/corrector.py:230-258`.
- Canonical oscillation pair: `_correct_collision` (rigid tail lateral
  shift) and `_correct_lane_keeping` (centerline projection), dispatched
  via `strategy_for` from `src/correction_strategies.py`.

### Evidence and analysis

VERIFIED: `sig` is a `frozenset` of
`(rule, vehicle, vehicle2, time)` over hard violations; warnings and
`late_signal` are excluded. Set semantics mean intra-set ordering and
duplicates are invisible, which is correct for repetition detection but
also means two iterations with the same rules at the same timesteps and
vehicles compare equal even if the trajectory moved. The detector
watches the finding sequence, not plan progress.

- Period-1 (`A -> A -> A -> A`) fires the break at the fourth
  consecutive identical signature.
- Period-2 (`A -> B -> A -> B`) yields comparisons `B != A, A != B,
  ...`, so the counter is permanently 0.
- Period-3 and higher behave identically.

The detector's recall is exactly the period-1 class; all higher periods
are missed by construction. Whether production scenes predominantly
exhibit period-2 versus higher periods or non-cyclic churn is
UNVERIFIED; no iteration traces were collected.

Existing tests: `test_group_cap_bounds_churn`
(`tests/test_corrector.py:178-187`, `group_cap=3`,
`max_iterations=30`) documents ping-pong awareness and bounds it by
caps rather than cycle detection. `test_stagnation_breaks_early`
(`:233-244`) pins the period-1 break using a `group_cap=0` fixture.

Cost model: each non-breaking iteration pays one full `check()`:
fresh `clingo.Control`, rule load, all fact builders, flush + ground,
solve + shown-atom scan. With two alternating groups at `group_cap=40`,
up to ~80 strategy applications interleave with ~80 solves.

---

## D6. `_correct_safe_following` does not move the downstream tail

### What it is

`_correct_safe_following` scales only `trajectory[t]` toward
`trajectory[t-1]` while leaving `trajectory[t+1:]` at their original
forward positions. The distance between `t` and `t+1` therefore
increases by `0.3 * ||p_t - p_{t-1}||`. On the next iteration, segment
`[t, t+1]` can violate `excess_accel`, `speed_limit`, or
`following_time` at `t+1`.

Contrast `_correct_speed_limit`, which scales the tail from `t` onward.

### Where it lives

- `src/corrector.py:441-466` (`_correct_safe_following`).
- Comparison: `_correct_speed_limit` at `src/corrector.py:393-399`.

---

## D7. Loop-invariant map and agent facts are rebuilt every iteration

### What it is

`TrajectoryCorrector.correct` calls `checker.check(corrected, **kwargs)`
once per fixpoint iteration with the same `map_data` and the same
`other_vehicles` arrays; only the ego trajectory changes. `check()`
unconditionally rebuilds all facts on every call, including
`_add_map_data_to` (lane segments, widths, directions, intersections,
tiled crossings/walkways) and the other-vehicle portion of
`_add_lane_membership_to`, even though those inputs are loop-invariant.

### How it affects the system

- INFERRED: per-iteration cost carries a fixed overhead proportional to
  map-tile volume (hundreds of lane segments plus crossing/sidewalk
  tiles on real scenes) and to
  `n_vehicles x n_lanes x n_segments x T` point-segment distance work,
  repeated identically every iteration.
- UNVERIFIED: the exact fraction of per-iteration latency; no profiling
  was performed. Any quantitative speedup statement would require
  measurement.
- Correctness constraint: the invariant/variant partition is not clean
  at function level. `_add_lane_membership_to` iterates a single
  `vehtraj` dict containing both `ego` and `vehicle_i` entries, so ego
  membership (variant) and other-vehicle memberships (invariant) are
  computed in one fused loop. Proximity and derived-conflict builders
  take both ego and other-vehicle trajectories jointly.
- A cache keyed naively on object identity (`id(map_data)`) is unsound:
  ids can be reused after garbage collection, and in-place mutation does
  not change the id.

### Where it lives

- Iteration driver: `src/corrector.py:171-173`; final verification check
  at `:231`.
- Rebuild sequence: `src/checker.py:216-294`; fresh `Control` at `:218`,
  rule load at `:219`, ego facts at `:223`, other-vehicle facts at
  `:226-228`, proximity at `:240-244`, derived at `:249-250`, map at
  `:252-254`, lane membership at `:256-263`, lights at `:266-267`,
  zones at `:271`, pedestrians at `:274-275`, weather at `:278-279`,
  intent at `:282-283`, extras at `:286-294`, flush + ground at
  `:297-298`.
- Map builder: `src/checker.py:514+` (`_add_map_data_to`).
- Lane-membership builder: `src/checker.py:1236-1280+`.

### Evidence and analysis

VERIFIED invariant across corrector iterations: `other_vehicles`,
`map_data`, `traffic_lights`, `zones`, `pedestrians`, `weather`,
`ego_intent`, `extras`. Variant: the ego `trajectory`.

Consequences per builder:

- `_add_map_data_to`: fully invariant.
- `_add_trajectory_to` for `vehicle_i`: invariant; `ego`: variant.
- `_add_proximity_to` and `_add_derived_facts_to`: variant.
- `_add_lane_membership_to`: mixed; ego row variant, other rows
  invariant, fused loop.

Waste ratio for a run is `(N-1)/N` of the invariant slice, where `N` is
the iteration count including the final verification check. For
single-shot fixes the waste is negligible; for cap-exhaustion runs
(D5) it dominates fixed overhead.

Cache-soundness constraints: use value equality or content hashing of
`map_data` and `other_vehicles`, not object identity. Invalidation must
also cover `extras` text (which can carry `pos(` facts toggling
`use_asp_in_lane`) and `max_agent_range_m` (which changes
`_cull_agents` output for identical inputs). `check()` currently does
not mutate inputs, but that is an observed regularity, not a contracted
invariant; pin it with a test before relying on a cache.

D5 and D7 multiply: D5 inflates iteration count, D7 inflates
per-iteration fixed cost. The seconds-scale latency is plausibly the
product; the decomposition is UNVERIFIED.

---

# Part II — Remediation proposals

> These are the concrete changes from the comprehensive audit. Apply
> them in the TODO order at the end; do not weaken tests to make a
> change pass.

## R1. Fix D1: parse range atoms and retain them in the boxes family

In `TrajectoryChecker._shown_atom_to_dict`, add a branch for the
5-argument families:

```python
if name in ("constraint_x_bounds_range", "constraint_y_bounds_range"):
    if not include_constraints:
        return None
    if len(args) == 5:
        return {"rule": name, "vehicle": str(args[0]),
                "t0": args[1].number, "t1": args[2].number,
                "min": args[3].number, "max": args[4].number,
                "type": "constraint"}
    return None
```

In `CorrectorQP._filter_bounds`:

```python
keep = {
    'caps': {'v_max', 'v_min', 'a_max'},
    'boxes': {'x_bounds', 'y_bounds', 'x_bounds_range',
              'y_bounds_range', 'lane_center'},
}[bounds]
```

Update the `check()` constraint-schema docstring to include
`x_bounds_range` and `y_bounds_range`.

Add regression tests:

- a violating R4.1 scene yields `y_bounds_range` from
  `check(include_constraints=True)`;
- `bounds='boxes'` retains range keys;
- `ConstraintOptimizer.solve` receives and projects a range corridor.

## R2. Fix D2: convert threat-centered bounds to one-sided exclusions

Convert the seven threat-centered emitters in the table to signed
one-sided half-spaces gated on the ego side, matching the S17
convention (`+/-1000000` cm open side).

R4.1 example:

```asp
constraint_y_bounds(ego, T, Y2 + MinL, 1000000) :-
    pos(ego, T, X, Y), pos(V, T, X2, Y2), V != ego, Y >= Y2,
    pos(ego, T2, Xh, Yh), T2 == T + 1, time(T),
    min_lateral_clearance(MinL),
    HX = (Xh-X)/10, HY = (Yh-Y)/10, H2 = HX*HX + HY*HY, H2 > 0,
    DY = HY*((X2-X)/10) - HX*((Y2-Y)/10),
    ML = MinL/10, DY*DY < ML*ML*H2,
    longitudinal_overlap(ego, V, T).

constraint_y_bounds(ego, T, -1000000, Y2 - MinL) :-
    pos(ego, T, X, Y), pos(V, T, X2, Y2), V != ego, Y < Y2,
    pos(ego, T2, Xh, Yh), T2 == T + 1, time(T),
    min_lateral_clearance(MinL),
    HX = (Xh-X)/10, HY = (Yh-Y)/10, H2 = HX*HX + HY*HY, H2 > 0,
    DY = HY*((X2-X)/10) - HX*((Y2-Y)/10),
    ML = MinL/10, DY*DY < ML*ML*H2,
    longitudinal_overlap(ego, V, T).
```

Apply the same signed-side pattern to R4.1-range, R4.5, the default
collision rule, R13.1, R8.4, and R11.4 (worker-centered). Keep the
existing exact-emission tests or update them to the intended one-sided
tuples; do not delete the contract tests.

## R3. Fix D3: handle empty intersections and repair range projection

In `_index_box`:

- exclude one-sided half-space bounds (`hi_m - lo_m >= 100.0`) from
  `raw` so moving-box detection only tracks true two-sided corridors;
- when `max(plo, lo_m) > min(phi, hi_m)`, collapse to the midpoint
  `mid = 0.5 * (max(plo, lo_m) + min(phi, hi_m))` so `lo <= hi` always
  holds.

In `_index_range`: apply the same midpoint collapse.

In `_project_ranges`:

- deduplicate `(t0, t1)` windows;
- compute shifts strictly over `range(max(1, t0), min(t1+1, len(work)))`
  so pinned `T=0` is never included;
- if `lo_shift > hi_shift`, clamp each point in the window into
  `[lo, hi]` instead of doing nothing.

Add regression tests for the disjoint-intersection case and for a
trajectory span wider than the range.

## R4. Fix D4: look up the acceleration cap at `t-1`

In both `_jointly_feasible` and `_clamp_accel`:

```python
cap = a_max.get(t - 1, a_max.get(t, None))
```

The velocity change at loop index `t` occurs at ASP timestep `t-1`.
Preserve fallback to `a_max[t]` for synthetic unit tests. Add a test
where a critical rule at `T=1` must be allowed to brake hard despite a
comfort cap at `T=2`.

## R5. Fix D5: drift-aware periodic stagnation + tail-rigid lane keeping

Keep the original period-1 break (`sig == last_sig` three times), and
add a periodic signature/drift detector. Drift is
`max(abs(corrected - original))`; compare **cycle maxima**, not
adjacent steps, because drift fluctuates within a cycle:

```python
stagnation_cycles = params['stagnation_cycles']       # 3
max_drift_m = params['max_stagnation_drift_m']        # 10.0

window = drift_history[-(cycles + 1) * period:]
block_max = [max(window[k * period:(k + 1) * period])
             for k in range(cycles + 1)]
if period == 2:
    stalled = all(block_max[k] <= block_max[k + 1] + eps
                  for k in range(cycles))
else:  # period 3: scene-8 bounded cycles can still resolve
    stalled = all(block_max[k] < block_max[k + 1] - eps
                  for k in range(cycles))
break if stalled or drift_history[-1] >= max_drift_m
```

At the same time make `_correct_lane_keeping` tail-rigid:

```python
lane_center = self._resolve_lane_center(trajectory, t, **kwargs)
if t == 0:
    trajectory[0, 1] = lane_center
else:
    trajectory[t:, 1] += lane_center - trajectory[t, 1]
```

This removes the `+2,+4,+6` cumulative drift at the source; the
period-2 branch still catches a bounded 2-cycle (and the legacy
point-only strategy is pinned by a subclass regression test). Period-3
bounded cycles are intentionally allowed to keep resolving because
scene 8 shows they can still converge; only growing drift or the 10 m
cap cuts them.

## R6. Fix D6: scale the whole tail in safe-following

```python
scale = float(self.params['follow_scale'])
base_x = trajectory[t - 1, 0]
base_y = trajectory[t - 1, 1]
for t2 in range(t, len(trajectory)):
    trajectory[t2, 0] = base_x + (trajectory[t2, 0] - base_x) * scale
    trajectory[t2, 1] = base_y + (trajectory[t2, 1] - base_y) * scale
```

This matches `_correct_speed_limit` and avoids manufacturing a
downstream speed spike.

## R7. Fix D7: cache invariant facts soundly

Preferred design: cache the map-fact block and the other-vehicle
lane-membership rows using a content key (hash of the relevant
`map_data` / `other_vehicles` content), recompute only the ego row per
iteration, and invalidate on `extras` text or `max_agent_range_m`
changes. Do not key on `id()`. If a sound cache is not implemented,
treat this as a documented latency limitation rather than adding an
unsound shortcut.

---

# Part III — Verification checklist

| Area | Check |
|---|---|
| D1 | `pytest tests/test_constraint_emission.py tests/test_qp_feasibility.py`; range atoms visible end-to-end |
| D2 | `pytest tests/test_constraint_emission.py`; exact one-sided tuples, centered boxes absent |
| D3 | `pytest tests/test_qp_feasibility.py`; disjoint intersection no longer locks `projection_cycle`; range window tests |
| D4 | `pytest tests/test_qp_feasibility.py tests/test_rules.py`; override_active emergency braking preserved |
| D5 | `pytest tests/test_corrector.py`; period-1 break, period-2 bounded/divergent drift, lane-tail shape |
| D6 | `pytest tests/test_corrector.py`; no `[t, t+1]` speed spike |
| D7 | `pytest tests/test_performance.py`; cache correctness + latency |
| Full suite | `pytest` from `asp-safety/`; currently 134 green |
| Lint | `flake8` with the repo's `--max-line-length=90` setting on touched Python files |
| Evidence | Re-run `experiments/ablate_corrector.py`; write a new P-23 artifact, do not overwrite frozen JSONs |

---

# Part IV — TODO list

## P0 — unblock the P-23 measurement

- [x] **D1.1** Add the arity-5 range parser branch to
      `TrajectoryChecker._shown_atom_to_dict`.
- [x] **D1.2** Add `x_bounds_range` / `y_bounds_range` to
      `CorrectorQP._filter_bounds['boxes']`.
- [x] **D1.3** Update the `check()` constraint-schema docstring.
- [x] **D1.4** Add range end-to-end regression tests (emission,
      filtering, optimizer consumption).
- [x] **D1.5** Re-run the frozen P-23 protocol and record a new artifact
      (for example `qp_ablation_p23_parserfix.json`); compare fix rate
      and latency against 0.375.
- [x] **D1.6** Decide from the result whether the "emission coverage"
      diagnosis stands, and update the P-23 ledger honestly.

## P1 — correctness

- [x] **D4.1** Change both acceleration cap lookups to
      `a_max.get(t - 1, a_max.get(t, None))`.
- [x] **D4.2** Add the override-active emergency-braking regression test.
- [x] **D5.1** Replace period-1 stagnation with the repeated-signature
      counter.
- [x] **D5.2** Add a period-2 oscillation regression test; keep the
      period-1 test green.
- [x] **D6.1** Scale the full tail in `_correct_safe_following`.
- [x] **D6.2** Add a test that no `[t, t+1]` speed spike is created.

## P2 — rule/optimizer semantics

- [x] **D2.1** Convert R4.1 and R4.1-range to signed one-sided bounds.
- [x] **D2.2** Convert R4.5, default collision, R13.1, R8.4, and R11.4.
- [x] **D2.3** Update exact-emission tests to the intended one-sided
      tuples; assert centered boxes are absent.
- [x] **D3.1** Add midpoint collapse for empty box/range intersections.
- [x] **D3.2** Exclude one-sided half-spaces from moving-box detection.
- [x] **D3.3** Fix `_project_ranges` window deduplication, T=0
      exclusion, and per-point clamp fallback.
- [x] **D3.4** Add disjoint-intersection and wide-span range tests.

## P3 — latency

- [x] **D7.1** Design a content-keyed invariant-fact cache; document
      invalidation for `extras` and `max_agent_range_m`.
- [x] **D7.2** Implement and test cache correctness, or record a
      documented latency limitation if deferred.
- [x] **D7.3** Re-measure corrector latency on the frozen dump and warm
      replay protocols.

## P4 — verification and reporting

- [x] **V1** Run the full suite; 134 tests green (122 + 12 new).
- [x] **V2** Run flake8 on touched Python files (run; full-file
      pre-existing W293/E12x/E402 debt remains, new code clean at 90
      columns; syntax/undefined-name gate clean).
- [x] **V3** Confirm no frozen JSON or existing test was weakened;
      create dated artifacts for new measurements.
- [x] **V4** Update `docs/rule_divergences.md`,
      `docs/implementation_plan_p23.md`, and the P-23 audit ledger with
      measured outcomes (positive or null).

---

## Implementation closeout — 2026-10-28

All D1-D7 items above are implemented and covered by tests.

- D1: range parser + boxes-family filter + docstring + three
  end-to-end tests. Range atoms now reach `ConstraintOptimizer`.
- D4: acceleration cap lookup now uses `a_max[t-1]` with a direct
  `_jointly_feasible`/`_clamp_accel` regression.
- D5: period-1 keeps the original consecutive-signature break; a
  period-2/3 detector compares **cycle-maximum drift** at stride `p`.
  Period-2 bounded/divergent cycles break; period-3 bounded cycles are
  allowed to keep resolving (scene-8 evidence). `_correct_lane_keeping`
  is now tail-rigid, removing the cumulative `+2,+4,+6` drift at the
  source. New tests cover lane-tail shape, stride alignment, a legacy
  point-only divergent subclass, and the existing period-1 fixture.
- D6: `_correct_safe_following` scales the whole tail.
- D2: all seven threat-centered emitters converted to signed one-sided
  bounds; shared conflict predicates keep the bare-check budget under
  50 ms. Exact one-sided tuples are asserted.
- D3: empty box/range intersections collapse to the midpoint;
  one-sided half-spaces are excluded from moving-box detection;
  `_project_ranges` deduplicates windows, excludes pinned T=0, and
  clamps per point on a too-wide span.
- D7: map facts and background-agent lane facts use one-entry
  content-keyed caches (`_stable_hash`, never `id()`); ego membership
  stays variant. A mutation-invalidation test covers the cache.
- Verification: `pytest` **134 passed**; `tests/test_all.py` 7/7;
  bare check budget back under 50 ms after sharing conflict bodies.
- P-23 evidence: `experiments/qp_ablation_p23_parserfix.json` and
  `experiments/qp_ablation_p23_d5.json` — heuristic 0.375 = QP 0.375
  on the 8 unsafe scenes (same three pure fixes); the parser fix does
  not change the aggregate rate, so the emission-coverage diagnosis
  stands, now with range atoms actually reaching the optimizer.
- Scene 8 (bounded period-3 cycle) still fixes under both engines;
  the period-2 bounded/divergent branch and the legacy point-only
  regression are covered without cutting scene 8 short.
- Lint: full-file flake8 still reports pre-existing style debt
  (W293/E12x/E402 and existing long lines); the new code was checked
  against the repo's 90-column limit. Do not weaken the lint gate;
  clean the pre-existing debt separately.

`V4` is closed: `docs/rule_divergences.md`, the P-23 plan, and
`session.md` S29 carry the measured outcome.

---

# S34 — Approved Execution Plan (post-S33 latency and activation)

> **Status: APPROVED 2026-11-02. Phase 0 SHIPPED 2026-11-09.
> Phase 1 SHIPPED 2026-11-09 (two-pattern gate + LaneIndex).
> Phase 2 SHIPPED 2026-11-09 (scale-out flags, bootstrap CIs,
> paper/SLR sync; trainval data-blocked). Phase 3 CLOSED 2026-11-09 as
> a measured NULL (parse share 11-16% < the 30% kill criterion; no
> code). Phase 4 CLOSED 2026-11-10 with an explicit OOD fence
> (nav-command lever measured; neural closed-loop still fails).**
>
> **Scope.** Six approved work items after S33 (144 green tests):
> (1) early uncorrectable-scene gate, (2) Clingo multi-shot spike,
> (3) vectorized LaneIndex membership, (4) CARLA neural-planner OOD
> diagnostic, (5) scale-out evaluation + bootstrap CIs, (6) paper/SLR
> synchronization.
>
> **Work-package naming.** Artifacts use the `s34` suffix. The ledger
> session is **S34** because S33 already denotes the 2026-11-02
> latency/activation session whose artifacts are suffixed `s32`.
>
> **No frozen artifact may be overwritten.** New measurements go to
> dated `*_s34.*` files only.

## 0. Locked decisions (from plan review)

1. **Trace plumbing uses opt-in constructor flags**, matching the
   established `revalidate=True` / `last_stats` pattern:
   - `TrajectoryChecker(..., profile: bool = False)` → `last_profile`.
   - `TrajectoryCorrector(..., record_trace: bool = False)` →
     `last_trace`.
   - `CorrectorQP(..., record_trace: bool = False)` → `last_trace`;
     the QP forwards `record_trace` to its heuristic fallback and tags
     fallback entries with `phase: "fallback"`.
   - Zero overhead when `False`; all timing calls guarded.
2. **Off-road gate ratio defaults to 3.0×** (more conservative).
   The 2.0× rows are logged in the calibration table. If 2.0× catches
   an additional true give-up scene with **zero** false positives on
   all fixed scenes, both rows are documented so the knee is visible.
   **Amended 2026-11-09:** the 1.0× row was added after LaneIndex
   measurements (fixed scenes ≤ 0.09; the off-road give-up is 1.14).
   1.0× catches the scene-1 give-up with zero fixed-set trips (GT and
   pred), so the calibrated default is **1.0×**; 2.0×/3.0× add
   nothing. See §3.5.
3. **Phase 0 runs both traces immediately**: frozen `trajs.json`
   (GPU-free) and warm tracked replay for `--scenes 6,7` (≈6 min GPU).
   Warm scene 6 is a fixed 72-check convergence; cold-dump scene 6 is
   a give-up. Both traces are needed before touching Phase 1 code.
4. **Multi-shot is measure-or-prove, not implement-by-default.**
   `ctrl.add` parsing is only ≈2–5 ms; if Phase 0 confirms that,
   Phase 3 closes with a documented proof and timing breakdown, with
   no `#external` plumbing.
5. **Sequencing is fixed:**
   Phase 0 (profiling) → Phase 1 (LaneIndex + early gate) →
   Phase 2 (scale/CIs + paper sync) → Phase 3 (multi-shot spike) →
   Phase 4 (CARLA OOD).
6. **QP trace must be one merged timeline.** When `CorrectorQP`
   forwards `record_trace=True` (and `early_gate_enabled`) to its
   internal `TrajectoryCorrector` fallback, it must copy/merge
   `fallback.last_trace` entries into `self.last_trace` before
   returning, preserving `phase: "fallback"` tags (and the QP round
   entries). A single inspection of `qp.last_trace` must show the full
   round-to-fallback timeline; no fallback trace may be dropped.
7. **Warm context dump is a first-class Phase 0/1 artifact.** During
   the Phase 0 warm trace (or the Phase 1 calibration if the trace is
   rerun), dump all 10 warm scenes' `(pred_traj, gt_traj, agents,
   map_data)` to a frozen `experiments/warm_contexts_s34.json`. All
   subsequent 2.0× vs 3.0× gate calibrations and LaneIndex parity
   checks must read this dump and run CPU-only in seconds, without
   re-invoking CUDA/SparseDrive.

## 1. Why the 400–700 ms warm target is not reachable by the gate alone

S33 warm tracked-replay heuristic corrector: 22,963 ms total over
10 scenes (mean 2,296 ms).

| Block | Total | Per-scene mean | Share |
|---|---:|---:|---:|
| Give-up scenes 0, 1, 4, 5 | 9,744 ms | 974 ms | 42% |
| Fixed scenes 6 + 7 | 11,298 ms | 1,130 ms | 49% |
| Other fixed scenes | 1,921 ms | 192 ms | 9% |

Scenes 6 and 7 spend 72 / 70 real checks each with only 1 memo hit.
An early gate on {0,1,4,5} can therefore lower the mean only to
≈1.3–1.4 s. Reaching 400–700 ms requires reducing per-check cost
(LaneIndex, possible multi-shot) or the iteration count of fixed
scenes 6/7 (strategy damping), not give-up pruning alone. QP has the
same shape (scenes 6/7 = 5.4 s / 6.4 s).

## 2. Phase 0 — Profiling and iteration trace

### 2.1 Code

- `src/checker.py:245` (`check()`): add `profile: bool = False` to
  `__init__` (`:99`); initialize `self.last_profile = {}`.
  Time these spans, guarded by `if self.profile`:
  - `parse_load`: `clingo.Control` creation + `_load_rules_to`;
  - `build_facts`: `_build_context_facts` + `facts.flush()`;
  - `ground`: `ctrl.ground([("base", [])])`;
  - `solve`: `_solve`;
  - `shown_scan`: shown-atom parsing inside `_solve`.
  Record `n_facts`, `n_shown`. No behavior change when off.
- `src/corrector.py:248` (`TrajectoryCorrector.correct`):
  add `record_trace: bool = False`; initialize `self.last_trace = []`.
  Per iteration/round append:
  ```text
  {
    "phase": "qp_round" | "fallback" | "heuristic",
    "iteration": int,
    "check_ms": float,
    "profile": {...},                # snapshot of checker.last_profile
    "rules": [str, ...],             # sorted hard finding names
    "times": [int, ...],
    "drift_m": float,
    "dirty_from": int | null,
    "groups": [
      {"group": str, "rule": str, "time": int, "delta_m": float}
    ]
  }
  ```
  Hooks: loop body around `_check_cached`, `_stagnation_break`, and
  `_apply_grouped` (`:493`), plus the group-count increment (`:526`).
- `src/corrector.py:842` / `:939` (`CorrectorQP`): same
  `record_trace` flag; capture per round:
  `{phase:"qp_round", round, solve_ms, status, constraint_counts,
    revalidate_ms, profile, residual_rules}`.
  On fallback, instantiate the internal `TrajectoryCorrector` with
  `record_trace=self.record_trace`, then **merge**
  `fallback.last_trace` into `self.last_trace` with every entry tagged
  `phase:"fallback"` (see §0.6). The merge happens before every return
  path, including the `on_failure='brake'` and `'raise'` terminal
  paths.

### 2.2 Harness

- `experiments/replay_eval.py` (`run_replay`, `:44`): add
  `--trace-out FILE` and `--dump-contexts FILE`; when set, construct
  the corrector with `record_trace=True`, store `last_trace` per
  scene, and dump `(pred_traj, gt_traj, agents, map_data)` for every
  evaluated scene. The Phase 0 warm run for `--scenes 6,7` writes
  both the trace and the 10-scene context dump required by §0.7.
- New `experiments/profile_iterations_s34.py`:
  - Frozen mode: read `experiments/trajs.json`, run scenes 6/7 with
    heuristic and QP (`max_rounds=3`, default fallback), trace on.
  - Warm mode: call the replay harness for `--scenes 6,7`, both
    engines, trace on; write the context dump for all 10 scenes.
  - Print and write `experiments/iteration_trace_s34.json`.

### 2.3 Outputs

- `experiments/iteration_trace_s34.json`
- `experiments/latency_breakdown_s34.md`
- `experiments/warm_contexts_s34.json` (10 scenes:
  `pred_traj`, `gt_traj`, `agents`, `map_data`, and the inference
  flags `inferred_map_attributes` / `inferred_traffic_lights`)

Per iteration: time split (parse/build/ground/solve/scan), top-3
strategy groups by application count and cumulative displacement,
group step sizes, dirty-tail resets.

### 2.4 Decision gate (must be recorded before Phase 1/3 code)

| Observation | Approved action |
|---|---|
| `parse_load < 5 ms` | Phase 3 closes with proof + numbers; no code |
| `build_facts > 25%` of check | Prioritize LaneIndex (Phase 1) |
| `ground + solve > 60%` | Multi-shot or iteration-count reduction is the only lever |
| Collision/lane groups take tiny repeated deltas on 6/7 | Prototype damped/gain-scheduled corrections; preserve fixed set |
| No factor > 40% | Ship LaneIndex + gate; document the residual honestly |

### 2.5 Tests and acceptance

- `tests/test_checker.py` / `test_checker_edges.py`:
  `test_checker_profile_records_breakdown` (keys present and > 0 when
  on; `last_profile == {}` when off).
- `tests/test_corrector.py`:
  `test_corrector_trace_records_iterations`,
  `test_corrector_trace_off_by_default`,
  `test_qp_trace_records_rounds_and_fallback`
  (fallback entries tagged `phase:"fallback"` and present in
  `qp.last_trace`, including the `on_failure='brake'` path).
- `tests/test_data_loader.py` / harness test:
  context-dump round-trip loads tensors/maps and reproduces a
  `checker.check()` verdict without CUDA.
- Acceptance: no behavior change; 144 tests green; perf budgets
  unchanged; trace disabled by default.

### 2.6 Closeout — SHIPPED 2026-11-09

- **Checker**: `TrajectoryChecker(profile=False)` records
  `last_profile` with `parse_load`, `build_facts`, `ground`, `solve`,
  `shown_scan` (ms; solve excludes the scan so the spans are additive),
  `n_facts` (non-empty fact lines) and `n_shown`. All timing calls are
  guarded; the default path is unchanged.
- **Heuristic corrector**: `TrajectoryCorrector(record_trace=False)`
  records `last_trace` entries
  `{phase, iteration, check_ms, memo, profile, rules, times, drift_m,
  dirty_from, groups, final}`. Memo-hit checks record `profile={}`
  (no fresh whole-catalog solve) and iteration numbering is 1-based
  after the iteration-0 state entry. Escape hatch: off by default.
- **QP corrector**: `CorrectorQP(record_trace=False)` records
  `{phase:"qp_round", round, solve_ms, status, constraint_counts,
  revalidate_ms, memo, profile, residual_rules}` and merges the
  heuristic fallback's entries into the same list tagged
  `phase:"fallback"` (with `original_phase`), including the
  `on_failure='brake'` terminal path (merge in `finally`).
- **Harness**: `replay_eval.py` gained `--trace-out` and
  `--dump-contexts`; `profile_iterations_s34.py` runs frozen
  (CPU-only) or warm (GPU) modes and writes
  `experiments/iteration_trace_s34.json` +
  `experiments/latency_breakdown_s34.md`. `data_loader` gained
  `build_context_dump` / `context_from_dump` (JSON-safe,
  CPU-only context replay).
- **Tests**: 149 passed (144 + 5: 1 checker profile, 3 corrector/QP
  trace, 1 context-dump round-trip).
- **Measured (frozen `trajs.json`, scenes 6/7)**:
  heuristic scene 6 gives up after 59 real checks (5 memo hits, mean
  62.6 ms/check); scene 7 fixes in 9 checks (82.5 ms). QP scene 6
  gives up after 62 checks; scene 7 fixes in 3 rounds. Span shares
  (heuristic): parse 15.9%, build 29.8%, ground 52.6%, solve 0.5%,
  shown 1.2%; 50,219 fact lines and 1,706 shown atoms total.
- **Decision gate**: `parse_load` is not < 5 ms; `build_facts` is
  > 25%, so **LaneIndex (Phase 1) is the approved priority**;
  `ground+solve` is < 60%, so the multi-shot spike is expected null
  (Phase 3 stays measure-or-prove); collision/lane groups carry large
  repeated deltas on scene 6 (longitudinal_clearance 27 applications /
  54 m, lane_keeping 17 / 176.7 m), so keep iteration-count damping as
  the secondary lever. No factor exceeds 60%.
- **Warm context artifact**: the 10-scene dump
  (`experiments/warm_contexts_s34.json`) was generated by the warm
  heuristic replay pass (L2 10.18, GT 0.30, pred 0.00, fixed 0.60,
  consistent with S33). CPU-only tracing from that dump for scenes
  6/7 gives heuristic 71/69 real checks and QP 74/70; span shares
  (heuristic): parse 11.3%, build 33.9%, ground 54.0%, solve 0.5%,
  shown 0.4%. The warm data confirms the frozen gate: LaneIndex first,
  multi-shot unlikely.

## 3. Phase 1 — LaneIndex + early uncorrectable gate

### 3.1 LaneIndex (shared infrastructure)

- New `src/lane_index.py` (or `_LaneIndex` inside `checker.py`):
  content-keyed by `_stable_hash(map_data)`; contiguous NumPy arrays
  `x1, y1, x2, y2, half_width, lane_width` plus lane ids.
- `in_lane_facts(vehicle_id, trajectory)`: vectorized
  `(T, N_segs)` line-distance and past-end tolerance, exactly mirroring
  `_add_lane_membership_to` (`src/checker.py:1539`) semantics.
- `nearest_centerline_distance(point)` over **all mapped lanes**,
  returning `(d_min, lane_width_of_nearest)`.
- Wire `_add_lane_membership_to` to LaneIndex; keep the old loop as a
  test-only parity oracle.
- Cache in `TrajectoryChecker` with `self._lane_index_key` /
  `self._lane_index`, reusing the D7 content-hash invalidation model.

### 3.2 Early gate (`src/corrector.py`)

> **Amended 2026-11-09 (authorized):** the original "all applicable
> conditions" wording is replaced by a **disjunction of two orthogonal
> proof patterns**. Requiring a boxed-in scene to also start off-road
> made the gate vacuously inert. Pattern A is ratio-independent;
> Pattern B is the off-road arm.

- Heuristic initial check requests `include_constraints=True` (same
  solve) and seeds the plain 2-tuple memo entry, so the first loop
  iteration stays a memo hit (S33 behavior preserved). QP already has
  constraints; the gate uses the family-filtered bounds so the
  caps/boxes ablations keep their behavior.
- **Pattern A — boxed_in** (any `t ∈ {1,2,3}`):
  1. **hold_back_behind_plan**: a lower-open one-sided X bound
     `(t, -OPEN, hi)` satisfies `hi < ego_x(t) - tol` or forces
     reverse `hi < ego_x(0) - tol`.
  2. **lateral_closed** at the same `t`: merged Y interval is empty
     (`max(lo) > min(hi) + tol`) or narrower than 1 m (0.5 m
     half-width).
  3. residual hard findings at `t` include collision/following/lane,
     **including a `lane_keeping` finding at `t`** (calibrated guard:
     held-out GT bounds can produce empty Y intersections from
     spurious context; this guard keeps them out while retaining the
     frozen-6 boxed-in fix).
- **Pattern B — off_road_start** (independent of constraints):
  `lane_keeping` fires at **both t=0 and t=1**, and
  `d_min / width_nearest > off_road_ratio` at t=0 (or for the minimum
  over t=0/1), measured over all mapped lanes in LaneIndex.
- Never trigger on `solver_timeout`.
- Respect `on_failure`: `'raise'` raises immediately; `'brake'`
  returns the flagged `_hold_position` hold. `CorrectorQP` skips solve
  rounds and fallback when the gate fires.
- Parameters (defaults): `early_gate_enabled=True`,
  `off_road_ratio=1.0` (**calibrated knee**, was 3.0 pre-calibration),
  `boxed_in_tol_cm=1.0`. Escape hatch:
  `early_gate_enabled=False` reproduces S33 behavior bit-for-bit.
- Record the gate decision (`pattern`, `triggered`, reason, inputs) in
  `last_trace` (`phase='early_gate'`).

### 3.3 Calibration

- New `experiments/early_gate_calibration_s34.py`.
  - **Primary input:** `experiments/warm_contexts_s34.json` (CPU-only,
    seconds) plus `experiments/trajs.json`.
  - Only if the dump is absent: re-run the warm harness for all 10
    scenes. Do not invoke CUDA/SparseDrive for routine gate tuning.
  - Evaluate 10 dump + 10 warm scenes, GT and pred, both engines.
    Log `d_min / width_nearest` at t=0/1, gate triggers, and residual
    rules for ratios **1.0, 2.0, and 3.0**.
- Hard constraint: fixed scenes must never trip — dump {3,7,8}; warm
  {2,3,6,7,8,9}.
- Write `experiments/early_gate_calibration_s34.md/json` with all
  three ratio rows, per-source fixed rates and the fixed-set/parity
  audits.
- **Knee selection:** fixed scenes sit at ratio0 ≤ 0.09; the off-road
  give-up (warm/frozen scene 1) sits at 1.14. 1.0× adds that give-up
  on both dumps with zero fixed-set trips (GT and pred); 2.0×/3.0×
  add nothing. Adopt `off_road_ratio = 1.0`.
- Synthetic tests:
  - curved connector / lane transition: recoverable off-segment start
    must not trip;
  - true off-road start: must trip;
  - P-23 boxed-in fixture: must trip.

### 3.4 Acceptance

- Fixed sets exact: dump `0.375`, warm `0.60`; A4 false-fix `1.00`.
- Give-up checks ≤ 3 where triggered.
- Mean latency reported honestly.
- LaneIndex parity exact on all dump/warm checks and synthetic maps.
- Calibration and parity checks run CPU-only from
  `warm_contexts_s34.json` (no GPU) when the dump is present.

### 3.5 Closeout — SHIPPED 2026-11-09

- **LaneIndex** (`src/lane_index.py`): content-keyed flattened arrays
  (`x1/y1/x2/y2/half/width`, lane ids); vectorized membership mirrors
  the historical loop (including past-the-end tolerance and
  width-less-lane skipping); `nearest_centerline_distance` returns the
  clamped distance and nearest lane width. Checker caches one index
  via `lane_index_for(map_data)`; `_add_lane_membership_loop` remains
  the parity oracle.
- **Gate**: `early_gate_decision` implements the approved two-pattern
  disjunction; both correctors call it after the initial check and
  short-circuit to `on_failure` (heuristic 1 check; QP 0 rounds).
  `last_trace` carries the `early_gate` entry. Disabling the gate
  restores S33 behavior.
- **Calibration** (`early_gate_calibration_s34.json/md`): 20 pred runs
  × 6 configs (2 engines × 3 ratios), plus 20 GT rows for the
  fixed-set audit.
  - LaneIndex parity: **40/40 contexts exact** (ego + agents, pred +
    GT, both dumps), zero mismatches.
  - Membership benchmark (ego + agents, best-of-3, 20 pred contexts):
    loop **22.3 ms** -> index **7.3 ms** (mean **2.7x** speedup on the
    membership slice of `build_facts`).
  - Fixed-set audit: **PASS**, zero trips across GT and pred.
  - Fixed rates: frozen **0.375**, warm **0.600** at every ratio.
  - Gate triggers at 1.0×: frozen 1 (off-road), frozen 6 (boxed-in),
    warm 1 (off-road); 2.0×/3.0× only frozen 6.
  - Gated checks: heuristic **1**, QP **0 rounds** (acceptance ≤ 3).
  - Mean latency: heuristic 1420 ms @1.0 vs 1423 ms @3.0; QP 1602 vs
    1617. Only two additional provable give-ups are pruned, so the
    reduction is small; the S34 §1 1.3–1.4 s estimate assumed all four
    warm give-ups were provable, which they are not (see below).
  - A4 isolation: `qp_ablation_s34.json` keeps
    `early_gate_enabled=False` on the no-revalidation arm, so A4 still
    returns 8/8 raw candidates, 0/8 safe, false-fix **1.00**. The
    gate is a separate Phase 1 proof, not a re-validation variable.
- **Honest scope**: warm give-ups 0/4/5 and frozen 0/2/5 are not
  gated — their emitted bounds do not prove local infeasibility
  (warm 0 has an open lateral interval; others lack the lane_keeping
  guard). Their latency remains a corrector-search problem, not a
  gate problem.
- **Tests**: 155 passed (149 + 3 LaneIndex + 3 gate: decision
  patterns, heuristic terminal, QP round skip). Synthetic curved
  connector/near-lane start does not trip; true off-road and the P-23
  boxed-in fixture do. flake8 clean at 90 columns.
- **Docs/artifacts**: `experiments/early_gate_calibration_s34.{json,md}`,
  `configs/correction_strategies.yaml`, conventions/API/test ledgers,
  README, whatodo, futuretodoist, session S34.
- Full suite green; flake8 clean on touched files.

## 4. Phase 2 — Scale-out, bootstrap CIs, paper/SLR sync

### 4.1 Harnesses

- `experiments/replay_eval.py:44` and
  `experiments/run_calibration.py:57`: add
  `--version`, `--max-scenes`, `--start-scene`, `--shard i/n`,
  `--resume` (per-scene JSONL checkpoint), and `--dump-contexts`.
- `--dump-contexts` writes `(pred_traj, gt_traj, agents, map_data)` +
  inference flags per scene. The Phase 0 warm run already produces the
  10-scene dump (`warm_contexts_s34.json`); later shards write their
  own `*_s34` dumps.
- Summary metadata: `scene_ids`, `data_version`, shard id, inference
  flags.
- Resume and CPU-only recalibration both consume these dumps, so gate
  calibration, LaneIndex parity, and statistic recomputation never
  need to re-run the CUDA planner.

### 4.2 Statistics

- `src/evaluation.py:11`: add
  `bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=0)`,
  paired bootstrap for heuristic-vs-QP, and McNemar for binary fixes.
- Summaries report `l2_ci95`, `pred_fixed_rate_ci95`,
  `gt_safe_rate_ci95`, `pred_safe_rate_ci95`, and paired deltas.
- Tests: deterministic seed, small-n/empty behavior, known-array
  sanity, resume skip logic.

### 4.3 Runs

- Mini 10-scene reproduction with CIs and leave-one-scene-out
  sensitivity.
- **Data blocker:** only `v1.0-mini` exists under
  `C:/data/sets/nuscenes`; v1.0-trainval is ≈300 GB and unavailable.
  Implement the flags, run mini, and document the 50–100-scene run as
  data-blocked. Do not claim trainval results.

### 4.4 Paper and SLR sync (`paper/report.tex`)

- Add an S31–S33 engineering subsection: memoization, context-gated
  subsetting (84.5 → 65.8 ms, −22.2%, exact 20/20 parity), dump/warm
  latency table, A4 unchanged.
- Add opt-in activation: R1.1 `urban_speed` +4 GT hits, 2 inferred
  intersections, 0 in-horizon R5.1 entries, defaults off.
- Update abstract + limitations: still a 0.5–2 Hz trajectory
  supervisor; mini-only; no trainval scale.
- Add 2–3 positioning sentences from
  `docs/literature_review_comprehensive.md`
  (STL/RSS/rulebooks vs CBF-QP vs ASP-emitted bounds + revalidation).
  `report.tex` already has the expanded Related Work and 33
  `\bibitem` entries; do not duplicate the SLR document.
- Compile `pdflatex` twice; no undefined citations; no claim beyond
  JSON artifacts.

### 4.5 Acceptance

- Mini point estimates reproduce; CIs and paired deltas reported;
  resume verified across two invocations.
- `paper/report.tex` compiles clean; test counts and latency tables
  consistent with `*_s34` artifacts.

### 4.6 Closeout — SHIPPED 2026-11-09

- **Harnesses**: `replay_eval.py` and `run_calibration.py` gained
  `--version`, `--start-scene`, `--max-scenes`, `--shard i/n`,
  `--resume FILE` (per-scene JSONL checkpoint), and
  `--dump-contexts`. Summaries stamp `scene_ids`, `data_version`,
  `shard`, `start_scene`, `max_scenes`, `resume_file`, plus bootstrap
  CIs and leave-one-out blocks. Resume skips completed scenes and
  rebuilds the same aggregates; verified with two invocations on
  scenes 0,1 (run 2 skipped both and reproduced run 1 exactly).
- **Statistics** (`src/evaluation.py`): `bootstrap_ci` (percentile,
  10,000 resamples, seed 0), `paired_bootstrap_diff`, and exact
  two-sided `mcnemar_test`. Unit tests cover deterministic seeds,
  empty/single-value behavior, known-array sanity, McNemar counts,
  and length validation. The S31 timeout tests were made
  deterministic with a never-finishing async handle (the 1 ns
  wall-clock test was racy).
- **Mini reproduction with CIs** (`stats_s34.json/md`):
  calibration L2 10.18\,m [5.87, 15.05], GT-safe 0.30 [0.00, 0.60],
  pred-safe 0.20 [0.00, 0.50], fixed 0.50 [0.20, 0.80]; QP identical;
  tracked replay fixed 0.60 [0.30, 0.90]. Paired heuristic-vs-QP:
  L2 diff 0 [0, 0], checker $-0.55$\,ms [$-10.9$, 8.7], corrector
  $-115.8$\,ms [$-227.6$, 3.9] (CI includes 0); McNemar fixed /
  pred-safe / gate all $p=1.0$. LOO L2 8.58--11.06\,m (scene 7 most
  influential); corrector LOO 379--534\,ms heuristic, 470--662\,ms QP.
  S34 latency package: calibration corrector 2407 $\to$ 485\,ms
  (heuristic) and 2588 $\to$ 601\,ms (QP); replay 3199 $\to$
  2233\,ms. Fixed/give-up sets are unchanged.
- **Data blocker**: only `v1.0-mini` exists; the 50--100 scene /
  trainval run is documented as data-blocked. No trainval result is
  claimed. Scale-out flags are implemented and mini-validated.
- **Paper/SLR sync**: `paper/report.tex` gained a Method subsection
  (memoization, subsetting, LaneIndex, two-pattern gate), an
  Experiments subsection (mini reproduction table + CIs + paired
  deltas + activation), a Related Work positioning paragraph, an
  updated abstract, and expanded limitations (mini-only scale,
  wide CIs, 0.5--2 Hz supervisor, no control-rate claim). Compiled
  with `pdflatex` twice + a settling pass: 12 pages, no undefined
  citations/references.
- **Tests**: 162 passed (155 + 4 statistics + 3 scale-out helpers).
  CI fast suites include `test_scaleout.py`. flake8 clean at 90
  columns on all touched files.
- **Artifacts**: `calibration_s34.json`, `calibration_s34_qp.json`,
  `replay_s34.json`, `stats_s34.json/md`; no frozen artifact
  overwritten.

## 5. Phase 3 — Clingo multi-shot spike (time-boxed; likely null)

- **Premise accepted.** `ctrl.add("base", [], blob)` compiles AST rules
  bound to predicate signatures, but rules such as
  `in_lane(ego,T,L)` and `dist2(ego,V,T,D)` join `pos(ego,T,X,Y)`
  directly with map/agent relations and integer arithmetic. Without
  concrete ego integers, the map/agent half of those joins cannot be
  pre-grounded. `#external` would require a finite ego-value domain,
  which is impractical for continuous centimeters.
- Therefore design (a) (reuse `Control`, re-add facts, re-ground)
  saves only the parse (≈2–5 ms). Design (b) (#program parts) requires
  catalog surgery and still re-grounds ego-dependent rules.
- Execution:
  1. If Phase 0 shows `parse_load < 5 ms`, write the proof and timing
     breakdown to `experiments/multishot_spike_s34.md` and close with
     **no code**.
  2. Only if parse is a meaningful share, prototype design (a) with
     exact parity on the 20 scenes.
  3. Hard cap: 2 hours. Kill unless exact parity **and** ≥30%
     per-check reduction are demonstrated. Never ship partial parity.
- Artifact: `experiments/multishot_spike_s34.md` (positive or null).

### 5.1 Closeout — CLOSED 2026-11-09 (NULL, no code)

Phase 0 measured `parse_load` at 10.0 ms/check cold (680.2 ms / 68) and
10.5 ms/check warm (1,473.6 ms / 140), i.e. 15.9% / 11.3% of check
time. Eliminating parse entirely cannot reach the >=30% kill
threshold, and the join-grounding argument shows designs (a)/(b)
cannot save anything else. Phase 3 is closed with
`experiments/multishot_spike_s34.md`; no `#external` plumbing, no
partial parity. Grounding (~53-54%) remains the dominant share and
would require a rule/ego-join redesign, not multi-shot reuse.

## 6. Phase 4 — CARLA neural-planner OOD diagnostic (time-boxed, last)

- **Known inconsistency to resolve first:** `docs/carla_harness.md`
  claims a vertical flip, while
  `experiments/carla_bridge.py:697` (`_sync_frames`) only reverses
  channels (`arr[:, :, 2::-1]`, BGRA → RGB). Test row flip explicitly.
- Ablations, one variable at a time:
  1. row flip on/off;
  2. RGB vs BGR channel order;
  3. CAM_FRONT pitch/FOV versus the nuScenes-like reference;
  4. `ego_status` zeros vs pose-derived velocity;
  5. `nav_cmd` default `[1,0,0]` vs alternatives (only as a probe).
- Diagnostics: compare a CARLA frame after preprocessing against a
  nuScenes frame (channel statistics, orientation); compare neural plan
  vs lane plan over 10 s (lateral drift, L2 to lane plan, crash point).
- If a preprocessing fix materially reduces drift: run the 15-run
  seed-1 matrix with `--plan-engine sparse`.
- Otherwise: write an explicit OOD fence with the diagnostic evidence.
- Time-box: 2 working days. No retraining. Either a neural-arm 15-run
  table (with the usual seed/kinematic/replan caveats) or a documented
  fence is an acceptable, honest outcome.
- Artifact: `experiments/carla_ood_s34.md` plus run JSONs under a new
  `experiments/runs_s34/` directory (never overwrite frozen runs).

### 6.1 Closeout — CLOSED 2026-11-10 (OOD fence)

- **Docs/code inconsistency resolved:** the bridge does **not** flip
  rows; `_sync_frames` is BGRA -> BGR channel reorder only
  (`arr[:, :, 2::-1]`). `FLIP = diag(1,-1,1,1)` is the ego-frame
  handedness transform, not an image operation. The stale
  `carla_harness.md` claim was corrected.
- **Ablations on one captured frame** (`carla_ood_s34.json/md`):
  current BGR/no-row-flip + default `[1,0,0]` (Right) drifts
  4.3-5.1 m over 3 s; `[0,0,1]` (Straight) reduces it to
  0.13-0.25 m; row flip worsens drift (1.5 m with straight); RGB order
  is neutral. The nav-command head is the dominant open-loop lever.
- **Plumbing:** `BridgeConfig.nav_cmd` / `--nav-cmd
  right|left|straight` (default right preserves the frozen behavior;
  stamped in the run JSON config).
- **Closed-loop pilot:** S1 seed 1, engine off, neural + straight
  (`runs_s34/S1_1_off_neural_straight_20261110_185042.json`) collided
  with `static.pole` at 19.0 s and stalled at 0.084 km (12 replans).
  The straight head fixes open-loop drift, not the domain gap.
- **Decision:** the 15-run neural matrix is not run; the frozen matrix
  keeps the lane engine and no neural-arm collision-rate claim is
  made. A viable neural arm needs a larger imagery/domain fix
  (FOV/pitch, calibration, or retraining), not a flip/channel toggle.
- **Tests:** unchanged (162); bridge/runner lint cleaned at 90 cols.
  Artifacts: `carla_ood_s34.json/md`, `runs_s34/` pilot JSON.

## 7. Verification matrix (every phase)

- `pytest -q`: green; expected 162 + new tests.
- `python tests/test_all.py`: 7/7.
- `python tests/test_performance.py`: 2/2.
- `flake8 --max-line-length=90` on all touched files: zero warnings.
- Fix-rate parity: dump `0.375`, warm replay `0.60`; A4 false-fix
  `1.00`.
- No frozen JSON overwritten; new artifacts use `_s34`.
- Docs updated in the same change: `session.md` (S34), `whatodo.md`,
  `futuretodoist.md`, `docs/conventions.md`, plus the phase-specific
  `experiments/*_s34.md`.

## 8. Artifacts and ledgers

| Artifact | Phase | Contents |
|---|---|---|
| `experiments/latency_breakdown_s34.md` | 0 | parse/build/ground/solve split |
| `experiments/iteration_trace_s34.json` | 0 | per-iteration groups, drift, timing |
| `experiments/warm_contexts_s34.json` | 0/1 | 10 warm scenes' pred/gt/agents/map; CPU-only recalibration input |
| `experiments/early_gate_calibration_s34.md/json` | 1 | 2.0× vs 3.0× rows, per-scene triggers |
| `experiments/*_s34.json` | 1–2 | new benchmark runs (never frozen files) |
| `experiments/multishot_spike_s34.md` | 3 | proof + timing or null |
| `experiments/carla_ood_s34.md` | 4 | diagnostic table + fence/decision |

## 9. Estimates and order

| Phase | Effort |
|---|---|
| 0 — profiling/trace | 0.5–1 day |
| 1 — LaneIndex + early gate | 2–3 days |
| 2 — scale/CIs + paper sync | 1.5 days |
| 3 — multi-shot spike | ≤2 hours |
| 4 — CARLA OOD | ≤2 days |

## 10. Risks and rollback

- **Early-gate false positive changing the fixed set.** Mitigations:
  conservative 3.0×, sustained t=0 and t=1 requirement, all-lane minimum
  distance, calibration across 20 scenes/40 checks, synthetic
  connector test, `early_gate_enabled=False` escape hatch. Rollback is
  a one-flag disable with no data loss.
- **LaneIndex float-parity drift.** Mitigation: exact-semantics
  vectorization, parity test against the loop oracle on every dump/warm
  scene and randomized maps; keep the loop path until parity is proven.
- **Trace overhead when enabled.** Mitigation: trace is opt-in and only
  used in Phase 0/calibration runs; default paths remain unchanged.
- **Multi-shot null.** Expected; the proof + timing is the deliverable.
  No code is shipped unless parity and ≥30% reduction are both shown.
- **CARLA domain gap.** Expected; fence is a valid outcome. Do not
  overclaim beyond the neural-arm evidence.
- **No trainval data.** Scale work is implemented and mini-validated;
  the 50–100-scene claim remains data-blocked and must be documented as
  such.

---

**Approval record.** This plan was approved with the three structural
additions (per-iteration trace; off-road guard hardening against all
mapped lanes with 3.0× default and 2.0× logging; multi-shot
measure-or-prove with the clingo join-grounding proof) and the locked
decisions in §0, including the QP fallback-trace merge (§0.6) and the
CPU-only warm context dump (§0.7).

# S35 - Trace-Driven Convergence Damping + Multimodal K-Best Shielding

> Status: APPROVED 2026-11-10. Phase 2 (damping) SHIPPED and default-on
> 2026-11-11. Phase 3 (multimodal) SHIPPED and closed as a measured
> NULL 2026-11-11. Baseline `v1.0-s34` (commit 42400f6). Held for
> review before a v1.1-s35 tag (§4).

## 0. Locked decisions (2026-11-10)

1. Damping default. Develop and calibrate opt-in first against
   experiments/trajs.json and experiments/warm_contexts_s34.json. Flip
   convergence_damping_enabled=True only after the hard parity gate
   passes (frozen >= 0.375, warm >= 0.60, warm Scenes 6 and 7 fixed,
   A4 false-fix 1.00) AND real checks / mean latency decrease. If no net
   win is available without risking Scenes 6/7/8, keep the default False
   and document the null.
2. Multimodal scope. Primary implementation and the --top-k 6 benchmark
   stay strictly within the selected command head
   (planning[cmd_idx], K=6). Run the exploratory 3x6 = K=18 cross-command
   diagnostic only if K=6 shows mode collapse on warm give-up Scenes
   0,1,4,5; report both K=6 and K=18 rows.
3. unsafe_lane_change_gap. Do not map it to a heuristic strategy in
   Phase 2; Warm Scene 4 is a Phase 3 mode-hop test case. Add only the
   no-op guard (below).
4. Commit/tag. Commit S35 after all Phase 4 gates pass; wait for review
   before cutting v1.1-s35.

## 1. Phase 2 - convergence damping

### 1.1 Diagnostic preamble (write before code)

Create experiments/convergence_damping_s35.md first. Confirmed topology
from S34 iteration_trace_s34.json + iteration_trace_warm_s34.json:

| Scene | Real checks | Pattern | Diagnosis |
|---|---|---|---|
| Frozen 6 | 59 | longitudinal_clearance t=0 (2 m) x2 -> lane_keeping t=0 (6 m); drift +2/cycle; auxiliary excess_decel varies | near-period-3 cross-group oscillation; exact-set stagnation misses it |
| Frozen 7 | 9 | comfort -> lane at t=2/3 | short comfort chain |
| Warm 6 | 71 | lateral/collision t=1/2/3 <-> lane t=1/2 + excess_accel/discontinuous_path; drift 2 -> 6.2 cycles | cross-group oscillation with comfort chatter |
| Warm 7 | 69 | longitudinal_clearance t=0 (2 m) x2 -> lane_keeping t=0 (4 m); drift -> 13.1 | same near-period-3 class |
| Warm 0 | 81 | lane t=0 <-> collision t=0, 2 m steps; drift +2/cycle | monotone cross-group under-stepping |
| Warm 5 | 10 (61 memo) | lane t=1 <-> cut_in/collision t=1; then discontinuous_path | memo-heavy; little real Clingo left to save |
| Warm 4 | 6 (8 memo) | unsafe_lane_change_gap unknown group -> 12 no-ops | not a damping target; mode-hop candidate |
| Warm 1 | 1 | S34 gate fires | already pruned |

Cost note: `checks` includes memo hits; report real checks =
`checks - memo_hits`. QP spends 3 constrained rounds then falls back to
the heuristic, so Phase 2 damping also benefits QP.

### 1.2 Instrumentation and guards (src/corrector.py)

- Extend trace group entries with axis (x/y) and signed direction; keep
  `delta_m`.
- Maintain `applied_history` of the last `conflict_window = 3`
  corrections: (group, rule, t, axis, sign, delta). The window tracks
  the last 3 applied group families at `t` or `t +/- 1`.
- No-op guard: if an iteration applies only unknown/advisory or
  zero-displacement corrections and the hard signature repeats, break
  after 2 consecutive no-ops (covers Warm 4's redundant memo churn).
  Keep the "all hard findings unknown" case; never fire on
  `solver_timeout`.
- Add `real_checks` to `last_stats`.

### 1.3 Damping algorithm

- Near-period-3 triangle detector. Within the 3-step window at `t` or
  `t +/- 1`, require two longitudinal corrections (including
  longitudinal_clearance) plus one lane_keeping correction with
  consistent signs and non-decreasing drift. On cycle 2, replace the
  next separate strategy application with one joint projected step:
  combine the longitudinal + lateral displacement and project it against
  merged x_bounds (one-sided hold-back included), the LaneIndex
  centerline/tangent corridor, and a_max / speed caps; apply once, then
  a single Clingo check.
- Monotone acceleration (secondary). Same signed signature repeated
  with no new hard family scales by min(1 + gain*streak, max), capped by
  the active bounds and max_step_m; never amplify across a new
  antagonistic family.
- Cross-group damping for 2-cycles. Damp the current step by
  conflict_damping (0.5) or average the last two displacement vectors
  before projection.
- Progress cap. No improvement in (len(hard), min_agent_gap, drift) for
  progress_window iterations -> existing on_failure contract; exempt
  recoverable period-3 bounded cycles (scene-8 class); never on timeout.
- New params in correction_strategies.py + YAML:
  convergence_damping_enabled=False initially, conflict_window=3,
  step_accel_gain, step_accel_max, conflict_damping, progress_window,
  noop_break_after=2, max_step_m.
- CorrectorQP fallback inherits the behavior; no optimizer changes.

### 1.4 Calibration and default flip

New experiments/convergence_damping_s35.py runs opt-in on
experiments/trajs.json (10 frozen) and experiments/warm_contexts_s34.json
(10 warm), heuristic + QP, damping OFF vs ON.

Hard acceptance:
- frozen fixed >= 0.375, warm >= 0.60;
- warm Scenes 6 and 7 fixed;
- A4 false-fix 1.00;
- real Clingo checks and mean latency decrease.

Only if all pass: set convergence_damping_enabled=True default, with
False reproducing exact S34 dynamics. If no net win without risking
Scenes 6/7/8, keep the default False and document the null in
convergence_damping_s35.md.

### 1.5 Tests (tests/test_corrector.py)

- Monotone acceleration: repeated signed correction -> larger
  displacement / fewer checks; escape flag reproduces S34 exactly.
- 2:1 triangle projection: frozen-6-style alternating fixture resolves
  on cycle 2 without a drift explosion.
- Conflict damping for a 2-cycle; no-op guard breaks unknown-group churn
  after 2 checks; progress cap does not cut a resuming fixture.
- Real-check accounting excludes memo hits.

## 2. Phase 3 - multimodal K=6 selected-command shielding

### 2.1 Planner API (src/neural_planner.py)

- _postprocess(raw_output, cmd_idx=0, return_modes=False) reads
  img_bbox["planning"] (3 commands, 6 modes, 6 ts, 2) and
  img_bbox["planning_score"] (3, 6); returns mode_trajectories =
  planning[cmd_idx] (6,6,2) and mode_scores = planning_score[cmd_idx]
  (6,).
- Verify argmax(mode_scores) matches final_planning; fail loud in
  multimodal mode if the keys are absent.
- Add predict_multimodal() (cold) and predict_frame_multimodal() (warm);
  default predict()/predict_frame() unchanged. Placeholder multimodal
  returns K deterministic copies with descending scores.

### 2.2 Selector and pipeline

New src/mode_selector.py (MultimodalShield):
- Stage 1: check Mode 0; if safe return (1 check). Otherwise run the S34
  gate (early_gate_decision; add a QP early_gate wrapper); screen modes
  1..K-1 by score; return the first natively safe mode.
- Stage 2: rank gate-feasible modes; run the configured corrector on the
  top M <= 2; hop if the first fails to converge.
- Provenance: selected_mode_idx, modes_checked,
  native_safe_mode_found, mode_hop_triggered, gate_blocked_modes,
  mode_diversity, selection_ms; mirror to
  corrector.last_stats["mode_selection"] and a phase="mode_selection"
  trace entry.
- SafetyLayerPipeline: multimodal=False, top_k=1, max_repair_modes=2;
  run(..., nav_cmd=None). The K=1 path remains byte-identical to S34.
- run_calibration.py / replay_eval.py: --multimodal, --top-k,
  --max-repair-modes; default K=1.

### 2.3 Extraction and evaluation

- experiments/extract_multimodal_s35.py: one warm N-2 GPU pass; dump
  experiments/warm_multimodal_s35.json with the selected-command K=6
  modes/scores, all three command heads (3,6,6,2) + scores (3,6) so the
  K=18 diagnostic is CPU-only, gt, agents, map_data, inference flags.
- experiments/multimodal_eval_s35.py (CPU-only): K=1 vs K=6 for
  heuristic + QP; fix-rate lift on Scenes 0,1,4,5; L2; selection,
  checker and corrector wall time; corridor diversity; bootstrap CIs +
  paired McNemar.
- K=18 contingency only if K=6 collapses on the 4 give-up scenes (no
  lift and/or low pairwise corridor diversity). Report both K=6 and K=18
  rows, label K=18 exploratory.
- Artifacts: experiments/replay_warm_multimodal_s35.json and
  experiments/multimodal_shielding_s35.md; honest null if modes
  collapse.

### 2.4 Tests

- tests/test_sparse_drive.py: multimodal shapes/order, top-1
  consistency, K=1 backward compatibility.
- new tests/test_mode_selector.py: native-safe short-circuit, mode hop,
  gate ordering, M <= 2, provenance.

## 3. Phase 4 - tests, gates, paper, ledgers

- Tests: full pytest (162 + new), CI-fast, test_all 7/7, performance
  2/2, repo-wide flake8 --max-line-length=90 src/ tests/ experiments/
  with zero warnings.
- Paper: concise S35 subsection/table (damping real-check win, K=6
  lift/null, L2/latency trade-off); compile twice with zero undefined
  references.
- Ledgers: session.md S35, whatodo.md, futuretodoist.md, README.md,
  docs/conventions.md, API/data-contract docs; new _s35 artifacts only.

## 4. Commit and tag

- Commit S35 only after all Phase 4 gates pass.
- Do not cut v1.1-s35 yet; wait for review, then tag if approved.

## 5. Risks and rollback

- Damping destabilizes fixed scenes -> opt-in calibration, hard parity
  gates, convergence_damping_enabled=False rollback.
- Joint projection when constraints are unavailable -> damped-step
  fallback.
- No-op guard cutting recoverable mixed scenes -> require 2 consecutive
  zero-displacement repeats, never on timeout.
- Mode collapse -> K=18 diagnostic, honest null.
- One GPU extraction pass only; all selection/evaluation afterward
  CPU-only.

## 6. Closeout - SHIPPED 2026-11-11

### Phase 2 - convergence damping (default ON)

- `src/corrector.py`: real-check/damping counters, trace axis/sign,
  no-op guard, cycle-2 triangle joint projection, monotone step
  acceleration, lane-only `max_step_m=6.0`, and a closed-lane
  (`sidewalk/bike/restricted`) exemption for the frozen scene-8
  bounded period-3 class. `damping_two_cycle_enabled` stays false
  (measured frozen-0 regression, no warm gain).
- Calibration `experiments/convergence_damping_s35.json`: frozen
  fixed 0.375 -> 0.375 (66 -> 69 real checks); warm 0.600 -> 0.600
  (257 -> 172 checks; mean 3249 -> 2216 ms); QP warm 167 -> 82;
  fixed sets identical; A4 1.00. Default flipped on per �0.1.
  `convergence_damping_enabled=False` reproduces S34.

### Phase 3 - multimodal K-best (measured NULL, K=1 default)

- Planner `predict_multimodal`/`predict_frame_multimodal` (selected
  command K=6 sorted by score; all heads exposed), `src/mode_selector.py`,
  pipeline `multimodal/top_k/max_repair_modes`, harness flags, and
  extraction/eval scripts.
- One warm GPU pass: K=1 and K=6 both fixed 0.600 with identical L2
  10.184; every scene selects mode 0 after screening all 6; no lift on
  warm give-ups 0/1/4/5. K=18 also 0.600 (L2 9.952). Null recorded in
  `experiments/multimodal_shielding_s35.md`; K=1 remains the default.

### Verification

- pytest 162 -> **175 passed**; CI fast **155**; test_all 7/7; perf
  2/2 (bare 34.8 ms, 20-agent 44.2 ms); repo-wide flake8
  `--max-line-length=90` clean on `src tests experiments`.
- No frozen artifact overwritten. New artifacts are `*_s35.*` plus the
  `warm_multimodal_s35.json` extraction.

# S36 - Cache, Lane Abort, Frenet, and Strided Windows

> Status: executed 2026-11-11 from `v1.1-s35` (`67b5e53`).
> Phase 1 cache stays opt-in (neutral timing); Phase 2 lane abort
> stays off (measured null); Phase 3 Frenet is default-on after the
> 20-context parity gate; Phase 4 windows are a separate harness.

## Phase 1 - ego-delta fact cache

`fact_cache_enabled=False` by default. The split emits invariant
map/agent/context facts through a content-keyed LRU and ego-delta
facts per check. The 40-context fact-text/verdict/constraint parity is
exact. `experiments/fact_cache_s36.json` measured build -2.0% and
check +1.9%; the flag remains False.

## Phase 2 - lane-change abort

`lane_change_abort_enabled=False` by default. The strategy pulls the
tail to the origin lane and the guarded ASP corridor emits
`y_bounds`/`lane_center` plus `x/y_bounds_range`. Warm 4 is not
rescued and checks rise; measured null in
`experiments/lane_change_abort_s36.md`.

## Phase 3 - Frenet repair

`frenet_repair_enabled=True` by default; disabling reproduces S35.
`LaneIndex` exposes ordered polylines and (s,d) transforms. Heuristic
lane/longitudinal/collision steps and QP solved candidates project
through the origin-lane corridor. Budget: 4 heuristic iterations
(so Warm 7 falls back to Cartesian and keeps its fix), 2 QP rounds.
Measured: fixed 11 -> 12, real checks 241 -> 116, mean ms
1038 -> 509; A4 false-fix 1.00.

## Phase 4 - strided windows

`NuScenesLoader` window APIs + `cluster_bootstrap_ci`; 80 mini
windows (8/scene, stride 4, 4-point/3 s). Heuristic fixed 0.838
[0.750, 0.912] (cluster [0.725, 0.938]); QP 0.850 [0.762, 0.925]
(cluster [0.738, 0.950]); L2 9.05 m. Artifacts under `*_s36.*`.

## Verification

181 pytest green; test_all 7/7; perf 2/2; flake8 clean; no frozen
artifact overwritten.

# S37 — Research Paper Enrichment (Locked Decisions, 2026-11-12)

Status: LOCKED. Scope: `paper/report.tex` claims, S37 evaluation
artifacts, and this ledger. No frozen artifact is overwritten; new
files use `_s37`.

## D1. Rule count (verified from `rules/`)

- 67 distinct rule IDs across the 15 families (R1 5, R2 5, R3 4, R4 5,
  R5 5, R6 5, R7 5, R8 4, R9 5, R10 4, R11 4, R12 4, R13 4, R14 4,
  R15 4).
- 68 `violation` heads + 3 `hazard` + 1 `warning` = 72 finding heads;
  one `insufficient` payload (`emergency_brake`); 8 constraint heads
  (including `x_bounds_range`/`y_bounds_range`).
- Paper changes: "63-rule" -> "67-rule" (7 occurrences); Table 1 total
  row 63 -> 67; "73/73" -> "72 finding heads"; "14 rules" -> "12 hard
  rule IDs (18 including advisory/internal)".
- The legacy "63" strings in `rules/basic.lp`, `rules/helpers.lp`,
  `asp_traffic_rules.md`, `README.md`, and the current docs were
  corrected to 67 on 2026-11-20. The registry regex false-matched
  `any_violation(ego)`; the word-boundary fix now reports 72/72.

## D2. Current baseline = S37 Gate A

- Use `experiments/gate_a_s37.json`/`.md` as the current open-loop
  baseline: raw vs frame, 10 warm 4-point contexts,
  `interstep_check=True`, zero anchor moves.
- Frame: L2 5.623 m [3.240, 8.320] (raw 8.737 [5.073, 12.900]);
  initial safe 2/10; newly fixed 3/8 = 0.375 [0.125, 0.750];
  anchor-valid 3/8 = 0.375; final safe 5/10; start-state
  uncorrectable 2; heuristic = QP.
- Raw: L2 8.737; initial safe 0/10; newly fixed 3/10 = 0.300
  [0.000, 0.600]; anchor-valid 3/10 = 0.300; final safe 3/10;
  start-state uncorrectable 4.
- 80 windows: frame L2 6.175 (raw 9.053; improved 59/80, worsened 21).
- Legacy rates 0.50 / 0.60 / 0.700 / 0.838 / 0.850 are pre-S37 and must
  be labeled "pre-S37, not comparison-valid" (README already says this).

## D3. Run post-S37 replay/window evaluations first

- Window (CPU-only): evaluate
  `experiments/warm_windows_s36_frame_s37.json` with
  `interstep_check=True`, anchor stats, newly-fixed-of-unsafe, and
  agent-bearing denominators; write
  `replay_warm_windowed_s37.json` + `windowed_eval_s37.md`.
- Replay (GPU): extend `replay_eval.py` with `--interstep` and S37
  summary fields (initial safe, newly fixed/unsafe, anchor-valid,
  start-state uncorrectable); match GT/pred horizons; run warm
  heuristic + QP on tracked annotations; write
  `replay_warm_{heuristic,qp}_s37.json` (+ optional context dump).
- GPU (RTX 4050) is available for the replay runs.
- Do not overwrite any S29-S36 artifact.

## D4. Paper audit fixes (approved)

- QP naming: `ConstraintOptimizer` is proximal gradient + alternating
  projections, not a true quadratic program. Keep `CorrectorQP` as the
  code identifier but define the engine once as
  "constrained-projection corrector (code name `CorrectorQP`)"; remove
  "Quadratic-Program" as a claim.
- Constraint heads: eight (add the two range families); fix Method's
  "six".
- Exemptions: 12 hard rule IDs (18 including advisory/internal), not 14.
- Registry: 72 finding heads, not 73/73.
- Bound-family table: use `experiments/qp_ablation_s34.json` (latest):
  heuristic 0.375 / 490.9 ms; QP full 0.375 / 589.9 ms;
  caps 0.000 / 71.7 ms; boxes 0.000 / 182.4 ms.
  Scene 7: heuristic 609.6 ms vs QP 290.0 ms (2.1x), L2 19.96 vs
  20.40 m (+0.43 m). Re-derive fallback attribution from the JSON rows
  before writing.
  (The requested "1b_albation_s34.json" is read as
  `qp_ablation_s34.json`; no file with the former name exists.)

## D5. Paper edit map

- `report.tex`: date; abstract; related work (67/72, QP naming);
  Method (eight heads; S37 frame/anchor/interstep paragraph);
  Experiments (S37 gate table; post-S37 replay/window tables; latest
  bound table; relabel pre-S37 tables); Analysis; Limitations;
  Conclusion.
- Keep CARLA 45-run and P-23 frozen-dump results; clarify that the
  S37 warm-gate 0.375 and the frozen-dump 0.375 are different
  denominators.
- Add the derived frame L2 CI 5.62 [3.24, 8.32] (bootstrap, 10,000
  resamples, seed 0), labeled as derived from
  `frame_migration_s37.json`.

## D6. Verification

- `pdflatex` twice; no undefined citations/references.
- Every new number cites a `_s37` JSON/MD; no claim beyond artifacts.
- Replay/window rates report `newly_fixed_of_unsafe` and
  `anchor_valid_fixed_of_unsafe`; if anchor-valid is lower, report it.
- No frozen artifact overwritten. Repo-wide 63/73 -> 67/72 doc/test
  sync completed 2026-11-20 (D7).

## D7. Execution closeout (2026-11-20)

- **Window** (`windowed_eval_s37.py`, CPU-only; frame-corrected
  contexts, `interstep_check=True`, anchor stats):
  80 windows, 36/80 initially safe; 28/44 = 0.636 [0.500, 0.773]
  newly fixed (cluster [0.421, 0.792]); 28/44 anchor-valid;
  6 start-state uncorrectable; L2 6.18 m. Agent-bearing 38:
  11/38 initially safe; 11/27 = 0.407 [0.222, 0.593]
  (cluster [0.214, 0.625]); 11/27 anchor-valid; L2 6.51 m.
  Heuristic = `CorrectorQP` (McNemar p=1.0). Artifacts:
  `replay_warm_windowed_s37.json`, `windowed_eval_s37.md`.
- **Replay** (GPU, warm 5-frame walk, 184 tracked agents,
  `interstep_check=True`): 10 scenes, 2/10 initially safe;
  3/8 = 0.375 [0.125, 0.750] newly fixed; 3/8 anchor-valid;
  2 start-state uncorrectable; L2 6.51 m [3.73, 9.65]; GT-safe
  4-point 0.30; pred-safe 0.20; final-safe 5/10. Heuristic =
  `CorrectorQP` scene by scene; corrector 1363/1450 ms. Artifacts:
  `replay_warm_heuristic_s37.json`, `replay_warm_qp_s37.json`,
  `replay_warm_contexts_s37.json`.
- **Paper** (`paper/report.tex`): 67 rule IDs / 72 finding heads,
  eight bound heads, S37 gate/replay/window tables, latest
  `qp_ablation_s34.json` bound numbers, and the audit wording fixes.
  `pdflatex` twice: 13 pages, no undefined references.
- **Repo sync complete (2026-11-20):** current docs (`rules/basic.lp`,
  `rules/helpers.lp`, `asp_traffic_rules.md`, `README.md`, docs,
  source/test comments, and `paper/literature.md`) now use 67 rules /
  72 heads; `tests/test_t2_coverage.py::test_rule_registry` uses a
  word-boundary regex and asserts 72 heads with no `ego` false
  positive. No frozen S29-S36 artifact was overwritten.
