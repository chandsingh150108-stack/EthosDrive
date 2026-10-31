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
