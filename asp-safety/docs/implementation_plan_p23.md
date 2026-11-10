# Implementation Plan: P-23 — Horizon-Joint / Stale-Constraint Solving

> Status: FROZEN (S30, 2026-10-31). Increments 1-3 (joint
> projection, moving-box projection, coupled range emission) are
> shipped and measured; all three were rate-neutral on the frozen
> dump. The S30 conjunction diagnostic (`p23_conjunctive_diagnostic.json`)
> proves the 0.375 ceiling is a maneuver boundary: single-axis
> counterfactuals add no fix, and X-only leaves scene 6 with
> wrong-way/discontinuity. A4 no-revalidation returns 8/8 candidates
> and 0/8 safe. No further per-timestep bound family is planned;
> the multi-seed CARLA matrix is in `docs/carla_harness.md`.
> Ledger item: `futuretodoist.md` §5.1 P-23 (closed).

## Problem (frozen evidence)

`experiments/qp_ablation.json` (8 unsafe frozen scenes):

- heuristic fixed 0.375 = QP fixed 0.375; caps 0.00, boxes 0.125.
- Scene 8 fails at 3, 5 AND 10 solve rounds: static per-timestep boxes
  whack-a-mole a moving (CV-projected) threat while tail coupling
  cascades new violations at neighboring timesteps.

Root-cause read of the current code:

- `src/constraint_optimizer.py` `solve()` does ONE sequential projection
  pass per iteration: `work += lr*(orig-work)` -> clip boxes ->
  project speeds -> `_clamp_accel` -> pin T=0. The accel clamp can push
  points back OUT of their boxes within the same iteration (the three
  constraint sets are not jointly enforced), so the iteration can cycle
  instead of converge when boxes are tight at a moving threat's
  timesteps.
- `CorrectorQP.correct()` re-derives bounds per outer round
  (`c2` from re-check) — that part already exists; adding rounds does
  not help because the inner solve itself does not reach joint
  feasibility (evidence: fails at 10 rounds).
- A7 (stale-constraint cache) is a latency lever, not a fix-rate lever;
  revisit only after the solve converges.

## Options considered

| Option | Mechanism | Evidence verdict |
|---|---|---|
| A. More rounds | raise `max_rounds` | RULED OUT — scene 8 fails at 3/5/10 |
| B. Joint projection loop inside `solve()` | iterate projections to JOINT feasibility (box ∩ speed ∩ accel), e.g. POCS-style alternating projections with a convergence check, bounded iterations | Primary candidate: attacks the measured root cause directly, pure NumPy, no new deps |
| C. Agent-motion rollouts in bound derivation | re-derive per-timestep boxes from the same CV rollout the rules use, jointly with the solve | Partially exists (per-round `c2` re-derivation); keep as the constraint-side companion to B |
| D. Receding-horizon per-timestep replanning | decompose solve per timestep with lookahead | Out of scope (larger contract change); escalate only if B fails |

## Design (B + C)

1. `ConstraintOptimizer.solve()`: after the sequential projection pass,
   add an inner alternation loop (bounded, e.g. `joint_iters`, default
   3-5): repeat `clip_boxes -> project_speeds -> clamp_accel` until the
   point satisfies ALL constraint families simultaneously (max
   violation < `feas_tol_cm`) or the inner cap is hit; report
   `status='optimal'` vs `'projection_cycle'` (honest: surface
   non-convergence instead of silently returning infeasible).
2. Keep `CorrectorQP`'s per-round re-derivation (C) unchanged; the
   re-check now sees a jointly feasible candidate, so rounds converge
   instead of chasing cascades.
3. Params via `DEFAULT_OPT_PARAMS` additions (`joint_iters`,
   `feas_tol_cm`) — no CLI/contract changes; `bounds` family filter
   untouched.
4. `on_failure='brake'` semantics and the heuristic-fallback contract
   stay exactly as-is; heuristic path is NOT modified.

## Acceptance criteria

- Scene 8 (and the moving-threat class generally) fixed at
  `max_rounds=3`; dump-level QP fixed rate > 0.375 with NO regression
  on the other 7 unsafe scenes (ablate_corrector.py re-run).
- Pure-QP latency stays bounded (POCS inner cap); mean solve ms within
  the existing QP envelope (<= ~2700 ms mean incl. rounds).
- Warm A/B protocols re-run and re-ledgered: `run_calibration.py
  --corrector qp` (0.50 baseline) and `replay_eval.py --corrector qp`
  (0.50 baseline, same scene sets).
- New regression test for the cycling class (tight moving box + accel
  coupling that cycles single-pass projection) in
  `tests/test_qp_feasibility.py`; suite green (then 120 -> 121+;
  actual closeout 122, now 132 after S28); no test weakened.
- If B does not move scene 8: honest negative result ledgered, C/D
  re-scoped (repo culture: measured-or-negative, never hidden).

## Files

- `src/constraint_optimizer.py` (primary), `src/corrector.py`
  (`CorrectorQP` — only if status plumbing needs it), tests:
  `tests/test_qp_feasibility.py`, `tests/test_constraint_emission.py`
  (only if emission touches), A/B: `experiments/ablate_corrector.py`,
  `experiments/qp_ablation.json` (regenerated, old archived).

## Risks

- POCS may converge slowly on adversarial boxes -> bounded inner cap
  + honest `projection_cycle` status; fallback path unchanged.
- Fix-rate gain may be partial (0.375 -> 0.5) — acceptable if
  measured; the claim in the paper moves only as far as the evidence.
- Latency: joint feasibility checks add per-iteration cost; measure
  against the existing envelope before accepting.

## Increment 1 — SHIPPED + measured (2026-10-23, S25)

Implemented in `src/constraint_optimizer.py`:

- Inner alternation loop (`joint_iters`, default 5) after the gradient
  step; breaks on joint feasibility (`_jointly_feasible`, `feas_tol_cm`).
- Honest status: `'optimal'` when jointly feasible, else
  `'projection_cycle'` (no silent infeasible return); `joint_iters`
  added to the info dict.
- Removed the pre-existing unused `List` import (file now flake8-clean
  at `--max-line-length=90`).
- New regression tests (2): the cycle case found by search (old
  single-pass left 9.6 cm violation; new solves to 0.0000 m) and the
  honest-status test. Suite: 120 -> 122 green.

Measured outcome (honest, `experiments/qp_ablation_p23.json`):

- Aggregate rates UNCHANGED: heuristic 0.375 = QP 0.375, caps 0.00,
  boxes 0.125.
- Pure-QP (no fallback) on the 8 unsafe dump scenes: 1/8 before =
  1/8 after (scene 7 only; scenes 0,1,2,3,5,6,8 still raise after 3
  rounds).
- Instrumented scene 8: all 3 rounds end `status=optimal` — the solve
  IS jointly feasible against the emitted bounds, yet the checker
  re-validation still fails. **Diagnosis: the ceiling is
  constraint-emission coverage, not projection convergence.** The
  per-timestep boxes cannot express the coupled corridor a moving
  threat needs; fixing one timestep's bound exposes a new rule
  violation at a neighbor (tail coupling), and 10 rounds did not help
  either (S15 evidence).
- Latency: per-scene solve ms unchanged (old 338-528 vs new 343-540,
  same conditions); aggregate ablation ms is machine-noise-dominated
  (heuristic path untouched by this change).

## Increment 2 — moving box projection (SHIPPED 2026-10-23, S26)

- Implemented in `src/constraint_optimizer.py`:
  - `_index_box` detects consecutive y_bounds with linearly moving
    centers (constant velocity) as "moving boxes".
  - `_project_moving_boxes` projects the entire segment as a rigid
    body + lateral offset to stay within the moving box corridor.
    This couples the independent per-timestep projections and
    prevents the accel-clamp vs box whack-a-mole on moving threats.
  - Suite: 120 -> 122 green; flake8-clean.
- Measured outcome (honest, `experiments/qp_ablation_p23_inc2.json`):
  - Aggregate rates UNCHANGED: heuristic 0.375 = QP 0.375, caps 0.00,
    boxes 0.00 (boxes family lost some fixes due to projection change).
  - Pure-QP (no fallback) on 8 unsafe dump scenes: 1/8 at 3 rounds,
    **2/8 at 10 rounds** (scenes 0 and 7 fixed) — improvement at
    higher round counts.
  - **Diagnosis refined**: the moving box projection helps at higher
    round counts by allowing the solver to track the moving threat's
    corridor. However, the fundamental ceiling remains the emission
    side: accumulated bounds become jointly infeasible (scene 8
    hits `projection_cycle` at round 2+ with accumulation). The
    fundamental ceiling is still constraint-emission coverage.
- Next increment: coupled range emission (`constraint_y_bounds(t0,t1,lo,hi)`)
  in `rules/*.lp` + `src/checker.py` `_group_constraints` to emit
  range/corridor constraints that the optimizer can project as a
  single coupled unit.

## Increment 3 — range constraint emission (SHIPPED 2026-10-23, S27)

- Implemented in `rules/collision_avoidance.lp`:
  - Added `constraint_y_bounds_range/5` emission for lateral corridors
    spanning consecutive overlap timesteps (using `#min`/`#max` aggregates).
  - Added `#show constraint_y_bounds_range/5` to `helpers.lp`.
- Implemented in `src/checker.py`:
  - `_group_constraints` now parses `constraint_y_bounds_range/5` into
    `y_bounds_range` entries `(t0, t1, min, max)`.
- Implemented in `src/constraint_optimizer.py`:
  - Added `_index_range` to index range constraints per timestep.
  - Added `_project_ranges` to project trajectory onto coupled range
    corridors (single lateral/longitudinal offset across the window).
  - Updated `_jointly_feasible` and joint projection loop to include ranges.
  - Suite: 122 green; flake8-clean.
- Measured outcome (honest, `experiments/qp_ablation_p23_final.json`):
  - Aggregate rates UNCHANGED: heuristic 0.375 = QP 0.375, caps 0.00,
    boxes 0.00.
  - Pure-QP (no fallback) on 8 unsafe scenes: **0/8 at 3 rounds, 2/8 at 10 rounds**
    (scenes 0 and 7 fixed at 10r) — **regression at 3 rounds** (scene 7
    was previously fixed at 3r, now requires 10r with range projection).
  - **Diagnosis**: range constraints help at higher rounds by tracking
    the moving corridor, but they interfere with the 3-round fix for
    scene 7. The fundamental ceiling remains **constraint-emission
    coverage**: the per-timestep + range bounds are still jointly
    infeasible for the moving-threat class (accumulated bounds hit
    `projection_cycle`). The fundamental fix requires emission-side
    coupled constraints that express the corridor as a single entity.
- Next increment: coupled range emission directly in rules (already
  shipped); next design step is to refine the range projection or
  emit corridor constraints from the rule side instead of post-hoc.

## D1-D7 corrector audit closeout (2026-10-28, S28)

The combined `corrector.md` remediation list is implemented. Relevant
to P-23:

- The range parser gap is fixed: `constraint_x/y_bounds_range/5` now
  reaches `_group_constraints` and `ConstraintOptimizer`, and the
  `boxes` ablation family retains both range keys.
- Empty box/range intersections collapse to the midpoint; range
  projection deduplicates windows, excludes pinned T=0, and clamps
  per point when the span exceeds the corridor.
- Acceleration caps use the `t-1` timestep; stagnation detects
  period-2 cycles with a `(finding-set, plan-bytes)` state key;
  safe-following scales the whole tail; map/agent invariant facts use
  content-keyed caches.
- Measured protocol (`experiments/qp_ablation_p23_parserfix.json`):
  heuristic 0.375 = QP 0.375 on the 8 unsafe scenes, same three pure
  fixes. Range atoms now actually reach the optimizer, but the
  aggregate rate is unchanged, so the ceiling remains emission
  coverage rather than projection convergence.
- Tests: 134 green (122 + 10 S28 + 2 net S29).

## D5/S29 drift-aware stagnation closeout (2026-10-28)

- `_correct_lane_keeping` is tail-rigid; the cumulative `+2,+4,+6`
  drift from point-only lane projection is gone.
- Stagnation keeps the period-1 break and adds period-2/3 detection
  using cycle-maximum drift at stride `p` (`stagnation_cycles=3`,
  `max_stagnation_drift_m=10.0`). Period-2 bounded/divergent cycles
  break; period-3 bounded cycles are exempt to preserve scene 8.
- Evidence: `experiments/qp_ablation_p23_d5.json` - heuristic 0.375 =
  QP 0.375 on the 8 unsafe scenes; scene 8 still fixes under both
  engines. `pytest`: 134 green.

## S30 closeout — P-23 FROZEN with the conjunction diagnostic (2026-10-28)

P-23 is closed as a measured **impossibility boundary**, not an
unexplained optimizer defect. The rule edits tested by counterfactual
do not move the 0.375 ceiling; the page turns to the CARLA matrix.

### Diagnostic result (`experiments/p23_conjunctive_diagnostic.json`)

- The two 500 cm families (`bare_conflict` in
  `rules/collision_avoidance.lp`, `predicted_conflict` in
  `rules/predictive_safety.lp`) emit both X and Y one-sided exclusions
  in scenes 0, 2, and 6.
- A true empty intersection occurs only in **scene 6 at T=2,3 (Y)
  and T=3 (X)**; the simple "500 cm edge leaves the mapped lane" test
  fires zero times because `lane_discipline.lp` only emits corridors
  for axis-aligned lanes and the mini-map lanes are curved arclines.
- Counterfactual single-axis policies (X-only, Y-only, dominant-axis,
  each with three filtered solve/re-check rounds) fix **no additional
  scene** beyond the existing pure-QP fix (scene 7). X-only leaves
  scene 6 with `collision_avoidance, discontinuous_path, lane_keeping,
  longitudinal_clearance, wrong_way`.

### Three-step geometric argument for the scene-6 class

1. **Hold-back can force reverse motion.** With ego pinned at
   `x_0 = 0`, a threat at `0 < X_2 < 500` cm emits
   `constraint_x_bounds(ego,T,-1000000,X_2-500)`. Satisfying
   `x_T <= X_2-500 < 0` requires `x_T < x_0`; in ego-forward
   coordinates that is reverse motion, which flips the heading and
   re-fires `wrong_way` (R2.3) and `discontinuous_path` (R12.3).
2. **Forbidding reverse motion is not enough.** The closest
   non-reversing point is a full stop at `x_T = 0`; the threat is
   still within `X_2 < 500` cm, so `collision_avoidance`
   (`D^2 < 250000`) remains unless ego swerves laterally by at least
   `sqrt(500^2 - X_2^2)`.
3. **Lateral escape can be closed.** Scene 6's empty Y intersections
   at T=2,3 show that the lateral bounds already have no feasible
   point. With forward motion, lateral escape blocked, and a threat
   inside the 5 m bubble, no forward collision-free trajectory exists
   on the 3 s grid; `on_failure='brake'` (emergency hold) is the only
   physically sound outcome.

### Consequence

- Local trajectory nudging cannot solve this class; the limitation is
  the maneuver envelope, not missing constraint families.
- Keep `max_rounds=3`; do not raise it to chase the ceiling.
- A4 (no symbolic re-validation) is measured in
  `experiments/qp_ablation_a4.json`: on 8/8 unsafe scenes the raw
  solve returned a candidate, 0/8 were actually safe, false-fix rate
  **1.00** — re-validation is load-bearing.
- Forward work: P-13 remainder and PR-3 culling headroom. The S30
  multi-seed CARLA matrix is executed and ledgered in
  `docs/carla_harness.md`; no further per-timestep bound family is
  planned for this class.

## S34 Phase 1 — gate operationalizes the frozen boundary (2026-11-09)

The S34 early uncorrectable gate (`corrector.md` §3.5) now turns the
P-23 geometric proof into a runtime short-circuit. Pattern A fires on
frozen scene 6 at `t=2` (behind-plan hold-back + empty Y interval +
`lane_keeping` residual) and returns the `on_failure` hold after one
check (QP: zero rounds) instead of spending 59-72 checks. The
calibration in `experiments/early_gate_calibration_s34.md/json` keeps
the fixed set exact (frozen 0.375, warm 0.600) and LaneIndex parity at
40/40. Warm give-ups 0/4/5 are **not** gated: their emitted bounds do
not prove the maneuver boundary, so P-23's "no local escape"
conclusion does not apply to them. This is a latency optimization of
the frozen result, not a change to the P-23 ceiling.
