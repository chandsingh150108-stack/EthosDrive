# S35 Phase 2 — Convergent Damping Diagnostic Preamble

Status: written before code (S35 §1.1). Baseline: `v1.0-s34`
(commit `42400f6`). Sources: `experiments/iteration_trace_s34.json`
(frozen dump, scenes 6/7) and
`experiments/iteration_trace_warm_s34.json` (warm contexts, scenes
6/7). No frozen artifact is overwritten by S35.

## Confirmed topology (heuristic engine)

| Scene | Entries | Pattern | Diagnosis |
|---|---|---|---|
| Frozen 6 | 64 | `longitudinal_clearance` t=0 (+2 m) x3 -> `lane_keeping` t=0 (-6 m), repeat | near-period-3 cross-group oscillation; exact-set stagnation misses the one-step phase offset |
| Frozen 7 | 10 | `lane_keeping` t=1 (+4.4 m) -> `excess_accel` t=1/2 (0.4-0.7 m) chain | short comfort chain; no triangle |
| Warm 6 | 72 | collision/lateral t=1 (+2 m) -> lane t=1 (-6.57 m), then comfort chatter, repeat | cross-group oscillation with comfort chatter |
| Warm 7 | 70 | `longitudinal_clearance` t=0 (+2 m) x2 -> `lane_keeping` t=0 (-4 m), repeat | same near-period-3 class as frozen 6 |

Representative warm-7 trace (entry -> applied group, drift):

```
1: collision/longitudinal_clearance t=0 +2.0 m   drift 0.0
2: collision/longitudinal_clearance t=0 +2.0 m   drift 2.0
3: lane/lane_keeping               t=0 -4.0 m   drift 4.0
4: collision/longitudinal_clearance t=0 +2.0 m   drift 4.0
5: collision/longitudinal_clearance t=0 +2.0 m   drift 6.0
6: lane/lane_keeping               t=0 -4.0 m   drift 8.0
```

The lateral collision strategy shifts the **whole tail** from `t=0`,
while the lane strategy at `t=0` moves only the anchor point. The tail
therefore ratchets left while point 0 is repeatedly reset, so drift
grows even though each pair of corrections undoes the other at `t=0`.
This is the concrete mechanism the joint step must remove.

## S34 gate interaction (important scope note)

The S34 two-pattern early gate (Phase 1) now prunes frozen scene 6
before the fixpoint (Pattern A: behind-plan hold-back + closed lateral
interval + `lane_keeping` residual). The pre-gate 64-entry trace above
is therefore historical for frozen 6; the live Phase 2 targets are the
**fixed** warm scenes 6 and 7 (71/69 real checks in S34). Frozen 6
remains a give-up and is not a damping target.

## Cost accounting

`last_stats["checks"]` includes memo hits. S35 reports
`real_checks = checks - memo_hits` so a memo-heavy scene (warm 5:
10 real checks, 61 memo hits) is not mistaken for a convergence win.
QP spends its three constrained rounds before falling back, so the
heuristic fallback inherits damping unchanged.

## Acceptance gates (S35 §1.4, locked)

Damping stays opt-in until all of the following hold on
`experiments/trajs.json` (10 frozen) and
`experiments/warm_contexts_s34.json` (10 warm):

- frozen fixed >= 0.375; warm fixed >= 0.600;
- warm scenes 6 and 7 stay fixed;
- A4 false-fix stays 1.00;
- real Clingo checks and mean latency decrease.

If no net win is available without risking scenes 6/7/8, the default
stays `convergence_damping_enabled=False` and this document records
the null.

## Measured result (2026-11-11) — PASS, default flipped on

Artifact: `experiments/convergence_damping_s35.json` (CPU-only; both
engines; `checks` are real checks = `checks - memo_hits`).

| Dataset | Engine | Fixed (off -> on) | Real checks | Mean ms |
|---|---|---|---|---|
| frozen (10) | heuristic | 0.375 -> **0.375** | 66 -> 69 | 666 -> 749 |
| frozen (10) | qp | 0.375 -> **0.375** | 14 -> 14 | 861 -> 912 |
| warm (10) | heuristic | 0.600 -> **0.600** | 257 -> **172** | 3249 -> **2216** |
| warm (10) | qp | 0.600 -> **0.600** | 167 -> **82** | 3435 -> **2693** |

- Fixed sets are identical: frozen `{3,7,8}`, warm
  `{2,3,6,7,8,9}`.
- Warm scenes 6 and 7 remain fixed; real checks drop 71 -> 33 and
  69 -> 22 (heuristic). Frozen scene 8 (bounded period-3 recovery)
  stays at 10 checks.
- Combined over both datasets: 323 -> 241 real checks (-25%) and
  mean latency -24% (heuristic); QP fallback 167 -> 82 (-51%).
- A4 no-revalidation: 8/8 candidates returned, 0/8 safe, false-fix
  **1.00**.
- Frozen heuristic pays +3 real checks (scene 5 memo churn); warm
  saves 85. The net win is positive without touching scenes 6/7/8.

## Implementation notes from the measurement

- The warm-6 win is the `max_step_m=6.0` guard on the lane group
  (a 6.57 m lane projection otherwise overshoots and re-fires).
  The cap is lane-only so collision steps on give-up scenes keep
  their memo-repeating behavior.
- The warm-7 win is the cycle-2 triangle joint step (13 steps).
- `damping_two_cycle_enabled` measured harmful (frozen scene 0 added
  9 checks, warm scenes gained nothing); default remains false.
- A closed-lane guard (`sidewalk_encroachment`,
  `bike_lane_encroachment`, `restricted_lane`) exempts the frozen
  scene-8 class from the joint step; without it the bounded p3 cycle
  loses its fix.

Decision: `convergence_damping_enabled=True` default; set it to
`False` to reproduce S34 dynamics exactly.

## Scope fence

The CARLA 45-run matrix and the frozen `calibration_baseline.json` /
`replay_*_s29/s32/s34` artifacts were produced before S35 and were not
rerun; they remain the frozen S30/S34 references. S35's measured
numbers are the CPU-only `convergence_damping_s35.json` table above.
The open-loop fixed-set parity is the gate; no closed-loop claim is
changed by this pass.
