# S34 Phase 1 - Early-Gate Calibration

Generated 2026-11-09T17:16:06; CPU-only.
Ratios: 1.0, 2.0, 3.0.

## Summary

| config | unsafe | frozen fixed rate | warm fixed rate | gated | gate checks/rounds | mean ms |
|---|---|---|---|---|---|---|
| heuristic@1.0 | 18 | 0.375 | 0.600 | 3 | 1,1,1 | 1400 |
| qp@1.0 | 18 | 0.375 | 0.600 | 3 | 0,0,0 | 1592 |
| heuristic@2.0 | 18 | 0.375 | 0.600 | 1 | 1 | 1397 |
| qp@2.0 | 18 | 0.375 | 0.600 | 1 | 0 | 1599 |
| heuristic@3.0 | 18 | 0.375 | 0.600 | 1 | 1 | 1404 |
| qp@3.0 | 18 | 0.375 | 0.600 | 1 | 0 | 1626 |

## Ratio knee

- Fixed scenes sit at ratio0 <= 0.09; the off-road give-up (warm/frozen scene 1) sits at ratio0 = 1.14.
- 1.0x adds the scene-1 give-up on both dumps with zero fixed-set trips (GT and pred); 2.0x and 3.0x add nothing.
- Calibrated default: `off_road_ratio = 1.0` (was 3.0 in the pre-calibration plan).
- Pattern A (boxed-in) is ratio-independent and additionally requires `lane_keeping` at the same timestep; that guard is what keeps held-out GT bounds from tripping.


## Gate triggers (pred)

| source | scene | ratio | t | reason | residual | ratio0 |
|---|---|---|---|---|---|---|
| frozen | 1 | 1.0 | 0 | off_road_start |  | 1.14 |
| frozen | 6 | 1.0 | 2 | boxed_in | collision_avoidance,lane_keeping | 0.2 |
| frozen | 6 | 2.0 | 2 | boxed_in | collision_avoidance,lane_keeping | 0.2 |
| frozen | 6 | 3.0 | 2 | boxed_in | collision_avoidance,lane_keeping | 0.2 |
| warm | 1 | 1.0 | 0 | off_road_start |  | 1.14 |

## Fixed-set audit

PASS: no fixed scene tripped or lost its fix.

## LaneIndex parity

PASS: 40/40 contexts exact.

## Membership benchmark (ego + agents, best-of-3)

Loop mean 22.33 ms -> LaneIndex mean 7.28 ms (mean speedup 2.7x over 20 pred contexts).

## Per-scene rows

- frozen scene 0 pred: safe=False ratio0=0.11 gate2=False gate3=False rules=collision_avoidance,lane_departure,lane_keeping,longitudinal_clearance,sidewalk_encroachment,wrong_way
- frozen scene 0 gt: safe=False ratio0=0.11 gate2=False gate3=False rules=collision_avoidance,lane_departure,uncontrolled_priority,unsafe_lane_change_gap
- frozen scene 1 pred: safe=False ratio0=1.14 gate2=False gate3=False rules=lane_keeping,longitudinal_clearance,wrong_way
- frozen scene 1 gt: safe=False ratio0=1.14 gate2=False gate3=False rules=collision_avoidance,lane_keeping
- frozen scene 2 pred: safe=False ratio0=0.04 gate2=False gate3=False rules=collision_avoidance,longitudinal_clearance,unsafe_lane_change_gap
- frozen scene 2 gt: safe=False ratio0=0.04 gate2=False gate3=False rules=collision_avoidance
- frozen scene 3 pred: safe=False ratio0=0.09 gate2=False gate3=False rules=lane_departure,longitudinal_clearance,wrong_way
- frozen scene 3 gt: safe=True ratio0=0.09 gate2=False gate3=False rules=
- frozen scene 4 pred: safe=True ratio0=0.21 gate2=False gate3=False rules=
- frozen scene 4 gt: safe=False ratio0=0.21 gate2=False gate3=False rules=collision_avoidance,unsafe_lane_change_gap
- frozen scene 5 pred: safe=False ratio0=0.04 gate2=False gate3=False rules=lane_departure,lane_keeping
- frozen scene 5 gt: safe=True ratio0=0.04 gate2=False gate3=False rules=lane_departure
- frozen scene 6 pred: safe=False ratio0=0.2 gate2=True gate3=True rules=collision_avoidance,lane_keeping,longitudinal_clearance
- frozen scene 6 gt: safe=False ratio0=0.2 gate2=False gate3=False rules=collision_avoidance,longitudinal_clearance
- frozen scene 7 pred: safe=False ratio0=0.05 gate2=False gate3=False rules=lane_keeping
- frozen scene 7 gt: safe=True ratio0=0.05 gate2=False gate3=False rules=
- frozen scene 8 pred: safe=False ratio0=0.01 gate2=False gate3=False rules=lane_keeping,longitudinal_clearance
- frozen scene 8 gt: safe=False ratio0=0.01 gate2=False gate3=False rules=collision_avoidance,lane_keeping,longitudinal_clearance
- frozen scene 9 pred: safe=True ratio0=0.12 gate2=False gate3=False rules=
- frozen scene 9 gt: safe=True ratio0=0.12 gate2=False gate3=False rules=
- warm scene 0 pred: safe=False ratio0=0.11 gate2=False gate3=False rules=collision_avoidance,lane_departure,lane_keeping,sidewalk_encroachment,wrong_way
- warm scene 0 gt: safe=False ratio0=0.11 gate2=False gate3=False rules=collision_avoidance,lane_departure
- warm scene 1 pred: safe=False ratio0=1.14 gate2=False gate3=False rules=lane_keeping,wrong_way
- warm scene 1 gt: safe=False ratio0=1.14 gate2=False gate3=False rules=lane_keeping,uncontrolled_priority
- warm scene 2 pred: safe=False ratio0=0.04 gate2=False gate3=False rules=longitudinal_clearance
- warm scene 2 gt: safe=True ratio0=0.04 gate2=False gate3=False rules=
- warm scene 3 pred: safe=False ratio0=0.09 gate2=False gate3=False rules=lane_departure,longitudinal_clearance,wrong_way
- warm scene 3 gt: safe=False ratio0=0.09 gate2=False gate3=False rules=uncontrolled_priority
- warm scene 4 pred: safe=False ratio0=0.21 gate2=False gate3=False rules=collision_avoidance,cut_in,longitudinal_clearance,uncontrolled_priority,unsafe_lane_change_gap
- warm scene 4 gt: safe=False ratio0=0.21 gate2=False gate3=False rules=collision_avoidance,cut_in,longitudinal_clearance,unsafe_lane_change_gap
- warm scene 5 pred: safe=False ratio0=0.04 gate2=False gate3=False rules=cut_in,lane_departure,lane_keeping
- warm scene 5 gt: safe=False ratio0=0.04 gate2=False gate3=False rules=collision_avoidance,lane_departure,lateral_clearance,longitudinal_clearance,uncontrolled_priority
- warm scene 6 pred: safe=False ratio0=0.2 gate2=False gate3=False rules=collision_avoidance,lane_keeping,lateral_clearance
- warm scene 6 gt: safe=True ratio0=0.2 gate2=False gate3=False rules=
- warm scene 7 pred: safe=False ratio0=0.05 gate2=False gate3=False rules=lane_keeping,lateral_clearance,longitudinal_clearance
- warm scene 7 gt: safe=True ratio0=0.05 gate2=False gate3=False rules=
- warm scene 8 pred: safe=False ratio0=0.01 gate2=False gate3=False rules=collision_avoidance,lane_keeping
- warm scene 8 gt: safe=False ratio0=0.01 gate2=False gate3=False rules=lane_keeping,uncontrolled_priority
- warm scene 9 pred: safe=False ratio0=0.12 gate2=False gate3=False rules=cut_in
- warm scene 9 gt: safe=False ratio0=0.12 gate2=False gate3=False rules=cut_in
