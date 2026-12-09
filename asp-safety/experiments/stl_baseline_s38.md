# S38 - ASP vs STL/SMT/MICP baselines on the ten warm contexts

Frame-corrected warm contexts; CPU-only; all methods scored by
the same ASP checker (`interstep_check=True`).

The STL baseline models speed, lane keeping, following, comfort
and clearance only. The SMT baseline adds a z3 formulation with a
conservative L1 speed cap and axis-aligned clearance. MICP is a
HiGHS MILP with a 12-gon Euclidean speed cap and octagonal
clearance. All are scored by ASP and by the independent neutral
oracle. Where the map has no posted limit the speed cap is 13.4 m/s;
clearance is aligned with the 5 m ASP bubble.

| Method | N | Final | Fixed/unsafe | Collision | L2 |
|---|---:|---:|---:|---:|---:|
| asp_heuristic | 10 | 5/10 | 3/8 | 4/10 | 6.394 |
| asp_qp | 10 | 5/10 | 3/8 | 4/10 | 6.401 |
| micp | 10 | 3/10 | 1/8 | 4/10 | 5.649 |
| smt | 10 | 2/10 | 0/8 | 5/10 | 5.621 |
| stl | 10 | 4/10 | 2/8 | 4/10 | 5.371 |

## Latency (ms)

| Method | n | p50 | p95 | p99 | mean | max |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 10 | 270.46 | 4539.04 | 4562.57 | 1453.62 | 4568.45 |
| asp_qp | 10 | 618.03 | 5117.15 | 5188.94 | 1691.75 | 5206.89 |
| checker | 10 | 120.13 | 151.19 | 156.31 | 118.15 | 157.59 |
| micp | 10 | 13.57 | 31.35 | 37.91 | 15.26 | 39.55 |
| smt | 10 | 69.50 | 236.89 | 263.89 | 93.54 | 270.63 |
| stl | 10 | 96.13 | 113.13 | 114.30 | 66.55 | 114.59 |

Reference lines: REDriver plan validation <2.5 ms; Repair-to-Drive
repair mean 114.2 ms. These are different hosts and rule sets, so
compare orders of magnitude, not exact values.

## Neutral oracle (independent of ASP)

| Method | Oracle | Collision | Lane viol | Speed viol | Comfort viol | Min clearance m |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 81.0 | 0.00 | 0.10 | 0.00 | 0.00 | 7.01 |
| asp_qp | 81.0 | 0.00 | 0.10 | 0.00 | 0.00 | 7.01 |
| micp | 79.5 | 0.00 | 0.50 | 0.00 | 0.00 | 6.80 |
| smt | 80.6 | 0.00 | 0.40 | 0.00 | 0.00 | 6.92 |
| stl | 84.4 | 0.00 | 0.10 | 0.00 | 0.00 | 7.02 |

## Paired tests (matched scenes; A - B)

| A | B | n | b01/b10 | McNemar p | ΔL2 [95% CI] | ΔOracle [95% CI] |
|---|---|---:|---|---:|---|---|
| asp_heuristic | asp_qp | 10 | 0/0 | 1 | -0.007 [-0.020, +0.000] | +0.000 [+0.000, +0.000] |
| asp_heuristic | micp | 10 | 0/2 | 0.5 | +0.745 [-0.985, +2.574] | +1.475 [-2.867, +5.947] |
| asp_heuristic | smt | 10 | 0/3 | 0.25 | +0.773 [-0.918, +2.554] | +0.396 [-3.499, +4.661] |
| asp_heuristic | stl | 10 | 0/1 | 1 | +1.023 [-0.637, +2.780] | -3.400 [-5.242, -1.730] |
| asp_qp | micp | 10 | 0/2 | 0.5 | +0.752 [-0.973, +2.576] | +1.475 [-2.867, +5.947] |
| asp_qp | smt | 10 | 0/3 | 0.25 | +0.779 [-0.906, +2.554] | +0.396 [-3.499, +4.661] |
| asp_qp | stl | 10 | 0/1 | 1 | +1.030 [-0.632, +2.786] | -3.400 [-5.242, -1.730] |
| micp | smt | 10 | 0/1 | 1 | +0.028 [-0.042, +0.125] | -1.079 [-3.349, +0.112] |
| micp | stl | 10 | 1/0 | 1 | +0.278 [+0.043, +0.559] | -4.875 [-8.491, -1.376] |
| smt | stl | 10 | 2/0 | 0.5 | +0.250 [+0.051, +0.483] | -3.796 [-7.456, -0.411] |

## Per-rule conformance (STL)

| Rule | Initial scenes | Residual scenes | Fixed | New | Fix rate |
|---|---:|---:|---:|---:|---:|
| collision_avoidance | 4 | 2 | 2 | 0 | 0.50 |
| cut_in | 3 | 3 | 0 | 0 | 0.00 |
| lane_keeping | 4 | 1 | 3 | 0 | 0.75 |
| longitudinal_clearance | 1 | 1 | 0 | 0 | 0.00 |
| uncontrolled_priority | 2 | 2 | 0 | 0 | 0.00 |
| unsafe_lane_change_gap | 1 | 0 | 1 | 0 | 1.00 |
| wrong_way | 1 | 2 | 0 | 1 | 0.00 |

## Per-scene

| Scene | Method | Initial | Final | Residual | L2 | Latency ms |
|---:|---|---|---|---|---:|---:|
| 0 | asp_heuristic | unsafe | unsafe | collision_avoidance | 6.241 | 4568.5 |
| 1 | asp_heuristic | unsafe | unsafe | lane_keeping | 4.972 | 111.8 |
| 2 | asp_heuristic | unsafe | safe | - | 0.000 | 366.9 |
| 3 | asp_heuristic | unsafe | safe | - | 10.105 | 137.7 |
| 4 | asp_heuristic | unsafe | unsafe | collision_avoidance, cut_in, unsafe_lane_change_gap | 0.002 | 3608.3 |
| 5 | asp_heuristic | unsafe | unsafe | collision_avoidance, cut_in | 17.956 | 1066.0 |
| 6 | asp_heuristic | unsafe | safe | - | 2.504 | 174.0 |
| 7 | asp_heuristic | safe | safe | - | 13.461 | 0.0 |
| 8 | asp_heuristic | safe | safe | - | 8.249 | 0.0 |
| 9 | asp_heuristic | unsafe | unsafe | cut_in | 0.450 | 4503.1 |
| 0 | asp_qp | unsafe | unsafe | collision_avoidance | 6.241 | 5206.9 |
| 1 | asp_qp | unsafe | unsafe | lane_keeping | 4.972 | 124.7 |
| 2 | asp_qp | unsafe | safe | - | 0.000 | 778.5 |
| 3 | asp_qp | unsafe | safe | - | 10.105 | 457.5 |
| 4 | asp_qp | unsafe | unsafe | collision_avoidance, cut_in, unsafe_lane_change_gap | 0.002 | 3782.6 |
| 5 | asp_qp | unsafe | unsafe | collision_avoidance, cut_in | 17.956 | 1411.0 |
| 6 | asp_qp | unsafe | safe | - | 2.570 | 148.8 |
| 7 | asp_qp | safe | safe | - | 13.461 | 0.0 |
| 8 | asp_qp | safe | safe | - | 8.249 | 0.0 |
| 9 | asp_qp | unsafe | unsafe | cut_in | 0.450 | 5007.5 |
| 0 | micp | unsafe | unsafe | collision_avoidance | 2.462 | 39.5 |
| 1 | micp | unsafe | unsafe | lane_keeping, wrong_way | 1.744 | 21.3 |
| 2 | micp | unsafe | safe | - | 2.517 | 19.2 |
| 3 | micp | unsafe | unsafe | uncontrolled_priority | 7.346 | 15.9 |
| 4 | micp | unsafe | unsafe | collision_avoidance, cut_in, uncontrolled_priority | 2.735 | 5.8 |
| 5 | micp | unsafe | unsafe | cut_in, longitudinal_clearance | 12.010 | 13.9 |
| 6 | micp | unsafe | unsafe | lane_keeping | 3.057 | 6.8 |
| 7 | micp | safe | safe | - | 13.461 | 8.0 |
| 8 | micp | safe | safe | - | 8.249 | 8.8 |
| 9 | micp | unsafe | unsafe | cut_in, wrong_way | 2.909 | 13.2 |
| 0 | smt | unsafe | unsafe | collision_avoidance | 2.462 | 40.6 |
| 1 | smt | unsafe | unsafe | lane_keeping, wrong_way | 1.744 | 86.5 |
| 2 | smt | unsafe | unsafe | longitudinal_clearance, wrong_way | 2.100 | 47.6 |
| 3 | smt | unsafe | unsafe | uncontrolled_priority | 7.346 | 74.6 |
| 4 | smt | unsafe | unsafe | collision_avoidance, cut_in, uncontrolled_priority | 2.735 | 24.8 |
| 5 | smt | unsafe | unsafe | cut_in, longitudinal_clearance | 12.149 | 270.6 |
| 6 | smt | unsafe | unsafe | lane_keeping | 3.057 | 23.4 |
| 7 | smt | safe | safe | - | 13.461 | 195.7 |
| 8 | smt | safe | safe | - | 8.249 | 107.2 |
| 9 | smt | unsafe | unsafe | cut_in, wrong_way | 2.909 | 64.4 |
| 0 | stl | unsafe | unsafe | collision_avoidance | 2.570 | 97.0 |
| 1 | stl | unsafe | unsafe | lane_keeping, wrong_way | 1.405 | 95.2 |
| 2 | stl | unsafe | safe | - | 1.419 | 114.6 |
| 3 | stl | unsafe | unsafe | uncontrolled_priority | 7.336 | 43.1 |
| 4 | stl | unsafe | unsafe | collision_avoidance, cut_in, uncontrolled_priority | 2.569 | 100.8 |
| 5 | stl | unsafe | unsafe | cut_in, longitudinal_clearance | 11.783 | 111.3 |
| 6 | stl | unsafe | safe | - | 2.010 | 97.8 |
| 7 | stl | safe | safe | - | 13.461 | 1.8 |
| 8 | stl | safe | safe | - | 8.249 | 1.9 |
| 9 | stl | unsafe | unsafe | cut_in, wrong_way | 2.909 | 1.9 |

## Honest reading

- The STL baseline is a rule subset, so a low ASP final-safe rate
  is expected when the initial violation is a cut-in, wrong-way,
  or right-of-way case the STL specs do not model.
- STL speed repair can fire where ASP is silent (no posted limits on
  nuScenes), so the two methods do not see identical objectives.
- SMT satisfies its own linear specs on `sat` scenes but can still
  leave ASP residuals (wrong-way, longitudinal clearance) because the
  SMT subset and thresholds differ; `unsat` returns the original plan.
  This is a measured limitation, not a bug.
- MICP is a stronger MILP encoding than z3 (Euclidean-polygon speed,
  octagonal clearance), but it is still a linearised approximation and
  is time-limited; its status and neutral-oracle score are reported.
- These are ten open-loop contexts, not a closed-loop benchmark;
  see experiments/midsize_* for the scale-out work.
