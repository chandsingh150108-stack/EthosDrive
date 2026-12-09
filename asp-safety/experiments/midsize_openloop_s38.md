# S38 - Mid-size open-loop benchmark

Source: `synthetic` · scenarios: 40 · copies: 4 · interstep: True

_synthetic set is open-loop and derived from ten real contexts; CommonRoad XML/PB is wired; highD/inD/Fail2Drive remain stubs_

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | Oracle | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 19/40 | 11/32 | 17/40 | 80.1 | 6.640 | 299.81 | 4846.37 |
| asp_qp | 19/40 | 11/32 | 17/40 | 80.2 | 6.664 | 476.06 | 5143.74 |
| micp | 13/40 | 5/32 | 16/40 | 79.5 | 5.677 | 7.97 | 14.23 |
| none | 8/40 | 0/32 | 17/40 | 78.4 | 5.623 | 0.00 | 0.00 |
| smt | 12/40 | 4/32 | 17/40 | 79.6 | 5.632 | 59.14 | 191.25 |
| stl | 14/40 | 6/32 | 15/40 | 83.0 | 5.390 | 49.96 | 115.66 |

## Neutral oracle components

| Method | Collision | Lane | Speed | Comfort | Min clearance m | Progress m |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 0.07 | 0.10 | 0.00 | 0.00 | 6.57 | 2.86 |
| asp_qp | 0.07 | 0.10 | 0.00 | 0.00 | 6.57 | 3.07 |
| micp | 0.05 | 0.42 | 0.00 | 0.00 | 6.40 | 8.05 |
| none | 0.10 | 0.50 | 0.00 | 0.00 | 6.43 | 8.40 |
| smt | 0.05 | 0.40 | 0.00 | 0.03 | 6.43 | 7.96 |
| stl | 0.03 | 0.17 | 0.00 | 0.03 | 6.57 | 8.16 |

## Paired tests (matched scenes; A - B)

| A | B | n | b01/b10 | McNemar p | ΔL2 [95% CI] | ΔOracle [95% CI] |
|---|---|---:|---|---:|---|---|
| asp_heuristic | asp_qp | 40 | 0/0 | 1 | -0.023 [-0.096, +0.039] | -0.102 [-0.251, +0.000] |
| asp_heuristic | micp | 40 | 0/6 | 0.0312 | +0.963 [+0.100, +1.830] | +0.557 [-1.617, +2.793] |
| asp_heuristic | none | 40 | 0/11 | 0.000977 | +1.017 [+0.087, +1.953] | +1.728 [-0.368, +3.865] |
| asp_heuristic | smt | 40 | 0/7 | 0.0156 | +1.008 [+0.158, +1.864] | +0.466 [-1.627, +2.651] |
| asp_heuristic | stl | 40 | 1/6 | 0.125 | +1.250 [+0.363, +2.150] | -2.878 [-4.199, -1.530] |
| asp_qp | micp | 40 | 0/6 | 0.0312 | +0.987 [+0.141, +1.842] | +0.659 [-1.526, +2.896] |
| asp_qp | none | 40 | 0/11 | 0.000977 | +1.041 [+0.126, +1.958] | +1.830 [-0.269, +3.982] |
| asp_qp | smt | 40 | 0/7 | 0.0156 | +1.031 [+0.195, +1.878] | +0.568 [-1.535, +2.772] |
| asp_qp | stl | 40 | 1/6 | 0.125 | +1.273 [+0.402, +2.162] | -2.776 [-4.098, -1.429] |
| micp | none | 40 | 0/5 | 0.0625 | +0.054 [-0.075, +0.197] | +1.171 [+0.206, +2.371] |
| micp | smt | 40 | 0/1 | 1 | +0.045 [+0.004, +0.103] | -0.091 [-0.758, +0.458] |
| micp | stl | 40 | 1/0 | 1 | +0.286 [+0.096, +0.504] | -3.435 [-5.297, -1.738] |
| none | smt | 40 | 4/0 | 0.125 | -0.009 [-0.161, +0.140] | -1.262 [-2.565, -0.105] |
| none | stl | 40 | 6/0 | 0.0312 | +0.233 [-0.047, +0.491] | -4.606 [-6.463, -2.804] |
| smt | stl | 40 | 2/0 | 0.5 | +0.242 [+0.070, +0.438] | -3.344 [-5.208, -1.615] |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual | MICP residual |
|---|---:|---:|---:|---:|---:|
| collision_avoidance | 15 | 15 | 12 | 13 | 12 |
| cut_in | 11 | 11 | 9 | 9 | 9 |
| discontinuous_path | - | - | - | - | 1 |
| excess_accel | - | - | - | 1 | 1 |
| excess_decel | - | - | - | 1 | - |
| lane_keeping | 4 | 4 | 4 | 6 | 6 |
| lateral_accel | - | - | - | 1 | - |
| lateral_clearance | 0 | 0 | 1 | 1 | 1 |
| longitudinal_clearance | 5 | 5 | 5 | 8 | 7 |
| rear_end_risk | - | - | 1 | 2 | 2 |
| uncontrolled_priority | 0 | 0 | 11 | 11 | 11 |
| unsafe_lane_change_gap | 5 | 5 | 2 | 4 | 4 |
| wrong_way | 0 | 0 | 9 | 10 | 9 |

## Honest reading

- The synthetic set changes the surrounding agents, not the ego
  plan, so it measures robustness to context shifts, not new routes.
- CommonRoad XML/PB is wired (`--source commonroad` or
  `--source commonroad-selftest`); highD/inD/Fail2Drive remain stubs.
- DS/SR/HM are closed-loop metrics and are not reported here; the
  closed-loop protocol is experiments/midsize_closed_loop.py.
