# S38 - CommonRoad benchmark directory

Directory: `C:\data\commonroad_s38`
Scenarios: 5
All methods scored by the same ASP checker.


Source: `commonroad` · scenarios: 5 · copies: 1 · interstep: True

_CommonRoad directory: official route-planner lanelet IDs where available, in-repo lanelet-route fallback otherwise; Frenet ego planner; recorded obstacle predictions where available; gt equals pred, so L2 is not meaningful._

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | Oracle | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 1/5 | 1/5 | 4/5 | 63.2 | 8.166 | 327.88 | 834.00 |
| asp_qp | 1/5 | 1/5 | 4/5 | 63.2 | 8.166 | 481.90 | 1053.16 |
| micp | 0/5 | 0/5 | 4/5 | 86.1 | 0.890 | 9.18 | 15.05 |
| none | 0/5 | 0/5 | 4/5 | 87.7 | 0.000 | 0.00 | 0.00 |
| smt | 0/5 | 0/5 | 4/5 | 85.9 | 0.945 | 75.83 | 117.61 |
| stl | 3/5 | 3/5 | 1/5 | 85.3 | 5.520 | 70.52 | 112.26 |

## Neutral oracle components

| Method | Collision | Lane | Speed | Comfort | Min clearance m | Progress m |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 0.40 | 0.00 | 0.00 | 0.40 | 3.49 | 2.54 |
| asp_qp | 0.40 | 0.00 | 0.00 | 0.40 | 3.49 | 2.54 |
| micp | 0.00 | 0.00 | 0.00 | 0.60 | 7.06 | 14.56 |
| none | 0.00 | 0.00 | 0.00 | 0.40 | 5.03 | 16.69 |
| smt | 0.00 | 0.00 | 0.00 | 0.60 | 6.83 | 14.31 |
| stl | 0.00 | 0.00 | 0.00 | 0.00 | 7.31 | 7.91 |

## Paired tests (matched scenes; A - B)

| A | B | n | b01/b10 | McNemar p | ΔL2 [95% CI] | ΔOracle [95% CI] |
|---|---|---:|---|---:|---|---|
| asp_heuristic | asp_qp | 5 | 0/0 | 1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| asp_heuristic | micp | 5 | 0/1 | 1 | +7.276 [+2.147, +12.336] | -22.940 [-47.628, -0.764] |
| asp_heuristic | none | 5 | 0/1 | 1 | +8.166 [+2.221, +14.110] | -24.532 [-48.668, -0.764] |
| asp_heuristic | smt | 5 | 0/1 | 1 | +7.220 [+2.147, +12.267] | -22.773 [-47.462, -0.764] |
| asp_heuristic | stl | 5 | 2/0 | 0.5 | +2.646 [-0.017, +5.309] | -22.105 [-42.783, -1.945] |
| asp_qp | micp | 5 | 0/1 | 1 | +7.276 [+2.147, +12.336] | -22.940 [-47.628, -0.764] |
| asp_qp | none | 5 | 0/1 | 1 | +8.166 [+2.221, +14.110] | -24.532 [-48.668, -0.764] |
| asp_qp | smt | 5 | 0/1 | 1 | +7.220 [+2.147, +12.267] | -22.773 [-47.462, -0.764] |
| asp_qp | stl | 5 | 2/0 | 0.5 | +2.646 [-0.017, +5.309] | -22.105 [-42.783, -1.945] |
| micp | none | 5 | 0/0 | 1 | +0.890 [+0.000, +2.460] | -1.592 [-5.604, +0.828] |
| micp | smt | 5 | 0/0 | 1 | -0.055 [-0.138, +0.000] | +0.167 [+0.000, +0.500] |
| micp | stl | 5 | 3/0 | 0.25 | -4.630 [-7.398, -1.783] | +0.835 [-2.889, +5.337] |
| none | smt | 5 | 0/0 | 1 | -0.945 [-2.598, +0.000] | +1.759 [-0.828, +6.104] |
| none | stl | 5 | 3/0 | 0.25 | -5.520 [-8.801, -2.080] | +2.427 [-1.653, +6.507] |
| smt | stl | 5 | 3/0 | 0.25 | -4.575 [-7.343, -1.742] | +0.669 [-3.021, +5.170] |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual | MICP residual |
|---|---:|---:|---:|---:|---:|
| collision_avoidance | 4 | 4 | 1 | 1 | 1 |
| cut_in | 1 | 1 | 0 | 0 | 0 |
| excess_decel | 1 | 1 | 0 | 3 | 4 |
| lateral_accel | 0 | 0 | 0 | 1 | 1 |
| lateral_clearance | 0 | 0 | 0 | 3 | 3 |
| longitudinal_clearance | 2 | 2 | 0 | 0 | 0 |
| rear_end_risk | 0 | 0 | 0 | 1 | 1 |
| unsafe_lane_change_gap | 1 | 1 | 0 | 0 | 0 |
| wrong_way | - | - | 1 | - | - |

## Honest reading

- CommonRoad source: the ego plan is a route-following Frenet
  plan (official route IDs when available, in-repo fallback
  otherwise); `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
