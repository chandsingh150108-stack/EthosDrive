# S38 - CommonRoad benchmark directory

Directory: `experiments\commonroad_fixture_s38`
Scenarios: 6
All methods scored by the same ASP checker.


Source: `commonroad` · scenarios: 6 · copies: 1 · interstep: True

_CommonRoad directory: official route-planner lanelet IDs where available, in-repo lanelet-route fallback otherwise; Frenet ego planner; recorded obstacle predictions where available; gt equals pred, so L2 is not meaningful._

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | Oracle | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 6/6 | 4/4 | 0/6 | 83.0 | 9.750 | 84.31 | 165.67 |
| asp_qp | 6/6 | 4/4 | 0/6 | 83.0 | 9.750 | 216.88 | 309.99 |
| micp | 6/6 | 4/4 | 0/6 | 86.3 | 7.245 | 5.82 | 16.28 |
| none | 2/6 | 0/4 | 4/6 | 94.7 | 0.000 | 0.00 | 0.00 |
| smt | 6/6 | 4/4 | 0/6 | 86.3 | 7.245 | 23.20 | 43.17 |
| stl | 6/6 | 4/4 | 0/6 | 84.6 | 8.531 | 45.51 | 122.45 |

## Neutral oracle components

| Method | Collision | Lane | Speed | Comfort | Min clearance m | Progress m |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 0.00 | 0.00 | 0.00 | 0.00 | 7.50 | 4.50 |
| asp_qp | 0.00 | 0.00 | 0.00 | 0.00 | 7.50 | 4.50 |
| micp | 0.00 | 0.00 | 0.00 | 0.00 | 5.83 | 9.44 |
| none | 0.00 | 0.00 | 0.00 | 0.00 | 4.67 | 24.00 |
| smt | 0.00 | 0.00 | 0.00 | 0.00 | 5.83 | 9.44 |
| stl | 0.00 | 0.00 | 0.00 | 0.00 | 6.94 | 6.94 |

## Paired tests (matched scenes; A - B)

| A | B | n | b01/b10 | McNemar p | ΔL2 [95% CI] | ΔOracle [95% CI] |
|---|---|---:|---|---:|---|---|
| asp_heuristic | asp_qp | 6 | 0/0 | 1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| asp_heuristic | micp | 6 | 0/0 | 1 | +2.505 [+0.729, +4.354] | -3.292 [-6.167, -0.667] |
| asp_heuristic | none | 6 | 0/4 | 0.125 | +9.750 [+3.750, +15.750] | -11.667 [-18.333, -5.000] |
| asp_heuristic | smt | 6 | 0/0 | 1 | +2.505 [+0.729, +4.354] | -3.292 [-6.167, -0.667] |
| asp_heuristic | stl | 6 | 0/0 | 1 | +1.219 [+0.281, +2.250] | -1.625 [-3.000, -0.375] |
| asp_qp | micp | 6 | 0/0 | 1 | +2.505 [+0.729, +4.354] | -3.292 [-6.167, -0.667] |
| asp_qp | none | 6 | 0/4 | 0.125 | +9.750 [+3.750, +15.750] | -11.667 [-18.333, -5.000] |
| asp_qp | smt | 6 | 0/0 | 1 | +2.505 [+0.729, +4.354] | -3.292 [-6.167, -0.667] |
| asp_qp | stl | 6 | 0/0 | 1 | +1.219 [+0.281, +2.250] | -1.625 [-3.000, -0.375] |
| micp | none | 6 | 0/4 | 0.125 | +7.245 [+2.078, +12.745] | -8.375 [-14.597, -2.458] |
| micp | smt | 6 | 0/0 | 1 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| micp | stl | 6 | 0/0 | 1 | -1.286 [-2.125, -0.448] | +1.667 [+0.292, +3.069] |
| none | smt | 6 | 4/0 | 0.125 | -7.245 [-12.745, -2.078] | +8.375 [+2.458, +14.597] |
| none | stl | 6 | 4/0 | 0.125 | -8.531 [-14.250, -2.812] | +10.042 [+3.750, +16.208] |
| smt | stl | 6 | 0/0 | 1 | -1.286 [-2.125, -0.448] | +1.667 [+0.292, +3.069] |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual | MICP residual |
|---|---:|---:|---:|---:|---:|
| collision_avoidance | 0 | 0 | 0 | 0 | 0 |
| lateral_clearance | 0 | 0 | 0 | 0 | 0 |

## Honest reading

- CommonRoad source: the ego plan is a route-following Frenet
  plan (official route IDs when available, in-repo fallback
  otherwise); `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
