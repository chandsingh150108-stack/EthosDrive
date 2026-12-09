# S38 - CommonRoad benchmark directory

Directory: `experiments\commonroad_fixture_s38`
Scenarios: 6
All methods scored by the same ASP checker.


Source: `commonroad` · scenarios: 6 · copies: 1 · interstep: True

_CommonRoad directory: official route-planner lanelet IDs where available, in-repo lanelet-route fallback otherwise; recorded obstacle predictions where available; gt equals pred, so L2 is not meaningful._

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| none | 0/6 | 0/6 | 6/6 | 0.000 | 0.00 | 0.00 |
| asp_heuristic | 6/6 | 6/6 | 0/6 | 12.000 | 84.47 | 119.10 |
| asp_qp | 6/6 | 6/6 | 0/6 | 12.000 | 250.20 | 303.58 |
| stl | 5/6 | 5/6 | 1/6 | 8.772 | 50.18 | 123.83 |
| smt | 6/6 | 6/6 | 0/6 | 7.729 | 28.10 | 58.66 |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual |
|---|---:|---:|---:|---:|
| collision_avoidance | 0 | 0 | 1 | 0 |
| lateral_clearance | 0 | 0 | 0 | 0 |
| longitudinal_clearance | 0 | 0 | 1 | 0 |

## Honest reading

- CommonRoad source: the ego plan is a lanelet-route pure-pursuit
  plan (official route IDs when available, in-repo fallback
  otherwise); `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
