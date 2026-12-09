# S38 - CommonRoad benchmark directory

Directory: `C:\data\commonroad_s38`
Scenarios: 5
All methods scored by the same ASP checker.


Source: `commonroad` · scenarios: 5 · copies: 1 · interstep: True

_CommonRoad directory: lanelet-route pure-pursuit ego plans where a route exists (CV fallback otherwise); recorded obstacle predictions where available; gt equals pred, so L2 is not meaningful._

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 2/5 | 2/5 | 3/5 | 6.954 | 329.31 | 727.59 |
| asp_qp | 2/5 | 2/5 | 3/5 | 6.954 | 505.42 | 968.32 |
| none | 0/5 | 0/5 | 3/5 | 0.000 | 0.00 | 0.00 |
| smt | 1/5 | 1/5 | 4/5 | 1.043 | 79.38 | 187.90 |
| stl | 1/5 | 1/5 | 3/5 | 3.446 | 47.95 | 131.44 |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual |
|---|---:|---:|---:|---:|
| collision_avoidance | 3 | 3 | 1 | 1 |
| cut_in | 0 | 0 | 0 | 0 |
| discontinuous_path | 0 | 0 | 0 | 2 |
| excess_accel | 0 | 0 | 0 | 1 |
| excess_decel | 1 | 1 | 1 | 3 |
| lane_keeping | 0 | 0 | 0 | 1 |
| lateral_accel | 0 | 0 | 0 | 2 |
| lateral_clearance | 0 | 0 | 1 | 3 |
| longitudinal_clearance | 1 | 1 | 2 | 1 |
| rear_end_risk | 0 | 0 | 1 | 1 |
| unsafe_lane_change_gap | 0 | 0 | 1 | 0 |
| wrong_way | 0 | 0 | 0 | 1 |

## Honest reading

- CommonRoad source: the ego plan is a lanelet-route pure-pursuit
  plan (official route IDs when available, in-repo fallback
  otherwise); `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
