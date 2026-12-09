# S38 - CommonRoad benchmark directory

Directory: `C:\data\commonroad_s38`
Scenarios: 5
All methods scored by the same ASP checker.


Source: `commonroad` · scenarios: 5 · copies: 1 · interstep: True

_CommonRoad directory: nominal CV ego plan from each planning-problem initial state; gt equals pred, so L2 is not meaningful; safety metrics are._

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 2/5 | 0/3 | 3/5 | 9.272 | 295.46 | 656.89 |
| asp_qp | 2/5 | 0/3 | 3/5 | 9.272 | 565.67 | 932.92 |
| none | 2/5 | 0/3 | 3/5 | 0.000 | 0.00 | 0.00 |
| smt | 2/5 | 0/3 | 3/5 | 0.216 | 30.41 | 284.84 |
| stl | 4/5 | 2/3 | 1/5 | 2.178 | 27.62 | 44.26 |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual |
|---|---:|---:|---:|---:|
| collision_avoidance | 3 | 3 | 1 | 1 |
| cut_in | 0 | 0 | 0 | 1 |
| excess_decel | 1 | 1 | - | - |
| lateral_clearance | 0 | 0 | 0 | 2 |
| longitudinal_clearance | 0 | 0 | 0 | 1 |
| unsafe_lane_change_gap | 0 | 0 | 0 | 0 |

## Honest reading

- CommonRoad source: the ego plan is a nominal CV rollout, not a
  planner; `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
