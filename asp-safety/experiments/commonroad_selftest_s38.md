# S38 - Mid-size open-loop benchmark

Source: `commonroad-selftest` · scenarios: 1 · copies: 4 · interstep: True

_synthetic set is open-loop and derived from ten real contexts; CommonRoad XML/PB is wired; highD/inD/Fail2Drive remain stubs_

| Method | Final safe | Newly fixed / unsafe | Collision proxy residual | L2 mean | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| asp_heuristic | 1/1 | 1/1 | 0/1 | 15.000 | 183.06 | 183.06 |
| asp_qp | 1/1 | 1/1 | 0/1 | 15.000 | 410.96 | 410.96 |
| none | 0/1 | 0/1 | 1/1 | 0.000 | 0.00 | 0.00 |
| smt | 1/1 | 1/1 | 0/1 | 12.125 | 39.99 | 39.99 |
| stl | 0/1 | 0/1 | 1/1 | 7.772 | 240.12 | 240.12 |

## Per-rule conformance (each method)

| Rule | ASP-heur residual | ASP-QP residual | STL residual | SMT residual |
|---|---:|---:|---:|---:|
| collision_avoidance | 0 | 0 | 1 | 0 |
| lateral_clearance | 0 | 0 | 1 | 0 |
| longitudinal_clearance | 0 | 0 | 1 | 0 |

## Honest reading

- CommonRoad source: the ego plan is a lanelet-route pure-pursuit
  plan (official route IDs when available, in-repo fallback
  otherwise); `gt = pred`, so L2 is not meaningful for this source.
- Official scenarios contain signals, right-of-way, and map detail
  the CV adapter does not model; treat this as a shield stress test,
  not a CommonRoad benchmark score.
- DS/SR/HM are closed-loop metrics; see midsize_closed_loop.py.
