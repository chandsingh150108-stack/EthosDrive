# S36 Phase 3 — Curvilinear Frenet repair (default ON)

Heuristic budget: first 4 iterations; QP budget: first 2 rounds.
20 contexts (10 frozen + 10 warm).

| Engine | Fixed off | Fixed on | Checks off -> on | Mean ms off -> on |
|---|---|---|---|---|
| heuristic | 11 | 12 | 241 -> 116 | 1092 -> 534 |
| qp | 11 | 12 | 0 -> 0 | 1253 -> 671 |

A4: 8/8 returned, 0 safe, false-fix 1.00.

Rates: frozen 0.375 unchanged in both modes; warm 0.600 -> 0.700
with Frenet. Fixed sets never shrink; Warm 0 is gained by the lane projection
and Warm 6/7 retain their fixes after the 4-iteration budget
falls back to Cartesian. Default is now True; set
`frenet_repair_enabled=False` to reproduce S35.
