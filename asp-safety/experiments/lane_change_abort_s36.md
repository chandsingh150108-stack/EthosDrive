# S36 Phase 2 — lane-change abort (measured null)

Opt-in `lane_change_abort_enabled`; Frenet repair disabled to
isolate this track. 20 contexts (10 frozen + 10 warm).

| Engine | Fixed off | Fixed on | Mean checks off -> on | Warm 4 off -> on |
|---|---|---|---|---|
| heuristic | 11 | 11 | 12.1 -> 15.2 | False -> False |
| qp | 11 | 11 | 0.0 -> 0.0 | False -> False |

Result: the origin-lane corridor/abort does not rescue Warm 4
(the dense multi-agent conflict remains) and does not expand the
fixed set. The flag stays default False; the constraint emission
is still gated for future curved-lane work.
