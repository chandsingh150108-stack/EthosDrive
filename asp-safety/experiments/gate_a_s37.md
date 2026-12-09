# S37 Gate A - Frame-corrected L2 and anchor-locked baseline

Frozen 10-scene warm contexts; CPU-only; no model re-run.
Inter-step check: True

| Set | Engine | N | L2 mean | Initial safe | Newly fixed / unsafe | Anchor-valid fixed / unsafe | Start-state uncorrectable |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | heuristic | 10 | 8.737 | 0/10 | 3/10 (0.300) | 3/10 (0.300) | 4 |
| frame | heuristic | 10 | 5.623 | 2/10 | 3/8 (0.375) | 3/8 (0.375) | 2 |
| raw | qp | 10 | 8.737 | 0/10 | 3/10 (0.300) | 3/10 (0.300) | 4 |
| frame | qp | 10 | 5.623 | 2/10 | 3/8 (0.375) | 3/8 (0.375) | 2 |

| Scene | Set | Engine | L2 | Initial | Final | Anchor valid | Residual |
|---:|---|---|---:|---|---|---|---|
| 0 | raw | heuristic | 6.608 | unsafe | unsafe | True | collision_avoidance, lane_keeping, sidewalk_encroachment, wrong_way |
| 1 | raw | heuristic | 5.409 | unsafe | unsafe | True | lane_keeping, wrong_way |
| 2 | raw | heuristic | 2.127 | unsafe | safe | True | - |
| 3 | raw | heuristic | 9.705 | unsafe | safe | True | - |
| 4 | raw | heuristic | 2.054 | unsafe | unsafe | True | collision_avoidance, cut_in, longitudinal_clearance, uncontrolled_priority, unsafe_lane_change_gap |
| 5 | raw | heuristic | 18.244 | unsafe | unsafe | True | cut_in, lane_keeping |
| 6 | raw | heuristic | 7.644 | unsafe | unsafe | True | collision_avoidance, lane_keeping, lateral_clearance |
| 7 | raw | heuristic | 21.096 | unsafe | unsafe | True | lane_keeping, lateral_clearance, longitudinal_clearance |
| 8 | raw | heuristic | 12.006 | unsafe | safe | True | - |
| 9 | raw | heuristic | 2.480 | unsafe | unsafe | True | cut_in |
| 0 | frame | heuristic | 2.462 | unsafe | unsafe | True | collision_avoidance |
| 1 | frame | heuristic | 1.159 | unsafe | unsafe | True | lane_keeping |
| 2 | frame | heuristic | 2.825 | unsafe | safe | True | - |
| 3 | frame | heuristic | 7.368 | unsafe | safe | True | - |
| 4 | frame | heuristic | 2.735 | unsafe | unsafe | True | collision_avoidance, cut_in, uncontrolled_priority |
| 5 | frame | heuristic | 12.004 | unsafe | unsafe | True | collision_avoidance, cut_in, longitudinal_clearance, unsafe_lane_change_gap |
| 6 | frame | heuristic | 3.057 | unsafe | safe | True | - |
| 7 | frame | heuristic | 13.461 | safe | safe | True | - |
| 8 | frame | heuristic | 8.249 | safe | safe | True | - |
| 9 | frame | heuristic | 2.909 | unsafe | unsafe | True | cut_in, wrong_way |
| 0 | raw | qp | 6.608 | unsafe | unsafe | True | collision_avoidance, lane_keeping, sidewalk_encroachment, wrong_way |
| 1 | raw | qp | 5.409 | unsafe | unsafe | True | lane_keeping, wrong_way |
| 2 | raw | qp | 2.127 | unsafe | safe | True | - |
| 3 | raw | qp | 9.705 | unsafe | safe | True | - |
| 4 | raw | qp | 2.054 | unsafe | unsafe | True | collision_avoidance, cut_in, longitudinal_clearance, uncontrolled_priority, unsafe_lane_change_gap |
| 5 | raw | qp | 18.244 | unsafe | unsafe | True | cut_in, lane_keeping |
| 6 | raw | qp | 7.644 | unsafe | unsafe | True | collision_avoidance, lane_keeping, lateral_clearance |
| 7 | raw | qp | 21.096 | unsafe | unsafe | True | lane_keeping, lateral_clearance, longitudinal_clearance |
| 8 | raw | qp | 12.006 | unsafe | safe | True | - |
| 9 | raw | qp | 2.480 | unsafe | unsafe | True | cut_in |
| 0 | frame | qp | 2.462 | unsafe | unsafe | True | collision_avoidance |
| 1 | frame | qp | 1.159 | unsafe | unsafe | True | lane_keeping |
| 2 | frame | qp | 2.825 | unsafe | safe | True | - |
| 3 | frame | qp | 7.368 | unsafe | safe | True | - |
| 4 | frame | qp | 2.735 | unsafe | unsafe | True | collision_avoidance, cut_in, uncontrolled_priority |
| 5 | frame | qp | 12.004 | unsafe | unsafe | True | collision_avoidance, cut_in, longitudinal_clearance, unsafe_lane_change_gap |
| 6 | frame | qp | 3.057 | unsafe | safe | True | - |
| 7 | frame | qp | 13.461 | safe | safe | True | - |
| 8 | frame | qp | 8.249 | safe | safe | True | - |
| 9 | frame | qp | 2.909 | unsafe | unsafe | True | cut_in, wrong_way |
