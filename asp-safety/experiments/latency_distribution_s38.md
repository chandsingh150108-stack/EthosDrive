# S38 - Latency distribution

Frame-corrected warm contexts; repeats=2; CPU-only.
Correctors are measured on unsafe scenes; the checker on all scenes.

| Series | n | p50 | p95 | p99 | mean | max |
|---|---:|---:|---:|---:|---:|---:|
| checker_bare_all | 20 | 122.51 | 156.97 | 191.27 | 120.78 | 199.85 |
| checker_interstep_all | 20 | 134.86 | 195.62 | 195.94 | 133.87 | 196.02 |
| asp_heuristic_unsafe | 16 | 873.49 | 5697.00 | 6044.31 | 2031.01 | 6131.13 |
| asp_qp_unsafe | 16 | 1424.00 | 6210.43 | 6228.49 | 2503.64 | 6233.00 |
| stl_all | 20 | 48.77 | 133.26 | 144.81 | 53.67 | 147.70 |
| stl_violated | 12 | 86.55 | 139.34 | 146.03 | 87.09 | 147.70 |

## Reference lines

| Reference | ms |
|---|---:|
| REDriver_plan_validation_avg | 2.50 |
| REDriver_plan_validation_max | 12.00 |
| RepairToDrive_repair_mean | 114.20 |

REDriver and Repair-to-Drive are different hosts, languages and rule
sets. This table is for order-of-magnitude honesty: the checker is in
the tens-of-ms range, the correctors are in the seconds range.

## Per-scene

| Scene | Initial | Checker bare p50 | Corrector heur p50 | QP p50 | STL p50 |
|---:|---|---:|---:|---:|---:|
| 0 | unsafe | 105.18 | 4783.80 | 6169.14 | 3.18 |
| 1 | unsafe | 162.89 | 120.10 | 124.70 | 113.25 |
| 2 | unsafe | 130.79 | 454.89 | 1037.23 | 134.06 |
| 3 | unsafe | 94.14 | 201.65 | 652.89 | 62.60 |
| 4 | unsafe | 107.00 | 3262.04 | 3828.55 | 46.63 |
| 5 | unsafe | 103.22 | 1348.60 | 1803.03 | 48.77 |
| 6 | unsafe | 97.24 | 235.28 | 223.36 | 117.21 |
| 7 | safe | 139.93 | 145.90 | 126.70 | 4.10 |
| 8 | safe | 121.21 | 142.66 | 133.73 | 3.40 |
| 9 | unsafe | 146.24 | 5841.71 | 6190.21 | 3.53 |
