# S37 — Strided Window Evaluation (frame-corrected)

Input: `experiments/warm_windows_s36_frame_s37.json`;
`interstep_check=True`; anchor contract enabled; CPU-only.
Windows are 4-point / 3 s contexts; zero-agent windows are
reported separately and excluded from the agent-bearing rate.

## All windows

| Engine | N | Initial safe | Final safe | Newly fixed / unsafe | Anchor-valid / unsafe | Uncorrectable | L2 m | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 80 | 36/80 | 64/80 | 28/44 (0.636 [0.500, 0.773]; cluster [0.421, 0.792]) | 28/44 (0.636) | 6 | 6.18 | 315 |
| qp | 80 | 36/80 | 64/80 | 28/44 (0.636 [0.500, 0.773]; cluster [0.421, 0.792]) | 28/44 (0.636) | 6 | 6.18 | 362 |

## Agent-bearing windows

| Engine | N | Initial safe | Final safe | Newly fixed / unsafe | Anchor-valid / unsafe | Uncorrectable | L2 m | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic | 38 | 11/38 | 22/38 | 11/27 (0.407 [0.222, 0.593]; cluster [0.214, 0.625]) | 11/27 (0.407) | 6 | 6.51 | 505 |
| qp | 38 | 11/38 | 22/38 | 11/27 (0.407 [0.222, 0.593]; cluster [0.214, 0.625]) | 11/27 (0.407) | 6 | 6.51 | 593 |

## Paired heuristic vs constrained projection

- All windows: {'n': 80, 'mcnemar': {'b01': 0, 'b10': 0, 'n_discordant': 0, 'p_value': 1.0}, 'cluster_diff': {'point': 0.0, 'lo': 0.0, 'hi': 0.0, 'n': 80, 'n_clusters': 10, 'n_boot': 10000, 'alpha': 0.05, 'mean_a': 0.8, 'mean_b': 0.8}}
- Agent-bearing: {'n': 38, 'mcnemar': {'b01': 0, 'b10': 0, 'n_discordant': 0, 'p_value': 1.0}, 'cluster_diff': {'point': 0.0, 'lo': 0.0, 'hi': 0.0, 'n': 38, 'n_clusters': 10, 'n_boot': 10000, 'alpha': 0.05, 'mean_a': 0.5789473684210527, 'mean_b': 0.5789473684210527}}

Caveats: window intervals treat windows as independent; the
scene-clustered intervals resample whole scenes and are the
inferential unit. Zero-agent windows dominate the all-window
rate and are not evidence of interactive repair.
