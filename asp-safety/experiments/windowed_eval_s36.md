# S36 Phase 4 — Strided Window Evaluation

Windows are 4-point / 3 s contexts from `warm_windows_s36.json`.
Scene-clustered CIs resample whole scenes (windows are not
independent).

| Engine | Windows | Fix rate [window CI] | Cluster CI | L2 m | ms |
|---|---|---|---|---|---|
| heuristic | 80 | 0.838 [0.750, 0.912] | [0.725, 0.938] | 9.05 | 560 |
| qp | 80 | 0.850 [0.762, 0.925] | [0.738, 0.950] | 9.05 | 588 |

## Paired heuristic vs QP

- Paired McNemar: {'b01': 1, 'b10': 0, 'n_discordant': 1, 'p_value': 1.0}
- Paired cluster diff: {'point': -0.0125, 'lo': -0.0375, 'hi': 0.0, 'n': 80, 'n_clusters': 10, 'n_boot': 10000, 'alpha': 0.05, 'mean_a': 0.8375, 'mean_b': 0.85}

Caveats: windows overlap in scene history but not in anchor,
scene-clustered CIs are the inferential unit, and the mini split
remains a small convenience sample.
