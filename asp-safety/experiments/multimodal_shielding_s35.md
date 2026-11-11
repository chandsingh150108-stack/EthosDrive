# S35 Phase 3 — Multimodal K-Best Shielding (Measured Null)

Status: closed as a measured **null** (2026-11-11). Baseline
`v1.0-s34` (`42400f6`) + S35 Phase 2 damping. No frozen artifact is
overwritten.

## Artifacts

- `experiments/warm_multimodal_s35.json` — one warm N-2 GPU pass,
  10 scenes, selected-command K=6 modes + all three command heads
  (3,6,6,2) + scores.
- `experiments/multimodal_shielding_s35.json` — CPU-only K=1 vs K=6,
  heuristic + QP.
- `experiments/multimodal_shielding_s35_k18.json` — exploratory
  3-command x 6-mode (K=18) row.
- Code: `src/mode_selector.py`, planner `predict_multimodal` /
  `predict_frame_multimodal`, pipeline `multimodal/top_k`, harness
  `--multimodal/--top-k/--max-repair-modes`.

## K=6 result (primary scope)

| Engine | K=1 fixed | K=6 fixed | Lift scenes | L2 (K=1 -> K=6) | Mean ms |
|---|---|---|---|---|---|
| heuristic | 0.60 | **0.60** | none | 10.184 -> 10.184 | 1765 -> 3105 |
| qp | 0.60 | **0.60** | none | 10.184 -> 10.184 | 1915 -> 3389 |

- Fixed sets are identical: `{2,3,6,7,8,9}`.
- Every scene selected mode 0 after one screen of all 6 modes;
  no native-safe hop and no repair hop. `modes_checked = 6`.
- Mean pairwise mode diversity is 1.44 m, so the modes are not
  duplicates; they simply do not contain a safe alternative for the
  four give-up scenes (0, 1, 4, 5).
- Paired bootstrap diff 0.000 [0.000, 0.000]; McNemar p=1.0.
- K=6 costs 6 checks per scene, so latency rises (the null is not
  free). K=1 remains the default.

## Exploratory K=18 row

| Engine | K=1 fixed | K=18 fixed | Lift scenes | L2 (K=1 -> K=18) | Mean ms |
|---|---|---|---|---|---|
| heuristic | 0.60 | **0.60** | none | 10.184 -> 9.952 | 1710 -> 4483 |
| qp | 0.60 | **0.60** | none | 10.184 -> 9.952 | 1925 -> 4674 |

- Scene 1 selected a cross-command mode (index 13) that improved L2
  but still did not clear the ASP findings; no scene changed its fixed
  status.
- Diversity rises to 1.82 m; the cost is 18 checks per scene.
- K=18 remains exploratory and is not enabled by default.

## Why the null is credible

The warm give-up scenes (0, 1, 4, 5) are the same class S34/S35
already diagnosed as a maneuver boundary: the emitted bounds leave no
local escape (off-road start / re-route), so selecting a different
neural mode does not change the verdict. The corrector, not the
selector, is the binding constraint.

## Decision

- Keep `multimodal=False` and `top_k=1` as the default.
- Keep `MultimodalShield` and the planner/harness APIs for future
  domain retraining or mode-space changes; `--top-k 6` reproduces this
  table.
- No superiority claim is made for K=6 or K=18.
