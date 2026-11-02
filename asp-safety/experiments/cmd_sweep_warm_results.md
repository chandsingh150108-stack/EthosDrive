# Nav-command sweep — warm N-2 results (P-13, 2026-11-01)

Same protocol as `cmd_sweep_results.md` (2026-09-26, cold), but each
command is evaluated through a fresh 5-frame N-2 temporal sequence
(`begin_sequence` -> 4 history frames + eval frame -> `end_sequence`)
with pose-derived `ego_status`. 10 mini scenes, CUDA, RTX 4050.

Command layout (upstream `nuscenes_converter.py`, authoritative for the
checkpoint): `[1,0,0]=Right`, `[0,1,0]=Left`, `[0,0,1]=Straight`; the
head is selected by `argmax` in `decoder.py`. `expected` below maps GT
lateral intent (`|y3| > 2 m`) to that layout.

| scene | gt_y3 | intent   | L2(cmd0) | L2(cmd1) | L2(cmd2) | winner | expected |
|-------|-------|----------|----------|----------|----------|--------|----------|
| 0 | +3.67 | left     |  7.78 |  9.42 |  8.11 | cmd0 | cmd1 |
| 1 | -0.10 | straight |  6.28 |  7.51 |  6.43 | cmd0 | cmd2 |
| 2 | -0.00 | straight |  2.39 |  2.27 |  0.00 | cmd2 | cmd2 |
| 3 | +0.31 | straight | 11.41 | 12.97 | 11.98 | cmd0 | cmd2 |
| 4 | -0.00 | straight |  2.31 |  1.43 |  0.01 | cmd2 | cmd2 |
| 5 | +0.04 | straight | 21.31 | 22.26 | 21.42 | cmd0 | cmd2 |
| 6 | -0.47 | straight |  8.94 | 10.22 |  9.00 | cmd0 | cmd2 |
| 7 | +0.16 | straight | 24.65 | 26.60 | 26.01 | cmd0 | cmd2 |
| 8 | +0.35 | straight | 13.98 | 15.67 | 14.56 | cmd0 | cmd2 |
| 9 | -0.06 | straight |  2.77 |  0.93 |  0.53 | cmd2 | cmd2 |

Means: cmd0 **10.18** / cmd1 10.93 / cmd2 9.80. Wins: cmd0 7, cmd1 0,
cmd2 3. Expected-layout matches: **3/10**.

## Verdict: keep default `[1,0,0]`

- Warm inference did **not** sharpen head selection: cmd1 never wins,
  and the single left-turn scene (0) is won by cmd0 (converter "Right").
  The converter's physical labels are therefore not recoverable from
  planning geometry on this checkpoint.
- cmd2 has the lowest mean L2 (9.80 vs 10.18) but only by winning the
  near-static straight scenes (2, 4, 9); it loses on the other seven,
  including every high-error scene. That is a scene-difficulty
  effect, not reliable intent conditioning.
- Per the pre-registered decision rule (switch only on a consistent L2
  win **and** higher intent accuracy), the default stays `[1,0,0]`;
  baseline provenance is preserved (`calibration_*`, `replay_*`,
  `qp_ablation*` all ran with cmd0).
- Cold (`cmd_sweep_results.md`) and warm agree on the ordering of head
  quality (cmd1 worst; cmd2 best on straight scenes), so the earlier
  cold conclusion stands under warm inference.

`docs/api_reference.md`, `docs/data_contracts.md` §2a and
`docs/sparsedrive_integration.md` now record the converter layout, the
retained default, and the `estimate_ego_status` observability limits.

Artifact: `experiments/cmd_sweep_warm.json`.
