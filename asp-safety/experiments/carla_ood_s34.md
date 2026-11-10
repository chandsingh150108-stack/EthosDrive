# S34 Phase 4 - CARLA Neural-Planner OOD Diagnostic

Generated 2026-11-10T18:48:34; single frame, cold predict; no scenario playback.

## Orientation / channel check

| frame | top20 mean | bottom20 mean | top brighter |
|---|---|---|---|
| CARLA current (BGR, no row flip) | 82.5 | 137.2 | False |
| CARLA row-flipped | 137.2 | 82.5 | True |
| nuScenes CAM_FRONT | 181.3 | 95.7 | True |

Channel means (CARLA current BGR): [139.0, 132.7, 122.6]; nuScenes RGB: [102.6, 103.1, 101.1].

The code path is BGRA -> BGR channel reorder only (no row flip). The doc claim of a vertical flip is stale; the diagnostic tests whether adding one helps.

## Planner ablations (same frame, cold predict)

| variant | lateral end m | max abs lateral m | forward end m | ms |
|---|---|---|---|---|
| current_bgr_noflip | 5.06 | 5.06 | 21.9 | 3704 |
| rowflip_bgr | 6.64 | 6.64 | 19.4 | 2835 |
| rgb_noflip | 5.94 | 5.94 | 21.2 | 2971 |
| rowflip_rgb | 5.47 | 5.47 | 22.1 | 2817 |
| current_bgr_noflip_nav_straight | 0.25 | 0.25 | 20.4 | 2907 |
| rowflip_bgr_nav_straight | 1.50 | 1.50 | 21.5 | 2675 |
| rgb_noflip_nav_straight | 0.44 | 0.44 | 19.5 | 2773 |
| rowflip_rgb_nav_straight | 0.94 | 0.94 | 24.6 | 2711 |

## Decision

Best variant by max |lateral|: **current_bgr_noflip_nav_straight** (0.25 m vs current 5.06 m; reduction 4.81 m).

The dominant lever is the **nav-command head**, not image preprocessing: the converter layout defaults to `[1,0,0]` (Right), and the straight head removes almost all lateral drift. Row flips make it worse; RGB order is neutral. Next: a neural-arm pilot with `--nav-cmd straight` (`experiments/runs_s34/`), not a flip fix.

## Closed-loop pilot (neural + straight)

S1 seed 1, engine off, `--plan-engine neural --nav-cmd straight`,
4 min cap, log `experiments/runs_s34/S1_1_off_neural_straight_20261110_185042.json`:

- status **stalled** after 0.084 km and 12 replans;
- **collision with `static.pole` at sim 19.0 s** (impulse 9284);
- give-up rate 0.0 (the shield was off in this arm).

The straight head fixes the open-loop lateral drift but not the
closed-loop domain gap: the neural arm still hits static geometry and
stalls. The 15-run neural matrix is therefore **not** run.

## Final decision (OOD fence)

- Keep the lane-plan engine as the frozen CARLA reference; no
  neural-arm collision-rate claim.
- Keep the nav-command plumbing (`--nav-cmd right|left|straight`,
  default right = frozen behavior) because it is a real planner-input
  lever and is needed for future imagery/domain work.
- Do **not** add an image row flip: it worsens drift; the code path is
  BGRA -> BGR channel reorder only. Fix the stale `carla_harness.md`
  claim accordingly.
- A viable neural CARLA arm needs a larger imagery/domain fix
  (camera FOV/pitch, calibration, or retraining), not a preprocessing
  toggle. Re-entry evidence:
  `experiments/carla_ood_s34.json` + the pilot JSON.
