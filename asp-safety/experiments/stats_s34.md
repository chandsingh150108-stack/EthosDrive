# S34 Phase 2 - Scale-out Statistics

Mini reproduction (nuScenes v1.0-mini, 10 scenes). v1.0-trainval is not on disk: the 50-100 scene run is data-blocked.

## Point estimates + 95% bootstrap CIs

| run | L2 m | GT safe | pred fixed | corrector ms |
|---|---|---|---|---|
| calibration/heuristic | 10.184 [5.872, 15.050] | 0.300 [0.000, 0.600] | 0.500 [0.200, 0.800] | 485 |
| calibration/qp | 10.184 [5.872, 15.050] | 0.300 [0.000, 0.600] | 0.500 [0.200, 0.800] | 601 |
| replay/heuristic | 10.184 [5.872, 15.050] | 0.300 [0.000, 0.600] | 0.600 [0.300, 0.900] | 2233 |

## Paired heuristic vs QP (calibration, 10 scenes)

| metric | heuristic | qp | diff (95% CI) |
|---|---|---|---|
| l2 | 10.184 | 10.184 | 0.000 [0.000, 0.000] |
| ms_checker | 74.686 | 75.238 | -0.553 [-10.888, 8.687] |
| ms_corrector | 485.128 | 600.947 | -115.819 [-227.646, 3.897] |

- fixed McNemar: b01=0, b10=0, p=1.000
- pred-safe McNemar: b01=0, b10=0, p=1.000
- gate pred fixed McNemar (20 scenes): b01=0, b10=0, p=1.000

## Leave-one-scene-out (mean sensitivity)

| metric | full mean | LOO min | LOO max | spread | most influential scene |
|---|---|---|---|---|---|
| l2_heuristic | 10.184 | 8.576 | 11.059 | 2.483 | 7 |
| l2_qp | 10.184 | 8.576 | 11.059 | 2.483 | 7 |
| ms_corrector_heuristic | 485.128 | 378.653 | 534.047 | 155.394 | 0 |
| ms_corrector_qp | 600.947 | 470.230 | 661.752 | 191.523 | 0 |

## Notes

- Mini only (10 scenes); v1.0-trainval is not on disk, so the 50-100 scene scale run is data-blocked.
- Heuristic and QP calibration runs share the same scenes, warm predictions and tracked/context setup.
- CIs are percentile bootstrap (10,000 resamples, seed 0); McNemar is the exact two-sided binomial form.
