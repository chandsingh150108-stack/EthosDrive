# S38 - Paired stats, frozen CARLA matrix

Source: `C:\Users\chand\OneDrive\Desktop\EDI\asp-safety\experiments\runs_multiseed` · runs: 45 · seeds: [1, 2, 3]

_Source: frozen S30 45-run CARLA matrix (seeds 1-3). The 75-run seeds-1-5 matrix was not executed: CARLA crashed at map load on the AMD iGPU, and a windowed run on the RTX GPU froze the machine. No 75-run results are claimed._

McNemar: b01 = A no collision / B collision; b10 = A collision / B no collision. Continuous: mean A - B, 95% percentile bootstrap.

## Proxy DS/SR/HM (per engine)

| Engine | n | Collisions | DS | SR % | HM |
|---|---:|---:|---:|---:|---:|
| heuristic | 15 | 2/15 | 34.67 | 20.0 | 25.37 |
| off | 15 | 6/15 | 67.99 | 60.0 | 63.74 |
| qp | 15 | 0/15 | 38.62 | 33.3 | 35.78 |

## Paired tests (matched scenario_seed)

| A | B | n | b01 | b10 | McNemar p | Δsim_km [95% CI] |
|---|---|---:|---:|---:|---:|---|
| heuristic | off | 15 | 4 | 0 | 0.125 | -0.201 [-0.338, -0.067] |
| heuristic | qp | 15 | 0 | 2 | 0.5 | -0.023 [-0.083, +0.012] |
| off | qp | 15 | 0 | 6 | 0.0312 | +0.178 [+0.006, +0.337] |

## Collision events (per run)

| scenario | seed | engine | collided | sim_km | status |
|---|---:|---|---|---:|---|
| S3 | 1 | off | True | 0.034 | stalled |
| S5 | 1 | off | True | 0.028 | stalled |
| S3 | 2 | heuristic | True | 0.194 | wall_cap |
| S3 | 2 | off | True | 0.033 | stalled |
| S5 | 2 | off | True | 0.025 | stalled |
| S4 | 3 | heuristic | True | 0.139 | stalled |
| S4 | 3 | off | True | 0.600 | distance_reached |
| S5 | 3 | off | True | 0.028 | stalled |
