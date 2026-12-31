# Stage 3 Results (2026-12-31)

## Scope and protocols

- Branch: `stage1-5-2026-12-31` (from `c3bd584`).
- **Held-out open-loop nuScenes val** (`/data/eval/val_holdout_150`):
  150 official val scenes, 2 non-overlapping anchors per scene, stride 16,
  300 windows per profile (`primary_risk`, `sensitivity_insertion`). Final
  merge/verification was CPU-only; no SparseDrive planner, GPU, or CARLA was
  used for the merged open-loop tables (`FINAL_SUMMARY.md`).
- **Held-out CARLA matrix** (`/data/eval/carla_stage3_fixed`): seeds 4,5,6;
  scenarios S1-S5; engines off/heuristic/qp/stl/smt/micp; plan-engine lane;
  nav-cmd right; max-distance 600 m; max-minutes 6; CARLA 0.9.15,
  `Town10HD_Opt`, Low, offscreen. All 90 cells ran on fixed code commit
  `8d1e080` (see provenance note below).

## Held-out open-loop headline (`FINAL_SUMMARY.md`)

### `primary_risk` (150 scenes, 300 windows)

| Evaluation | Windows | Initial safe/unsafe | Final safe | Newly fixed | Fixed/unsafe | Fix rate | L2 mean | ms mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Windowed heuristic | 300 | 129 / 171 | 247 | 118 | 0.690 | 0.823 | 5.429 | 91.180 |
| Agent-bearing heuristic | 143 (106 scenes) | 43 / 100 | 98 | 55 | 0.550 | 0.685 | 5.367 | 145.414 |

- Start-state uncorrectable windows (heuristic): 30.
- Same-code baselines (`primary_risk`, final_safe_rate / fixed_of_unsafe):
  ASP heuristic 0.647 / 0.639; ASP QP 0.640 / 0.633; MICP 0.147 / 0.143;
  SMT 0.133 / 0.129; STL 0.133 / 0.122.
- Gate A (identical for both profiles): frame_heuristic n=150,
  initial_safe=3, final_safe=96, fixed_of_unsafe=0.633, l2=9.644;
  frame_qp 3/95/0.626/9.644; raw_heuristic 43/102/0.551/5.620;
  raw_qp 43/105/0.579/5.620.
- Latency (ms, primary): `asp_heuristic_unsafe` n=441 p50 9.552, p95 191.936,
  p99 264.879, mean 36.095; `asp_qp_unsafe` p50 19.874, p95 136.773,
  p99 162.844, mean 39.967; `stl_all` p50 34.315, p95 165.305,
  mean 47.963; `checker_bare_all` p50 0.834.
- Calibration/replay (`primary_risk`): cold n=150 l2=4.949
  pred_safe=0.240 pred_fixed=0.713; warm l2=6.514, 0.287/0.680;
  replay_warm l2=6.514, 0.240/0.647.

### `sensitivity_insertion` (150 scenes, 300 windows)

| Evaluation | Windows | Initial safe/unsafe | Final safe | Newly fixed | Fixed/unsafe | Fix rate | L2 mean | ms mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Windowed heuristic | 300 | 133 / 167 | 249 | 116 | 0.695 | 0.830 | 5.429 | 80.981 |
| Agent-bearing heuristic | 143 (106 scenes) | 47 / 96 | 100 | 53 | 0.552 | 0.699 | 5.367 | 124.229 |

- Start-state uncorrectable windows (heuristic): 27. Gate A values are the
  same as `primary_risk`.
- Latency (ms): `asp_heuristic_unsafe` p50 9.396, p95 188.638, p99 256.070;
  `asp_qp_unsafe` p50 19.748, p95 138.342, p99 165.573.
- Calibration/replay: cold 4.949, 0.240/0.713; warm 6.514, 0.287/0.680;
  replay_warm 6.514, 0.253/0.627.

## Held-out CARLA fixed headline (`summaries_stage3_fixed.md`)

- 90 runs: **9 collisions (10.0%)**, route completion **66.7%**, safe hold
  **23.3%**; statuses `distance_reached` 63, `wall_cap` 22, `stalled` 5.
- Per engine (collision %, route %, hold %):
  heuristic 0.0/53.3/46.7; qp 0.0/53.3/46.7; off 33.3/66.7/0.0;
  micp 6.7/73.3/20.0; smt 0.0/80.0/20.0; stl 20.0/73.3/6.7.
- Per scenario (collision %, route %, hold %): S1 5.6/94.4/0.0;
  S2 0.0/66.7/33.3; S3 11.1/77.8/11.1; S4 5.6/94.4/0.0;
  S5 27.8/0.0/72.2.

### Resume/provenance accuracy

- All three matrix manifests (12:45, 17:04, 20:39 UTC 2026-12-31) and
  `provenance_stage3_fixed.json` record `git_sha` `8d1e080` (committed
  12:44 UTC).
- The first 66 cells completed on `8d1e080` between 12:48 and 17:05 UTC
  before the pause; the resumed pass (`--resume`, start 20:39 UTC) skipped
  the 66 existing cells and ran the remaining 24 through 22:18 UTC.
  Thus all 90 cells ran on fixed code; the 66 were completed before pause and
  reused, not re-run.
- The earlier buggy static-context matrix at `/data/eval/carla_stage3`
  (commit `139686c`) is preserved separately and superseded.

## Archives

| Archive | Bytes | SHA-256 | Files | Manifest SHA-256 |
|---|---:|---|---:|---|
| `experiments/archived_results/stage3_heldout_openloop_2026-12-31.tar.gz` | 615,037 | `d35d9c00bfe4784076a6e9fba407c9bd88b68c439f4473810ad787b40bfe7202` | 45 | `16374f37e8eb41f49f0c3b75037ba3fef6a2646e166f7813f7e850e658ae2d29` |
| `experiments/archived_results/stage3_carla_fixed_2026-12-31.tar.gz` | 2,227,809 | `c70732c25fae74a9d16525f192b19ef9c7fa3d48d083c50496a77b2d3ac11a99` | 121 | `b00a09acc6b45d7253406128e219958925f127defda6135a2194ea2f9e5c3b11` |

- Both verified with `gzip -t`, `tar -tzf`, extraction + `MANIFEST.json`
  per-file SHA-256/size checks, `SHA256SUMS.txt` checks, JSON parsing, and a
  secret-pattern scan.
- Held-out archive includes compact primary/sensitivity JSON/MD, calibration,
  replay, migration ledgers, same-code baseline JSON/MD, final/manifest/
  preflight/commands JSON, logs, README, `MANIFEST.json`, `SHA256SUMS.txt`.
  Huge raw dumps (`windows_raw.json`, `windows_frame.json`,
  `warm_contexts_raw.json`, `warm_contexts_frame.json`,
  `cold_contexts_raw.json`, `replay_contexts_raw.json`, 16-34 MB per profile)
  were excluded; original paths, sizes, and SHA-256 are recorded in
  `MANIFEST.json` under `excluded_huge_raw`.
- CARLA archive includes all 90 run JSONs, matrix manifests/summaries,
  metrics, summaries, provenance, `sha256sums_stage3_fixed.txt`,
  `logs/verify_fixed.py`, `logs/make_summaries.py`, logs, README, manifest,
  and checksum file. No datasets, large binaries, or secrets included.

## Reproduction

- Held-out recompute commands are recorded verbatim in
  `/data/eval/val_holdout_150/commands.json` (`recompute_commands` for
  migrate/windowed/Gate A/latency for both profiles plus same-code STL/SMT/MICP
  baseline). Re-run merge/validation with
  `experiments/merge_heldout_results.py verify --out-dir /data/eval/val_holdout_150`
  (merge subcommand defaults target the same paths).
- CARLA matrix (all recorded invocations include `--resume`; first pass completed 66 cells, the later resumed pass skipped them and completed the remaining 24):
  `PYTHONDONTWRITEBYTECODE=1 /home/chand/.local/share/micromamba/envs/asp-safety/bin/python -B experiments/run_matrix.py --seeds 4,5,6 --scenarios S1,S2,S3,S4,S5 --engines off,heuristic,qp,stl,smt,micp --plan-engine lane --nav-cmd right --max-distance 600 --max-minutes 6 --log-dir /data/eval/carla_stage3_fixed/runs --resume`
- CARLA metrics: `... python -B experiments/carla_metrics.py --runs '/data/eval/carla_stage3_fixed/runs/S*.json' --out /data/eval/carla_stage3_fixed/carla_metrics_stage3_fixed.json`;
  summary tables were generated by the archived `logs/make_summaries.py`
  (hardcoded to `/data/eval/carla_stage3_fixed`), and validation by
  `logs/verify_fixed.py`.

## Limitations

- Open-loop merged results are CPU-only recomputations: no SparseDrive planner
  inference, GPU, or CARLA. Calibration/replay summaries were recomputed from
  merged per-scene rows; `warm_contexts_frame` came from component migrations
  while `windows_frame` was recomputed via `migrate_contexts_s37.py`.
  Latency is recomputed for sensitivity even though only `primary_risk` has
  same-code baselines.
- Source component timings were measured on original hosts; merged primary
  latency and same-code baselines were re-measured on the current CPU host and
  are not directly comparable to component-run logs.
- CARLA uses the lane planner and kinematic actors (not SparseDrive), and the
  fixed matrix supersedes a separate buggy static-context matrix preserved at
  `/data/eval/carla_stage3`.
- Raw huge context/window dumps are not in the held-out archive; they remain
  under `/data/eval/val_holdout_150` with hashes recorded in the manifest.
