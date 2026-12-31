# Archived S39 / CARLA baseline evidence (2026-12-31)

## Provenance

- Repository: `/home/chand/Desktop/edi/EthosDrive/asp-safety`
- Branch: `stage1-5-2026-12-31`
- Parent HEAD: `e29e3a72691b6956e78f8efbe329799ee860ffb6`
  (`Stage 1: create revision branch and light plan`), based on `c3bd584`
  (`Update report with S39 latency, collision fixes, and final CARLA matrix`).
- Evidence commits: `c3bd584` (paper update), `f417620` (final ASP CARLA
  matrix code, lateral-clearance hold policy), `f6ee6a9`, `403a91b`,
  `285aca6`, `e64ba1a` (collision-safety fixes), `8c07086` (S39 runtime
  slicing/AST cache/fast keys/result cache), `9309e89` (pre-S39 baseline).
- Nested `SparseDrive`: parent gitlink and nested HEAD both
  `ec0225d4b7a2dd7e6ce10179a2b7660dcb74b2f1`. Worktree diff is in
  `experiments/patches/sparsedrive_ec0225d_worktree.patch` (16,631 bytes,
  sha256 `e3df95f4aacd5114d63b0be9b9b2f11a5b68f9a4ff865d0f5b792c71231d10c5`),
  modified files:
  - `projects/mmdet3d_plugin/models/attention.py` (+171/- region)
  - `projects/mmdet3d_plugin/ops/deformable_aggregation.py` (+143/- region)
  - `git -C SparseDrive diff --stat`: 2 files changed, 273 insertions(+), 41 deletions(-)
  - Verification: non-empty, both files present in patch header; `git -C SparseDrive apply --reverse --check ../experiments/patches/sparsedrive_ec0225d_worktree.patch` passed.
- No commit or push was made by this task. Owned files created: this document,
  `experiments/archived_results/s39_carla_baseline_2026-12-31.tar.gz`,
  `experiments/patches/sparsedrive_ec0225d_worktree.patch`. Concurrent
  data-prep files (`experiments/prepare_nuscenes_data.py`,
  `experiments/nuscenes_val_manifest.json`) were not touched.

## Archive

- Path: `experiments/archived_results/s39_carla_baseline_2026-12-31.tar.gz`
- Size: 199,113 bytes
- SHA-256: `8dc4da5ac4781d16dfc1e8fa24586e4accc9d8d923c37134ad64e864e28d9b5c`
- Integrity: `gzip -t` passed; `tar -tzf` lists 84 entries (67 files + dirs);
  extraction check verified all 67 manifest entries match bytes and SHA-256
  (1,171,510 uncompressed bytes).
- Contents manifest inside archive:
  `s39_carla_baseline_2026-12-31/MANIFEST.json`, sha256
  `40ac63839ba3f1e9f0340d247ad207594c870180dd3cd0a7ecde8f829fcf758a`.
- Archive contains no secrets, environment files, model checkpoint,
  nuScenes data, CARLA install, or other large binaries (largest file:
  `early_gate_calibration_s34.json`, 289,905 bytes).

### Contents summary

- `repo/asp-safety/`: repo working-tree snapshot of selected frozen
  `experiments/*.json|md` artifacts, docs (`environment.md`,
  `data_contracts.md`, `carla_harness.md`), configs, harness/analysis
  scripts, `paper/report.tex`, generated `carla_harness_uncommitted.diff`,
  and a copy of the SparseDrive patch.
- `recovered_tmp_opencode/`: compact `/tmp/opencode` artifacts recovered from
  persistent OpenCode tool outputs (see recovery note below): final/pre-fix/
  baseline CARLA summaries and per-run metrics, A/B comparison, targeted
  9-run validation, final/baseline open-loop latency markdown and run log,
  rule-slicing static analysis and timing printout.
- `README.md` and `MANIFEST.json` inside the archive.

## Source paths -> archived paths

Exhaustive per-file mapping (source path, bytes, sha256, origin, note) is in
`MANIFEST.json` inside the archive. Summary:

- Repository snapshot rule: `<root>/<rel>` -> `repo/asp-safety/<rel>`.
  Included repository paths:
  `paper/report.tex`, `docs/{environment.md,data_contracts.md,carla_harness.md}`,
  `configs/{default.yaml,correction_strategies.yaml}`,
  `experiments/{calibration_baseline.json,calibration_extrapolated.json,calibration_qp.json,calibration_s29_heuristic.json,calibration_s29_qp.json,calibration_s34.json,calibration_s34_qp.json,early_gate_calibration_s34.json,early_gate_calibration_s34.md,extrapolation_verdict.md,carla_metrics.json,carla_metrics_multiseed.json,carla_ood_s34.json,carla_ood_s34.md,carla_paired_s38.json,carla_paired_s38.md,latency_distribution_s38.json,latency_distribution_s38.md,latency_breakdown_s34.md,latency_breakdown_warm_s34.md,latency_optimization_s32.md,gate_a_s37.json,gate_a_s37.md,windowed_eval_s37.md,stl_baseline_s38.json,stl_baseline_s38.md,paired_stats_s38.json,paired_stats_s38.md,runs_s34/S1_1_off_neural_straight_20261110_185042.json,carla_bridge.py,carla_context.py,carla_launch.py,carla_scenarios.py,run_closed_loop.py,run_matrix.py,carla_metrics.py,stl_baseline.py,carla_paired_s38.py,carla_ood_s34.py,latency_distribution.py,run_calibration.py}`.
- Generated from `git diff -- experiments/carla_launch.py experiments/run_closed_loop.py`
  at archive time -> `repo/asp-safety/experiments/carla_harness_uncommitted.diff`.
- Owned patch copy:
  `experiments/patches/sparsedrive_ec0225d_worktree.patch` ->
  `repo/asp-safety/experiments/patches/sparsedrive_ec0225d_worktree.patch`.
- Recovered `/tmp/opencode/<rel>` -> `recovered_tmp_opencode/<rel>`:
  - `carla_matrix_asp_fixed_summary.json` (19,138 B),
    `carla_matrix_asp_fixed_summary.md` (454 B) — final 30-run ASP summary
  - `carla_metrics_asp_new.json` (22,628 B) — pre-fix 30-run metrics
  - `carla_metrics_baselines.json` (31,348 B) — 45-run STL/SMT/MICP metrics
  - `carla_matrix_new_report.md` (17,666 B) — pre-fix matrix report
  - `carla_ab_old_current/{comparison.json,comparison.md,pre_git_status.txt,pre_head.txt,run_ab.sh}`
  - `collision_fix_verify_final/summary.json` (4,393 B),
    `collision_fix_verify_final/openloop/{stl_baseline.md,run.log}`
  - `latency_opt/baseline/{stl_baseline.md,stl_baseline_run2.md}`
  - `latency_opt/rule_analysis/{summary_static.json,measure_timing_stdout.txt}`
    (`measure_timing_stdout.txt` is recovered printed output, not original JSON)

## Environment versions

- Actual canonical interpreter `/home/chand/.local/share/micromamba/envs/asp-safety/bin/python`:
  Python 3.10.22, Clingo 5.7.1, NumPy 1.26.4, PyTorch 2.1.0+cu118,
  SciPy 1.15.3, pytest 9.1.1; platform
  `Linux-7.3.9-arch1-1-x86_64-with-glibc2.44`; `/home/chand/CARLA_0.9.15/VERSION`
  is `0.9.15`. `carla` and `nuscenes` modules import but do not expose a
  queried `__version__` attribute.
- `docs/environment.md` records the earlier Windows capture: Python 3.10.21,
  torch 2.1.0+cu118, mmcv-full 1.7.2, mmdet 2.28.2, nuscenes-devkit 1.2.0,
  numpy 1.26.4, clingo 5.7.1, carla 0.9.15, RTX 4050 Laptop 6 GB, Ryzen 5
  6600H, 16 GB RAM. The Linux run environment differs mainly by Python patch
  (3.10.22) and OS; docs pin Python 3.10.21.
- Historical S37 gate/frame artifacts were generated on Windows 11 with
  Python 3.14.0, Clingo 5.8.2, NumPy 2.4.6. S39/CARLA Linux provenance in
  recovered summaries is Linux 7.3.9, Python 3.10.22, Clingo 5.7.1, NumPy
  1.26.4.

## Commands and configs referenced

Canonical prefix: `PYTHONDONTWRITEBYTECODE=1 /home/chand/.local/share/micromamba/envs/asp-safety/bin/python -B`.

- CARLA matrices (from archived event/log records):
  - Pre-fix 30-run: `experiments/run_matrix.py --seeds 1,2,3 --scenarios S1,S2,S3,S4,S5 --engines heuristic,qp --plan-engine lane --nav-cmd right --max-distance 600 --max-minutes 6 --log-dir /tmp/opencode/carla_matrix_asp_new`
  - Final collision-fixed 30-run: same with `--log-dir /tmp/opencode/carla_matrix_asp_fixed` (final f417620 configs enable `lateral_clearance_hold_enabled=True`)
  - Baselines 45-run: `experiments/run_matrix.py --seeds 1,2,3 --scenarios S1,S2,S3,S4,S5 --engines micp,stl,smt --plan-engine lane --max-distance 600 --max-minutes 6 --log-dir /tmp/opencode/carla_matrix_baselines`, then `experiments/carla_metrics.py --runs /tmp/opencode/carla_matrix_baselines/S*.json --out /tmp/opencode/carla_metrics_baselines.json`
  - Targeted 9-run validation: orchestrated by `/tmp/opencode/collision_fix_verify_final/run_suite.sh` (script not recovered); per-run flags lane/right/cuda/600/6 recorded in summary.
- Open-loop latency: `experiments/stl_baseline.py --frame experiments/warm_contexts_s34_frame_s37.json --out /tmp/opencode/collision_fix_verify_final/openloop/stl_baseline.json --md /tmp/opencode/collision_fix_verify_final/openloop/stl_baseline.md` (final f417620); baseline/precheck/integrated runs similarly under `/tmp/opencode/latency_opt/*/stl_baseline*.json|md`. Aggregation/table helpers: `experiments/latency_distribution.py`, `experiments/stl_baseline.py`.
- A/B validation script: archived `/tmp/opencode/carla_ab_old_current/run_ab.sh` ran `experiments/run_closed_loop.py` on 5 cases; comparison in `comparison.json`.
- Calibration/extrapolation: `experiments/run_calibration.py` with frozen inputs/configs (`configs/default.yaml`, `configs/correction_strategies.yaml`, `rules/*.lp`); outputs `experiments/calibration_*.json`,
  `experiments/early_gate_calibration_s34.json`, `experiments/extrapolation_verdict.md`.
- Configs referenced: `configs/default.yaml`, `configs/correction_strategies.yaml`, `docs/carla_harness.md`, `docs/data_contracts.md`, `docs/environment.md` (all archived).
- Repo frozen artifacts already living in git `experiments/*.json` at HEAD (not created by this task): `carla_metrics.json`, `carla_metrics_multiseed.json`, `carla_paired_s38.json`, `carla_ood_s34.json`, `calibration_*.json`, `early_gate_calibration_s34.json`, `gate_a_s37.json`, `stl_baseline_s38.json`, `latency_distribution_s38.json`, `paired_stats_s38.json`, `runs_s34/S1_1_off_neural_straight_20261110_185042.json`, plus prior `experiments/experiments/runs/*.json`. The 2026-12-24/25 S39/CARLA matrix summaries were only under `/tmp/opencode` (never committed); this archive preserves the recoverable compact versions.

## Reproducing summary tables

- Compact CARLA numbers (no raw-run re-aggregation needed): read
  `recovered_tmp_opencode/carla_matrix_asp_fixed_summary.json` (`fixed`,
  `by_engine`, `by_scenario_engine`, `per_run`), `carla_metrics_asp_new.json`,
  `carla_metrics_baselines.json`, and `collision_fix_verify_final/summary.json`
  with `python3 -c 'import json,...'` or `jq`. Example:
  `python3 -c "import json; d=json.load(open('.../carla_matrix_asp_fixed_summary.json')); print(d['fixed']); print(len(d['per_run']))"`.
- Full re-aggregation from per-run CARLA JSONs requires regenerating raw runs
  with the commands above and running
  `experiments/carla_metrics.py --runs <dir>/S*.json --out <metrics.json>`;
  raw run directories are not present in this archive (only embedded compact
  `per_run` records).
- Open-loop table: values are in
  `recovered_tmp_opencode/collision_fix_verify_final/openloop/stl_baseline.md`
  (final) and `recovered_tmp_opencode/latency_opt/baseline/stl_baseline.md`
  (baseline run1; `stl_baseline_run2.md` gives repeat). Rerun with
  `experiments/stl_baseline.py --frame experiments/warm_contexts_s34_frame_s37.json`
  (frame context dump not archived; present in working tree at 9.8 MB).
- S39 prototype slicing/timing: `recovered_tmp_opencode/latency_opt/rule_analysis/measure_timing_stdout.txt`
  and `summary_static.json`; current runtime slicing values (122/313 clauses,
  48.9% fewer grounded rules) are in `paper/report.tex` and were from later
  `/tmp` probes not recovered.
- Calibration/extrapolation tables: use archived frozen
  `experiments/calibration_*.json`, `early_gate_calibration_s34.json`,
  `carla_ood_s34.json`, `carla_paired_s38.json`, `gate_a_s37.json`,
  `windowed_eval_s37.md`, `stl_baseline_s38.*`.

## Gaps and limitations

- **Recovery source:** `/tmp/opencode/` was empty at task start (tmpfs
  cleared). Recovered files come from persistent OpenCode tool-output records
  and were matched to recorded original byte sizes; all JSON parses. This is
  weaker provenance than direct filesystem copying. Fully unavailable:
  raw per-run dirs (`carla_matrix_asp_fixed/*.json`,
  `carla_matrix_asp_new/*.json`, `carla_matrix_baselines/*.json`,
  `collision_fix_verify_final/runs/*.json`), full `carla_metrics_asp_fixed.json`
  (compact summary retained), full `latency_opt` `stl_baseline.json` files
  (markdown/run.log retained), full `rule_analysis/measure.json` (timing
  stdout + summary_static retained), and `/tmp` analysis scripts (repo
  harness/scripts retained).
- **Uncommitted harness:** `experiments/carla_launch.py` and
  `experiments/run_closed_loop.py` have uncommitted working-tree edits vs
  HEAD `e29e3a7` (captured in snapshot + `carla_harness_uncommitted.diff`);
  CARLA harness will remain uncommitted until Stage 1 commit as noted.
- **Pending stages:** parts 7–10 are pending; held-out CARLA seeds 4–6 and
  held-out nuScenes-val evaluation are not included; no DOI/Zenodo archival;
  Stage 1 concurrent data-prep outputs intentionally excluded.
- **Evidence caveats from paper/audits:** final/pre-fix matrices are
  heuristic/QP shield-only (lane planner, kinematic actors, placeholder
  planner when SparseDrive checkpoint absent); baselines ran on pre-S39 code
  `9309e89` and ignore signals/S2; old frozen 45-run artifact `c7c7814`
  drifted and is superseded; S4 walker has no physical collision event;
  static props are invisible to ASP; results are not held-out; S39 prototype
  slicing numbers are pre-collision-fix (310 clauses) while current runtime is
  313 clauses; paper working tree is uncommitted after `c3bd584`.
- **Checks run:** archive `gzip -t`, `tar -tzf`, manifest SHA-256 verification
  after extraction, JSON parse checks, secret-pattern grep, and patch
  reverse-apply check. No CARLA/pytest/benchmark reruns were performed.

## Stage 3 held-out results (2026-12-31 / 2027-01-01)

- Archives (both verified with `gzip -t`, `tar -tzf`, extracted manifest
  SHA-256/size checks, `SHA256SUMS.txt` checks, JSON parse, secret scan):
  - `experiments/archived_results/stage3_heldout_openloop_2026-12-31.tar.gz`
    (615,037 B, sha256
    `d35d9c00bfe4784076a6e9fba407c9bd88b68c439f4473810ad787b40bfe7202`,
    45 files, manifest sha256
    `16374f37e8eb41f49f0c3b75037ba3fef6a2646e166f7813f7e850e658ae2d29`).
    Compact `FINAL_SUMMARY.json/.md`, `manifest.json`, `preflight.json`,
    `commands.json`, logs, `baselines/stl_baseline.json/.md`, and compact
    primary_risk + sensitivity_insertion artifacts (windowed_eval, gate_a,
    latency_distribution, cold/warm calibration, replay_warm,
    frame_migration, windows_frame_migration). Huge raw windows/context dumps
    excluded; paths/sizes/sha256 recorded in `MANIFEST.json`
    (`excluded_huge_raw`).
  - `experiments/archived_results/stage3_carla_fixed_2026-12-31.tar.gz`
    (2,227,809 B, sha256
    `c70732c25fae74a9d16525f192b19ef9c7fa3d48d083c50496a77b2d3ac11a99`,
    121 files, manifest sha256
    `b00a09acc6b45d7253406128e219958925f127defda6135a2194ea2f9e5c3b11`).
    All 90 fixed run JSONs, matrix manifests/summaries, metrics, summaries,
    provenance, `sha256sums_stage3_fixed.txt`, verify/summary scripts, and
    compact logs. Source: `/data/eval/carla_stage3_fixed`
    (all 90 cells on code `8d1e080`: 66 before pause + 24 resumed with
    `--resume`). Separate old buggy matrix `/data/eval/carla_stage3`
    (`139686c`) preserved and superseded.
- Headline metrics and reproduction commands: see
  `experiments/STAGE3_RESULTS.md`.
