# ASP Safety Layer for Autonomous Vehicles

An ASP-based safety layer that checks and corrects neural planner trajectories against formal traffic rules, reducing collision rate with minimal latency overhead.

## Project Overview

This project implements a safety layer for autonomous driving that:
1. Takes trajectories from a neural planner (SparseDrive)
2. Checks them against formal traffic rules using ASP (Answer Set Programming)
3. Corrects violations if found
4. Returns safe trajectories

## Team

| Member | Role | Responsibilities |
|--------|------|------------------|
| Member 1 | Project Lead | Architecture, integration, coordination |
| Member 2 | ASP Specialist | Rule implementation, Clingo integration |
| Member 3 | Neural Planner | SparseDrive setup, inference pipeline |
| Member 4 | Evaluation Lead | Testing, metrics, CARLA/nuScenes |

## Quick Start

### 1. Setup Environment

```bash
# Run the setup script
./setup_env.sh

# Activate the environment
conda activate asp-safety
```

### 2. Clone SparseDrive

```bash
cd asp-safety
git clone https://github.com/swc-17/SparseDrive.git
cd SparseDrive

# Download pre-trained weights
mkdir -p ckpt
wget https://github.com/swc-17/SparseDrive/releases/download/v1.0/sparsedrive_stage2.pth \
    -O ckpt/sparsedrive_stage2.pth
```

### 3. Download nuScenes Dataset

1. Go to https://www.nuscenes.org/download
2. Create an account and agree to terms
3. Download the mini split for development
4. Extract to `C:/data/sets/nuscenes` (Windows; override the
   `data_dir` default on Linux). The map-expansion zip extracts as
   `expansion/*.json` + `basemap/*.png`; copy both under `maps/`
   (devkit layout — see `docs/environment.md`).

## Project Structure

`README.md` at the repository root is canonical; the tree below documents the
`asp-safety/` package.

```
asp-safety/
├── requirements.txt          # Python dependencies
├── setup_env.sh             # Environment setup script
├── pyproject.toml           # Project metadata
├── .github/workflows/       # CI (Clingo-only fast suites)
├── configs/                 # Configuration files
│   ├── default.yaml         # reference schema (no loader)
│   └── correction_strategies.yaml  # corrector tuning params
├── rules/                   # ASP traffic rules (67-rule catalog, R1-R15)
│   ├── helpers.lp           # shared predicates (in_lane, speed, arrival, ...)
│   ├── speed_regulation.lp  # R1.1-R1.5
│   ├── lane_discipline.lp   # R2.1-R2.5
│   ├── following_behavior.lp# R3.1-R3.4
│   ├── collision_avoidance.lp # R4.1-R4.5
│   ├── traffic_control.lp   # R5.1-R5.5
│   ├── right_of_way.lp      # R6.1-R6.5
│   ├── turning_rules.lp     # R7.1-R7.5
│   ├── overtaking.lp        # R8.1-R8.4
│   ├── vru_safety.lp        # R9.1-R9.5
│   ├── intersection_behavior.lp # R10.1-R10.4
│   ├── emergency.lp         # R11.1-R11.4
│   ├── comfort_quality.lp   # R12.1-R12.4
│   ├── predictive_safety.lp # R13.1-R13.4
│   ├── environmental.lp     # R14.1-R14.4
│   ├── complex_interactions.lp # R15.1-R15.4
│   └── basic.lp            # Aggregates all rules
├── src/                     # Source code
│   ├── __init__.py
│   ├── checker.py           # ASP safety checker (+constraint emission)
│   ├── corrector.py         # Trajectory fixpoint engine (+CorrectorQP)
│   ├── mode_selector.py     # multimodal K-best shield selector (S35)
│   ├── constraint_optimizer.py # projected-gradient QP on ASP bounds
│   ├── correction_strategies.py # rule->strategy dispatch table
│   ├── neural_planner.py    # SparseDrive wrapper (+temporal API)
│   ├── data_loader.py       # nuScenes loading + real map extraction
│   ├── lane_index.py        # vectorized lane-membership index (S34)
│   ├── evaluation.py        # Metrics calculation
│   └── pipeline.py          # End-to-end pipeline
├── experiments/             # Harnesses (calibration, replay, ablations)
│   ├── run_evaluation.py    # placeholder batch demo
│   ├── run_calibration.py   # real-data baseline + trajectory dumps
│   ├── run_temporal.py      # warm-vs-cold harness
│   ├── replay_eval.py       # tracked-annotation replay baseline
│   ├── cmd_probe.py         # nav-command head probe
│   ├── cmd_sweep.py         # nav-command semantics sweep
│   ├── sweep_thresholds.py  # GPU-free threshold sweeps
│   ├── ablate_corrector.py  # corrector/QP bound-family ablation
│   ├── sweep_qp_params.py   # QP optimizer 12-combo sweep
│   ├── cap_ab.py            # map-tile cap A/B probe
│   ├── plan_axis_check.py   # model plan axis-semantics probe
│   ├── carla_launch.py      # CARLA server lifecycle (S12)
│   ├── carla_smoke.py       # CARLA camera smoke test
│   ├── carla_probe.py       # 6-cam rig + projection sanity (P25-A)
│   ├── carla_sanity.py      # warm-plan stability probe
│   ├── carla_box_check.py   # detector mirror-sign check
│   ├── carla_vram_probe.py  # VRAM gate for visible-window runs
│   ├── carla_context.py     # CARLA facts -> checker context (P25-B)
│   ├── carla_bridge.py      # closed-loop shield bridge (P25-B/D)
│   ├── carla_scenarios.py   # S1-S5 scripted scenarios (P25-D)
│   ├── run_closed_loop.py   # scenario runner CLI (P25-D)
│   ├── run_matrix.py        # multi-seed CARLA matrix driver
│   ├── carla_sign_test.py   # steer-sign calibration probe
│   ├── carla_metrics.py     # frozen-matrix aggregator (P25-C)
│   ├── sign_test.py         # steering sign harness
│   └── coverage_probe.py    # registry tripwire helper
├── tests/                   # Unit tests (189 green)
│   ├── test_all.py
│   ├── test_checker.py
│   ├── test_checker_edges.py
│   ├── test_constraint_emission.py
│   ├── test_corrector.py
│   ├── test_data_loader.py
│   ├── test_evaluation.py
│   ├── test_lane_index.py
│   ├── test_performance.py
│   ├── test_pipeline.py
│   ├── test_qp_feasibility.py
│   ├── test_rules.py
│   ├── test_scaleout.py
│   ├── test_sparse_drive.py
│   └── test_t2_coverage.py
├── docs/                    # Documentation
│   ├── usage.md
│   ├── api_reference.md
│   ├── conventions.md       # units/contracts reference
│   ├── rule_divergences.md  # spec-vs-impl log
│   ├── data_contracts.md
│   ├── sparsedrive_integration.md
│   ├── testdoc.md
│   ├── test_coverage.md     # suite-by-suite coverage map
│   ├── environment.md       # canonical env record
│   ├── carla_harness.md     # CARLA closed-loop deviations ledger
│   ├── replay_eval_design.md
│   ├── IMPLEMENTATION_PLAN_ASP_CONSTRAINTS.md # constraint/QP design
│   ├── implementation_plan_p23.md # horizon-joint plan + increments
│   └── repository_deep_dive.md
└── SparseDrive/             # SparseDrive model (cloned)
```

## Status

> **S37 Gate A (2026-11-12):** frame + anchor remediation landed. The
> legacy open-loop rates below (0.50 / 0.60 / 0.838) are S34/S36
> artifacts and are **superseded for comparison** by
> `asp-safety/experiments/gate_a_s37.md`: 4-point checker-grid,
> frame-corrected, anchor-locked, with explicit denominators and
> provenance. Frame migration: raw L2 8.74 → 5.62 m mean (10 warm
> contexts); anchor-valid new repairs 3/8 = 0.375 (heuristic and QP).
> Tests: 189 green.

CARLA multi-seed matrix complete (2026-10-31, S30): 45 runs
(seeds 1-3 x S1-S5 x off/heuristic/qp) at
`experiments/carla_metrics_multiseed.json` — collision 17.8%
(unshielded 40.0%, heuristic 13.3%, QP **0/15**), route completion
37.8%, safe hazard hold 44.4%; per-status split and caveats in
`docs/carla_harness.md`. The S24 15-run pilot remains frozen at
`experiments/carla_metrics.json`.

Corrector audit D1-D7 and S29 stagnation shipped; warm S29 benchmarks
gave tracked-replay fix 0.50 -> 0.60 with corrector latency -51/-53%
(`experiments/replay_warm_*_s29.json`). A4 no-revalidation returned
8/8 candidates, 0/8 safe, false-fix 1.00. P-23 is FROZEN with the
conjunction/geometric proof: the 0.375 pure-QP ceiling is a maneuver
boundary, not an emission bug (`docs/implementation_plan_p23.md`,
`experiments/p23_conjunctive_diagnostic.json`). S31 (2026-11-01) closed
the open code items: warm N-2 nav-command sweep (converter layout
`0=Right,1=Left,2=Straight`; default `[1,0,0]` kept), ego-status limits
documented, fail-safe solve timeout (`solver_timeout` sentinel,
`SolverTimeoutError`), and `check()`/`correct()` decomposition. The
`group_cap` sweep found no robust lower default (loses Scene 6 at 20;
12 sits exactly on the cap), so 40 stays. S32 (2026-11-01) pruned dead
code, cleaned the flake8 surface, added the N-1 silence-coverage table,
closed A6/A7/B3, and closed PR-3 conflict-aware culling. S33
(2026-11-02, `s32` artifacts) added per-call corrector memoization and
context-gated catalog subsetting (exact parity, −22.2% on the controlled
probe) plus opt-in `--infer-map`/`--infer-lights` (default off). S34
Phase 0 (2026-11-09) added opt-in checker profiling, corrector/QP
iteration traces, replay context dumps, and
`experiments/profile_iterations_s34.py`; the measurement gate selected
LaneIndex as the next latency lever (build_facts 29.8% of check time).
S34 Phase 1 added the content-keyed `LaneIndex` (2.7x on the
ego+agent membership slice) and the two-pattern (boxed-in OR off-road
start) early uncorrectable gate with the calibrated
`off_road_ratio=1.0`; 40/40 parity and fixed rates 0.375/0.600
preserved. S34 Phase 2 added scale-out flags (version/start/max/shard/
resume), bootstrap CIs + paired McNemar, and the paper/SLR sync; the
mini reproduction is exact with wide CIs and trainval remains
data-blocked. S35 Phase 2 (2026-11-11) shipped trace-driven
convergence damping default-on: warm real checks 257 -> 172 and mean
corrector latency -24% at fixed-rate parity (frozen 0.375 / warm
0.600, warm Scenes 6/7 fixed, A4 false-fix 1.00); S35 Phase 3
(multimodal K=6/K=18 shielding) closed as a measured null (K=1 and
K=6 both 0.600; no scene selected a different mode), so `top_k=1`
remains the default. S36 (2026-11-11) added the opt-in ego-delta fact
cache (exact 40-context parity; negative timing, default off), the
gated lane-change abort (measured null), and default-on curvilinear
Frenet repair (warm fixed 0.600 -> 0.700; 20-context real checks
241 -> 116; A4 false-fix 1.00), plus an 80-window strided evaluation
(warm fixed 0.838 [0.750, 0.912], scene-clustered [0.725, 0.938];
canonical entrypoints `experiments/extract_windows_s36.py` +
`experiments/windowed_eval_s36.py`).
189 tests green, 67-rule
catalog with 72/72 firing coverage, warm calibration baseline (L2 10.18
m vs 11.54 m cold; GT 0.3 / pred 0.2 / fixed 0.5). Details:
`whatodo.md`, `session.md`, `futuretodoist.md`. Targets below are design
goals, not claims — measured values live in `experiments/` verdicts and
JSONs.

## Timeline

Done: environment + SparseDrive integration, 67-rule catalog,
checker/corrector/pipeline, real-data calibration, coverage battery,
ASP-constrained QP correction track (S13-S17), CARLA closed-loop
pilot (S19-S22), P-23 horizon-joint increments 1-3 (S25-S27),
corrector audit + drift-aware stagnation (S28-S29), warm refresh + A4
+ P-23 freeze (S30), the 45-run multi-seed CARLA matrix (S30), the
+S31 open-item closeout (warm nav-command sweep, ego-status limits,
fail-safe timeout, check/correct decomposition; group_cap null), and
+the S32 hygiene pass (dead code, flake8, N-1 silence table, A6/A7/B3,
+PR-3), the S33 latency/activation pass (memoization, subsetting,
+opt-in inference), and S34 Phase 0/1/2 (profiling, iteration traces,
+context dumps, LaneIndex, two-pattern early gate, scale-out + CIs).
+S34 Phase 3 (multi-shot) closed as a measured null (parse share
+11-16%, below the 30% criterion). S34 Phase 4 (CARLA OOD) closed with
+a fence: the straight nav head fixes open-loop drift, but the neural
+closed loop still collides/stalls; the lane engine stays the frozen
+reference. S35 (2026-11-11) added convergence damping (default on,
+measured latency win) and multimodal K-best shielding (measured null;
+default K=1). S36 (2026-11-11) added the opt-in fact cache,
+gated lane-change abort, default-on Frenet repair, and strided window
evaluation. Remaining: P-26 backlogged (>=8 GB GPU).

## Evaluation Metrics

| Metric | Definition | Target |
|--------|------------|--------|
| Collision Rate | % of trajectories with collisions | <0.05% |
| L2 Error | Average displacement error | <0.7m |
| Inference Time | Time per trajectory check | <50ms |
| Violation Detection Rate | % of true violations detected | >90% |

## Resources

- **SparseDrive**: https://github.com/swc-17/SparseDrive
- **nuScenes**: https://www.nuscenes.org/
- **Clingo (ASP Solver)**: https://potassco.org/clingo/
- **CARLA Simulator**: https://carla.org/ (optional)

## License

This project is for educational purposes (course project).

---

*Last Updated: November 20, 2026*
