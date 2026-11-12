# ASP Safety Layer - Usage Guide

## Quick Start

### 1. Setup Environment

```bash
# Run the setup script
./setup_env.sh

# Activate the environment
conda activate asp-safety
```

### 2. Run Basic Evaluation

```bash
cd asp-safety
python experiments/run_evaluation.py
```

### 3. Run Unit Tests

```bash
cd asp-safety
python tests/test_checker.py
```

## Using the Checker

### Basic Usage

```python
import numpy as np
from src.checker import TrajectoryChecker

# Initialize checker
checker = TrajectoryChecker(rules_dir="rules")

# Create a trajectory
trajectory = np.array([
    [0.0, 0.0],
    [1.0, 0.0],
    [2.0, 0.0],
    [3.0, 0.0],
    [4.0, 0.0],
    [5.0, 0.0],
])

# Check trajectory
is_safe, violations = checker.check(trajectory)

print(f"Is safe: {is_safe}")
print(f"Violations: {violations}")
```

### With Map Data

```python
# Define map data (lane boundaries)
map_data = {
    'lanes': {
        'lane_0': [
            {'x1': -10, 'y1': -2, 'x2': 100, 'y2': -2},
            {'x1': -10, 'y1': 2, 'x2': 100, 'y2': 2}
        ]
    }
}

# Check trajectory with map data
is_safe, violations = checker.check(trajectory, map_data=map_data)
```

### Trajectory Correction

```python
# Get corrected trajectory
corrected = checker.get_safe_trajectory(trajectory)

print(f"Original: {trajectory[-1]}")
print(f"Corrected: {corrected[-1]}")
```

## Project Structure

```
asp-safety/
├── rules/                    # ASP traffic rules (63-rule catalog, R1-R15)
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
├── src/                      # Source code
│   ├── checker.py           # ASP safety checker (+constraint emission)
│   ├── corrector.py         # Trajectory fixpoint engine (+CorrectorQP)
│   ├── mode_selector.py     # Multimodal K-best shield selector (S35)
│   ├── constraint_optimizer.py # projected-gradient optimizer on ASP bounds
│   ├── correction_strategies.py # rule->strategy dispatch table
│   ├── neural_planner.py    # SparseDrive wrapper (+temporal API)
│   ├── data_loader.py       # Data loading + real map extraction
│   ├── lane_index.py        # Vectorized lane-membership index (S34)
│   ├── evaluation.py        # Metrics calculation
│   └── pipeline.py          # End-to-end pipeline
├── experiments/              # Harnesses (calibration, replay, ablations, CARLA)
│   ├── run_evaluation.py    # placeholder batch demo
│   ├── run_calibration.py   # real-data baseline + trajectory dumps
│   ├── run_temporal.py      # warm-vs-cold harness
│   ├── replay_eval.py       # tracked-annotation replay
│   ├── cmd_probe.py         # nav-command head probe
│   ├── cmd_sweep.py         # nav-command semantics sweep
│   ├── ablate_corrector.py  # corrector/QP bound-family ablation
│   ├── sweep_qp_params.py   # QP optimizer 12-combo sweep
│   ├── sweep_thresholds.py  # GPU-free threshold sweeps
│   └── carla_*.py, run_closed_loop.py, run_matrix.py # closed-loop harness
├── tests/                    # Unit tests (162 green)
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
└── configs/                  # Configuration files
    ├── default.yaml          # reference schema (no loader)
    └── correction_strategies.yaml
```

`configs/default.yaml` is documentation-only: no loader reads it.
Runtime defaults live on the checker/corrector/pipeline constructors,
and `configs/correction_strategies.yaml` is the only loaded YAML.

## Adding New Rules

### 1. Extend a category file

New rules go in the matching `rules/<category>.lp`, not in new
files (one file per category keeps the blob assembly stable).
Integer-cm conventions are mandatory (`docs/conventions.md`):
no floats, no `sqrt()`, squared distances, 32-bit-safe products.

```asp
% Violation condition (positions are cm integers, speeds squared)
violation(my_new_rule, ego, T) :-
    pos(ego, T, X, Y), time(T),
    my_condition(X, Y).
```

No `#minimize` directives: findings are collected by the checker,
and `override_active/2` (comfort_quality.lp) is the only
cross-rule arbitration point besides `threat_level/3`.

### 2. Register the finding

Add the head name to `src/correction_strategies.py` (routing group)
and assert it in `tests/test_t2_coverage.py` — `test_rule_registry`
fails the suite for unasserted heads (P-9 policy).

## Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| Collision Rate | % of trajectories with collisions | <0.05% |
| L2 Error | Average displacement error | <0.7m |
| Inference Time | Time per trajectory check | <50ms |
| Violation Detection Rate | % of true violations detected | >90% |

## Scale-out runs (S34 Phase 2)

Both `experiments/run_calibration.py` and
`experiments/replay_eval.py` support:

```bash
# Mini with bootstrap CIs + leave-one-out in the summary
python experiments/run_calibration.py --out experiments/calibration_s34.json
python experiments/replay_eval.py --out experiments/replay_s34.json

# Sharded / resumable runs (JSONL checkpoint per finished scene)
python experiments/replay_eval.py --shard 0/3 \
    --resume experiments/replay_shard0.jsonl --out experiments/shard0.json

# Paired statistic report (heuristic vs QP, exact McNemar)
python experiments/stats_s34.py
```

`--version` defaults to `v1.0-mini`; `--start-scene` and
`--max-scenes` bound the range. The 50-100 scene / `v1.0-trainval` run
is data-blocked (the dataset is not on disk); do not quote mini
intervals as population estimates.

## S35 damping and multimodal

- Convergence damping is on by default. Pass
  `convergence_damping_enabled: false` in `params` (or the YAML) to
  reproduce S34 exactly. Calibrate CPU-only with
  `python experiments/convergence_damping_s35.py`.
- Multimodal screening is opt-in and default `top_k=1` (byte-identical
  S34 path):
  ```bash
  python experiments/run_calibration.py --multimodal --top-k 6 \
      --out experiments/calibration_mm_s35.json
  python experiments/replay_eval.py --multimodal --top-k 6 \
      --out experiments/replay_mm_s35.json
  ```
- Extract one warm K=6 pass and evaluate CPU-only:
  ```bash
  python experiments/extract_multimodal_s35.py
  python experiments/multimodal_eval_s35.py
  ```
  The measured K=6/K=18 result is a null; see
  `experiments/multimodal_shielding_s35.md`.

## Troubleshooting

### Clingo Import Error

If you get an import error for clingo:

```bash
pip install clingo==5.7.1
```

### CUDA Out of Memory

If you get CUDA out of memory errors, construct the planner on CPU
(`TrajectoryChecker` itself has no `device` parameter — it runs Clingo
on CPU always):

```python
from src.pipeline import SafetyLayerPipeline

pipeline = SafetyLayerPipeline(
    planner_path="SparseDrive/ckpt/sparsedrive_stage2.pth",
    rules_dir="rules",
    device="cpu",  # planner device; checker is CPU-only
)
```

### Rule Grounding Errors

If you get grounding errors in ASP rules:

1. Check syntax of `.lp` files
2. Ensure all variables are bound
3. Check for circular dependencies

## Next Steps

1. PR-3/P-8 time-to-conflict-aware culling headroom.
2. P-23 is frozen (maneuver boundary, not emission coverage); the
   45-run CARLA matrix is in `experiments/carla_metrics_multiseed.json`.
3. P-13, the corrector-headroom portion of P-8/PR-3, and RQ-5 closed
   in S31 (see `session.md`); P-26 remains backlogged (>=8 GB GPU).

---

*Last Updated: November 1, 2026*

## S36 strided windows (canonical entrypoints)

The 10-scene default path remains `run_calibration.py` /
`replay_eval.py` with their existing flags. Strided sub-scene
evaluation intentionally uses two dedicated harnesses instead of
overloading those CLIs (whose `--resume`, `--shard`, and
`--dump-contexts` semantics do not map cleanly to window ids):

```bash
# One warm GPU extraction pass (80 anchors: 8/scene, stride 4, 3 s)
python experiments/extract_windows_s36.py --stride 4

# CPU-only heuristic/QP evaluation, window + scene-clustered CIs
python experiments/windowed_eval_s36.py
```

`--max-windows-per-scene N` caps the extraction; `--out` overrides the
defaults. Outputs are `warm_windows_s36.json`,
`replay_warm_windowed_s36.json`, and `windowed_eval_s36.md`. This is
the canonical strided-window path; the default 10-scene harnesses are
byte-identical to S35.
