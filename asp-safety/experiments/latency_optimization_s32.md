# S32 — Latency Optimization (Area 1): memoization + context-gated catalog

> Date: 2026-11-02 · Code: S32 working tree (memoization + rule subsetting) ·
> Environment: conda `asp-safety` (py3.10, clingo 5.7.1, numpy 1.26.4,
> RTX 4050 Laptop). No frozen artifact was overwritten; all S32
> measurements use new dated files.

## 1. Per-call trajectory memoization (`src/corrector.py`)

**What.** `TrajectoryCorrector.correct()` and `CorrectorQP.correct()` now
keep a per-call `Dict[bytes, tuple]` keyed by the exact integer-centimeter
trajectory that the checker flat-maps:
`int(round(coord * 100))` for every point plus a flag byte for
`include_constraints`/`include_internal`. On a hit the cached
`(is_safe, violations[, constraints])` tuple is returned as a deep copy
and `last_stats['memo_hits']` increments; the cache is rebuilt on every
`correct()` call, so no cross-call staleness is possible (map/agents/
lights are invariant within one fixpoint by contract).

**Why it is safe.** The checker rounds ego coordinates to centimeters
before emitting `pos/4`; two float trajectories that round to the same
centimeters ground to identical facts. Stored and returned values are
deep-copied, so caller mutation cannot poison the cache (pinned by
`test_corrector_memoizes_repeated_states`).

**Measured hits (warm tracked replay, `replay_warm_heuristic_s32.json`).**
Per scene: 5, 5, 1, 1, 8, 61, 1, 1, 1, 1 (`checks` 86, 8, 4, 5, 14, 71,
72, 70, 7, 7). QP rounds hit when a solve returns the same points
(`replay_warm_qp_s32.json`: scenes 2/7/9 recorded 3/2/3 hits; fallback-
gave-up scenes do not reach `_qp_record`, so their stats stay empty —
the same pre-existing behaviour, not a memo regression).

**Added tests** (`tests/test_corrector.py`):
- `test_corrector_memoizes_repeated_states` — cap-0 fixpoint revisits the
  same plan; asserts `memo_hits >= 2`, terminal hold unchanged, and a
  mutated cached violation list does not leak into the next hit.
- `test_qp_memoizes_repeated_states` — a no-op optimizer makes every
  re-validation identical; asserts `memo_hits >= 2` and that the
  `on_failure='brake'` outcome is unchanged.

## 2. Context-gated rule subsetting (`src/checker.py`)

**What.** `check()` now selects a cached catalog variant before grounding.
Only families whose *every* body requires an absent context fact group are
dropped:

| File | Dropped when |
|---|---|
| `environmental.lp` | `weather` falsy |
| `traffic_control.lp` | `traffic_lights` falsy |
| `turning_rules.lp`, `overtaking.lp` | `ego_intent` falsy |
| `emergency.lp` | `zones` falsy **and** map has no `fixed_obstacles` |
| `intersection_behavior.lp` | no lights, no intent, no pedestrians |

`extras` bypasses subsetting entirely (raw ASP can name any predicate), and
the full blob remains the fallback when any gate is open. Variants are
built once per exclusion set in `__init__`-time file reads and cached in
`_blob_cache`; `helpers.lp` (and its `#show` block), `comfort_quality.lp`
(priority arbitration), and every context-active family stay in every
variant.

**Parity gate (exact).** `experiments/profile_subsetting_s32.py` replays
all 10 `trajs.json` scenes with **both GT and pred** trajectories and
`include_constraints=True, include_internal=True`, comparing the full
`(is_safe, violations, constraints)` tuples. Result:

| Variant | Mean check | Δ vs full | Parity |
|---|---|---|---|
| full 15-file blob | 84.5 ms | — | reference |
| weather + lights only | 75.5 ms | −10.7% | exact (20/20) |
| environmental only | 78.9 ms | −6.7% | exact (20/20) |
| **context-gated (6 families)** | **65.8 ms** | **−22.2%** | **exact (20/20)** |

`tests/test_checker_edges.py::test_context_subsetting_parity` pins the
same property for eight contexts (bare, weather, lights, zones,
pedestrians, intent, extras, fixed obstacle), including the gate
assertions and the extras bypass. This satisfies the >5% speedup /
zero-diff gate, so the optimization is enabled by default; callers see
no API change.

## 3. Benchmarks (strict fix-rate parity)

| Protocol / engine | Fix rate | Corrector ms mean | Checker ms mean | Artifact |
|---|---|---|---|---|
| Frozen dump, heuristic (S31 `cap40`) | 0.375 | 2978.4 | — | `qp_ablation_groupcap40.json` |
| **Frozen dump, heuristic (S32)** | **0.375** | **886.9** | — | `qp_ablation_s32.json` |
| Frozen dump, QP full (S15) | 0.375 | 2631 | — | `qp_ablation.json` |
| **Frozen dump, QP full (S32)** | **0.375** | **1041.6** | — | `qp_ablation_s32.json` |
| Warm tracked replay, heuristic (S29) | 0.60 | 3199 | 141 | `replay_warm_heuristic_s29.json` |
| **Warm tracked replay, heuristic (S32)** | **0.60** | **2296.5** | **125.4** | `replay_warm_heuristic_s32.json` |
| Warm tracked replay, QP (S29) | 0.60 | 3645 | 126 | `replay_warm_qp_s29.json` |
| **Warm tracked replay, QP (S32)** | **0.60** | **2569.8** | **129.6** | `replay_warm_qp_s32.json` |

Frozen-dump A4 (no re-validation) is unchanged at false-fix **1.00**
(8/8 returned, 0/8 safe), so memoization did not mask an unsafe fix.
Scene sets are identical to the S29 baselines (dump fixed {3,7,8};
replay fixed {2,3,6,7,8,9}; same give-up sets).

**Attribution caveat.** The S32 latency drop is the combined effect of
memoization, catalog subsetting, and run-to-run machine variance. The
controlled probe isolates subsetting at −22.2%; the memo hit counts prove
revisits were eliminated, but the two effects are not separately
decomposed in the full harness runs. Report them as a package.

## 4. Reproduce

```
python experiments/profile_subsetting_s32.py --repeats 3 \
    --out experiments/profile_subsetting_s32.json
python experiments/ablate_corrector.py --out experiments/qp_ablation_s32.json
python experiments/replay_eval.py --corrector heuristic \
    --out experiments/replay_warm_heuristic_s32.json
python experiments/replay_eval.py --corrector qp \
    --out experiments/replay_warm_qp_s32.json
```
