# Corrector headroom verdict — group_cap sweep + fail-safe timeout (P-8/PR-3)

Date: 2026-11-01. Code: S29/S30 + this session (stats + timeout).
All runs GPU-free for the dump, CUDA for warm tracked replay.

## What shipped

- `TrajectoryCorrector.last_stats` / `CorrectorQP.last_stats`
  (iterations/checks/group_counts/elapsed_ms; rounds/status/elapsed_ms).
- Optional `TrajectoryChecker(timeout_s=...)`, implemented with
  `ctrl.solve(..., async_=True)` + `handle.wait(timeout)` (NOT a
  `clingo.Control` flag). On timeout the check returns unsafe with a
  `solver_timeout` sentinel (`type="violation"`, `time=1`).
- Both correctors short-circuit a timeout straight to `on_failure`
  (`brake` = flagged hold; `raise` = `SolverTimeoutError`, a
  `RuntimeError` subclass) so the timeout is never multiplied by
  iterations/rounds. Default `timeout_s=None` preserves frozen results.
- `ablate_corrector.py --group-cap` + per-row stats;
  `replay_eval.py --group-cap` + `per_scene` rows/stats.

## group_cap sweep — cold dump (`experiments/trajs.json`)

Unsafe 8/10; fixed set at every cap = {3, 7, 8} = **3/8**.

| group_cap | heuristic fixed | heuristic ms mean | artifact |
|---|---|---|---|
| 40 (default) | 0.375 | 2978 | `qp_ablation_groupcap40.json` |
| 20 | 0.375 | 1866 | `qp_ablation_groupcap20.json` |
| 12 | 0.375 | 1389 | `qp_ablation_groupcap12.json` |

## group_cap sweep — warm tracked replay (184 agents)

| group_cap | fixed rate | fixed set | corrector ms mean | artifact |
|---|---|---|---|---|
| 40 (default) | 0.60 | 2,3,6,7,8,9 | 2948.7 | `replay_warm_heuristic_s31_cap40.json` |
| 20 | **0.50** | 2,3,7,8,9 (**loses 6**) | 1927.7 | `replay_warm_heuristic_s31_cap20.json` |
| 12 | 0.60 | 2,3,6,7,8,9 | 2642.8 | `replay_warm_heuristic_s31_cap12.json` |

Per-group maxima on the warm protocol:

- cap40: scene 2 = `collision 1, stop 2` (2 iterations); scene 6 =
  `collision 21, lane 9, comfort 40` (70 iterations); scene 7 =
  `collision 40, lane 23, comfort 5` (68 iterations).
- cap20: scene 6 gives up (it needed 40 comfort applications).
- cap12: the path changes — scene 6 = `collision 7, lane 4, comfort 12`
  (23 iterations), scene 7 = `collision 12, lane 9, comfort 5`
  (26 iterations). Both **sit exactly on the cap**, with zero margin.

## Decision: keep `group_cap: 40`

- The literal dual gate is met by cap 12 (cold 3/8 and warm 6/10), but
  the response is **non-monotone**: cap 20 loses Scene 6 while cap 12
  happens to re-route around it. That is not a stable operating point.
- At cap 12, both newly-tight scenes consume the cap exactly
  (comfort 12, collision 12); any rule or threshold change would break
  them. The measured gain is ~10% on the warm corrector mean, driven by
  the two give-up scenes, and zero on fix rate.
- A timeout cannot improve normal give-up latency either: checks cost
  ~90-200 ms, so any timeout low enough to cut the 3-8 s give-up cost
  would fire on legitimate checks and change verdicts. The timeout is
  shipped as a fail-safe for pathological solves, not a latency lever.

No default changed; no frozen artifact overwritten. The sweep artifacts
above are the evidence for the null.
