# S34 Phase 3 - Clingo Multi-Shot Spike (NULL)

**Status: CLOSED 2026-11-09 with a proof and timing breakdown; no code
shipped.** The Phase 0 measurement already rules out the >=30%
per-check reduction required by the Phase 3 kill criterion.

## Decision

`parse_load` is the only work a reused `Control` can save (S34 Phase 0
profile: `clingo.Control` creation + `_load_rules_to` + catalog
parsing). Measured best-of-run totals:

| source | real checks | parse_load total | parse per check | parse share |
|---|---|---|---|---|
| frozen dump, scenes 6/7 | 68 | 680.2 ms | 10.0 ms | 15.9% |
| warm contexts, scenes 6/7 | 140 | 1,473.6 ms | 10.5 ms | 11.3% |

The absolute ceiling from eliminating parse entirely is therefore
15.9% per check (cold) and 11.3% (warm) - both below the 30% kill
threshold. No prototype was built, so no partial-parity risk was
introduced.

## Why the join-grounding blocks the larger saving

`ctrl.add("base", [], blob)` compiles rules bound to predicate
signatures, but rule bodies such as

- `in_lane(ego, T, L)` joining `pos(ego,T,X,Y)` with `lane/5` and
  arithmetic, and
- `dist2(ego, V, T, D)` joining ego positions with agent positions,

cannot pre-ground their map/agent half until the ego integers are
known. `#external` would need a finite ego-value domain, which is
impractical for continuous centimeter coordinates. Consequently:

- **Design (a)** (reuse `Control`, re-add facts, re-ground) saves only
  parse (~10 ms/check; <=16% share).
- **Design (b)** (`#program` parts) requires catalog surgery and still
  re-grounds every ego-dependent rule; it cannot reach 30% either.

## Real levers (already shipped)

- LaneIndex vectorization: 22.3 -> 7.3 ms (2.7x) on the ego+agent
  membership slice.
- Context-gated catalog subsetting: 84.5 -> 65.8 ms (-22.2%) on the
  controlled probe, exact 20/20 parity.
- Two-pattern early gate: provably boxed-in/off-road scenes return
  after 1 heuristic check or 0 QP rounds.
- Grounding remains the dominant share (~53-54%); reducing it requires
  changing the rule/ego join structure, not multi-shot reuse. That is
  a larger catalog redesign, not a Phase 3 spike.

## Evidence

- `experiments/iteration_trace_s34.json` (frozen spans)
- `experiments/latency_breakdown_warm_s34.md` (warm spans)
- `corrector.md` S34 Phase 0 decision gate
- `experiments/latency_optimization_s32.md` and
  `experiments/early_gate_calibration_s34.md` (shipped levers)

## Outcome

Phase 3 closes as a measured **null**: no `#external` plumbing, no
partial parity, no code. The time box was not needed; the decision is
a direct consequence of the Phase 0 profile.
