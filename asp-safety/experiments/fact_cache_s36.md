# S36 Phase 1 — Ego-delta fact cache

Contexts: 40 (10 frozen + 10 warm, GT + pred).
Parity: **True**.

| Mode | build total ms | build mean | check total ms | check mean |
|---|---|---|---|---|
| legacy | 1499.1 | 37.48 | 3463.4 | 86.58 |
| cache | 1574.1 | 39.35 | 3575.3 | 89.38 |

Build reduction: -5.0%; check reduction: -3.2%.

The cache stays opt-in: the measured 40-context result is
neutral-to-negative because D7 already caches map and agent-lane
text, and the split adds hashing/collector overhead. The exact
fact-text parity oracle is exercised by the unit suite and the
40-context digest comparison here.
