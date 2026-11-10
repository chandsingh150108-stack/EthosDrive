# S32 — Rule Activation on Real Data (Area 2): opt-in map/signal inference

> Date: 2026-11-02 · All inference is **opt-in and default-off**. The
> strict N-1 no-knowledge contract (attributes/lights absent) is unchanged
> for every existing caller, and every summary stamps
> `inferred_map_attributes` / `inferred_traffic_lights`.
> No frozen artifact was overwritten.

## 1. What shipped

### 1.1 `infer_map_attributes` (`src/data_loader.py`)

`NuScenesLoader.get_map_data(scene_idx, infer_map_attributes=False)` and
`_load_nuscenes_map_data(..., infer_map_attributes=False)`. When enabled,
each extracted lane is classified from geometry already in the loader:

- highway iff width ≥ 3.8 m **and** chord/arc ≥ 0.97 **and** arc ≥ 40 m
  **and** no intersection overlap (center-to-segment distance > radius)
  → `speed_limit = 22.35 m/s` (~50 mph);
- otherwise urban → `speed_limit = 13.4 m/s` (~30 mph, R1.1 example).

Values are stored in **m/s** (the loader/checker contract; the ASP builder
scales ×100 to cm/step). The helper
`NuScenesLoader._infer_map_attributes(lanes, widths, intersections)` is
unit-tested on synthetic geometry (wide/straight → highway; curved, narrow,
or intersection-crossing → urban).

### 1.2 `infer_traffic_lights` (`src/data_loader.py`)

Module-level `infer_traffic_lights(map_data, agents, ego_trajectory)` and
`infer_controls_approach(map_data, ego_trajectory, ids=None)`. A red state
is emitted for an extracted intersection only when:

1. the ego is closing on it (`d_end < d_0`, `d_0 ≤ 60 m`), and
2. a **stopped** lead agent (`parked` flag, or < 0.5 m series displacement)
   sits 0–25 m ahead, within 3.5 m lateral of the ego heading, and before
   the intersection center.

The emitted state spans the horizon (`times: [0..5]`, CARLA-bridge
convention) and `controls_approach[iid]` maps to the nearest ego lane, so
the mapped R5.1 body can fire (the fallback body covers the unmapped case).
Moving leads infer nothing.

### 1.3 Harness flags

`experiments/run_calibration.py` and `experiments/replay_eval.py` gained
`--infer-map` / `--infer-lights` (both default `False`) and stamp the two
metadata booleans in the JSON summary. The flags feed the inferred facts to
the GT check, the predicted check, the corrector, and the post-fix
re-check.

## 2. Measured activation — warm tracked replay (10 mini scenes)

| Arm | GT safe | Pred safe | Pred fixed | Checker ms | Corrector ms |
|---|---|---|---|---|---|
| strict, heuristic | 0.30 | 0.00 | **0.60** | 125.4 | 2296.5 |
| **inferred, heuristic** | **0.20** | 0.00 | **0.60** | 130.3 | 2297.6 |
| strict, QP | 0.30 | 0.00 | **0.60** | 129.6 | 2569.8 |
| **inferred, QP** | **0.20** | 0.00 | **0.60** | 124.4 | 2606.7 |

### Rule-count delta (GT, strict → inferred)

| Rule | strict | inferred | Note |
|---|---|---|---|
| `urban_speed` (R1.1) | 0 | **4** | inferred 13.4 m/s urban cap now governs mapped lanes |
| red-light rules (R5.x) | 0 | 0 | 2 intersections inferred (scenes 2, 4), ego does not enter the box inside the 3 s horizon |
| all other reported rules | unchanged | unchanged | collision/lane/follow/priority counts identical |

Predicted-side counts are **identical** in both arms: the warm planner's
speeds stay below the inferred urban cap, and its plans do not enter the
two inferred signal boxes within the horizon. No fix-rate change follows
from the extra GT findings (they are false-positive-proxy observations,
not planner violations).

**Honest nulls.** Light inference activated context on 2/10 scenes but
produced 0 in-horizon R5.1 violations; map inference activated R1.1 on GT
only. This is a coverage report, not evidence that inferred limits match
posted law: the heuristic is a geometry proxy over nuScenes data that has
no posted limits or road classes.

## 3. Tests

`tests/test_data_loader.py`:
- `test_infer_map_attributes_helper` — highway/curved/narrow/intersection
  classification and the m/s limit values;
- `test_infer_map_attributes_opt_in_real` — strict map has no
  `road_type`/`speed_limit`, inferred map covers exactly the emitted lanes
  and only uses the two allowed limits (skips cleanly when data is absent);
- `test_infer_traffic_lights_helper` — stopped lead → red state →
  `controls_approach` → real `TrajectoryChecker` fires `red_light`;
  moving lead → `{}`.

## 4. Artifacts

| File | Contents |
|---|---|
| `experiments/replay_warm_heuristic_s32.json` | strict heuristic |
| `experiments/replay_warm_qp_s32.json` | strict QP |
| `experiments/replay_warm_heuristic_inferred_s32.json` | inferred heuristic |
| `experiments/replay_warm_qp_inferred_s32.json` | inferred QP |

## 5. Limitations

- Inferred limits are a **proxy**, never a legal claim; default off.
- Light inference depends on tracked-annotation quality and only detects
  red via stopped-lead behavior (no green/yellow/arrow inference).
- The 3 s horizon limits red-light activation to plans that actually enter
  the box; queue/stop-line rules (R10.1) stay silent because
  `last_queued_vehicle` is still manual context.
- nuScenes-mini only (10 scenes).
