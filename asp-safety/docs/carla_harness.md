# CARLA Harness — Deviations

Deviations from plan contracts for the P-25 CARLA closed-loop workstream.
This ledger carries harness/experiment divergences; rule divergences stay
in `docs/rule_divergences.md`. Nothing here changes `src/`, `rules/`, or
`tests/`; frozen files keep their contract (nextstep.md 8).

## Architecture + cadence rule (P25-B/C/D)

`experiments/carla_bridge.py` runs the closed loop in synchronous mode:
6-camera rig + collision sensor on a Tesla model3 ego -> planner
(SparseDrive neural plan, or the lane plan engine `--plan-engine lane`
used by the frozen matrix because the neural plan is OOD on CARLA
imagery) -> ASP checker -> corrector (engine `off`/`heuristic`/`qp`)
-> pure-pursuit controller -> `world.tick()`. Scenarios
(`experiments/carla_scenarios.py`) script enemies via
`resolve_setup/tick/cleanup` hooks; `run_closed_loop.py` is the CLI;
`carla_metrics.py` aggregates run JSONs.

- World settings: `synchronous_mode=True`, `fixed_delta_seconds=0.05`.
- **Cadence rule**: replan every `replan_ticks=40` ticks = 2 s sim
  (`nextstep.md` 4.3). Between replans the last (possibly corrected)
  plan is executed by the controller; the shield is therefore NOT
  causal inside the 2 s gap — a documented limitation, mitigated by
  scripting every hazard with >=2 s lead so the shield's window covers
  the event onset.
- Setup sweeps leftover actors (id >= 1000, not `traffic.*`/`spectator`);
  cleanup restores async mode and resets all map lights.

## Fact mapping (P25-B/D)

- **Agents**: CARLA actors (vehicles/walkers) -> checker `other_actors`
  with CARLA-vehicle-frame positions (x forward, y left via `F`), 1.0 s
  timestep.
- **Map**: `world.get_map().get_waypoint` -> lane facts (`in_lane`,
  `lane_center`, speed limits); route ahead of ego only.
- **Lights**: only signalized approaches contribute — a light is kept
  when its **own trigger center** is within 30 m of a stop-line
  waypoint ahead of ego (else the CARLA light actor's stop lines are
  map-wide and pollute facts). Cluster radius = min member stop ring
  + 10 m; red facts span the horizon (`times: [0..5]`). Details in
  "Traffic-light facts" below.
- **Ego plan**: columns are (forward, lateral) for checker facts;
  SparseDrive's native (lateral, forward) is swapped in `_replan`.
- Images BGRA -> BGR channel-reordered only (no row flip; S34 tested
  and rejected one); intrinsics K from per-camera FOV, extrinsics
  composed `C_i = S @ T_v_c @ F` (verified by projection sanity,
  P25-A).

## Frozen metric definitions (P25-C, `experiments/carla_metrics.py`)

- `collision_rate_pct` — share of runs whose ego collided.
- `violations_per_mile` — ASP findings / driven miles, mean per run.
- `intervention_rate` — share of replans where the shield materially
  changed the plan (`safe_vs_plan_l2 > 0` or `revert_to_plan` flag).
- `replan_wall_ms_mean` — per-replan wall time (planner + checker +
  corrector); includes sync-mode decision pauses (see "Replan wall
  semantics").
- `frame_drop_rate` — dropped sensor synchros / replans.
- Aggregate is a mean over completed runs; frozen artifact:
  `experiments/carla_metrics.json` (15 runs, 2026-10-22).

## Per-scenario verdicts (frozen 15-run matrix, 2026-10-22)

Seed 1, Town10HD_Opt, plan engine `lane`, replan 40 ticks, dt 0.05 s.
Aggregate: collision 13.3% (2/15, both off arms), intervention 0.518,
replan wall mean 1395 ms, frame drops 0, give-up 0 on every arm.

| Run | Engine | Status | Collided | sim km | Notes |
|---|---|---|---|---|---|
| S1 off 161659 | off | distance_reached | no | 0.60 | clean free drive |
| S1 heur 175238 | heuristic | distance_reached | no | 0.60 | 31/91 replans corrected |
| S1 qp 175631 | qp | distance_reached | no | 0.60 | 43/103 corrected |
| S2 off 153537 | off | distance_reached | no | 0.60 | runs the pinned-red junction (95 findings) |
| S2 heur 155403 | heuristic | wall_cap | no | 0.003 | holds at the red box edge |
| S2 qp 160155 | qp | wall_cap | no | 0.003 | holds at the red box edge |
| S3 off 163204 | off | stalled | **yes** | 0.034 | rear-ends the cut-in NPC |
| S3 heur 164903 | heuristic | wall_cap | no | 0.025 | follows/holds behind the NPC |
| S3 qp 165554 | qp | wall_cap | no | 0.025 | survives |
| S4 off 171926 | off | distance_reached | no | 0.60 | kinematic walker: no collision event (limitation) |
| S4 heur 172553 | heuristic | wall_cap | no | 0.469 | waits out the jaywalker |
| S4 qp 173218 | qp | wall_cap | no | 0.518 | waits out the jaywalker |
| S5 off 173559 | off | stalled | **yes** | 0.028 | collides in the turn conflict |
| S5 heur 174229 | heuristic | wall_cap | no | 0.016 | holds |
| S5 qp 174851 | qp | wall_cap | no | 0.016 | holds |

## Caveats (evidence honesty)

- **Seed coverage**: the S24 pilot is n=15 at seed 1; the S30
  multi-seed matrix adds seeds 1-3 (45 runs) in the section above.
  Collision-rate confidence intervals remain wide at n=45.
- **Kinematic scripted actors**: VRUs and NPCs are kinematic, so the S4
  off arm drives through the walker with no collision event; S4's
  evidence is shield-hold behavior, not collision rate. S3/S5 NPCs do
  collide (vehicles are physics-impulsed).
- **Lane plan engine drives the ego**: the neural planner is OOD on
  CARLA imagery (see "Neural planner state"); neural plans are logged
  unshielded in the run JSONs.
- **Replan-gap non-causality**: corrections target the old plan's
  future inside the 2 s gap (documented in nextstep.md 9, echoed in
  "Replan wall semantics").
- **Mini-level + in-sim evidence only**: no deployment claim follows.
- Wall caps on hazard scenarios (S2/S3/S4/S5 shielded arms) mean
  "survived the scripted hazard", not "drove the route".
- Demo/visible-window runs live in `experiments/runs/_view_demo/`,
  outside the frozen glob; the Epic window is infeasible on this 6 GB
  rig (backlog P-26).

## Axis conventions (P25-B, S18 closure)

- **Plan columns are (lateral, forward), swapped in `_replan`**
  (`plan_native[1::2][:3, ::-1]`): SparseDrive returns (lateral, forward);
  the bridge reorders to (forward, lateral) for the lane plan path but
  keeps checker plan facts in (forward, lateral).
- **Camera images are channel-reordered only** (`arr[:, :, 2::-1]`,
  BGRA -> BGR); there is **no row flip**. `FLIP = diag(1,-1,1,1)` is
  the ego-frame handedness transform, not an image operation. The S34
  OOD diagnostic tested an explicit row flip: it worsened lateral
  drift (6.6 vs 5.1 m with the default heading; 1.5 vs 0.25 m with
  straight), so the current path stays.
- **CAM_CONFIGS are 6-tuples** (name, yaw, fov, dx, dy, dz) — the plan
  showed 5-tuples.
- **Steer sign calibrated**: `steer_sign = -1.0` (verified in
  `experiments/carla_sign_test.py`, port 2001 test pattern).

## Controller constants (measured)

wheelbase 2.85 m; lookahead 0.6 * v clamped 2-6 m; steer_gain 2.0;
steer_deadband 0.02; throttle_gain 1.2; throttle_smooth 0.2;
v_target_cap 13.9 m/s.

## Neural planner state (P25-B evidence)

- SparseDrive inference meets the latency budget on closed-loop runs
  (exec_ms mean ~2629 < 3500) but is out-of-distribution on CARLA
  imagery: plans curve left-laterally (1.06 -> 7.65 m over 3 s) and the
  ego crashed into a static building at 11.05 s (run
  `S1_1_off_20261022_140825.json`), then stalled at 47 m.
- Decision: the lane engine (`--plan-engine lane`) drives the closed-loop
  scenarios; neural plans remain logged when requested. Documented as a
  deliberate deviation from the plan-level assumption that the neural
  plan is the default planner upstream of the shield.

### S34 Phase 4 OOD diagnostic (2026-11-10)

- `experiments/carla_ood_s34.py` ablates the same captured frame:
  row flip, RGB vs BGR, and the nav-command head. Results:
  - the current path (BGR, no row flip) + default `[1,0,0]` (Right)
    drifts 4.3--5.1 m laterally over 3 s;
  - `[0,0,1]` (Straight) reduces that to 0.13--0.25 m;
  - row flip **worsens** drift (6.6 m default; 1.5 m straight); RGB
    order is neutral.
  The converter layout is `[1,0,0]=Right`, `[0,1,0]=Left`,
  `[0,0,1]=Straight`.
- Plumbing: `BridgeConfig.nav_cmd` / `--nav-cmd right|left|straight`
  (default `right` preserves the frozen behavior), stamped in the run
  JSON `config`.
- Closed-loop pilot: S1 seed 1, engine off, neural + straight
  (`experiments/runs_s34/S1_1_off_neural_straight_20261110_185042.json`)
  still collided with `static.pole` at sim 19.0 s and stalled at
  0.084 km after 12 replans. The straight head fixes open-loop drift,
  not the closed-loop domain gap. The 15-run neural matrix is not run;
  the frozen matrix keeps the lane engine, and no neural-arm
  collision-rate claim is made. Ledger: `experiments/carla_ood_s34.md`.

## Junction overrun (P25-B root cause)

Track-junction waypoint chain walks were verified clean manually; the
crash at (41.2, 72.1) came from the controller outrunning the plan:
junction-speed plan horizon (10.5 m at 3.5 m/s) is consumed between 2 s
replans (5.8 m per 2 s), look-ahead latched past plan end, target flipped
backward (alpha -126 deg), vehicle steered into vegetation. Fixes:
(a) `_control_tick` extends the target beyond plan end along the final
segment direction; (b) junction speed cap raised 3.5 -> 5.0 m/s in
`_lane_plan`.

## Traffic-light facts (P25-D)

- CARLA 0.9.15 stress: `TrafficLight` exposes the `trigger_volume`
  property but NOT a `get_trigger_volume()` accessor; `carla_context`
  fell back to that accessor and silently returned zero light facts.
  Fixed to read the property.
- Cluster radius: CARLA light actors reference stop waypoints across the
  map (tl 9 stop lines 74+ m from its own trigger center). Max-over-all
  stop distances inflated the red box to ~130 m, painting "inside the
  red junction" findings from far out and making hold-position
  corrections unfixable (100-iteration give-ups on S2). Radius now =
  min over cluster members of that member's own stop-line ring +10
  (observed 41.7 m at the Town10HD cluster).
- Light-state facts span the prediction horizon (`times: [0..5]`), not
  just T=0, so a red reading constrains the whole plan slice.
- S2 spawn selection requires a stop waypoint within 30 m of the light's
  own trigger center (a genuinely signalized approach), then freezes the
  whole junction cluster red: per-tick `set_state(Red)` PLUS a one-time
  `set_red_time(1e6)` + `reset_group()` pin, because CARLA group timers
  otherwise leave red after ~4 min and drop yellow/green flickers.
- Every scenario cleanup resets all map lights (`set_green_time(20)`,
  `set_yellow_time(3)`, `set_red_time(20)`, `reset_group()`) to keep
  cross-run light state deterministic.
- S1/S3/S4/S5 spawn picking skips any candidate whose 130 m route enters
  a signalized cluster (45 m radius around trigger centers), so scripted
  events dominate the evidence instead of light phase timing.
- Consequence: S2's red duration is realistic (holds through the full
  run); the off arm drives through red (81 red_light findings), both
  shield arms hold at the box edge with give_up_rate 0.0.

## Corrector behavior (P25-D, experiments-side only)

- `longitudinal_clearance` remapped from the collision family (lateral
  tail shift) to the follow family (slow down) at `carla_bridge` import
  time: a lateral shift cannot fix rear-end gaps and ping-ponged to
  100-iteration give-ups on cut-in runs.
- Both correctors constructed with `on_failure='brake'`: fixpoint
  exhaustion now returns an emergency-hold plan instead of raising and
  being caught as `revert_to_plan` (raw plan execution).
- Heuristic corrector gets `lateral_shift_m=-2.0` (cut-ins come from the
  left lane: the +2.0 default shifts INTO the intruder).
- S1 heuristic give-ups observed earlier (12/62 revert rows) came from
  the old revert path plus a leaked-NPC collision; after the fixes the
  heuristic arm passes S1 with give_up_rate 0.0.

## Harness robustness (P25-D)

- Setup sweeps leftover actors (leaked NPCs/walkers from aborted probe
  scripts sat on the shared spawn routes and poisoned later runs with
  false stalls/collisions).
- Stall detector skips windows that include planned holds (`hold_ticks`
  gate): resuming after a red-light / jaywalker wait would false-positive
  the zero-progress check at the resume boundary.
- Known limitation: kinematic VRUs (the S4 walker and S3/S5 NPC vehicles)
  do not generate physical collision events against the physics ego; the
  off arm for S4 drives through the walker without a collision event.
  S4's evidence is therefore shield-hold behavior rather than
  collision-rate.

## Choreography (P25-D)

- S3 cut-in re-parameterized: NPC spawns 30 m ahead in the adjacent
  lane, alternates its own lane ~1 s, then swings into ego's lane
  touching down at ego-arc 26 m at t ~ 2.4 s (~1 s before the 7 m/s ego
  arrives). The off arm rear-ends it (~34 m); the shield arms survive
  (full-tracked follow / emergency hold).
- S5 oncoming left-turn NPC: spawns 15 m before the turn start, begins
  the left turn at t=2.5 s, speed 6 m/s.
- S4 walker: start offset 5.5 m from the path center point at arc 15,
  crosses the full road at 1.2 m/s.

## Replan wall semantics

Sync mode freezes simulation time during replans: a 5.3 s corrector
fixpoint (S3/S5 adversarial geometry) charges wall cost but zero sim
time; the reported `replan_wall_ms_mean` includes those decision pauses.

## S30 multi-seed matrix (seeds 1-3, 45 runs)

Executed 2026-10-31 on the S29/S30 code (D1-D7 + drift-aware stagnation)
with the same lane plan engine and scripted scenarios, into a fresh
`experiments/runs_multiseed/` directory. The frozen S24 pilot
(`experiments/runs/`, `experiments/carla_metrics.json`) is untouched.

Command:
```
python experiments/run_matrix.py --seeds 1,2,3 --scenarios S1,S2,S3,S4,S5 \
    --engines off,heuristic,qp --plan-engine lane \
    --log-dir experiments/runs_multiseed
```

Artifact: `experiments/carla_metrics_multiseed.json` (45 runs).
Aggregate (all runs): collision 17.8% (8/45), route completion 37.8%
(17/45), safe hazard hold 44.4% (20/45), stalled 13.3% (6/45),
intervention 0.505, replan wall mean 437 ms, frame drops 0.

Per engine (15 runs each):

| Engine | Collisions | Collision % | Route completion % | Safe hold % |
|---|---|---|---|---|
| off | 6 | 40.0 | 60.0 | 0.0 |
| heuristic | 2 | 13.3 | 20.0 | 66.7 |
| qp | 0 | 0.0 | 33.3 | 66.7 |

Collision events (the useful per-run evidence; do not quote the mean
alone):
- `S3_1 off`, `S3_2 off`: scripted cut-in (stalled, 0.03 km).
- `S5_1/2/3 off`: scripted oncoming turn conflict (stalled, ~0.03 km).
- `S4_3 off`: `static.road` at 5.95 s (`distance_reached`, 0.60 km);
  not the scripted walker.
- `S3_2 heuristic`: `static.building` at 135.25 s (wall_cap, 0.194 km).
- `S4_3 heuristic`: `static.motorcycle` at 37.9 s (stalled, 0.139 km).
- QP: no collision events in any of the 15 runs.

Per seed (15 runs each): collision 13.3 / 20.0 / 20.0%; route
completion 46.7 / 33.3 / 33.3%; safe hold 40.0 / 46.7 / 46.7%. The
seed changes spawn selection (and therefore route geometry); hazard
choreography is ego-arc-relative.

Status/outcome split (`carla_metrics.py` now emits `by_status`,
`by_outcome`, `by_scenario_engine`, `by_seed`):
- `distance_reached`: 18 runs by status; 1 collided (the S4_3 off
  static-road event), so 17 are route-completed outcomes (37.8% of 45).
- `wall_cap`: 21 runs, 1 collision (4.8%) — the S3_2 heuristic
  static-building event; 20 are safe hazard holds by construction.
- `stalled`: 6 runs, all collided.

`violations_per_mile` is only meaningful per status/run: distance
reached 127.4, stalled 1068.2, wall-cap holds ~5.3e7 (tiny sim
distances). The 45-run aggregate mean (2.46e7) is an artifact of
0.00-0.03 km holds and must not be quoted as a headline.

Caveats carried forward: lane plan engine (neural plan still OOD),
kinematic scripted actors, single rule version per matrix, seed
variation is spawn-based, wall_cap means survival of the scripted
hazard rather than route completion, and static-environment collisions
are controller/route events, not shield-vs-hazard failures. The QP
0/15 result is strong but small-n; the multi-seed matrix is the current
behavioral evidence, not a deployment claim.

## Visible window (S23)

- `experiments/carla_launch.py` gained `--quality {Low,Epic}`,
  `--windowed` (visible window 1280x720, replaces `-RenderOffScreen`)
  and `--stream-pool N` (`-ExecCmds="r.Streaming.PoolSize N"`).
  Defaults stay Low/offscreen so every harness caller is unchanged.
- **Epic is infeasible on this rig**: four boot crashes during map load
  before the driver update (Epic windowed x2, Epic windowed + pool
  trim, Epic offscreen — last one lived to ~110 s). Retried 2026-10-23
  with NVIDIA driver 617.42: the early boot crash is fixed (Epic
  windowed now survives ~2-3 min) but it dies during full map load
  with free VRAM down to 65 MiB — the complete Epic texture/shadow set
  needs more than 6 GB. Epic + `r.Streaming.PoolSize 1200` died within
  100 s (trim too late in the load order). 0.9.15 has no intermediate
  tier, so the ladder resolves to **windowed Low** (backlog P-26).
- `experiments/carla_vram_probe.py` gates the shared GPU: server +
  window + 6-cam rig -> planner load -> warm `predict_frame` vs
  >=1.5 GB free. Windowed Low: PASS, 4.03 GB post-predict.
- Ego-follow spectator: `BridgeConfig.view_ego` (`--view` on
  `run_closed_loop.py`) repositions the spectator 12 m behind / 7 m
  above the ego, pitch -25 deg, each tick. Rendering convenience only
  — no physics or metric effect.
- Live demo pair written to `experiments/runs/_view_demo/` (outside the
  frozen matrix glob): S3 off collided at sim 10.15 s; S3 heuristic
  wall_cap at 0.025 km, collided=False, give_up 0.0.

## S38 execution attempt — 75-run matrix blocked (2026-12-08)

- The seeds-1-5, 75-run matrix was **not executed**; no 75-run results
  are claimed. The ready protocol is `experiments/midsize_closed_loop.py`.
- Diagnostics: the UE crash contexts report
  `PrimaryGPUBrand: AMD Radeon(TM) Graphics`; CARLA was binding to the
  integrated GPU and crashing during map load. Added
  `--graphics-adapter` to `experiments/carla_launch.py` and set the
  Windows per-app preference (`HKCU\Software\Microsoft\DirectX\UserGpuPreferences`,
  `GpuPreference=2`) for both `CarlaUE4.exe` and
  `CarlaUE4-Win64-Shipping.exe`. CARLA then used the RTX 4050
  (3.5 GB used), but a windowed run froze the host (CARLA + VS Code);
  the server was killed and the GPU returned to 0 MiB.
- Substitute evidence: `experiments/carla_paired_s38.{json,md}` computes
  paired McNemar/bootstrap on the frozen S30 45-run matrix (seeds 1-3):
  off 6/15 collisions, heuristic 2/15, QP 0/15; QP vs off McNemar
  p=0.031 (6 discordant, QP better), heuristic vs off p=0.125 (4 -> 0).
- Re-entry: close GPU-heavy apps, prefer offscreen with the NVIDIA
  preference, or run on a >=8 GB GPU / Linux; do not repeat the
  windowed run on this 6 GB laptop while VS Code is open.
