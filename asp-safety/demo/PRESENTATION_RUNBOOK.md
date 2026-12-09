# Presentation Runbook — ASP Safety Shield

Course-project demo: live dashboard with ASP and baseline routes, opening
video, backup walkthrough. Everything runs on CPU; no GPU, CARLA, or network is
needed at presentation time.

## Status

| Plan | Item | Status |
|---|---|---|
| P0 | Opening video, dashboard, baseline routes, backup walkthrough | done |
| P1 | CPU-only data sources (`warm_contexts_s34_frame_s37.json`, `gate_a_s37.json`) | done |
| P2 | Web dashboard architecture (Flask + canvas + cache) | done |
| P3 | ML panel + scene audit (`pipeline.html`) | done |
| P4 | Route comparison (ASP, STL, SMT, MICP, CommonRoad) | done |
| S38 | Baselines, neutral oracle (`baselines.html`) | done |
| P6 | 14-day schedule / run of show | done (this file) |
| P7 | Risks + fallbacks | done (this file) |
| P8 | File plan | done (actual files below) |
| P9 | Verification | technical checks done; human rehearsal pending |

## Pre-flight (T-30 minutes)

From `asp-safety/`:

```powershell
# 1. Replay cache (only if missing or rules changed)
python demo/build_cache.py

# 2. Add the five CommonRoad scenarios (uses the cr-route venv)
python demo/build_commonroad_cache.py

# 3. S38 baselines cache (no planner, no CARLA)
python demo/build_s38_cache.py

# 3. ML assets (needs the asp-safety env: nuscenes + matplotlib)
& "$env:USERPROFILE\anaconda3\envs\asp-safety\python.exe" demo/build_ml_assets.py

# 4. Optional: regenerate media (assets already committed in the working tree)
python demo/render_video.py
python demo/render_walkthrough.py

# 5. Serve everything
python demo/server.py
```

Open these tabs (all on `http://127.0.0.1:5000`):

1. `/` — landing page.
2. `dashboard.html` — replay dashboard (scene 6 is the default).
3. `dashboard.html?scene=6&method=all` — all routes overlaid.
4. `pipeline.html` — ML + scene audit panel.
5. `baselines.html` — S38 baselines and neutral oracle.

If port 5000 is busy: `python demo/server.py --port 5050` and use that port.

Offline fallback (no server): open `demo/static/index.html` (landing),
`demo/static/dashboard.html`, `demo/static/pipeline.html`, and
`demo/static/baselines.html` directly.
Videos, screenshots and the replay cache are local.

## Run of show (8 minutes)

| Time | Beat | Action |
|---|---|---|
| 0:00 | Problem | L2 is not legality; tail events are the risk. |
| 0:45 | Idea | Cameras → SparseDrive → ASP 67 rules → repair; show `pipeline.html`. |
| 1:45 | Opening video | Play `opening_s3.mp4` (off collides, shield holds). |
| 3:00 | Dashboard | Scene 6: pick **ASP QP**, then show scene 0 (honest hold). |
| 5:00 | All routes | Scene 6, **All methods**: raw, ASP heuristic/QP, STL, SMT, MICP overlaid. |
| 6:30 | Results | `baselines.html`: Gate A + CARLA 45-run. |
| 7:30 | Close | Interpretability + guarantees; questions. |

### Dashboard script

- Default: scene 6, ASP heuristic, raw reference dashed red.
- Pick a route in the **Route** selector; every choice redraws the verdict and
  the scene-list chips. **All methods** overlays raw, ASP heuristic, ASP QP,
  STL, SMT and MICP with a legend and a per-method table.
- Drag the timeline or click the path to scrub continuously; **Play** animates
  the ego smoothly.
- Pick **ASP QP** to show engine parity.
- Click **Construction**: the banner reads `Emergency hold (uncorrectable)`;
  this is the documented P-23 maneuver boundary, not a hidden failure.
- Optional: **Jaywalker** is a stop/hold repair; **Night speed** and
  **Wet night** are already safe.
- Open a **CommonRoad** scene to show the official-route map and rule
  residuals.

### Route comparison script

- Switch to **All methods** and name the lead route (green, ASP heuristic).
- Point out that STL, SMT and MICP are scored by the same 67-rule checker and
  were not tuned to it; the residual column is the honest signal.
- Switch to **SMT (Z3)** or **MICP** alone to show its verdict, solver status
  and residual rings.
- Select a **CommonRoad** scene (lane change, junction merge, straight-through
  junction, roundabout left, right turn) to show the official-route map.

## Fallbacks

| Live element | Fallback |
|---|---|
| Opening video | `demo/assets/opening_s3.mp4` (also `.gif`, poster) |
| Dashboard | `demo/assets/dashboard_walkthrough.mp4` (also `.gif`) |
| Dashboard stills | `demo/assets/walk_states/replay_scene6.png`, `raw_only.png`, `giveup_scene0.png` |
| All routes | `dashboard.html?scene=6&method=all` or `walk_states/replay_scene6.png` |
| Pipeline | `demo/static/pipeline.html` from `file://` |
| Baselines | `demo/static/baselines.html` from `file://` (`baselines_data.js`) |

If the server dies, switch to the `file://` pages and the videos. If the video
codec fails, use the GIF.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Live server crash | `file://` pages + MP4/GIF fallbacks; no network dependency |
| Port 5000 busy | `--port 5050` |
| All-routes overlay slow | Use the single-route selector; the cache is precomputed |
| Video autoplay blocked | Click play; the poster and GIF are available |
| Quoting stale numbers | Use only the cheat sheet below; legacy pre-S37 rates are not shown |
| Reviewer asks about CARLA/GPU | The demo is CPU-only; CARLA evidence is the frozen 45-run matrix |
| Overclaiming | State the caveats: lane engine, kinematic actors, mini scale, 3 s horizon |

## Numbers cheat sheet

**S37 Gate A (frame-corrected, 10 warm contexts)** — source
`experiments/gate_a_s37.json`:

- Frame L2 **5.623 m** [3.240, 8.320]; raw L2 8.737 m.
- Initial safe 2/10; newly fixed **3/8 = 0.375** [0.125, 0.750];
  anchor-valid 3/8; final safe 5/10; 2 start-state uncorrectable.
- Heuristic = CorrectorQP scene by scene (McNemar p = 1.0).

**S37 strided windows** — source `experiments/windowed_eval_s37.md`:

- 80 windows; 36/80 initially safe; 28/44 = 0.636 newly fixed; L2 6.18 m.

**CARLA multi-seed matrix** — source
`experiments/carla_metrics_multiseed.json`:

- Collision **17.8%** (8/45); off **40.0%** (6/15); heuristic **13.3%**
  (2/15); **CorrectorQP 0/15**.
- Route completion 37.8%; safe hazard hold 44.4%; stalled 13.3%;
  intervention 0.505; replan wall 437 ms.
- Caveats: lane-plan engine drives the ego; scripted actors are kinematic;
  seed variation is spawn-based; wall-cap = survived the hazard, not route
  completion.

**Catalog** — 67 rule IDs, 72 finding heads; 8 fired on the 10 saved raw
plans; 64 silent on these nuScenes contexts (no posted limits, lights, intent,
pedestrians, weather, workers). Silence is documented in
`docs/test_coverage.md`, not missing code.

## P9 acceptance checklist

- [x] Dashboard runs from the repo CPU-only and renders the ASP heuristic/QP,
  STL, SMT, MICP and all-methods routes over the nuScenes and CommonRoad scenes.
- [x] Every displayed number matches a `_s37` artifact; no legacy rate is shown
  unlabeled.
- [x] Each baseline route is the real STL/SMT/MICP repair baked into the cache,
  and CommonRoad routes use the official route planner where available.
- [x] Every live element has a recorded fallback (videos, GIFs, screenshots).
- [x] Pipeline page renders from both HTTP and `file://`.
- [ ] 8-minute rehearsal on the presentation laptop (presenter; use the table
  above). This is the only open acceptance item.

## Actual file plan (P8)

| File | Purpose |
|---|---|
| `demo/build_cache.py` | Replay cache from the S37 context dump (ASP + baselines) |
| `demo/build_commonroad_cache.py` | Append the five CommonRoad scenarios |
| `demo/_dump_commonroad.py` | CommonRoad loader for the compatible venv |
| `demo/build_ml_assets.py` | 6-camera sheet, plan plot, scene audit data |
| `demo/server.py` | Flask: caches, pages, assets, legacy playground endpoint |
| `demo/render_video.py` | Opening split-screen S3 video |
| `demo/render_walkthrough.py` | Backup dashboard walkthrough |
| `demo/static/index.html` | Landing page |
| `demo/static/dashboard.html` | Replay dashboard with route comparison |
| `demo/static/pipeline.html` | ML + scene audit page (P3) |
| `demo/static/ml_data.js` | Generated scene-audit data |
| `demo/assets/*` | MP4/GIF/poster/state screenshots |

Deviations from the original plan: Flask instead of FastAPI (already
installed); the Gradio/Streamlit prototype was skipped (the Flask prototype
was built directly); the opening video is rendered from the frozen S3 run JSONs
instead of a new CARLA capture (CPU-only, deterministic).
