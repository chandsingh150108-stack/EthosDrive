# Presentation Runbook — ASP Safety Shield

Course-project demo: slides, live dashboard, live playground, opening video,
backup walkthrough. Everything runs on CPU; no GPU, CARLA, or network is
needed at presentation time (the playground needs the local server).

## Status

| Plan | Item | Status |
|---|---|---|
| P0 | Opening video, dashboard, playground, backup walkthrough | done |
| P1 | CPU-only data sources (`warm_contexts_s34_frame_s37.json`, `gate_a_s37.json`) | done |
| P2 | Web dashboard architecture (Flask + canvas + cache) | done |
| P3 | ML panel + coverage heatmap (`pipeline.html`) | done |
| P4 | Draw-a-trajectory playground | done |
| P5 | 5-beat slide deck (`slides.html`) | done |
| P6 | 14-day schedule / run of show | done (this file) |
| P7 | Risks + fallbacks | done (this file) |
| P8 | File plan | done (actual files below) |
| P9 | Verification | technical checks done; human rehearsal pending |

## Pre-flight (T-30 minutes)

From `asp-safety/`:

```powershell
# 1. Replay cache (only if missing or rules changed)
python demo/build_cache.py

# 2. ML/coverage assets (needs the asp-safety env: nuscenes + matplotlib)
& "$env:USERPROFILE\anaconda3\envs\asp-safety\python.exe" demo/build_ml_assets.py

# 3. Optional: regenerate media (assets already committed in the working tree)
python demo/render_video.py
python demo/render_walkthrough.py

# 4. Serve everything
python demo/server.py
```

Open these tabs (all on `http://127.0.0.1:5000`):

1. `slides.html` — the deck (start here).
2. `/` — landing page.
3. `dashboard.html` — replay dashboard (scene 6 is the default).
4. `dashboard.html?scene=6&mode=playground` — playground.
5. `pipeline.html` — ML + coverage panel.

If port 5000 is busy: `python demo/server.py --port 5050` and use that port.

Offline fallback (no server): open `demo/static/slides.html`,
`demo/static/index.html` (landing), `demo/static/dashboard.html`, and
`demo/static/pipeline.html` directly. Videos and screenshots are local. The
playground needs the server.

## Run of show (8 minutes)

| Time | Beat | Action |
|---|---|---|
| 0:00 | Problem | Slide 2: L2 is not legality; tail events are the risk. |
| 0:45 | Idea | Slide 3: cameras -> SparseDrive -> ASP 67 rules -> repair. |
| 1:45 | Opening video | Slide 4: play `opening_s3.mp4` (off collides, shield holds). |
| 3:00 | Dashboard | Scene 6: flip **Shielded** off/on; switch **CorrectorQP**; show scene 0 (honest hold). |
| 5:00 | Playground | Click 3 waypoints; show findings -> repair (~0.4 s). |
| 6:30 | Results | Slide 5: Gate A + CARLA 45-run; read the caveats. |
| 7:30 | Close | Slide 6: interpretability + guarantees; appendix links. |

### Dashboard script

- Default: scene 6, heuristic, both paths shown. Say: “red is the neural
  plan; green is the ASP repair; rings are raw violation timesteps.”
- Click **Compare** to cycle both → raw-only → shielded-only. The raw path
  remains; the verdict still reflects the engine, and the layer-view note says
  which overlay is hidden.
- Drag the timeline or click the path to scrub continuously; **Play** animates
  the ego smoothly with interpolated sub-nodes.
- Click **CorrectorQP** to show engine parity.
- Click **S0**: the banner reads `EMERGENCY HOLD (uncorrectable)`; this is the
  documented P-23 maneuver boundary, not a hidden failure.
- Optional: **S3** is a stop/hold repair; **S7/S8** are already safe.

### Playground script

- Switch to **Playground**; click up to 5 points across a lane/agent.
- Drag a point to move it; the check re-runs on pointer release. Use **Undo**
  / **Clear**.
- The verdict panel shows initial findings, the repaired path, residual
  findings, applied groups, and latency. A typical 5-point scene-6 path is
  `lane_keeping -> safe` in ~0.4 s.
- Clear and draw a second path if time allows.

## Fallbacks

| Live element | Fallback |
|---|---|
| Opening video | `demo/assets/opening_s3.mp4` (also `.gif`, poster) |
| Dashboard | `demo/assets/dashboard_walkthrough.mp4` (also `.gif`) |
| Dashboard stills | `demo/assets/walk_states/replay_scene6.png`, `raw_only.png`, `giveup_scene0.png` |
| Playground | `demo/assets/walk_states/playground.png` (5-point demo) or the deep link above |
| Slides | `demo/static/slides.html` from `file://` |
| Slides PDF | `demo/assets/slides.pdf` (7 pages; video poster fallback) |
| Coverage | `demo/static/pipeline.html` from `file://` |

If the server dies, switch to the `file://` pages and the videos. If the video
codec fails, use the GIF.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Live server crash | `file://` pages + MP4/GIF fallbacks; no network dependency |
| Port 5000 busy | `--port 5050` |
| Playground slow on a hard path | Show the prefilled deep link; typical is ~0.4 s |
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

- [x] Dashboard runs from the repo CPU-only and renders a scene with a working
  raw <-> shielded toggle and heuristic/QP switch.
- [x] Every displayed number matches a `_s37` artifact; no legacy rate is shown
  unlabeled.
- [x] The playground repairs hand-drawn violations through the real
  `TrajectoryChecker` with up to 5 draggable waypoints (verified: 5-point
  `lane_keeping -> safe`, ~0.4 s).
- [x] Every live element has a recorded fallback (videos, GIFs, screenshots).
- [x] Slides and pipeline page render from both HTTP and `file://`.
- [x] `demo/assets/slides.pdf` renders 7 pages with text and the video poster
  fallback.
- [ ] 8-minute rehearsal on the presentation laptop (presenter; use the table
  above). This is the only open acceptance item.

## Actual file plan (P8)

| File | Purpose |
|---|---|
| `demo/build_cache.py` | Replay cache from the S37 context dump |
| `demo/build_ml_assets.py` | 6-camera sheet, plan plot, coverage data |
| `demo/server.py` | Flask: replay, playground, pages, assets |
| `demo/render_video.py` | Opening split-screen S3 video |
| `demo/render_walkthrough.py` | Backup dashboard walkthrough |
| `demo/static/index.html` | Landing page |
| `demo/static/dashboard.html` | Replay dashboard + playground UI |
| `demo/static/pipeline.html` | ML + coverage page (P3) |
| `demo/static/slides.html` | 5-beat deck + appendix (P5) |
| `demo/static/ml_data.js` | Generated coverage/repair data |
| `demo/assets/*` | MP4/GIF/poster/state screenshots |

Deviations from the original plan: Flask instead of FastAPI (already
installed); the Gradio/Streamlit prototype was skipped (the Flask prototype
was built directly); the opening video is rendered from the frozen S3 run JSONs
instead of a new CARLA capture (CPU-only, deterministic).
