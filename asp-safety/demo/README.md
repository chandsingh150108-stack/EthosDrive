# Demo — ASP Safety Shield Dashboard, Playground, and Videos

CPU-only presentation dashboard for the course project. It replays the S37
frame-corrected warm nuScenes-mini contexts, shows the neural planner's raw
trajectory against the 67-rule ASP findings, and overlays the corrected
solution from the heuristic corrector or `CorrectorQP`.

No GPU, CARLA, network, or dataset is needed at presentation time.

## Build the cache (once)

From `asp-safety/`:

```powershell
python demo/build_cache.py
```

This runs the real `TrajectoryChecker` (with `interstep_check=True`) and both
correctors over `experiments/warm_contexts_s34_frame_s37.json`, then writes
`demo/cache/scenes.json`. Re-run it only if the source dump or the rules
change. Options:

```powershell
python demo/build_cache.py --scenes 2,3,6 --engines heuristic
python demo/build_cache.py --dump experiments/warm_contexts_s34.json --out demo/cache/scenes.json
```

## Run the site

The landing page is `demo/static/index.html` (served at `/`). It links to the
replay dashboard (`dashboard.html`), the pipeline page, and the slides.

Option A — local server:

```powershell
python demo/server.py
python demo/server.py --port 5050   # if 5000 is busy
```

Open <http://127.0.0.1:5000> for the landing page, or
<http://127.0.0.1:5000/dashboard.html> for the replay dashboard. The server uses
only Flask (already available in the `asp-safety` environment) and serves the
static UI.

Option B — no server at all (recommended backup):

Open `demo/static/index.html` (landing) or `demo/static/dashboard.html` (replay)
directly in a browser. `build_cache.py` writes `demo/static/cache.js`, so the
dashboard loads the same data from `file://` with no Python process and no
network. Query links still work, e.g.
`demo/static/dashboard.html?scene=6&engine=qp&t=2`.

## Playground (live ASP check)

Start the local server (Option A above), open the page, and switch to
**Playground**. Click up to **5 waypoints**; drag any point to move it, and use
**Undo** / **Clear**. The backend prepends the ego anchor `(0,0)` and runs the
real `check()` + heuristic `correct()` on the drawn path against the selected
scene's agents and map, re-checking on pointer release. The result shows the
violations, the repaired path, residual findings, applied corrections, and
latency.

The ASP surface supports 6 points total (`T <= 6`), so the demo caps at 5 user
points plus the anchor. The replay draws additional interpolated sub-nodes for
visual density, but the verified horizon remains 3 s.

Deep link for rehearsal or QA:

```text
http://127.0.0.1:5000/dashboard.html?scene=6&mode=playground&points=4,-2,7,-3,10,-2,13,-1,16,0
```

The playground needs the local server (Clingo); the replay works from
`file://` without one.

## Pipeline & coverage page (P3)

Build the ML/coverage assets (needs the `asp-safety` env for nuscenes-devkit +
matplotlib):

```powershell
& "$env:USERPROFILE\anaconda3\envs\asp-safety\python.exe" demo/build_ml_assets.py
```

This writes:

- `assets/cameras_scene6.png` — real nuScenes-mini 6-camera input.
- `assets/plan_scene6.png` — raw plan vs ASP repair on the map.
- `static/ml_data.js` — family heatmap, 72-head coverage strip, scene-6 audit,
  and the N-1 active/silent table.

Open `pipeline.html` from the server (`/pipeline.html`) or directly from
`demo/static/pipeline.html`.

## Slides and runbook (P5/P6/P7)

- `demo/static/slides.html` — 7-slide deck (5-beat story + appendix) with
  keyboard navigation (`←`/`→`, `Space`, `F` for fullscreen) and hash links.
- `demo/assets/slides.pdf` — 7-page print/PDF fallback (generated from
  `slides.html?print=1`; the video is replaced by its poster).
- `demo/PRESENTATION_RUNBOOK.md` — pre-flight, 8-minute run of show, exact
  dashboard/playground actions, fallbacks, risks, numbers cheat sheet, and the
  P9 acceptance checklist.

## Opening video and backup walkthrough

CPU-only, generated from frozen artifacts:

```powershell
python demo/render_video.py        # split-screen S3 cut-in: off collides, shield survives
python demo/render_walkthrough.py  # dashboard states: replay, layers, QP, give-up, playground
```

Outputs under `demo/assets/`:

- `opening_s3.mp4` / `.gif` — the 12 s opening video (frozen S3 runs).
- `opening_s3_poster.png` — collision-moment poster frame.
- `dashboard_walkthrough.mp4` / `.gif` — the backup walkthrough.

`render_walkthrough.py` starts its own local server and uses headless Chrome;
it needs Chrome but no GPU or CARLA.

## What is shown

- Scene list with a status chip: `FIXED`, `SAFE`, `RESIDUAL`, `START-STATE`.
- Canvas: lanes, intersections, crosswalks, sidewalks, tracked agents,
  ground truth (dashed), raw plan (red), shielded plan (green), violation
  rings (hover for the rule name), and the ego marker at the selected
  timestep.
- Controls: heuristic vs `CorrectorQP`, continuous timestep slider (0.05 s
  step), smooth play/pause, click-the-path scrubbing, one-click
  raw → shielded → both compare, layer toggles, and the Replay / Playground
  mode switch.
- Verdict panel: initial vs residual findings, applied correction groups,
  L2 before/after, correction displacement, repair type, gate result, and the
  S37 Gate A baseline strip.

## Honesty notes

- The baseline strip quotes `experiments/gate_a_s37.json` only. The legacy
  pre-S37 rates (0.50 / 0.60 / 0.838 / 0.850) are not displayed.
- Give-up scenes are shown as-is (`RESIDUAL` / `START-STATE` / emergency
  hold); they are not hidden. Scene 0 is the known P-23 maneuver-boundary
  class.
- Per-scene correction latency shown in the panel is measured locally by
  `build_cache.py`, not copied from the frozen artifacts.
- L2 after shielding can exceed L2 before: the shield trades tracking for
  legality. The panel adds the raw-to-corrected displacement and the repair
  type (path repair vs stop/hold) so the trade is visible.
- Scenes whose safe repair is a stop are labeled as such; scene 6 is the
  default because it shows a moving lateral repair.

## Files

| File | Purpose |
|---|---|
| `build_cache.py` | Precompute per-scene check/correction results (Clingo once) |
| `build_ml_assets.py` | Camera sheet, plan plot, coverage data for the pipeline page |
| `server.py` | Flask server: replay cache + live `/api/playground` |
| `render_video.py` | Split-screen opening video from frozen S3 runs |
| `render_walkthrough.py` | Backup dashboard walkthrough (headless Chrome) |
| `static/index.html` | Landing page (served at `/`) |
| `static/landing.css` | Landing theme |
| `static/dashboard.html` | Replay dashboard layout |
| `static/app.js` | Canvas renderer, replay/playground controls, tooltips |
| `static/style.css` | Dark presentation theme |
| `static/pipeline.html` | Pipeline & coverage page (P3) |
| `static/pipeline.css` | Pipeline page theme |
| `static/pipeline.js` | Coverage heatmap / repair panel renderer |
| `static/slides.html` | 7-slide deck (P5) |
| `assets/slides.pdf` | 7-page print fallback of the deck |
| `static/ml_data.js` | Generated coverage/repair data |
| `static/cache.js` | Generated file:// fallback (`window.__DEMO_CACHE__`) |
| `cache/scenes.json` | Generated cache (safe to delete and rebuild) |
| `assets/opening_s3.mp4` | Opening video (also `.gif` + poster) |
| `assets/dashboard_walkthrough.mp4` | Backup walkthrough (also `.gif`) |
| `assets/cameras_scene6.png` | Real 6-camera input sheet |
| `assets/plan_scene6.png` | Raw plan vs ASP repair plot |
| `assets/walk_states/*.png` | Captured walkthrough frames (QA/review) |
| `PRESENTATION_RUNBOOK.md` | Pre-flight, run of show, fallbacks, P9 checklist |
