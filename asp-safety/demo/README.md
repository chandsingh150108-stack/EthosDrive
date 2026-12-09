# Demo — ASP Safety Shield Dashboard, Baselines, and Videos

CPU-only presentation dashboard for the course project. It replays the S37
frame-corrected warm nuScenes-mini contexts plus five official CommonRoad
scenarios, and shows the neural planner's raw trajectory against the 67-rule
ASP findings, the ASP repairs, and the STL, SMT and MICP baselines.

No GPU, CARLA, network, or dataset is needed at presentation time.

## Build the cache (once)

From `asp-safety/`:

```powershell
python demo/build_cache.py
```

This runs the real `TrajectoryChecker` (with `interstep_check=True`) and the
heuristic, QP, STL, SMT and MICP repairs over
`experiments/warm_contexts_s34_frame_s37.json`, then writes
`demo/cache/scenes.json`. Re-run it only if the source dump or the rules
change. Options:

```powershell
python demo/build_cache.py --scenes 2,3,6 --engines heuristic,qp
python demo/build_cache.py --dump experiments/warm_contexts_s34.json --out demo/cache/scenes.json
```

## Add the CommonRoad routes

From `asp-safety/`:

```powershell
python demo/build_commonroad_cache.py
```

The main demo venv has no `commonroad` package, so this calls
`C:\envs\cr-route\Scripts\python.exe` to load the five official scenarios from
`C:\data\commonroad_s38`, then runs the same checker and repair engines and
appends the results to `cache/scenes.json`. Scenes are labeled by maneuver:
lane change, junction merge, straight-through junction, roundabout left, and
right turn. Override `--python`, `--dir` or `--limit` if those paths differ. Ground truth equals the prediction on
CommonRoad, so the dashboard omits L2 and shows rule residuals instead.

## Build the S38 baselines cache

From `asp-safety/`:

```powershell
python demo/build_s38_cache.py
```

This reads the frozen S38 artifacts in `experiments/` and writes
`demo/cache/s38.json` plus `demo/static/baselines_data.js`. It runs no planner
and no checker, so it is safe to rebuild at presentation time. Re-run it only
when the S38 artifacts change. The page is `baselines.html`; when opened from
`file://` it reads `baselines_data.js`, and when served it also has
`/api/baselines`.

The page shows the 45-run frozen CARLA proxy (seeds 1-3) and explicitly marks
the 75-run matrix as not executed. Do not describe the 75-run matrix as a
result.

## Run the site

The landing page is `demo/static/index.html` (served at `/`). It links to the
replay dashboard (`dashboard.html`), the pipeline page, and the S38 baselines
page (`baselines.html`).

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
`demo/static/dashboard.html?scene=6&method=all&t=2`.

## Route comparison

The dashboard has one **Route** selector: raw plan, ASP heuristic, ASP QP,
STL, SMT (Z3), MICP, and **All methods**. A single repair draws its trajectory
plus the raw reference, the residual rings and its own verdict; **All methods**
overlays every route with a legend and a per-method table. The scene list is
grouped into the ten nuScenes contexts and the five CommonRoad scenarios, and
its status chips follow the selected method.

Deep link for rehearsal or QA:

```text
http://127.0.0.1:5000/dashboard.html?scene=6&method=all
```

The replay cache ships as `cache.js`, so no local server is needed at
presentation time.

## Pipeline page (P3)

Build the ML assets (needs the `asp-safety` env for nuscenes-devkit +
matplotlib):

```powershell
& "$env:USERPROFILE\anaconda3\envs\asp-safety\python.exe" demo/build_ml_assets.py
```

This writes:

- `assets/cameras_scene6.png` — real nuScenes-mini 6-camera input.
- `assets/plan_scene6.png` — raw plan vs ASP repair on the map.
- `static/ml_data.js` — scene-6 audit data for the repair panel.

Open `pipeline.html` from the server (`/pipeline.html`) or directly from
`demo/static/pipeline.html`.

## Runbook (P6/P7)

- `demo/PRESENTATION_RUNBOOK.md` — pre-flight, 8-minute run of show, exact
  dashboard actions, fallbacks, risks, numbers cheat sheet, and the
  P9 acceptance checklist.

## Opening video and backup walkthrough

CPU-only, generated from frozen artifacts:

```powershell
python demo/render_video.py        # split-screen S3 cut-in: off collides, shield survives
python demo/render_walkthrough.py  # dashboard states: replay, layers, QP, give-up, all methods
```

Outputs under `demo/assets/`:

- `opening_s3.mp4` / `.gif` — the 12 s opening video (frozen S3 runs).
- `opening_s3_poster.png` — collision-moment poster frame.
- `dashboard_walkthrough.mp4` / `.gif` — the backup walkthrough.

`render_walkthrough.py` starts its own local server and uses headless Chrome;
it needs Chrome but no GPU or CARLA.

## What is shown

- Scene list grouped by nuScenes and CommonRoad, with a status chip:
  `FIXED`, `SAFE`, `RESIDUAL`, `START-STATE`.
- Canvas: lanes, intersections, crosswalks, sidewalks, tracked agents,
  ground truth (dashed), raw reference (red dashed), the selected routes,
  violation rings (hover for the rule name), and the ego marker at the
  selected timestep.
- Controls: one route selector (raw / ASP heuristic / ASP QP / STL / SMT /
  MICP / all), continuous timestep slider (0.05 s step), smooth play/pause,
  click-the-path scrubbing, and layer toggles for ground truth, agents and map.
- Verdict panel: initial vs residual findings, applied correction groups (or
  solver status for baselines), correction displacement, repair type, and gate
  result.
- All-methods view: overlay legend plus a per-method safe/fixed/residual table
  with latency.

## Honesty notes

- The dashboard omits L2; the verdict focuses on findings, residual violations,
  correction displacement, and repair type.
- Give-up scenes are shown as-is (`RESIDUAL` / `START-STATE` / emergency
  hold); they are not hidden. Scene 0 is the known P-23 maneuver-boundary
  class.
- Per-scene correction latency shown in the panel is measured locally by
  `build_cache.py`, not copied from the frozen artifacts.
- Scenes whose safe repair is a stop are labeled as such; scene 6 is the
  default because it shows a moving lateral repair.

## Files

| File | Purpose |
|---|---|
| `build_cache.py` | Precompute per-scene check + ASP/STL/SMT/MICP results |
| `build_commonroad_cache.py` | Append the five CommonRoad scenarios to the replay cache |
| `_dump_commonroad.py` | CommonRoad loader run inside the compatible venv |
| `build_ml_assets.py` | Camera sheet, plan plot, scene-audit data for the pipeline page |
| `server.py` | Flask server: replay cache, S38 cache, legacy playground endpoint |
| `render_video.py` | Split-screen opening video from frozen S3 runs |
| `render_walkthrough.py` | Backup dashboard walkthrough (headless Chrome) |
| `static/index.html` | Landing page (served at `/`) |
| `static/landing.css` | Landing theme |
| `static/dashboard.html` | Replay dashboard layout |
| `static/app.js` | Canvas renderer, route comparison, tooltips |
| `static/style.css` | Dark presentation theme |
| `static/pipeline.html` | Pipeline page (P3) |
| `static/pipeline.css` | Pipeline page theme |
| `static/pipeline.js` | Repair panel renderer |
| `static/ml_data.js` | Generated scene-audit data |
| `static/cache.js` | Generated file:// fallback (`window.__DEMO_CACHE__`) |
| `cache/scenes.json` | Generated cache (safe to delete and rebuild) |
| `assets/opening_s3.mp4` | Opening video (also `.gif` + poster) |
| `assets/dashboard_walkthrough.mp4` | Backup walkthrough (also `.gif`) |
| `assets/cameras_scene6.png` | Real 6-camera input sheet |
| `assets/plan_scene6.png` | Raw plan vs ASP repair plot |
| `assets/walk_states/*.png` | Captured walkthrough frames (QA/review) |
| `PRESENTATION_RUNBOOK.md` | Pre-flight, run of show, fallbacks, P9 checklist |
