const RULE_LABELS = {
  collision_avoidance: "Collision (5 m bubble)",
  lane_keeping: "Lane keeping",
  uncontrolled_priority: "Uncontrolled-intersection priority",
  cut_in: "Cut-in hazard",
  longitudinal_clearance: "Longitudinal clearance",
  lateral_clearance: "Lateral clearance",
  unsafe_lane_change_gap: "Unsafe lane-change gap",
  illegal_lane_change: "Illegal lane change",
  wrong_way: "Wrong-way heading",
  sidewalk_encroachment: "Sidewalk encroachment",
  bike_lane_encroachment: "Bike-lane encroachment",
  red_light: "Red light",
  crosswalk_yield: "Crosswalk yield",
  emergency_yield: "Emergency-vehicle yield",
  following_time: "Following time gap",
  following_min_gap: "Following minimum gap",
  excess_accel: "Excess acceleration",
  excess_decel: "Excess deceleration",
  discontinuous_path: "Discontinuous path",
  lane_departure: "Lane departure warning",
  emergency_hold_uncorrectable: "Emergency hold (uncorrectable)",
};

const state = {
  cache: null,
  scene: null,
  sceneIdx: null,
  mode: "replay",
  engine: "heuristic",
  t: 3,
  playing: false,
  playTimer: null,
  playPoints: [],
  playResult: null,
  playBusy: false,
  playError: "",
  playToken: 0,
  dragIndex: null,
  show: { raw: true, shielded: true, gt: true, agents: true, map: true },
  transform: null,
  markers: [],
  hover: null,
};

const canvas = document.getElementById("scene");
const ctx = canvas.getContext("2d");

function prettyRule(rule) {
  return RULE_LABELS[rule] || rule;
}

function uniqueRuleNames(violations) {
  const names = [];
  for (const v of violations || []) {
    const rule = typeof v === "string" ? v : v.rule;
    if (rule && !names.includes(rule)) names.push(rule);
  }
  return names;
}

function gateRow(scene, engine) {
  const gate = (scene && scene.gate) || {};
  return (engine === "qp" ? gate.frame_qp : gate.frame_heuristic) || null;
}

function sceneStatus(scene) {
  const row = gateRow(scene, "heuristic") || {};
  if (row.newly_fixed) return { label: "FIXED", cls: "fixed" };
  if (scene.initial_safe) return { label: "SAFE", cls: "safe" };
  if (row.start_state_uncorrectable) return { label: "START-STATE", cls: "start" };
  if (String(row.error || "").includes("early gate")) {
    return { label: "GATED", cls: "gated" };
  }
  return { label: "RESIDUAL", cls: "residual" };
}

function engineFor(scene, engine) {
  return (scene && scene.engines && scene.engines[engine]) || null;
}

function pathLength(points) {
  let total = 0;
  for (let i = 1; i < (points || []).length; i++) {
    total += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]);
  }
  return total;
}

function meanDisplacement(a, b) {
  const n = Math.min((a || []).length, (b || []).length);
  if (!n) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) total += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]);
  return total / n;
}

function pickDefaultScene(scenes) {
  const fixed = scenes.filter((s) => gateRow(s, "heuristic")?.newly_fixed);
  const moving = fixed.filter((s) => {
    const engine = s.engines && s.engines.heuristic;
    return engine && pathLength(engine.trajectory) > 5;
  });
  const pool = moving.length ? moving : fixed;
  if (pool.length) {
    return pool.reduce((best, s) => {
      const delta = meanDisplacement(s.pred, s.engines.heuristic?.trajectory || s.pred);
      const bestDelta = meanDisplacement(best.pred, best.engines.heuristic?.trajectory || best.pred);
      return delta > bestDelta ? s : best;
    }).idx;
  }
  return scenes[0]?.idx;
}

async function init() {
  let data;
  try {
    const response = await fetch("/api/cache", { cache: "no-store" });
    data = await response.json();
  } catch (error) {
    data = window.__DEMO_CACHE__ || null;
    if (!data) {
      document.getElementById("scene-title").textContent =
        "Cache fetch failed: " + error.message;
      return;
    }
  }
  if (data.error) {
    data = window.__DEMO_CACHE__ || null;
  }
  if (!data || !data.scenes) {
    document.getElementById("scene-title").textContent =
      "Cache missing — run `python demo/build_cache.py` first.";
    return;
  }
  state.cache = data;
  renderBaseline();
  renderSceneList();
  bindControls();
  const params = new URLSearchParams(window.location.search);
  const prefEngine = params.get("engine");
  if (prefEngine === "qp" || prefEngine === "heuristic") {
    state.engine = prefEngine;
    for (const button of document.querySelectorAll("#engine-seg button")) {
      button.classList.toggle("active", button.dataset.engine === prefEngine);
    }
  }
  const prefView = params.get("view");
  if (prefView === "raw" || prefView === "shielded") {
    state.show.raw = prefView === "raw";
    state.show.shielded = prefView === "shielded";
    document.getElementById("show-raw").checked = state.show.raw;
    document.getElementById("show-shielded").checked = state.show.shielded;
  }
  const requested = params.get("scene");
  const preferred =
    requested !== null ? Number(requested) : pickDefaultScene(data.scenes);
  selectScene(preferred);
  const requestedT = params.get("t");
  if (requestedT !== null && state.scene) {
    state.t = Math.min(
      state.scene.pred.length - 1,
      Math.max(0, Number(requestedT))
    );
    document.getElementById("timestep").value = String(state.t);
    document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
    draw();
  }
  if (params.get("mode") === "playground") {
    setMode("playground");
    const rawPoints = params.get("points");
    if (rawPoints) {
      const nums = rawPoints.split(",").map(Number);
      if (nums.length >= 6 && nums.length % 2 === 0 && nums.every(Number.isFinite)) {
        state.playPoints = [];
        for (let i = 0; i < nums.length && state.playPoints.length < 5; i += 2) {
          state.playPoints.push([nums[i], nums[i + 1]]);
        }
        updatePlaygroundStatus();
        updatePanel();
        draw();
        if (state.playPoints.length >= 3) runPlayground();
      }
    }
  }
  const resize = () => {
    resizeCanvas();
    draw();
  };
  new ResizeObserver(resize).observe(document.querySelector(".canvas-wrap"));
  window.addEventListener("resize", resize);
  resizeCanvas();
  draw();
}

function renderBaseline() {
  const meta = state.cache.meta || {};
  const b = meta.baseline || {};
  const ci = b.l2_frame_ci95 ? ` [${b.l2_frame_ci95.join(", ")}]` : "";
  const el = document.getElementById("baseline");
  el.innerHTML =
    `<b>${b.label || "S37 Gate A"}</b><br>` +
    `frame L2 <b>${b.l2_frame_m ?? "?"} m</b>${ci} · raw ${b.l2_raw_m ?? "?"} m<br>` +
    `newly fixed <b>${b.newly_fixed ?? "?"}</b> · anchor-valid ${b.anchor_valid ?? "?"}<br>` +
    `heuristic = QP · ${b.start_state_uncorrectable ?? "?"} start-state uncorrectable`;
  const footer = document.getElementById("footer-source");
  footer.textContent = `source: ${meta.source || "?"} · generated ${meta.generated_at || "?"}`;
}

function renderSceneList() {
  const list = document.getElementById("scene-list");
  list.textContent = "";
  for (const scene of state.cache.scenes) {
    const status = sceneStatus(scene);
    const button = document.createElement("button");
    button.className = "scene-btn";
    button.dataset.idx = String(scene.idx);
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = `S${scene.idx}`;
    const chip = document.createElement("span");
    chip.className = `chip ${status.cls}`;
    chip.textContent = status.label;
    button.append(name, chip);
    button.addEventListener("click", () => selectScene(scene.idx));
    list.appendChild(button);
  }
}

function selectScene(idx) {
  stopPlay();
  state.scene = state.cache.scenes.find((s) => s.idx === idx) || null;
  state.sceneIdx = idx;
  if (!state.scene) return;
  const maxT = Math.max(0, state.scene.pred.length - 1);
  state.t = Math.min(state.t, maxT);
  for (const button of document.querySelectorAll(".scene-btn")) {
    button.classList.toggle("active", Number(button.dataset.idx) === idx);
  }
  const slider = document.getElementById("timestep");
  slider.max = String(maxT);
  slider.value = String(state.t);
  document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
  if (state.mode === "playground") resetPlayground(false);
  updatePanel();
  draw();
}

function bindControls() {
  for (const button of document.querySelectorAll("#mode-seg button")) {
    button.addEventListener("click", () => setMode(button.dataset.mode));
  }
  document.getElementById("play-clear").addEventListener("click", () => {
    resetPlayground();
  });
  document.getElementById("play-undo").addEventListener("click", undoPlayground);
  document.getElementById("compare").addEventListener("click", toggleCompare);
  for (const button of document.querySelectorAll("#engine-seg button")) {
    button.addEventListener("click", () => {
      state.engine = button.dataset.engine;
      for (const other of document.querySelectorAll("#engine-seg button")) {
        other.classList.toggle("active", other === button);
      }
      updatePanel();
      draw();
    });
  }
  const slider = document.getElementById("timestep");
  slider.addEventListener("input", () => {
    if (state.mode !== "replay") return;
    state.t = Number(slider.value);
    document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
    draw();
  });
  document.getElementById("play").addEventListener("click", togglePlay);
  for (const key of ["raw", "shielded", "gt", "agents", "map"]) {
    const box = document.getElementById(`show-${key}`);
    box.checked = state.show[key];
    box.addEventListener("change", () => {
      state.show[key] = box.checked;
      updatePanel();
      draw();
    });
  }
  canvas.addEventListener("mousemove", onHover);
  canvas.addEventListener("mouseleave", hideTooltip);
  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);
  window.addEventListener("keydown", (event) => {
    if (state.mode !== "replay") return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const maxT = state.scene ? state.scene.pred.length - 1 : 3;
      const delta = event.key === "ArrowRight" ? 0.25 : -0.25;
      state.t = Math.min(maxT, Math.max(0, state.t + delta));
      slider.value = state.t.toFixed(2);
      document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
      draw();
    } else if (event.key === " ") {
      event.preventDefault();
      togglePlay();
    }
  });
}

function stopPlay() {
  if (!state.playing) return;
  clearInterval(state.playTimer);
  state.playing = false;
  const button = document.getElementById("play");
  if (button) button.textContent = "Play";
}

function togglePlay() {
  if (state.mode !== "replay") return;
  const button = document.getElementById("play");
  if (state.playing) {
    stopPlay();
    return;
  }
  const maxT = state.scene ? state.scene.pred.length - 1 : 3;
  state.playing = true;
  button.textContent = "Pause";
  state.playTimer = setInterval(() => {
    state.t += 0.05;
    if (state.t > maxT) state.t = 0;
    document.getElementById("timestep").value = state.t.toFixed(2);
    document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
    draw();
  }, 50);
}

function toggleCompare() {
  if (state.show.raw && state.show.shielded) {
    state.show.shielded = false;
  } else if (state.show.raw) {
    state.show.raw = false;
    state.show.shielded = true;
  } else {
    state.show.raw = true;
    state.show.shielded = true;
  }
  document.getElementById("show-raw").checked = state.show.raw;
  document.getElementById("show-shielded").checked = state.show.shielded;
  updatePanel();
  draw();
}

function undoPlayground() {
  if (state.playBusy || !state.playPoints.length) return;
  state.playPoints.pop();
  state.playResult = null;
  updatePlaygroundStatus();
  if (state.playPoints.length >= 3) {
    runPlayground();
  } else {
    updatePanel();
    draw();
  }
}

function setMode(mode) {
  if (mode !== "replay" && mode !== "playground") return;
  if (mode !== "replay") stopPlay();
  state.mode = mode;
  for (const button of document.querySelectorAll("#mode-seg button")) {
    button.classList.toggle("active", button.dataset.mode === mode);
  }
  document
    .getElementById("replay-controls")
    .classList.toggle("hidden", mode !== "replay");
  document
    .getElementById("playground-controls")
    .classList.toggle("hidden", mode !== "playground");
  const legend = document.querySelector(".legend");
  if (legend) {
    legend.innerHTML =
      mode === "playground"
        ? '<span><i style="background:#5aa9ff"></i>Drawn path</span>' +
          '<span><i style="background:#3ddc97"></i>ASP repair</span>' +
          '<span><i style="background:#ff5c5c"></i>Violation</span>' +
          '<span><i style="background:#ffb454"></i>Residual</span>'
        : '<span><i style="background:#ff5c5c"></i>Raw plan</span>' +
          '<span><i style="background:#3ddc97"></i>Shielded</span>' +
          '<span><i style="background:#8b95a7"></i>Ground truth</span>' +
          '<span><i style="background:#ffb454"></i>Residual</span>';
  }
  if (mode === "playground") resetPlayground(false);
  else hideTooltip();
  updatePanel();
  draw();
}

function resetPlayground(rerender = true) {
  state.playToken += 1;
  state.playPoints = [];
  state.playResult = null;
  state.playBusy = false;
  state.playError = "";
  state.dragIndex = null;
  updatePlaygroundStatus();
  if (rerender) {
    updatePanel();
    draw();
  }
}

function updatePlaygroundStatus() {
  const count = state.playPoints.length;
  document.getElementById("play-count").textContent = `${count} / 5 points`;
  const status = document.getElementById("play-status");
  if (state.playError) status.textContent = state.playError;
  else if (state.playBusy) status.textContent = "Checking with ASP\u2026";
  else if (count < 3) {
    status.textContent = `Click ${3 - count} more (minimum 3 to check).`;
  } else if (state.dragIndex !== null) {
    status.textContent = "Release to re-check.";
  } else {
    status.textContent = "Checked; drag a point or add more.";
  }
}

function samplePath(points, t) {
  if (!points || !points.length) return [0, 0];
  const clamped = Math.max(0, Math.min(points.length - 1, t));
  const index = Math.floor(clamped);
  const frac = clamped - index;
  if (index >= points.length - 1) return points[points.length - 1];
  return [
    points[index][0] + (points[index + 1][0] - points[index][0]) * frac,
    points[index][1] + (points[index + 1][1] - points[index][1]) * frac,
  ];
}

function nearestHandle(sx, sy) {
  if (!state.transform) return null;
  let best = null;
  let bestDist = 14;
  state.playPoints.forEach((point, index) => {
    const x = state.transform.mapX(point[0]);
    const y = state.transform.mapY(point[1]);
    const dist = Math.hypot(x - sx, y - sy);
    if (dist < bestDist) {
      best = index;
      bestDist = dist;
    }
  });
  return best;
}

function onPointerDown(event) {
  if (!state.scene || !state.transform) return;
  const rect = canvas.getBoundingClientRect();
  const sx = event.clientX - rect.left;
  const sy = event.clientY - rect.top;
  if (state.mode === "replay") {
    scrubToClick(sx, sy);
    return;
  }
  if (state.mode !== "playground" || state.playBusy) return;
  const hit = nearestHandle(sx, sy);
  if (hit !== null) {
    state.dragIndex = hit;
  } else if (state.playPoints.length < 5) {
    const [wx, wy] = state.transform.unmap(sx, sy);
    state.playPoints.push([wx, wy]);
    state.dragIndex = state.playPoints.length - 1;
    state.playResult = null;
    hideTooltip();
    updatePlaygroundStatus();
    updatePanel();
  }
  if (state.dragIndex !== null) {
    event.preventDefault();
    if (canvas.setPointerCapture) {
      try {
        canvas.setPointerCapture(event.pointerId);
      } catch (error) {
        /* pointer capture is best-effort */
      }
    }
    draw();
  }
}

function onPointerMove(event) {
  if (state.mode !== "playground" || state.dragIndex === null) return;
  const rect = canvas.getBoundingClientRect();
  const sx = event.clientX - rect.left;
  const sy = event.clientY - rect.top;
  if (!state.transform) return;
  const [wx, wy] = state.transform.unmap(sx, sy);
  state.playPoints[state.dragIndex] = [wx, wy];
  state.playResult = null;
  updatePlaygroundStatus();
  draw();
}

function onPointerUp(event) {
  if (state.dragIndex === null) return;
  state.dragIndex = null;
  if (canvas.releasePointerCapture) {
    try {
      canvas.releasePointerCapture(event.pointerId);
    } catch (error) {
      /* ignore */
    }
  }
  updatePlaygroundStatus();
  if (state.playPoints.length >= 3) {
    runPlayground();
  } else {
    updatePanel();
    draw();
  }
}

function scrubToClick(sx, sy) {
  if (!state.scene || !state.transform) return;
  const engine = engineFor(state.scene, state.engine);
  const path =
    state.show.shielded && engine ? engine.trajectory : state.scene.pred;
  if (!path || path.length < 2) return;
  const tf = state.transform;
  let best = null;
  for (let i = 0; i < path.length - 1; i++) {
    const ax = tf.mapX(path[i][0]);
    const ay = tf.mapY(path[i][1]);
    const bx = tf.mapX(path[i + 1][0]);
    const by = tf.mapY(path[i + 1][1]);
    const vx = bx - ax;
    const vy = by - ay;
    const len2 = vx * vx + vy * vy;
    let u = len2 ? ((sx - ax) * vx + (sy - ay) * vy) / len2 : 0;
    u = Math.max(0, Math.min(1, u));
    const px = ax + u * vx;
    const py = ay + u * vy;
    const dist = Math.hypot(sx - px, sy - py);
    if (!best || dist < best.dist) best = { dist, t: i + u };
  }
  if (best && best.dist < 48) {
    state.t = Math.max(0, Math.min(path.length - 1, best.t));
    document.getElementById("timestep").value = state.t.toFixed(2);
    document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
    draw();
  }
}

async function runPlayground() {
  if (!state.scene || state.playPoints.length < 3) return;
  const token = ++state.playToken;
  state.playBusy = true;
  state.playError = "";
  updatePlaygroundStatus();
  updatePanel();
  draw();
  try {
    const response = await fetch("/api/playground", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scene_idx: state.scene.idx,
        waypoints: state.playPoints,
      }),
    });
    const data = await response.json();
    if (!response.ok || data.error) {
      throw new Error(data.error || `HTTP ${response.status}`);
    }
    if (token === state.playToken) state.playResult = data;
  } catch (error) {
    if (token === state.playToken) {
      state.playError =
        "Playground needs the local server: run `python demo/server.py` (" +
        error.message +
        ")";
    }
  } finally {
    if (token === state.playToken) {
      state.playBusy = false;
      updatePlaygroundStatus();
      updatePanel();
      draw();
    }
  }
}

function updatePanel() {
  const scene = state.scene;
  if (!scene) return;
  if (state.mode === "playground") {
    updatePlaygroundPanel();
    return;
  }
  const engine = engineFor(scene, state.engine);
  const status = sceneStatus(scene);
  const title = document.getElementById("scene-title");
  title.innerHTML = `Scene ${scene.idx} <span>· frame-corrected warm context · ${status.label}</span>`;

  const verdict = document.getElementById("verdict");
  verdict.textContent = "";
  const banner = document.createElement("div");
  const postSafe = engine ? engine.is_safe : scene.initial_safe;
  const held = engine && engine.held;
  let bannerText = "SAFE AFTER SHIELDING";
  let bannerCls = "ok";
  if (held) {
    bannerText = "EMERGENCY HOLD (uncorrectable)";
    bannerCls = "bad";
  } else if (!postSafe) {
    bannerText = "RESIDUAL VIOLATIONS REMAIN";
    bannerCls = "bad";
  } else if (scene.initial_safe) {
    bannerText = "ALREADY SAFE (no correction needed)";
    bannerCls = "ok";
  }
  banner.className = `safe-banner ${bannerCls}`;
  const bannerLeft = document.createElement("span");
  bannerLeft.textContent = bannerText;
  const bannerRight = document.createElement("span");
  bannerRight.textContent = postSafe ? "SAFE" : "UNSAFE";
  banner.append(bannerLeft, bannerRight);
  verdict.appendChild(banner);

  addKV(verdict, "Initial plan", scene.initial_safe ? "safe" : "unsafe");
  addKV(verdict, "Engine", state.engine === "qp" ? "CorrectorQP" : "heuristic");
  addKV(verdict, "Residual findings", String(engine ? engine.residual.length : "—"));
  addKV(
    verdict,
    "Applied / latency",
    engine ? `${engine.applied_n} · ${engine.elapsed_ms} ms` : "—"
  );
  addKV(verdict, "L2 to GT (before)", `${scene.l2_before} m`);
  addKV(verdict, "L2 to GT (after)", engine ? `${engine.l2_after} m` : "—");
  const delta = engine ? meanDisplacement(scene.pred, engine.trajectory) : 0;
  addKV(verdict, "Correction displacement", engine ? `${delta.toFixed(2)} m` : "—");
  addKV(
    verdict,
    "Repair type",
    engine ? (pathLength(engine.trajectory) < 0.5 ? "stop / hold" : "path repair") : "—"
  );
  const gate = gateRow(scene, state.engine) || {};
  addKV(verdict, "Gate result", gate.newly_fixed ? "newly fixed" : gate.error ? "give-up" : "—");
  const trackingNote = document.createElement("div");
  trackingNote.className = "note";
  trackingNote.textContent =
    "L2 is tracking error to the logged GT; a safe repair may trade tracking for legality.";
  verdict.appendChild(trackingNote);
  if (!state.show.shielded || !state.show.raw) {
    const viewNote = document.createElement("div");
    viewNote.className = "note";
    viewNote.textContent = !state.show.shielded
      ? "Layer view: raw plan only (shield overlay hidden)."
      : "Layer view: shield overlay only (raw plan hidden).";
    verdict.appendChild(viewNote);
  }

  const initial = uniqueRuleNames(scene.initial_violations);
  const residual = uniqueRuleNames(engine ? engine.residual : []);
  verdict.appendChild(ruleBlock("Initial findings", initial, "rule"));
  verdict.appendChild(ruleBlock("Residual findings", residual, "rule residual"));
  if (gate.error) {
    const note = document.createElement("div");
    note.className = "note err";
    note.textContent = `Gate/notes: ${gate.error}`;
    verdict.appendChild(note);
  }

  renderCorrections(
    engine ? engine.applied : {},
    engine ? engine.correction_types : {}
  );
}

function updatePlaygroundPanel() {
  const scene = state.scene;
  if (!scene) return;
  const title = document.getElementById("scene-title");
  title.innerHTML = `Playground · Scene ${scene.idx} <span>· live ASP check</span>`;

  const verdict = document.getElementById("verdict");
  verdict.textContent = "";
  const result = state.playResult;
  const banner = document.createElement("div");
  let text = "DRAW A TRAJECTORY";
  let cls = "ok";
  let right = "—";
  if (state.playBusy) {
    text = "CHECKING WITH ASP\u2026";
    cls = "ok";
    right = "\u2026";
  } else if (state.playError) {
    text = "PLAYGROUND ERROR";
    cls = "bad";
    right = "!";
  } else if (result) {
    if (result.held) {
      text = "EMERGENCY HOLD (uncorrectable)";
      cls = "bad";
    } else if (!result.post_safe) {
      text = "RESIDUAL VIOLATIONS REMAIN";
      cls = "bad";
    } else if (result.initial_safe) {
      text = "ALREADY SAFE";
      cls = "ok";
    } else {
      text = "FIXED BY THE SHIELD";
      cls = "ok";
    }
    right = result.post_safe ? "SAFE" : "UNSAFE";
  }
  banner.className = `safe-banner ${cls}`;
  const left = document.createElement("span");
  left.textContent = text;
  const rightEl = document.createElement("span");
  rightEl.textContent = right;
  banner.append(left, rightEl);
  verdict.appendChild(banner);

  addKV(verdict, "Waypoints", `${state.playPoints.length} / 5`);
  if (result) {
    addKV(verdict, "Initial plan", result.initial_safe ? "safe" : "unsafe");
    addKV(verdict, "Residual findings", String(result.residual.length));
    addKV(
      verdict,
      "Applied / latency",
      `${result.applied_n} \u00b7 ${result.elapsed_ms} ms`
    );
    addKV(
      verdict,
      "Checker / corrector",
      `${result.checker_ms} / ${result.corrector_ms} ms`
    );
    const delta = meanDisplacement(result.input, result.corrected);
    addKV(verdict, "Correction displacement", `${delta.toFixed(2)} m`);
    verdict.appendChild(
      ruleBlock("Initial findings", uniqueRuleNames(result.violations), "rule")
    );
    verdict.appendChild(
      ruleBlock("Residual findings", uniqueRuleNames(result.residual), "rule residual")
    );
    if (result.error) {
      const note = document.createElement("div");
      note.className = "note err";
      note.textContent = `Notes: ${result.error}`;
      verdict.appendChild(note);
    }
    renderCorrections(result.applied, result.correction_types);
  } else {
    const note = document.createElement("div");
    note.className = "note";
    note.textContent = state.playError
      ? state.playError
      : "Add at least 3 waypoints (up to 5); drag any point to update the live check.";
    verdict.appendChild(note);
    renderCorrections({}, {});
  }
}

function renderCorrections(counts, types) {
  const corr = document.getElementById("corrections");
  corr.textContent = "";
  const entries = Object.entries(counts || {});
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "note";
    empty.textContent = "No correction groups applied.";
    corr.appendChild(empty);
  } else {
    for (const [rule, count] of entries) {
      const row = document.createElement("div");
      row.className = "corr-row";
      const name = document.createElement("span");
      name.textContent = prettyRule(rule);
      const value = document.createElement("b");
      value.textContent = `\u00d7${count}`;
      row.append(name, value);
      corr.appendChild(row);
    }
  }
  const typeEntries = Object.entries(types || {});
  if (typeEntries.length) {
    const note = document.createElement("div");
    note.className = "note";
    note.textContent =
      "strategies: " +
      typeEntries.map(([name, count]) => `${name}\u00d7${count}`).join(", ");
    corr.appendChild(note);
  }
}

function addKV(parent, key, value) {
  const row = document.createElement("div");
  row.className = "kv";
  const k = document.createElement("span");
  k.className = "k";
  k.textContent = key;
  const v = document.createElement("span");
  v.className = "v";
  v.textContent = value;
  row.append(k, v);
  parent.appendChild(row);
}

function ruleBlock(label, rules, cls) {
  const wrap = document.createElement("div");
  const header = document.createElement("div");
  header.className = "note";
  header.textContent = label;
  wrap.appendChild(header);
  const list = document.createElement("div");
  list.className = "rule-list";
  if (!rules.length) {
    const empty = document.createElement("span");
    empty.className = "rule empty";
    empty.textContent = "none";
    list.appendChild(empty);
  } else {
    for (const rule of rules) {
      const chip = document.createElement("span");
      chip.className = cls;
      chip.textContent = prettyRule(rule);
      list.appendChild(chip);
    }
  }
  wrap.appendChild(list);
  return wrap;
}

function resizeCanvas() {
  const wrap = document.querySelector(".canvas-wrap");
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(320, wrap.clientWidth);
  const height = Math.max(240, wrap.clientHeight);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  canvas.style.width = width + "px";
  canvas.style.height = height + "px";
}

function cssSize() {
  const dpr = window.devicePixelRatio || 1;
  return { w: canvas.width / dpr, h: canvas.height / dpr, dpr };
}

function computeTransform(scene, w, h) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  const add = (x, y) => {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    minX = Math.min(minX, x);
    maxX = Math.max(maxX, x);
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  };
  const horizon = (scene.pred || []).length || (scene.gt || []).length;
  for (const p of (scene.gt || []).slice(0, horizon)) add(p[0], p[1]);
  for (const p of scene.pred || []) add(p[0], p[1]);
  for (const engine of Object.values(scene.engines || {})) {
    for (const p of engine.trajectory || []) add(p[0], p[1]);
  }
  const origin = (scene.pred && scene.pred[0]) || (scene.gt && scene.gt[0]) || [0, 0];
  for (const agent of scene.agents || []) {
    for (const p of agent) {
      if (Math.hypot(p[0] - origin[0], p[1] - origin[1]) <= 20) add(p[0], p[1]);
    }
  }
  if (!Number.isFinite(minX)) {
    minX = -10;
    maxX = 30;
    minY = -10;
    maxY = 10;
  }
  const padPx = 44;
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1, maxY - minY);
  const margin = 6 + 0.25 * Math.max(spanX, spanY);
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  const halfX = Math.max(11, spanX / 2 + margin);
  const halfY = Math.max(11, spanY / 2 + margin);
  const scale = Math.min((w - padPx * 2) / (2 * halfX), (h - padPx * 2) / (2 * halfY));
  const cx = w / 2;
  const cy = h / 2;
  return {
    scale,
    mapX: (x) => cx + (x - midX) * scale,
    mapY: (y) => cy - (y - midY) * scale,
    unmap: (sx, sy) => [
      (sx - cx) / scale + midX,
      -(sy - cy) / scale + midY,
    ],
  };
}

function draw() {
  const scene = state.scene;
  if (!scene) return;
  const { w, h, dpr } = cssSize();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const tf = computeTransform(scene, w, h);
  state.transform = tf;
  state.markers = [];

  if (state.mode === "playground") {
    if (state.show.map) drawMap(scene, tf);
    if (state.show.agents) drawAgents(scene, tf);
    drawPlayground(scene, tf);
    updateHud(tf, null);
    return;
  }

  if (state.show.map) drawMap(scene, tf);
  if (state.show.agents) drawAgents(scene, tf);
  if (state.show.gt) {
    const horizon = scene.pred.length || scene.gt.length;
    drawPath(scene.gt.slice(0, horizon), tf, {
      color: "rgba(139,149,167,0.95)",
      width: 1.4,
      dash: [6, 5],
    });
  }
  if (state.show.raw) {
    drawPath(scene.pred, tf, {
      color: "#ff5c5c",
      width: 2.3,
      subdivide: true,
    });
    drawViolationRings(scene.pred, scene.initial_violations, tf, "#ff5c5c", "raw");
  }
  const engine = engineFor(scene, state.engine);
  if (state.show.shielded && engine) {
    drawPath(engine.trajectory, tf, {
      color: "#3ddc97",
      width: 3,
      subdivide: true,
    });
    drawViolationRings(engine.trajectory, engine.residual, tf, "#ffb454", "residual");
  }
  if (state.show.raw && state.show.shielded && engine) {
    drawCorrectionArrows(scene.pred, engine.trajectory, tf);
  }
  drawEgo(scene, tf, engine);
  updateHud(tf, engine);
}

function drawPlayground(scene, tf) {
  const points = [[0, 0], ...state.playPoints];
  if (points.length > 1) {
    drawPath(points, tf, {
      color: "#5aa9ff",
      width: 2.4,
      dash: [9, 6],
      subdivide: true,
    });
  }
  for (let i = 0; i < points.length; i++) {
    const x = tf.mapX(points[i][0]);
    const y = tf.mapY(points[i][1]);
    const isDrag = i > 0 && state.dragIndex === i - 1;
    ctx.beginPath();
    ctx.arc(x, y, isDrag ? 8 : 5, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#e7ebf3" : isDrag ? "#ffb454" : "#5aa9ff";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,0.75)";
    ctx.lineWidth = isDrag ? 2 : 1;
    ctx.stroke();
    ctx.fillStyle = "#0b0e14";
    ctx.font = "bold 9px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i), x, y + 0.5);
    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  }
  if (state.playResult) {
    const result = state.playResult;
    drawPath(result.corrected, tf, {
      color: "#3ddc97",
      width: 3,
      subdivide: true,
    });
    drawViolationRings(result.input, result.violations, tf, "#ff5c5c", "raw");
    drawViolationRings(result.corrected, result.residual, tf, "#ffb454", "residual");
  }
}

function drawMap(scene, tf) {
  const map = scene.map || {};
  for (const rect of map.sidewalks || []) {
    const x1 = tf.mapX(rect.x1);
    const x2 = tf.mapX(rect.x2);
    const y1 = tf.mapY(rect.y1);
    const y2 = tf.mapY(rect.y2);
    ctx.fillStyle = "rgba(110,120,140,0.07)";
    ctx.strokeStyle = "rgba(110,120,140,0.18)";
    ctx.lineWidth = 1;
    ctx.fillRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
    ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
  }
  for (const rect of map.crosswalks || []) {
    const x1 = tf.mapX(rect.x1);
    const x2 = tf.mapX(rect.x2);
    const y1 = tf.mapY(rect.y1);
    const y2 = tf.mapY(rect.y2);
    const left = Math.min(x1, x2);
    const top = Math.min(y1, y2);
    const width = Math.abs(x2 - x1);
    const height = Math.abs(y2 - y1);
    ctx.fillStyle = "rgba(255,196,84,0.07)";
    ctx.strokeStyle = "rgba(255,196,84,0.26)";
    ctx.lineWidth = 1;
    ctx.fillRect(left, top, width, height);
    ctx.strokeRect(left, top, width, height);
  }
  for (const lane of map.lanes || []) {
    const segs = lane.segments || [];
    if (!segs.length) continue;
    const path = new Path2D();
    path.moveTo(tf.mapX(segs[0][0]), tf.mapY(segs[0][1]));
    for (const s of segs) path.lineTo(tf.mapX(s[2]), tf.mapY(s[3]));
    ctx.strokeStyle = "rgba(82,112,168,0.15)";
    ctx.lineWidth = Math.min(30, Math.max(2, lane.width * tf.scale));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke(path);
    ctx.strokeStyle = "rgba(120,158,220,0.30)";
    ctx.lineWidth = 1;
    ctx.setLineDash([5, 6]);
    ctx.stroke(path);
    ctx.setLineDash([]);
  }
  for (const inter of map.intersections || []) {
    ctx.beginPath();
    ctx.arc(tf.mapX(inter.x), tf.mapY(inter.y), inter.radius * tf.scale, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255,180,84,0.035)";
    ctx.fill();
    ctx.strokeStyle = "rgba(255,180,84,0.28)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function drawAgents(scene, tf) {
  const t = state.t;
  for (const agent of scene.agents || []) {
    if (!agent.length) continue;
    ctx.strokeStyle = "rgba(152,164,188,0.20)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    agent.forEach((p, index) => {
      const x = tf.mapX(p[0]);
      const y = tf.mapY(p[1]);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const p = samplePath(agent, t);
    ctx.beginPath();
    ctx.arc(
      tf.mapX(p[0]),
      tf.mapY(p[1]),
      Math.min(16, Math.max(2.5, 0.9 * tf.scale)),
      0,
      Math.PI * 2
    );
    ctx.fillStyle = "rgba(168,178,200,0.55)";
    ctx.fill();
    ctx.strokeStyle = "rgba(210,220,240,0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function drawPath(points, tf, style) {
  if (!points || !points.length) return;
  ctx.strokeStyle = style.color;
  ctx.lineWidth = style.width || 2;
  ctx.setLineDash(style.dash || []);
  ctx.lineJoin = "round";
  ctx.beginPath();
  points.forEach((p, index) => {
    const x = tf.mapX(p[0]);
    const y = tf.mapY(p[1]);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);
  if (style.subdivide) {
    ctx.save();
    ctx.globalAlpha = 0.55;
    ctx.fillStyle = style.color;
    for (let i = 0; i < points.length - 1; i++) {
      for (let k = 1; k <= 3; k++) {
        const frac = k / 4;
        const x = points[i][0] + (points[i + 1][0] - points[i][0]) * frac;
        const y = points[i][1] + (points[i + 1][1] - points[i][1]) * frac;
        ctx.beginPath();
        ctx.arc(tf.mapX(x), tf.mapY(y), 1.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }
  for (const p of points) {
    ctx.beginPath();
    ctx.arc(tf.mapX(p[0]), tf.mapY(p[1]), 3, 0, Math.PI * 2);
    ctx.fillStyle = style.color;
    ctx.fill();
  }
}

function drawViolationRings(points, violations, tf, color, kind) {
  if (!points || !points.length || !violations) return;
  const byTime = new Map();
  for (const v of violations) {
    if (typeof v.time !== "number") continue;
    if (!byTime.has(v.time)) byTime.set(v.time, []);
    byTime.get(v.time).push(v.rule || "violation");
  }
  for (const [time, rules] of byTime.entries()) {
    const p = points[Math.min(Math.max(0, time), points.length - 1)];
    const x = tf.mapX(p[0]);
    const y = tf.mapY(p[1]);
    rules.forEach((rule, index) => {
      ctx.beginPath();
      ctx.arc(x, y, 10 + index * 4.5, 0, Math.PI * 2);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    });
    state.markers.push({ x, y, kind, time, rules });
    if (rules.length > 1) {
      ctx.fillStyle = color;
      ctx.font = "bold 10px Segoe UI, sans-serif";
      ctx.fillText(String(rules.length), x + 12, y - 10);
    }
  }
}

function drawCorrectionArrows(raw, shielded, tf) {
  const n = Math.min(raw.length, shielded.length);
  ctx.strokeStyle = "rgba(230,235,245,0.18)";
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 3]);
  for (let i = 0; i < n; i++) {
    ctx.beginPath();
    ctx.moveTo(tf.mapX(raw[i][0]), tf.mapY(raw[i][1]));
    ctx.lineTo(tf.mapX(shielded[i][0]), tf.mapY(shielded[i][1]));
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function drawEgo(scene, tf, engine) {
  const path =
    state.show.shielded && engine
      ? engine.trajectory
      : state.show.raw
        ? scene.pred
        : scene.gt;
  if (!path || !path.length) return;
  const point = samplePath(path, state.t);
  const ahead = samplePath(path, Math.min(path.length - 1, state.t + 0.1));
  const behind = samplePath(path, Math.max(0, state.t - 0.1));
  let dx = ahead[0] - behind[0];
  let dy = ahead[1] - behind[1];
  if (Math.abs(dx) + Math.abs(dy) < 1e-6) {
    dx = 1;
    dy = 0;
  }
  const x = tf.mapX(point[0]);
  const y = tf.mapY(point[1]);
  const angle = Math.atan2(-dy * tf.scale, dx * tf.scale);
  const color = state.show.shielded && engine ? "#3ddc97" : "#ff5c5c";
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.moveTo(11, 0);
  ctx.lineTo(-7, 6.5);
  ctx.lineTo(-7, -6.5);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.75)";
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.restore();
}

function updateHud(tf, engine) {
  if (state.mode === "playground") {
    const count = state.playPoints.length;
    document.getElementById("hud").textContent = state.playBusy
      ? "Playground \u00b7 checking\u2026"
      : `Playground \u00b7 ${count}/5 waypoints`;
    return;
  }
  const path =
    state.show.shielded && engine
      ? engine.trajectory
      : state.show.raw
        ? state.scene.pred
        : state.scene.gt;
  const p = samplePath(path, state.t);
  document.getElementById("hud").textContent =
    `t=${state.t.toFixed(2)} s \u00b7 x=${p[0].toFixed(1)} m \u00b7 y=${p[1].toFixed(1)} m`;
}

function onHover(event) {
  const rect = canvas.getBoundingClientRect();
  const mx = event.clientX - rect.left;
  const my = event.clientY - rect.top;
  let best = null;
  let bestDist = 16;
  for (const marker of state.markers) {
    const dist = Math.hypot(marker.x - mx, marker.y - my);
    if (dist < bestDist) {
      best = marker;
      bestDist = dist;
    }
  }
  const tooltip = document.getElementById("tooltip");
  if (!best) {
    tooltip.classList.add("hidden");
    return;
  }
  const lines = best.rules.map((rule) => prettyRule(rule));
  tooltip.innerHTML = "";
  const title = document.createElement("div");
  title.style.fontWeight = "700";
  title.style.marginBottom = "3px";
  title.textContent = `${best.kind === "raw" ? "Raw violation" : "Residual"} · T=${best.time}`;
  tooltip.appendChild(title);
  for (const line of lines) {
    const item = document.createElement("div");
    item.textContent = line;
    tooltip.appendChild(item);
  }
  tooltip.classList.remove("hidden");
  const wrap = document.querySelector(".canvas-wrap");
  const left = Math.min(mx + 16, wrap.clientWidth - 240);
  const top = Math.min(my + 16, wrap.clientHeight - 90);
  tooltip.style.left = left + "px";
  tooltip.style.top = top + "px";
}

function hideTooltip() {
  document.getElementById("tooltip").classList.add("hidden");
}

init();
