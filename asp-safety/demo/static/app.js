const RULE_LABELS = {
  collision_avoidance: "Collision avoidance",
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
  lateral_accel: "Lateral acceleration",
  rear_end_risk: "Rear-end risk",
  discontinuous_path: "Discontinuous path",
  lane_departure: "Lane departure warning",
  qp_optimization: "QP joint solve",
  convergence_damping: "Convergence damping",
  emergency_hold_uncorrectable: "Emergency hold (uncorrectable)",
};

const RULE_WHY = {
  collision_avoidance:
    "Ego would come within the collision-clearance margin of another road user.",
  lane_keeping:
    "The planned path drifts outside the lane-centre tolerance.",
  uncontrolled_priority:
    "Ego would enter an uncontrolled junction without right-of-way.",
  cut_in:
    "A vehicle is cutting into ego's lane; the checker reports this as a hazard.",
  longitudinal_clearance:
    "Ego is too close to the vehicle ahead along the lane.",
  lateral_clearance:
    "Ego passes too close to a road user or lane boundary.",
  unsafe_lane_change_gap:
    "Ego changes lane without a safe longitudinal gap to the traffic already there.",
  illegal_lane_change:
    "The lane change crosses a solid line or is otherwise prohibited.",
  wrong_way:
    "The planned heading points against the lane direction.",
  sidewalk_encroachment:
    "The path enters a mapped sidewalk polygon.",
  bike_lane_encroachment:
    "The path enters a mapped bike lane.",
  red_light:
    "The path crosses the stop line while the signal is red.",
  crosswalk_yield:
    "A pedestrian or cyclist has priority at the crosswalk.",
  emergency_yield:
    "An emergency vehicle has priority over ego.",
  following_time:
    "The time gap to the lead vehicle is below the rule threshold.",
  following_min_gap:
    "The distance gap to the lead vehicle is below the minimum.",
  excess_accel:
    "The plan accelerates harder than the comfort envelope allows.",
  excess_decel:
    "The plan brakes harder than the comfort envelope allows.",
  lateral_accel:
    "Lateral acceleration exceeds the comfort envelope.",
  rear_end_risk:
    "The lead vehicle closes faster than ego can safely react.",
  discontinuous_path:
    "Consecutive waypoints jump by an implausible distance.",
  lane_departure:
    "The tail leaves the lane; this is reported as an advisory warning.",
  qp_optimization:
    "The QP solver adjusted the whole 3 s window together to satisfy the ASP bounds.",
  convergence_damping:
    "A joint projection damped an oscillating repair across adjacent timesteps.",
  emergency_hold_uncorrectable:
    "The remaining violation cannot be repaired locally; the shield holds the car.",
};

const ACTION_LABELS = {
  advisory_no_change: "advisory only",
  hold_position: "hold",
  emergency_hold_uncorrectable: "emergency hold",
  collision_hold_back: "hold back",
  project_tail_to_lane_probe: "project tail to lane (probe)",
  joint_triangle_projection: "joint projection",
  qp_optimization: "QP joint solve",
};

const RULE_STATUS = {
  fixed: { label: "Repaired", cls: "fixed" },
  partial: { label: "Partial", cls: "partial" },
  advisory: { label: "Advisory", cls: "advisory" },
  residual: { label: "Residual", cls: "residual" },
  hold: { label: "Hold", cls: "hold" },
  solver: { label: "Solver", cls: "solver" },
};

function prettyAction(action) {
  if (!action) return "—";
  if (ACTION_LABELS[action]) return ACTION_LABELS[action];
  if (action.startsWith("frenet_velocity_reduction_")) {
    const pct = action.slice("frenet_velocity_reduction_".length);
    return `slowed ${pct.replace("pct", "%")}`;
  }
  if (action.startsWith("frenet_lateral_shift")) {
    return "lateral shift" + action.slice("frenet_lateral_shift".length).replace("_", " ");
  }
  if (action.startsWith("lateral_shift")) {
    return "lateral shift" + action.slice("lateral_shift".length).replace("_", " ");
  }
  if (action.startsWith("collision_lateral_shift")) return "lateral shift";
  if (action.startsWith("frenet_project_to_lane")) return "project to lane centre";
  if (action.startsWith("project_to_lane")) return "project to lane centre";
  if (action.startsWith("qp_infeasible")) return "QP fallback";
  if (action.startsWith("projected_gradient")) return "QP projected-gradient";
  if (action.startsWith("hold_unknown")) return "hold (unknown rule)";
  if (action === "smooth_midpoint_blend") return "smooth midpoint blend";
  return action.replace(/_/g, " ");
}

const METHODS = {
  raw: { label: "Raw plan", color: "#e5484d" },
  heuristic: { label: "ASP heuristic", color: "#4cc38a", width: 3 },
  qp: { label: "ASP QP", color: "#6aa8e0", width: 2.4 },
  stl: { label: "STL repair", color: "#d9a44a", width: 2.4 },
  smt: { label: "SMT (Z3)", color: "#c98be0", width: 2.4 },
  micp: { label: "MICP", color: "#d9736a", width: 2.4 },
};
const METHOD_ORDER = ["raw", "heuristic", "qp", "stl", "smt", "micp"];

const state = {
  cache: null,
  scene: null,
  sceneIdx: null,
  method: "heuristic",
  t: 3,
  playing: false,
  playTimer: null,
  show: { gt: true, agents: true, map: true },
  transform: null,
  markers: [],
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

function engineFor(scene, method) {
  return (scene && scene.engines && scene.engines[method]) || null;
}

function availableMethods(scene) {
  return METHOD_ORDER.filter(
    (key) => key === "raw" || Boolean(engineFor(scene, key))
  );
}

function entryFor(scene, method) {
  if (method === "raw") {
    return {
      key: "raw",
      label: METHODS.raw.label,
      color: METHODS.raw.color,
      points: scene.pred,
      engine: null,
      width: 2.2,
    };
  }
  const engine = engineFor(scene, method);
  if (!engine) return null;
  return {
    key: method,
    label: METHODS[method].label,
    color: METHODS[method].color,
    points: engine.trajectory,
    engine,
    width: METHODS[method].width || 2.4,
  };
}

function primaryMethod(scene) {
  if (state.method !== "all") return state.method;
  if (engineFor(scene, "heuristic")) return "heuristic";
  const first = availableMethods(scene).find((key) => key !== "raw");
  return first || "raw";
}

function primaryEntry(scene) {
  return entryFor(scene, primaryMethod(scene));
}

function gateRow(scene, method) {
  const gate = (scene && scene.gate) || {};
  return (method === "qp" ? gate.frame_qp : gate.frame_heuristic) || null;
}

function sceneStatus(scene) {
  const method = state.method === "all" ? "heuristic" : state.method;
  if (method === "raw") {
    return scene.initial_safe
      ? { label: "Safe", cls: "safe" }
      : { label: "Unsafe", cls: "start" };
  }
  const engine = engineFor(scene, method);
  if (!engine) return { label: "—", cls: "gated" };
  if (engine.is_safe) {
    return scene.initial_safe
      ? { label: "Safe", cls: "safe" }
      : { label: "Fixed", cls: "fixed" };
  }
  if (engine.start_state) return { label: "Start-state", cls: "start" };
  if (engine.held) return { label: "Hold", cls: "start" };
  if (engine.error) return { label: "Gated", cls: "gated" };
  return { label: "Residual", cls: "residual" };
}

function pathLength(points) {
  let total = 0;
  for (let i = 1; i < (points || []).length; i++) {
    total += Math.hypot(
      points[i][0] - points[i - 1][0],
      points[i][1] - points[i - 1][1]
    );
  }
  return total;
}

function meanDisplacement(a, b) {
  const n = Math.min((a || []).length, (b || []).length);
  if (!n) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) {
    total += Math.hypot(a[i][0] - b[i][0], a[i][1] - b[i][1]);
  }
  return total / n;
}

function sceneHeading(scene) {
  const main =
    scene.name || (scene.group === "CommonRoad" ? scene.idx : `Scene ${scene.idx}`);
  const sub =
    scene.subtitle ||
    (scene.group === "CommonRoad"
      ? "CommonRoad"
      : "frame-corrected warm context");
  return { main, sub };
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
  if (data.error) data = window.__DEMO_CACHE__ || null;
  if (!data || !data.scenes) {
    document.getElementById("scene-title").textContent =
      "Cache missing — run `python demo/build_cache.py` first.";
    return;
  }
  state.cache = data;
  renderSceneList();
  renderMethodOptions();
  bindControls();

  const params = new URLSearchParams(window.location.search);
  const prefMethod = params.get("method");
  if (
    prefMethod &&
    (prefMethod === "all" ||
      availableMethods(data.scenes[0]).includes(prefMethod))
  ) {
    state.method = prefMethod;
  }
  document.getElementById("method-select").value = state.method;
  const view = params.get("view");
  if (view === "raw") state.method = "raw";
  document.getElementById("method-select").value = state.method;
  const requested = params.get("scene");
  const preferred =
    requested !== null
      ? data.scenes.find((s) => String(s.idx) === requested)?.idx
      : pickDefaultScene(data.scenes);
  renderSceneList();
  selectScene(preferred ?? data.scenes[0].idx);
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
}

function renderMethodOptions() {
  const select = document.getElementById("method-select");
  select.textContent = "";
  const scene = state.scene || state.cache.scenes[0];
  const methods = availableMethods(scene);
  for (const key of methods) {
    const option = document.createElement("option");
    option.value = key;
    option.textContent = METHODS[key].label;
    select.appendChild(option);
  }
  if (methods.length > 1) {
    const option = document.createElement("option");
    option.value = "all";
    option.textContent = "All methods";
    select.appendChild(option);
  }
  select.value = state.method;
}

function renderSceneList() {
  const list = document.getElementById("scene-list");
  list.textContent = "";
  const groups = [];
  for (const scene of state.cache.scenes) {
    const key = scene.group || "nuScenes";
    let group = groups.find((g) => g.key === key);
    if (!group) {
      group = { key, scenes: [] };
      groups.push(group);
    }
    group.scenes.push(scene);
  }
  for (const group of groups) {
    const header = document.createElement("div");
    header.className = "scene-group";
    const name = document.createElement("span");
    name.textContent = group.key === "CommonRoad" ? "CommonRoad" : "nuScenes";
    const count = document.createElement("span");
    count.textContent = String(group.scenes.length);
    header.append(name, count);
    list.appendChild(header);
    for (const scene of group.scenes) {
      const status = sceneStatus(scene);
      const button = document.createElement("button");
      button.className = "scene-btn";
      if (group.key === "CommonRoad") button.classList.add("wide");
      button.dataset.idx = String(scene.idx);
      button.title = scene.name || String(scene.idx);
      if (String(state.sceneIdx) === String(scene.idx)) {
        button.classList.add("active");
      }
      const nameEl = document.createElement("span");
      nameEl.className = "name";
      nameEl.textContent = scene.code || `S${scene.idx}`;
      const chip = document.createElement("span");
      chip.className = `chip ${status.cls}`;
      chip.textContent = status.label;
      button.append(nameEl, chip);
      button.addEventListener("click", () => selectScene(scene.idx));
      list.appendChild(button);
    }
  }
}

function selectScene(idx) {
  stopPlay();
  state.scene =
    state.cache.scenes.find((s) => String(s.idx) === String(idx)) || null;
  if (!state.scene) return;
  state.sceneIdx = state.scene.idx;
  const maxT = Math.max(0, (state.scene.pred || []).length - 1);
  state.t = Math.min(state.t, maxT);
  for (const button of document.querySelectorAll(".scene-btn")) {
    button.classList.toggle(
      "active",
      String(button.dataset.idx) === String(idx)
    );
  }
  const slider = document.getElementById("timestep");
  slider.max = String(maxT);
  slider.value = String(state.t);
  document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
  updatePanel();
  draw();
}

function bindControls() {
  document
    .getElementById("method-select")
    .addEventListener("change", (event) => {
      state.method = event.target.value;
      renderSceneList();
      updatePanel();
      draw();
    });
  const slider = document.getElementById("timestep");
  slider.addEventListener("input", () => {
    state.t = Number(slider.value);
    document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
    draw();
  });
  document.getElementById("play").addEventListener("click", togglePlay);
  for (const key of ["gt", "agents", "map"]) {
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
  window.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      if (event.target && /input|select|textarea/i.test(event.target.tagName)) {
        return;
      }
      event.preventDefault();
      const maxT = state.scene ? state.scene.pred.length - 1 : 3;
      const delta = event.key === "ArrowRight" ? 0.25 : -0.25;
      state.t = Math.min(maxT, Math.max(0, state.t + delta));
      slider.value = state.t.toFixed(2);
      document.getElementById("t-label").textContent = `${state.t.toFixed(2)} s`;
      draw();
    } else if (event.key === " ") {
      if (event.target && /input|select|textarea|button/i.test(event.target.tagName)) {
        return;
      }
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

function onPointerDown(event) {
  if (!state.scene || !state.transform) return;
  const rect = canvas.getBoundingClientRect();
  scrubToClick(event.clientX - rect.left, event.clientY - rect.top);
}

function scrubToClick(sx, sy) {
  if (!state.scene || !state.transform) return;
  const entry = primaryEntry(state.scene);
  const path = entry && entry.points;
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

function bannerFor(scene, entry) {
  const engine = entry ? entry.engine : null;
  if (!engine) {
    const safe = Boolean(scene.initial_safe);
    return {
      text: safe ? "Raw plan is safe" : "Raw plan violates rules",
      cls: safe ? "ok" : "bad",
      right: safe ? "Safe" : "Unsafe",
    };
  }
  if (engine.start_state) {
    return {
      text: "Emergency hold (uncorrectable)",
      cls: "bad",
      right: "Unsafe",
    };
  }
  if (engine.held) {
    return {
      text: "Hold (uncorrectable)",
      cls: "bad",
      right: "Unsafe",
    };
  }
  if (!engine.is_safe) {
    return {
      text: "Residual violations remain",
      cls: "bad",
      right: "Unsafe",
    };
  }
  if (scene.initial_safe) {
    return {
      text: "Already safe (no correction needed)",
      cls: "ok",
      right: "Safe",
    };
  }
  return {
    text: `Safe after ${entry.label}`,
    cls: "ok",
    right: "Safe",
  };
}

function updatePanel() {
  const scene = state.scene;
  if (!scene) return;
  renderLegend(scene);
  if (state.method === "all") {
    updateAllPanel(scene);
  } else {
    updateMethodPanel(scene, state.method);
  }
  renderRuleActivity(scene);
  highlightRuleActivity();
}

function updateMethodPanel(scene, method) {
  const entry = entryFor(scene, method);
  const engine = entry ? entry.engine : null;
  const status = sceneStatus(scene);
  const heading = sceneHeading(scene);
  document.getElementById("scene-title").innerHTML =
    `${heading.main} <span>· ${heading.sub} · ${status.label}</span>`;

  const verdict = document.getElementById("verdict");
  verdict.textContent = "";
  const info = bannerFor(scene, entry);
  const banner = document.createElement("div");
  banner.className = `safe-banner ${info.cls}`;
  const left = document.createElement("span");
  left.textContent = info.text;
  const right = document.createElement("span");
  right.textContent = info.right;
  banner.append(left, right);
  verdict.appendChild(banner);

  addKV(verdict, "Initial plan", scene.initial_safe ? "safe" : "unsafe");
  addKV(verdict, "Method", entry ? entry.label : METHODS[method].label);
  addKV(
    verdict,
    "Residual findings",
    String(engine ? engine.residual.length : scene.initial_violations.length)
  );
  if (engine) {
    const stats = engine.last_stats || {};
    addKV(
      verdict,
      "Changed / latency",
      `${engine.applied_n} pts · ${engine.elapsed_ms} ms`
    );
    if (stats.kind === "baseline") {
      if (stats.status) addKV(verdict, "Solver status", String(stats.status));
      if (stats.iterations != null) {
        addKV(verdict, "Iterations", String(stats.iterations));
      }
      if (stats.deviation_m != null) {
        addKV(verdict, "Deviation", `${Number(stats.deviation_m).toFixed(2)} m`);
      }
    }
    addKV(
      verdict,
      "Repair type",
      pathLength(engine.trajectory) < 0.5 ? "stop / hold" : "path repair"
    );
    const displacement = meanDisplacement(scene.pred, engine.trajectory);
    addKV(verdict, "Correction displacement", `${displacement.toFixed(2)} m`);
  } else {
    addKV(verdict, "Changed / latency", "—");
  }

  if (engine && (method === "heuristic" || method === "qp")) {
    const gate = gateRow(scene, method) || {};
    addKV(
      verdict,
      "Gate result",
      gate.newly_fixed ? "newly fixed" : gate.error ? "give-up" : "—"
    );
  }

  verdict.appendChild(
    ruleBlock(
      "Initial findings",
      uniqueRuleNames(scene.initial_violations),
      "rule"
    )
  );
  verdict.appendChild(
    ruleBlock(
      "Residual findings",
      uniqueRuleNames(engine ? engine.residual : []),
      "rule residual"
    )
  );
  if (engine && engine.error) {
    const note = document.createElement("div");
    note.className = "note err";
    note.textContent = `Notes: ${engine.error}`;
    verdict.appendChild(note);
  }

  updateCorrections(scene, entry);
}

function updateAllPanel(scene) {
  const heading = sceneHeading(scene);
  document.getElementById("scene-title").innerHTML =
    `${heading.main} <span>· ${heading.sub} · all methods</span>`;
  const verdict = document.getElementById("verdict");
  verdict.textContent = "";
  const info = bannerFor(scene, primaryEntry(scene));
  const banner = document.createElement("div");
  banner.className = `safe-banner ${info.cls}`;
  const left = document.createElement("span");
  left.textContent = "ASP heuristic is the lead route";
  const right = document.createElement("span");
  right.textContent = info.right;
  banner.append(left, right);
  verdict.appendChild(banner);

  const table = document.createElement("div");
  table.className = "method-table";
  for (const key of availableMethods(scene)) {
    if (key === "raw") continue;
    const engine = engineFor(scene, key);
    if (!engine) continue;
    const row = document.createElement("div");
    row.className = "method-row";
    const swatch = document.createElement("i");
    swatch.style.background = METHODS[key].color;
    const name = document.createElement("span");
    name.className = "method-name";
    name.textContent = METHODS[key].label;
    const outcome = document.createElement("span");
    outcome.className = `method-status ${engine.is_safe ? "ok" : "bad"}`;
    outcome.textContent = engine.is_safe
      ? scene.initial_safe
        ? "Safe"
        : "Fixed"
      : engine.start_state
        ? "Start-state"
        : engine.held
          ? "Hold"
          : "Residual";
    const residual = document.createElement("span");
    residual.className = "method-num";
    residual.textContent = `${engine.residual.length}`;
    const ms = document.createElement("span");
    ms.className = "method-num";
    ms.textContent = `${engine.elapsed_ms} ms`;
    row.append(swatch, name, outcome, residual, ms);
    table.appendChild(row);
  }
  verdict.appendChild(table);

  const head = document.createElement("div");
  head.className = "method-head";
  head.innerHTML =
    "<span></span><span>Method</span><span>Outcome</span><span>Res.</span><span>Latency</span>";
  table.prepend(head);

  const note = document.createElement("div");
  note.className = "note";
  note.textContent =
    "All routes are scored by the same 67-rule checker. Baseline repairs were not tuned to it; read the residual count with the outcome.";
  verdict.appendChild(note);
  updateCorrections(scene, primaryEntry(scene), true);
}

function updateCorrections(scene, entry, allMode = false) {
  const corr = document.getElementById("corrections");
  if (allMode) {
    corr.textContent = "";
    const note = document.createElement("div");
    note.className = "note";
    note.textContent =
      "Per-method correction groups appear when a single route is selected.";
    corr.appendChild(note);
    return;
  }
  const engine = entry ? entry.engine : null;
  if (!engine) {
    corr.textContent = "";
    const note = document.createElement("div");
    note.className = "note";
    note.textContent = "Raw plan; no corrections applied.";
    corr.appendChild(note);
    return;
  }
  const stats = engine.last_stats || {};
  if (stats.kind === "baseline") {
    corr.textContent = "";
    const note = document.createElement("div");
    note.className = "note";
    const bits = [];
    if (stats.status) bits.push(`solver ${stats.status}`);
    if (stats.fixed != null) bits.push(stats.fixed ? "spec fixed" : "spec not fixed");
    if (stats.deviation_m != null) {
      bits.push(`${Number(stats.deviation_m).toFixed(2)} m deviation`);
    }
    if (stats.constraints != null) bits.push(`${stats.constraints} constraints`);
    note.textContent =
      "Baseline repair (not grouped by rule)" +
      (bits.length ? `: ${bits.join(", ")}` : "");
    corr.appendChild(note);
    return;
  }
  renderCorrections(engine.applied, engine.correction_types);
}

function renderCorrections(counts, types, emptyText) {
  const corr = document.getElementById("corrections");
  corr.textContent = "";
  const entries = Object.entries(counts || {});
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "note";
    empty.textContent = emptyText || "No correction groups applied.";
    corr.appendChild(empty);
  } else {
    for (const [rule, count] of entries) {
      const row = document.createElement("div");
      row.className = "corr-row";
      const name = document.createElement("span");
      name.textContent = prettyRule(rule);
      const value = document.createElement("b");
      value.textContent = `×${count}`;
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
      typeEntries.map(([name, count]) => `${name}×${count}`).join(", ");
    corr.appendChild(note);
  }
}

function engineTimeline(engine) {
  if (!engine) return [];
  if (Array.isArray(engine.timeline) && engine.timeline.length) {
    return engine.timeline;
  }
  return Object.entries(engine.applied || {}).map(([rule, count]) => ({
    rule,
    time: null,
    action: "",
    count,
  }));
}

function formatTimes(times) {
  const sorted = [...new Set(times)]
    .filter((t) => Number.isFinite(t))
    .sort((a, b) => a - b);
  if (!sorted.length) return "—";
  const parts = [];
  let start = sorted[0];
  let prev = sorted[0];
  for (let i = 1; i < sorted.length; i++) {
    const t = sorted[i];
    if (t === prev + 1) {
      prev = t;
      continue;
    }
    parts.push(start === prev ? `T=${start}` : `T=${start}-${prev}`);
    start = prev = t;
  }
  parts.push(start === prev ? `T=${start}` : `T=${start}-${prev}`);
  return parts.join(", ");
}

function ruleRows(engine) {
  const rows = new Map();
  const ensure = (rule) => {
    if (!rows.has(rule)) {
      rows.set(rule, {
        rule,
        times: new Set(),
        residual: new Set(),
        actions: new Map(),
        appliedTotal: 0,
        vehicles: new Set(),
        kinds: new Set(),
      });
    }
    return rows.get(rule);
  };
  for (const entry of engineTimeline(engine)) {
    const rule = entry.rule || "unknown";
    const row = ensure(rule);
    const time = Number(entry.time);
    if (Number.isFinite(time)) row.times.add(time);
    const count = Number(entry.count) || 1;
    row.appliedTotal += count;
    if (entry.action) {
      row.actions.set(entry.action, (row.actions.get(entry.action) || 0) + count);
    }
    if (entry.vehicle && entry.vehicle !== "ego") row.vehicles.add(entry.vehicle);
    if (entry.vehicle2) row.vehicles.add(entry.vehicle2);
    if (entry.type) row.kinds.add(entry.type);
  }
  for (const finding of engine.residual || []) {
    const rule = finding.rule || "unknown";
    const row = ensure(rule);
    const time = Number(finding.time);
    if (Number.isFinite(time)) {
      row.times.add(time);
      row.residual.add(time);
    }
    if (finding.vehicle && finding.vehicle !== "ego") {
      row.vehicles.add(finding.vehicle);
    }
    if (finding.vehicle2) row.vehicles.add(finding.vehicle2);
    if (finding.type) row.kinds.add(finding.type);
  }
  return [...rows.values()].sort((a, b) => {
    const at = Math.min(...a.times);
    const bt = Math.min(...b.times);
    const aFirst = Number.isFinite(at) ? at : 99;
    const bFirst = Number.isFinite(bt) ? bt : 99;
    return (
      aFirst - bFirst ||
      prettyRule(a.rule).localeCompare(prettyRule(b.rule))
    );
  });
}

function ruleStatus(row) {
  if (row.rule === "qp_optimization") return RULE_STATUS.solver;
  const actions = [...row.actions.keys()];
  const hasHold = actions.some(
    (action) =>
      action.includes("emergency_hold") || action.startsWith("hold")
  );
  if (hasHold) return RULE_STATUS.hold;
  const repaired = actions.some(
    (action) =>
      action !== "advisory_no_change" && !action.startsWith("qp_")
  );
  const qp = actions.some((action) => action.startsWith("qp_"));
  if (repaired && row.residual.size) return RULE_STATUS.partial;
  if (repaired) return RULE_STATUS.fixed;
  if (qp) return RULE_STATUS.solver;
  if (row.residual.size) return RULE_STATUS.residual;
  return RULE_STATUS.advisory;
}

function actionSummary(row) {
  const entries = [...row.actions.entries()];
  if (!entries.length) return "";
  const merged = new Map();
  for (const [action, count] of entries) {
    const label = prettyAction(action);
    merged.set(label, (merged.get(label) || 0) + count);
  }
  return [...merged.entries()]
    .map(([label, count]) => (count > 1 ? `${label} ×${count}` : label))
    .join(" · ");
}

function ruleWhy(row) {
  const base = RULE_WHY[row.rule] || "The rule matched the planned path.";
  const extras = [];
  if (row.vehicles.size) {
    extras.push(`agents: ${[...row.vehicles].join(", ")}`);
  }
  if (row.kinds.has("hazard")) extras.push("hazard");
  return extras.length ? `${base} (${extras.join(" · ")})` : base;
}

function renderRuleActivity(scene) {
  const section = document.getElementById("rule-activity-section");
  const root = document.getElementById("rule-activity");
  if (!section || !root) return;
  const show = state.method === "heuristic" || state.method === "qp";
  section.hidden = !show;
  if (!show) {
    root.textContent = "";
    return;
  }
  root.textContent = "";
  const note = document.createElement("div");
  note.className = "note";
  note.textContent =
    "67 rules are checked every step. This list shows the rules that fired " +
    "or were repaired, with the timestep T (seconds from the current frame), " +
    "reason, and repair action, for both ASP routes.";
  root.appendChild(note);
  const now = document.createElement("div");
  now.id = "rule-now";
  now.className = "note rule-now";
  root.appendChild(now);
  for (const method of ["heuristic", "qp"]) {
    renderRuleBlock(root, method, engineFor(scene, method));
  }
}

function renderRuleBlock(root, method, engine) {
  const block = document.createElement("div");
  block.className = "rule-method";
  if (state.method === method) block.classList.add("selected");
  const head = document.createElement("div");
  head.className = "rule-method-head";
  const title = document.createElement("span");
  title.className = "rule-method-title";
  title.textContent = METHODS[method].label;
  const meta = document.createElement("span");
  meta.className = "rule-method-meta";
  head.append(title, meta);
  block.appendChild(head);
  root.appendChild(block);

  if (!engine) {
    meta.textContent = "not in this cache";
    const empty = document.createElement("div");
    empty.className = "note rule-empty";
    empty.textContent = "No engine result for this route.";
    block.appendChild(empty);
    return;
  }

  let tag = "compare";
  if (state.method === method) tag = "on canvas";
  if (tag) {
    const chip = document.createElement("span");
    chip.className = "rule-method-tag";
    chip.textContent = tag;
    title.appendChild(chip);
  }

  const rows = ruleRows(engine);
  const applications = rows.reduce((sum, row) => sum + row.appliedTotal, 0);
  meta.textContent = rows.length
    ? `${applications} rule applications · ${rows.length} rules`
    : "no rule findings";

  if (engine.held || engine.start_state) {
    const residual = (engine.residual || [])
      .map((v) => `${prettyRule(v.rule)} @ T=${v.time}`)
      .slice(0, 4);
    const hold = document.createElement("div");
    hold.className = "rule-hold-note";
    hold.textContent =
      (engine.start_state ? "Start-state uncorrectable" : "Emergency hold") +
      (residual.length
        ? `: still unresolved — ${residual.join(", ")}`
        : ": the remaining violation cannot be repaired locally.");
    block.appendChild(hold);
  }

  if (!rows.length) {
    const empty = document.createElement("div");
    empty.className = "note rule-empty";
    empty.textContent = "No rule fired or was repaired on this route.";
    block.appendChild(empty);
    return;
  }

  const body = document.createElement("div");
  body.className = "rule-method-body";
  for (const row of rows) {
    const status = ruleStatus(row);
    const entry = document.createElement("div");
    entry.className = "rule-entry";
    entry.dataset.times = [...row.times].join(",");

    const top = document.createElement("div");
    top.className = "rule-entry-top";
    const name = document.createElement("span");
    name.className = "rule-entry-name";
    name.textContent = prettyRule(row.rule);
    name.title = row.rule;
    const statusEl = document.createElement("span");
    statusEl.className = `rule-status ${status.cls}`;
    statusEl.textContent = status.label;
    top.append(name, statusEl);

    const metaLine = document.createElement("div");
    metaLine.className = "rule-entry-meta";
    const times = document.createElement("span");
    times.className = "rule-time";
    times.textContent = formatTimes(row.times);
    metaLine.appendChild(times);
    if (row.residual.size) {
      const residual = document.createElement("span");
      residual.className = "rule-residual";
      residual.textContent = row.appliedTotal ? "residual" : "not repaired";
      metaLine.appendChild(residual);
    }
    if (row.appliedTotal) {
      const count = document.createElement("span");
      count.textContent = `${row.appliedTotal}×`;
      metaLine.appendChild(count);
    }

    const why = document.createElement("div");
    why.className = "rule-why";
    why.textContent = ruleWhy(row);

    const action = document.createElement("div");
    action.className = "rule-action";
    const appliedText = actionSummary(row);
    action.textContent = appliedText
      ? `Applied: ${appliedText}`
      : "Applied: no path change (observation only)";

    entry.append(top, metaLine, why, action);
    body.appendChild(entry);
  }
  block.appendChild(body);
}

function highlightRuleActivity() {
  const section = document.getElementById("rule-activity-section");
  const root = document.getElementById("rule-activity");
  if (!root || !section || section.hidden) return;
  const now = Math.round(state.t);
  for (const entry of root.querySelectorAll(".rule-entry")) {
    const times = (entry.dataset.times || "")
      .split(",")
      .filter(Boolean)
      .map(Number);
    entry.classList.toggle("current", times.includes(now));
  }
  const nowEl = document.getElementById("rule-now");
  if (nowEl) nowEl.textContent = `current timestep: T=${now}`;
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

function renderLegend(scene) {
  const legend = document.getElementById("legend");
  legend.textContent = "";
  const items = [];
  if (state.show.gt) {
    items.push({ color: "#8b93a7", label: "Ground truth" });
  }
  if (state.method === "raw") {
    items.push({ color: METHODS.raw.color, label: METHODS.raw.label });
  } else {
    items.push({ color: METHODS.raw.color, label: "Raw reference" });    const keys =
      state.method === "all"
        ? availableMethods(scene).filter((key) => key !== "raw")
        : [state.method];
    for (const key of keys) {
      if (engineFor(scene, key)) {
        items.push({ color: METHODS[key].color, label: METHODS[key].label });
      }
    }
  }
  for (const item of items) {
    const span = document.createElement("span");
    const swatch = document.createElement("i");
    swatch.style.background = item.color;
    span.append(swatch, document.createTextNode(item.label));
    legend.appendChild(span);
  }
}

function pickDefaultScene(scenes) {
  const six = scenes.find((s) => s.idx === 6);
  if (six) return 6;
  const fixed = scenes.filter((s) => {
    const engine = engineFor(s, "heuristic");
    return engine && engine.is_safe && !s.initial_safe;
  });
  if (fixed.length) return fixed[0].idx;
  return scenes[0]?.idx;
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
  const origin =
    (scene.pred && scene.pred[0]) || (scene.gt && scene.gt[0]) || [0, 0];
  for (const agent of scene.agents || []) {
    for (const p of agent) {
      if (Math.hypot(p[0] - origin[0], p[1] - origin[1]) <= 20) {
        add(p[0], p[1]);
      }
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
  const scale = Math.min(
    (w - padPx * 2) / (2 * halfX),
    (h - padPx * 2) / (2 * halfY)
  );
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

  if (state.show.map) drawMap(scene, tf);
  if (state.show.agents) drawAgents(scene, tf);

  const primary = primaryEntry(scene);
  const primaryKey = primary ? primary.key : "raw";

  if (state.show.gt && scene.gt && scene.gt.length) {
    const horizon = (scene.pred || []).length || scene.gt.length;
    drawPath(scene.gt.slice(0, horizon), tf, {
      color: "rgba(139,147,167,0.9)",
      width: 1.4,
      dash: [6, 5],
    });
  }

  if (state.method === "raw") {
    drawPath(scene.pred, tf, {
      color: METHODS.raw.color,
      width: 2.4,
      subdivide: true,
    });
    drawViolationRings(
      scene.pred,
      scene.initial_violations,
      tf,
      "#e5484d",
      "Raw violation"
    );
  } else {
    drawPath(scene.pred, tf, {
      color: "rgba(229,72,77,0.55)",
      width: 1.3,
      dash: [5, 5],
    });
    const keys =
      state.method === "all"
        ? availableMethods(scene).filter((key) => key !== "raw")
        : [state.method];
    for (const key of keys) {
      const entry = entryFor(scene, key);
      if (!entry) continue;
      const isPrimary = key === primaryKey;
      drawPath(entry.points, tf, {
        color: entry.color,
        width: isPrimary ? 3 : entry.width,
        subdivide: isPrimary,
      });
      if (isPrimary && entry.engine) {
        drawViolationRings(
          entry.points,
          entry.engine.residual,
          tf,
          "#d9a44a",
          `Residual · ${entry.label}`
        );
      }
    }
    if (state.method !== "all" && primary) {
      drawCorrectionArrows(scene.pred, primary.points, tf);
    }
  }

  if (state.method === "all") {
    for (const key of availableMethods(scene)) {
      const entry = entryFor(scene, key);
      if (entry) drawEgoCircle(tf, entry);
    }
  } else {
    drawEgo(scene, tf, primary);
  }
  highlightRuleActivity();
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
    ctx.fillRect(
      Math.min(x1, x2),
      Math.min(y1, y2),
      Math.abs(x2 - x1),
      Math.abs(y2 - y1)
    );
    ctx.strokeRect(
      Math.min(x1, x2),
      Math.min(y1, y2),
      Math.abs(x2 - x1),
      Math.abs(y2 - y1)
    );
  }
  for (const rect of map.crosswalks || []) {
    const x1 = tf.mapX(rect.x1);
    const x2 = tf.mapX(rect.x2);
    const y1 = tf.mapY(rect.y1);
    const y2 = tf.mapY(rect.y2);
    const leftRect = Math.min(x1, x2);
    const topRect = Math.min(y1, y2);
    const width = Math.abs(x2 - x1);
    const height = Math.abs(y2 - y1);
    ctx.fillStyle = "rgba(255,196,84,0.07)";
    ctx.strokeStyle = "rgba(255,196,84,0.26)";
    ctx.lineWidth = 1;
    ctx.fillRect(leftRect, topRect, width, height);
    ctx.strokeRect(leftRect, topRect, width, height);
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
    ctx.arc(
      tf.mapX(inter.x),
      tf.mapY(inter.y),
      inter.radius * tf.scale,
      0,
      Math.PI * 2
    );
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
      ctx.font = "500 10px ui-monospace, Consolas, monospace";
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

function drawEgo(scene, tf, entry) {
  const path = entry && entry.points ? entry.points : scene.pred;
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
  const color = entry ? entry.color : METHODS.raw.color;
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

function drawEgoCircle(tf, entry) {
  const path = entry && entry.points;
  if (!path || !path.length) return;
  const point = samplePath(path, state.t);
  const x = tf.mapX(point[0]);
  const y = tf.mapY(point[1]);
  ctx.beginPath();
  ctx.arc(x, y, 6, 0, Math.PI * 2);
  ctx.fillStyle = entry.color;
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.8)";
  ctx.lineWidth = 1.25;
  ctx.stroke();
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
  title.style.fontWeight = "600";
  title.style.marginBottom = "4px";
  title.textContent = `${best.kind} · T=${best.time}`;
  tooltip.appendChild(title);
  for (const line of lines) {
    const item = document.createElement("div");
    item.textContent = line;
    tooltip.appendChild(item);
  }
  tooltip.classList.remove("hidden");
  const wrap = document.querySelector(".canvas-wrap");
  const leftPx = Math.min(mx + 16, wrap.clientWidth - 240);
  const topPx = Math.min(my + 16, wrap.clientHeight - 90);
  tooltip.style.left = leftPx + "px";
  tooltip.style.top = topPx + "px";
}

function hideTooltip() {
  document.getElementById("tooltip").classList.add("hidden");
}

new ResizeObserver(() => {
  resizeCanvas();
  draw();
}).observe(document.querySelector(".canvas-wrap"));
window.addEventListener("resize", () => {
  resizeCanvas();
  draw();
});
resizeCanvas();
init();
