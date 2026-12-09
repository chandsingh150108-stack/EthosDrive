(function () {
  "use strict";

  const METHOD_HINTS = {
    none: "raw neural plan",
    off: "raw neural plan",
    asp_heuristic: "same 67 rules",
    heuristic: "same 67 rules",
    asp_qp: "same 67 rules",
    qp: "same 67 rules",
    stl: "rule-only baseline",
    smt: "rule-only baseline",
    micp: "approximate solver",
  };

  const SORTS = {
    asp: (a, b) =>
      b.fixed_pct - a.fixed_pct || b.safe_pct - a.safe_pct || b.oracle - a.oracle,
    oracle: (a, b) =>
      b.oracle - a.oracle || b.safe_pct - a.safe_pct || b.fixed_pct - a.fixed_pct,
    safe: (a, b) => b.safe_pct - a.safe_pct || b.oracle - a.oracle,
    latency: (a, b) => a.p50 - b.p50,
  };

  const SORT_HINTS = {
    asp: "ASP fix rate uses the shield's own rules. Useful for debugging, circular as a ranking.",
    oracle: "Neutral oracle is fixed across methods. Read it with the collision and lane columns.",
    safe: "Safe after shielding is the binary final outcome, not a severity score.",
    latency: "Fastest p50 first. Latency is not normalised across planning stacks.",
  };

  const state = {
    data: null,
    setId: "",
    sort: "asp",
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function cell(text, className) {
    const td = el("td", className, text);
    return td;
  }

  function pct(value, digits) {
    const places = digits === undefined ? 1 : digits;
    return Number(value).toFixed(places) + "%";
  }

  function num(value, digits) {
    return Number(value).toFixed(digits);
  }

  function ms(value) {
    if (value >= 1000) return (value / 1000).toFixed(2) + " s";
    return Number(value).toFixed(1) + " ms";
  }

  function pFmt(value) {
    if (value < 0.001) return "<0.001";
    return Number(value).toFixed(3);
  }

  function delta(block, unit) {
    if (!block) return "n/a";
    const sign = block.point >= 0 ? "+" : "";
    return (
      sign +
      block.point.toFixed(3) +
      unit +
      " [" +
      block.lo.toFixed(3) +
      ", " +
      block.hi.toFixed(3) +
      "]"
    );
  }

  function signed(value, unit) {
    if (value === null || value === undefined) return "n/a";
    const sign = value >= 0 ? "+" : "";
    return sign + Number(value).toFixed(3) + unit;
  }

  function showError(message) {
    const box = $("app-error");
    if (!box) return;
    box.hidden = false;
    box.textContent = message;
  }

  async function resolveData() {
    if (window.__S38_DATA__ && window.__S38_DATA__.kind === "s38_baselines") {
      return window.__S38_DATA__;
    }
    try {
      const response = await fetch("/api/baselines", { cache: "no-store" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (!data || data.kind !== "s38_baselines") {
        throw new Error("unexpected payload");
      }
      return data;
    } catch (error) {
      return null;
    }
  }

  function initHeadline() {
    const host = $("headline-stats");
    if (!host) return;
    host.textContent = "";
    const warm = state.data.sets.warm10;
    const best = warm.methods.reduce(
      (winner, method) => (method.oracle > winner.oracle ? method : winner),
      warm.methods[0]
    );
    const closed = state.data.closed_loop;
    const qp = closed.engines.find((engine) => engine.key === "qp");
    const cards = [
      {
        value: best.oracle.toFixed(1),
        label: best.label + " neutral oracle on warm 10",
      },
      {
        value: String(state.data.set_order.length),
        label:
          "open-loop sets, " +
          state.data.set_order.reduce(
            (n, id) => n + state.data.sets[id].methods.length,
            0
          ) +
          " method rows",
      },
      {
        value: qp ? qp.collisions + " / " + qp.n : "n/a",
        label: "ASP QP collisions in the 45-run proxy",
        tone: qp && qp.collisions === 0 ? "good" : "warn",
      },
      {
        value: String(closed.protocol75.runs),
        label:
          "75-run protocol: " +
          (closed.protocol75.executed ? "executed" : "not executed"),
        tone: closed.protocol75.executed ? "good" : "warn",
      },
    ];
    cards.forEach((card) => {
      const box = el("div", "stat-card");
      box.append(el("span", "value " + (card.tone || ""), card.value));
      box.append(el("span", "label", card.label));
      host.append(box);
    });
  }

  function renderTabs() {
    const host = $("set-tabs");
    if (!host) return;
    host.textContent = "";
    state.data.set_order.forEach((id) => {
      const set = state.data.sets[id];
      const button = el("button", "tab", set.short);
      button.type = "button";
      button.setAttribute("role", "button");
      button.setAttribute("aria-pressed", id === state.setId ? "true" : "false");
      if (id === state.setId) button.classList.add("active");
      button.addEventListener("click", () => {
        state.setId = id;
        renderTabs();
        renderSet();
      });
      host.append(button);
    });
  }

  function currentSet() {
    return state.data.sets[state.setId];
  }

  function sortedMethods() {
    const set = currentSet();
    return set.methods.slice().sort(SORTS[state.sort]);
  }

  function renderSetNote() {
    const host = $("set-note");
    if (!host) return;
    const set = currentSet();
    host.textContent =
      set.subtitle +
      ". " +
      set.note +
      " n = " +
      set.n +
      " scenario" +
      (set.n === 1 ? "" : "s") +
      ".";
  }

  function methodCell(method) {
    const td = el("td");
    const wrap = el("span", "method " + (method.key.indexOf("asp") === 0 ? "asp" : "baseline"));
    wrap.append(el("strong", "", method.label));
    const hint = METHOD_HINTS[method.key] || "";
    if (hint) wrap.append(el("small", "", hint));
    td.append(wrap);
    return td;
  }

  function renderMethods() {
    const set = currentSet();
    const body = $("method-table").querySelector("tbody");
    body.textContent = "";
    const methods = sortedMethods();
    methods.forEach((method) => {
      const row = el("tr");

      row.append(methodCell(method));

      const safe = cell("", "num");
      safe.append(el("strong", "", method.safe + " / " + method.n));
      safe.append(el("span", "sub", pct(method.safe_pct, 0) + " safe"));
      row.append(safe);

      const fixed = cell("", "num");
      if (method.unsafe) {
        fixed.append(el("strong", "", method.fixed + " / " + method.unsafe));
        fixed.append(el("span", "sub", pct(method.fixed_pct, 1)));
      } else {
        fixed.append(el("span", "muted", "n/a"));
      }
      row.append(fixed);

      const residual = cell("", "num");
      const collisionClass = method.collision_residual > 0 ? "bad" : "ok";
      residual.append(
        el(
          "strong",
          collisionClass,
          method.collision_residual + " / " + method.n
        )
      );
      residual.append(
        el(
          "span",
          "sub",
          pct(method.collision_residual_pct, 1) + " residual"
        )
      );
      row.append(residual);

      const oracle = cell("", "num");
      oracle.append(el("strong", "", method.oracle.toFixed(1)));
      const meter = el("span", "meter");
      const fill = el("i");
      fill.style.width = Math.max(0, Math.min(100, method.oracle)) + "%";
      meter.append(fill);
      meter.title = "Higher is better on the fixed rubric, not a safety verdict.";
      oracle.append(meter);
      row.append(oracle);

      row.append(cell(method.progress_m.toFixed(2) + " m", "num"));

      const l2 = cell("", "num");
      if (set.l2_meaningful && method.mean_l2 !== null) {
        l2.textContent = method.mean_l2.toFixed(2) + " m";
      } else {
        l2.append(el("span", "muted", "n/a"));
        l2.title = "Ground truth equals prediction; L2 is not meaningful.";
      }
      row.append(l2);

      row.append(cell(ms(method.p50), "num"));
      row.append(cell(ms(method.p95), "num"));

      body.append(row);
    });

    const legend = $("method-legend");
    if (legend) {
      legend.textContent =
        "Showing " +
        methods.length +
        " methods on " +
        set.n +
        " scenarios. ASP fix rate = newly fixed / initially unsafe. " +
        "Collision residual is a rule-level proxy. " +
        (set.l2_meaningful
          ? "L2 is the mean final-path error in metres."
          : "L2 is hidden because ground truth equals prediction.");
    }
  }

  function renderOracle() {
    const body = $("oracle-table").querySelector("tbody");
    body.textContent = "";
    sortedMethods().forEach((method) => {
      const neutral = method.neutral;
      const row = el("tr");
      row.append(methodCell(method));

      const rates = [
        ["collision_pct", "bad"],
        ["lane_pct", "bad"],
        ["speed_pct", "bad"],
        ["comfort_pct", "bad"],
      ];
      rates.forEach(([key, badClass]) => {
        const td = cell("", "num");
        const value = neutral[key];
        const span = el(
          "span",
          value > 0 ? badClass : "muted",
          pct(value, 1)
        );
        td.append(span);
        row.append(td);
      });

      row.append(cell(num(neutral.legality, 1), "num"));
      row.append(cell(num(neutral.clearance_m, 2) + " m", "num"));
      row.append(cell(num(neutral.progress_m, 2) + " m", "num"));
      row.append(cell(num(neutral.safety, 1), "num"));
      body.append(row);
    });
  }

  function renderClosedLoop() {
    const data = state.data.closed_loop;
    const banner = $("protocol75");
    banner.textContent = "";
    const protocol = data.protocol75;
    if (protocol.executed) {
      banner.append(el("strong", "", "75-run matrix: executed. "));
      banner.append(
        document.createTextNode(
          "Results are read from the same paired pipeline."
        )
      );
    } else {
      banner.append(el("strong", "", "75-run matrix: not executed. "));
      banner.append(document.createTextNode(protocol.note));
    }

    const body = $("closed-table").querySelector("tbody");
    body.textContent = "";
    data.engines.forEach((engine) => {
      const row = el("tr");
      row.append(cell(engine.label));
      const collisions = cell("", "num");
      collisions.append(
        el(
          "strong",
          engine.collisions === 0 ? "ok" : "bad",
          engine.collisions + " / " + engine.n
        )
      );
      row.append(collisions);
      row.append(cell(engine.completed + " / " + engine.n, "num"));
      row.append(cell(engine.ds.toFixed(1), "num"));
      row.append(cell(engine.sr_pct.toFixed(1) + "%", "num"));
      row.append(cell(engine.hm.toFixed(1), "num"));
      row.append(cell(engine.sim_km_mean.toFixed(3) + " km", "num"));
      body.append(row);
    });

    const pairsBody = $("closed-paired-table").querySelector("tbody");
    pairsBody.textContent = "";
    data.paired.forEach((pair) => {
      const row = el("tr");
      if (pair.significant) row.classList.add("sig-pair");
      const pairCell = el("td");
      pairCell.append(el("strong", "", pair.a_label + " vs " + pair.b_label));
      pairCell.append(el("span", "sub", "n = " + pair.n + ", discordant = " + pair.discordant));
      if (pair.significant) pairCell.append(el("span", "pill sig", "p < 0.05"));
      row.append(pairCell);
      row.append(cell(String(pair.b01), "num"));
      row.append(cell(String(pair.b10), "num"));
      row.append(cell(pFmt(pair.p), "num"));
      row.append(cell(delta(pair.sim_km, " km"), "num"));
      pairsBody.append(row);
    });

    const note = $("closed-note");
    note.textContent = data.note;
    const formula = $("closed-formula");
    formula.textContent = "Proxy definition: " + data.sr_hm_formula;
  }

  function renderProvenance() {
    const host = $("provenance");
    host.textContent = "";
    const artifacts = state.data.source_artifacts || [];
    const line = document.createElement("div");
    line.append(
      document.createTextNode(
        "Generated " +
          state.data.generated_at +
          " from " +
          artifacts.length +
          " frozen artifacts. Artifact git " +
          (state.data.git_sha || "unknown") +
          ". "
      )
    );
    host.append(line);
    const hashes = document.createElement("div");
    artifacts.forEach((artifact, index) => {
      if (index) hashes.append(document.createTextNode("  "));
      hashes.append(document.createTextNode(artifact.name + "="));
      hashes.append(el("span", "hash", artifact.sha256));
    });
    host.append(hashes);
  }

  function renderSet() {
    renderSetNote();
    renderMethods();
    renderOracle();
  }

  function bindControls() {
    const sort = $("sort-select");
    sort.value = state.sort;
    sort.addEventListener("change", () => {
      state.sort = sort.value;
      $("sort-hint").textContent = SORT_HINTS[state.sort];
      renderMethods();
      renderOracle();
    });
    $("sort-hint").textContent = SORT_HINTS[state.sort];


  }

  async function init() {
    const data = await resolveData();
    if (!data) {
      showError(
        "S38 cache not found. Run `python demo/build_s38_cache.py` from the asp-safety directory, then reload."
      );
      return;
    }
    state.data = data;
    state.setId = data.set_order[0];
    try {
      const params = new URLSearchParams(window.location.search);
      const requestedSet = params.get("set");
      if (requestedSet && data.sets[requestedSet]) {
        state.setId = requestedSet;
      }
      const requestedSort = params.get("sort");
      if (requestedSort && SORTS[requestedSort]) {
        state.sort = requestedSort;
      }
    } catch (error) {
      /* file:// and older browsers can refuse URLSearchParams; defaults stay. */
    }
    initHeadline();
    renderTabs();
    bindControls();
    renderSet();
    renderClosedLoop();
    renderProvenance();
  }

  init();
})();
