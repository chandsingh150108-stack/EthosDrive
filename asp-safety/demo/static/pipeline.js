(function () {
  const data = window.__ML_DATA__;
  if (!data) {
    document.getElementById("coverage-summary").textContent =
      "ml_data.js missing — run `python demo/build_ml_assets.py`.";
    return;
  }

  const pretty = (name) => String(name || "").replace(/_/g, " ");

  document.getElementById("cameras").src = data.cameras_image;
  document.getElementById("plan").src = data.plan_image;

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function renderRepair() {
    const repair = data.repair;
    const host = document.getElementById("repair");
    host.textContent = "";
    const initialSafe = repair.initial_safe;
    const postSafe = repair.post_safe;
    const outcome = initialSafe
      ? "already safe"
      : postSafe
        ? "fixed"
        : "residual";
    const stats = [
      ["Scene", String(data.scene)],
      ["Outcome", outcome],
      ["Initial", initialSafe ? "safe" : "unsafe"],
      ["Applied", String(repair.applied_n)],
      ["Residual", String(repair.residual.length)],
      ["Latency", `${repair.elapsed_ms} ms`],
      ["L2 before", `${repair.l2_before} m`],
      ["L2 after", `${repair.l2_after} m`],
    ];
    const grid = node("div", "stat-grid");
    for (const [key, value] of stats) {
      const card = node("div", "stat");
      card.append(node("span", "k", key));
      const valueNode = node("span", "v", value);
      if (key === "Outcome") {
        valueNode.className =
          "v " + (outcome === "residual" ? "badge-bad" : "badge-safe");
      }
      card.append(valueNode);
      grid.append(card);
    }
    host.append(grid);

    host.append(node("div", "note", "Initial findings"));
    const initial = node("div", "findings");
    if (!repair.initial.length) {
      initial.append(node("span", "finding ok", "none"));
    } else {
      for (const rule of repair.initial) {
        initial.append(node("span", "finding", pretty(rule)));
      }
    }
    host.append(initial);

    host.append(node("div", "note", "Applied correction groups"));
    const applied = node("div", "findings");
    const entries = Object.entries(repair.applied || {});
    if (!entries.length) {
      applied.append(node("span", "finding ok", "none"));
    } else {
      for (const [rule, count] of entries) {
        applied.append(node("span", "finding", `${pretty(rule)} ×${count}`));
      }
    }
    host.append(applied);

    const residual = node("div", "findings");
    if (!repair.residual.length) {
      residual.append(node("span", "finding ok", "residual: none"));
    } else {
      for (const rule of repair.residual) {
        residual.append(node("span", "finding", `residual: ${pretty(rule)}`));
      }
    }
    host.append(residual);
    host.append(
      node(
        "p",
        "note",
        "A safe repair may deliberately trade tracking accuracy for legality; " +
          "L2 is not the safety metric."
      )
    );
  }

  function renderHeatmap() {
    const summary = document.getElementById("coverage-summary");
    summary.textContent =
      `${data.heads_total} finding heads · ${data.heads_fired.length} fired ` +
      `across ${data.scenes.length} saved scenes · ${data.heads_silent_count} ` +
      "silent on these plans";
    const table = node("table", "heat");
    const thead = node("thead");
    const headerRow = node("tr");
    headerRow.append(node("th", "family", "Family"));
    for (const idx of data.scenes) headerRow.append(node("th", "", `S${idx}`));
    headerRow.append(node("th", "", "Σ"));
    thead.append(headerRow);
    table.append(thead);

    const tbody = node("tbody");
    for (const family of data.families) {
      const row = node("tr");
      const label = node("td", "family", family.label);
      label.append(node("small", "", String(family.heads.length)));
      row.append(label);
      let total = 0;
      family.per_scene.forEach((count, index) => {
        total += count;
        const cell = node(
          "td",
          count === 0 ? "h0" : count === 1 ? "h1" : "h2",
          count === 0 ? "" : String(count)
        );
        cell.title = `${family.label} · scene ${data.scenes[index]} · ${count} finding(s)`;
        row.append(cell);
      });
      row.append(node("td", "total", String(total)));
      tbody.append(row);
    }
    table.append(tbody);
    const host = document.getElementById("heatmap");
    host.textContent = "";
    host.append(table);
  }

  function renderHeads() {
    const host = document.getElementById("heads");
    host.textContent = "";
    for (const head of data.heads) {
      const cell = node("span", head.fired ? "head fired" : "head");
      cell.title = `${head.name} · ${head.family} · ${head.fired ? "fired" : "silent"}`;
      host.append(cell);
    }
    document.getElementById("heads-note").textContent =
      "Fired on at least one saved raw plan: " +
      data.heads_fired.map(pretty).join(", ") +
      ". The other heads are implemented and tested but did not fire on these " +
      "nuScenes contexts because the required facts (posted limits, lights, " +
      "intent, pedestrians, weather) are absent.";
  }

  function renderN1() {
    for (const key of ["active", "silent", "gated"]) {
      document.getElementById("n1-" + key).textContent =
        data.n1[key].join(" · ");
    }
  }

  renderRepair();
  renderHeatmap();
  renderHeads();
  renderN1();
})();
