(function () {
  const data = window.__ML_DATA__;
  if (!data) {
    const host = document.getElementById("repair");
    if (host) {
      host.textContent =
        "ml_data.js missing — run `python demo/build_ml_assets.py`.";
    }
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

  renderRepair();
})();
