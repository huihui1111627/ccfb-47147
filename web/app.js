/* BN-Lab dashboard — vanilla JS + hand-rolled SVG charts, no dependencies. */
(() => {
  "use strict";
  const D = window.BNLAB_DATA;
  if (!D) {
    document.body.insertAdjacentHTML("beforeend",
      '<p style="padding:40px;text-align:center">缺少 web/data.js，请先运行 <code>python run.py experiments</code></p>');
    return;
  }

  const MODE_COLORS = {
    independent: "#d62728",
    sync_all: "#2ca02c",
    sync_group: "#ff7f0e",
    accum_merge: "#9467bd",
    sync_accum: "#17becf",
    single: "#1f77b4",
  };
  const MODE_ORDER = ["independent", "sync_all", "sync_group", "accum_merge", "sync_accum", "single"];
  const PALETTE = ["#2b4c9e", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf",
    "#e9c46a", "#e377c2", "#7f7f7f", "#bcbd22"];
  const PART_LABEL = { uniform: "类别均匀", skew: "类别集中 k=1", iid: "iid 锚点", k1: "k=1", k2: "k=2", k4: "k=4" };
  const COMM_LABELS = {
    main_b8_uniform: "主网格 b=8 均匀 · 全卡同步",
    main_b8_skew: "主网格 b=8 集中 · 全卡同步",
    main_b8_skew_group4: "主网格 b=8 集中 · 4卡组同步",
    accum_b8_A4_skew_indep: "累积 b=8 A=4 集中 · 每小批独立",
    accum_b8_A4_skew_merge: "累积 b=8 A=4 集中 · 每卡合并统计",
    accum_b8_A4_skew_syncall: "累积 b=8 A=4 集中 · 每微步全卡同步",
    accum_b8_A4_skew_syncaccum: "累积 b=8 A=4 集中 · 全卡全累积合并",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));
  const pct = (x, d = 1) => (x == null || Number.isNaN(x)) ? "—" : (100 * x).toFixed(d) + "%";
  const pp = (x, d = 1) => (x == null || Number.isNaN(x)) ? "—" : (x >= 0 ? "+" : "") + x.toFixed(d) + " pp";
  const fmt = (x, d = 3) => (x == null || Number.isNaN(x)) ? "—" : Number(x).toFixed(d);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /* ------------------------------------------------------------ tooltip */
  const tooltip = document.createElement("div");
  tooltip.className = "chart-tooltip";
  document.body.appendChild(tooltip);
  function showTip(html, x, y) {
    tooltip.innerHTML = html;
    tooltip.style.display = "block";
    const r = tooltip.getBoundingClientRect();
    let tx = x + 14, ty = y + 14;
    if (tx + r.width > window.innerWidth - 8) tx = x - r.width - 14;
    if (ty + r.height > window.innerHeight - 8) ty = y - r.height - 14;
    tooltip.style.left = tx + "px";
    tooltip.style.top = ty + "px";
  }
  function hideTip() { tooltip.style.display = "none"; }

  /* ------------------------------------------------------------ svg helpers */
  const SVGNS = "http://www.w3.org/2000/svg";
  function svgEl(tag, attrs = {}, parent) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  function niceTicks(min, max, n = 5) {
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const step0 = span / n;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step * 0.5; v += step) ticks.push(Number(v.toFixed(10)));
    return { ticks, lo, hi, step };
  }

  /* Generic line chart.
     cfg: {height, categories:[strings] (optional), xLabel, yLabel, yFmt,
           series:[{name,color,points:[[x,y]...],width,dash,thin,hidden}],
           yDomain:[lo,hi], hlines:[{y,color,label,dash}]} */
  function lineChart(container, cfg) {
    container.innerHTML = "";
    const W = 960, H = cfg.height || 380;
    const M = { l: 62, r: 18, t: 18, b: cfg.categories ? 52 : 44 };
    const iw = W - M.l - M.r, ih = H - M.t - M.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);

    const allY = cfg.series.flatMap((s) => s.points.map((p) => p[1])).filter((v) => Number.isFinite(v));
    if (!allY.length) {
      const t = svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle",
        fill: "#9aa7c2", "font-size": 16 }, svg);
      t.textContent = "暂无数据";
      return { svg };
    }
    let yMin = cfg.yDomain ? cfg.yDomain[0] : Math.min(...allY);
    let yMax = cfg.yDomain ? cfg.yDomain[1] : Math.max(...allY);
    if (!cfg.yDomain) { const pad = (yMax - yMin || 1) * 0.08; yMin -= pad; yMax += pad; }
    const yt = niceTicks(yMin, yMax, 5);
    const yS = (v) => M.t + ih - ((v - yt.lo) / (yt.hi - yt.lo || 1)) * ih;

    let xS, xTicks;
    if (cfg.categories) {
      const n = cfg.categories.length;
      xS = (i) => M.l + (n === 1 ? iw / 2 : (i / (n - 1)) * iw);
      xTicks = cfg.categories.map((c, i) => ({ x: xS(i), label: c }));
    } else {
      const xs = cfg.series.flatMap((s) => s.points.map((p) => p[0]));
      const xMin = Math.min(...xs), xMax = Math.max(...xs);
      const xt = niceTicks(xMin, xMax, 8);
      xS = (v) => M.l + ((v - xt.lo) / (xt.hi - xt.lo || 1)) * iw;
      xTicks = xt.ticks.map((v) => ({ x: xS(v), label: cfg.xFmt ? cfg.xFmt(v) : String(v) }));
    }

    // grid + y axis
    const gGrid = svgEl("g", {}, svg);
    yt.ticks.forEach((v) => {
      const y = yS(v);
      svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, class: "grid-line" }, gGrid);
      const t = svgEl("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", class: "axis" }, gGrid);
      t.textContent = cfg.yFmt ? cfg.yFmt(v) : fmt(v, 2);
    });
    xTicks.forEach((tk) => {
      const t = svgEl("text", { x: tk.x, y: H - M.b + 18, "text-anchor": "middle", class: "axis" }, gGrid);
      t.textContent = tk.label;
    });
    // axis lines
    svgEl("line", { x1: M.l, x2: M.l, y1: M.t, y2: M.t + ih, stroke: "#cdd6e6" }, svg);
    svgEl("line", { x1: M.l, x2: W - M.r, y1: M.t + ih, y2: M.t + ih, stroke: "#cdd6e6" }, svg);
    if (cfg.xLabel) {
      const t = svgEl("text", { x: M.l + iw / 2, y: H - 6, "text-anchor": "middle", class: "axis" }, svg);
      t.textContent = cfg.xLabel;
    }
    if (cfg.yLabel) {
      const t = svgEl("text", { x: 16, y: M.t + ih / 2, "text-anchor": "middle", class: "axis",
        transform: `rotate(-90 16 ${M.t + ih / 2})` }, svg);
      t.textContent = cfg.yLabel;
    }
    // hlines
    (cfg.hlines || []).forEach((h) => {
      const y = yS(h.y);
      svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, stroke: h.color || "#888",
        "stroke-width": 1.4, "stroke-dasharray": "6 4", opacity: .8 }, svg);
      const t = svgEl("text", { x: W - M.r - 4, y: y - 5, "text-anchor": "end",
        fill: h.color || "#888", "font-size": 11, "font-family": "monospace" }, svg);
      t.textContent = h.label;
    });

    const seriesGroups = {};
    cfg.series.forEach((s, si) => {
      const g = svgEl("g", {}, svg);
      seriesGroups[s.name] = g;
      if (s.hidden) g.style.display = "none";
      const pts = s.points.map((p) => {
        const x = cfg.categories ? xS(p[0]) : xS(p[0]);
        return [x, yS(p[1])];
      });
      const d = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
      svgEl("path", { d, class: `series-line ${s.thin ? "thin" : s.bold ? "bold" : ""} ${s.dash ? "dash" : ""}`,
        stroke: s.color, opacity: s.opacity ?? 1 }, g);
      if (s.dots) pts.forEach((p) => svgEl("circle", { cx: p[0], cy: p[1], r: 2.6, fill: s.color, class: "hover-dot" }, g));
    });

    // hover overlay
    const hoverLine = svgEl("line", { y1: M.t, y2: M.t + ih, stroke: "#9aa7c2", "stroke-width": 1,
      "stroke-dasharray": "3 3", visibility: "hidden" }, svg);
    const hoverDots = cfg.series.map((s) => {
      const c = svgEl("circle", { r: 4, fill: s.color, stroke: "#fff", "stroke-width": 1.5, visibility: "hidden" }, svg);
      return { s, c };
    });
    const overlay = svgEl("rect", { x: M.l, y: M.t, width: iw, height: ih, fill: "transparent" }, svg);
    overlay.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const px = (ev.clientX - rect.left) / rect.width * W;
      // nearest category / x value
      let bestX, bestLabel;
      if (cfg.categories) {
        let bi = 0, bd = Infinity;
        cfg.categories.forEach((c, i) => { const d = Math.abs(xS(i) - px); if (d < bd) { bd = d; bi = i; } });
        bestX = bi; bestLabel = cfg.categories[bi];
        hoverLine.setAttribute("x1", xS(bi)); hoverLine.setAttribute("x2", xS(bi));
      } else {
        const xv = xtickValueAt(px);
        bestX = xv; bestLabel = cfg.xFmt ? cfg.xFmt(xv) : String(Number(xv.toFixed(3)));
        hoverLine.setAttribute("x1", xS(xv)); hoverLine.setAttribute("x2", xS(xv));
      }
      hoverLine.setAttribute("visibility", "visible");
      let html = `<b>${esc(cfg.xTipLabel || "x")}: ${esc(bestLabel)}</b>`;
      hoverDots.forEach(({ s, c }) => {
        if (seriesGroups[s.name].style.display === "none") { c.setAttribute("visibility", "hidden"); return; }
        let pt;
        if (cfg.categories) pt = s.points.find((p) => p[0] === bestX) || s.points[bestX];
        else {
          pt = nearestPoint(s.points, bestX);
        }
        if (!pt || !Number.isFinite(pt[1])) { c.setAttribute("visibility", "hidden"); return; }
        const cx = cfg.categories ? xS(pt[0]) : xS(pt[0]);
        c.setAttribute("cx", cx); c.setAttribute("cy", yS(pt[1])); c.setAttribute("visibility", "visible");
        html += `\n<span style="color:${s.color}">●</span> ${esc(s.name)}: <b>${cfg.yFmt ? cfg.yFmt(pt[1]) : fmt(pt[1], 4)}</b>`;
      });
      showTip(html, ev.clientX, ev.clientY);
    });
    overlay.addEventListener("mouseleave", () => { hideTip(); hoverLine.setAttribute("visibility", "hidden");
      hoverDots.forEach(({ c }) => c.setAttribute("visibility", "hidden")); });

    function xtickValueAt(px) {
      // invert linear scale using ticks domain approx via M mapping
      const xMin = Math.min(...cfg.series.flatMap((s) => s.points.map((p) => p[0])));
      const xMax = Math.max(...cfg.series.flatMap((s) => s.points.map((p) => p[0])));
      return xMin + ((px - M.l) / iw) * (xMax - xMin);
    }
    function nearestPoint(points, xv) {
      let best = points[0], bd = Infinity;
      for (const p of points) { const d = Math.abs(p[0] - xv); if (d < bd) { bd = d; best = p; } }
      return best;
    }

    // legend
    if (cfg.legend !== false) {
      const lg = document.createElement("div");
      lg.className = "chart-legend";
      cfg.series.forEach((s) => {
        const item = document.createElement("span");
        item.className = "lg" + (s.hidden ? " off" : "");
        item.innerHTML = `<span class="sw" style="background:${s.color}"></span>${esc(s.name)}`;
        item.addEventListener("click", () => {
          const off = seriesGroups[s.name].style.display === "none";
          seriesGroups[s.name].style.display = off ? "" : "none";
          item.classList.toggle("off", !off);
        });
        lg.appendChild(item);
      });
      container.appendChild(lg);
    }
    return { svg };
  }

  /* Grouped bar chart. cfg: {groups:[{label, bars:[{name,value,color}]}], yFmt, yLabel, height} */
  function barChart(container, cfg) {
    container.innerHTML = "";
    const W = 960, H = cfg.height || 360;
    const M = { l: 62, r: 18, t: 24, b: 56 };
    const iw = W - M.l - M.r, ih = H - M.t - M.b;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, container);
    const allV = cfg.groups.flatMap((g) => g.bars.map((b) => b.value)).filter((v) => Number.isFinite(v));
    let yMax = cfg.yMax != null ? cfg.yMax : Math.max(...allV) * 1.12;
    let yMin = cfg.yMin != null ? cfg.yMin : Math.min(0, Math.min(...allV));
    const yt = niceTicks(yMin, yMax, 5);
    const yS = (v) => M.t + ih - ((v - yt.lo) / (yt.hi - yt.lo || 1)) * ih;
    yt.ticks.forEach((v) => {
      const y = yS(v);
      svgEl("line", { x1: M.l, x2: W - M.r, y1: y, y2: y, class: "grid-line" }, svg);
      const t = svgEl("text", { x: M.l - 8, y: y + 4, "text-anchor": "end", class: "axis" }, svg);
      t.textContent = cfg.yFmt ? cfg.yFmt(v) : fmt(v, 2);
    });
    svgEl("line", { x1: M.l, x2: W - M.r, y1: yS(0), y2: yS(0), stroke: "#cdd6e6" }, svg);
    const nG = cfg.groups.length;
    const nB = Math.max(...cfg.groups.map((g) => g.bars.length));
    const groupW = iw / nG;
    const barW = Math.min(34, (groupW * 0.72) / nB);
    const clusterW = barW * nB;
    const legendNames = [];
    cfg.groups.forEach((g, gi) => {
      const gx = M.l + gi * groupW + groupW / 2;
      const t = svgEl("text", { x: gx, y: H - M.b + 18, "text-anchor": "middle", class: "axis" }, svg);
      t.textContent = g.label;
      g.bars.forEach((b, bi) => {
        if (!legendNames.includes(b.name)) legendNames.push(b.name);
        const bx = gx - clusterW / 2 + bi * barW + 1;
        const by = yS(Math.max(b.value, yt.lo));
        const bh = Math.max(1, yS(0) - by);
        const rect = svgEl("rect", { x: bx, y: by, width: barW - 2, height: bh,
          fill: b.color, class: "bar", opacity: .92 }, svg);
        rect.addEventListener("mousemove", (ev) => {
          showTip(`<b>${esc(g.label)}</b>\n<span style="color:${b.color}">●</span> ${esc(b.name)}: <b>${cfg.yFmt ? cfg.yFmt(b.value) : fmt(b.value, 4)}</b>`,
            ev.clientX, ev.clientY);
        });
        rect.addEventListener("mouseleave", hideTip);
      });
    });
    if (cfg.yLabel) {
      const t = svgEl("text", { x: 16, y: M.t + ih / 2, "text-anchor": "middle", class: "axis",
        transform: `rotate(-90 16 ${M.t + ih / 2})` }, svg);
      t.textContent = cfg.yLabel;
    }
    if (cfg.legend !== false) {
      const lg = document.createElement("div");
      lg.className = "chart-legend";
      legendNames.forEach((name, i) => {
        const color = (cfg.colorMap && cfg.colorMap[name]) || PALETTE[i % PALETTE.length];
        const item = document.createElement("span");
        item.className = "lg";
        item.innerHTML = `<span class="sw bar-sw" style="background:${color}"></span>${esc(name)}`;
        lg.appendChild(item);
      });
      container.appendChild(lg);
    }
  }

  /* ------------------------------------------------------------ data indexes */
  const runsById = Object.fromEntries(D.runs.map((r) => [r.id, r]));
  const runIndex = (grid, part, b, A, mode) =>
    D.runs.find((r) => r.grid === grid && r.partition === part && r.b === b &&
      (A == null || r.A === A) && r.mode === mode);

  /* ------------------------------------------------------------ 1. overview */
  function renderVerifyBadge() {
    const badge = $("#verifyBadge");
    badge.textContent = D.verification.all_passed ? "✅ 数值等价验收全部通过" : "❌ 存在等价性失败";
    badge.className = "verify-badge " + (D.verification.all_passed ? "pass" : "fail");
  }

  function renderVerifyCards() {
    const box = $("#verifyCards");
    box.innerHTML = "";
    D.verification.checks.forEach((c) => {
      const div = document.createElement("div");
      div.className = "vc";
      let detail = "";
      if (c.checks && c.checks.forward_output) {
        const f = c.checks.forward_output;
        detail = `forward max|Δ|=${f.max_abs.toExponential(2)} · grad-in max|Δ|=${c.checks.grad_input.max_abs.toExponential(2)}`;
      } else if (c.checks && c.checks.logits) {
        const L = c.checks.logits, a = c.checks.gradients_aggregate;
        detail = a
          ? `logits max|Δ|=${L.max_abs.toExponential(2)} · 梯度 relL2=${a.grad_rel_l2.toExponential(2)} · cos=${a.grad_cosine.toFixed(8)}`
          : `logits max|Δ|=${L.max_abs.toExponential(2)} · 梯度 worst max|Δ|=${(c.checks.gradients_worst || {}).max_abs != null ? c.checks.gradients_worst.max_abs.toExponential(2) : "n/a"}`;
      } else if (c.logits) {
        const a = c.gradients_aggregate;
        detail = a
          ? `logits max|Δ|=${c.logits.max_abs.toExponential(2)} · 梯度 relL2=${a.grad_rel_l2.toExponential(2)} · cos=${a.grad_cosine.toFixed(8)}`
          : `logits max|Δ|=${c.logits.max_abs.toExponential(2)}`;
      }
      div.innerHTML = `<span class="pill ${c.passed ? "pass" : "fail"}">${c.passed ? "PASS" : "FAIL"}</span>
        <div><div class="vname">${esc(c.name.replace(/_/g, " "))}</div>
        <div class="vdetail">${esc(detail)}</div></div>
        <span></span>`;
      box.appendChild(div);
    });
  }

  function renderMeta() {
    const m = D.meta, d = m.data;
    const rows = [
      ["生成时间", m.generated_at], ["运行 profile", m.profile + `（${m.elapsed_s}s）`],
      ["PyTorch / NumPy", `${m.torch_version} / ${m.numpy_version}`],
      ["平台 / CPU 核", `${m.platform} / ${m.cpu_count}`],
      ["仿真卡数 / 组大小", `${m.simulated_cards} / ${m.group_cards}`],
      ["合成数据", `${d.num_classes}类 ${d.image_size}×${d.image_size}×${d.channels}`],
      ["样本数 train/val/test", `${d.n_train} / ${d.n_val} / ${d.n_test}`],
      ["优化", `SGD mom=${m.settings.sgd_momentum} lr=${m.settings.lr} · BN momentum=${m.settings.momentum}`],
    ];
    $("#metaList").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(String(v))}</dd>`).join("");
    const v32 = D.verification.checks.find((c) => c.name.includes("float32") && c.name.includes("sync"));
    let concl = "";
    if (v32) {
      const a = v32.checks.gradients_aggregate;
      concl = a
        ? `同步方式（8卡×每卡8=64 全局批）的前向输出与梯度和单卡标准 BN 大批结果一致到浮点舍入范围：
         logits 最大绝对偏差 <b>${v32.checks.logits.max_abs.toExponential(2)}</b>，
         全部参数梯度相对 L2 误差 <b>${a.grad_rel_l2.toExponential(2)}</b>、余弦 <b>${a.grad_cosine.toFixed(10)}</b>；
         float64 下相对 L2 约 1e-15（逐位一致）。`
        : `同步方式 logits 最大偏差 <b>${v32.checks.logits.max_abs.toExponential(2)}</b>，
         梯度最大绝对偏差 <b>${(v32.checks.gradients_worst || {}).max_abs?.toExponential(2) || "n/a"}</b>。`;
    }
    $("#acceptanceSummary").innerHTML = concl;
  }

  function scenarioRows() {
    const rows = [];
    const addGroup = (title, defs) => {
      rows.push({ group: title });
      defs.forEach(([ridOrFind, label]) => {
        const r = typeof ridOrFind === "string" ? runsById[ridOrFind] : ridOrFind;
        if (r) rows.push({ r, label });
      });
    };
    const find = (grid, part, b, A, mode) => runIndex(grid, part, b, A, mode);
    addGroup("场景 A · 原题复现：N=8，每卡 b=8，A=1，类别均匀", [
      [find("main", "uniform", 8, 1, "independent"), "每卡独立统计"],
      [find("main", "uniform", 8, 1, "sync_all"), "全卡同步"],
      [find("main", "uniform", 8, 1, "sync_group"), "4卡组同步"],
      [find("main", "uniform", 8, 1, "single"), "单卡大批(同全局数据)"],
      ["anchor_iid_single64", "单卡 iid-batch64 锚点"],
    ]);
    addGroup("场景 B · 类别集中：N=8，b=8，A=1，每卡仅 1–2 类", [
      [find("main", "skew", 8, 1, "independent"), "每卡独立统计"],
      [find("main", "skew", 8, 1, "sync_all"), "全卡同步"],
      [find("main", "skew", 8, 1, "sync_group"), "4卡组同步"],
      [find("main", "skew", 8, 1, "single"), "单卡大批(同全局数据)"],
    ]);
    addGroup("场景 C · 梯度累积：N=8，b=8，A=4，类别集中", [
      [find("accum", "skew", 8, 4, "independent"), "每小批独立统计"],
      [find("accum", "skew", 8, 4, "accum_merge"), "每卡按累积步数合并"],
      [find("accum", "skew", 8, 4, "sync_all"), "每微步全卡同步"],
      [find("accum", "skew", 8, 4, "sync_accum"), "全卡+累积全合并"],
      [find("accum", "skew", 8, 4, "single"), "单卡大批 G=256"],
    ]);
    return rows;
  }

  function renderHeadlineTable() {
    const tb = $("#headlineTable").querySelector("tbody");
    tb.innerHTML = "";
    scenarioRows().forEach((row) => {
      if (row.group) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="12" style="text-align:left;background:#eaf0fc;font-weight:800;color:var(--brand);">${esc(row.group)}</td>`;
        tb.appendChild(tr);
        return;
      }
      const r = row.r;
      const devCls = (v) => v > 0.3 ? "num-bad" : v > 0.15 ? "num-mid" : "num-good";
      const tr = document.createElement("tr");
      tr.className = "clickable";
      tr.title = "点击查看层统计曲线";
      tr.addEventListener("click", () => selectTrajRun(r.id, true));
      tr.innerHTML = `
        <td style="text-align:left">${esc(row.label)}</td>
        <td style="text-align:left"><span class="pill" style="background:${MODE_COLORS[r.mode] || "#888"}1a;color:${MODE_COLORS[r.mode] || "#888"}">${esc(r.mode_label)}</span></td>
        <td>${r.b}</td><td>${r.A}</td>
        <td><b>${pct(r.val_acc, 2)}</b></td>
        <td>${pct(r.val_acc_recal, 2)}</td>
        <td class="${r.recal_recovery_pp >= 0 ? "num-good" : "num-bad"}">${pp(r.recal_recovery_pp)}</td>
        <td>${pct(r.test_acc, 2)}</td>
        <td class="${devCls(r.dev.dev_batch_var)}">${fmt(r.dev.dev_batch_var)}</td>
        <td class="${devCls(r.dev.dev_run_var)}">${fmt(r.dev.dev_run_var)}</td>
        <td>${(r.comm.stats_wire_bytes_per_step / 1024).toFixed(2)}</td>
        <td>${fmt(r.comm.comm_time_per_step_ms, 3)}</td>`;
      tb.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------ 2. accuracy */
  function accChartData() {
    const grid = $("#accGrid").value;
    const partSel = $("#accPartition").value;
    const metric = $("#accMetric").value;
    const valueOf = (r) => r[metric];
    const charts = [];

    if (grid === "main") {
      const parts = partSel === "all" ? ["uniform", "skew"] : [partSel];
      const bs = D.meta.settings.b_grid;
      const mainModes = ["independent", "sync_all", "sync_group", "single"];
      parts.forEach((part) => {
        const series = mainModes.map((m) => ({
          name: MODE_LABEL[m], color: MODE_COLORS[m],
          values: bs.map((b) => { const r = runIndex("main", part, b, 1, m); return r ? valueOf(r) * 100 : null; }),
        }));
        charts.push({ title: `主网格 A=1 · ${PART_LABEL[part]}（${$("#accMetric").selectedOptions[0].textContent}）`,
          categories: bs.map((b) => `b=${b}`), series });
      });
    } else if (grid === "accum") {
      const parts = partSel === "all" ? ["uniform", "skew"] : [partSel];
      const combos = [];
      D.runs.filter((r) => r.grid === "accum").forEach((r) => {
        const key = `${r.b}|${r.A}`;
        if (!combos.find((c) => c.key === key)) combos.push({ key, b: r.b, A: r.A });
      });
      combos.sort((a, b) => a.b - b.b || a.A - b.A);
      parts.forEach((part) => {
        const modes = ["independent", "accum_merge", "sync_all", "sync_accum", "single"];
        const series = modes.map((m) => ({
          name: MODE_LABEL[m], color: MODE_COLORS[m],
          values: combos.map((c) => { const r = runIndex("accum", part, c.b, c.A, m); return r ? valueOf(r) * 100 : null; }),
        }));
        charts.push({ title: `累积网格 · ${PART_LABEL[part]}（${$("#accMetric").selectedOptions[0].textContent}）`,
          categories: combos.map((c) => `b=${c.b},A=${c.A}`), series });
      });
    } else {
      // concentration: k = 1,2,4,10 at b=8, independent + sync_all
      const ks = [1, 2, 4, 10];
      const findK = (k, mode) => {
        if (k === 1) return runIndex("main", "skew", 8, 1, mode);
        if (k === 10) return runIndex("main", "uniform", 8, 1, mode);
        return D.runs.find((r) => r.grid === "concentration" && r.k === k && r.mode === mode);
      };
      const series = ["independent", "sync_all"].map((m) => ({
        name: MODE_LABEL[m], color: MODE_COLORS[m],
        values: ks.map((k) => { const r = findK(k, m); return r ? valueOf(r) * 100 : null; }),
      }));
      charts.push({ title: `类别集中度扫描 b=8（${$("#accMetric").selectedOptions[0].textContent}）`,
        categories: ks.map((k) => `每卡${k}类`), series });
    }
    return charts;
  }
  const MODE_LABEL = {
    independent: "每卡独立", sync_all: "全卡同步", sync_group: "4卡组同步",
    accum_merge: "累积合并(每卡)", sync_accum: "全卡+累积合并", single: "单卡大批",
  };

  function renderAccChart() {
    const box = $("#accChart");
    box.innerHTML = "";
    const charts = accChartData();
    charts.forEach((ch) => {
      const cap = document.createElement("div");
      cap.style.cssText = "font-weight:700;margin:4px 0 2px;color:var(--ink)";
      cap.textContent = ch.title;
      box.appendChild(cap);
      const div = document.createElement("div");
      box.appendChild(div);
      barChart(div, {
        groups: ch.categories.map((cat, i) => ({
          label: cat,
          bars: ch.series.map((s) => ({ name: s.name, value: s.values[i], color: s.color })),
        })),
        yFmt: (v) => v.toFixed(0) + "%", yLabel: "精度 (%)", height: 380, yMax: 100,
      });
    });
    $("#accChartHint").textContent = `共 ${D.runs.filter((r) => r.grid !== "anchor").length} 个训练运行；柱顶悬停查看数值，图例可点击显隐。`;
  }

  function renderRunsTable() {
    const tb = $("#runsTable").querySelector("tbody");
    tb.innerHTML = "";
    const sorted = [...D.runs].sort((a, b) =>
      (a.grid + a.partition + String(a.b) + String(a.A) + a.mode).localeCompare(
        b.grid + b.partition + String(b.b) + String(b.A) + b.mode));
    sorted.forEach((r) => {
      const tr = document.createElement("tr");
      tr.className = "clickable";
      tr.addEventListener("click", () => selectTrajRun(r.id, true));
      const devCls = (v) => v > 0.3 ? "num-bad" : v > 0.15 ? "num-mid" : "num-good";
      tr.innerHTML = `<td style="text-align:left;font-family:var(--mono);font-size:11px">${esc(r.id)}</td>
        <td>${r.grid}</td><td>${esc(PART_LABEL[r.partition] || r.partition)} (k=${r.k})</td>
        <td style="text-align:left"><span class="pill" style="background:${MODE_COLORS[r.mode] || "#888"}1a;color:${MODE_COLORS[r.mode] || "#888"}">${esc(r.mode_label)}</span></td>
        <td>${r.b}</td><td>${r.A}</td><td>${r.steps}</td>
        <td><b>${pct(r.val_acc, 1)}</b></td><td>${pct(r.val_acc_recal, 1)}</td>
        <td class="${r.recal_recovery_pp >= 0 ? "num-good" : "num-bad"}">${pp(r.recal_recovery_pp, 1)}</td>
        <td>${pct(r.test_acc, 1)}</td>
        <td class="${devCls(r.dev.dev_batch_var)}">${fmt(r.dev.dev_batch_var, 2)}/${fmt(r.dev.dev_run_var, 2)}</td>
        <td>${r.train_wall_s.toFixed(1)}</td>`;
      tb.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------ 3. deviation */
  let devView = "b";
  function studyRec(axis, kw) {
    return D.study.records.find((r) => r.axis === axis && Object.entries(kw).every(([k, v]) => r[k] === v));
  }
  function renderDevChart() {
    const metricSel = $("#devMetric").value; // "dv" | "dmu"
    const metric = metricSel === "dv" ? "dv_mean" : "dmu_mean"; // study record fields
    const yFmt = (v) => v.toFixed(2);
    const series = [];
    if (devView === "b") {
      const bs = D.meta.settings.b_grid;
      const mk = (name, color, recs) => ({
        name, color,
        points: bs.map((b) => { const r = recs.find((x) => x.b === b); return [b, r ? r[metric] : null]; })
          .filter((p) => p[1] != null),
        dots: true,
      });
      series.push(mk("独立·均匀 k=10", "#1f77b4",
        D.study.records.filter((r) => r.axis === "batch" && r.scope === "independent" && r.k === 10)));
      series.push(mk("独立·集中 k=1", "#d62728",
        D.study.records.filter((r) => r.axis === "batch" && r.scope === "independent" && r.k === 1)));
      series.push(mk("组同步4卡·集中 k=1", "#ff7f0e",
        D.study.records.filter((r) => r.axis === "batch" && r.scope === "sync_group" && r.k === 1)));
      series.push(mk("全卡同步·集中 k=1", "#2ca02c",
        D.study.records.filter((r) => r.axis === "batch" && r.scope === "sync_all" && r.k === 1)));
      series.push(mk("全卡同步·均匀 k=10", "#17becf",
        D.study.records.filter((r) => r.axis === "batch" && r.scope === "sync_all" && r.k === 10)));
      lineChart($("#devChart"), {
        series, xLabel: "每卡样本数 b（A=1，N=8）", yLabel: metric === "dv_mean" ? "方差相对 RMSE" : "均值归一化 RMSE",
        yFmt, height: 420, xFmt: (v) => String(v), yDomain: [0, 0.62],
      });
    } else if (devView === "k") {
      const ks = [1, 2, 4, 10];
      const mk = (name, color, scope) => ({
        name, color, dots: true,
        points: ks.map((k, i) => { const r = studyRec("batch", { b: 8, k, scope }); return [i, r ? r[metric] : null]; })
          .filter((p) => p[1] != null),
      });
      lineChart($("#devChart"), {
        categories: ks.map((k) => `k=${k}`),
        series: [mk("每卡独立统计", "#d62728", "independent"),
          mk("4卡组同步", "#ff7f0e", "sync_group"),
          mk("全卡同步", "#2ca02c", "sync_all")],
        xLabel: "每卡可采样的类别数 k（b=8；k=10 即全部类别/均匀）", yLabel: metric === "dv_mean" ? "方差相对 RMSE" : "均值归一化 RMSE",
        yFmt, height: 420, yDomain: [0, 0.62],
      });
    } else {
      const As = [1, 2, 4];
      const pt = (k, A, scope) => {
        if (A === 1) return studyRec("batch", { b: 8, k, scope: scope === "accum_merge" ? "independent" : scope === "sync_accum" ? "sync_all" : scope });
        return studyRec("accum", { b: 8, k, A, scope });
      };
      const mk = (name, color, k, scope) => ({
        name, color, dots: true,
        points: As.map((A, i) => { const r = pt(k, A, scope); return [i, r ? r[metric] : null]; }).filter((p) => p[1] != null),
      });
      lineChart($("#devChart"), {
        categories: As.map((A) => `A=${A}`),
        series: [
          mk("独立·集中 k1（按小批）", "#d62728", 1, "independent"),
          mk("累积合并·集中 k1", "#9467bd", 1, "accum_merge"),
          mk("全卡全合并·集中 k1", "#17becf", 1, "sync_accum"),
          mk("独立·均匀 k10（按小批）", "#1f77b4", 10, "independent"),
          mk("累积合并·均匀 k10", "#2ca02c", 10, "accum_merge"),
          mk("全卡全合并·均匀 k10", "#00a6a6", 10, "sync_accum"),
        ],
        xLabel: "梯度累积步数 A（每卡 b=8）", yLabel: metric === "dv_mean" ? "方差相对 RMSE" : "均值归一化 RMSE",
        yFmt, height: 420, yDomain: [0, 0.62],
      });
    }
    renderDevKeyNumbers(metric);
    renderFinalDevTable();
  }

  function renderDevKeyNumbers(metric) {
    const t = D.study_trends;
    const get = (arr, key, val) => { const x = arr.find((r) => r[key] === val); return x ? x[metric === "dv_mean" ? "dv" : "dmu"] : null; };
    const kn = (v, label, cls) => `<div class="kn"><div class="kv ${cls || ""}">${v == null ? "—" : Number(v).toFixed(3)}</div><div class="kl">${label}</div></div>`;
    $("#devKeyNumbers").innerHTML = [
      kn(get(t.indep_uniform_vs_b, "b", 2), "均匀·独立 b=2 偏差"),
      kn(get(t.indep_uniform_vs_b, "b", 8), "均匀·独立 b=8 偏差"),
      kn(get(t.indep_uniform_vs_b, "b", 64), "均匀·独立 b=64 偏差"),
      kn(get(t.indep_skew_vs_b, "b", 8), "集中 k1·独立 b=8（系统性偏差）", "num-bad"),
      kn(get(t.sync_all_skew_vs_b, "b", 8), "集中 k1·全卡同步 b=8", "num-good"),
      kn(get(t.concentration_at_b8, "k", 10), "b=8·k=10 均匀"),
      kn(get(t.concentration_at_b8, "k", 1), "b=8·k=1 最集中", "num-bad"),
    ].join("");
  }

  function renderFinalDevTable() {
    const tb = $("#finalDevTable").querySelector("tbody");
    tb.innerHTML = "";
    [...D.runs].sort((a, b) => b.dev.dev_run_var - a.dev.dev_run_var).forEach((r) => {
      const cls = (v) => v > 0.3 ? "num-bad" : v > 0.15 ? "num-mid" : "num-good";
      const tr = document.createElement("tr");
      tr.className = "clickable";
      tr.addEventListener("click", () => selectTrajRun(r.id, true));
      tr.innerHTML = `<td style="text-align:left;font-family:var(--mono);font-size:11px">${esc(r.id)}</td>
        <td style="text-align:left">${esc(r.mode_label)}</td><td>${esc(PART_LABEL[r.partition] || r.partition)}</td>
        <td>${r.b}/${r.A}</td>
        <td class="${cls(r.dev.dev_run_mu)}">${fmt(r.dev.dev_run_mu)}</td>
        <td class="${cls(r.dev.dev_run_var)}">${fmt(r.dev.dev_run_var)}</td>
        <td class="${cls(r.dev.dev_batch_mu)}">${fmt(r.dev.dev_batch_mu)}</td>
        <td class="${cls(r.dev.dev_batch_var)}">${fmt(r.dev.dev_batch_var)}</td>`;
      tb.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------ 4. trajectory */
  function initTrajSelect() {
    const sel = $("#trajRun");
    const groups = {};
    D.runs.forEach((r) => {
      const g = r.family || r.grid;
      (groups[g] ||= []).push(r);
    });
    const groupLabel = (g) => ({
      main: "主网格 A=1（b 扫描 × 均匀/集中 × 方式）",
      concentration: "类别集中度 b=8",
      accum: "梯度累积网格",
      anchor_iid64: "单卡 iid-64 锚点",
    })[g] || g;
    Object.entries(groups).forEach(([g, rs]) => {
      const og = document.createElement("optgroup");
      og.label = groupLabel(g);
      rs.forEach((r) => {
        const o = document.createElement("option");
        o.value = r.id;
        const hasDev = D.trajectories[r.id] && D.trajectories[r.id].dev_steps && D.trajectories[r.id].dev_steps.length;
        o.textContent = `${r.id} | ${r.mode_label} | ${PART_LABEL[r.partition] || r.partition} k${r.k} b${r.b} A${r.A}${hasDev ? " ★偏差" : ""}`;
        og.appendChild(o);
      });
      sel.appendChild(og);
    });
    // Default: headline skew b=8 independent if present
    const def = runIndex("main", "skew", 8, 1, "independent");
    if (def) sel.value = def.id;
    sel.addEventListener("change", renderTrajectory);
    $("#trajLayer").addEventListener("change", renderTrajectory);
    $("#trajStat").addEventListener("change", () => {
      $("#trajDevMetricWrap").style.display = $("#trajStat").value === "dev" ? "" : "none";
      renderTrajectory();
    });
    $("#trajDevMetric").addEventListener("change", renderTrajectory);
    $("#trajShowAll").addEventListener("change", renderTrajectory);
  }

  function selectTrajRun(id, scroll) {
    const sel = $("#trajRun");
    if (D.trajectories[id]) sel.value = id;
    renderTrajectory();
    if (scroll) document.getElementById("trajectory").scrollIntoView({ behavior: "smooth" });
  }

  function renderTrajectory() {
    const id = $("#trajRun").value;
    const r = runsById[id];
    const traj = D.trajectories[id];
    const layer = $("#trajLayer").value;
    const stat = $("#trajStat").value;
    const showAll = $("#trajShowAll").checked;
    const box = $("#trajChart");
    $("#trajRunInfo").innerHTML = r ? `
      <span><b>${esc(r.id)}</b></span>
      <span>方式：<b>${esc(r.mode_label)}</b>（${esc(r.scope_desc)}）</span>
      <span>划分：<b>${esc(PART_LABEL[r.partition] || r.partition)}</b> k=${r.k}</span>
      <span>b=<b>${r.b}</b> A=<b>${r.A}</b> 步数=<b>${r.steps}</b></span>
      <span>验证精度 <b>${pct(r.val_acc, 2)}</b>（卡间 std ${r.val_acc_std.toFixed(3)}）</span>
      <span>重估计后 <b>${pct(r.val_acc_recal, 2)}</b>（${pp(r.recal_recovery_pp)}）</span>
      <span>墙钟 <b>${r.train_wall_s.toFixed(1)}s</b> / 中位步 ${r.median_step_ms.toFixed(1)}ms</span>` : "";
    if (!traj || !traj.layers || !traj.layers[layer]) {
      box.innerHTML = `<p style="padding:30px;text-align:center;color:var(--ink-soft)">该运行没有可用的轨迹数据。</p>`;
      return;
    }
    const modeColor = MODE_COLORS[r.mode] || "#2b4c9e";

    if (stat === "dev") {
      const dm = $("#trajDevMetric").value;
      const series = (traj.dev && traj.dev[layer] && traj.dev[layer][dm]) ? [{
        name: { dev_run_var: "滑动方差偏差", dev_batch_var: "批方差偏差", dev_run_mu: "滑动均值偏差", dev_batch_mu: "批均值偏差" }[dm],
        color: "#c0392b", bold: true, dots: true,
        points: traj.dev_steps.map((s, i) => [s, traj.dev[layer][dm][i]]),
      }] : [];
      if (!series.length) {
        box.innerHTML = `<p style="padding:30px;text-align:center;color:var(--ink-soft)">该运行未记录逐步 oracle 偏差（仅 b=8 等展示运行以 oracle_every 记录）。
          可在③的研究曲线查看汇总偏差，或选择带 ★ 的运行。</p>`;
        return;
      }
      lineChart(box, { series, categories: null, xLabel: "训练步", yLabel: "归一化偏差", yFmt: (v) => v.toFixed(2), height: 420 });
      return;
    }

    const dataArr = traj.layers[layer][stat]; // [time][owner-or-group]
    const steps = traj.steps;
    const isRunning = stat.startsWith("r_");
    const nLines = dataArr[0] ? dataArr[0].length : 1;
    const series = [];
    const oracleKey = stat === "r_var" || stat === "g_var" ? "var_mean" : "mu_rms";
    const oracleVal = r.oracle_agg[layer][oracleKey];

    if (showAll && nLines > 1) {
      for (let o = 0; o < nLines; o++) {
        const shade = nLines === 1 ? modeColor : PALETTE[o % PALETTE.length];
        series.push({
          name: `${isRunning ? "owner" : "group"} ${o + 1}`,
          color: shade, thin: true,
          points: steps.map((s, t) => [s, dataArr[t][o]]).filter((p) => Number.isFinite(p[1])),
        });
      }
    } else {
      const avg = steps.map((s, t) => {
        const vals = dataArr[t];
        return [s, vals.reduce((a, b) => a + b, 0) / vals.length];
      });
      series.push({ name: `跨${isRunning ? "owner" : "组"}均值`, color: modeColor, bold: true, dots: false, points: avg });
    }
    const hlines = [{ y: oracleVal, color: "#555", dash: true, label: `全量训练 oracle 终值 ${oracleVal.toFixed(3)}` }];
    lineChart(box, {
      series, hlines, xLabel: "训练步",
      yLabel: stat.includes("var") ? "方差（通道平均）" : "均值 RMS（通道）",
      yFmt: (v) => v.toFixed(2), height: 420,
    });
  }

  /* ------------------------------------------------------------ 5. comm */
  function renderCommCharts() {
    const icKey = $("#icSelect").value;
    const v = parseFloat($("#valuePerMs").value) || 0;
    const ic = D.breakeven[icKey];

    // comm bytes bars (headline scenarios)
    const keys = Object.keys(D.comm_headline);
    const COMM_SHORT = {
      main_b8_uniform: "b8·均匀", main_b8_skew: "b8·集中", main_b8_skew_group4: "b8·4卡组",
      accum_b8_A4_skew_indep: "A4·独立", accum_b8_A4_skew_merge: "A4·累积合并",
      accum_b8_A4_skew_syncall: "A4·微步同步", accum_b8_A4_skew_syncaccum: "A4·全合并",
    };
    barChart($("#commChart"), {
      groups: keys.map((k) => {
        const c = D.comm_headline[k];
        const color = MODE_COLORS[c.mode] || "#888";
        return { label: COMM_SHORT[k] || k,
          bars: [{ name: "统计同步 ring 线上流量 (KiB/步)", value: c.stats_wire_bytes_per_step / 1024, color }] };
      }),
      yFmt: (x) => x.toFixed(0), yLabel: "KiB / 优化步", height: 380, legend: false,
    });

    // time model vs b (skew rows)
    const rows = ic.rows.filter((r) => r.partition === "skew").sort((a, b) => a.per_card_batch - b.per_card_batch);
    barChart($("#timeChart"), {
      groups: rows.map((r) => ({
        label: `b=${r.per_card_batch}`,
        bars: [
          { name: "每卡计算 ms/步", value: r.compute_ms, color: "#2b4c9e" },
          { name: "统计同步 ms/步(额外)", value: r.d_time_ms, color: "#d62728" },
        ],
      })),
      yFmt: (x) => x.toFixed(1), yLabel: "ms / 每卡每步", height: 360,
      colorMap: { "每卡计算 ms/步": "#2b4c9e", "统计同步 ms/步(额外)": "#d62728" },
    });

    // breakeven gain lines
    const mkGain = (part, color) => ({
      name: `同步-独立 精度增益 · ${PART_LABEL[part]}`, color, bold: true, dots: true,
      points: ic.rows.filter((r) => r.partition === part)
        .sort((a, b) => a.per_card_batch - b.per_card_batch)
        .map((r, i) => [i, r.d_acc_sync_all_pp]),
    });
    const cats = [...new Set(ic.rows.map((r) => r.per_card_batch))].sort((a, b) => a - b).map((b) => `b=${b}`);
    lineChart($("#breakevenChart"), {
      categories: cats,
      series: [mkGain("uniform", "#1f77b4"), mkGain("skew", "#d62728")],
      hlines: [
        { y: 0.5, color: "#2ca02c", label: "质量阈值 +0.5pp（阈值卡见下）" },
      ],
      yDomain: [0, 60],
      yLabel: "sync_all − independent 验证精度 (pp)", yFmt: (x) => x.toFixed(0), height: 400,
    });

    // threshold cards (recompute utility with user v)
    const card = (title, bVal, sub, cls) => `<div class="tc"><h4>${title}</h4>
      <div class="big ${cls || ""}">${bVal == null ? "—" : "b ≤ " + bVal}</div><div class="sub">${sub}</div></div>`;
    const th = (part) => {
      const rs = ic.rows.filter((r) => r.partition === part).sort((a, b) => a.per_card_batch - b.per_card_batch);
      const cross = (pred) => { let t = null; for (const r of rs) { if (pred(r)) t = r.per_card_batch; else break; } return t; };
      const q05 = cross((r) => r.d_acc_sync_all_pp >= 0.5);
      const q1 = cross((r) => r.d_acc_sync_all_pp >= 1.0);
      const util = cross((r) => r.d_acc_sync_all_pp >= v * r.d_time_ms);
      return { q05, q1, util };
    };
    const tu = th("uniform"), ts = th("skew");
    $("#thresholdCards").innerHTML =
      card("均匀划分 · 0.5pp 收益阈值", tu.q05, "b 超过该值后，同步相对独立统计的精度收益不足 0.5pp") +
      card("均匀划分 · 效用阈值 v=" + v + " pp/ms", tu.util, `判据 Δ精度 ≥ ${v}×Δ耗时；${ic.interconnect_label}`) +
      card("集中划分 · 0.5pp 收益阈值", ts.q05, "类别集中时系统性统计偏差大，全 b 范围同步都显著占优", "num-bad") +
      card("集中划分 · 效用阈值", ts.util, "即使 b=64，每卡只看少数类时独立统计仍严重偏置", "num-bad");

    // comm detail table
    const tb = $("#commTable").querySelector("tbody");
    tb.innerHTML = "";
    Object.entries(D.comm_headline).forEach(([k, c]) => {
      const rounds = c.per_layer.reduce((a, l) => a + l.rounds_per_step, 0);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td style="text-align:left">${esc(COMM_LABELS[k] || k)}</td>
        <td style="text-align:left">${esc(MODE_LABEL[c.mode] || c.mode)}</td>
        <td>${rounds}</td>
        <td>${c.stats_payload_bytes_per_step}</td>
        <td>${(c.stats_wire_bytes_per_step / 1024).toFixed(2)}</td>
        <td>${(c.stats_wire_bytes_total / 1024 / 1024).toFixed(3)}</td>
        <td>${c.comm_time_per_step_ms.toFixed(3)}</td>
        <td>${(c.gradient_wire_bytes_per_step_context / 1024).toFixed(0)}</td>`;
      tb.appendChild(tr);
    });
  }

  /* ------------------------------------------------------------ 6. findings */
  function renderFindings() {
    $("#findingsList").innerHTML = D.findings.map((f) => `<li>${esc(f)}</li>`).join("");
  }

  /* ------------------------------------------------------------ nav highlight */
  function initNav() {
    const items = $$(".nav-item");
    const secs = items.map((a) => document.querySelector(a.getAttribute("href")));
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) {
          items.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
        }
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    secs.forEach((s) => s && obs.observe(s));
  }

  /* ------------------------------------------------------------ init */
  function init() {
    renderVerifyBadge();
    renderVerifyCards();
    renderMeta();
    renderHeadlineTable();
    renderAccChart();
    renderRunsTable();
    renderDevChart();
    initTrajSelect();
    renderTrajectory();
    renderCommCharts();
    renderFindings();
    initNav();

    ["#accGrid", "#accPartition", "#accMetric"].forEach((s) =>
      $(s).addEventListener("change", renderAccChart));
    $$("#devViewBtns .btn").forEach((b) => b.addEventListener("click", () => {
      $$("#devViewBtns .btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      devView = b.dataset.view;
      renderDevChart();
    }));
    $("#devMetric").addEventListener("change", renderDevChart);
    $("#icSelect").addEventListener("change", renderCommCharts);
    $("#valuePerMs").addEventListener("input", renderCommCharts);
    window.addEventListener("resize", hideTip);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
