"use strict";

const SERIES = ["--series-1", "--series-2", "--series-3"];

const SPEED_METRICS = [
  { key: "pp_d0", title: "Prefill, depth 0", unit: "tokens/s, ~1k-token prompt", get: (r) => r.speed?.d0?.prefill_tps, digits: 0 },
  { key: "pp_d32k", title: "Prefill, depth 32k", unit: "tokens/s, ~32k-token prompt", get: (r) => r.speed?.d32k?.prefill_tps, digits: 0 },
  { key: "tg_d0", title: "Decode, depth 0", unit: "tokens/s, one request", get: (r) => r.speed?.d0?.decode_tps, digits: 1 },
  { key: "tg_d32k", title: "Decode, depth 32k", unit: "tokens/s, one request after a 32k prompt", get: (r) => r.speed?.d32k?.decode_tps, digits: 1 },
  { key: "tg_all", title: "Decode, all slots", unit: "tokens/s summed over concurrent requests", get: (r) => r.speed?.concurrent?.aggregate_tps, digits: 1, note: (r) => r.speed?.concurrent ? `${r.speed.concurrent.concurrency} at once` : "", missing: () => "one slot only" },
];

const QUALITY_METRICS = [
  { key: "sacb", title: "SACB resolved", unit: "% of tasks, agentic bug fixing, 64k context", get: (r) => pct(r.sacb?.score), ci: (r) => pct(r.sacb?.ci95), digits: 1, n: (r) => r.sacb?.completed, suite: "sacb" },
  { key: "hep", title: "HumanEval+ pass@1", unit: "% of 164 problems", get: (r) => pct(r.humanevalplus?.score), ci: (r) => pct(r.humanevalplus?.ci95), digits: 1, n: (r) => r.humanevalplus?.completed, suite: "humanevalplus" },
  { key: "hle", title: "Humanity's Last Exam", unit: "% correct on the fixed text-only sample", get: (r) => pct(r.hle?.accuracy), ci: (r) => pct(r.hle?.ci95), digits: 1, n: (r) => r.hle?.judged, suite: "hle" },
];

const state = {
  data: null,
  profile: "full",
  view: "latest",
  models: new Set(),
  engines: new Set(),
  experimental: true,
  sort: { key: "model", dir: 1 },
  open: new Set(),
};

function pct(v) { return v == null ? null : v * 100; }

function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function svgEl(tag, attrs, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null) continue;
    node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function cssVar(name) {
  return getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(name).trim();
}

function fmt(v, digits) {
  if (v == null || Number.isNaN(v)) return "—";
  return v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function modelIndex(key) {
  return state.data.models.findIndex((m) => m.key === key);
}

function modelColor(key) {
  const i = modelIndex(key);
  return cssVar(SERIES[i] || "--text-muted");
}

function engineLabel(id) {
  return state.data.engines.find((e) => e.id === id)?.label || id;
}

function coverage(r) {
  return Object.values(r.status || {}).filter((v) => v && v !== "skipped").length;
}

function runOrder(r) {
  return [r.finished_at || "", Number(r.run?.id || 0)];
}

function suiteStatus(s) {
  if (!s || s === "skipped") return "skipped";
  if (s === "ok") return "ok";
  if (s === "partial") return "partial";
  return "failed";
}

function isUnsupported(r) {
  return state.data.unsupported.some((u) => u.model === r.model.key && u.engine === r.engine.id);
}

function selectedResults() {
  const rs = state.data.results.filter(
    (r) =>
      !isUnsupported(r) &&
      (r.profile || "full") === state.profile &&
      state.models.has(r.model.key) &&
      state.engines.has(r.engine.id) &&
      (state.experimental || !r.model.experimental)
  );
  if (state.view === "all") return rs;
  const latest = new Map();
  for (const r of rs) {
    const k = `${r.model.key}__${r.engine.id}`;
    const cur = latest.get(k);
    if (!cur || coverage(r) > coverage(cur) || (coverage(r) === coverage(cur) && runOrder(r) > runOrder(cur))) {
      latest.set(k, r);
    }
  }
  return [...latest.values()];
}

function orderedPairs(rows) {
  const eOrder = new Map(state.data.engines.map((e, i) => [e.id, i]));
  return rows.slice().sort((a, b) =>
    modelIndex(a.model.key) - modelIndex(b.model.key) ||
    (eOrder.get(a.engine.id) ?? 99) - (eOrder.get(b.engine.id) ?? 99) ||
    (runOrder(a) < runOrder(b) ? 1 : -1)
  );
}

const tooltip = () => document.getElementById("tooltip");

function showTip(evt, lines) {
  const t = tooltip();
  t.replaceChildren(...lines);
  t.hidden = false;
  const pad = 14;
  const rect = t.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - pad;
  t.style.left = `${x}px`;
  t.style.top = `${y}px`;
}

function hideTip() { tooltip().hidden = true; }

function niceMax(v) {
  if (!v || v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function legend(modelKeys) {
  if (modelKeys.length < 2) return null;
  return el("div", { class: "legend" }, modelKeys.map((k) =>
    el("span", {}, el("i", { style: `background:${modelColor(k)}` }), state.data.models[modelIndex(k)].label)));
}

function barChart(metric, rows, maxFixed) {
  const card = el("div", { class: "card" }, el("h3", {}, metric.title), el("div", { class: "unit" }, metric.unit));
  const pairs = orderedPairs(rows);
  const modelKeys = [...new Set(pairs.map((r) => r.model.key))];
  const lg = legend(modelKeys);
  if (lg) card.append(lg);
  const items = pairs.map((r) => ({ r, v: metric.get(r), ci: metric.ci ? metric.ci(r) : null }));
  if (!items.some((it) => it.v != null)) {
    card.append(el("div", { class: "empty" }, "No results for this metric in the current selection."));
    return card;
  }
  const max = maxFixed || niceMax(Math.max(...items.map((it) => (it.v || 0) + (it.ci || 0))));
  const labelW = 196, valueW = 64, rowH = 26, groupH = 22, barH = 14, W = 640;
  const plotW = W - labelW - valueW;
  let y = 4;
  const body = [];
  let lastModel = null;
  for (const it of items) {
    if (modelKeys.length > 1 && it.r.model.key !== lastModel) {
      body.push(svgEl("text", { x: 0, y: y + 15, class: "grouplabel" }, it.r.model.label));
      y += groupH;
      lastModel = it.r.model.key;
    }
    const cy = y + rowH / 2;
    const name = engineLabel(it.r.engine.id) + (state.view === "all" ? ` #${it.r.run?.id ?? ""}` : "");
    body.push(svgEl("text", { x: 8, y: cy + 4, class: "rowlabel" }, truncate(name, 28)));
    const color = modelColor(it.r.model.key);
    if (it.v != null) {
      const w = Math.max(2, (it.v / max) * plotW);
      const g = svgEl("g", { tabindex: 0, role: "img", "aria-label": `${name}: ${fmt(it.v, metric.digits)}` });
      const bar = svgEl("path", { d: roundedBar(labelW, cy - barH / 2, w, barH), fill: color, class: "bar" });
      const hit = svgEl("rect", { x: labelW - 4, y: y, width: plotW + valueW, height: rowH, class: "hit" });
      g.append(hit, bar);
      if (it.ci) {
        const x0 = labelW + Math.max(0, ((it.v - it.ci) / max) * plotW);
        const x1 = labelW + Math.min(plotW, ((it.v + it.ci) / max) * plotW);
        g.append(svgEl("line", { x1: x0, x2: x1, y1: cy, y2: cy, class: "whisker" }),
          svgEl("line", { x1: x0, x2: x0, y1: cy - 4, y2: cy + 4, class: "whisker" }),
          svgEl("line", { x1: x1, x2: x1, y1: cy - 4, y2: cy + 4, class: "whisker" }));
      }
      const status = metric.suite ? suiteStatus(it.r.status?.[metric.suite]) : suiteStatus(it.r.status?.speed);
      const vx = labelW + Math.max(w, it.ci ? ((it.v + it.ci) / max) * plotW : 0) + 6;
      g.append(svgEl("text", { x: Math.min(vx, W - valueW + 4), y: cy + 4, class: "val" }, fmt(it.v, metric.digits) + (status === "partial" ? "*" : "")));
      const tip = (evt) => showTip(evt, tipLines(it.r, metric, it.v, it.ci, status));
      g.addEventListener("pointermove", tip);
      g.addEventListener("pointerleave", hideTip);
      g.addEventListener("focus", (evt) => {
        const b = evt.target.getBoundingClientRect();
        tip({ clientX: b.left + labelW, clientY: b.top + rowH });
      });
      g.addEventListener("blur", hideTip);
      body.push(g);
    } else {
      const st = metric.suite ? it.r.status?.[metric.suite] : it.r.status?.speed;
      const label = suiteStatus(st) === "ok" ? (metric.missing ? metric.missing(it.r) : "not measured") : shortStatus(st);
      const t = svgEl("text", { x: labelW + 4, y: cy + 4, class: "muted" }, label);
      t.append(svgEl("title", {}, statusText(st)));
      body.push(t);
    }
    y += rowH;
  }
  const axisY = y + 4;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * max);
  const axis = [svgEl("line", { x1: labelW, x2: labelW, y1: 0, y2: axisY, class: "axis" })];
  for (const t of ticks) {
    const x = labelW + (t / max) * plotW;
    axis.push(svgEl("line", { x1: x, x2: x, y1: axisY, y2: axisY + 4, class: "axis" }));
    axis.push(svgEl("text", { x, y: axisY + 16, "text-anchor": "middle", class: "tick" }, compact(t)));
  }
  const H = axisY + 22;
  card.append(svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "group", "aria-label": metric.title }, axis, body));
  return card;
}

function roundedBar(x, y, w, h) {
  const r = Math.min(4, w / 2, h / 2);
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
}

function compact(v) {
  if (v >= 10000) return `${Math.round(v / 1000)}K`;
  if (v >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return v.toLocaleString(undefined, { maximumFractionDigits: v < 10 ? 1 : 0 });
}

function truncate(s, n) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }

function shortStatus(s) {
  const t = statusText(s);
  return t.split(":")[0];
}

function statusText(s) {
  if (!s || s === "skipped") return "not run";
  return s;
}

function tipLines(r, metric, v, ci, status) {
  const lines = [
    el("div", { class: "tv" }, `${fmt(v, metric.digits)}${ci ? ` ± ${fmt(ci, metric.digits)}` : ""}`),
    el("div", {}, el("span", { class: "key", style: `background:${modelColor(r.model.key)}` }), `${r.model.label} on ${engineLabel(r.engine.id)}`),
    el("div", { class: "tl" }, metric.title),
  ];
  if (metric.n && metric.n(r) != null) lines.push(el("div", { class: "tl" }, `${metric.n(r)} graded`));
  if (metric.note && metric.note(r)) lines.push(el("div", { class: "tl" }, metric.note(r)));
  const src = metric.key.startsWith("pp") ? r.speed?.[metric.key.endsWith("32k") ? "d32k" : "d0"]?.prefill_source
    : metric.key.startsWith("tg_d") ? r.speed?.[metric.key.endsWith("32k") ? "d32k" : "d0"]?.decode_source : null;
  if (src) lines.push(el("div", { class: "tl" }, src === "backend" ? "timed by the engine" : "timed by the client"));
  if (status === "partial") lines.push(el("div", { class: "tl" }, "* partial: the phase hit its time budget"));
  lines.push(el("div", { class: "tl" }, `run ${r.run?.id ?? "?"} · ${(r.finished_at || "").slice(0, 10)}`));
  return lines;
}

function scatterChart(rows) {
  const card = el("div", { class: "card" }, el("h3", {}, "Decode speed against SACB"),
    el("div", { class: "unit" }, "x: decode tokens/s at depth 0 · y: SACB resolved %"));
  const pts = rows.map((r) => ({ r, x: r.speed?.d0?.decode_tps, y: pct(r.sacb?.score) })).filter((p) => p.x != null && p.y != null);
  const modelKeys = [...new Set(pts.map((p) => p.r.model.key))].sort((a, b) => modelIndex(a) - modelIndex(b));
  const lg = legend(modelKeys);
  if (lg) card.append(lg);
  if (!pts.length) {
    card.append(el("div", { class: "empty" }, "Needs both a speed and a SACB result."));
    return card;
  }
  const W = 900, H = 340, L = 48, B = 34, T = 16, R = 140;
  const frontier = new Set(pts.filter((p) => !pts.some((q) => q !== p && q.x >= p.x && q.y >= p.y && (q.x > p.x || q.y > p.y))));
  const xmax = niceMax(Math.max(...pts.map((p) => p.x)));
  const ymax = Math.min(100, niceMax(Math.max(...pts.map((p) => p.y))));
  const sx = (v) => L + (v / xmax) * (W - L - R);
  const sy = (v) => H - B - (v / ymax) * (H - B - T);
  const g = [];
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    g.push(svgEl("line", { x1: L, x2: W - R, y1: sy(f * ymax), y2: sy(f * ymax), class: "axis" }));
    g.push(svgEl("text", { x: L - 6, y: sy(f * ymax) + 4, "text-anchor": "end", class: "tick" }, compact(f * ymax)));
    g.push(svgEl("text", { x: sx(f * xmax), y: H - B + 16, "text-anchor": "middle", class: "tick" }, compact(f * xmax)));
  }
  for (const p of pts) {
    const node = svgEl("g", { tabindex: 0, role: "img", "aria-label": `${p.r.model.label} on ${engineLabel(p.r.engine.id)}: ${fmt(p.x, 1)} tokens/s, ${fmt(p.y, 1)}%` });
    node.append(svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 14, fill: "transparent" }),
      svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 5, fill: modelColor(p.r.model.key), class: "dot" }),
      frontier.has(p) ? svgEl("text", { x: sx(p.x) + 9, y: sy(p.y) + 4, class: "muted" }, engineLabel(p.r.engine.id)) : null);
    const tip = (evt) => showTip(evt, [
      el("div", { class: "tv" }, `${fmt(p.y, 1)}% · ${fmt(p.x, 1)} tok/s`),
      el("div", {}, el("span", { class: "key", style: `background:${modelColor(p.r.model.key)}` }), `${p.r.model.label} on ${engineLabel(p.r.engine.id)}`),
    ]);
    node.addEventListener("pointermove", tip);
    node.addEventListener("pointerleave", hideTip);
    g.push(node);
  }
  card.append(el("div", { class: "unit" }, "Labelled points are not beaten on both axes by any other point; hover any point for its engine."));
  card.append(svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: "max-width:900px", role: "group", "aria-label": "Decode speed against SACB" }, g));
  return card;
}

const COLUMNS = [
  { key: "model", label: "Model", get: (r) => r.model.label, render: (r) => [el("span", { class: "mdot", style: `background:${modelColor(r.model.key)}` }), r.model.label] },
  { key: "engine", label: "Engine", get: (r) => engineLabel(r.engine.id), render: (r) => [engineLabel(r.engine.id), r.model.experimental ? el("span", { class: "tag" }, "experimental") : null] },
  { key: "quant", label: "Quant", get: (r) => r.model.quant || "" },
  { key: "slots", label: "Slots", num: true, get: (r) => r.phases?.load_eval?.slots ?? r.phases?.load_agentic?.slots },
  { key: "mtp", label: "Spec. decoding", get: (r) => mtpText(r) },
  ...SPEED_METRICS.map((m) => ({ key: m.key, label: m.title.replace("Prefill, ", "PP ").replace("Decode, ", "TG ").replace("all slots", "all"), num: true, get: m.get, digits: m.digits })),
  ...QUALITY_METRICS.map((m) => ({ key: m.key, label: m.title.replace("Humanity's Last Exam", "HLE").replace(" resolved", "").replace(" pass@1", ""), num: true, get: m.get, digits: m.digits, suite: m.suite })),
  { key: "status", label: "Status", get: (r) => overall(r), render: (r) => el("span", { class: `status ${overall(r)}` }, overall(r)) },
  { key: "run", label: "Run", get: (r) => Number(r.run?.id || 0), render: (r) => r.run?.url ? el("a", { href: r.run.url, onclick: (e) => e.stopPropagation() }, (r.finished_at || "").slice(0, 10)) : "" },
];

function mtpText(r) {
  const drafted = ["d0", "d32k"].some((d) => r.speed?.[d]?.draft_accept_rate != null);
  const m = r.config?.speculative ?? (drafted || null) ?? r.phases?.load_agentic?.mtp ?? r.phases?.load_eval?.mtp;
  return m === true ? "on" : m === false ? "off" : "—";
}

function overall(r) {
  const vals = Object.values(r.status || {}).map(suiteStatus).filter((s) => s !== "skipped");
  if (!vals.length) return "skipped";
  if (vals.every((s) => s === "ok")) return "ok";
  if (vals.every((s) => s === "failed")) return "failed";
  return "partial";
}

function renderTable(rows) {
  const table = document.getElementById("results");
  const { key, dir } = state.sort;
  const col = COLUMNS.find((c) => c.key === key) || COLUMNS[0];
  const sorted = orderedPairs(rows).sort((a, b) => {
    const va = col.get(a), vb = col.get(b);
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
  });
  const head = el("tr", {}, COLUMNS.map((c) => el("th", {
    class: c.num ? "num" : null,
    scope: "col",
    tabindex: 0,
    "aria-sort": c.key === key ? (dir > 0 ? "ascending" : "descending") : null,
    onclick: () => { state.sort = { key: c.key, dir: c.key === key ? -dir : (c.num ? -1 : 1) }; render(); },
    onkeydown: (e) => { if (e.key === "Enter") e.target.click(); },
  }, c.label)));
  const body = [];
  for (const r of sorted) {
    const id = `${r.model.key}__${r.engine.id}__${r.run?.id}`;
    const tr = el("tr", { class: "main", tabindex: 0, "aria-expanded": state.open.has(id) ? "true" : "false",
      onclick: () => { state.open.has(id) ? state.open.delete(id) : state.open.add(id); render(); },
      onkeydown: (e) => { if (e.key === "Enter") e.currentTarget.click(); } },
      COLUMNS.map((c) => {
        let content;
        if (c.render) content = c.render(r);
        else if (c.num) {
          const v = c.get(r);
          content = v == null ? el("span", { class: "dash", title: c.suite ? statusText(r.status?.[c.suite]) : "" }, "—") : fmt(v, c.digits ?? 0) + (c.suite && suiteStatus(r.status?.[c.suite]) === "partial" ? "*" : "");
        } else content = c.get(r) ?? "";
        return el("td", { class: c.num ? "num" : null }, content);
      }));
    body.push(tr);
    if (state.open.has(id)) body.push(el("tr", { class: "detail" }, el("td", { colspan: COLUMNS.length }, details(r))));
  }
  if (!sorted.length) body.push(el("tr", {}, el("td", { colspan: COLUMNS.length, class: "dash" }, "No results match the filters.")));
  table.replaceChildren(el("thead", {}, head), el("tbody", {}, body));
}

function dl(pairs) {
  return el("dl", {}, pairs.filter(([, v]) => v != null && v !== "").flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
}

function details(r) {
  const load = r.phases?.load_eval || r.phases?.load_agentic || {};
  const blocks = [];
  blocks.push(el("div", {}, el("h4", {}, "Configuration"), dl([
    ["Lemonade", r.lemonade_version],
    ["Engine version", r.engine.version],
    ["Model", r.model.lemonade_model],
    ["Quant", r.model.quant],
    ["Slots used", load.slots],
    ["Context per slot", load.context_tokens],
    ["KV layout", load.reported?.kv],
    ["Speculative decoding", mtpText(r)],
    ["Generation cap", r.config?.generation_cap ? `${r.config.generation_cap} tokens (engine context not settable)` : null],
    ["Sampling", r.config?.sampling ? JSON.stringify(r.config.sampling) : null],
    ["Runner", r.run?.runner],
  ]), load.options ? el("pre", {}, "load " + JSON.stringify(load.options)) : null,
  load.launch_command?.length ? el("pre", {}, load.launch_command.join(" ")) : null));
  if (r.speed) {
    const s = r.speed;
    const row = (d, label) => d ? [[`${label} prompt`, d.prompt_tokens ? `${Math.round(d.prompt_tokens)} tokens` : null],
      [`${label} TTFT`, d.ttft_s != null ? `${fmt(d.ttft_s, 2)} s` : null],
      [`${label} prefill`, d.prefill_tps != null ? `${fmt(d.prefill_tps, 0)} tok/s (${d.prefill_source})` : null],
      [`${label} decode`, d.decode_tps != null ? `${fmt(d.decode_tps, 1)} tok/s (${d.decode_source})` : null],
      [`${label} draft acceptance`, d.draft_accept_rate != null ? `${fmt(d.draft_accept_rate * 100, 1)}%` : null]] : [];
    blocks.push(el("div", {}, el("h4", {}, "Speed"), dl([
      ...row(s.d0, "Depth 0"), ...row(s.d32k, "Depth 32k"),
      ["All slots", s.concurrent ? `${fmt(s.concurrent.aggregate_tps, 1)} tok/s over ${s.concurrent.concurrency} requests (${fmt(s.concurrent.per_request_decode_tps, 1)} each)` : null],
      ["Output length", s.osl ? `${s.osl} tokens max` : null],
    ])));
  }
  if (r.sacb) {
    const x = r.sacb;
    blocks.push(el("div", {}, el("h4", {}, "SACB"), dl([
      ["Resolved", x.score != null ? `${fmt(pct(x.score), 1)}% ± ${fmt(pct(x.ci95), 1)} (${x.completed}/${x.planned})` : null],
      ["Target tests passed", x.partial_mean != null ? `${fmt(pct(x.partial_mean), 1)}%` : null],
      ...Object.entries(x.by_lang || {}).map(([k, v]) => [k, `${fmt(pct(v.resolved), 1)}% of ${v.n}`]),
      ...Object.entries(x.by_category || {}).map(([k, v]) => [`category ${k}`, `${fmt(pct(v.resolved), 1)}% of ${v.n}`]),
      ["Mean turns", x.mean_turns != null ? fmt(x.mean_turns, 1) : null],
      ["Mean tool calls", x.mean_tool_calls != null ? fmt(x.mean_tool_calls, 1) : null],
      ["Mean peak context", x.mean_peak_context != null ? `${fmt(x.mean_peak_context, 0)} tokens` : null],
      ["Malformed tool calls", x.bad_tool_json],
      ["Regressions", x.regressions],
      ["Stop reasons", x.stop_reasons ? Object.entries(x.stop_reasons).map(([k, v]) => `${k} ${v}`).join(", ") : null],
      ["Server errors", x.errors || null],
      ["Status", r.status?.sacb],
    ])));
  }
  if (r.humanevalplus) {
    const x = r.humanevalplus;
    blocks.push(el("div", {}, el("h4", {}, "HumanEval+"), dl([
      ["pass@1", x.score != null ? `${fmt(pct(x.score), 1)}% ± ${fmt(pct(x.ci95), 1)} (${x.completed}/${x.planned})` : null],
      ["Ran out of tokens", x.truncated],
      ["Mean completion", x.mean_completion_tokens != null ? `${fmt(x.mean_completion_tokens, 0)} tokens` : null],
      ["Server errors", x.errors || null],
      ["Status", r.status?.humanevalplus],
    ])));
  }
  if (r.hle) {
    const x = r.hle;
    blocks.push(el("div", {}, el("h4", {}, "Humanity's Last Exam"), dl([
      ["Accuracy", x.accuracy != null ? `${fmt(pct(x.accuracy), 1)}% ± ${fmt(pct(x.ci95), 1)} (${x.judged}/${x.n})` : null],
      ["Calibration error", x.calibration_error != null ? `${fmt(pct(x.calibration_error), 1)}%` : null],
      ...Object.entries(x.by_category || {}).map(([k, v]) => [k, `${fmt(pct(v.accuracy), 1)}% of ${v.n}`]),
      ["Ran out of context", x.length_truncated],
      ["Empty answers", x.empty_responses],
      ["Mean completion", x.mean_completion_tokens != null ? `${fmt(x.mean_completion_tokens, 0)} tokens` : null],
      ["Sample", x.sample ? `${x.sample} (sha256 ${String(x.sample_sha256 || "").slice(0, 12)}), first ${x.n}` : "earlier seeded draw, not the fixed sample"],
      ["Judge", x.judge_model],
      ["Status", r.status?.hle],
    ])));
  }
  if (r.missing) blocks.push(el("div", {}, el("h4", {}, "No results"), el("p", {}, "The job stopped before it wrote results. The run log has the cause.")));
  if (r.run?.url) blocks.push(el("div", {}, el("h4", {}, "Raw data"), el("p", {}, "Per-case states, SACB transcripts and server logs are artifacts of ", el("a", { href: r.run.url }, `run ${r.run.id}`), ".")));
  return el("div", { class: "details" }, blocks);
}

function renderTiles(rows) {
  const runs = new Set(state.data.results.map((r) => r.run?.id)).size;
  const done = rows.filter((r) => overall(r) === "ok").length;
  const last = state.data.results.map((r) => r.finished_at || "").sort().pop() || "";
  document.getElementById("tiles").replaceChildren(
    tile("Pairs shown", rows.length, `${done} complete`),
    tile("Workflow runs", runs, "all profiles"),
    tile("Last result", last ? last.slice(0, 10) : "—", last ? last.slice(11, 16) + " UTC" : ""),
    tile("HLE judge", state.data.judge || "—", "current judge; each row records the one it used"),
  );
}

function tile(label, value, hint) {
  return el("div", { class: "tile" }, el("div", { class: "label" }, label), el("div", { class: "value" }, String(value)), el("div", { class: "hint" }, hint));
}

function renderUnsupported() {
  const ul = document.getElementById("unsupported");
  const items = state.data.unsupported.filter((u) => state.models.has(u.model) && state.engines.has(u.engine));
  ul.replaceChildren(...(items.length ? items.map((u) => el("li", {}, el("b", {}, `${state.data.models[modelIndex(u.model)]?.label || u.model} on ${engineLabel(u.engine)}`), ": ", u.reason))
    : [el("li", {}, "None in the current selection.")]));
}

function render() {
  const rows = selectedResults();
  renderTiles(rows);
  const speed = document.getElementById("speed-charts");
  speed.replaceChildren(...SPEED_METRICS.map((m) => barChart(m, rows)));
  const quality = document.getElementById("quality-charts");
  quality.replaceChildren(...QUALITY_METRICS.map((m) => barChart(m, rows, 100)));
  document.getElementById("scatter").replaceChildren(scatterChart(rows));
  renderTable(rows);
  renderUnsupported();
}

function chips(containerId, items, set, colorOf) {
  const box = document.getElementById(containerId);
  box.replaceChildren(...items.map((it) => {
    const b = el("button", { type: "button", class: "chip", "aria-pressed": set.has(it.id) ? "true" : "false",
      onclick: () => { set.has(it.id) ? set.delete(it.id) : set.add(it.id); chips(containerId, items, set, colorOf); render(); } },
      colorOf ? el("span", { class: "swatch", style: `background:${colorOf(it.id)}` }) : null, it.label);
    return b;
  }));
}

function setupFilters() {
  const present = new Set(state.data.results.map((r) => r.engine.id));
  const engines = state.data.engines.filter((e) => present.has(e.id) || state.data.unsupported.some((u) => u.engine === e.id));
  state.data.models.forEach((m) => state.models.add(m.key));
  engines.forEach((e) => state.engines.add(e.id));
  chips("f-models", state.data.models.map((m) => ({ id: m.key, label: m.label })), state.models, modelColor);
  chips("f-engines", engines.map((e) => ({ id: e.id, label: e.label })), state.engines);
  const profiles = new Set(state.data.results.map((r) => r.profile || "full"));
  if (!profiles.has("full") && profiles.has("smoke")) state.profile = "smoke";
  const pSel = document.getElementById("f-profile");
  pSel.value = state.profile;
  pSel.addEventListener("change", () => { state.profile = pSel.value; render(); });
  const vSel = document.getElementById("f-view");
  vSel.addEventListener("change", () => { state.view = vSel.value; render(); });
  const ex = document.getElementById("f-experimental");
  ex.addEventListener("change", () => { state.experimental = ex.checked; render(); });
}

function setupTheme() {
  const saved = localStorage.getItem("bench-theme");
  if (saved) document.documentElement.dataset.theme = saved;
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("bench-theme", next);
    render();
  });
}

async function main() {
  setupTheme();
  try {
    const res = await fetch("data/index.json", { cache: "no-cache" });
    state.data = await res.json();
  } catch (e) {
    document.getElementById("subtitle").textContent = "No results published yet.";
    return;
  }
  const d = state.data.defaults || {};
  document.getElementById("subtitle").textContent =
    `Speed and quality of local LLM engines through Lemonade on AMD Strix Halo · up to ${d.parallel ?? 8} slots · ${Math.round((d.ctx_eval ?? 32768) / 1024)}k context for HumanEval+ and HLE, ${Math.round((d.ctx_agentic ?? 65536) / 1024)}k for SACB and speed.`;
  document.getElementById("footer").textContent = `Data generated ${state.data.generated_at}. ${state.data.results.length} results on file.`;
  const hs = state.data.hle_sample;
  if (hs) {
    const quality = QUALITY_METRICS.find((m) => m.key === "hle");
    quality.unit = `% correct on ${hs.name} (${hs.full_cases} questions; smoke runs use the first ${hs.smoke_cases})`;
    const li = document.getElementById("hle-method");
    li.replaceChildren(
      el("b", {}, "HLE"),
      `: the fixed sample ${hs.name}: ${hs.size} text-only questions of ${hs.dataset} at revision ${String(hs.revision).slice(0, 12)}, drawn by category with seed ${hs.seed}. Every run uses the same questions in the same order (smoke runs take the first ${hs.smoke_cases}). `,
      el("a", { href: "data/hle_sample.json" }, "Question IDs"),
      ` (sha256 ${String(hs.sha256).slice(0, 12)}). Official prompts and judge template.`
    );
  }
  setupFilters();
  render();
}

main();
