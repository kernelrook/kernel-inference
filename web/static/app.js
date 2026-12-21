/* Kernel-inference Console — dashboard + placement + playground */
"use strict";

const $ = (id) => document.getElementById(id);
function setLive(name, text) {
  document.querySelectorAll("[data-live='" + name + "']").forEach((el) => {
    el.textContent = text;
  });
}
const fmtInt = (n) => (n ?? 0).toLocaleString();
const fmtBytes = (b) => {
  if (b == null || b === 0) return "–";
  if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
  if (b >= 1e6) return (b / 1e6).toFixed(1) + " MB";
  if (b >= 1024) return (b / 1024).toFixed(1) + " KB";
  return b + " B";
};
const fmtUptime = (s) => {
  s = Math.floor(s || 0);
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600),
        m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (d) return `${d}d ${h}h ${m}m`;
  if (h) return `${h}h ${m}m ${sec}s`;
  return `${m}m ${sec}s`;
};

let MODEL = "model";
let MODEL_CTX = 0;
const tpsHist = [];
const mxCorr = [];
const MX_CORR_MAX = 80;
let mxHoverI = null;
let mxHoverPt = null;
let mxHoverBound = false;
let mxPlot = null;
let chatAbort = null;
const msgs = [];
let lastCache = null;
let lastStats = null;
const mxRun = { t0: null, samples: [], meta: {} };
const MX_RUN_MAX = 5000;
const routeEma = { gpu: null, pcie: null, cpu: null };
function ema(prev, x, a) {
  const alpha = a == null ? 0.15 : a;
  return prev == null || !Number.isFinite(prev) ? x : prev * (1 - alpha) + x * alpha;
}

function switchTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + name));
  if (name === "logs") refreshRequests();
  if (name === "metrics") {
    bindMxChartHover();
    requestAnimationFrame(() => drawMxThroughput());
  }
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

async function jget(url) {
  const r = await fetch(url);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const err = new Error(data.error || `HTTP ${r.status}`);
    err.payload = data;
    throw err;
  }
  return data;
}

function setBadge(kind, label) {
  const b = $("engine-badge");
  b.className = "badge " + kind;
  b.textContent = "● " + label;
}

function setBanner(text) {
  const el = $("banner");
  if (!text) {
    el.hidden = true;
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.classList.remove("hidden");
  el.innerHTML = text;
}

function drawSpark(values) {
  const svg = $("v-spark");
  if (!svg) return;
  const w = 120, h = 28, n = values.length;
  if (n < 2) { svg.innerHTML = ""; return; }
  const max = Math.max(1, ...values);
  const pts = values.map((v, i) => {
    const x = (i / (n - 1)) * w;
    const y = h - 2 - (v / max) * (h - 4);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  svg.innerHTML = `<polyline fill="none" stroke="#4fd1c5" stroke-width="1.6" points="${pts}"/>`;
}

function bar(el, labelEl, used, total, idle) {
  if (!total) {
    labelEl.textContent = idle;
    el.style.width = "0%";
    return;
  }
  const pct = total ? (used / total) * 100 : 0;
  el.style.width = Math.min(100, pct).toFixed(1) + "%";
  labelEl.textContent = `${fmtInt(used)} / ${fmtInt(total)} (${pct.toFixed(0)}%)`;
}

function fillDl(id, rows) {
  const el = $(id);
  if (!el) return;
  el.innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(String(v))}</dd>`).join("");
}

function rangeLabel(limits, key) {
  const lim = limits && limits[key];
  if (!lim || (!lim.min && !lim.max)) return "–";
  return fmtInt(lim.min) + " – " + fmtInt(lim.max);
}

async function refreshStats() {
  try {
    const status = await jget("/api/status");
    const url = status.engine_url;
    $("engine-url").textContent = url || (status.tried || []).join(" · ") || "no engine url";
    const health = status.health || {};
    if (!status.ok) {
      const tried = (status.tried || []).map((u) => `<code>${u}</code>`).join(" or ");
      setBadge("err", "engine unreachable");
      setBanner(
        `No live <code>ki serve</code> at ${tried || "the default ports"}. ` +
        `Start the engine, then this badge turns green.`
      );
      return;
    }
    if (health.status === "loading") {
      setBadge("warn", "loading " + (health.model || "model"));
      const p = health.progress || {};
      const phase = health.phase || "loading";
      const done = Number(p.done_bytes || 0);
      const total = Number(p.total_bytes || 0);
      const pct = total > 0 ? ` · ${(100 * done / total).toFixed(0)}%` : "";
      setBanner(
        `Engine is warming up (<code>${esc(phase)}</code>${pct}). ` +
        `Pool occupancy fills in after the first request.`
      );
    } else {
      setBadge("ok", health.model || "engine up");
      setBanner("");
    }

    let stats = {};
    let cache = null;
    try {
      [stats, cache] = await Promise.all([
        jget("/api/stats"),
        jget("/api/cache").catch(() => null),
      ]);
    } catch { /* health is enough */ }
    if (cache) lastCache = cache;
    if (stats && (stats.model || stats.gpus || stats.throughput)) lastStats = stats;
    const geo = (cache && cache.geometry) || {};
    const model = stats.model || {};
    MODEL = model.id || health.model || MODEL;
    MODEL_CTX = model.ctx || MODEL_CTX;
    $("v-model").textContent = MODEL;
    $("v-model-meta").textContent =
      `${fmtInt(MODEL_CTX)} ctx · ${model.attn || "–"} · ${model.moe ? "MoE" : "dense"}`;
    $("brand-sub").textContent = `Kernel-inference · ${MODEL}`;
    $("chat-input").placeholder = `Message ${MODEL}…`;
    $("v-version").textContent = "v" + (health.version || "?") + " · " + (health.maintenance || cache?.state || "");
    $("v-uptime").textContent = fmtUptime(stats.uptime_s ?? health.uptime_s);
    const tp = stats.throughput || {};
    // Engine-side `gen throughput (token/s)` (the Decode batch log line value) is
    // the stable number; the sliding-window decode_tps decays to 0 when idle.
    const decode = (tp.gen_throughput_tps > 0 ? tp.gen_throughput_tps : (tp.decode_tps ?? 0));
    $("v-decode").textContent = Number(decode).toFixed(1);
    $("v-prefill").textContent = (tp.prefill_tps ?? 0).toFixed(1);
    setLive("decode", Number(decode).toFixed(1));
    setLive("prefill", (tp.prefill_tps ?? 0).toFixed(1));
    tpsHist.push(Number(decode) || 0);
    if (tpsHist.length > 40) tpsHist.shift();
    drawSpark(tpsHist);
    const req = stats.requests || {};
    $("v-req").textContent = fmtInt(req.completed);
    $("v-active").textContent = fmtInt(req.active);
    setLive("active", fmtInt(req.active));
    $("v-p95").textContent = (req.p95_ms ?? 0).toFixed(0);
    $("v-prompt-tok").textContent = fmtInt(req.prompt_tokens_total);
    $("v-comp-tok").textContent = fmtInt(req.completion_tokens_total);
    $("v-ttft").textContent = (req.ttft_mean_ms ?? 0).toFixed(1);
    const gpu = stats.gpus && stats.gpus[0];
    if (gpu) {
      const used = stats.vram_bytes || 0;
      const pct = gpu.total_bytes ? (used / gpu.total_bytes) * 100 : 0;
      $("v-vram-bar").style.width = Math.min(100, pct).toFixed(1) + "%";
      $("v-vram").textContent = used
        ? `${fmtBytes(used)} / ${fmtBytes(gpu.total_bytes)} (${pct.toFixed(0)}%) · ${gpu.name || ""}`
        : `${gpu.name || "GPU"} · ${fmtBytes(gpu.total_bytes)}`;
      setLive("vram", used ? `${fmtBytes(used)} / ${fmtBytes(gpu.total_bytes)}` : fmtBytes(gpu.total_bytes));
    } else {
      $("v-vram").textContent = stats.vram_bytes ? fmtBytes(stats.vram_bytes) : "waiting for first request";
      setLive("vram", stats.vram_bytes ? fmtBytes(stats.vram_bytes) : "–");
    }
    const kv = stats.kv;
    if (kv && kv.total_pages) {
      bar($("v-kv-bar"), $("v-kv"), kv.used_pages, kv.total_pages, "");
      $("v-kv").textContent += ` · page ${kv.page_size || 1}`;
      setLive("kv", `${fmtInt(kv.used_pages)}/${fmtInt(kv.total_pages)}`);
    } else {
      bar($("v-kv-bar"), $("v-kv"), 0, 0, "KV idle until first request");
      setLive("kv", "idle");
    }
    const swa = stats.swa;
    if (swa && swa.total_pages) {
      bar($("v-swa-bar"), $("v-swa"), swa.used_pages, swa.total_pages, "");
      $("v-swa").textContent += ` · page ${swa.page_size || 1}`;
    } else {
      bar($("v-swa-bar"), $("v-swa"), 0, 0, "no SWA pool on this model");
    }
    const mamba = stats.mamba;
    if (mamba && mamba.total_slots) {
      bar($("v-mamba-bar"), $("v-mamba"), mamba.used_slots, mamba.total_slots, "");
    } else {
      bar($("v-mamba-bar"), $("v-mamba"), 0, 0, "no GDN / mamba pool on this model");
    }
    const experts = (geo.num_experts || 0) * (geo.num_moe_layers || 0);
    const moeSlots = geo.moe_cache_size || 0;
    if (experts > 0 && moeSlots > 0) {
      const pct = Math.min(100, 100 * moeSlots / experts);
      $("v-moe-bar").style.width = pct.toFixed(1) + "%";
      const hit = stats.moe_stats && stats.moe_stats.token && stats.moe_stats.token.hit_rate;
      $("v-moe").textContent =
        `${fmtInt(moeSlots)} / ${fmtInt(experts)} slots (${pct.toFixed(0)}%) · ${geo.moe_cache_policy || "lru"}`
        + (Number.isFinite(hit) ? ` · hit ${(100 * hit).toFixed(1)}%` : "");
      setLive("moe", `${fmtInt(moeSlots)}/${fmtInt(experts)}`);
    } else if (moeSlots > 0) {
      $("v-moe-bar").style.width = "0%";
      $("v-moe").textContent = `${fmtInt(moeSlots)} slots · ${geo.moe_cache_policy || "lru"}`;
      setLive("moe", fmtInt(moeSlots));
    } else {
      $("v-moe-bar").style.width = "0%";
      $("v-moe").textContent = (cache && cache.state === "loading")
        ? "waiting for cache geometry"
        : "no expert cache on this model";
      setLive("moe", "–");
    }
    renderMetrics(cache, stats, health);
    wireEffort(geo.reasoning);
    drawMxThroughput(mxHoverPt ? { hover: true } : undefined);
  } catch (e) {
    setBadge("err", "engine unreachable");
    setBanner(`Could not reach the console API: ${e.message}`);
  }
}

const NA = "N/A";
function hasVal(v) {
  return v !== null && v !== undefined && v !== "" && !(typeof v === "number" && !Number.isFinite(v));
}
function mxText(id, v, html) {
  const el = $(id);
  if (!el) return;
  const ok = hasVal(v);
  el.classList.toggle("na", !ok);
  const text = ok ? String(v) : NA;
  if (html) el.innerHTML = text;
  else el.textContent = text;
}
function mxValue(id, n, unit) {
  const el = $(id);
  if (!el) return;
  if (!hasVal(n)) { el.classList.add("na"); el.textContent = NA; return; }
  el.classList.remove("na");
  el.innerHTML = esc(typeof n === "number" ? (Number.isInteger(n) ? fmtInt(n) : n) : String(n))
    + (unit ? `<span class="unit">${esc(unit)}</span>` : "");
}

function renderMetrics(cache, stats, health) {
  const geo = (cache && cache.geometry) || {};
  const ub = geo.unit_bytes || {};
  const model = stats.model || {};
  const tp = stats.throughput || {};
  const req = stats.requests || {};
  const gpu = (stats.gpus && stats.gpus[0]) || {};
  const kv = stats.kv;
  const swa = stats.swa;
  const decode = tp.gen_throughput_tps > 0 ? tp.gen_throughput_tps : tp.decode_tps;
  const prefill = tp.prefill_tps;
  const experts = (geo.num_experts || 0) * (geo.num_moe_layers || 0);
  const moeSlots = geo.moe_cache_size;
  const live = health && (health.status === "ok" || health.status === "loading");
  const chips = $("mx-chips");
  if (chips) {
    const dot = live ? (health.status === "loading" ? "warn" : "") : "down";
    const liveLab = !live ? "DOWN" : (health.status === "loading" ? "LOADING" : "LIVE");
    const parts = [
      `<div class="mx-chip"><span class="dot ${dot}"></span>${esc(liveLab)}</div>`,
    ];
    if (gpu.name) parts.push(`<div class="mx-chip">${esc(gpu.name)}</div>`);
    else parts.push(`<div class="mx-chip na">${NA}</div>`);
    if (model.id) parts.push(`<div class="mx-chip">${esc(model.id)}${model.attn ? " · " + esc(model.attn) : ""}</div>`);
    if (geo.moe_cache_policy) parts.push(`<div class="mx-chip">policy: ${esc(geo.moe_cache_policy)}</div>`);
    else parts.push(`<div class="mx-chip na">policy: ${NA}</div>`);
    const ctxBits = [];
    if (model.ctx) ctxBits.push("ctx " + fmtInt(model.ctx));
    if (hasVal(req.active)) ctxBits.push("active " + fmtInt(req.active));
    parts.push(`<div class="mx-chip">${ctxBits.length ? esc(ctxBits.join(" · ")) : NA}</div>`);
    chips.innerHTML = parts.join("");
  }

  mxValue("mx-decode", hasVal(decode) ? Number(decode).toFixed(1) : null, "tok/s");
  pushDecodeTpsSample(decode);
  mxText("mx-decode-h", hasVal(req.active) ? "active " + fmtInt(req.active) : null);
  mxValue("mx-prefill", hasVal(prefill) ? Number(prefill).toFixed(1) : null, "tok/s");
  mxText("mx-prefill-h", hasVal(req.prompt_tokens_total) ? "prompt " + fmtInt(req.prompt_tokens_total) : null);

  const ms = stats.moe_stats || {};
  const tok = ms.token || {};
  const lat = (ms.perf && ms.perf.latency) || {};
  const routes = (ms.routes && ms.routes.active) ? ms.routes : routesFromDecode(ms.decode || {});
  const xfer = Object.assign({}, ms.xfer || {});
  const wall = Number(lat.wall_ms) || Number(tok.wall_ms) || 0;
  const hit = tok.hit_rate != null ? Number(tok.hit_rate) : Number(ms.perf && ms.perf.gpu_hit_rate);
  const pcie = Number(tok.copy_ms) || Number(lat.h2d_ms) || 0;
  const gpuStream = Number(tok.gpu_ms) || 0;
  const hasCopySplit = tok.copy_ms != null && tok.copy_ms !== "";
  const gpuEx = hasCopySplit ? (Number(tok.gpu_exec_ms) || 0) : gpuStream;
  mxValue("mx-wall", wall > 0.05 ? wall.toFixed(1) : null, "ms");
  mxText("mx-wall-h", wall > 0.05 ? "last token" : null);
  mxValue("mx-hit", Number.isFinite(hit) && hit >= 0 ? (100 * hit).toFixed(1) : null, "%");
  mxText("mx-hit-h", hasVal(tok.miss_rate) ? (100 * Number(tok.miss_rate)).toFixed(1) + "% miss" : null);
  if (pcie > 0.01) {
    mxValue("mx-pcie", pcie.toFixed(1), "ms");
    const hint = tok.copy_ms_source === "bw_estimate"
      ? ((wall > 0.05 ? (100 * pcie / wall).toFixed(1) + "% of wall · " : "") + "est. fetches × bench BW")
      : (wall > 0.05 ? (100 * pcie / wall).toFixed(1) + "% of wall" : null);
    mxText("mx-pcie-h", hint);
  } else {
    mxValue("mx-pcie", null);
    mxText("mx-pcie-h", tok.copy_ms_source === "none" ? "no PCIe fetches" : null);
  }
  if (hasCopySplit && gpuStream > 0.01) {
    mxValue("mx-gpuex", gpuEx.toFixed(1), "ms");
    mxText("mx-gpuex-h", wall > 0.05 ? (100 * gpuEx / wall).toFixed(1) + "% of wall" : null);
  } else if (!hasCopySplit && gpuStream > 0.01) {
    mxValue("mx-gpuex", gpuStream.toFixed(1), "ms");
    mxText("mx-gpuex-h", "GPU stream (incl. copies)");
  } else {
    mxValue("mx-gpuex", null);
    mxText("mx-gpuex-h", null);
  }

  renderWallStack(lat, wall, gpuEx, pcie, xfer);
  renderRoutes(routes);
  renderPlacement(ms.decode || {}, tok);
  const sample = makeMxSample(decode, wall, hit, tok, xfer, routes, ms.decode || {}, ub, ms.kpis || {});
  renderKpiStrip(sample);
  if (sample) pushMxCorr(sample);
  if (!hasVal(xfer.h2d_bytes) && hasVal((ms.decode || {}).token_fetched) && ub.moe_per_expert) {
    xfer.h2d_bytes = Number(ms.decode.token_fetched) * ub.moe_per_expert;
  }
  renderXfer(xfer);

  mxText("mx-policy-sub", geo.moe_cache_policy || null);
  if (hasVal(moeSlots) && experts > 0) {
    const pct = 100 * moeSlots / experts;
    mxText("mx-slots", fmtInt(moeSlots) + " / " + fmtInt(experts));
    mxText("mx-slots-h", pct.toFixed(1) + "% allocated");
  } else {
    mxText("mx-slots", moeSlots ? fmtInt(moeSlots) : null);
    mxText("mx-slots-h", null);
  }
  mxText("mx-experts", geo.num_experts ? fmtInt(geo.num_experts) : null);
  mxText("mx-experts-h", geo.num_moe_layers ? fmtInt(geo.num_moe_layers) + " layers" : null);
  mxText("mx-slot-bytes", ub.moe_per_expert ? fmtBytes(ub.moe_per_expert) : null);

  mxText("mx-kernel-sub", gpu.name || null);
  mxText("mx-kernel-dev", gpu.name || null);

  const vram = stats.vram_bytes;
  const total = gpu.total_bytes;
  if (hasVal(vram) && vram > 0) {
    mxText("mx-vram", fmtBytes(vram));
    mxText("mx-vram-h", total ? fmtBytes(total) : null);
    const bar = $("mx-vram-bar");
    if (bar && total) bar.style.width = Math.min(100, 100 * vram / total).toFixed(1) + "%";
  } else {
    mxText("mx-vram", null);
    mxText("mx-vram-h", total ? fmtBytes(total) : null);
  }
  mxText("mx-budget", geo.cache_budget_bytes ? fmtBytes(geo.cache_budget_bytes) : null);

  mxText("mx-ttft", hasVal(req.ttft_mean_ms) ? Number(req.ttft_mean_ms).toFixed(1) + " ms" : null);
  mxText("mx-p95", hasVal(req.p95_ms) ? Number(req.p95_ms).toFixed(0) + " ms" : null);
  mxText("mx-activeq", hasVal(req.active) ? fmtInt(req.active) + " / " + NA : null);
  if (kv && kv.total_pages) {
    const tok = (kv.used_pages || 0) * (kv.page_size || 1);
    const bytes = ub.kv_per_token ? tok * ub.kv_per_token : null;
    mxText("mx-kv", fmtInt(kv.used_pages) + " / " + fmtInt(kv.total_pages)
      + (bytes ? " · " + fmtBytes(bytes) : ""));
  } else mxText("mx-kv", null);
  if (swa && swa.total_pages) {
    mxText("mx-swa", fmtInt(swa.used_pages) + " / " + fmtInt(swa.total_pages));
  } else mxText("mx-swa", null);
  if (hasVal(req.prompt_tokens_total) || hasVal(req.completion_tokens_total)) {
    mxText("mx-tok", fmtInt(req.prompt_tokens_total) + " / " + fmtInt(req.completion_tokens_total));
  } else mxText("mx-tok", null);
  if (kv && kv.total_pages && model.ctx) {
    const usedTok = (kv.used_pages || 0) * (kv.page_size || 1);
    mxText("mx-ctx", (100 * usedTok / model.ctx).toFixed(1) + "% · " + fmtInt(model.ctx) + " max");
  } else mxText("mx-ctx", model.ctx ? fmtInt(model.ctx) + " max" : null);

  mxText("mx-cmp-policy", geo.moe_cache_policy || null);
  mxText("mx-cmp-decode", hasVal(decode) ? Number(decode).toFixed(1) + " t/s" : null);
  mxText("mx-cmp-policy-us", sample && sample.policyUs != null ? sample.policyUs.toFixed(2) : null);
  mxText("mx-policy-us", sample && sample.policyUs != null ? sample.policyUs.toFixed(2) : null);
  mxText("mx-policy-us-h", sample && sample.policyUs != null ? "µs / token" : null);

  const hm = $("mx-heatmap");
  if (hm) {
    const layers = geo.num_moe_layers || 0;
    if (!layers) {
      hm.innerHTML = `<div class="r"></div><div class="mx-cell na">${NA}</div>`;
    } else {
      const rows = [];
      for (let i = 0; i < layers; i++) {
        rows.push(`<div class="r">L${i}</div><div class="mx-cell na">${NA}</div>`);
      }
      hm.innerHTML = rows.join("");
    }
  }
}

function routesFromDecode(dec) {
  const active = Number(dec.token_active) || 0;
  if (!active) return {};
  const missing = Number(dec.token_missing) || 0;
  const fetched = Number(dec.token_fetched) || 0;
  const gpu = Math.max(0, active - missing);
  const cpu = Math.max(0, missing - fetched);
  return {
    active,
    gpu,
    pcie: fetched,
    cpu,
    nvme: 0,
    gpu_frac: gpu / active,
    pcie_frac: fetched / active,
    cpu_frac: cpu / active,
    nvme_frac: 0,
  };
}

function renderWallStack(lat, wall, gpuEx, pcie, xfer) {
  const stack = $("mx-wall-stack");
  const legend = $("mx-wall-legend");
  const other = Number(lat.other_ms) || 0;
  const denom = wall > 0.05 ? wall : (gpuEx + pcie);
  const parts = [];
  if (denom > 0.05) {
    if (gpuEx > 0.01) parts.push({ cls: "gpu", label: "GPU", ms: gpuEx, color: "#72e6a5" });
    if (pcie > 0.01) parts.push({ cls: "h2d", label: "RAM→GPU", ms: pcie, color: "#75b7ff" });
    const rest = wall > 0.05 ? Math.max(0, other || (wall - gpuEx - pcie)) : 0;
    if (rest > 0.01) parts.push({ cls: "other", label: "other", ms: rest, color: "#ff7b7b" });
  }
  if (!stack) return;
  if (!parts.length) {
    stack.innerHTML = `<div class="mx-seg na">${NA}</div>`;
    if (legend) legend.innerHTML = `<span class="na">${NA} — waiting for a decode token</span>`;
    mxText("mx-overlap", null);
    mxText("mx-recover", null);
    return;
  }
  stack.innerHTML = parts.map((p) => {
    const pct = Math.max(2, 100 * p.ms / denom);
    return `<div class="mx-seg ${p.cls}" style="width:${pct.toFixed(1)}%;background:${p.color}">${esc(p.label)} ${p.ms.toFixed(1)}ms</div>`;
  }).join("");
  if (legend) {
    legend.innerHTML = parts.map((p) => {
      const pct = (100 * p.ms / denom).toFixed(1);
      return `<span class="mx-key"><span class="mx-sw" style="background:${p.color}"></span>${esc(p.label)} ${pct}%</span>`;
    }).join("");
  }
  const overlap = xfer && xfer.copy_overlap_pct;
  mxText("mx-overlap", hasVal(overlap) ? Number(overlap).toFixed(1) + "%" : null);
  mxText("mx-recover", pcie > 0.01 ? pcie.toFixed(1) + " ms/token" : null);
}

function renderRoutes(routes) {
  const active = Number(routes.active) || 0;
  const bar = $("mx-route-bar");
  if (!active) {
    mxText("mx-route-gpu", null);
    mxText("mx-route-gpu-h", null);
    mxText("mx-route-pcie", null);
    mxText("mx-route-pcie-h", null);
    mxText("mx-route-cpu", null);
    mxText("mx-route-cpu-h", null);
    mxText("mx-route-nvme", null);
    mxText("mx-route-nvme-h", null);
    if (bar) bar.style.width = "0%";
    return;
  }
  const row = (id, count, frac, emaKey) => {
    const pct = 100 * (Number(frac) || (count / active));
    routeEma[emaKey] = ema(routeEma[emaKey], pct);
    mxText(id, fmtInt(count) + " · " + pct.toFixed(1) + "%");
    mxText(id + "-h", "EMA " + Number(routeEma[emaKey]).toFixed(1) + "%");
  };
  row("mx-route-gpu", Number(routes.gpu) || 0, routes.gpu_frac, "gpu");
  row("mx-route-pcie", Number(routes.pcie) || 0, routes.pcie_frac, "pcie");
  row("mx-route-cpu", Number(routes.cpu) || 0, routes.cpu_frac, "cpu");
  mxText("mx-route-nvme", "0 · 0.0%");
  mxText("mx-route-nvme-h", "no NVMe path");
  if (bar) bar.style.width = (100 * (Number(routes.gpu_frac) || 0)).toFixed(1) + "%";
}

function renderPlacement(dec, tok) {
  if (!hasVal(dec.token_active)) {
    mxText("mx-req-tok", null);
    mxText("mx-req-tok-h", null);
    mxText("mx-miss-tok", null);
    mxText("mx-miss-tok-h", null);
    mxText("mx-fetch-tok", null);
    mxText("mx-fetch-tok-h", null);
    mxText("mx-evict-tok", null);
    mxText("mx-evict-tok-h", null);
    mxText("mx-reject-tok", null);
    mxText("mx-reject-tok-h", null);
    return;
  }
  const active = Number(dec.token_active) || 0;
  const missing = Number(dec.token_missing) || 0;
  const fetched = Number(dec.token_fetched) || 0;
  mxText("mx-req-tok", fmtInt(active));
  mxText("mx-req-tok-h", "top-k × MoE layers");
  mxText("mx-miss-tok", fmtInt(missing));
  mxText("mx-miss-tok-h", hasVal(tok.miss_rate) ? (100 * Number(tok.miss_rate)).toFixed(1) + "% miss" : "this token");
  mxText("mx-fetch-tok", fmtInt(fetched));
  mxText("mx-fetch-tok-h", "PCIe H2D");
  mxText("mx-evict-tok", fmtInt(fetched));
  mxText("mx-evict-tok-h", "GPU slot replacements");
  mxText("mx-reject-tok", fmtInt(Math.max(0, missing - fetched)));
  mxText("mx-reject-tok-h", "CPU MoE overflow");
}

function renderXfer(xfer) {
  if (hasVal(xfer.pcie_gbs)) {
    mxText("mx-h2d-bw", Number(xfer.pcie_gbs).toFixed(1) + " GB/s");
    mxText("mx-h2d-bw-h", "benched overlap gather");
  } else {
    mxText("mx-h2d-bw", null);
    mxText("mx-h2d-bw-h", null);
  }
  if (hasVal(xfer.h2d_bytes)) {
    mxText("mx-h2d-bytes", fmtBytes(xfer.h2d_bytes));
    mxText("mx-h2d-bytes-h", "fetched × expert");
  } else {
    mxText("mx-h2d-bytes", null);
    mxText("mx-h2d-bytes-h", null);
  }
  mxText("mx-xfer-overlap", hasVal(xfer.copy_overlap_pct)
    ? Number(xfer.copy_overlap_pct).toFixed(1) + "%"
    : null);
}

function makeMxSample(decodeTps, wall, hit, tok, xfer, routes, dec, ub, kpis) {
  if (!(wall > 0.05)) return null;
  const tps = Number(decodeTps) > 0 ? Number(decodeTps) : 0;
  const misses = kpis.gpu_misses != null ? Number(kpis.gpu_misses)
    : (hasVal(dec.token_missing) ? Number(dec.token_missing) : null);
  const fetched = hasVal(dec.token_fetched) ? Number(dec.token_fetched) : null;
  const cpuN = kpis.cpu_routes != null ? Number(kpis.cpu_routes)
    : (routes.cpu != null ? Number(routes.cpu)
      : (misses != null && fetched != null ? Math.max(0, misses - fetched) : null));
  let h2dBytes = kpis.h2d_bytes != null ? Number(kpis.h2d_bytes)
    : (hasVal(xfer.h2d_bytes) ? Number(xfer.h2d_bytes) : null);
  if (h2dBytes == null && fetched && ub.moe_per_expert) h2dBytes = fetched * ub.moe_per_expert;
  const h2dMb = h2dBytes != null ? h2dBytes / 1e6 : null;
  const evict = kpis.evictions != null ? Number(kpis.evictions) : fetched;
  const refetch = kpis.refetches != null ? Number(kpis.refetches) : null;
  let h2dBrTot = kpis.h2d_branch_total_ms != null ? Number(kpis.h2d_branch_total_ms) : null;
  if (h2dBrTot == null && fetched === 0) h2dBrTot = 0;
  if (h2dBrTot == null && h2dBytes && xfer.pcie_gbs) h2dBrTot = h2dBytes / (Number(xfer.pcie_gbs) * 1e6);
  let cpuBrTot = kpis.cpu_branch_total_ms != null ? Number(kpis.cpu_branch_total_ms) : null;
  if (cpuBrTot == null && cpuN === 0) cpuBrTot = 0;
  if (cpuBrTot == null && hasVal(tok.cpu_ms)) cpuBrTot = Number(tok.cpu_ms);
  if (cpuBrTot == null && cpuN && ub.moe_per_expert && xfer.cpu_gbs) {
    cpuBrTot = (cpuN * ub.moe_per_expert) / (Number(xfer.cpu_gbs) * 1e6);
  }
  let imb = kpis.hybrid_imbalance_ms != null ? Number(kpis.hybrid_imbalance_ms) : null;
  if (imb == null && h2dBrTot != null && cpuBrTot != null) imb = Math.abs(h2dBrTot - cpuBrTot);
  const policyUs = kpis.policy_us_token != null ? Number(kpis.policy_us_token)
    : (hasVal(tok.policy_us) ? Number(tok.policy_us) : null);
  return {
    tps,
    wall: Number(wall),
    hit: Number.isFinite(hit) && hit >= 0 ? 100 * hit : (kpis.gpu_hit_pct != null ? Number(kpis.gpu_hit_pct) : null),
    misses,
    h2dBytes,
    h2dMb,
    cpuN,
    evict,
    refetch,
    h2dBrTot,
    cpuBrTot,
    imb,
    policyUs: Number.isFinite(policyUs) ? policyUs : null,
  };
}

function renderKpiStrip(s) {
  const ids = [
    "kpi-hit","kpi-miss","kpi-h2d-b","kpi-h2d-br-tot","kpi-cpu-n",
    "kpi-cpu-br-tot","kpi-imbalance","kpi-evict","kpi-refetch","kpi-wall",
  ];
  if (!s) {
    ids.forEach((id) => mxText(id, null));
    return;
  }
  mxText("kpi-hit", s.hit != null ? s.hit.toFixed(1) + "%" : null);
  mxText("kpi-miss", s.misses != null ? fmtInt(s.misses) : null);
  mxText("kpi-h2d-b", s.h2dBytes != null ? fmtBytes(s.h2dBytes) : null);
  mxText("kpi-h2d-br-tot", s.h2dBrTot != null ? s.h2dBrTot.toFixed(1) : null);
  mxText("kpi-cpu-n", s.cpuN != null ? fmtInt(s.cpuN) : null);
  mxText("kpi-cpu-br-tot", s.cpuBrTot != null ? s.cpuBrTot.toFixed(1) : null);
  mxText("kpi-imbalance", s.imb != null ? s.imb.toFixed(1) : null);
  mxText("kpi-evict", s.evict != null ? fmtInt(s.evict) : null);
  mxText("kpi-refetch", s.refetch != null ? fmtInt(s.refetch) : null);
  mxText("kpi-wall", s.wall != null ? s.wall.toFixed(1) : null);
}

// Always-on t/s series: record the webui's decode throughput on every stats
// refresh, unconditionally — this is what users want plotted/copyable, and it
// must not depend on the moe_stats wall_ms gate that makeMxSample enforces.
function pushDecodeTpsSample(tps) {
  const v = Number(tps);
  if (!isFinite(v) || v <= 0) return;
  if (!mxRun.t0) mxRun.t0 = Date.now();
  mxRun.samples.push({
    i: mxRun.samples.length + 1,
    t_s: (Date.now() - mxRun.t0) / 1000,
    tps: v,
    wall: null, hit: null, misses: null, h2dBytes: null, h2dMb: null,
    cpuN: null, evict: null, refetch: null, h2dBrTot: null, cpuBrTot: null,
    imb: null, policyUs: null,
  });
  if (mxRun.samples.length > MX_RUN_MAX) mxRun.samples.shift();
  renderMxSeriesTable();
}

function pushMxCorr(sample) {
  if (!sample) return;
  const prev = mxCorr[mxCorr.length - 1];
  const close = (a, b) => Math.abs((a || 0) - (b || 0)) < 0.05;
  if (prev
    && close(prev.tps, sample.tps)
    && close(prev.wall, sample.wall)
    && close(prev.hit, sample.hit)
    && close(prev.misses, sample.misses)
    && close(prev.h2dMb, sample.h2dMb)
    && close(prev.h2dBrTot, sample.h2dBrTot)
    && close(prev.cpuBrTot, sample.cpuBrTot)
    && close(prev.imb, sample.imb)
    && close(prev.evict, sample.evict)
    && close(prev.policyUs, sample.policyUs)) {
    return;
  }
  if (!mxRun.t0) mxRun.t0 = Date.now();
  const rec = Object.assign({
    i: mxRun.samples.length + 1,
    t_s: (Date.now() - mxRun.t0) / 1000,
  }, sample);
  mxRun.samples.push(rec);
  if (mxRun.samples.length > MX_RUN_MAX) mxRun.samples.shift();
  mxCorr.push(rec);
  if (mxCorr.length > MX_CORR_MAX) mxCorr.shift();
  renderMxSeriesTable();
}

const MX_SERIES_COLS = [
  ["i", "i", 0],
  ["t_s", "t_s", 2],
  ["tps", "gen_throughput_tps", 2],
  ["wall", "wall_ms", 2],
  ["hit", "gpu_hit_pct", 1],
  ["misses", "gpu_misses", 0],
  ["h2dMb", "h2d_mb", 3],
  ["h2dBrTot", "h2d_branch_ms", 2],
  ["cpuN", "cpu_routes", 0],
  ["cpuBrTot", "cpu_branch_ms", 2],
  ["imb", "imbalance_ms", 2],
  ["evict", "evictions", 0],
  ["policyUs", "policy_us", 2],
];

function seriesNum(v, digits) {
  if (v == null || !Number.isFinite(v)) return "";
  return digits === 0 ? String(Math.round(v)) : Number(v).toFixed(digits);
}

function mxSeriesMarkdown(samples) {
  const headers = MX_SERIES_COLS.map((c) => c[1]);
  const lines = [
    "| " + headers.join(" | ") + " |",
    "| " + headers.map(() => "---").join(" | ") + " |",
  ];
  for (const s of samples) {
    lines.push("| " + MX_SERIES_COLS.map(([k, , d]) => seriesNum(s[k], d)).join(" | ") + " |");
  }
  return lines.join("\n");
}

function yamlVal(v) {
  if (v == null || v === "") return "null";
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return JSON.stringify(v);
}

function mxRunDocument() {
  const geo = (lastCache && lastCache.geometry) || {};
  const stats = lastStats || {};
  const gpu = (stats.gpus && stats.gpus[0]) || {};
  const model = stats.model || {};
  const samples = mxRun.samples.slice();
  const tps = samples.map((s) => s.tps).filter((v) => Number.isFinite(v));
  const mean = tps.length ? tps.reduce((a, b) => a + b, 0) / tps.length : null;
  const proto = BENCH_PROTOCOL;
  const held = {
    model: MODEL,
    quant: geo.quant_backend || null,
    dtype: geo.dtype || null,
    prompt_index: mxRun.meta.prompt_index || null,
    prompt_label: mxRun.meta.prompt_label || null,
    temperature: proto.temperature,
    top_p: proto.top_p,
    top_k: proto.top_k,
    seed: proto.seed,
    max_tokens: proto.max_tokens,
    ignore_eos: proto.ignore_eos,
    reasoning_effort: proto.reasoning_effort,
    moe_cache_size: geo.moe_cache_size || null,
    moe_cache_policy: geo.moe_cache_policy || null,
    moe_strategy: geo.moe_strategy || null,
    moe_hybrid_max_fetch: geo.moe_hybrid_max_fetch != null ? geo.moe_hybrid_max_fetch : null,
    moe_freq_decay_interval: geo.moe_freq_decay_interval != null ? geo.moe_freq_decay_interval : null,
    moe_freq_protect_frac: geo.moe_freq_protect_frac != null ? geo.moe_freq_protect_frac : null,
    freq_init: "engine-lifetime counters; restart ki serve for zeros",
    initial_cache: "engine-lifetime occupancy; restart ki serve for a cold start",
    warmup: "engine CUDA-graph warmup only; bench does not extra-warmup",
    gpu: gpu.name || null,
    attention_backend: geo.attention_backend || null,
    attn: model.attn || null,
  };
  const meta = {
    schema: "kernel_inference.metrics-run.v1",
    saved_at: new Date().toISOString(),
    started_at: mxRun.t0 ? new Date(mxRun.t0).toISOString() : null,
    held_constant: held,
    n_samples: samples.length,
    graph_window: MX_CORR_MAX,
    mean_decode_tps: mean != null ? Number(mean.toFixed(2)) : null,
    ctx: MODEL_CTX || null,
    num_experts: geo.num_experts || null,
    num_moe_layers: geo.num_moe_layers || null,
  };
  const heldLines = Object.keys(held).map((k) => `  ${k}: ${yamlVal(held[k])}`);
  const md = [
    "---",
    `schema: ${meta.schema}`,
    `saved_at: ${meta.saved_at}`,
    `started_at: ${meta.started_at || ""}`,
    "held_constant:",
    ...heldLines,
    `n_samples: ${meta.n_samples}`,
    `mean_decode_tps: ${meta.mean_decode_tps}`,
    "---",
    "",
    "# Kernel-inference placement-policy series",
    "",
    "Compare two saves only when every `held_constant` field matches except `moe_cache_policy`.",
    "Restart `ki serve` between policies so GPU occupancy and frequency counters start equal.",
    "",
    "One row per metrics sample. Graph UI shows the last 80 points; this table is the current run.",
    "",
    mxSeriesMarkdown(samples),
    "",
  ].join("\n");
  return { meta, samples, markdown: md };
}

function renderMxSeriesTable() {
  const body = document.querySelector("#mx-series-table tbody");
  const ta = $("mx-series-md");
  const sub = $("mx-series-sub");
  const samples = mxRun.samples;
  const n = samples.length;
  if (sub) {
    sub.textContent = n
      ? `${n} sample${n === 1 ? "" : "s"} this run · graph shows last ${Math.min(n, MX_CORR_MAX)}`
        + (n > 500 ? " · table shows last 500" : "")
      : "0 samples · copy or save for an LLM";
  }
  const empty = !n;
  ["mx-series-copy", "mx-series-save", "mx-run-save"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = empty;
  });
  if (!body) return;
  if (!n) {
    body.innerHTML = `<tr><td colspan="13" class="na">Waiting for decode samples…</td></tr>`;
    if (ta) ta.value = "";
    return;
  }
  const shown = samples.length > 500 ? samples.slice(-500) : samples;
  body.innerHTML = shown.map((s) =>
    "<tr>" + MX_SERIES_COLS.map(([k, , d]) => `<td>${esc(seriesNum(s[k], d) || "—")}</td>`).join("") + "</tr>"
  ).join("");
  if (ta) ta.value = mxSeriesMarkdown(samples);
  const wrap = document.querySelector(".mx-series-wrap");
  if (wrap) wrap.scrollTop = wrap.scrollHeight;
}

function beginMxRun(reason) {
  mxRun.t0 = Date.now();
  mxRun.samples = [];
  mxRun.meta = { reason: reason || "session", started_at: new Date().toISOString() };
  mxCorr.length = 0;
  renderMxSeriesTable();
  scheduleMxDraw();
}

function stampMxRunFile() {
  const d = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function saveMxRun() {
  if (!mxRun.samples.length) return;
  const doc = mxRunDocument();
  const policy = ((doc.meta.held_constant && doc.meta.held_constant.moe_cache_policy) || "policy")
    .replace(/[^a-z0-9+_-]/gi, "");
  const base = `kernel-inference-run-${policy}-${stampMxRunFile()}`;
  const blob = new Blob([doc.markdown], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = base + ".md";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(a.href);
  const status = $("place-bench-status");
  if (status && !bench.running) {
    status.textContent = `saved ${doc.meta.n_samples} samples · ${base}.md`;
  }
}

async function copyMxSeriesMarkdown() {
  if (!mxRun.samples.length) return;
  const text = mxRunDocument().markdown;
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = $("mx-series-md");
    if (ta) {
      const prev = ta.value;
      ta.value = text;
      ta.focus();
      ta.select();
      document.execCommand("copy");
      ta.value = prev;
    }
  }
  const btn = $("mx-series-copy");
  if (btn) {
    const label = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = label; }, 1200);
  }
}

function pearson(pairs) {
  if (pairs.length < 6) return null;
  let sx = 0, sy = 0;
  for (const [x, y] of pairs) { sx += x; sy += y; }
  const n = pairs.length, mx = sx / n, my = sy / n;
  let num = 0, dx = 0, dy = 0;
  for (const [x, y] of pairs) {
    const a = x - mx, b = y - my;
    num += a * b; dx += a * a; dy += b * b;
  }
  const den = Math.sqrt(dx * dy);
  return den < 1e-12 ? null : num / den;
}

function corrPairs(hist, a, b) {
  const out = [];
  for (const s of hist) {
    if (s[a] == null || s[b] == null || !Number.isFinite(s[a]) || !Number.isFinite(s[b])) continue;
    out.push([s[a], s[b]]);
  }
  return out;
}

function fmtR(r) {
  if (r == null || !Number.isFinite(r)) return "n/a";
  return (r >= 0 ? "+" : "") + r.toFixed(2);
}

function axisRange(vals, floor0) {
  const xs = vals.filter((v) => v != null && Number.isFinite(v));
  if (!xs.length) return { lo: 0, hi: 1 };
  let lo = Math.min(...xs), hi = Math.max(...xs);
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  if (floor0 && lo > 0) lo = 0;
  return { lo, hi };
}

function prettyTicks(lo, hi, maxN) {
  const n = maxN == null ? 5 : maxN;
  if (!(hi > lo)) return [lo, hi];
  const span = hi - lo;
  const raw = span / Math.max(1, n - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = norm >= 7.5 ? 10 * mag : norm >= 3 ? 5 * mag : norm >= 1.5 ? 2 * mag : mag;
  const start = Math.ceil((lo - step * 1e-9) / step) * step;
  const ticks = [];
  for (let v = start; v <= hi + step * 1e-6; v += step) ticks.push(v);
  return ticks.length ? ticks : [lo, hi];
}

function mplFont(ctx, px) {
  ctx.font = px + "px 'DejaVu Sans', 'Liberation Sans', Arial, sans-serif";
}

function mxX(i, n, plot) {
  if (n <= 1) return (plot.l + plot.w - plot.r) / 2;
  return plot.l + (plot.w - plot.l - plot.r) * i / (n - 1);
}

function mxY(v, range, y0, y1) {
  if (!range || v == null || !Number.isFinite(v) || !(range.hi > range.lo)) return null;
  return y1 - (v - range.lo) / (range.hi - range.lo) * (y1 - y0);
}

function mxIndexFromX(x, plot) {
  const n = mxCorr.length;
  if (n < 1 || !plot) return null;
  if (n === 1) return 0;
  const t = (x - plot.l) / Math.max(1, plot.w - plot.l - plot.r);
  return Math.round(Math.max(0, Math.min(1, t)) * (n - 1));
}

function mxYInv(y, range, y0, y1) {
  if (!range || !(y1 > y0)) return null;
  return range.lo + (range.hi - range.lo) * (y1 - y) / (y1 - y0);
}

function mxHoverAxis(cy, plot) {
  if (!plot || cy == null) return null;
  const fmt = (v, d) => (v == null || !Number.isFinite(v) ? NA : Number(v).toFixed(d));
  if (cy >= plot.top0 && cy <= plot.top1) {
    return "y = " + fmt(mxYInv(cy, plot.tpsR, plot.top0, plot.top1), 2) + " tok/s"
      + " · " + fmt(mxYInv(cy, plot.wallR, plot.top0, plot.top1), 2) + " ms";
  }
  if (cy >= plot.mid0 && cy <= plot.mid1) {
    return "y = " + fmt(mxYInv(cy, plot.hitR, plot.mid0, plot.mid1), 1) + "%"
      + " · " + fmt(mxYInv(cy, plot.missR, plot.mid0, plot.mid1), 1) + " misses";
  }
  if (cy >= plot.bot0 && cy <= plot.bot1) {
    return "y = " + fmt(mxYInv(cy, plot.expR, plot.bot0, plot.bot1), 2) + " ms"
      + " · " + fmt(mxYInv(cy, plot.evR, plot.bot0, plot.bot1), 1) + " evict";
  }
  return null;
}

function placeMxTip(sample, i, n) {
  const tip = $("mx-tps-tip");
  if (!tip || !mxHoverPt) {
    if (tip) tip.hidden = true;
    return;
  }
  const ny = (v, d) => (v == null || !Number.isFinite(v) ? NA : Number(v).toFixed(d));
  const yLine = mxHoverAxis(mxHoverPt.cy, mxPlot);
  let html = `<div class="xy">x = ${i != null ? (i + 1) + "/" + n : NA}`
    + (yLine ? `<br>${yLine}` : "") + "</div>";
  if (sample) {
    html += `<div><span class="mx-sw" style="background:#72e6a5"></span> tok/s <b>${ny(sample.tps, 2)}</b></div>`
      + `<div><span class="mx-sw" style="background:#ff7b7b"></span> wall <b>${ny(sample.wall, 2)}</b> ms</div>`
      + `<div><span class="mx-sw" style="background:#75b7ff"></span> hit <b>${ny(sample.hit, 1)}</b>%</div>`
      + `<div><span class="mx-sw" style="background:#f4c56b"></span> miss <b>${sample.misses != null ? fmtInt(sample.misses) : NA}</b></div>`
      + `<div><span class="mx-sw" style="background:#ae8cff"></span> H2D <b>${ny(sample.h2dMb, 2)}</b> MB</div>`
      + `<div><span class="mx-sw" style="background:#75b7ff"></span> H2D br <b>${ny(sample.h2dBrTot, 2)}</b> ms</div>`
      + `<div><span class="mx-sw" style="background:#f4c56b"></span> CPU br <b>${ny(sample.cpuBrTot, 2)}</b> ms</div>`
      + `<div><span class="mx-sw" style="background:#ae8cff"></span> imb <b>${ny(sample.imb, 2)}</b> ms</div>`;
  }
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14;
  const tw = tip.offsetWidth || 160;
  const th = tip.offsetHeight || 80;
  let left = mxHoverPt.x + pad;
  let top = mxHoverPt.y + pad;
  if (left + tw > window.innerWidth - 8) left = mxHoverPt.x - tw - 10;
  if (top + th > window.innerHeight - 8) top = mxHoverPt.y - th - 10;
  tip.style.left = Math.max(8, left) + "px";
  tip.style.top = Math.max(8, top) + "px";
}

function onMxChartMove(e) {
  const c = $("mx-throughput");
  if (!c || e.pointerType === "touch" && !e.isPrimary) return;
  const rect = c.getBoundingClientRect();
  mxHoverPt = {
    x: e.clientX,
    y: e.clientY,
    cx: e.clientX - rect.left,
    cy: e.clientY - rect.top,
  };
  drawMxThroughput({ hover: true });
}

function onMxChartLeave() {
  mxHoverI = null;
  mxHoverPt = null;
  const tip = $("mx-tps-tip");
  if (tip) tip.hidden = true;
  drawMxThroughput({ hover: true });
}

let mxDrawRaf = 0;
function scheduleMxDraw() {
  if (mxDrawRaf) return;
  mxDrawRaf = requestAnimationFrame(() => {
    mxDrawRaf = 0;
    drawMxThroughput(mxHoverPt ? { hover: true } : undefined);
  });
}

function bindMxChartHover() {
  const wrap = $("mx-chart");
  if (!wrap || mxHoverBound) return;
  mxHoverBound = true;
  wrap.addEventListener("pointermove", onMxChartMove);
  wrap.addEventListener("pointerleave", onMxChartLeave);
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(scheduleMxDraw);
    ro.observe(wrap);
  }
}

function fmtTick(v) {
  const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0);
  if (Math.abs(v - Math.round(v)) < 0.05) return String(Math.round(v));
  return v.toFixed(1);
}

function mplYLabel(ctx, text, x, y0, y1, color) {
  ctx.save();
  ctx.fillStyle = color;
  mplFont(ctx, 10);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.translate(x, (y0 + y1) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(text, 0, 0);
  ctx.restore();
}

function mplLegend(ctx, x, y, items) {
  const pad = 6, row = 13, sw = 16;
  mplFont(ctx, 9);
  let maxW = 0;
  items.forEach((it) => { maxW = Math.max(maxW, ctx.measureText(it.label).width); });
  const boxW = pad * 2 + sw + 6 + maxW;
  const boxH = pad * 2 + items.length * row - 2;
  ctx.fillStyle = "rgba(16,20,27,0.92)";
  ctx.strokeStyle = "#9aa3ad";
  ctx.lineWidth = 0.8;
  ctx.fillRect(x, y, boxW, boxH);
  ctx.strokeRect(x, y, boxW, boxH);
  items.forEach((it, i) => {
    const yy = y + pad + i * row + 4;
    ctx.strokeStyle = it.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(x + pad, yy);
    ctx.lineTo(x + pad + sw, yy);
    ctx.stroke();
    ctx.fillStyle = "#d6dde6";
    mplFont(ctx, 9);
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, x + pad + sw + 6, yy);
  });
}

function mplPanel(ctx, plot, y0, y1, leftRange, rightRange, leftTicks, rightTicks, xTicks, xLabels) {
  const x0 = plot.l, x1 = plot.w - plot.r;
  ctx.fillStyle = "#10141b";
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.strokeStyle = "rgba(197,205,214,0.16)";
  ctx.lineWidth = 0.8;
  ctx.setLineDash([2, 3]);
  leftTicks.forEach((v) => {
    const y = mxY(v, leftRange, y0, y1);
    if (y == null) return;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x1, y); ctx.stroke();
  });
  ctx.setLineDash([]);
  ctx.strokeStyle = "#c5cdd6";
  ctx.lineWidth = 1;
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0 - 1, y1 - y0 - 1);
  mplFont(ctx, 9);
  ctx.fillStyle = "#c5cdd6";
  ctx.textBaseline = "middle";
  leftTicks.forEach((v) => {
    const y = mxY(v, leftRange, y0, y1);
    if (y == null) return;
    ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 - 4, y); ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(fmtTick(v), x0 - 6, y);
  });
  if (rightRange && rightTicks) {
    rightTicks.forEach((v) => {
      const y = mxY(v, rightRange, y0, y1);
      if (y == null) return;
      ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x1 + 4, y); ctx.stroke();
      ctx.textAlign = "left";
      ctx.fillText(fmtTick(v), x1 + 6, y);
    });
  }
  if (xTicks) {
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    xTicks.forEach((v, i) => {
      const x = mxX(v, plot.n, plot);
      ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x, y1 + 4); ctx.stroke();
      if (xLabels) ctx.fillText(String(v + 1), x, y1 + 6);
    });
  }
}

function mplLine(ctx, hist, key, range, y0, y1, plot, color) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(plot.l, y0, plot.w - plot.l - plot.r, y1 - y0);
  ctx.clip();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  let started = false;
  hist.forEach((s, i) => {
    const y = mxY(s[key], range, y0, y1);
    if (y == null) { started = false; return; }
    const x = mxX(i, hist.length, plot);
    if (!started) { ctx.moveTo(x, y); started = true; }
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

function mxChartCssSize() {
  const wrap = $("mx-chart");
  const c = $("mx-throughput");
  const box = wrap || c;
  if (!box) return { w: 0, h: 0 };
  return { w: Math.max(0, box.clientWidth), h: Math.max(0, box.clientHeight) };
}

function mxContext(c) {
  return c.getContext("2d", { alpha: false, willReadFrequently: true }) || c.getContext("2d");
}

function drawMxThroughput(opts) {
  const c = $("mx-throughput");
  const legend = $("mx-tps-legend");
  const sub = $("mx-tps-sub");
  if (!c || !c.getContext) return;
  const { w: cssW, h: cssH } = mxChartCssSize();
  if (cssW < 8 || cssH < 8) {
    bindMxChartHover();
    return;
  }
  const hover = !!(opts && opts.hover);
  const maxSide = 4096;
  let dpr = window.devicePixelRatio || 1;
  if (!Number.isInteger(dpr)) dpr = 1;
  if (cssW * dpr > maxSide) dpr = maxSide / cssW;
  if (cssH * dpr > maxSide) dpr = Math.min(dpr, maxSide / cssH);
  const wantW = Math.max(1, Math.round(cssW * dpr));
  const wantH = Math.max(1, Math.round(cssH * dpr));
  if (c.width !== wantW || c.height !== wantH) {
    c.width = wantW;
    c.height = wantH;
  }
  const ctx = mxContext(c);
  if (!ctx) return;
  ctx.setTransform(wantW / cssW, 0, 0, wantH / cssH, 0, 0);
  const w = cssW, h = cssH;
  ctx.fillStyle = "#10141b";
  ctx.fillRect(0, 0, w, h);
  const hist = mxCorr;
  const plot = {
    l: 54, r: 72, t: 8, b: 26, mid: 12,
    w: w, h: h, n: hist.length || 2,
  };
  const avail = h - plot.t - plot.b - 2 * plot.mid;
  const ph = avail / 3;
  plot.top0 = plot.t;
  plot.top1 = plot.t + ph;
  plot.mid0 = plot.top1 + plot.mid;
  plot.mid1 = plot.mid0 + ph;
  plot.bot0 = plot.mid1 + plot.mid;
  plot.bot1 = plot.bot0 + ph;
  plot.tpsR = axisRange(hist.map((s) => s.tps), true);
  plot.wallR = axisRange(hist.map((s) => s.wall), true);
  plot.hitR = { lo: 0, hi: 100 };
  plot.missR = axisRange(hist.map((s) => s.misses), true);
  plot.h2dMbR = axisRange(hist.map((s) => s.h2dMb), true);
  plot.expR = axisRange(
    hist.map((s) => s.h2dBrTot).concat(hist.map((s) => s.cpuBrTot)).concat(hist.map((s) => s.imb)),
    true
  );
  plot.evR = axisRange(hist.map((s) => s.evict).concat(hist.map((s) => s.refetch)), true);
  mxPlot = plot;
  if (mxHoverPt) mxHoverI = mxIndexFromX(mxHoverPt.cx, plot);

  const tpsTicks = prettyTicks(plot.tpsR.lo, plot.tpsR.hi, 4);
  const wallTicks = prettyTicks(plot.wallR.lo, plot.wallR.hi, 4);
  const hitTicks = [0, 25, 50, 75, 100];
  const missTicks = prettyTicks(plot.missR.lo, plot.missR.hi, 4);
  const expTicks = prettyTicks(plot.expR.lo, plot.expR.hi, 4);
  const evTicks = prettyTicks(plot.evR.lo, plot.evR.hi, 4);
  const xTicks = hist.length === 0 ? [0, 1]
    : hist.length === 1 ? [0]
    : [...new Set(prettyTicks(0, hist.length - 1, Math.min(8, hist.length)).map((v) => (
      Math.round(Math.max(0, Math.min(hist.length - 1, v)))
    )))];

  mplPanel(ctx, plot, plot.top0, plot.top1, plot.tpsR, plot.wallR, tpsTicks, wallTicks, xTicks, false);
  mplPanel(ctx, plot, plot.mid0, plot.mid1, plot.hitR, plot.missR, hitTicks, missTicks, xTicks, false);
  mplPanel(ctx, plot, plot.bot0, plot.bot1, plot.expR, plot.evR, expTicks, evTicks, xTicks, true);
  mplYLabel(ctx, "tok/s", 12, plot.top0, plot.top1, "#72e6a5");
  mplYLabel(ctx, "token wall (ms)", w - 14, plot.top0, plot.top1, "#ff7b7b");
  mplYLabel(ctx, "GPU hit %", 12, plot.mid0, plot.mid1, "#75b7ff");
  mplYLabel(ctx, "misses", w - 14, plot.mid0, plot.mid1, "#f4c56b");
  mplYLabel(ctx, "branch (ms)", 12, plot.bot0, plot.bot1, "#75b7ff");
  mplYLabel(ctx, "evict / refetch", w - 14, plot.bot0, plot.bot1, "#ff7b7b");
  ctx.fillStyle = "#c5cdd6";
  mplFont(ctx, 10);
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("sample", (plot.l + w - plot.r) / 2, h - 2);

  if (hist.length) {
    mplLine(ctx, hist, "tps", plot.tpsR, plot.top0, plot.top1, plot, "#72e6a5");
    mplLine(ctx, hist, "wall", plot.wallR, plot.top0, plot.top1, plot, "#ff7b7b");
    mplLine(ctx, hist, "hit", plot.hitR, plot.mid0, plot.mid1, plot, "#75b7ff");
    mplLine(ctx, hist, "misses", plot.missR, plot.mid0, plot.mid1, plot, "#f4c56b");
    mplLine(ctx, hist, "h2dMb", plot.h2dMbR, plot.mid0, plot.mid1, plot, "#ae8cff");
    mplLine(ctx, hist, "h2dBrTot", plot.expR, plot.bot0, plot.bot1, plot, "#75b7ff");
    mplLine(ctx, hist, "cpuBrTot", plot.expR, plot.bot0, plot.bot1, plot, "#f4c56b");
    mplLine(ctx, hist, "imb", plot.expR, plot.bot0, plot.bot1, plot, "#ae8cff");
    mplLine(ctx, hist, "evict", plot.evR, plot.bot0, plot.bot1, plot, "#ff7b7b");
    mplLine(ctx, hist, "refetch", plot.evR, plot.bot0, plot.bot1, plot, "#c9d2dd");
    if (hist.length === 1) {
      const s = hist[0];
      const x = mxX(0, 1, plot);
      const mark = (v, range, y0, y1, color) => {
        const y = mxY(v, range, y0, y1);
        if (y == null) return;
        ctx.fillStyle = color;
        ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill();
      };
      mark(s.tps, plot.tpsR, plot.top0, plot.top1, "#72e6a5");
      mark(s.wall, plot.wallR, plot.top0, plot.top1, "#ff7b7b");
      mark(s.hit, plot.hitR, plot.mid0, plot.mid1, "#75b7ff");
      mark(s.misses, plot.missR, plot.mid0, plot.mid1, "#f4c56b");
      mark(s.h2dMb, plot.h2dMbR, plot.mid0, plot.mid1, "#ae8cff");
      mark(s.h2dBrTot, plot.expR, plot.bot0, plot.bot1, "#75b7ff");
      mark(s.cpuBrTot, plot.expR, plot.bot0, plot.bot1, "#f4c56b");
      mark(s.imb, plot.expR, plot.bot0, plot.bot1, "#ae8cff");
      mark(s.evict, plot.evR, plot.bot0, plot.bot1, "#ff7b7b");
    }
  }

  mplLegend(ctx, plot.l + 8, plot.top0 + 6, [
    { color: "#72e6a5", label: "tok/s" },
    { color: "#ff7b7b", label: "token wall (ms)" },
  ]);
  mplLegend(ctx, plot.l + 8, plot.mid0 + 6, [
    { color: "#75b7ff", label: "GPU hit %" },
    { color: "#f4c56b", label: "misses" },
    { color: "#ae8cff", label: "H2D MB/token" },
  ]);
  mplLegend(ctx, plot.l + 8, plot.bot0 + 6, [
    { color: "#75b7ff", label: "H2D branch total" },
    { color: "#f4c56b", label: "CPU branch total" },
    { color: "#ae8cff", label: "hybrid imbalance" },
    { color: "#ff7b7b", label: "evictions" },
    { color: "#c9d2dd", label: "refetches" },
  ]);

  if (mxHoverI != null && hist[mxHoverI]) {
    const i = mxHoverI;
    const s = hist[i];
    const x = mxX(i, hist.length, plot);
    ctx.strokeStyle = "rgba(214,221,230,.55)";
    ctx.lineWidth = 0.9;
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, plot.top0); ctx.lineTo(x, plot.bot1); ctx.stroke();
    ctx.setLineDash([]);
    const mark = (v, range, y0, y1, color) => {
      const y = mxY(v, range, y0, y1);
      if (y == null) return;
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(x, y, 3.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#10141b";
      ctx.lineWidth = 1;
      ctx.stroke();
    };
    mark(s.tps, plot.tpsR, plot.top0, plot.top1, "#72e6a5");
    mark(s.wall, plot.wallR, plot.top0, plot.top1, "#ff7b7b");
    mark(s.hit, plot.hitR, plot.mid0, plot.mid1, "#75b7ff");
    mark(s.misses, plot.missR, plot.mid0, plot.mid1, "#f4c56b");
    mark(s.h2dMb, plot.h2dMbR, plot.mid0, plot.mid1, "#ae8cff");
    mark(s.h2dBrTot, plot.expR, plot.bot0, plot.bot1, "#75b7ff");
    mark(s.cpuBrTot, plot.expR, plot.bot0, plot.bot1, "#f4c56b");
    mark(s.imb, plot.expR, plot.bot0, plot.bot1, "#ae8cff");
    mark(s.evict, plot.evR, plot.bot0, plot.bot1, "#ff7b7b");
    mark(s.refetch, plot.evR, plot.bot0, plot.bot1, "#c9d2dd");
    placeMxTip(s, i, hist.length);
  } else if (mxHoverPt) {
    placeMxTip(null, null, hist.length);
  } else {
    const tip = $("mx-tps-tip");
    if (tip && !hover) tip.hidden = true;
  }

  if (hover) {
    bindMxChartHover();
    return;
  }

  if (!hist.length) {
    if (legend) legend.innerHTML = `<span class="na">${NA}</span>`;
    if (sub) sub.textContent = "3-panel · delivered tok/s";
    bindMxChartHover();
    return;
  }

  const last = hist[hist.length - 1];
  const rHitTps = pearson(corrPairs(hist, "hit", "tps"));
  const rHitWall = pearson(corrPairs(hist, "hit", "wall"));
  if (sub) {
    const bits = [];
    if (rHitTps != null) bits.push("hit↔tok/s " + fmtR(rHitTps));
    if (rHitWall != null) bits.push("hit↔wall " + fmtR(rHitWall));
    sub.textContent = bits.length ? bits.join(" · ") : "3-panel · delivered tok/s";
  }
  const item = (color, label, val) =>
    `<span class="mx-key"><span class="mx-sw" style="background:${color}"></span>${esc(label)} ${esc(val)}</span>`;
  const nv = (v, d, u) => (v == null || !Number.isFinite(v) ? NA : Number(v).toFixed(d) + (u || ""));
  if (legend) {
    legend.innerHTML = [
      item("#72e6a5", "tok/s", nv(last.tps, 1)),
      item("#ff7b7b", "wall", nv(last.wall, 1, " ms")),
      item("#75b7ff", "hit", nv(last.hit, 1, "%")),
      item("#f4c56b", "misses", last.misses != null ? fmtInt(last.misses) : NA),
      item("#ae8cff", "H2D", nv(last.h2dMb, 2, " MB")),
      item("#75b7ff", "H2D br", nv(last.h2dBrTot, 1, " ms")),
      item("#f4c56b", "CPU br", nv(last.cpuBrTot, 1, " ms")),
      item("#ae8cff", "imbal", nv(last.imb, 1, " ms")),
      item("#ff7b7b", "evict", last.evict != null ? fmtInt(last.evict) : NA),
    ].join("");
  }
  bindMxChartHover();
}

function wireEffort(reasoning) {
  const sel = $("chat-effort");
  if (!sel || !reasoning || !reasoning.gears || !reasoning.gears.length) return;
  const gears = reasoning.gears;
  const current = sel.value;
  sel.innerHTML = gears.map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join("");
  const pick = gears.includes(current) ? current : (reasoning.default || gears[0]);
  sel.value = pick;
}

function numOrNull(id) {
  const el = $(id);
  if (!el || el.value === "") return null;
  const n = Number(el.value);
  return Number.isFinite(n) ? n : null;
}

function playSampling() {
  const out = {};
  const temp = numOrNull("chat-temp");
  const topP = numOrNull("chat-top-p");
  const minP = numOrNull("chat-min-p");
  const topK = numOrNull("chat-top-k");
  const maxTok = numOrNull("chat-max-tok");
  const presence = numOrNull("chat-presence");
  const freq = numOrNull("chat-freq");
  if (temp != null) out.temperature = temp;
  if (topP != null) out.top_p = topP;
  if (minP != null) out.min_p = minP;
  if (topK != null) out.top_k = topK;
  if (maxTok != null) out.max_tokens = maxTok;
  if (presence != null) out.presence_penalty = presence;
  if (freq != null) out.frequency_penalty = freq;
  return out;
}

function setPlaySide(open) {
  $("play-side").classList.toggle("hidden", !open);
  $("play-side-show").classList.toggle("hidden", open);
}

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function inlineMd(s) {
  s = esc(s);
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s;
}

function renderMarkdown(src) {
  const lines = String(src || "").split("\n");
  const html = [];
  let inCode = false, buf = [];
  const flushCode = () => {
    if (!buf.length) return;
    html.push("<pre><code>" + esc(buf.join("\n")) + "</code></pre>");
    buf = [];
  };
  for (const line of lines) {
    if (line.startsWith("```")) {
      if (inCode) { flushCode(); inCode = false; }
      else { inCode = true; }
      continue;
    }
    if (inCode) { buf.push(line); continue; }
    if (!line.trim()) { html.push(""); continue; }
    if (line.startsWith("### ")) html.push("<h4>" + inlineMd(line.slice(4)) + "</h4>");
    else if (line.startsWith("## ")) html.push("<h3>" + inlineMd(line.slice(3)) + "</h3>");
    else if (line.startsWith("# ")) html.push("<h3>" + inlineMd(line.slice(2)) + "</h3>");
    else if (line.startsWith("- ")) html.push("<li>" + inlineMd(line.slice(2)) + "</li>");
    else html.push("<p>" + inlineMd(line) + "</p>");
  }
  if (inCode) flushCode();
  return html.join("");
}

function addBubble(role, text, extra) {
  const wrap = document.createElement("div");
  wrap.className = "msg " + role;
  const body = document.createElement("div");
  body.className = "body md";
  body.innerHTML = role === "assistant" ? renderMarkdown(text) : inlineMd(text);
  // Thinking first, answer below — matches the stream order and keeps the
  // final output in view instead of hiding it above an open reasoning block.
  if (extra) wrap.appendChild(extra);
  wrap.appendChild(body);
  $("messages").appendChild(wrap);
  $("messages").scrollTop = $("messages").scrollHeight;
  return body;
}

function makeReason() {
  const det = document.createElement("details");
  det.className = "reason";
  det.open = true;
  const sum = document.createElement("summary");
  sum.textContent = "Thinking";
  const body = document.createElement("div");
  body.className = "reason-body";
  det.appendChild(sum);
  det.appendChild(body);
  return { det, body, sum };
}

function setBusy(on) {
  $("chat-send").disabled = on;
  $("chat-stop").classList.toggle("hidden", !on);
}

function resetChat() {
  msgs.length = 0;
  $("messages").innerHTML = "";
}

async function sendChat() {
  const input = $("chat-input");
  const text = input.value.trim();
  if (!text || chatAbort) return;
  input.value = "";
  msgs.push({ role: "user", content: text });
  addBubble("user", text);
  const reason = makeReason();
  const bodyEl = addBubble("assistant", "", reason.det);
  let answer = "";
  let thinking = "";
  setBusy(true);
  chatAbort = new AbortController();
  try {
    const r = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: chatAbort.signal,
      body: JSON.stringify({
        model: MODEL,
        messages: msgs,
        stream: true,
        reasoning_effort: $("chat-effort").value,
        ...playSampling(),
      }),
    });
    if (!r.ok || !r.body) {
      const err = await r.json().catch(() => ({}));
      throw new Error(err.error || "HTTP " + r.status);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let finishReason = null;
    const applyEvent = (raw) => {
      for (const line of raw.split(/\r?\n/)) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        let ev;
        try { ev = JSON.parse(payload); } catch { continue; }
        const choice = ev.choices && ev.choices[0];
        if (ev.error) throw new Error(ev.error.message || "engine error");
        if (!choice) continue;
        if (choice.finish_reason) finishReason = choice.finish_reason;
        const delta = choice.delta || {};
        const msg = choice.message || {};
        const reasonDelta = delta.reasoning_content || delta.reasoning || msg.reasoning_content || "";
        let contentDelta = "";
        const takeContent = (v) => {
          if (typeof v === "string") return v;
          if (Array.isArray(v)) return v.map((p) => p && (p.text || p.content) || "").join("");
          return "";
        };
        contentDelta = takeContent(delta.content) || takeContent(msg.content);
        if (reasonDelta) {
          thinking += reasonDelta;
          reason.body.textContent = thinking;
          reason.sum.textContent = "Thinking (" + thinking.length + " chars)";
        }
        if (contentDelta) {
          if (!answer) reason.det.open = false;
          answer += contentDelta;
          bodyEl.innerHTML = renderMarkdown(answer);
        }
      }
    };
    const splitSse = () => {
      while (true) {
        const lf = buf.indexOf("\n\n");
        const crlf = buf.indexOf("\r\n\r\n");
        let idx = -1, sep = 2;
        if (lf >= 0 && (crlf < 0 || lf <= crlf)) { idx = lf; sep = 2; }
        else if (crlf >= 0) { idx = crlf; sep = 4; }
        if (idx < 0) break;
        applyEvent(buf.slice(0, idx));
        buf = buf.slice(idx + sep);
      }
    };
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      splitSse();
      $("messages").scrollTop = $("messages").scrollHeight;
    }
    buf += dec.decode();
    splitSse();
    if (buf.trim()) applyEvent(buf);
    if (answer) msgs.push({ role: "assistant", content: answer });
    if (!thinking) reason.det.remove();
    else reason.det.open = false;
    if (!answer && finishReason === "length") {
      bodyEl.innerHTML = "<p class='muted'>hit max tokens while thinking — raise Max tokens or lower Effort</p>";
    } else if (!answer && !thinking) {
      bodyEl.innerHTML = "<p class='muted'>empty reply" + (finishReason ? " (" + esc(finishReason) + ")" : "") + "</p>";
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      bodyEl.innerHTML = "<p class='muted'>error: " + esc(e.message) + "</p>";
    }
  } finally {
    chatAbort = null;
    setBusy(false);
  }
}

async function refreshRequests() {
  try {
    const data = await jget("/api/requests?limit=80");
    const tbody = document.querySelector("#req-table tbody");
    const rows = data.entries || [];
    if (!rows.length) {
      tbody.innerHTML = "<tr><td colspan=7>no requests yet</td></tr>";
      return;
    }
    tbody.innerHTML = rows.slice().reverse().map((rec) => {
      const toks = [rec.prompt_tokens, rec.completion_tokens].every((n) => n == null)
        ? "–"
        : `${fmtInt(rec.prompt_tokens)} → ${fmtInt(rec.completion_tokens)}`;
      const ts = (rec.ts || "").replace("T", " ").slice(0, 19);
      return `<tr>
        <td>${esc(ts)}</td>
        <td>${esc(rec.method || "")} ${esc(rec.path || "")}</td>
        <td>${esc(rec.status)}</td>
        <td>${fmtInt(rec.duration_ms)}</td>
        <td>${rec.ttft_ms == null ? "–" : fmtInt(rec.ttft_ms)}</td>
        <td>${toks}</td>
        <td>${esc(rec.error || "")}</td>
      </tr>`;
    }).join("");
  } catch (e) {
    document.querySelector("#req-table tbody").innerHTML =
      `<tr><td colspan=7>unavailable: ${esc(e.message)}</td></tr>`;
  }
}

const BENCH_PROTOCOL = {
  temperature: 0,
  top_p: 1,
  top_k: 1,
  seed: 0,
  max_tokens: 16384,
  ignore_eos: true,
  presence_penalty: 0,
  frequency_penalty: 0,
  reasoning_effort: "high",
};

const BENCH_PROMPTS = [
  "Work this with a full case analysis before answering. Let C_n be the nth Catalan number. Count the Dyck paths of semilength 12 that never touch the line y = x-3 after the start, and also avoid the points (5,8) and (8,5). Give the exact integer.",
  "Prove or disprove, in complete detail: every group of order 2025 is solvable, then classify all groups of order 2025 up to isomorphism. Show the Sylow counting at each step.",
  "You have 12 labelled prisoners, 12 boxes with random permutations of their labels, and the classic 50% strategy. Now generalize: n=2k prisoners, they may open k+3 boxes, and the permutation is known to be a product of at most 4 cycles. What is the exact success probability? Derive it from the cycle index.",
  "Write a correct lock-free MPSC queue in C11 atomics that also bounds memory, never ABA-loops, and stays wait-free for the producer. Then find a remaining race and patch it. Think until you are sure.",
  "A 4080 has 16.71 GiB. An MoE model has 36 layers × 128 experts, 13.23648 MB per expert slot, KV at 36864 B/token, SWA ratio 0.2. With memory_ratio 0.97 and 6.1 GB of non-cache residency, maximize expert slots then leftover KV. Show every byte of the budget and the unique feasible (slots, kv_tokens, swa_tokens) triple.",
  "Solve the 15-puzzle whose start is 8,7,6,5,4,3,2,1,0,15,14,13,12,11,10,9 (row-major, 0 empty). Give a shortest move sequence or a proof of minimality via pattern database bounds.",
  "Derive the closed form of the number of 3-colorings of the n×n grid graph with no two identical colors a knight's move apart. Compute it exactly for n=6. Show the transfer-matrix construction.",
  "Take SHA-256 of the UTF-8 string 'freetoken-placement' and treat the digest as a 256-bit integer N. Factor N-1 completely, then decide whether N is prime using a deterministic Miller–Rabin set. Show every witness.",
  "In ZFC without choice, is there a vector space with two bases of different cardinalities? Give a full argument, including where choice is used in the usual uniqueness proof, and a model-theoretic sketch of a counterexample if one exists.",
  "Compile this by hand to SSA then to a linear-scan register allocation for 4 registers, spilling minimally: a nested loop that computes the 20th Fibonacci via a closure that captures a mutable counter, with an exception path. Show live ranges.",
  "A Bayesian A/B test: 12 variants, each with a hierarchical Beta-Binomial, expected traffic 3e6, we must pick a winner in 7 days or lose $2.4e6 expected. Design the sequential stopping rule, the false-discovery control, and the prior. Simulate the decision boundary.",
  "Find all integer solutions to x^5 + y^5 + z^5 = 3xyz(x+y+z) with |x|,|y|,|z| ≤ 200. Use modular constraints first, then a descent. List every triple.",
  "You are given a 50-page poorly specified RFC for a new QUIC extension that adds expert-cache invalidation frames. Write the state machine, frame layout, and a proof that it cannot livelock with 0-RTT retry. Point out three ambiguities in the RFC you invent and resolve them.",
  "Reconstruct a likely 12-layer transformer block schedule for gpt-oss-style MoE decode on one 4080: kernel order, CUDA graph capture constraints, and where an expert miss inserts a host-to-device copy. Estimate per-token wall time from 13.2 MB misses over PCIe 4.0 x16.",
  "Let K be a number field of degree 8, Galois group D8, discriminant 3^4 * 5^2 * 17. Compute the Dedekind zeta residue at s=1 from the class number formula after determining the unit rank, class number, and root of unity count. Show the Minkowski bound argument.",
];

const BENCH_LABELS = [
  "Catalan / Dyck",
  "Groups of 2025",
  "Prisoners boxes",
  "Lock-free MPSC",
  "4080 MoE budget",
  "15-puzzle",
  "Grid 3-colorings",
  "SHA-256 primality",
  "ZFC vector bases",
  "SSA register alloc",
  "Bayesian A/B",
  "x⁵ + y⁵ + z⁵",
  "QUIC cache RFC",
  "MoE decode schedule",
  "Dedekind zeta",
];

const bench = { running: false, abort: null, n: 0, pick: null, seq: 0 };

function benchPicks() {
  return document.querySelectorAll(".place-bench-pick");
}

function setBenchUi(running, text) {
  $("place-bench-start").disabled = running;
  $("place-bench-stop").disabled = !running;
  benchPicks().forEach((b) => {
    const idx = Number(b.dataset.idx);
    b.disabled = running;
    b.classList.toggle("active", running && bench.pick === idx);
  });
  if (text) $("place-bench-status").textContent = text;
}

function stopPlaceBench() {
  bench.running = false;
  if (bench.abort) bench.abort.abort();
  bench.pick = null;
  setBenchUi(false, bench.n ? `stopped after ${bench.n} run${bench.n === 1 ? "" : "s"}` : "idle · locked protocol · sequential prompts");
}

function renderBenchPicks() {
  const host = $("place-bench-picks");
  if (!host || host.dataset.ready) return;
  host.dataset.ready = "1";
  BENCH_PROMPTS.forEach((prompt, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "place-bench-pick";
    b.dataset.idx = String(i);
    b.title = prompt;
    b.textContent = `${i + 1} · ${BENCH_LABELS[i] || "prompt"}`;
    b.addEventListener("click", () => runOneBenchPrompt(i));
    host.appendChild(b);
  });
}

async function drainChat(prompt, signal) {
  const r = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      model: MODEL,
      messages: [{ role: "user", content: prompt }],
      stream: true,
      ...BENCH_PROTOCOL,
    }),
  });
  if (!r.ok || !r.body) {
    const err = await r.json().catch(() => ({}));
    throw new Error(err.error || "HTTP " + r.status);
  }
  const reader = r.body.getReader();
  while (!(await reader.read()).done) { /* drain */ }
}

async function startPlaceBench() {
  if (bench.running) return;
  bench.running = true;
  bench.abort = new AbortController();
  bench.n = 0;
  bench.pick = null;
  bench.seq = 0;
  beginMxRun("bench");
  $("place-bench-prompt").hidden = false;
  setBenchUi(true, "starting…");
  try {
    while (bench.running) {
      const idx = bench.seq % BENCH_PROMPTS.length;
      bench.seq += 1;
      const prompt = BENCH_PROMPTS[idx];
      bench.n += 1;
      bench.pick = idx;
      mxRun.meta.prompt_index = idx + 1;
      mxRun.meta.prompt_label = BENCH_LABELS[idx] || ("prompt " + (idx + 1));
      $("place-bench-prompt").textContent = prompt;
      setBenchUi(true, `run ${bench.n} · prompt ${idx + 1}/15 · locked · decode ${$("v-decode").textContent} t/s`);
      await drainChat(prompt, bench.abort.signal);
    }
  } catch (e) {
    if (e.name !== "AbortError") {
      bench.running = false;
      bench.pick = null;
      setBenchUi(false, "error: " + e.message);
      return;
    }
  }
  stopPlaceBench();
}

async function runOneBenchPrompt(idx) {
  if (bench.running) return;
  const prompt = BENCH_PROMPTS[idx];
  if (!prompt) return;
  bench.running = true;
  bench.abort = new AbortController();
  bench.n = 1;
  bench.pick = idx;
  beginMxRun("prompt-" + (idx + 1));
  $("place-bench-prompt").hidden = false;
  $("place-bench-prompt").textContent = prompt;
  mxRun.meta.prompt_index = idx + 1;
  mxRun.meta.prompt_label = BENCH_LABELS[idx] || ("prompt " + (idx + 1));
  setBenchUi(true, `prompt ${idx + 1}/15 · locked · decode ${$("v-decode").textContent} t/s`);
  try {
    await drainChat(prompt, bench.abort.signal);
    if (!bench.running) return;
    bench.running = false;
    bench.pick = null;
    setBenchUi(false, `done · prompt ${idx + 1}/15`);
  } catch (e) {
    bench.running = false;
    bench.pick = null;
    if (e.name === "AbortError") {
      setBenchUi(false, `stopped · prompt ${idx + 1}/15`);
    } else {
      setBenchUi(false, "error: " + e.message);
    }
  }
}

renderBenchPicks();
$("place-bench-start").addEventListener("click", startPlaceBench);
$("place-bench-stop").addEventListener("click", stopPlaceBench);
const mxSeriesCopy = $("mx-series-copy");
if (mxSeriesCopy) mxSeriesCopy.addEventListener("click", copyMxSeriesMarkdown);
["mx-series-save", "mx-run-save"].forEach((id) => {
  const el = $(id);
  if (el) el.addEventListener("click", saveMxRun);
});
renderMxSeriesTable();

$("chat-form").addEventListener("submit", (e) => { e.preventDefault(); sendChat(); });
$("chat-new").addEventListener("click", resetChat);
$("chat-stop").addEventListener("click", () => { if (chatAbort) chatAbort.abort(); });
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
$("play-side-hide").addEventListener("click", () => setPlaySide(false));
$("play-side-show").addEventListener("click", () => setPlaySide(true));

refreshStats();
setInterval(refreshStats, 1000);
window.addEventListener("resize", scheduleMxDraw);
bindMxChartHover();
