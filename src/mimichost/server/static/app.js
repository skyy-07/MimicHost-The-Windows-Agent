/* MimicHost dashboard — framework-free so the console works offline. */

const $ = (sel) => document.querySelector(sel);

const state = {
  personas: [],
  personaSeed: null,
  run: null,
  report: null,
  busy: false,
};

const COLORS = {
  accent: "#4cc2a8",
  accentDim: "#2b7f70",
  warn: "#e0a458",
  line: "#243040",
  text: "#8b9aab",
  grid: "#1a232f",
};

/* ------------------------------------------------------------------ */
/* helpers                                                            */
/* ------------------------------------------------------------------ */

async function api(path, options) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch (_) { /* ignore */ }
    throw new Error(detail);
  }
  return res.json();
}

function setStatus(text, cls) {
  const el = $("#status");
  el.textContent = text;
  el.className = `pill pill-${cls}`;
}

function fmtDuration(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return h > 0 ? `${h}h ${m.toString().padStart(2, "0")}m` : `${m}m`;
}

function fmtClock(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  return `${h}:${m.toString().padStart(2, "0")}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 600;
  const height = Number(canvas.getAttribute("height")) || 220;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

/* ------------------------------------------------------------------ */
/* rendering                                                          */
/* ------------------------------------------------------------------ */

function renderPersona(persona) {
  const initials = persona.display_name
    .split(" ")
    .map((w) => w[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();
  $("#avatar").textContent = initials || "—";
  $("#persona-name").textContent = persona.display_name;
  $("#persona-meta").textContent =
    `${persona.role} · ${persona.department} · ${persona.seniority}`;

  const stats = $("#persona-stats");
  stats.innerHTML = "";
  const rows = [
    ["Work hours", persona.work_hours],
    ["Chronotype", persona.chronotype],
    ["Typing", `${persona.baseline_wpm.toFixed(0)} wpm`],
    ["Typo rate", `${(persona.typo_rate * 100).toFixed(1)}%`],
    ["Attention span", `${persona.attention_span_minutes.toFixed(0)} min`],
    ["Tremor", `${persona.tremor.amplitude_px.toFixed(2)} px @ ${persona.tremor.frequency_hz.toFixed(1)} Hz`],
  ];
  for (const [k, v] of rows) {
    const wrap = el("div");
    wrap.append(el("dt", null, k), el("dd", null, v));
    stats.append(wrap);
  }
}

function renderRun(run) {
  const stats = $("#run-stats");
  stats.innerHTML = "";
  const counts = run.input_counts || {};
  const rows = [
    ["Session", `${new Date(run.started_at).toLocaleString()} → ${new Date(run.finished_at).toLocaleTimeString()}`],
    ["Duration", fmtDuration(run.duration_s)],
    ["Workflows", String(run.workflows)],
    ["Input events", run.inputs.toLocaleString()],
    ["Pointer moves", (counts.mouse_move || 0).toLocaleString()],
    ["Keystrokes", ((counts.key_down || 0) * 2).toLocaleString()],
    ["Clicks", (counts.mouse_down || 0).toLocaleString()],
    ["Scrolls", (counts.wheel || 0).toLocaleString()],
  ];
  for (const [k, v] of rows) {
    const wrap = el("div");
    const dd = el("dd", v.length > 26 ? "wide" : null, v);
    wrap.append(el("dt", null, k), dd);
    stats.append(wrap);
  }

  const mix = $("#workflow-mix");
  mix.innerHTML = "";
  const entries = Object.entries(run.workflow_mix || {}).sort((a, b) => b[1] - a[1]);
  const max = entries.reduce((m, [, n]) => Math.max(m, n), 1);
  for (const [name, n] of entries) {
    const row = el("div", "mix-row");
    const bar = el("div", "mix-bar");
    const fill = el("i");
    fill.style.width = `${(n / max) * 100}%`;
    bar.append(fill);
    row.append(el("span", null, name.replace(/_/g, " ")), bar, el("span", "mix-count", String(n)));
    mix.append(row);
  }
  if (!entries.length) mix.append(el("p", "muted", "no workflows executed"));

  renderTimeline(run.marks || []);
  drawActivity(run);
  $("#chart-caption").textContent = `${run.minute_rates.length} minutes · ${run.inputs.toLocaleString()} events`;
}

function renderTimeline(marks) {
  const list = $("#timeline");
  list.innerHTML = "";
  for (const m of marks) {
    const li = el("li", m.kind);
    li.append(el("span", "t", fmtClock(m.t)), el("span", null, `${m.kind.replace(/_/g, " ")} — ${m.detail}`));
    list.append(li);
  }
  if (!marks.length) list.append(el("li", "muted", "no timeline marks"));
}

function renderReport(report, verdictText) {
  $("#score-value").textContent = report.turing_score.toFixed(1);
  $("#score-verdict").textContent = verdictText;
  $("#score-source").textContent = `baseline: ${report.baseline_source}`;

  const colour =
    report.turing_score >= 85 ? COLORS.accent :
    report.turing_score >= 70 ? COLORS.warn : "#d8735f";
  $("#score-value").style.color = colour;
  drawGauge(report.turing_score, colour);

  const tbody = $("#feature-table tbody");
  tbody.innerHTML = "";
  for (const c of report.comparisons) {
    const tr = el("tr");
    tr.append(el("td", null, c.feature.replace(/_/g, " ")));
    tr.append(el("td", null, c.ks_statistic.toFixed(3)));
    tr.append(el("td", null, c.ks_pvalue.toFixed(3)));
    tr.append(el("td", null, c.wasserstein_scaled.toFixed(2)));
    const delta = c.median_candidate - c.median_reference;
    const sign = delta >= 0 ? "+" : "";
    tr.append(el("td", null, `${sign}${delta.toFixed(1)}`));
    tbody.append(tr);
  }
}

/* ------------------------------------------------------------------ */
/* charts                                                             */
/* ------------------------------------------------------------------ */

function drawActivity(run) {
  const canvas = $("#activity");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);

  const pad = { top: 12, right: 8, bottom: 22, left: 34 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const data = run.minute_rates || [];
  const marks = run.marks || [];
  if (!data.length) {
    ctx.fillStyle = COLORS.text;
    ctx.font = "12px system-ui";
    ctx.fillText("no activity to plot", pad.left, height / 2);
    return;
  }

  const totalMinutes = data.length;
  const maxVal = Math.max(1, ...data);

  // grid + y labels
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH * i) / 4;
    const value = Math.round((maxVal * (4 - i)) / 4);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillStyle = COLORS.text;
    ctx.fillText(String(value), pad.left - 6, y);
  }

  // bars
  const bw = Math.max(1, plotW / totalMinutes);
  data.forEach((v, i) => {
    const h = (v / maxVal) * plotH;
    const x = pad.left + i * bw;
    ctx.fillStyle = COLORS.accentDim;
    ctx.fillRect(x, pad.top + plotH - h, Math.max(1, bw - 0.5), h);
  });

  // event markers
  for (const m of marks) {
    if (!["task_start", "distraction", "lunch"].includes(m.kind)) continue;
    const x = pad.left + (m.t / (totalMinutes * 60)) * plotW;
    ctx.strokeStyle = m.kind === "distraction" ? COLORS.warn : "#6f88a4";
    ctx.globalAlpha = m.kind === "task_start" ? 0.35 : 0.85;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  // x labels
  ctx.fillStyle = COLORS.text;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const step = Math.max(1, Math.ceil(totalMinutes / 6));
  for (let i = 0; i < totalMinutes; i += step) {
    ctx.fillText(`${i}m`, pad.left + i * bw, pad.top + plotH + 6);
  }
}

function drawGauge(score, colour) {
  const canvas = $("#gauge");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const cx = width / 2;
  const cy = height - 12;
  const r = Math.min(width / 2 - 12, height - 24);
  const start = Math.PI;
  const end = Math.PI * 2;

  ctx.lineWidth = 12;
  ctx.lineCap = "round";
  ctx.strokeStyle = "#1b2531";
  ctx.beginPath();
  ctx.arc(cx, cy, r, start, end);
  ctx.stroke();

  const frac = Math.max(0, Math.min(1, score / 100));
  ctx.strokeStyle = colour;
  ctx.beginPath();
  ctx.arc(cx, cy, r, start, start + Math.PI * frac);
  ctx.stroke();

  ctx.fillStyle = COLORS.text;
  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.fillText("0", cx - r, cy + 14);
  ctx.fillText("100", cx + r, cy + 14);
}

/* ------------------------------------------------------------------ */
/* actions                                                            */
/* ------------------------------------------------------------------ */

async function loadPersonas(seed = Number($("#seed").value) || 20260101) {
  const data = await api(`/api/personas?seed=${encodeURIComponent(seed)}`);
  state.personas = data.personas;
  state.personaSeed = seed;
  const select = $("#persona-select");
  select.innerHTML = "";
  for (const p of data.personas) {
    const opt = el("option", null, `${p.display_name} — ${p.role}`);
    opt.value = p.persona_id;
    select.append(opt);
  }
  if (data.personas[0]) renderPersona(data.personas[0]);
}

async function runSimulation() {
  if (state.busy) return;
  state.busy = true;
  $("#run").disabled = true;
  setStatus("simulating", "busy");
  try {
    const hours = Number($("#hours").value);
    const seed = Number($("#seed").value) || 20260101;
    if (state.personaSeed !== seed) {
      await loadPersonas(seed);
    }
    const personaId = $("#persona-select").value || null;
    const distractions = $("#distractions").checked;

    const sim = await api("/api/simulate", {
      method: "POST",
      body: JSON.stringify({
        persona_id: personaId,
        seed,
        hours,
        include_distractions: distractions,
      }),
    });
    renderPersona(sim.persona);
    renderRun(sim.run);
    state.run = sim.run;

    setStatus("scoring", "busy");
    const scored = await api("/api/score", {
      method: "POST",
      body: JSON.stringify({
        run_id: sim.run.run_id,
        baseline_seed: seed + 97,
        baseline_hours: hours,
      }),
    });
    state.report = scored.report;
    renderReport(scored.report, scored.verdict);
    setStatus("ready", "ok");
  } catch (err) {
    console.error(err);
    setStatus("error", "error");
    $("#score-verdict").textContent = String(err.message || err);
  } finally {
    state.busy = false;
    $("#run").disabled = false;
  }
}

async function boot() {
  $("#hours").addEventListener("input", (e) => {
    $("#hours-label").textContent = `${Number(e.target.value).toFixed(2).replace(/\.00$/, "")} h`;
  });
  $("#run").addEventListener("click", runSimulation);
  window.addEventListener("resize", () => {
    if (state.run) drawActivity(state.run);
    if (state.report) {
      const colour = state.report.turing_score >= 85 ? COLORS.accent :
        state.report.turing_score >= 70 ? COLORS.warn : "#d8735f";
      drawGauge(state.report.turing_score, colour);
    }
  });

  try {
    await loadPersonas();
    setStatus("ready", "idle");
    await runSimulation();
  } catch (err) {
    console.error(err);
    setStatus("error", "error");
  }
}

document.addEventListener("DOMContentLoaded", boot);
