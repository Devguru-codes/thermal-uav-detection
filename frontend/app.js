// Operator console for the backend API (docs/backend.md). Plain JS, no build step.
"use strict";

const $ = (id) => document.getElementById(id);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/* ---------- connection and API ---------- */
const conn = {
  base: localStorage.getItem("apiBase") || "/api/v1",
  key: localStorage.getItem("apiKey") || "",
};

function headers(extra = {}) {
  return conn.key ? { "X-API-Key": conn.key, ...extra } : extra;
}
function withKey(url) {  // <img> and EventSource cannot send headers
  return conn.key ? `${url}${url.includes("?") ? "&" : "?"}api_key=${encodeURIComponent(conn.key)}` : url;
}
function apiUrl(path) {  // server paths such as snapshot_url are host-relative: resolve them on the API's host
  return new URL(path, new URL(conn.base, location.href)).href;
}
async function errorText(res) {
  try { const e = (await res.json()).error; return `${e.message} (${e.code})`; } catch { return `HTTP ${res.status}`; }
}
async function api(path, opts = {}) {
  const res = await fetch(conn.base + path, { ...opts, headers: headers(opts.headers) });
  if (!res.ok) throw new Error(await errorText(res));
  return res.status === 204 ? null : res.json();
}
const jsonBody = (method, body) => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/* ---------- small DOM helpers ---------- */
function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== "list") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat().filter((x) => x != null && x !== false));
  return el;
}
function icon(name, weight = "duotone") {  // Phosphor icon font (index.html loads the duotone and fill sets)
  return h("i", { class: `ph-${weight} ph-${name}`, "aria-hidden": "true" });
}
const fmt = (v, d = 1) => (v == null || Number.isNaN(+v) ? "–" : (+v).toFixed(d));
const int = (v) => (v == null ? "–" : Number(v).toLocaleString("en-GB"));
const utc = (iso) => (iso ? new Date(iso).toISOString().slice(0, 19).replace("T", " ") : "–");
function ago(s) {
  s = Math.max(0, Math.floor(s));
  return s < 60 ? `${s}s` : s < 3600 ? `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s` : `${Math.floor(s / 3600)}h`;
}

function toast(msg, kind = "error") {
  const t = h("div", { class: `toast ${kind}`, role: kind === "error" ? "alert" : "status" },
    icon(kind === "error" ? "warning" : "check-circle", "fill"), h("span", {}, msg));
  $("toasts").append(t);
  setTimeout(() => { t.classList.add("out"); setTimeout(() => t.remove(), 250); }, kind === "error" ? 6000 : 3000);
}

/* ---------- views (hash routing) ---------- */
const VIEWS = ["ops", "image", "system", "brief"];
let metricsTimer = null;
function route() {
  const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "ops";
  $$("main > .view").forEach((s) => { s.hidden = s.dataset.view !== v; });
  $$(".views a").forEach((a) => {
    if (a.dataset.view === v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  clearInterval(metricsTimer);
  if (v === "system") { loadMetrics(); loadSessions(); metricsTimer = setInterval(loadMetrics, 3000); }
}
window.addEventListener("hashchange", route);
// in-page links on the brief: scroll, since the hash selects the view
$$("[data-scroll]").forEach((b) => b.addEventListener("click", () => $(b.dataset.scroll).scrollIntoView({ behavior: "smooth", block: "start" })));

/* ---------- header: clock, health, theme ---------- */
setInterval(() => { $("clock").textContent = `${new Date().toISOString().slice(11, 19)} Z`; tickWaiting(); }, 1000);

async function checkHealth() {
  const el = $("health");
  try {
    const r = await api("/ready");
    el.dataset.state = "ok";
    el.lastElementChild.textContent = `Ready · ${r.provider.toUpperCase()} ${r.precision.toUpperCase()}`;
  } catch (e) {
    el.dataset.state = "down";
    el.lastElementChild.textContent = /Failed to fetch|NetworkError/.test(e.message) ? "Backend offline" : "Not ready";
  }
}
setInterval(checkHealth, 10000);

function setTheme(light) {  // black is the default; light is opt-in and remembered
  document.documentElement.dataset.theme = light ? "light" : "dark";
  $("themeBtn").setAttribute("aria-pressed", String(light));
  $("themeBtn").title = light ? "Dark theme" : "Light theme";
  $("themeBtn").querySelector("i").className = `ph-duotone ${light ? "ph-moon" : "ph-sun"}`;
  localStorage.setItem("theme", light ? "light" : "dark");
}
$("themeBtn").addEventListener("click", () => setTheme(document.documentElement.dataset.theme !== "light"));

/* sound cue for new alerts (Web Audio; started on the first click, as browsers require) */
let audio = null;
let soundOn = localStorage.getItem("sound") !== "off";
function setSound(on) {
  soundOn = on;
  localStorage.setItem("sound", on ? "on" : "off");
  $("soundBtn").setAttribute("aria-pressed", String(on));
  $("soundBtn").querySelector("i").className = `ph-duotone ${on ? "ph-speaker-high" : "ph-speaker-slash"}`;
}
$("soundBtn").addEventListener("click", () => setSound(!soundOn));
document.addEventListener("pointerdown", () => { audio ??= new AudioContext(); }, { once: true });
function beep() {
  if (!soundOn || !audio) return;
  const t = audio.currentTime;
  for (const [i, f] of [[0, 880], [1, 660]]) {
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, t + i * 0.12);
    g.gain.exponentialRampToValueAtTime(0.05, t + i * 0.12 + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0001, t + i * 0.12 + 0.1);
    o.connect(g).connect(audio.destination);
    o.start(t + i * 0.12); o.stop(t + i * 0.12 + 0.11);
  }
}

/* connection dialog */
$("connBtn").addEventListener("click", () => { $("apiBase").value = conn.base; $("apiKey").value = conn.key; $("connDialog").showModal(); });
$("cancelConn").addEventListener("click", () => $("connDialog").close("cancel"));
$("connDialog").addEventListener("close", () => {
  if ($("connDialog").returnValue !== "save") return;
  conn.base = $("apiBase").value.trim().replace(/\/$/, "") || "/api/v1";
  conn.key = $("apiKey").value;
  localStorage.setItem("apiBase", conn.base);
  localStorage.setItem("apiKey", conn.key);
  location.reload();  // drops the old server's session, events and queue
});

/* ---------- model ---------- */
async function loadModel() {
  try {
    const m = await api("/model");
    $("limits").textContent = `Tested limits: ${m.tested_limits}. An operator decides on every alert.`;
    $("ruleN").value = m.defaults.alert.n;
    $("ruleM").value = m.defaults.alert.m;
    setRange("ruleT", m.defaults.alert.threshold);
    setRange("detectConf", m.defaults.conf_threshold);
    $("runningModel").textContent = `Serving now: ${m.name} · ${m.provider} ${m.precision} · ${m.input_size} px`;
    const rows = [["Model", m.name], ["File", m.file], ["SHA-256", m.sha256 ? `${m.sha256.slice(0, 16)}…` : "–"],
      ["Runtime", `${m.runtime} · ${m.provider} · ${m.precision}`], ["Input", `${m.input_size} × ${m.input_size} px`],
      ["Classes", m.classes.join(", ")], ["Alert classes", m.alert_classes.join(", ")],
      ["Default rule", `${m.defaults.alert.n}-of-${m.defaults.alert.m} at ≥ ${m.defaults.alert.threshold}`],
      ["Licence", m.licence], ["Tested limits", m.tested_limits]];
    $("modelInfo").replaceChildren(...rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, String(v)))));
  } catch (e) {
    $("limits").textContent = `Backend not reachable or not ready (${e.message}).`;
  }
}
function setRange(id, v) { $(id).value = v; $(`${id}Out`).textContent = (+v).toFixed(2); }
for (const id of ["ruleT", "detectConf"]) $(id).addEventListener("input", () => setRange(id, $(id).value));

/* ---------- source selection ---------- */
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
$$('input[name="srcType"]').forEach((r) => r.addEventListener("change", () => {
  $$(".src-pane").forEach((p) => { p.hidden = p.dataset.src !== radio("srcType"); });
}));

const videos = new Map();
let selectedVideo = null;
async function loadVideos(selectId) {
  try {
    const page = await api("/videos?limit=200");
    videos.clear();
    page.items.forEach((v) => videos.set(v.video_id, v));
    if (selectId) selectedVideo = selectId;
    if (!videos.has(selectedVideo)) selectedVideo = page.items[0]?.video_id ?? null;
    renderVideos();
  } catch (e) { $("uploadStatus").textContent = e.message; }
}
function renderVideos() {
  const list = $("videoList");
  if (!videos.size) { list.replaceChildren(h("li", { class: "none" }, "No clips yet. Upload one above.")); return; }
  list.replaceChildren(...[...videos.values()].map((v) => {
    const li = h("li", { role: "option", tabIndex: 0, "aria-selected": String(v.video_id === selectedVideo),
      onclick: () => {  // in place, so the clip keeps the keyboard focus
        selectedVideo = v.video_id;
        [...list.children].forEach((x) => x.setAttribute("aria-selected", String(x === li)));
      },
      onkeydown: (e) => { if (e.target === li && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); li.click(); } } },
    h("div", { class: "v-info" },
      h("div", { class: "v-name", title: v.filename }, v.filename),
      h("div", { class: "v-meta" }, `${v.width}×${v.height} · ${fmt(v.fps, 0)} fps · ${fmt(v.duration_s)} s`)),
    h("button", { class: "del", type: "button", title: `Delete ${v.filename}`, "aria-label": `Delete ${v.filename}`,
      onclick: (e) => { e.stopPropagation(); deleteVideo(v); } }, icon("trash")));
    return li;
  }));
}
async function deleteVideo(v) {
  if (!confirm(`Delete clip "${v.filename}"?`)) return;
  try { await api(`/videos/${v.video_id}`, { method: "DELETE" }); toast(`Deleted ${v.filename}`, "ok"); await loadVideos(); $("videoList").querySelector("li").focus(); }
  catch (e) { toast(`Could not delete: ${e.message}`); }
}
$("refreshVideos").addEventListener("click", () => loadVideos());

function uploadVideo(file) {  // XHR, not fetch, for an upload progress bar
  const bar = $("videoDrop").querySelector(".progress");
  const status = $("uploadStatus");
  bar.hidden = false; bar.firstElementChild.style.width = "0";
  status.textContent = `Uploading ${file.name}…`;
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `${conn.base}/videos`);
  if (conn.key) xhr.setRequestHeader("X-API-Key", conn.key);
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.firstElementChild.style.width = `${(e.loaded / e.total) * 100}%`; };
  xhr.onloadend = () => {
    bar.hidden = true;
    $("videoFile").value = "";
    let body = null;
    try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
    if (xhr.status === 201) {
      status.textContent = `Ready: ${body.frames} frames at ${fmt(body.fps, 0)} fps.`;
      loadVideos(body.video_id);
    } else {
      const msg = body?.error ? `${body.error.message} (${body.error.code})` : xhr.status ? `HTTP ${xhr.status}` : "network error";
      status.textContent = "";
      toast(`Upload failed: ${msg}`);
    }
  };
  const form = new FormData();
  form.append("file", file);
  xhr.send(form);
}
$("videoFile").addEventListener("change", () => { const f = $("videoFile").files[0]; if (f) uploadVideo(f); });

function dropZone(id, onFile) {
  const z = $(id);
  z.addEventListener("dragover", (e) => { e.preventDefault(); z.classList.add("over"); });
  z.addEventListener("dragleave", () => z.classList.remove("over"));
  z.addEventListener("drop", (e) => {
    e.preventDefault(); z.classList.remove("over");
    const f = e.dataTransfer.files[0];
    if (f) onFile(f);
  });
}
dropZone("videoDrop", uploadVideo);

/* ---------- sessions ---------- */
let session = null;   // the attached session
let events = null;    // EventSource
let endedId = null;   // last ended session (exports)

function rule() { return { n: +$("ruleN").value, m: +$("ruleM").value, threshold: +$("ruleT").value }; }
function ruleError(r) {
  if (!(r.n >= 1 && r.m >= 1)) return "N and M must be at least 1.";
  if (r.n > r.m) return "N cannot be larger than M.";
  return null;
}

function sourceSpec() {
  const t = radio("srcType");
  if (t === "video") return selectedVideo ? { type: "video", video_id: selectedVideo } : null;
  if (t === "stream") return $("streamUrl").value.trim() ? { type: "stream", url: $("streamUrl").value.trim() } : null;
  return { type: "webcam", index: +$("camIndex").value || 0 };
}
function describeSource(src) {
  if (!src) return "";
  if (src.type === "video") return videos.get(src.video_id)?.filename ?? src.video_id;
  if (src.type === "stream") return src.url;
  if (src.type === "webcam") return `Camera ${src.index ?? 0}`;
  return src.path ?? src.type;
}

$("startBtn").addEventListener("click", async () => {
  const source = sourceSpec();
  if (!source) { toast(radio("srcType") === "video" ? "Upload or pick a clip first." : "Enter a stream URL first."); return; }
  const r = rule();
  if (ruleError(r)) { toast(ruleError(r)); return; }
  $("startBtn").disabled = true;
  try {
    const s = await api("/sessions", jsonBody("POST", {
      source, alert: r, polarity: radio("polarity"), realtime: $("realtime").checked, loop: $("loop").checked,
    }));
    clearAlerts();
    attach(s);
  } catch (e) {
    toast(/session_limit/.test(e.message) ? "A session is already running. Stop it first (System view lists it)." : `Could not start: ${e.message}`);
  } finally { $("startBtn").disabled = false; }
});

$("stopBtn").addEventListener("click", async () => {
  if (!session) return;
  $("stopBtn").disabled = true;
  try { await api(`/sessions/${session.id}/stop`, { method: "POST" }); }
  catch (e) { toast(e.message); $("stopBtn").disabled = false; }
});

$("applyRule").addEventListener("click", async () => {
  if (!session) return;
  const r = rule();
  if (ruleError(r)) { toast(ruleError(r)); return; }
  try {
    const s = await api(`/sessions/${session.id}/alert-rule`, jsonBody("PATCH", r));
    toast(`Rule now ${s.alert.n}-of-${s.alert.m} at ≥ ${s.alert.threshold}`, "ok");
  } catch (e) { toast(e.message); }
});

function streamSrc(id) { return withKey(`${conn.base}/sessions/${id}/stream.mjpg?draw=${radio("draw")}`); }
$$('input[name="draw"]').forEach((r) => r.addEventListener("change", () => { if (session) $("stream").src = streamSrc(session.id); }));

function setLive(state, label) {
  const tag = $("liveTag");
  tag.dataset.state = state;
  tag.lastElementChild.textContent = label;
}

function attach(s) {
  session = s;
  endedId = null;
  $("stream").src = streamSrc(s.id);
  $("stream").hidden = false;
  $("feedEmpty").hidden = true;
  $("startBtn").hidden = true;
  $("stopBtn").hidden = false;
  $("stopBtn").disabled = false;
  $("applyRule").disabled = false;
  $("exports").hidden = true;
  $("sessionTag").textContent = s.id;
  $("sourceTag").textContent = describeSource(s.source);
  $("ruleN").value = s.alert.n;  // the rule this session runs, which may not be the default
  $("ruleM").value = s.alert.m;
  setRange("ruleT", s.alert.threshold);
  setLive("live", s.status === "running" ? "Live" : s.status);
  if (s.stats) showStats(s.stats);
  if (events) events.close();
  events = new EventSource(withKey(`${conn.base}/sessions/${s.id}/events`));
  // session.status is the first event of every (re)connection: reload the alerts sent while disconnected
  events.addEventListener("session.status", (e) => { onStatus(JSON.parse(e.data)); syncAlerts(s.id); });
  events.addEventListener("session.stats", (e) => showStats(JSON.parse(e.data)));
  events.addEventListener("alert.created", (e) => {
    const a = JSON.parse(e.data);
    const isNew = !alerts.has(a.id);
    upsertAlert(a);
    if (isNew) cueNewAlert();
  });
  events.addEventListener("alert.decided", (e) => { upsertAlert(JSON.parse(e.data)); loadSummary(s.id); });
  events.addEventListener("alert.clip_ready", (e) => upsertAlert(JSON.parse(e.data)));
  events.addEventListener("source.reconnecting", () => { $("reconnect").hidden = false; });
  events.addEventListener("source.reconnected", () => { $("reconnect").hidden = true; toast("Stream reconnected.", "ok"); });
  loadSummary(s.id);
}

async function syncAlerts(id) {
  try {
    let cursor = "";
    do {
      const page = await api(`/alerts?session_id=${id}&limit=200${cursor}`);
      if ((session?.id ?? endedId) !== id) return;  // another session was opened meanwhile
      page.items.forEach((a) => upsertAlert(a, false));
      renderQueue();
      cursor = page.next_cursor ? `&cursor=${encodeURIComponent(page.next_cursor)}` : "";
    } while (cursor);
  } catch (e) { toast(`Could not reload alerts: ${e.message}`); }
}

const ACTIVE = ["starting", "running", "stopping"];
function onStatus(d) {
  if (ACTIVE.includes(d.status)) { setLive("live", d.status === "running" ? "Live" : d.status); return; }
  if (events) { events.close(); events = null; }
  $("stream").removeAttribute("src");
  $("stream").hidden = true;
  $("reconnect").hidden = true;
  $("feedEmpty").hidden = false;
  $("feedEmptyTitle").textContent = `Session ${d.status}`;
  $("feedEmptyText").textContent = d.error ? `Reason: ${d.error}` : "Review the queue, then download the record.";
  setLive(d.status === "failed" ? "failed" : "idle", d.status);
  if (d.status === "failed") toast(`Session failed: ${d.error ?? "unknown reason"}`);
  $("startBtn").hidden = false;
  $("stopBtn").hidden = true;
  $("applyRule").disabled = true;
  endedId = d.session_id;
  $("exports").hidden = false;
  loadSummary(d.session_id);
  session = null;
}

const STATS = [
  ["fps", "FPS", (v) => fmt(v)],
  ["frames_processed", "Processed", int],
  ["frames_dropped", "Dropped", int, (v) => (v > 0 ? "warn" : "")],
  ["inference_ms_p50", "Infer p50", (v) => fmt(v), null, "ms"],
  ["latency_ms_p95", "Latency p95", (v) => fmt(v, 0), (v) => (v > 250 ? "bad" : v > 100 ? "warn" : ""), "ms"],
  ["alerts_total", "Alerts", int],
  ["viewers", "Viewers", int],
  ["reconnects", "Reconnects", int, (v) => (v > 0 ? "warn" : "")],
];
function showStats(st = {}) {
  $("telemetry").replaceChildren(...STATS.map(([k, label, f, level, unit]) =>
    h("div", { "data-level": level && st[k] != null ? level(st[k]) : "" },
      h("dt", {}, label), h("dd", {}, f(st[k]), unit && st[k] != null ? h("small", {}, unit) : null))));
}

async function loadSummary(id) {
  try {
    const s = await api(`/sessions/${id}/summary`);
    const decided = s.confirmed + s.dismissed;
    const reasons = Object.entries(s.dismiss_reasons || {}).map(([k, v]) => `${k} ${v}`).join(" · ");
    $("ruleEffect").replaceChildren(
      h("div", {}, h("dt", {}, "Dismiss rate"), h("dd", {}, decided ? `${Math.round(s.dismiss_rate * 100)}%` : "–")),
      h("div", {}, h("dt", {}, "Decided"), h("dd", {}, `${decided}/${s.alerts_total}`)),
      h("div", {}, h("dt", {}, "Median time"), h("dd", {}, s.median_decision_s != null ? `${fmt(s.median_decision_s)}s` : "–")),
      ...(reasons ? [h("div", { class: "reasons" }, h("dt", {}, "Dismissed as"), h("dd", {}, reasons))] : []));
    $("ruleEffect").hidden = !s.alerts_total;
  } catch { /* summary is optional */ }
}

async function download(id, path, suffix) {
  const res = await fetch(`${conn.base}/sessions/${id}/${path}`, { headers: headers() });
  if (!res.ok) { toast(`Download failed: ${await errorText(res)}`); return; }
  const url = URL.createObjectURL(await res.blob());
  h("a", { href: url, download: `${id}_${suffix}` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);  // revoking at once can cancel the download in some browsers
}
$("csvBtn").addEventListener("click", () => endedId && download(endedId, "alerts.csv", "alerts.csv"));
$("zipBtn").addEventListener("click", () => endedId && download(endedId, "training-export.zip", "training.zip"));

/* ---------- alert queue ---------- */
const alerts = new Map();   // id -> alert
const cards = new Map();    // id -> <li>
let selectedId = null;
const REASONS = ["background", "animal", "vehicle", "other"];

function clearAlerts() {
  alerts.clear(); cards.clear(); selectedId = null;
  $("alerts").replaceChildren();
  $("ruleEffect").hidden = true;
  renderQueue();
}

function cueNewAlert() {
  const f = $("feed");
  f.classList.remove("flash");
  void f.offsetWidth;  // restart the animation
  f.classList.add("flash");
  beep();
}

function upsertAlert(a, render = true) {
  const prev = alerts.get(a.id);
  alerts.set(a.id, a);
  // rebuild only on a change that shows, so the animated clip does not restart on every sync
  if (!prev || prev.status !== a.status || prev.clip_url !== a.clip_url || !cards.has(a.id)) cards.set(a.id, buildCard(a, cards.get(a.id)));
  if (render) renderQueue();
}

function buildCard(a, li) {
  li ??= h("li", { id: `a-${a.id}`, onclick: () => select(a.id) });
  li.className = `alert-card ${a.status}`;
  const pending = a.status === "pending";
  const created = new Date(a.created_at);
  const img = h("img", { src: withKey(apiUrl(a.clip_url || a.snapshot_url)), alt: `${a.class_name} on track ${a.track_id}`, loading: "lazy" });
  const top = h("div", { class: "a-top" },
    h("span", { class: "a-title" }, `${a.class_name} · T${a.track_id}`),
    pending ? h("span", { class: "a-wait", "data-created": created.getTime(), title: "Waiting for a decision" }, ago((Date.now() - created) / 1000))
      : h("span", { class: `badge ${a.status}` }, a.status));
  const meta = h("div", { class: "a-meta" },
    `score ${a.score.toFixed(2)} · t ${a.frame_time_s.toFixed(1)}s · ${created.toISOString().slice(11, 19)}Z`);
  const bar = h("div", { class: "score", title: `Score ${a.score.toFixed(2)}` }, h("i", { style: `width:${Math.round(a.score * 100)}%` }));
  const body = h("div", { class: "a-body" }, top, meta, bar);
  if (a.position) body.append(h("div", { class: "a-meta" }, `${a.position.lat.toFixed(5)}, ${a.position.lon.toFixed(5)} (${a.position.method})`));
  if (pending) {
    body.append(
      h("div", { class: "a-actions" },
        h("button", { class: "btn confirm", type: "button", onclick: (e) => { e.stopPropagation(); decide(a.id, "confirm", null); } },
          icon("check-circle", "fill"), "Confirm", h("kbd", {}, "C"))),
      h("div", { class: "reasons-row" }, h("span", { class: "lbl" }, "Dismiss:"),
        REASONS.map((r, i) => h("button", { type: "button", title: `Dismiss as ${r}`,
          onclick: (e) => { e.stopPropagation(); decide(a.id, "dismiss", r); } }, r, h("kbd", {}, String(i + 1))))));
  } else if (a.decision) {
    const d = a.decision;
    body.append(h("div", { class: "a-meta" },
      [`decided in ${fmt(d.decision_s)}s`, d.reason, d.note, d.operator].filter(Boolean).join(" · ")));
  }
  li.replaceChildren(img, body);
  return li;
}

function visibleAlerts() {
  const f = radio("qf");
  const all = [...alerts.values()];
  const pending = all.filter((a) => a.status === "pending").sort((x, y) => x.created_at.localeCompare(y.created_at));  // oldest first
  const decided = all.filter((a) => a.status !== "pending").sort((x, y) => y.created_at.localeCompare(x.created_at));
  return f === "pending" ? pending : f === "decided" ? decided : [...pending, ...decided];
}

function renderQueue() {
  const list = visibleAlerts();
  const ol = $("alerts");
  if (!list.some((a) => a.id === selectedId)) selectedId = list.find((a) => a.status === "pending")?.id ?? null;
  // move a card only when its place changed: a moved node loses the keyboard focus
  const keep = new Set(list.map((a) => a.id));
  [...ol.children].forEach((li) => { if (!keep.has(li.id.slice(2))) li.remove(); });
  list.forEach((a, i) => {
    const li = cards.get(a.id);
    li.setAttribute("aria-current", String(a.id === selectedId));
    if (ol.children[i] !== li) ol.insertBefore(li, ol.children[i] ?? null);
  });
  const nPending = [...alerts.values()].filter((a) => a.status === "pending").length;
  $("pendingCount").textContent = String(nPending);
  $("pendingCount").classList.toggle("hot", nPending > 0);
  $("alertsEmpty").hidden = list.length > 0;
  $("alertsEmpty").lastElementChild.textContent = radio("qf") === "pending" ? "No alerts waiting." : "No alerts yet.";
  document.title = nPending ? `(${nPending}) Thermal UAV detection` : "Thermal UAV detection · Operator console";
}
$$('input[name="qf"]').forEach((r) => r.addEventListener("change", renderQueue));

function select(id, scroll = false) {
  selectedId = id;
  for (const [k, li] of cards) li.setAttribute("aria-current", String(k === id));
  if (scroll) cards.get(id)?.scrollIntoView({ block: "nearest" });
}

function tickWaiting() {
  const now = Date.now();
  $$(".a-wait").forEach((el) => {
    const s = (now - +el.dataset.created) / 1000;
    el.textContent = ago(s);
    el.classList.toggle("late", s > 30);
  });
}

async function decide(id, decision, reason) {
  const li = cards.get(id);
  const hadFocus = li?.contains(document.activeElement);
  li?.querySelectorAll("button").forEach((b) => { b.disabled = true; });
  try {
    upsertAlert(await api(`/alerts/${id}/decision`, jsonBody("POST", { decision, reason })));
  } catch (e) {
    li?.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    toast(e.message);
  }
  if (hadFocus) $("alerts").focus({ preventScroll: true });  // the button is gone: Tab goes on from the queue
  if (!session && endedId) loadSummary(endedId);  // an ended session sends no alert.decided event
}

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || $("connDialog").open) return;
  if (e.target.closest("input, select, textarea") || $("main").querySelector('.view[data-view="ops"]').hidden) return;
  const list = visibleAlerts();
  if (!list.length) return;
  const i = list.findIndex((a) => a.id === selectedId);
  const cur = alerts.get(selectedId);
  const k = e.key.toLowerCase();
  if (k === "j" || k === "arrowdown") { e.preventDefault(); select(list[Math.min(list.length - 1, i + 1)].id, true); }
  else if (k === "k" || k === "arrowup") { e.preventDefault(); select(list[Math.max(0, i - 1)].id, true); }
  else if (e.repeat) return;  // a held key must decide one alert, not the whole queue
  else if (cur?.status === "pending" && k === "c") decide(cur.id, "confirm", null);
  else if (cur?.status === "pending" && ["1", "2", "3", "4"].includes(k)) decide(cur.id, "dismiss", REASONS[+k - 1]);
});

/* ---------- single image ---------- */
let imageFile = null;
function setImage(f) {
  imageFile = f;
  $("imageName").textContent = f.name;
  runDetect();
}
$("imageFile").addEventListener("change", () => { const f = $("imageFile").files[0]; if (f) setImage(f); });
dropZone("imageDrop", setImage);
$("detectForm").addEventListener("submit", (ev) => { ev.preventDefault(); runDetect(); });

async function runDetect() {
  if (!imageFile) { toast("Choose an image first."); return; }
  const conf = $("detectConf").value;
  const pol = radio("ipol");
  const body = new FormData();
  body.append("file", imageFile);
  try {  // one request (one inference): boxes are drawn here from the JSON
    const json = await api(`/detect?conf=${conf}&polarity=${pol}`, { method: "POST", body });
    $("detectOut").textContent = JSON.stringify(json, null, 2);
    showDetections(json);
    await drawDetections(imageFile, json.detections, conf, pol);
  } catch (e) { toast(`Detection failed: ${e.message}`); }
}

function showDetections(json) {
  const counts = {};
  json.detections.forEach((d) => { counts[d.class_name] = (counts[d.class_name] || 0) + 1; });
  const rows = [["Frame", `${json.width} × ${json.height} px`], ["Inference", `${fmt(json.inference_ms)} ms`],
    ["Total", `${fmt(json.total_ms)} ms`], ["Detections", String(json.detections.length)],
    ...Object.entries(counts).map(([k, v]) => [k, String(v)])];
  $("detectStats").replaceChildren(...rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));
  $("detectStats").hidden = false;
  const tb = $("detTable").tBodies[0];
  tb.replaceChildren(...json.detections.map((d, i) => {
    const [x1, y1, x2, y2] = d.box;
    return h("tr", {},
      h("td", { class: "num" }, String(i + 1)),
      h("td", {}, h("span", { class: "cls" }, h("i", { class: `sw ${d.class_name === "Person" ? "person" : "vehicle"}` }), d.class_name)),
      h("td", { class: "num" }, d.score.toFixed(3)),
      h("td", { class: "mono" }, d.box.map((v) => v.toFixed(1)).join(", ")),
      h("td", { class: "num" }, `${Math.round(x2 - x1)}×${Math.round(y2 - y1)}`));
  }));
  $("detTable").hidden = !json.detections.length;
}

async function drawDetections(file, dets, conf, pol) {
  const canvas = $("detectImg");
  let bmp;
  try { bmp = await createImageBitmap(file); } catch {
    // the browser cannot show this file (e.g. 16-bit TIFF): let the server draw it, at the cost of a second inference
    const body = new FormData();
    body.append("file", file);
    const res = await fetch(`${conn.base}/detect?conf=${conf}&polarity=${pol}&format=jpeg`, { method: "POST", body, headers: headers() });
    if (!res.ok) { canvas.hidden = true; return; }
    bmp = await createImageBitmap(await res.blob());
    dets = [];  // already drawn
  }
  Object.assign(canvas, { width: bmp.width, height: bmp.height, hidden: false });
  $("imageEmpty").hidden = true;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  const s = Math.max(1, bmp.width / 640);
  ctx.font = `600 ${Math.round(11 * s)}px "JetBrains Mono", monospace`;
  ctx.textBaseline = "top";
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.box;
    const person = d.class_name === "Person";
    const col = person ? "#ffc800" : "#00a0ff";
    ctx.lineWidth = (person ? 2.5 : 1.5) * s;  // not by colour alone: people get thicker boxes
    ctx.strokeStyle = col;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.class_name} ${d.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 6 * s, th = 15 * s;
    const ly = y1 - th >= 0 ? y1 - th : y2;
    ctx.fillStyle = col;
    ctx.fillRect(x1, ly, tw, th);
    ctx.fillStyle = "#000";
    ctx.fillText(label, x1 + 3 * s, ly + 2 * s);
  }
}

/* ---------- system ---------- */
async function loadMetrics() {
  try {
    const m = await api("/metrics");
    const cells = [
      ["Uptime", ago(m.uptime_s)], ["Requests", int(m.requests_total)], ["Active sessions", int(m.sessions_active)],
      ["Inference p50", fmt(m.inference_ms?.p50), "ms"], ["Inference p95", fmt(m.inference_ms?.p95), "ms"],
      ["/detect p95", fmt(m.detect?.latency_ms?.p95), "ms"],
      ["Frames processed", int(m.frames_processed_total)], ["Frames dropped", int(m.frames_dropped_total)],
      ["Viewers (video · events)", `${int(m.mjpeg_clients)} · ${int(m.sse_clients)}`],
      ["GPU memory", m.gpu_memory_mb == null ? "CPU" : fmt(m.gpu_memory_mb, 0), m.gpu_memory_mb == null ? null : "MB"],
    ];
    $("metrics").replaceChildren(...cells.map(([k, v, u]) => h("div", {}, h("dt", {}, k), h("dd", {}, v, u && v !== "–" ? h("small", {}, ` ${u}`) : null))));
  } catch (e) { $("metrics").replaceChildren(h("div", {}, h("dt", {}, "Metrics"), h("dd", {}, e.message))); }
}

async function loadSessions() {
  try {
    const page = await api("/sessions?limit=100");
    const tb = $("sessionsTable").tBodies[0];
    $("sessionsEmpty").hidden = page.items.length > 0;
    tb.replaceChildren(...page.items.map((s) => {
      const running = ACTIVE.includes(s.status);
      const btn = (ic, label, fn, cls = "") => h("button", { class: `icon-btn ${cls}`, type: "button", title: label, "aria-label": label, onclick: fn }, icon(ic));
      const tr = h("tr", {},
        h("td", { class: "mono" }, s.id),
        h("td", {}, describeSource(s.source)),
        h("td", {}, h("span", { class: `status-pill ${s.status}`, title: s.error ?? "" }, h("i"), s.status)),
        h("td", { class: "mono" }, utc(s.started_at || s.created_at)),
        h("td", { class: "num" }, int(s.stats?.frames_processed)),
        h("td", { class: "num" }, int(s.stats?.alerts_total)),
        h("td", {}, h("div", { class: "row-actions" },
          btn("list-checks", "Review alerts", () => reviewSession(s)),
          btn("chart-line-up", "Summary", () => toggleSummary(tr, s.id)),
          btn("download-simple", "Alerts CSV", () => download(s.id, "alerts.csv", "alerts.csv")),
          running ? null : btn("film-strip", "Training export (zip)", () => download(s.id, "training-export.zip", "training.zip")),
          running ? null : btn("trash", "Delete session", () => deleteSession(s.id), "del"))));
      return tr;
    }));
  } catch (e) { toast(`Could not load sessions: ${e.message}`); }
}
$("refreshSessions").addEventListener("click", loadSessions);

async function toggleSummary(tr, id) {
  if (tr.nextElementSibling?.classList.contains("summary-row")) { tr.nextElementSibling.remove(); return; }
  try {
    const s = await api(`/sessions/${id}/summary`);
    const cells = [["Duration", `${fmt(s.duration_s)} s`], ["Mean fps", fmt(s.fps_mean)], ["Alerts", int(s.alerts_total)],
      ["Confirmed", int(s.confirmed)], ["Dismissed", int(s.dismissed)], ["Pending", int(s.pending)],
      ["Dismiss rate", s.dismiss_rate == null ? "–" : `${Math.round(s.dismiss_rate * 100)}%`],
      ["Median decision", s.median_decision_s == null ? "–" : `${fmt(s.median_decision_s)} s`],
      ["Dismissed as", Object.entries(s.dismiss_reasons || {}).map(([k, v]) => `${k} ${v}`).join(", ") || "–"]];
    tr.after(h("tr", { class: "summary-row" }, h("td", { colSpan: 7 },
      h("dl", {}, cells.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v)))))));
  } catch (e) { toast(e.message); }
}

function reviewSession(s) {  // open a session's alerts in the queue, to decide the ones left
  if (session && session.id !== s.id) { toast("Stop the running session first: its alerts are in the queue."); return; }
  location.hash = "#ops";
  if (session) return;  // already open
  clearAlerts();
  if (ACTIVE.includes(s.status)) { attach(s); return; }
  onStatus({ session_id: s.id, status: s.status, error: s.error });
  $("sessionTag").textContent = s.id;
  $("sourceTag").textContent = describeSource(s.source);
  syncAlerts(s.id);
}

async function deleteSession(id) {
  if (!confirm(`Delete ${id}, its alerts and snapshots? Download the CSV first to keep a record.`)) return;
  try { await api(`/sessions/${id}`, { method: "DELETE" }); toast("Session deleted.", "ok"); loadSessions(); if (id === endedId) { endedId = null; clearAlerts(); $("exports").hidden = true; } }
  catch (e) { toast(e.message); }
}

/* ---------- start-up ---------- */
async function reattach() {  // a page reload must not lose a running session (only MAX_SESSIONS may run)
  try {
    const page = await api("/sessions?status=running&limit=1");
    if (page.items.length) { clearAlerts(); attach(page.items[0]); }
  } catch { /* the health pill already reports an unreachable backend */ }
}

async function boot() {
  checkHealth();
  await loadModel();
  await loadVideos();
  reattach();
  route();
}

setTheme(localStorage.getItem("theme") === "light");
setSound(soundOn);
showStats();
renderQueue();
boot();
