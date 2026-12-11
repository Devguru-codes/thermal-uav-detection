// Basic operator page for the backend API (docs/backend.md). No build step; the real frontend replaces it.
"use strict";

const $ = (id) => document.getElementById(id);
const conn = {
  base: localStorage.getItem("apiBase") || "/api/v1",
  key: localStorage.getItem("apiKey") || "",
};
let session = null;   // current session object
let events = null;    // EventSource
const alertsById = new Map();

function headers(extra = {}) {
  return conn.key ? { "X-API-Key": conn.key, ...extra } : extra;
}

function withKey(url) {  // <img> and EventSource cannot send headers
  return conn.key ? `${url}${url.includes("?") ? "&" : "?"}api_key=${encodeURIComponent(conn.key)}` : url;
}

function apiUrl(path) {  // server paths such as snapshot_url are host-relative: resolve them on the API's host
  return new URL(path, new URL(conn.base, location.href)).href;
}

async function api(path, opts = {}) {
  const res = await fetch(conn.base + path, { ...opts, headers: headers(opts.headers) });
  if (!res.ok) {
    let msg = `${res.status}`;
    try { const e = (await res.json()).error; msg = `${e.code}: ${e.message}`; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return res.status === 204 ? null : res.json();
}

function setStatus(text, cls = "") {
  const el = $("sessionStatus");
  el.textContent = text;
  el.className = `status ${cls}`;
}

async function loadModel() {
  try {
    const m = await api("/model");
    $("model").textContent = `${m.name} · ${m.provider} ${m.precision} · ${m.input_size}px · ${m.classes.join(", ")}`;
    $("limits").textContent = `Tested limits: ${m.tested_limits}. Alerts are decision support; an operator decides.`;
    $("ruleN").value = m.defaults.alert.n;
    $("ruleM").value = m.defaults.alert.m;
    $("ruleT").value = m.defaults.alert.threshold;
    $("detectConf").value = m.defaults.conf_threshold;
  } catch (e) {
    $("model").textContent = `Backend not reachable or not ready (${e.message})`;
  }
}

async function loadVideos(selectId) {
  try {
    const page = await api("/videos?limit=200");
    const sel = $("videoSelect");
    sel.replaceChildren(...page.items.map((v) => {
      const o = document.createElement("option");
      o.value = v.video_id;
      o.textContent = `${v.filename} (${v.width}x${v.height}, ${v.duration_s.toFixed(1)} s)`;
      return o;
    }));
    if (selectId) sel.value = selectId;
  } catch (e) { $("uploadStatus").textContent = e.message; }
}

$("uploadForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = $("videoFile").files[0];
  if (!f) return;
  const body = new FormData();
  body.append("file", f);
  $("uploadStatus").textContent = "Uploading…";
  try {
    const v = await api("/videos", { method: "POST", body });
    $("uploadStatus").textContent = `Uploaded ${v.filename}: ${v.frames} frames at ${v.fps} fps`;
    await loadVideos(v.video_id);
  } catch (e) { $("uploadStatus").textContent = `Upload failed: ${e.message}`; }
});

function rule() {
  return { n: +$("ruleN").value, m: +$("ruleM").value, threshold: +$("ruleT").value };
}

$("startBtn").addEventListener("click", async () => {
  const videoId = $("videoSelect").value;
  if (!videoId) { setStatus("Upload or pick a video first", "failed"); return; }
  try {
    session = await api("/sessions", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: { type: "video", video_id: videoId }, alert: rule(),
                             realtime: $("realtime").checked, loop: $("loop").checked }),
    });
    alertsById.clear();
    $("alerts").replaceChildren();
    $("alertCount").textContent = "0";
    attach(session);
  } catch (e) { setStatus(e.message, "failed"); }
});

$("stopBtn").addEventListener("click", async () => {
  if (session) await api(`/sessions/${session.id}/stop`, { method: "POST" }).catch((e) => setStatus(e.message, "failed"));
});

$("applyRule").addEventListener("click", async () => {
  if (!session) return;
  try {
    const s = await api(`/sessions/${session.id}/alert-rule`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(rule()),
    });
    setStatus(`running · rule ${s.alert.n}-of-${s.alert.m} at ${s.alert.threshold}`, "running");
  } catch (e) { setStatus(e.message, "failed"); }
});

function attach(s) {
  const img = $("stream");
  img.src = withKey(`${conn.base}/sessions/${s.id}/stream.mjpg`);
  img.hidden = false;
  $("noStream").hidden = true;
  $("stopBtn").disabled = false;
  $("applyRule").disabled = false;
  $("csvLink").hidden = true;
  $("exportLink").hidden = true;
  setStatus(s.status, "running");
  if (events) events.close();
  events = new EventSource(withKey(`${conn.base}/sessions/${s.id}/events`));
  // session.status is the first event of every (re)connection: reload the alerts sent while disconnected
  events.addEventListener("session.status", (e) => { onStatus(JSON.parse(e.data)); syncAlerts(s.id); });
  events.addEventListener("session.stats", (e) => showStats(JSON.parse(e.data)));
  events.addEventListener("alert.created", (e) => upsertAlert(JSON.parse(e.data)));
  events.addEventListener("alert.decided", (e) => upsertAlert(JSON.parse(e.data)));
  events.addEventListener("alert.clip_ready", (e) => upsertAlert(JSON.parse(e.data)));
}

async function syncAlerts(id) {
  try {
    const page = await api(`/alerts?session_id=${id}&limit=200`);
    page.items.reverse().forEach(upsertAlert);  // oldest first, so the newest ends on top
  } catch (e) { setStatus(`could not reload alerts: ${e.message}`, "failed"); }
}

function onStatus(d) {
  setStatus(d.error ? `${d.status}: ${d.error}` : d.status, d.status === "running" ? "running" : d.status === "failed" ? "failed" : "");
  if (!["starting", "running", "stopping"].includes(d.status)) {
    if (events) { events.close(); events = null; }
    $("stopBtn").disabled = true;
    $("applyRule").disabled = true;
    $("stream").hidden = true;
    $("noStream").hidden = false;
    $("noStream").textContent = `Session ${d.status}.`;
    const link = $("csvLink");
    link.hidden = false;
    link.onclick = (ev) => { ev.preventDefault(); download(d.session_id, "alerts.csv", "alerts.csv"); };
    const zip = $("exportLink");
    zip.hidden = false;
    zip.onclick = (ev) => { ev.preventDefault(); download(d.session_id, "training-export.zip", "training.zip"); };
  }
}

async function download(id, path, suffix) {
  const res = await fetch(`${conn.base}/sessions/${id}/${path}`, { headers: headers() });
  if (!res.ok) { setStatus(`Download failed: ${res.status}`, "failed"); return; }
  const url = URL.createObjectURL(await res.blob());
  Object.assign(document.createElement("a"), { href: url, download: `${id}_${suffix}` }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);  // revoking at once can cancel the download in some browsers
}

const STAT_LABELS = { fps: "fps", frames_processed: "processed", frames_dropped: "dropped", inference_ms_p50: "inference p50 ms",
  latency_ms_p95: "latency p95 ms", alerts_total: "alerts", viewers: "viewers" };

function showStats(st) {
  $("stats").replaceChildren(...Object.entries(STAT_LABELS).flatMap(([k, label]) => {
    const dt = document.createElement("dt"); dt.textContent = label;
    const dd = document.createElement("dd"); dd.textContent = st[k] ?? "–";
    return [dt, dd];
  }));
}

function upsertAlert(a) {
  alertsById.set(a.id, a);
  let li = document.getElementById(`a-${a.id}`);
  if (!li) {
    li = document.createElement("li");
    li.id = `a-${a.id}`;
    $("alerts").prepend(li);
  }
  li.className = `alert ${a.status}`;
  const img = document.createElement("img");
  img.src = withKey(apiUrl(a.clip_url || a.snapshot_url));  // the evidence clip once it is ready (ALERT_CLIPS)
  img.alt = `Snapshot of alert on track ${a.track_id}`;
  img.loading = "lazy";
  const meta = document.createElement("div");
  meta.className = "meta";
  const title = document.createElement("div");
  const b = document.createElement("b");
  b.textContent = `${a.class_name} · track ${a.track_id} · ${a.status}`;
  title.append(b);
  const info = document.createElement("div");
  info.className = "muted";
  info.textContent = `score ${a.score.toFixed(2)} · t=${a.frame_time_s.toFixed(1)} s · ${new Date(a.created_at).toLocaleTimeString()}`;
  meta.append(title, info);
  if (a.status === "pending") {
    const actions = document.createElement("div");
    actions.className = "actions";
    const reason = document.createElement("select");  // what a dismissed alert really was (training export)
    reason.setAttribute("aria-label", "Dismiss reason");
    for (const r of ["background", "animal", "vehicle", "other"]) reason.append(new Option(r, r));
    for (const [label, decision] of [["Confirm", "confirm"], ["Dismiss", "dismiss"]]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = label;
      btn.addEventListener("click", () => decide(a.id, decision, btn, decision === "dismiss" ? reason.value : null));
      actions.append(btn);
    }
    actions.append(reason);
    meta.append(actions);
  } else if (a.decision) {
    const d = document.createElement("div");
    d.className = "muted";
    d.textContent = `decided in ${a.decision.decision_s.toFixed(1)} s${a.decision.reason ? ` · ${a.decision.reason}` : ""}`
      + `${a.decision.note ? ` · ${a.decision.note}` : ""}`;
    meta.append(d);
  }
  li.replaceChildren(img, meta);
  $("alertCount").textContent = String([...alertsById.values()].filter((x) => x.status === "pending").length);
}

async function decide(id, decision, btn, reason) {
  btn.disabled = true;
  try {
    upsertAlert(await api(`/alerts/${id}/decision`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ decision, reason }),
    }));
  } catch (e) { btn.disabled = false; alert(e.message); }
}

$("detectForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const f = $("imageFile").files[0];
  if (!f) return;
  const body = new FormData();
  body.append("file", f);
  try {  // one request (one inference): boxes are drawn here from the JSON
    const json = await api(`/detect?conf=${$("detectConf").value}`, { method: "POST", body });
    $("detectOut").textContent = JSON.stringify(json, null, 2);
    await drawDetections(f, json.detections, $("detectConf").value);
  } catch (e) { $("detectOut").textContent = e.message; }
});

async function drawDetections(file, dets, conf) {
  const canvas = $("detectImg");
  let bmp;
  try { bmp = await createImageBitmap(file); } catch {
    // the browser cannot show this file (e.g. 16-bit TIFF): let the server draw it, at the cost of a second inference
    const body = new FormData();
    body.append("file", file);
    const res = await fetch(`${conn.base}/detect?conf=${conf}&format=jpeg`, { method: "POST", body, headers: headers() });
    if (!res.ok) { canvas.hidden = true; return; }
    bmp = await createImageBitmap(await res.blob());
    dets = [];  // already drawn
  }
  Object.assign(canvas, { width: bmp.width, height: bmp.height, hidden: false });
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bmp, 0, 0);
  ctx.lineWidth = 2;
  ctx.font = "12px sans-serif";
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = ctx.fillStyle = d.class_name === "Person" ? "#ffc800" : "#00a0ff";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillText(`${d.class_name} ${d.score.toFixed(2)}`, x1, Math.max(12, y1 - 3));
  }
}

$("apiBase").value = conn.base;
$("apiKey").value = conn.key;
$("saveConn").addEventListener("click", () => {
  conn.base = $("apiBase").value.replace(/\/$/, "") || "/api/v1";
  conn.key = $("apiKey").value;
  localStorage.setItem("apiBase", conn.base);
  localStorage.setItem("apiKey", conn.key);
  loadModel();
  loadVideos();
});

async function reattach() {  // a page reload must not lose a running session (only MAX_SESSIONS may run)
  try {
    const page = await api("/sessions?status=running&limit=1");
    if (page.items.length) { session = page.items[0]; attach(session); }
  } catch { /* loadModel already reports an unreachable backend */ }
}

loadModel();
loadVideos();
reattach();
