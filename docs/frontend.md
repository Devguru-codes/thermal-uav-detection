# Building the frontend

How to build the production operator frontend on top of the backend. Written for a person or an AI coding agent starting from zero. Three sources, in this order:

| Source | Use it for |
|---|---|
| [`docs/openapi.json`](openapi.json) | **The contract, machine-readable**: every path, parameter, request and response schema. Generate typed clients from it. A test keeps it identical to the code |
| [`docs/backend.md`](backend.md) | Behaviour the schema cannot say: when events fire, what each status means, limits, error codes, settings |
| [`frontend/app.js`](../frontend/app.js) | **A working reference client** (about 300 lines, no build step) that does every flow below. When in doubt, copy what it does |

The user is one operator watching a thermal drone feed, often at night, confirming or dismissing person alerts. Judge every screen by one question: does it help that operator decide faster and miss less?

![The basic test page during a live session](images/operator_page.jpg)

*The test page served by the backend at `/`. The production frontend replaces it; everything it shows comes from the API below.*

---

## 1. Run a backend to develop against

Either way gives `http://127.0.0.1:8000/api/v1`, live API docs at `http://127.0.0.1:8000/docs`, and the test page at `http://127.0.0.1:8000/`.

**Python (CPU is enough; no GPU needed):** follow [backend/README.md](../backend/README.md), or in short, from `backend/`:

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements-dev.txt; Copy-Item .env.example .env; python ..\models\download.py; .venv\Scripts\python -m app
```

**Docker:** see [backend/README.md](../backend/README.md#run-with-docker-cpu). The image requires `-e API_KEY=…`.

**Settings a frontend developer needs** (in `backend/.env`, see [backend.md](backend.md#configuration-env)):

| Setting | Why |
|---|---|
| `CORS_ORIGINS=http://localhost:5173` | Your dev server's origin (comma list). Without it the browser blocks cross-origin calls |
| `API_KEY=dev-key` | Turns auth on, so you build the key handling from day one |
| `ALLOWED_SOURCE_TYPES=video,file` | Add `stream`, `webcam` only when you build those inputs |
| `ALERT_CLIPS=true` | To see `clip_url` and `alert.clip_ready` during development |

Demo clips: put `.mp4` files in `data/videos/` (the repo root's `data/`, git-ignored) or upload them with `POST /videos`.

## 2. Generate a typed client

```powershell
npx openapi-typescript docs/openapi.json -o src/api/schema.ts
```

Any OpenAPI 3 generator works (`openapi-typescript`, `orval`, `openapi-generator`). The schema names to know: `Session`, `SessionCreate`, `SessionStats`, `Alert`, `DecisionIn`, `Video`, `Zone`, `Position`, `ModelInfo`, `ErrorOut`. Server-sent events are not in OpenAPI; their payloads use these same schemas (section 4).

## 3. The flows, in order

```mermaid
sequenceDiagram
    participant UI as Frontend
    participant API as Backend /api/v1
    UI->>API: GET /model (names, defaults, tested_limits)
    UI->>API: GET /sessions?status=running&limit=1
    alt a session is already running (page reload)
        API-->>UI: Session: reattach to it
    else none
        UI->>API: POST /videos (multipart file) -> Video
        UI->>API: POST /sessions {source, alert, zones, polarity} -> Session
    end
    UI->>API: <img src=".../sessions/{id}/stream.mjpg?api_key=...">
    UI->>API: new EventSource(".../sessions/{id}/events?api_key=...")
    API-->>UI: session.status (always first) -> UI reloads GET /alerts?session_id=
    API-->>UI: alert.created / alert.clip_ready / session.stats / ...
    UI->>API: POST /alerts/{id}/decision {decision, reason}
    API-->>UI: alert.decided
    UI->>API: POST /sessions/{id}/stop
    API-->>UI: session.status: stopped / finished / failed
    UI->>API: GET /sessions/{id}/summary, /alerts.csv, /training-export.zip, DELETE /sessions/{id}
```

| Step | Call | Notes |
|---|---|---|
| Start-up | `GET /model` | Show `tested_limits` permanently: the model fails at new sites. Use `defaults` to fill the alert-rule controls |
| Reattach | `GET /sessions?status=running&limit=1` | Only `MAX_SESSIONS` (default 1) may run; after a reload, starting again returns `409 session_limit`. Attach to the running one instead |
| Upload | `POST /videos` (multipart field `file`) | Optional flight log: `PUT /videos/{id}/telemetry` (DJI `.srt` or CSV) gives alerts a map `position` |
| Start | `POST /sessions` | Body `SessionCreate`: `source`, optional `alert {n, m, threshold}`, `zones`, `polarity`, `realtime`, `loop` |
| Video | `<img src="{base}/sessions/{id}/stream.mjpg">` | MJPEG plays in a plain `<img>`. Query `width`, `quality`, `max_fps`, `draw=all|alerts|none`. Ends when the session ends |
| Events | `new EventSource("{base}/sessions/{id}/events")` | See section 4. Close it when `session.status` is not `starting`, `running` or `stopping` |
| Decide | `POST /alerts/{id}/decision` | `{"decision": "confirm"}` or `{"decision": "dismiss", "reason": "animal"}`; reasons `animal`, `vehicle`, `background`, `other`. A second decision is `409 already_decided` |
| Live changes | `PATCH /sessions/{id}/alert-rule`, `PUT /sessions/{id}/zones` | Apply from the next frame |
| Stop | `POST /sessions/{id}/stop` | Idempotent |
| After | `GET /sessions/{id}/summary`, `/alerts.csv`, `/training-export.zip`; `DELETE /sessions/{id}` | Delete frees disk (alerts, snapshots, clips) |

## 4. Events (`GET /sessions/{id}/events`)

Each message has `event:` and a JSON `data:` line. Listen by name: `es.addEventListener("alert.created", e => …JSON.parse(e.data))`.

| `event` | `data` (OpenAPI schema) | Do this |
|---|---|---|
| `session.status` | `{session_id, status, error}` | **Always the first event of every connection**: reload `GET /alerts?session_id=…`, because events sent while disconnected are not replayed. On an end status, show `error` if any and close the stream |
| `session.stats` | `SessionStats` + `session_id` | Health strip: `fps`, `frames_dropped`, `latency_ms_p95`, `reconnects` |
| `alert.created` | `Alert` | Add to the queue; sound and visual cue |
| `alert.decided` | `Alert` | Update the card (another screen may have decided it) |
| `alert.clip_ready` | `Alert` with `clip_url` | Swap the snapshot for the clip |
| `source.reconnecting` / `source.reconnected` | `{session_id}` / `{session_id, reconnects}` | Show and clear a "stream lost, reconnecting" banner |

## 5. Rules that will bite

- **Auth in `<img>` and `EventSource`.** They cannot send headers. With `API_KEY` set, add `?api_key=<key>` to `stream.mjpg`, `events`, `snapshot.jpg` and `clip.webp`. Every other call sends the `X-API-Key` header.
- **URLs in responses are paths without a host** (`snapshot_url`, `clip_url`): resolve them against the API base, e.g. `new URL(alert.snapshot_url, apiBase)`.
- **Boxes** are `[x1, y1, x2, y2]` pixels of the source frame. **Zones** are `[x, y]` fractions (0–1) of the frame, so draw them over the scaled video directly.
- **Errors** always have the body `{"error": {"code", "message", "details", "request_id"}}`. Switch on `code`, show `message`, log `request_id`. Codes per status: [backend.md](backend.md#error-body).
- **Alerts are decision support.** Never hide the confirm and dismiss step, and keep the model's tested limits on screen.

## 6. Minimal client (plain JavaScript)

```js
const base = "http://127.0.0.1:8000/api/v1", key = "dev-key";
const api = (path, opts = {}) => fetch(base + path, { ...opts, headers: { "X-API-Key": key, ...opts.headers } })
  .then(async r => { if (!r.ok) throw (await r.json()).error; return r.status === 204 ? null : r.json(); });
const withKey = url => `${url}${url.includes("?") ? "&" : "?"}api_key=${encodeURIComponent(key)}`;

async function run(videoId) {
  const running = (await api("/sessions?status=running&limit=1")).items[0];
  const s = running ?? await api("/sessions", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source: { type: "video", video_id: videoId } }) });
  document.querySelector("#video").src = withKey(`${base}/sessions/${s.id}/stream.mjpg`);
  const es = new EventSource(withKey(`${base}/sessions/${s.id}/events`));
  es.addEventListener("session.status", async e => {
    const alerts = await api(`/alerts?session_id=${s.id}&limit=200`);  // catch up after any (re)connect
    alerts.items.forEach(show);
    if (!["starting", "running", "stopping"].includes(JSON.parse(e.data).status)) es.close();
  });
  for (const name of ["alert.created", "alert.decided", "alert.clip_ready"]) es.addEventListener(name, e => show(JSON.parse(e.data)));
}
const decide = (id, decision, reason) => api(`/alerts/${id}/decision`, { method: "POST",
  headers: { "Content-Type": "application/json" }, body: JSON.stringify({ decision, reason }) });
function show(alert) { /* render alert.class_name, alert.score, new URL(alert.clip_url ?? alert.snapshot_url, base) */ }
```

---

## Suggested features

Status: suggestions, 11 Dec 2026. Nothing here is built in the production frontend yet.

### Must have (the backend already supports these)

| Feature | Why | API |
|---|---|---|
| Reattach to the running session on load | A page refresh must not lose the live view; only `MAX_SESSIONS` may run, so starting again fails with 409 | `GET /sessions?status=running&limit=1` |
| Reload alerts on every event-stream (re)connect | Events sent while disconnected are not replayed | On `session.status` (always the first event), `GET /alerts?session_id=…` |
| Alert queue, oldest pending first, with time waiting | The operator's job is the pending list; `decision_s` is measured from the alert's creation | `GET /alerts?status=pending`, `POST /alerts/{id}/decision` |
| Keyboard shortcuts: confirm, dismiss, next | Two clicks per alert is too slow when alerts come quickly | – |
| New-alert cue: sound plus a visual flash, mutable | An operator watching the video can miss a list update | `alert.created` event |
| Model limits always visible | The model does not work at new sites (BIRDSAI); the operator must know | `GET /model` → `tested_limits` |
| Live alert-rule control with its effect shown | Tightening N-of-M trades recall for fewer false alerts; show the dismiss rate next to the controls | `PATCH /sessions/{id}/alert-rule`, `GET /sessions/{id}/summary` |
| Pipeline health strip | Dropped frames or high latency mean the operator is not seeing real time | `session.stats` events, `GET /metrics` |
| Video view options | Lower `width`/`quality` for weak links; `draw=alerts` to declutter | `stream.mjpg?width=&quality=&draw=` |
| Session history: summary, CSV, delete | Records for review; delete keeps the disk from filling | `GET /sessions`, `/summary`, `/alerts.csv`, `DELETE /sessions/{id}` |
| Snapshot and clip URLs resolved on the API host | `snapshot_url` and `clip_url` are paths without host | – |

### Field use

- **Night mode:** dark UI with dimmed whites (or a red-on-black theme), so the operator's night vision survives.
- **Alert boxes not told apart by colour alone:** the video is grey thermal. Use thickness or a label as well, as the test page does.
- **Large touch targets:** the screen may be a tablet in a vehicle.
- **Works on a slow link:** degrade the MJPEG `width` and fps automatically when frames arrive late.

### Backend ready (added 11 Dec): build the UI for these

| Feature | API |
|---|---|
| Draw alert zones (polygons) on the video: alerts only inside include zones, never inside exclude zones. Draw in 0–1 coordinates over the MJPEG image; the stream already outlines them | `zones` on `POST /sessions`, `PUT /sessions/{id}/zones` |
| Map with alert positions (and the drone's track): upload the flight log with the video; label `drone` positions as approximate | `PUT /videos/{id}/telemetry`, alert `position {lat, lon, method}` |
| Evidence clip per alert: show `clip_url` in an `<img>` (animated WebP) once `alert.clip_ready` arrives, the snapshot before that | `ALERT_CLIPS`, `GET /alerts/{id}/clip.webp`, `alert.clip_ready` |
| White-hot / black-hot switch when starting a session, and for single images | `polarity` on `POST /sessions` and `/detect` |
| Dismiss with a reason: background, animal, vehicle, other. One key per reason | `reason` on `POST /alerts/{id}/decision`; `dismiss_reasons` in the summary |
| Training export button for ended sessions, with a note that the labels need review | `GET /sessions/{id}/training-export.zip` |
| "Stream lost, reconnecting…" banner, cleared on reconnect; a failed session shows its reason | `source.reconnecting`, `source.reconnected`, `stats.reconnects` |
| Nothing to do for duplicate alerts after tracker ID switches: the backend merges them (`ALERT_MERGE_FRAMES`) | – |

### Still needs backend

| Feature | Backend feature it needs |
|---|---|
| Per-operator login; who decided what | User accounts and an audit log (today: one shared `API_KEY` and a free-text `operator`) |
