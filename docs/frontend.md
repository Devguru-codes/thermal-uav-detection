# Frontend: suggested features

For whoever builds the production operator frontend. The API contract is [backend.md](backend.md); the basic test page in [`frontend/`](../frontend/) shows each call working. The user is one operator watching a thermal drone feed at night and confirming or dismissing person alerts, so every item below is judged by one question: does it help that operator decide faster and miss less?

Status: suggestions, 11 Dec 2026. Nothing here is built in the production frontend yet. The second table lists features whose backend support was added on 11 Dec; the last table still needs backend work.

## Must have (the backend already supports these)

| Feature | Why | API |
|---|---|---|
| Reattach to the running session on load | A page refresh must not lose the live view; only `MAX_SESSIONS` may run, so starting again fails with 409 | `GET /sessions?status=running&limit=1` |
| Reload alerts on every event-stream (re)connect | Events sent while disconnected are not replayed | On `session.status` (always the first event), `GET /alerts?session_id=…` |
| Alert queue, oldest pending first, with time waiting | The operator's job is the pending list; `decision_s` is measured from the alert's creation | `GET /alerts?status=pending`, `POST /alerts/{id}/decision` |
| Keyboard shortcuts: confirm, dismiss, next | Two clicks per alert is too slow at 3 alerts a second (MONET clip) | – |
| New-alert cue: sound plus a visual flash, mutable | An operator watching the video can miss a list update | `alert.created` event |
| Model limits always visible | The model does not work at new sites (BIRDSAI); the operator must know | `GET /model` → `tested_limits` |
| Live alert-rule control with its effect shown | Tightening N-of-M trades recall for fewer false alerts; show the dismiss rate next to the controls | `PATCH /sessions/{id}/alert-rule`, `GET /sessions/{id}/summary` |
| Pipeline health strip | Dropped frames or high latency mean the operator is not seeing real time | `session.stats` events, `GET /metrics` |
| Video view options | Lower `width`/`quality` for weak links; `draw=alerts` to declutter | `stream.mjpg?width=&quality=&draw=` |
| Session history: summary, CSV, delete | Records for review; delete keeps the disk from filling | `GET /sessions`, `/summary`, `/alerts.csv`, `DELETE /sessions/{id}` |
| Snapshot URLs resolved on the API host | `snapshot_url` is a path without host | – |

## Field use

- **Night mode:** dark UI with dimmed whites (or a red-on-black theme), so the operator's night vision survives.
- **Alert boxes not told apart by colour alone:** the video is grey thermal. Use thickness or a label as well, as the test page does.
- **Large touch targets:** the screen may be a tablet in a vehicle.
- **Works on a slow link:** degrade the MJPEG `width` and fps automatically when frames arrive late.

## Backend ready (added 11 Dec): build the UI for these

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

## Still needs backend

| Feature | Backend feature it needs |
|---|---|
| Per-operator login; who decided what | User accounts and an audit log (today: one shared `API_KEY` and a free-text `operator`) |
