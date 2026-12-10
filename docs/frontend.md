# Frontend: suggested features

For whoever builds the production operator frontend. The API contract is [backend.md](backend.md); the basic test page in [`frontend/`](../frontend/) shows each call working. The user is one operator watching a thermal drone feed at night and confirming or dismissing person alerts, so every item below is judged by one question: does it help that operator decide faster and miss less?

Status: suggestions, 11 Dec 2026. Nothing here is built in the production frontend yet. Items marked **needs backend** depend on a backend feature that does not exist yet.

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

## Needs backend (do these after the matching backend feature exists)

| Feature | Backend feature it needs |
|---|---|
| Draw alert zones (polygons) on the video; alerts only inside, or never inside | Zones per session |
| Map with alert positions | Geolocation from drone telemetry |
| Short evidence clip per alert (seconds before and after) | Alert clip recording |
| White-hot / black-hot switch per session | Polarity setting |
| Per-operator login; who decided what | User accounts and an audit log |
| "Same person as alert #12" grouping | Alert deduplication across track-ID switches |
| Mark a dismissed alert as "animal", "vehicle", "background" | Dismiss reasons stored with the decision, exported for retraining |
