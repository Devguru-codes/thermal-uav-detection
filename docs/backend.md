# Backend reference

The API contract for the frontend developer and the map of the backend code. FastAPI also serves the live, generated version of this contract at `/docs` (Swagger UI) and `/openapi.json`.

> Status (10 Dec 2026): matches the code. `backend/tests/test_docs.py` fails if an endpoint or setting is added without being listed here or in `.env.example`. Speeds are in [backend_benchmarks.md](backend_benchmarks.md); the build plan is [development_plan_for_backend.md](development_plan_for_backend.md).

## Conventions

| Item | Rule |
|---|---|
| Base URL | `http://{HOST}:{PORT}{API_PREFIX}`; default `http://127.0.0.1:8000/api/v1` |
| Auth | If `API_KEY` is set in `.env`, every endpoint except `/health` needs header `X-API-Key: <key>`; otherwise `401`. Empty `API_KEY` turns auth off |
| Request ID | Send `X-Request-ID` to trace a request; the server generates one if missing and returns it on every response and in error bodies |
| Content | JSON in and out (UTF-8) unless stated; file uploads are `multipart/form-data` |
| Time | ISO 8601 in UTC, e.g. `2026-12-10T18:04:05.123Z` |
| IDs | Strings with a type prefix: `vid_…` (video), `ses_…` (session), `alr_…` (alert) |
| Boxes | `[x1, y1, x2, y2]` in pixels of the source frame, floats, origin top-left |
| Classes | `Person`, `Car`, `Bicycle`, `OtherVehicle` (ids 0–3); taken from the model, not hard-coded |
| Paging | List endpoints take `limit` and `cursor` and return `next_cursor` (`null` on the last page) |

### Error body

Every 4xx and 5xx response uses the same shape:

```json
{"error": {"code": "session_limit", "message": "Only 1 session may run at a time", "details": null, "request_id": "f3c1…"}}
```

| Status | `code` values | When |
|---|---|---|
| 400 | `bad_source`, `source_type_disabled`, `path_not_allowed` | Source cannot be used |
| 401 | `unauthorized` | Missing or wrong `X-API-Key` |
| 404 | `not_found` | Unknown id |
| 409 | `session_limit`, `already_decided`, `video_in_use`, `session_not_running`, `session_running` | State conflict |
| 413 | `too_large` | Upload over `MAX_UPLOAD_MB` / `MAX_IMAGE_MB` (refused while it arrives, before it is stored), or an image, video or stream frame over `MAX_FRAME_PIXELS` |
| 415 | `unsupported_media_type` | File type not allowed |
| 422 | `validation_error`, `unreadable_media` | Bad field values, or a file that cannot be decoded |
| 503 | `not_ready` | Model not loaded yet |
| 500 | `internal_error` | Bug; details are in the server log under the request ID |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness (no auth) |
| GET | `/ready` | Model loaded and warm |
| GET | `/metrics` | Counters and latency percentiles |
| GET | `/metrics/prometheus` | The same, in Prometheus text format |
| GET | `/model` | Model, runtime and default thresholds |
| POST | `/detect` | Detect objects in one image |
| POST | `/videos` | Upload a video clip |
| GET | `/videos` | List uploaded clips |
| GET | `/videos/{video_id}` | One clip |
| DELETE | `/videos/{video_id}` | Delete a clip |
| POST | `/sessions` | Start detection, tracking and alerts on a source |
| GET | `/sessions` | List sessions |
| GET | `/sessions/{session_id}` | One session with live stats |
| POST | `/sessions/{session_id}/stop` | Stop a session |
| DELETE | `/sessions/{session_id}` | Delete an ended session, its alerts and snapshots |
| PATCH | `/sessions/{session_id}/alert-rule` | Change N, M or threshold while running |
| PUT | `/sessions/{session_id}/zones` | Replace the alert zones while running |
| PUT | `/videos/{video_id}/telemetry` | Attach a drone flight log (DJI .srt or CSV) for alert positions |
| GET | `/sessions/{session_id}/stream.mjpg` | Annotated live video |
| GET | `/sessions/{session_id}/events` | Server-sent events: alerts, status, stats |
| GET | `/sessions/{session_id}/summary` | Counts and operator decision stats |
| GET | `/sessions/{session_id}/alerts.csv` | All alerts of a session as CSV |
| GET | `/sessions/{session_id}/training-export.zip` | Decided alerts as a YOLO dataset for retraining |
| GET | `/alerts` | List alerts with filters |
| GET | `/alerts/{alert_id}` | One alert |
| GET | `/alerts/{alert_id}/snapshot.jpg` | Frame crop saved when the alert fired |
| GET | `/alerts/{alert_id}/clip.webp` | Animated clip of the seconds around the alert (`ALERT_CLIPS`) |
| POST | `/alerts/{alert_id}/decision` | Operator confirms or dismisses an alert |

### GET /health

No auth. Always `200` while the process runs.

```json
{"status": "ok", "version": "0.1.0", "uptime_s": 132.4}
```

### GET /ready

`200` when the model is loaded and warmed up, else `503` with `not_ready`.

```json
{"ready": true, "provider": "tensorrt", "precision": "fp16", "warmup_ms": 3120.5}
```

### GET /metrics

| Field | Type | Meaning |
|---|---|---|
| `uptime_s` | float | Seconds since start |
| `requests_total` | int | HTTP requests served |
| `detect` | object | `{count: int, latency_ms: {p50, p95, p99}}` for `/detect` |
| `inference_ms` | object | `{p50, p95, p99}` of the model forward pass, all callers |
| `sessions_active` | int | Running sessions |
| `frames_processed_total` | int | Frames through the model in sessions |
| `frames_dropped_total` | int | Frames dropped by backpressure |
| `sse_clients` / `mjpeg_clients` | int | Connected viewers |
| `gpu_memory_mb` | float or null | Used GPU memory, null on CPU |

### GET /metrics/prometheus

The `/metrics` numbers in Prometheus text format (0.4.0): counters `thermal_requests_total`, `thermal_frames_processed_total`, `thermal_frames_dropped_total`; gauges `thermal_uptime_seconds`, `thermal_sessions_active`, `thermal_sse_clients`, `thermal_mjpeg_clients`, `thermal_gpu_memory_used_mb` (only when known); summaries `thermal_detect_latency_ms` and `thermal_inference_ms` with quantiles 0.5/0.95/0.99 over recent samples and a `_count`. With `API_KEY` set, a scraper that cannot send `X-API-Key` may pass `?api_key=` (Prometheus scrape config: `params: {api_key: [...]}`).

### GET /model

```json
{
  "name": "yolo26s-p2-hitmonet20",
  "file": "yolo26s-p2-hitmonet20-s0.onnx",
  "sha256": "…",
  "runtime": "onnxruntime",
  "provider": "tensorrt",
  "precision": "fp16",
  "input_size": 640,
  "classes": ["Person", "Car", "Bicycle", "OtherVehicle"],
  "alert_classes": ["Person"],
  "defaults": {"conf_threshold": 0.25, "alert": {"n": 5, "m": 10, "threshold": 0.40}},
  "licence": "AGPL-3.0",
  "tested_limits": "Held-out HIT-UAV dates mAP50 0.51; MONET 0.77; BIRDSAI TestReal Person AP50 0.002 (does not work there)"
}
```

### POST /detect

`multipart/form-data`.

| Field | In | Type | Required | Default | Rule |
|---|---|---|---|---|---|
| `file` | form | file | yes | – | JPEG, PNG, BMP or TIFF (8- or 16-bit, grey or colour); at most `MAX_IMAGE_MB` and `MAX_FRAME_PIXELS` (checked from the header before decoding) |
| `conf` | query | float | no | `CONF_THRESHOLD` | 0 < conf ≤ 1 |
| `classes` | query | string | no | all | Comma list of class names, e.g. `Person,Car` |
| `format` | query | string | no | `json` | `json` or `jpeg` (returns the image with boxes drawn) |
| `polarity` | query | string | no | `white_hot` | `black_hot` inverts the image for the model only (the model was trained on white-hot imagery and scores near zero on black-hot) |

`200` JSON:

```json
{
  "width": 640, "height": 512,
  "inference_ms": 4.8, "total_ms": 9.1,
  "detections": [{"class_id": 0, "class_name": "Person", "score": 0.83, "box": [312.5, 140.2, 324.1, 166.0]}]
}
```

Errors: `413`, `415`, `422 unreadable_media`, `503`.

### POST /videos

`multipart/form-data` with field `file`. Allowed extensions come from `ALLOWED_VIDEO_EXT` (default `mp4,avi,mkv,mov`); size up to `MAX_UPLOAD_MB`, frames up to `MAX_FRAME_PIXELS`. The server checks that OpenCV can open the file and read one frame; a rejected file is deleted.

`201`:

```json
{"video_id": "vid_8f2c…", "filename": "monet_test_clip.mp4", "size_bytes": 18234112,
 "frames": 900, "fps": 30.0, "width": 640, "height": 512, "duration_s": 30.0,
 "created_at": "2026-12-10T18:04:05.123Z", "telemetry_samples": 0}
```

Errors: `413`, `415`, `422 unreadable_media`.

### GET /videos, GET /videos/{video_id}, DELETE /videos/{video_id}

`GET /videos?limit=50&cursor=` returns `{"items": [Video], "next_cursor": null}`. `DELETE` returns `204` (the flight log goes too), or `409 video_in_use` while a session reads it.

### PUT /videos/{video_id}/telemetry

Attach the drone's flight log so this video's alerts get map positions; replaces an earlier one. `multipart/form-data` field `file`, at most `MAX_IMAGE_MB`:

- `.srt`: the subtitle file DJI drones record beside each video. Read per entry: `latitude`, `longitude`, `rel_alt` (height above take-off, used as height above ground), and `gb_yaw` / `gb_pitch` if the drone logs them. The older `GPS(lon, lat, alt)` form is read too.
- `.csv`: header `time_s,lat,lon,alt_m,yaw_deg,pitch_deg` (video time in seconds; `yaw_deg`, `pitch_deg` may be empty).

`200` with the Video (`telemetry_samples` > 0). `404`; `415` for another file type; `422 unreadable_media` if no samples with latitude, longitude and altitude are found. Sessions started on the video after this use it; streams and cameras have no telemetry input (KLV metadata in drone video streams is not read).

### POST /sessions

Starts reading the source, detecting, tracking and raising alerts.

| Field | Type | Required | Default | Rule |
|---|---|---|---|---|
| `source.type` | string | yes | – | `video` (an uploaded clip), `file` (a path under `SOURCE_ALLOWED_DIRS`), `stream` (RTSP/HTTP URL), `webcam`; each type can be turned off in `ALLOWED_SOURCE_TYPES` |
| `source.video_id` | string | for `video` | – | From `POST /videos` |
| `source.path` | string | for `file` | – | Relative to an allowed folder; `..` is rejected |
| `source.url` | string | for `stream` | – | `rtsp://`, `rtsps://`, `http://` or `https://`. A password in the URL is used to connect but never stored or returned (`rtsp://user:***@host/…`) |
| `source.index` | int | for `webcam` | 0 | ≥ 0 |
| `alert.n` | int | no | `ALERT_N` (5) | 1 ≤ n ≤ m |
| `alert.m` | int | no | `ALERT_M` (10) | 1 ≤ m ≤ `ALERT_M_MAX` |
| `alert.threshold` | float | no | `ALERT_THRESHOLD` (0.40) | 0 < t ≤ 1 |
| `conf_threshold` | float | no | `SESSION_CONF_THRESHOLD` (0.10, the research value) | Lowest detection score passed to the tracker |
| `realtime` | bool | no | `true` | For files: pace frames at the clip's fps (`false` = as fast as possible, for benchmarks) |
| `loop` | bool | no | `false` | For files: restart at the end |
| `max_fps` | float or null | no | `null` | Cap on processed frames per second |
| `polarity` | string | no | `white_hot` | `black_hot` for cameras that show heat as dark: frames are inverted for the model only; video, snapshots and exports keep the camera's look |
| `zones` | list | no | `[]` | Up to 20 `{name, mode, points}`: `mode` is `include` or `exclude`, `points` 3–64 corners `[x, y]` as fractions (0–1) of the frame width and height. A track can alert only where its feet (box bottom centre) are inside an include zone (if there is any) and inside no exclude zone. Tracking and the video are not affected; zones are outlined on the MJPEG stream |

`201` returns a **Session**:

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `ses_…` |
| `status` | string | `starting`, `running`, `stopping`, `stopped` (by request), `finished` (a video or file ended), `failed` (`error` says why: a stream or camera that stops sending frames, a frame over `MAX_FRAME_PIXELS`, an inference error, or a server restart) |
| `source` | object | As sent, with any URL password masked |
| `alert` | object | `{n, m, threshold}` in force |
| `conf_threshold` | float | In force |
| `created_at`, `started_at`, `ended_at` | string or null | Times |
| `error` | string or null | Reason when `failed` |
| `polarity`, `zones` | string, list | In force |
| `stats` | object | `{frames_read, frames_processed, frames_dropped, fps, inference_ms_p50, latency_ms_p95, alerts_total, viewers, reconnects}`; `reconnects` counts how often a stream or camera came back |

Errors: `400`, `404` (unknown `video_id`), `409 session_limit` (more than `MAX_SESSIONS`), `413` (frames over `MAX_FRAME_PIXELS`), `422`, `503`.

### GET /sessions, GET /sessions/{session_id}

`GET /sessions?status=running&limit=50&cursor=` returns `{"items": [Session], "next_cursor": null}`. Stats are live for running sessions and final for ended ones.

### POST /sessions/{session_id}/stop

Idempotent. `200` with the Session (`stopping` or `stopped`). The video file is kept.

### DELETE /sessions/{session_id}

Deletes an ended session, all its alerts and their snapshot images; nothing else removes them, so a long-running server should delete sessions it no longer needs (download `alerts.csv` first to keep a record). `204`; `404` if unknown; `409 session_running` while it is still active (stop it first). The video file is kept.

### PATCH /sessions/{session_id}/alert-rule

Body: any of `{"n": int, "m": int, "threshold": float}`, same rules as above. Applies from the next frame. Tracks that already alerted stay confirmed and do not alert again. `200` with the Session; `409 session_not_running` if it has ended.

### PUT /sessions/{session_id}/zones

Body `{"zones": [Zone]}` (same rules as `zones` above; `[]` removes them). Applies from the next frame; tracks that already alerted stay alerted. `200` with the Session; `409 session_not_running` if it has ended; `422` for a bad polygon.

### GET /sessions/{session_id}/stream.mjpg

`multipart/x-mixed-replace; boundary=frame` stream of JPEG frames with boxes, track IDs and alert highlights; use it directly as an `<img src>`. Each viewer gets its own small queue: a slow viewer skips frames and never slows the pipeline.

| Query | Type | Default | Rule |
|---|---|---|---|
| `quality` | int | `STREAM_JPEG_QUALITY` (80) | 10–95 |
| `max_fps` | float | `STREAM_MAX_FPS` (15) | 1–60 |
| `width` | int | source width | 160–1920, keeps aspect |
| `draw` | string | `all` | `all` (every track), `alerts` (only alerting tracks), `none` (raw video) |

The stream ends when the session ends; asking for it after that gives `409 session_not_running`. Browsers send no API-key header for `<img>` or `EventSource`, so with `API_KEY` set this endpoint, `/events`, `/alerts/{id}/snapshot.jpg`, `/alerts/{id}/clip.webp` and `/metrics/prometheus` also accept `?api_key=` (use only on a trusted network).

### GET /sessions/{session_id}/events

`text/event-stream` (server-sent events). A comment line `: ping` is sent every `SSE_HEARTBEAT_S` seconds. Each event has `id`, `event` and a JSON `data` line. `Last-Event-ID` is not supported: events sent while a client was disconnected are not replayed. `session.status` is always the first event of a connection, so on it reload `GET /alerts?session_id=…` (the operator console does this).

| `event` | `data` | When |
|---|---|---|
| `session.status` | `{"session_id", "status", "error"}` | On every status change |
| `session.stats` | Session `stats` object plus `session_id` | Every `STATS_INTERVAL_S` seconds |
| `alert.created` | An **Alert** | A track is confirmed by the N-of-M rule (after the row is saved) |
| `alert.decided` | An **Alert** with its `decision` | After `POST /alerts/{id}/decision` |
| `alert.clip_ready` | An **Alert** with its `clip_url` | Its evidence clip is saved (`ALERT_CLIPS`; a few seconds after `alert.created`) |
| `source.reconnecting` | `{"session_id"}` | A stream or camera stopped sending frames; retrying for `STREAM_RECONNECT_S` |
| `source.reconnected` | `{"session_id", "reconnects"}` | It came back; the session goes on (the session fails if it does not) |

### GET /sessions/{session_id}/summary

```json
{"session_id": "ses_…", "status": "finished", "duration_s": 30.1, "frames_processed": 903, "fps_mean": 29.9,
 "alerts_total": 12, "confirmed": 7, "dismissed": 4, "pending": 1,
 "dismiss_rate": 0.364, "median_decision_s": 3.2, "dismiss_reasons": {"animal": 3, "background": 1}}
```

`dismiss_reasons` counts dismissed alerts by the operator's `reason` (`unspecified` when none was given): at a new site it shows what the model confuses with people.

### GET /sessions/{session_id}/alerts.csv

`text/csv` download with one row per alert: `alert_id, session_id, track_id, class_name, score, x1, y1, x2, y2, frame_index, frame_time_s, created_at, status, decision, reason, note, operator, decided_at, decision_s, lat, lon, geo_method`.

### GET /sessions/{session_id}/training-export.zip

`application/zip` with every decided alert that has a saved frame (`SAVE_ALERT_FRAMES`), as a YOLO dataset to review and retrain on: `images/<alert_id>.jpg` (full frame), `labels/<alert_id>.txt`, `data.yaml`, `decisions.csv` and `README.txt`. In each label file the decided alert's own box is the operator's ground truth (kept when confirmed, removed when dismissed); every other box is the model's prediction on that frame and must be reviewed before training. Frames are white-hot as the model sees them (black-hot sessions are exported inverted). Alerts whose class the current model does not have are left out. Header `X-Images` gives the image count. `404` for an unknown session. Pending alerts are left out.

### GET /alerts

| Query | Type | Default | Rule |
|---|---|---|---|
| `session_id` | string | all | – |
| `status` | string | all | `pending`, `confirmed`, `dismissed` |
| `limit` | int | 50 | 1–200 |
| `cursor` | string | – | From `next_cursor` |

Returns `{"items": [Alert], "next_cursor": null}`, newest first.

**Alert**:

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `alr_…` |
| `session_id` | string | Session that raised it |
| `track_id` | int | ByteTrack ID within the session |
| `class_name` | string | `Person` unless `ALERT_CLASSES` adds more |
| `score` | float | Detector score on the confirming frame |
| `box` | float[4] | Box on the confirming frame |
| `frame_index` | int | Frame number in the source |
| `frame_time_s` | float | Position in the source, seconds |
| `created_at` | string | Time the alert was raised |
| `status` | string | `pending`, `confirmed`, `dismissed` |
| `decision` | object or null | `{decision, reason, note, operator, decided_at, decision_s}`; `decision_s` = seconds from alert to decision |
| `snapshot_url` | string | Path of `/alerts/{id}/snapshot.jpg`, without host: resolve it against the API's origin |
| `clip_url` | string or null | Path of `/alerts/{id}/clip.webp` once the clip is saved (`ALERT_CLIPS`), else `null` |
| `position` | object or null | `{lat, lon, method}` when the video has telemetry within `TELEMETRY_MAX_GAP_S` of the alert. `projected`: where the box's feet meet flat ground, from the drone's position, height above take-off, heading (`yaw`) and camera pitch (`DEFAULT_GIMBAL_PITCH_DEG` if not logged) with `CAMERA_HFOV_DEG`; error grows with oblique views, hills and distance. `drone`: the log has no heading, so only the drone's own position is given |

### GET /alerts/{alert_id}, GET /alerts/{alert_id}/snapshot.jpg

The alert as above, or the JPEG crop (box plus `SNAPSHOT_PAD` context) saved when it fired.

### GET /alerts/{alert_id}/clip.webp

Animated WebP (loops; plays in an `<img>` in current browsers) of the seconds around the alert, with boxes and zones drawn. Only with `ALERT_CLIPS`; ready a few seconds after the alert (`alert.clip_ready` event). Accepts `?api_key=` like the snapshot. `404` if there is none.

### POST /alerts/{alert_id}/decision

| Field | Type | Required | Rule |
|---|---|---|---|
| `decision` | string | yes | `confirm` or `dismiss` |
| `reason` | string | no | What the alert really shows: `person`, `animal`, `vehicle`, `background`, `other`. A confirm may only be `person`; a dismiss may not be `person` (`422`) |
| `note` | string | no | ≤ 500 characters |
| `operator` | string | no | ≤ 64 characters |

`200` with the updated Alert, and an `alert.decided` event. `409 already_decided` on a second decision.

## Configuration (`.env`)

All settings are read from environment variables or `backend/.env` at start-up and validated; an invalid value stops the server with a message naming the variable. `backend/.env.example` lists every key.

| Variable | Type | Default | Meaning |
|---|---|---|---|
| `APP_ENV` | `development` / `production` | `development` | Production turns off `/docs` unless `DOCS_ENABLED=true` and requires `API_KEY` |
| `HOST`, `PORT` | str, int | `127.0.0.1`, `8000` | Bind address |
| `API_PREFIX` | str | `/api/v1` | Route prefix |
| `API_KEY` | secret str | empty | Empty = auth off |
| `CORS_ORIGINS` | comma list | empty | Allowed browser origins for the frontend |
| `DOCS_ENABLED` | bool | `true` | Swagger UI at `/docs` |
| `FRONTEND_ENABLED`, `FRONTEND_DIR` | bool, path | `true`, `../frontend` | Serve the operator console at `/` |
| `LOG_LEVEL`, `LOG_JSON` | str, bool | `INFO`, `false` | Logging |
| `MODEL_NAME` | str | `yolo26s-p2-hitmonet20` | Name shown by `/model` |
| `MODEL_PATH` | path | `../models/weights/yolo26s-p2-hitmonet20-s0.onnx` | ONNX file |
| `MODEL_CLASSES` | comma list | `Person,Car,Bicycle,OtherVehicle` | Class names by id |
| `MODEL_INPUT_SIZE` | int | `640` | Square input size the model was exported at (checked against the file) |
| `MODEL_LICENCE`, `MODEL_TESTED_LIMITS` | str | `AGPL-3.0`, the held-out scores | Shown by `/model` and the operator console's warning bar |
| `PROVIDER` | `cpu` / `cuda` / `tensorrt` | `cpu` | ONNX Runtime execution provider |
| `PRECISION` | `fp32` / `fp16` | `fp32` | `fp16` applies to `tensorrt` |
| `PROVIDER_FALLBACK` | bool | `false` | If the provider fails to load, fall back to the next one (`tensorrt` → `cuda` → `cpu`) instead of stopping |
| `TRT_CACHE_DIR` | path | `../models/trt_cache` | TensorRT engine cache |
| `TRT_WORKSPACE_MB` | int | `1024` | TensorRT build workspace |
| `TRT_LIB_DIR` | path | unset | Folder with the TensorRT libraries; unset = found from the `tensorrt` pip package |
| `CPU_THREADS` | int | `0` | ONNX Runtime intra-op threads (0 = library default) |
| `WARMUP_RUNS` | int | `10` | Forward passes at start-up |
| `CONF_THRESHOLD` | float | `0.25` | `/detect` default score threshold |
| `SESSION_CONF_THRESHOLD` | float | `0.10` | Detections passed to the tracker in sessions (as in the research) |
| `NMS_IOU`, `MAX_DET` | float, int | `0.7`, `300` | Non-maximum suppression IoU and box limit (Ultralytics defaults) |
| `ALERT_N`, `ALERT_M`, `ALERT_THRESHOLD` | int, int, float | `5`, `10`, `0.40` | N-of-M rule defaults |
| `ALERT_M_MAX` | int | `300` | Largest window a client may ask for |
| `ALERT_CLASSES` | comma list | `Person` | Classes that can raise alerts |
| `ALERT_MERGE_FRAMES`, `ALERT_MERGE_DIST` | int, float | `60`, `1.0` | One alert per person across tracker ID switches: a track confirmed within this many processed frames of where an alerted track was lost, and within this many of its box sizes, continues that alert instead of raising a new one. `0` frames = off. Measured on MONET test video: 37% fewer alert events, no person loses their own alert ([report](../research/reports/alert_merge_2026-12-11.md)) |
| `TRACK_HIGH_THRESH`, `TRACK_LOW_THRESH`, `NEW_TRACK_THRESH`, `TRACK_BUFFER`, `MATCH_THRESH`, `FUSE_SCORE` | float/int/bool | `0.25`, `0.1`, `0.25`, `30`, `0.8`, `true` (Ultralytics `bytetrack.yaml`, as in the research) | Tracker |
| `MAX_SESSIONS` | int | `1` | Sessions running at once |
| `FRAME_QUEUE_SIZE` | int | `2` | Frames waiting for the model; in real time the oldest is dropped (counted), offline the reader waits |
| `RESULT_QUEUE_SIZE` | int | `64` | Processed frames waiting for the event loop; past it, frames without a new alert skip display (counted) |
| `EVENT_QUEUE_SIZE` | int | `256` | Events buffered per SSE client; a stalled client loses its oldest |
| `SOURCE_TIMEOUT_S` | float | `10` | Open/read timeout for RTSP/HTTP sources |
| `STREAM_RECONNECT_S` | float | `30` | How long to keep reconnecting a lost stream or camera (backoff 1, 2, 4, then every 5 s) before the session fails; `0` = fail at once |
| `ALLOWED_SOURCE_TYPES` | comma list | `video,file` | Enabled source types |
| `SOURCE_ALLOWED_DIRS` | comma list of paths | `../data/videos` | Folders `file` sources may read |
| `UPLOAD_DIR` | path | `../data/uploads` | Uploaded clips |
| `MAX_UPLOAD_MB`, `MAX_IMAGE_MB` | int | `500`, `20` | Upload limits, enforced while the body arrives |
| `MAX_FRAME_PIXELS` | int | `16777216` (4096×4096) | Largest width × height of an image, video or stream frame |
| `ALLOWED_VIDEO_EXT` | comma list | `mp4,avi,mkv,mov` | Upload types |
| `DB_PATH` | path | `../data/backend.sqlite3` | SQLite database |
| `SNAPSHOT_DIR`, `SNAPSHOT_PAD` | path, float | `../data/snapshots`, `0.5` | Alert crops and their context margin (fraction of box size) |
| `ALERT_CLIPS` | bool | `false` | Save an animated WebP per alert: `ALERT_CLIP_PRE_S` before to `ALERT_CLIP_POST_S` after, at `ALERT_CLIP_FPS`, `ALERT_CLIP_WIDTH` px wide, with boxes and zones drawn. Costs CPU (a few hundred ms per clip in a worker thread), memory for the pre-alert frames, and disk (about 0.5–1 MB per clip at the defaults; 670 KB on average for the MONET demo clip); deleted with the session |
| `ALERT_CLIP_PRE_S`, `ALERT_CLIP_POST_S` | float | `2`, `2` | Seconds before and after the alert (0–10) |
| `ALERT_CLIP_FPS`, `ALERT_CLIP_WIDTH` | float, int | `8`, `480` | Clip frame rate and width |
| `CAMERA_HFOV_DEG` | float | `45` | Horizontal field of view of the thermal camera, for alert positions (DJI Zenmuse XT2 13 mm: about 45°; set yours) |
| `DEFAULT_GIMBAL_PITCH_DEG` | float | `-90` | Camera pitch when the flight log has none: `-90` = straight down, `0` = level |
| `TELEMETRY_MAX_GAP_S` | float | `2` | An alert gets a position only if the flight log has a sample within this many seconds of it (a log that stops early gives no position, not a stale one) |
| `SAVE_ALERT_FRAMES` | bool | `true` | Also save each alert's full frame and every box on it (about 150 KB per alert at 800×600; black-hot sessions save it inverted, as the model saw it), for `training-export.zip`; deleted with the session |
| `STREAM_JPEG_QUALITY`, `STREAM_MAX_FPS`, `STREAM_CLIENT_QUEUE` | int, float, int | `80`, `15`, `2` | MJPEG defaults |
| `SSE_HEARTBEAT_S`, `STATS_INTERVAL_S` | float | `15`, `1` | Event stream timing |

Relative paths resolve from the `backend/` folder.

## Code map

```
backend/app/
  main.py              create_app(): app factory, lifespan (load model, open DB, stop sessions on shutdown)
  __main__.py          python -m app: runs uvicorn with HOST/PORT from .env
  config.py            Settings (pydantic-settings), get_settings()
  errors.py            ApiError and the handlers that produce the error body
  security.py          API-key dependencies (header; header or ?api_key= for streams)
  logs.py              logging set-up (plain or JSON), request-ID and access-log middleware
  schemas.py           Pydantic request and response models (the contract above)
  serialize.py         database rows -> API shapes; public_source() masks stream passwords
  geo.py               flight logs (parse_srt, parse_csv), at_time(), pixel_to_ground() for alert positions
  prometheus.py        render(): the /metrics numbers in Prometheus text format
  api/                 routers: system.py, detect.py, videos.py, sessions.py, alerts.py
  inference/
    engine.py          Detector (ONNX Runtime session)
    processing.py      to_bgr8(), letterbox(), preprocess(), postprocess(), draw()
    types.py           Detection
  tracking/
    tracker.py         Tracker (ByteTrack wrapper)
    alerts.py          AlertRule (N-of-M, merging across ID switches), near_group()
    zones.py           ZoneFilter: include/exclude polygons, outlines on the stream
  pipeline/
    sources.py         FrameSource and open_source()
    session.py         Session (reader and inference threads, queues, stats, alerts, clips, reconnect, positions)
    broadcast.py       FrameBroadcaster (MJPEG), EventBus (SSE)
    manager.py         SessionManager
  storage/
    db.py              Database (aiosqlite): schema, sessions, alerts, decisions
    files.py           size-limited uploads, BodyLimit (request-size middleware), image/frame pixel checks, safe_join()
    export.py          write_training_zip(): decided alerts -> YOLO dataset
  metrics.py           counters and latency percentiles
backend/scripts/
  export_model.py      Ultralytics .pt -> ONNX + SHA-256
  benchmark.py         model / pipeline / load benchmarks
  export_openapi.py    writes docs/openapi.json (--check: is it current?)
```

### Main classes and functions

| Name | Signature | Returns | Notes |
|---|---|---|---|
| `create_app` | `create_app(settings: Settings \| None = None, detector=None)` | `FastAPI` | Tests pass their own `Settings` and a fake detector; `None` loads the ONNX model at start-up |
| `get_settings` | `get_settings()` | `Settings` | Cached; reads `.env` |
| `Detector` | `Detector(model_path: Path, classes: list[str], input_size: int, provider: Literal["cpu","cuda","tensorrt"] = "cpu", precision: Literal["fp32","fp16"] = "fp32", trt_cache_dir: Path \| None = None, trt_workspace_mb: int = 1024, trt_lib_dir: Path \| None = None, cpu_threads: int = 0, fallback: bool = False, nms_iou: float = 0.7, max_det: int = 300)`; `Detector.from_settings(settings)` | – | Loads the ONNX session and checks the file's classes and input size; `provider_in_use` and `precision` say what actually loaded; `sha256` of the file |
| `Detector.warmup` | `warmup(runs: int)` | `float` (ms) | Runs dummy frames |
| `Detector.detect` | `detect(frame: np.ndarray, conf: float, classes: set[int] \| None = None)` | `tuple[list[Detection], float]` (boxes, forward ms) | `frame`: `uint8`/`uint16`/float, `H×W` or `H×W×3` BGR; thread-safe (one forward pass at a time). Same as `infer(prepare(frame), conf, classes)` |
| `Detector.prepare`, `Detector.infer` | `prepare(frame)` → `(tensor, LetterboxMeta)`; `infer(prepared, conf, classes=None)` | as `detect` | Split so a session's reader thread pre-processes the next frame while the inference thread runs the model |
| `Detection` | dataclass `(class_id: int, score: float, box: tuple[float, float, float, float])` | – | Pixel `xyxy` in the input frame |
| `letterbox` | `letterbox(img: np.ndarray, size: int)` | `(np.ndarray, LetterboxMeta)` | Resize with aspect kept, pad to square |
| `preprocess` | `preprocess(frame: np.ndarray, size: int)` | `(np.ndarray[1,3,S,S] float32, LetterboxMeta)` | Grey and 16-bit frames converted to 8-bit, 3-channel |
| `postprocess` | `postprocess(out: np.ndarray, meta: LetterboxMeta, conf: float, iou: float = 0.7, max_det: int = 300, classes: set[int] \| None = None)` | `list[Detection]` | Standard head `[1, 4+C, A]` (cx, cy, w, h, class scores; class-aware NMS, as the P2 model) or end-to-end head `[1, N, 6]` (no NMS) |
| `Tracker` | `Tracker(track_high_thresh, track_low_thresh, new_track_thresh, track_buffer, match_thresh, fuse_score)`; `Tracker.from_settings(settings)` / `update(dets: list[Detection], frame_shape: tuple[int, int])` | `list[Track]` | Ultralytics `BYTETracker`; `Track(track_id: int, class_id: int, score: float, box: tuple)` |
| `AlertRule` | `AlertRule(n: int, m: int, threshold: float, classes: set[int], merge_frames: int = 0, merge_dist: float = 0.0)` / `update(tracks: list[Track])` | `list[AlertHit]` | `AlertHit(track: Track, new: bool)`; same output as the research `alerts()`, merging included (`tests/test_tracking.py`) |
| `near_group` | `near_group(groups: dict, present: set, box, f: int, merge_frames: int, merge_dist: float)` | `int \| None` | The alert a newly confirmed track continues: one whose tracks are all gone, seen within `merge_frames`, within `merge_dist` box sizes |
| `ZoneFilter` | `ZoneFilter(zones: list[dict])` / `allows(box, h: int, w: int)`, `draw(img)` | `bool` | Zones in 0–1 coordinates; tested at the box's bottom centre |
| `AlertRule.reconfigure` | `reconfigure(n: int, m: int, threshold: float)` | `None` | Keeps confirmed tracks |
| `open_source` | `open_source(kind: str, target: str \| int \| Path, timeout_s: float, max_pixels: int)` | `FrameSource` | Checks the frame size and reads one frame; `FrameSource.read() -> tuple[np.ndarray, float] \| None` (frame, position s), `.fps`, `.size`, `.live`, `.rewind()`, `.close()` |
| `probe_video` | `probe_video(path: Path, max_pixels: int)` | `dict` | `frames, fps, width, height, duration_s`; 422 if it cannot be decoded, 413 if frames are too big |
| `Session` | `Session(session_id, spec: SessionCreate, source: FrameSource, detector, db: Database, settings: Settings, metrics: Metrics, on_end=None, telemetry: list[dict] \| None = None)` / `await start()`, `await stop(wait_s=10)`, `reconfigure(n, m, threshold)`, `set_zones(zones)`, `stats()`, `to_dict()` | – | Owns the reader and inference threads; `broadcaster` (MJPEG) and `events` (SSE) feed the streaming endpoints |
| `FrameBroadcaster` | `FrameBroadcaster(encode)` / `publish(result)`, `frames(params: dict, max_fps: float)` (async iterator), `close()` | `bytes` (JPEG) | Latest frame wins; one encode per frame and settings, shared by viewers |
| `EventBus` | `EventBus(queue_size)` / `subscribe()`, `publish(event, data)`, `unsubscribe(q)`, `close()` | SSE text | One bounded queue per subscriber |
| `SessionManager` | `SessionManager(settings, detector, db, metrics)` / `await create(spec)`, `get(id)`, `await stop(id)`, `active_count()`, `video_in_use(video_id)`, `await shutdown()` | `Session` | Resolves and opens the source; enforces `MAX_SESSIONS` |
| `Database` | `Database(path)` / `connect()`, `close()`, `add_video`, `get_video`, `list_videos`, `delete_video`, `create_session`, `update_session(id, **fields)`, `get_session`, `list_sessions(status, limit, cursor)`, `insert_alert`, `get_alert`, `list_alerts(session_id, status, limit, cursor)`, `all_alerts(session_id)`, `decide(alert_id, decision, note, operator, reason=None)`, `alert_counts(session_id)`, `delete_session(id)`, `set_telemetry(video_id, path, samples)`, `set_alert_clip(alert_id, path)` (all async) | dicts | WAL mode; `decide` is atomic and raises `AlreadyDecided` → `409`; cursors are opaque strings; new columns are added to old databases at start-up (`MIGRATIONS`) |
| `write_training_zip` | `write_training_zip(rows: list[dict], classes: list[str], out: Path)` | `int` (images) | YOLO dataset of decided alerts; the decided box is ground truth, other boxes need review |
| `parse_srt`, `parse_csv` | `parse_srt(text)`, `parse_csv(text)` | `list[dict]` | Flight-log samples `{t, lat, lon, alt, yaw, pitch}` (yaw/pitch may be `None`) |
| `at_time` | `at_time(samples, times, t: float, max_gap_s: float)` | `dict \| None` | Nearest sample to video time `t`, or `None` if none is within `max_gap_s` |
| `pixel_to_ground` | `pixel_to_ground(px, py, w, h, hfov_deg, lat, lon, alt, yaw_deg, pitch_deg)` | `(lat, lon) \| None` | Flat-ground pinhole projection; `None` at or above the horizon |
| `render` (prometheus) | `render(metrics: Metrics, sessions_active: int, gpu_memory_mb: float \| None)` | `str` | Prometheus text format |
