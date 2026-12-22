# Development plan: inference backend

Target: done by the night of 10 Dec 2026. Each milestone ends with a check that must pass before the next one starts, and with a commit.

> Status (11 Dec 2026): M0–M9 done. The deploy model's weights are on the `weights-2026-12-10` release and `models/download.py` fetches them with checksum checks.

The backend serves the chosen detector (YOLO26s-P2 + small MONET mix) to an operator. It takes a video, detects and tracks people and vehicles, raises **person alerts** with the N-of-M rule from the research, and records the operator's confirm or dismiss decision. This repo ships the API, its documentation ([backend.md](backend.md)) and, since 22 Dec, the operator console ([frontend.md](frontend.md)); the plan below was written when only a basic test page existed.

## Decisions already made

| Decision | Choice | Why |
|---|---|---|
| Framework | FastAPI + uvicorn, async | Async I/O for streams, OpenAPI docs for the frontend developer |
| Inference runtimes | ONNX Runtime with a provider chosen in `.env`: `cpu`, `cuda` or `tensorrt` (FP16 or FP32) | One code path for every device. TensorRT engines are cached on disk after the first build |
| Model served | YOLO26s-P2 + mix retrained on the official HIT-UAV train split (Kaggle run `thermal-yolo26s-p2-hitmonet20-s0`) | The fold models each miss a set of capture dates |
| Where it runs | The developer's PC (CPU, and RTX 3050 laptop GPU for TensorRT). Training and data stay on Kaggle | Approved 10 Dec |
| Weights | GitHub release + `models/download.py` with SHA-256 check. `models/weights/` is git-ignored | Keeps the repo small |
| Configuration | Everything in `.env`, read by `pydantic-settings`, validated at start-up. `.env.example` is committed, `.env` never is | No hard-coded paths, modes, models or secrets |
| Tracker | Ultralytics `BYTETracker` with the same settings as the research (`bytetrack.yaml`) | Alert numbers then match `research/reports/tracking_2026-12-10.md` |
| Alert rule | The N-of-M rule as a stateful per-frame class. A test checks it gives exactly the same output as `alerts()` in `research/eval/track_alerts.py` | One behaviour for research and serving |
| Storage | SQLite in WAL mode through `aiosqlite`; alert snapshots as JPEG files | One operator, no server to run |
| Push to the browser | Server-sent events for alerts and stats; MJPEG for annotated video | One-way, auto-reconnect, no client library |

## Architecture

```
            ┌──────────── session task (asyncio) ─────────────────────────────────────────┐
source ──►  │ reader thread ──► frame queue (size from .env; drops oldest) ──► inference   │
(file,      │                                                               thread (one) │
 upload,    │      detect (ONNX Runtime: cpu / cuda / tensorrt) ──► ByteTrack ──► N-of-M  │
 RTSP,      └──────────────────────────────────────┬──────────────────────────────────────┘
 webcam)                                           │ results
                       ┌───────────────────────────┼──────────────────────────────┐
                       ▼                           ▼                              ▼
              MJPEG broadcaster          event bus (SSE)                 SQLite + snapshots
              (queue per viewer,         alert.created, alert.decided,   sessions, alerts,
               slow viewers drop)        session.status, session.stats   decisions
```

- Blocking work (decode, inference, JPEG encode) never runs on the event loop.
- One model instance, one inference thread: GPU sessions are not shared across threads.
- Backpressure is explicit: queues are bounded, drops are counted and reported in `session.stats` and `/metrics`.
- An alert row is committed before its event is published.

## Repository layout after the restructure

```
backend/                  FastAPI service (app/, tests/, scripts/, requirements*.txt, .env.example)
frontend/                 operator console (static HTML + JS)
research/                 train/, eval/, export/, kaggle/, reports/ (moved, paths unchanged inside)
notebooks/                every Kaggle notebook that ran: code, metadata, log, result files
models/                   manifest.json, MODEL_CARD.md, download.py; weights/ (git-ignored)
docs/                     PRD, roadmap, experiments, backend.md, this plan
data/                     git-ignored: uploads, demo clips, SQLite database, snapshots
```

## Milestones

| # | Milestone | Done when (check) |
|---|---|---|
| M0 | **Restructure the repo.** Move `train/ eval/ export/ kaggle/ reports/` into `research/`; fix links in README and docs; add `.gitignore` entries for `data/`, `models/weights/`, `.env`, caches | Research self-checks still pass; `make_kernels.py` writes the same metadata as before; no broken relative links (script check) |
| M1 | **Backend skeleton.** App factory, `Settings` from `.env` with validation, structured logging with request IDs, one error format, `/health`, `/ready`, `/model`, CORS, optional API key, `pytest` + `httpx` set-up, virtual env | `pytest` green; app starts with only `.env.example` copied to `.env`; a bad `.env` value fails start-up with a clear message |
| M2 | **Inference engine.** ONNX Runtime session for `cpu`, `cuda`, `tensorrt` (FP16/FP32, engine cache), letterbox pre-processing, post-processing for both head types (NMS-free end-to-end, or class-aware NMS for the P2 model's standard head), warm-up, `scripts/export_model.py` (.pt → .onnx), `POST /detect` for one image | Same boxes as Ultralytics `predict` on test images (max IoU difference small, scores within 1e-3 on CPU); TensorRT and CPU both load on this PC; unit tests green |
| M3 | **Tracking and alerts.** ByteTrack wrapper, `AlertRule` (N-of-M), per-class alert filter | Equivalence test against the research `alerts()` on random tracks passes; tracker test on a synthetic moving box keeps one ID |
| M4 | **Sessions and streaming.** Video upload, session manager (start, stop, change alert rule live, limit from `.env`), reader and inference threads, bounded queues, MJPEG and SSE endpoints, graceful shutdown | End-to-end test with a fake detector: alerts arrive over SSE in order; slow viewer causes counted drops, not a stall; shutdown leaves no running threads |
| M5 | **Storage and operator workflow.** SQLite schema and migrations-at-start, alert snapshots, decisions (409 on a second one), alert list with filters and cursor paging, CSV export, session summary | API tests for every status code (200/201/400/401/404/409/413/415/422); DB survives a restart |
| M6 | **Demo clips and the deploy model.** Kaggle CPU notebook that renders 2–3 short thermal clips (HIT-UAV test, MONET test, one BIRDSAI night clip) to mp4; download the retrained weights, export ONNX, record SHA-256 in `models/manifest.json` | Clips play through a real session on CPU and on TensorRT; alerts appear |
| M7 | **Basic frontend.** One static page: model info, upload clip, start/stop session, live video, alert feed with confirm/dismiss, single-image detect | Manual run through every button; no console errors |
| M8 | **Testing and benchmarks.** Coverage report; `ruff`; load test of `/detect` with concurrent async clients; pipeline benchmark per provider (fps, latency p50/p95/p99, drops, GPU memory); results written to `docs/backend_benchmarks.md` | All tests green, coverage ≥ 85% for `app/`, benchmark table filled for `cpu` and `tensorrt` |
| M9 | **Docs and release.** `backend.md` matches the code (checked against `/openapi.json`), README sections for backend and frontend, `models/MODEL_CARD.md`, GitHub release with the weights (asked before publishing), push | A clean clone + `.env.example` + `download.py` + `uvicorn` runs the demo |

If time runs short, M8's load test and M9's release move to the next day; M0–M7 are the core.

## What the backend is tested on (M8 checklist)

| Area | Tests |
|---|---|
| Correctness | Pre/post-processing vs Ultralytics; alert rule vs research code; tracker ID stability; class mapping |
| API contract | Every endpoint, every documented status code, request validation (422), response schemas match `backend.md` |
| Security | API key on/off; CORS origins; upload size (413) and type (415); file sources limited to allowed folders (no `../`); no secrets in logs |
| Concurrency | Session limit (409); concurrent `/detect`; many SSE/MJPEG viewers; slow viewer does not stall the pipeline |
| Robustness | Corrupt video, source ends, source disappears mid-run, model file missing, TensorRT unavailable (clear error or configured fallback), disk full on snapshot write logged |
| Performance | Inference ms per provider; end-to-end frame latency p50/p95/p99; throughput fps; dropped-frame rate; memory and GPU memory |
| Lifecycle | Start-up validation, warm-up, graceful shutdown, restart with existing database |

## Kept and dropped

| Dropped | Why | Add it when |
|---|---|---|
| Login, users and roles | One operator; an optional API key covers the frontend | The service is reachable beyond one machine |
| Several sessions at once | One drone feed; the limit is a `.env` value (default 1) | A second feed exists |
| Redis, Celery, Kafka, Postgres, Docker, Kubernetes | Nothing needs them at one operator | Many users or a server deployment |
| Serving RF-DETR or switching models at runtime | One deployed model; the model path is still a `.env` value | A licence or accuracy requirement changes |
| Replay of Kaggle-computed detections | The model runs on this PC now | The backend must run without a GPU or fast CPU |
| Training or evaluation endpoints | Those stay on Kaggle | Never |
| Full video recording | Privacy and disk; only alert snapshots are kept | A review requirement |
| Vehicle alerts | The N-of-M rule was only measured on people; vehicles are still drawn and returned | A measured vehicle rule |
| SAHI, INT8, telemetry overlay | Not measured | They prove useful |
| Identity, re-identification, automatic actions | PRD non-goals | Never |

## Risks

- **TensorRT on Windows.** ONNX Runtime's TensorRT provider needs matching TensorRT and CUDA libraries. If it fails on this PC, the fallback is the `cuda` provider, and the reason is written down.
- **Duplicate alerts after an ID switch.** An alert belongs to a track; ByteTrack can switch IDs.
- **4 GB of GPU memory.** TensorRT engine builds can fail at large workspace sizes; the workspace limit is a `.env` value.
- **AGPL-3.0.** Ultralytics' licence covers network use; the repo is already AGPL-3.0.
