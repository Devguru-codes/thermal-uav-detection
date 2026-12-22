# AGENTS.md: guide for AI coding agents

Thermal drone video -> person and vehicle detection -> tracked, operator-confirmed alerts. Two halves:

- `research/`: training and evaluation, run **only on Kaggle** (never train or score datasets locally).
- `backend/`: a FastAPI service that runs the chosen model (ONNX Runtime: CPU, CUDA or TensorRT). It may run locally for development and tests.

Humans start at [README.md](README.md); this file is the short version for agents.

## Commands (run from `backend/`, Python 3.11)

| Task | Command |
|---|---|
| Set up | `python -m venv .venv` then `.venv\Scripts\pip install -r requirements-dev.txt` (Linux/macOS: `.venv/bin/pip`) |
| Model weights | `python ../models/download.py` (SHA-256 checked; weights are never committed) |
| Settings | copy `.env.example` to `.env`; every setting is documented there and in [docs/backend.md](docs/backend.md) |
| Run | `.venv\Scripts\python -m app` -> http://127.0.0.1:8000 (operator console), `/docs` (live API docs) |
| Fast tests | `.venv\Scripts\python -m pytest -m "not model"` (fake detector, about 30 s, no weights or GPU needed) |
| All tests | `.venv\Scripts\python -m pytest` (real-model and GPU tests skip themselves when weights or GPU are missing) |
| Lint | `.venv\Scripts\python -m ruff check .` (ruff is pinned in `requirements-dev.txt`; CI uses the same version) |
| Research self-checks | from the repo root: `python research/eval/score.py --selfcheck` (each research script has one; CI runs all 11) |
| API contract | `.venv\Scripts\python scripts/export_openapi.py` after any API change (rewrites `docs/openapi.json`) |
| Docker (CPU) | from the repo root: `docker build -f backend/Dockerfile -t thermal-backend .` (x86-64 and 64-bit ARM) |
| Raspberry Pi | settings in `backend/raspberry-pi.env`, steps in [backend/README.md](backend/README.md) |

CI (`.github/workflows/backend.yml`) runs lint, the fast tests, the research self-checks, a JavaScript syntax check of the operator console and the Docker build on every push, on x86-64 and ARM Linux. Keep it green. New failure paths get a test: `tests/test_pipeline.py` and `tests/test_api_gaps.py` show the pattern (break one dependency, assert the session or request ends with a reason).

## Where to change what

| To change | Edit | Also update |
|---|---|---|
| An endpoint or its fields | `backend/app/api/*.py`, `backend/app/schemas.py` | `docs/backend.md` (endpoint table and section), `docs/openapi.json` (run the export), a test in `backend/tests/` |
| A setting | `backend/app/config.py` | `backend/.env.example` and the settings table in `docs/backend.md` (a test fails otherwise) |
| Pre/post-processing, the model runtime | `backend/app/inference/` | `tests/test_inference.py` checks boxes against Ultralytics; do not loosen it |
| The alert rule (N-of-M, merging) | `backend/app/tracking/alerts.py` **and** `research/eval/track_alerts.py` | They must stay identical: `tests/test_tracking.py` compares them frame by frame |
| Video pipeline (threads, queues, clips, reconnect) | `backend/app/pipeline/session.py` | `tests/test_sessions.py`, `tests/test_pipeline.py` |
| Storage (SQLite) | `backend/app/storage/db.py` | New columns go in `MIGRATIONS` (applied at start-up to old databases), never only in `SCHEMA` |
| The frontend contract or ideas | `docs/frontend.md` | Frontend feature ideas go there, not in the backend docs |
| The operator console | `frontend/` (plain JS, no build step: `index.html`, `app.js`, `style.css`) | No automated browser tests: run the backend and check the change in a browser. Load nothing from other sites (icons are in `frontend/vendor/`): it must work offline. Move finished ideas in `docs/frontend.md` to "Built" |
| Research runs | `research/train/`, `research/eval/`, generated with `research/kaggle/make_kernels.py` | Results go to `docs/EXPERIMENTS.md`; finished notebooks are archived in `notebooks/` |

## Rules (tests or reviews enforce them)

- **Nothing hard-coded.** Paths, thresholds, limits and modes come from `Settings` (`backend/app/config.py`), read from `.env`.
- **Docs follow code in the same change.** `tests/test_docs.py` fails if an endpoint or setting is undocumented or if `docs/openapi.json` is stale.
- **Errors use one shape:** raise `ApiError(status, code, message)` (`backend/app/errors.py`); never return ad-hoc error JSON.
- **Inputs from users are untrusted:** size limits (`BodyLimit`, `MAX_*`), pixel limits (`MAX_FRAME_PIXELS`), `safe_join` for file paths, API key on every endpoint except `/health`.
- **Never commit** `backend/.env`, `data/`, `models/weights/`, `models/trt_cache/`, or any token. The Kaggle token is never printed.
- **Held-out data stays held out:** BIRDSAI TestReal is scored once, at the end (`FINAL = True` in `research/eval/thermal_eval.py`); decisions use BIRDSAI dev.
- **Honest numbers:** report held-out results next to in-domain ones; a single-seed difference under about 0.05 mAP50 is noise.

## Key documents

| File | What |
|---|---|
| [docs/backend.md](docs/backend.md) | API reference: endpoints, fields, events, errors, settings, code map |
| [docs/openapi.json](docs/openapi.json) | Machine-readable API contract (generated, test-checked) |
| [docs/frontend.md](docs/frontend.md) | How to build the frontend: flows, events, gotchas, minimal client, suggested features |
| [docs/backend_benchmarks.md](docs/backend_benchmarks.md) | Speed per runtime and pipeline, test coverage |
| [models/MODEL_CARD.md](models/MODEL_CARD.md) | The served model: use, results, where it fails |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [docs/ROADMAP.md](docs/ROADMAP.md) | Research log and plan |
