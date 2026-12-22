# Backend

FastAPI service that runs the thermal detector on a video, tracks people and vehicles, raises person alerts with the N-of-M rule, and records the operator's decisions. It runs the model with ONNX Runtime on **CPU, CUDA or TensorRT** (FP16/FP32), chosen in `.env`.

- API reference (every endpoint, field, type and status code): [docs/backend.md](../docs/backend.md)
- Live API docs while it runs: http://127.0.0.1:8000/docs
- Speeds: [docs/backend_benchmarks.md](../docs/backend_benchmarks.md) · Build plan: [docs/development_plan_for_backend.md](../docs/development_plan_for_backend.md)

## Run it

Python 3.11+. From this folder:

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\pip install -r requirements-dev.txt
```
```powershell
Copy-Item .env.example .env
```
```powershell
python ..\models\download.py
```
```powershell
.venv\Scripts\python -m app
```

Then open http://127.0.0.1:8000 for the operator console. Put demo clips in `../data/videos/` to use them as `file` sources, or upload them on the page.

**GPU.** Install the CUDA 12 build of ONNX Runtime (`onnxruntime-gpu`, in `requirements.txt`) and set `PROVIDER=cuda`. For TensorRT also `pip install tensorrt` (10.x) and set `PROVIDER=tensorrt` and `PRECISION=fp16`. The first TensorRT start builds the engine (1–3 minutes) and caches it in `TRT_CACHE_DIR`. On a machine without a GPU use `PROVIDER=cpu`, or set `PROVIDER_FALLBACK=true` to fall back automatically.

## Run with Docker (CPU)

From the repository root (Docker Desktop running):

```powershell
docker build -f backend/Dockerfile -t thermal-backend .
```
```powershell
docker run -p 8000:8000 -v thermal-weights:/app/models/weights -v thermal-data:/app/data -e API_KEY=change-me thermal-backend
```

The image runs as a non-root user in production mode, so it **refuses to start without `API_KEY`** (it listens on the network) and hides `/docs`. The first start downloads the model into the `thermal-weights` volume (SHA-256 checked). Any setting can be passed with `-e`, for example `-e ALERT_CLIPS=true`. The image is CPU only; for a GPU, run the backend directly as above. The GitHub workflow (`.github/workflows/backend.yml`) builds this image on every push.

## Continuous integration

`.github/workflows/backend.yml` runs on every push that touches the backend: `ruff`, the fast test suite with coverage (CPU builds of torch and ONNX Runtime; the real-model tests skip without the weights), and the Docker build.

## Configuration

Everything is in `.env` (copy of `.env.example`): mode (`APP_ENV`), model and path, provider and precision, thresholds, alert rule, tracker, limits, folders, streaming. Nothing is hard-coded; the server refuses to start on an invalid value and names the variable. `APP_ENV=production` requires `API_KEY` and hides `/docs`.

## Test

```powershell
.venv\Scripts\python -m pytest
```
```powershell
.venv\Scripts\python -m pytest -m "not model" --cov=app
```

The first runs everything (real-model and GPU tests skip themselves if the model file or GPU is missing). The second is the fast suite with a fake detector, plus coverage. Lint: `.venv\Scripts\python -m ruff check app tests scripts`.

## Layout

```
app/            the service (see docs/backend.md, "Code map")
tests/          pytest suite: contract, security, concurrency, robustness, model equivalence, docs sync
scripts/        export_model.py (.pt -> .onnx), benchmark.py (model / pipeline / load)
.env.example    every setting, with comments
```
