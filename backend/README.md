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

The image runs as a non-root user in production mode, so it **refuses to start without `API_KEY`** (it listens on the network) and hides `/docs`. The first start downloads the model into the `thermal-weights` volume (SHA-256 checked). Any setting can be passed with `-e`, for example `-e ALERT_CLIPS=true`. The image is CPU only; for a GPU, run the backend directly as above. `-e MODEL_FILES=<name>` downloads another file from `models/manifest.json` instead of the standard model (set `MODEL_PATH` and `MODEL_NAME` to match). The GitHub workflow (`.github/workflows/backend.yml`) builds this image on every push.

## Raspberry Pi and other ARM Linux computers

The backend runs on 64-bit ARM Linux with a smaller model, YOLO26n, set up in [`raspberry-pi.env`](raspberry-pi.env). Use a **Raspberry Pi 5 with a 64-bit OS**, 4 GB of memory or more, and a cooler. A Pi 4 should work, but slower. A 32-bit OS does not work (PyTorch has no build for it).

**What to expect.** About 8 frames per second on a Pi 5. This is an estimate: we have not run it on a real Pi. We slowed a laptop until the model took 120 ms per frame, close to the [123 ms Ultralytics measured](https://docs.ultralytics.com/guides/raspberry-pi/) for YOLO26n with ONNX on a Pi 5 (they report 7.8 frames per second), and ran the whole backend on a 30 s clip ([numbers](../docs/backend_benchmarks.md#raspberry-pi-estimate-22-dec)). The standard model would manage about 2 frames per second, too slow to track people.

**Alerts.** `raspberry-pi.env` has its own alert rule and tracker settings, tuned on labelled video at 7.5 frames per second ([report](../research/reports/alerts_pi_2026-12-22.md)). They alert on 61% of the people, against 26% with the standard settings, with about 6 false alerts a minute. To find 73% of the people with about 16 false alerts a minute, set `ALERT_N=1` and `ALERT_M=1`; do this too if your Pi runs at 5 frames per second or less, where the standard Pi rule finds only 43%. You can also change it in the console while a session runs.

With Docker, from the repository root on the Pi:

```bash
docker build -f backend/Dockerfile -t thermal-backend .
docker run -d --name thermal --restart unless-stopped -p 8000:8000 \
  --env-file backend/raspberry-pi.env -e API_KEY=change-me \
  -v thermal-weights:/app/models/weights -v thermal-data:/app/data thermal-backend
```

Open `http://<the Pi's address>:8000` from any computer on the same network and enter the key under **Connection settings**. For a USB thermal camera add `--device /dev/video0 --group-add video` and use the **Camera** tab. The connection is plain HTTP, so use it on a network you trust.

Without Docker, from this folder:

```bash
sudo apt install -y python3-venv libgl1
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
cp raspberry-pi.env .env
python3 ../models/download.py yolo26n-hitmonet20-date0-s0.onnx
.venv/bin/python -m app
```

This listens on the Pi only. To open it to the network, set `HOST=0.0.0.0` and an `API_KEY` in `.env`.

If a library stops with "unsupported system page size", add `kernel=kernel8.img` to `/boot/firmware/config.txt` and reboot: the Pi 5's standard kernel uses 16 KB memory pages, and this one uses the usual 4 KB.

GitHub Actions runs the tests on ARM Linux on every push, then builds this image there, starts it with `raspberry-pi.env` and detects on one image.

## Continuous integration

`.github/workflows/backend.yml` runs on every push that touches the backend: `ruff`, the fast test suite with coverage (CPU builds of torch and ONNX Runtime; the real-model tests skip without the weights), and the Docker build followed by one detection with the real model. Each job runs on x86-64 and on ARM Linux.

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
raspberry-pi.env  settings for a Raspberry Pi or a computer without a GPU
```
