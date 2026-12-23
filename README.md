<div align="center">

# Thermal UAV detection

**Find people and vehicles in thermal drone video, and let a human make the call.**

[![CI](https://github.com/Devguru-codes/thermal-uav-detection/actions/workflows/backend.yml/badge.svg)](https://github.com/Devguru-codes/thermal-uav-detection/actions/workflows/backend.yml) ![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white) ![ONNX Runtime and TensorRT](https://img.shields.io/badge/runtime-ONNX%20%7C%20TensorRT-76b900?logo=nvidia&logoColor=white) ![Models YOLO26 and RF-DETR](https://img.shields.io/badge/models-YOLO26%20%7C%20RF--DETR-555) ![137 tests, 97% coverage](https://img.shields.io/badge/tests-137%20%C2%B7%2097%25%20coverage-2ea44f) [![Licence AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-blue)](LICENSE)

[Quick start](#quick-start) · [Console](#the-operator-console) · [How it works](#how-it-works) · [Results](#results) · [Limitations](#limitations) · [API reference](docs/backend.md) · [Model card](models/MODEL_CARD.md) · [All documents](#documents)

<img src="docs/images/demo.webp" width="100%" alt="Demo: a thermal drone clip is started in the operator console, people and vehicles are tracked live, the operator confirms three person alerts with the C key, then dismisses four elephants as animals at a second site, and the session summary shows the decisions">

<sub>A real session on an RTX 3050 laptop, in real time, on footage the model never trained on (MONET test, then BIRDSAI). It also shows a failure: at the second site elephants are flagged as people, and the operator dismisses them. <a href="docs/images/demo.mp4?raw=true">Download the MP4</a> (28 s, no sound).</sub>

</div>

---

## What this is

A drone with a thermal camera sees people at night, but someone has to watch the screen for hours. Here a small, fast detector marks people and vehicles, a tracker follows them, and an alert is raised only when a person is seen in several frames. An operator then confirms or dismisses each alert with one key. **The system never decides on its own.**

The need comes from Indian defence problem statements (iDEX DISC 14, Army PS 22 and PS 16) for night-time awareness and drone-feed analytics ([PRD](docs/PRD.md)).

| | Part | What you get |
|---|---|---|
| 🔬 | **[Research](research/)** | YOLO26 and RF-DETR trained on public thermal data and tested on capture dates, sites and countries they never saw. Every run is logged: 121 Kaggle notebooks, all on the free tier |
| ⚙️ | **[Backend](backend/)** | A FastAPI service. A video, RTSP stream or camera goes in; tracked alerts, live video, evidence and exports come out |
| 🖥️ | **[Operator console](frontend/)** | A web page served by the backend: live view, alert queue, keyboard decisions, session records |

### At a glance

| Dates never seen | People, same dates | MONET test video | Speed | False alerts per minute |
|:---:|:---:|:---:|:---:|:---:|
| **0.507**&nbsp;±&nbsp;0.014 | **0.80** | **0.772** | **30 fps** | **22.4 → 6.2** |
| mAP50, 3 seeds | Person AP50 | mAP50; other MONET footage was in training | real time on a laptop RTX 3050, no dropped frames in the [benchmark](docs/backend_benchmarks.md) | when an alert needs 5 of 10 frames instead of 1 of 2 |

<sub>mAP50 and AP50 are accuracy scores from 0 to 1. A detection counts as right when it overlaps the true box by at least half.</sub>

> [!WARNING]
> **It does not work everywhere.** At a new site with a different camera (BIRDSAI, African reserves at night) the deployed model scores **0.002** Person AP50 and finds 3% of people. Do not rely on it at a new site without local data and tests. See [Limitations](#limitations).

---

## Quick start

You need Python 3.11 or newer. For real-time video you also need an NVIDIA GPU: on a laptop CPU the model manages about 1 frame per second.

```powershell
git clone https://github.com/Devguru-codes/thermal-uav-detection.git
cd thermal-uav-detection/backend
python -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
Copy-Item .env.example .env
python ..\models\download.py
.venv\Scripts\python -m app
```

Open **http://127.0.0.1:8000**, upload a thermal clip (`mp4`, `avi`, `mkv` or `mov`) and press **Start session**. No clip ships with the repository; [DATA.md](DATA.md) lists the public datasets.

<details>
<summary><b>Use the GPU (CUDA or TensorRT)</b></summary>

Set the runtime in `backend/.env`:

| Runtime | Settings | Also install | Speed on an RTX 3050 laptop |
|---|---|---|---|
| TensorRT | `PROVIDER=tensorrt`, `PRECISION=fp16` | `tensorrt` 10.x | 68 fps |
| CUDA | `PROVIDER=cuda` | – | 37 fps |
| CPU | `PROVIDER=cpu` | – | about 1 fps (measured while the computer was busy) |

The first TensorRT start builds the engine (1–3 minutes) and saves it for later starts. More in [backend/README.md](backend/README.md).

</details>

<details>
<summary><b>Run with Docker (CPU)</b></summary>

From the repository root:

```powershell
docker build -f backend/Dockerfile -t thermal-backend .
```
```powershell
docker run -p 8000:8000 -v thermal-weights:/app/models/weights -v thermal-data:/app/data -e API_KEY=change-me thermal-backend
```

The image refuses to start without `API_KEY`. Enter the same key in the console under **Connection settings** (top right).

</details>

<details>
<summary><b>Run on a Raspberry Pi 5 (64-bit Linux)</b></summary>

```bash
docker build -f backend/Dockerfile -t thermal-backend .
docker run -d --restart unless-stopped -p 8000:8000 --env-file backend/raspberry-pi.env -e API_KEY=change-me \
  -v thermal-weights:/app/models/weights -v thermal-data:/app/data thermal-backend
```

This uses a smaller model (YOLO26n: 0.494 mAP50 on the held-out dates of fold date0, 0.708 on MONET). Expect about 8 frames per second. Its alert settings are tuned for that speed: they alert on 61% of people in the MONET test video, with about 6 false alerts a minute. That speed is estimated on a slowed-down laptop, not measured on a real Pi. Camera setup, installing without Docker and the details: [backend/README.md](backend/README.md#raspberry-pi-and-other-arm-linux-computers).

</details>

<details>
<summary><b>Use the API from code</b></summary>

```bash
# 1. One image: boxes, classes and scores
curl -F "file=@frame.png" http://127.0.0.1:8000/api/v1/detect

# 2. A video: upload it, then start a session with the video_id you get back
curl -F "file=@clip.mp4" http://127.0.0.1:8000/api/v1/videos
curl -H "Content-Type: application/json" -d '{"source": {"type": "video", "video_id": "vid_..."}}' http://127.0.0.1:8000/api/v1/sessions

# 3. Follow it: live events, then the alerts as CSV
curl -N http://127.0.0.1:8000/api/v1/sessions/ses_.../events
curl http://127.0.0.1:8000/api/v1/sessions/ses_.../alerts.csv
```

Every endpoint, field and event is in [docs/backend.md](docs/backend.md). [docs/openapi.json](docs/openapi.json) works with code generators, and live docs are at `/docs` while the server runs.

</details>

---

## The operator console

Built by [Mriganka69](https://github.com/Mriganka69) and served by the backend at `/`. It is plain JavaScript with no build step, and it works without internet.

![Ops view: mission setup, live annotated video, and the alert queue with confirm and dismiss buttons](docs/images/operator_page.jpg)

<sub>**Ops.** Yellow = person, blue = vehicle, red = a person track that raised an alert. The tested limits stay on screen all the time.</sub>

| Image | System | Brief |
|:---:|:---:|:---:|
| ![Image view: people and a car boxed in one uploaded thermal frame](docs/images/console_image.jpg) | ![System view: model details and live server metrics](docs/images/console_system.jpg) | ![Brief view: a one-page summary with the main results](docs/images/console_brief.jpg) |
| Check a single frame | Model, metrics, session history | What the model can and cannot do |

| Key | Action |
|:---:|---|
| <kbd>J</kbd> <kbd>K</kbd> | Move through the alert queue |
| <kbd>C</kbd> | Confirm: it is a person |
| <kbd>1</kbd> <kbd>2</kbd> <kbd>3</kbd> <kbd>4</kbd> | Dismiss as background, animal, vehicle, other |

A session's decisions can be exported as a YOLO dataset, so mistakes at a new site become training data for that site. To extend the console or build another client, read [docs/frontend.md](docs/frontend.md).

---

## How it works

```mermaid
flowchart LR
    S[Video, RTSP stream<br/>or camera] --> R[Reader thread<br/>decode + pre-process]
    R --> I[Inference thread<br/>ONNX Runtime: CPU / CUDA / TensorRT<br/>ByteTrack, zones, N-of-M alert rule]
    I --> L[Event loop<br/>save alert, snapshot, clip, position]
    L --> DB[(SQLite +<br/>snapshots)]
    L --> M[MJPEG stream]
    L --> E[Server-sent events]
    M --> UI[Operator frontend]
    E --> UI
    UI -->|confirm / dismiss + reason| L
    DB --> X[CSV, summary,<br/>training export]
```

1. **Read.** One thread decodes the video and prepares the frames. When live video comes in faster than it can be processed, the oldest waiting frame is dropped so the picture stays current.
2. **Detect.** YOLO26s-P2 finds people and vehicles. Its extra high-resolution (P2) layer is there for people only a few pixels tall.
3. **Track.** ByteTrack links detections across frames, so one person is one track.
4. **Alert.** A person track raises an alert when it scores 0.40 or more in 5 of its last 10 frames. If the tracker loses and re-finds someone, the alerts are merged.
5. **Decide.** Each alert is saved with a snapshot, plus a short clip and a map position when those are set up. The operator confirms or dismisses it.

![Live view from the backend: tracked people and cars with alert boxes, on a MONET test sequence](docs/images/live_view.jpg)

<sub>Frames from the backend's live stream on MONET test sequences, which were not used in training. Right: zoomed crops.</sub>

<details>
<summary><b>Backend features and engineering details</b></summary>

| | |
|---|---|
| Runtimes | ONNX Runtime on `cpu`, `cuda` or `tensorrt` (FP16/FP32), set in `.env`; optional fallback chain |
| Speed (RTX 3050 laptop, TensorRT FP16) | 8.4 ms forward pass; 30 fps real time with no dropped frames and 32 ms p95 latency; ~100 req/s on `/detect` ([benchmarks](docs/backend_benchmarks.md)) |
| Operator features | One alert per person across tracker ID switches (−37% alert events on MONET, nobody's alert lost); alert zones; dismiss reasons and a YOLO training export for retraining at a new site; alert positions from DJI .srt or CSV flight logs; evidence clips; white-hot/black-hot setting; stream auto-reconnect |
| Configuration | Everything in `.env` (model, paths, provider, thresholds, alert rule, limits, auth, CORS); validated at start-up |
| Deploy | CPU Docker image (`backend/Dockerfile`, non-root, requires `API_KEY`); GitHub Actions runs lint, tests and the image build; Prometheus metrics at `/api/v1/metrics/prometheus` |
| Limits | Upload sizes enforced while the body arrives; images, videos and stream frames capped at `MAX_FRAME_PIXELS`; stream passwords never stored or returned; a lost stream is retried, then fails its session with a reason |
| Tests | 137 tests, 97% line and branch coverage: API contract and status codes, security, backpressure, robustness, same boxes as Ultralytics, same alerts as the research code, docs and OpenAPI in sync |
| Contract | [docs/backend.md](docs/backend.md) (every endpoint, field, event and setting) and [docs/openapi.json](docs/openapi.json) (generated, test-checked); live at `/docs` |

</details>

---

## Results

- **The usual benchmark is too kind.** Every model scores 0.88–0.89 mAP50 on HIT-UAV's official test split, because its test frames sit next to training frames from the same flights. On capture dates it never saw, YOLO26s drops to **about 0.50**.
- **People hold up, rare classes do not.** On unseen dates Person stays around 0.73–0.81 and Car around 0.83–0.85. Bicycle and OtherVehicle collapse.
- **We do not deploy the most accurate model.** RF-DETR-S is better on unseen dates (0.628), but roughly 9 times slower, and it calls animals people 3.5 times as often.
- **Tracking cuts false alerts.** Asking for 5 of 10 frames instead of 1 of 2 takes them from 22.4 to 6.2 a minute, and 81 of 100 people still raise an alert.
- **No model transfers to BIRDSAI.** The best one finds about 1 person in 6.

<details>
<summary><b>All nine findings, with numbers and sources</b></summary>

1. **HIT-UAV's official split hides the real accuracy.** Every model scores 0.88–0.89 mAP50 on it, because test frames neighbour training frames from the same flights. When whole capture dates are held out, YOLO26s drops to **about 0.50**.
2. **Seed noise is large on held-out dates.** Two seeds of the same model differ by up to 0.06 mAP50 on one fold, mostly on Bicycle, which has only 137 test boxes on that fold. Single-seed gains below about 0.05 are not trusted.
3. **People hold up better than rare classes.** On held-out dates, Person AP50 stays around 0.73–0.81 and Car around 0.83–0.85. Bicycle and OtherVehicle collapse.
4. **Higher resolution and a P2 head help find people, not overall mAP.** Person recall at 0.1 false alarms per image rises from 0.48 to 0.53–0.58 (date0).
5. **A small dose of MONET helps people and transfers to MONET, but no recipe beats the plain baseline on overall held-out mAP.** With a P2 head the first seed scored 0.523; over three seeds it is 0.507 ± 0.014 vs 0.500, inside seed noise (`research/reports/scores_2026-12-10_p2seeds.json`). Adding every 20th MONET training frame raises MONET Person AP50 from about 0.3 to 0.6–0.7, and HIT-UAV Person AP50 on 2 of 3 folds. A 1:1 mix hurts HIT-UAV cars.
6. **Nothing transfers to BIRDSAI yet, and animals are half the reason.** Every model scores 0.03 or less Person AP50 on BIRDSAI (night, African reserves, a different camera). In BIRDSAI dev, people and animals never share a frame, and the models call elephants and other animals Person: RF-DETR-M makes 3.7 such false alarms per animal frame. Scored on animal-free frames only, RF-DETR-S rises from 0.025 to 0.155 and RF-DETR-M from 0.004 to 0.062. Even then the scores are poor, so animals are not the only problem (`research/reports/scores_2026-12-02_birdsai_animals.json`). The one-time TestReal score (12 Dec) confirms it: the deployed model scores 0.002 Person AP50 and the best model, RF-DETR-S, 0.052. In TestReal people and animals do share frames, and hiding the animals changes almost nothing, so there animals are not the main cause. Person AP at a loose 0.25 overlap is 0.16–0.46, so many boxes land near people without matching the labelled box. A study on BIRDSAI dev (22 Dec) found two more causes: people there have half the contrast of the training data, and the labels are drawn looser. Matching the contrast cuts people with no box nearby from 79% to 55% (YOLO26s-P2), but Person AP50 stays under 0.18 for every changed input tried, and training on low-contrast images did not help (0.024 against 0.013–0.022 for three seeds without them) ([report](research/reports/birdsai_study_2026-12-22.md)).
7. **RF-DETR generalises better than YOLO.** RF-DETR-S scores about 3x YOLO26s on MONET test when neither trained on MONET (0.389 vs 0.230 Person AP50).
8. **On held-out dates RF-DETR-S is the most accurate model by far, but it is slow and calls animals Person.** With the same MONET mix it scores 0.628 mAP50 against 0.507 for YOLO26s-P2, takes 47 ms per frame on a T4 against about 5 ms, and raises 216 person-on-animal false alarms per 100 BIRDSAI animal frames against 61. For real-time decision support we deploy YOLO26s-P2 and keep RF-DETR-S as the accuracy ceiling.
9. **Confirming tracks over several frames cuts false alerts.** On MONET test video, alerting when a track scores ≥ 0.40 in 5 of its last 10 frames gives 6.2 false alerts per minute against 22.4 for 1 of 2, and still alerts on 81 of 100 people (`research/reports/tracking_2026-12-10.md`).

</details>

### Models tested and the one we chose

![Three candidate models: held-out accuracy, latency and false alarms on animals](docs/images/model_comparison.png)

Every model below trained on HIT-UAV plus every 20th MONET frame and was scored by the same scorer on the three held-out date folds (means over date0–2). Latency is end-to-end on a T4, batch 1, 640 px (`research/reports/export_latency_2026-12-10.md`).

| Model | Licence | Seeds | HIT mAP50 | HIT mAP50-95 | HIT Person AP50 | MONET mAP50 | Person false alarms on BIRDSAI animals /100 frames | T4 latency | Weights |
|---|---|---|---|---|---|---|---|---|---|
| YOLO26s, plain (HIT only, baseline) | AGPL-3.0 | 2 | 0.500 | – | 0.781 | – | – | 5.1 ms TensorRT FP16 | 19 MB |
| YOLO26n | AGPL-3.0 | 1 | 0.495 | 0.269 | 0.796 | 0.717 | **39** | **4.3 ms** TensorRT FP16 | 5 MB |
| **YOLO26s-P2 (chosen)** | AGPL-3.0 | **3** | 0.507 ± 0.014 | 0.279 | 0.800 | **0.772** | 61 | about 5 ms TensorRT FP16* | 20 MB (39 MB ONNX) |
| RF-DETR-S | Apache-2.0 | 1 | **0.628** | **0.362** | **0.869** | 0.731 | 216 | 47 ms PyTorch, 40 ms ONNX GPU† | 123 MB |

\* Measured for plain YOLO26s; the P2 model was not in the T4 export run. On the backend's RTX 3050 laptop GPU it takes 8.4 ms per forward pass and 14.2 ms end-to-end with TensorRT FP16 ([benchmarks](docs/backend_benchmarks.md)). † Forward pass only; RF-DETR has no TensorRT step in our export script.

Also tested on the official split only: YOLO26s on full HIT + MONET and RF-DETR-M at 960 px (0.879 mAP50; about 12 GPU-hours for three seeds, so it was not taken to the date folds). Probes that did not help (vertical flips, greyed-out DontCare regions, a 1:1 MONET mix, animal hard negatives) are in the tables below and in the [roadmap](docs/ROADMAP.md).

**We chose YOLO26s-P2 + small MONET mix** as the deployed model, because the system is real-time decision support on a drone feed:

1. **Speed.** About 5 ms per frame with TensorRT on a T4, roughly 9x faster than RF-DETR-S. That leaves room for tracking on the same GPU and for slower edge hardware.
2. **Fewer false alarms for the operator.** It calls BIRDSAI animals "Person" 61 times per 100 frames, against 216 for RF-DETR-S.
3. **Best on new scenery.** It scores highest on MONET test (0.772 mAP50), the only held-out site where any model works.
4. **Stable.** Three seeds agree within 0.014 mAP50.

The cost is accuracy on HIT-UAV's held-out dates: RF-DETR-S is 0.12 mAP50 higher (and 0.07 higher in Person AP50), well beyond seed noise. **RF-DETR-S is our accuracy ceiling**, and it is the model to use where its Apache-2.0 licence matters or latency does not. **YOLO26n** is the edge option: within 0.01 of the P2 model on HIT, with the fewest false alarms, but lower on MONET.

### All results tables

<details>
<summary><b>Official HIT-UAV test split (same flights as training, seed 0)</b></summary>

| Model | Train data | Size | mAP50 | mAP50-95 | Person AP50 | Car | Bicycle | OtherVehicle |
|---|---|---|---|---|---|---|---|---|
| YOLO26n | HIT | 640 | 0.880 | 0.582 | 0.916 | 0.964 | 0.913 | 0.726 |
| YOLO26s | HIT | 640 | 0.881 | 0.593 | 0.932 | 0.953 | 0.918 | 0.719 |
| YOLO26s | HIT + MONET | 640 | 0.880 | 0.593 | 0.925 | 0.971 | 0.920 | 0.706 |
| RF-DETR-S | HIT | 640 | **0.887** | 0.594 | – | – | – | – |
| RF-DETR-M | HIT + MONET | 960 | 0.879 | **0.599** | – | – | – | – |
| YOLO26s-P2 (deployed) | HIT + every 20th MONET frame | 640 | 0.877 | 0.576 | 0.925 | **0.978** | 0.921 | 0.685 |

The HIT-UAV paper reports 0.8475 for YOLOv4 on this split. RF-DETR's per-class scores are AP50-95, so they are in [EXPERIMENTS.md](docs/EXPERIMENTS.md). YOLO26s inference is 10.3 ms per image on a T4.

</details>

<details>
<summary><b>Held-out capture dates (honest numbers, our scorer, mAP50)</b></summary>

Each fold holds out a set of capture dates. Rows say how many seeds they average; the rest are one seed.

| Recipe (YOLO26s, 640 px) | date0 | date1 | date2 | Mean | Verdict |
|---|---|---|---|---|---|
| Plain (2-seed mean) | 0.507 | 0.469 | 0.525 | **0.500** | Baseline |
| + vertical flips | 0.515 | 0.413 | 0.490 | 0.473 | Hurts, dropped |
| + DontCare regions greyed out | 0.480 | 0.444 | 0.524 | 0.483 | No gain, dropped |
| + every 20th MONET frame (2-seed mean) | 0.526 | 0.478 | 0.499 | 0.501 | Flat overall; Person AP50 0.846/0.809/0.718 vs 0.807/0.801/0.735 |
| P2 head + every 20th MONET frame (3-seed mean) | 0.520 | 0.483 | 0.519 | 0.507 | Flat overall (seed means 0.523/0.500/0.499); Person AP50 0.854/0.815/0.731; MONET mAP50 0.772. The deployed model |

</details>

<details>
<summary><b>Fold date0: resolution and data mix</b></summary>

| Run | mAP50 | Person AP50 | Person recall at 0.1 false alarms per image | MONET Person AP50 |
|---|---|---|---|---|
| YOLO26s, 640 | 0.506 | 0.809 | 0.48 | 0.35 |
| YOLO26s, 960 | 0.504 | 0.816 | 0.54 | 0.43 |
| YOLO26s, 1280 | 0.511 | 0.857 | 0.53 | 0.38 |
| YOLO26s-P2, 640 | 0.505 | 0.849 | **0.58** | 0.25 |
| YOLO26s, 960, + every 20th MONET frame | **0.528** | **0.865** | 0.54 | 0.73 |
| YOLO26s, 960, + 1:1 MONET | 0.500 | 0.833 | 0.53 | **0.86** |

</details>

<details>
<summary><b>New sites: Person AP50 on MONET and BIRDSAI</b></summary>

| Model (trained on) | MONET test | BIRDSAI dev (never trained on) |
|---|---|---|
| YOLO26n (HIT) | 0.198 | 0.005 |
| YOLO26s (HIT) | 0.230 | 0.002 |
| RF-DETR-S (HIT) | **0.389** | 0.025 |
| YOLO26s date folds (HIT) | 0.28–0.38 | ≤ 0.011 |
| YOLO26s date folds (HIT + every 20th MONET frame) | 0.60–0.71* | ≤ 0.013 |
| YOLO26s (HIT + MONET) | 0.772* | 0.001 |
| RF-DETR-M, 960 (HIT + MONET) | 0.837* | 0.004 |

\* MONET was in the training data, so MONET test is in-domain for these rows.

</details>

<details>
<summary><b>BIRDSAI TestReal: the final score (12 Dec, scored once)</b></summary>

BIRDSAI's test split (2,140 frames, 2,158 people, 1,184 frames with animals) was never used for any decision. It was scored once, after the pick, for the deployed model and the three date0 pick candidates (`research/reports/scores_2026-12-12_final.json`). 95% intervals are bootstrapped over the 16 test sequences.

| Model | Person AP50 [95% CI] | Person AP25 | Person recall at threshold | False alarms /100 frames | Person on animal /100 animal frames | Person AP50, animals hidden |
|---|---|---|---|---|---|---|
| **YOLO26s-P2 + mix (deployed, all dates)** | 0.002 [0.000–0.004] | 0.163 | 0.034 | 166 | 143 | 0.003 |
| YOLO26s-P2 + mix, date0 | 0.020 [0.000–0.040] | 0.236 | 0.095 | 89 | 80 | 0.025 |
| YOLO26n + mix, date0 | 0.013 [0.000–0.025] | 0.247 | 0.061 | 91 | 48 | 0.018 |
| RF-DETR-S + mix, date0 | **0.052** [0.001–0.082] | **0.461** | **0.173** | 89 | 82 | 0.062 |

No model works at this site: the best finds about 1 person in 6 at its threshold. The gap between AP25 and AP50 says the boxes are often near a person but too loose or offset to count, which points at box size and label style, not only at what the model sees.

Inverting image polarity drops every model to zero, so the models rely on white-hot imagery. Contrast stretch and CLAHE change little. [EXPERIMENTS.md](docs/EXPERIMENTS.md) has the full log, including frozen-threshold recall, false alarms and confidence intervals.

</details>

---

## Limitations

- HIT-UAV scenes are urban and short-range (60–130 m). Results will not carry over to mountain, desert or forest backgrounds without new data, and no public Indian thermal dataset exists.
- Each date fold has only three test capture dates, so confidence intervals are wide and seed noise is large.
- OtherVehicle has 102 training boxes, so its AP is close to zero on held-out dates.
- MONET has a single vehicle class, mapped to Car.
- No model works on BIRDSAI: on its one-time test score the deployed model reaches 0.002 Person AP50 and finds 3% of people. Field use at a new site is not supported by these results.
- No edge board was measured. The Raspberry Pi 5 speed is an estimate from a slowed-down laptop, and any Jetson or Hailo figure is cited from published sources.

**Where it fails, in one picture.** At a new site at night (BIRDSAI), warm animals are called Person: 947 of 1,176 Person false alarms sat on animals. Red = the model's Person box at its operating threshold. More sheets (missed people by size and day/night, bicycles, vehicles) are in the [error gallery](research/reports/error_gallery/error_gallery.md).

![BIRDSAI dev: Person false alarms on animals](research/reports/error_gallery/birdsai_person_on_animal.png)

---

## Datasets

| Dataset | What it is | Our use | Links | Licence |
|---|---|---|---|---|
| **HIT-UAV** | 2,898 thermal drone images, 640x512; Person, Car, Bicycle, OtherVehicle; altitude 60–130 m, day and night | Core training and evaluation (official split and date-disjoint folds) | [GitHub](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) · [paper (Scientific Data 2023)](https://doi.org/10.1038/s41597-023-02066-6) · [arXiv](https://arxiv.org/abs/2204.03245) | CC BY 4.0 |
| **MONET** | About 53k thermal drone frames, rural roads and runways, 20–130 m | Extra training data (every 10th frame; a 1-in-20 subset for mix probes); its test split measures new scenery | [GitHub](https://github.com/fabiopoiesi/monet_dataset) · [paper (CVPRW 2023)](https://arxiv.org/abs/2304.05417) | CC BY 4.0 |
| **BIRDSAI** | Night thermal drone video of people and wildlife in African reserves | Held out: never trained on. TrainReal is the dev set; TestReal is scored once at the end | [LILA: Conservation Drones](https://lila.science/datasets/conservationdrones) · [project page](https://sites.google.com/view/elizabethbondi/dataset) | CDLA-Permissive-1.0 |

[DATA.md](DATA.md) gives the pinned commit, counts per split and class, how labels are mapped, and which Kaggle copies were checked and rejected.

Considered for later phases (not used yet): [VisDrone](https://github.com/VisDrone/VisDrone-Dataset), [DroneVehicle](https://github.com/VisDrone/DroneVehicle), [LLVIP](https://bupt-ai-cz.github.io/LLVIP), [Teledyne FLIR ADAS](https://oem.flir.com/solutions/automotive/adas-dataset-form/), [KAIST Multispectral](https://github.com/SoonminHwang/rgbt-ped-detection) and [M3FD](https://arxiv.org/abs/2203.16220).

---

## Method

```mermaid
flowchart LR
    A[HIT-UAV<br/>pinned commit] --> P[research/train/hituav_train.py<br/>layout, folds, MONET mix]
    M[MONET<br/>Kaggle CPU build] --> P
    P --> T[Kaggle GPU notebook<br/>YOLO26 or RF-DETR]
    T --> W[best weights +<br/>test metrics]
    W --> E[research/eval/thermal_eval.py<br/>dumps on MONET test<br/>and BIRDSAI dev]
    B[BIRDSAI<br/>held out] --> E
    W --> S[research/eval/score.py<br/>one scorer for all models]
    E --> S
    S --> R[research/reports/scores_*.json]
```

- **Splits.** The official HIT-UAV split, plus three **date-disjoint folds** (date0–2). Each holds out a whole set of capture dates, so no flight appears in both train and test.
- **Models.** Ultralytics YOLO26 (n, s, s-P2) and RF-DETR (S, M), trained on 2x T4 under one protocol. RF-DETR is Apache-2.0, so it is the handover-safe option.
- **Data mix.** `data=hitmonet` adds MONET train and val (every 10th frame). `hitmonet<N>` adds every N-th MONET training frame and no MONET val.
- **Options.** `+ignore` greys out the 148 DontCare boxes, read from the COCO files. `+flipud` turns on vertical flips. `+animalneg` adds BIRDSAI animal frames as hard negatives, from half the animal-only TrainReal sequences. Those runs are compared on `birdsai_devB`, the dev set without those sequences, which the scorer reports for every model. `+lowcon` adds a low-contrast copy of every training image and halves the epochs, so the number of training steps stays the same.
- **Scoring.** One scorer for every model family:
  - AP25/AP50/AP50-95, per class, plus a merged vehicle view;
  - a threshold frozen on validation (precision ≥ 0.9);
  - recall by person size, altitude and day/night;
  - recall at 0.1 and 1 false alarms per image;
  - Person false alarms on animals;
  - date-cluster bootstrap CIs.
- **Compute.** `research/kaggle/queue_runner.py` pushes notebooks from `research/kaggle/queue.txt` as GPU and CPU slots free up, with `after=` dependencies. Evaluation and scoring run in CPU sessions, which cost no GPU quota.

<details>
<summary><b>Evaluation protocol: splits, seeds, pinned versions</b></summary>

- **Splits:** the official split for comparison with the paper; date-disjoint folds for every decision.
- **Classes:** Person, Car, Bicycle, OtherVehicle. DontCare is left out unless `+ignore` is set.
- **Training:**
  - YOLO: up to 150 epochs, patience 50.
  - RF-DETR: up to 100 epochs, patience 15.
  - Runs that add MONET are capped at two-thirds of those epochs.
  - Test metrics come from the best validation checkpoint.
- **Seeds:** at least two per compared recipe, and three for headline results.
- **Held-out data:** BIRDSAI is never trained on. TestReal is scored once, at the end (`FINAL = True`); all decisions use BIRDSAI dev (TrainReal).
- **Pinned versions:** HIT-UAV commit `c5ce70a`, `ultralytics==8.4.221`, `rfdetr[train]==1.12.1`. Exceptions are recorded in each run's results file.

</details>

<details>
<summary><b>Reproduce the training on Kaggle</b></summary>

Requirements: Python 3.11, the [Kaggle CLI](https://github.com/Kaggle/kaggle-api), and a Kaggle account with phone verification (needed for GPU). Point `KAGGLE_API_TOKEN` at your own token file and never commit it.

1. Change `USER` in `research/kaggle/make_kernels.py` to your Kaggle username (the queue runner reads it from there). The `kaggle` command must be on your PATH.
2. Build MONET and BIRDSAI once (CPU notebook):
   ```powershell
   kaggle kernels push -p research/kaggle/thermal-extra-data
   ```
3. Generate and push training runs. The spec is `model:seed[:data[:split[:imgsz[:epochs]]]][+opt]`:
   ```powershell
   python research/kaggle/make_kernels.py yolo26s:0 yolo26s:0:hit:date1 rfdetr-m:0:hitmonet:official:960
   ```
   ```powershell
   kaggle kernels push -p research/kaggle/hituav-yolo26s-s0
   ```
4. Cross-domain dumps and scoring (CPU):
   ```powershell
   python research/kaggle/make_kernels.py eval:hituav-yolo26s-s0 score:hituav-yolo26s-s0,eval-hituav-yolo26s-s0
   ```
5. Or list everything in `research/kaggle/queue.txt` and let the runner push it as slots free up:
   ```powershell
   python research/kaggle/queue_runner.py 48
   ```

Offline self-checks (a few seconds each; they also run at the start of every Kaggle notebook):

```powershell
python research/train/hituav_train.py --selfcheck
```
```powershell
python research/kaggle/thermal-extra-data/prep_extra_data.py --selfcheck
```
```powershell
python research/eval/thermal_eval.py --selfcheck
```

Each training run writes `runs/<model>_s<seed>_test_metrics.json` to its notebook's output.

</details>

---

## Repository layout

| Folder | What is inside |
|---|---|
| [`backend/`](backend/) | The API service, its tests and the Dockerfile |
| [`frontend/`](frontend/) | The operator console |
| [`research/`](research/) | Training, evaluation, export, and the reports behind the numbers above |
| [`notebooks/`](notebooks/) | The 121 Kaggle notebooks that ran, with logs and results |
| [`models/`](models/) | Model card, manifest and download script (the weights are on [Releases](https://github.com/Devguru-codes/thermal-uav-detection/releases)) |
| [`docs/`](docs/) | API reference, frontend guide, experiment log, roadmap |

<details>
<summary><b>Full layout, file by file</b></summary>

```
backend/                              FastAPI inference service: API, inference (ONNX Runtime: CPU / CUDA / TensorRT), tracking, alerts, storage
  Dockerfile                          CPU image (non-root, production mode)
  scripts/                            export_model.py (.pt -> .onnx), export_openapi.py, benchmark.py
frontend/                             operator console served by the backend (plain JS, no build step)
research/                             everything that produced the results above
  train/hituav_train.py               one training script for YOLO and RF-DETR (pinned data and libraries, self-check)
  eval/thermal_eval.py                cross-domain prediction dumps (MONET test, BIRDSAI dev; TestReal only when FINAL=True)
  eval/score.py                       the shared scorer
  eval/track_alerts.py                ByteTrack + N-of-M alert analysis; renders the demo clips (MODE = "clips")
  eval/error_gallery.py               image sheets of misses and false alarms
  eval/analyze_hituav.py              HIT-UAV statistics, figures and date folds
  eval/domain_stats.py                MONET and BIRDSAI statistics
  eval/birdsai_study.py               why people are missed on BIRDSAI dev (labels, contrast, boxes, changed inputs)
  export/export_latency.py            ONNX / TensorRT export and T4 latency
  kaggle/make_kernels.py              writes one Kaggle notebook folder per run, eval or scorer
  kaggle/queue_runner.py              keeps both GPUs busy from kaggle/queue.txt
  kaggle/queue.txt                    the run queue, with a note on why each batch was queued
  kaggle/thermal-extra-data/          Kaggle CPU notebook that builds MONET and BIRDSAI
  reports/                            data analysis, reviews, scorer outputs (scores_*.json), latency, tracking
notebooks/                            every Kaggle notebook that ran: the code, metadata, log and result files
models/                               model manifest (SHA-256, metrics), model card, download script; weights/ is git-ignored
docs/                                 PRD, roadmap, experiment log, backend reference, OpenAPI spec, frontend guide, plans
  images/                             pictures used in this README
.github/workflows/backend.yml         CI: lint, tests, Docker build
AGENTS.md, CLAUDE.md                  guide for AI coding agents (commands, where to change what, rules)
DATA.md                               dataset sources, pinned versions, counts, licences
```

Generated notebook folders (`research/kaggle/*-s<seed>/`, `research/kaggle/eval-*/`, `research/kaggle/thermal-score*/`) are git-ignored. Recreate them with `make_kernels.py`.

</details>

---

## Documents

**New here?** The [model card](models/MODEL_CARD.md) says what the model can do, [backend/README.md](backend/README.md) how to run it, and the [experiment log](docs/EXPERIMENTS.md) how we got there. **AI coding agents** start at [AGENTS.md](AGENTS.md).

<details>
<summary><b>All documents</b></summary>

| Document | What it covers |
|---|---|
| [docs/PRD.md](docs/PRD.md) | Problem, users, goals, requirements, success metrics, risks |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Phases, what is done, running and next |
| [docs/backend.md](docs/backend.md) | Backend API reference: every endpoint, field, type, status code and setting |
| [docs/frontend.md](docs/frontend.md) | How to build the operator frontend: flows, events, gotchas, a minimal client, suggested features |
| [docs/openapi.json](docs/openapi.json) | Machine-readable API contract for code generation (kept in sync by a test) |
| [AGENTS.md](AGENTS.md) | For AI coding agents: commands, where to change what, the rules tests enforce |
| [docs/development_plan_for_backend.md](docs/development_plan_for_backend.md) | Backend milestones, tests and what was dropped and why |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Run-by-run log with every number |
| [docs/project_plan.md](docs/project_plan.md) | The original two-project plan (thermal detection and counter-drone) with sources |
| [models/README.md](models/README.md) | Trained weights (named by notebook id), the serving model, `download.py` |
| [models/MODEL_CARD.md](models/MODEL_CARD.md) | The served model: intended use, data, results, where it fails |
| [docs/backend_benchmarks.md](docs/backend_benchmarks.md) | Backend speed per runtime, pipeline and load results, test coverage |
| [notebooks/README.md](notebooks/README.md) | Index of the 121 Kaggle notebooks that ran, with code and logs |
| [DATA.md](DATA.md) | Dataset sources, versions, counts, licences |
| [research/reports/error_gallery/error_gallery.md](research/reports/error_gallery/error_gallery.md) | Where the P2+mix model fails: missed people by size and day/night, bicycles, vehicles, false alarms, BIRDSAI animals, MONET (image sheets plus counts) |
| [research/reports/data_analysis.md](research/reports/data_analysis.md) | HIT-UAV statistics and the split-leakage finding |
| [research/reports/next_steps_review.md](research/reports/next_steps_review.md) | Review of the experiment plan |
| [research/reports/replication_review.md](research/reports/replication_review.md) | Notes on replicating published HIT-UAV training settings |

</details>

---

## Status

Done as of 23 Dec 2026: the research, the model choice, the backend, the console, the one-time BIRDSAI TestReal score, the study of why people are missed there, and the demo video. Open questions, such as how to make a model work at a new site like BIRDSAI, are in the [roadmap](docs/ROADMAP.md).

---

## Licences and credits

- **Operator console:** designed and built by [Mriganka69](https://github.com/Mriganka69) ([PR 1](https://github.com/Devguru-codes/thermal-uav-detection/pull/1)). Icons by [Phosphor](https://phosphoricons.com) (MIT).
- **Demo footage:** MONET and BIRDSAI, under the dataset licences below.
- **Datasets:** HIT-UAV (CC BY 4.0, Suo et al. 2023), MONET (CC BY 4.0, Riz et al. 2023), BIRDSAI (CDLA-Permissive-1.0, Bondi et al. 2020). Please cite the original papers if you use them.
- **Models:** [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/) is AGPL-3.0 (or a commercial licence). [RF-DETR](https://github.com/roboflow/rf-detr) is Apache-2.0.
- **This repository:** code and documents are released under [AGPL-3.0](LICENSE), matching Ultralytics. The datasets keep their own licences above. Trained weights are on GitHub releases: the served model on [`weights-2026-12-10`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-10), the research checkpoints up to 2 Dec on [`weights-2026-12-02`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-02); see [models/README.md](models/README.md).
