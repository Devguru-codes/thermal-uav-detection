# Backend benchmarks

Measured 10 Dec 2026 on the development laptop: NVIDIA RTX 3050 Laptop GPU (4 GB), Windows 11, Python 3.11, ONNX Runtime 1.26 (GPU build), TensorRT 10.16. Model: YOLO26s-P2 + small MONET mix, fold model `yolo26s-p2-hitmonet20-date0-s0.onnx` (the deploy model has the same architecture, so speed is the same). Input 640 px, batch 1. Reproduce with `backend/scripts/benchmark.py`.

> CPU numbers were taken while another heavy process was running on the laptop, so they are about 10x slower than an idle CPU (an earlier idle check gave about 70 ms per forward pass). GPU numbers were barely affected.

## Model alone (in process, no HTTP)

`python scripts/benchmark.py model -n 200 --providers cpu cuda tensorrt:fp16 tensorrt:fp32` (random 640x512 frames, worst case for NMS)

| Provider | Precision | Pre + forward + post, median ms | p95 ms | Forward only, median ms | Serial fps |
|---|---|---|---|---|---|
| TensorRT | FP16 | **14.2** | 17.2 | **8.4** | **68** |
| TensorRT | FP32 | 23.9 | 27.1 | 12.2 | 41 |
| CUDA | FP32 | 26.7 | 32.2 | 19.4 | 37 |
| CPU (under load) | FP32 | 700 | 839 | 670 | 1 |

- Moving NMS from a NumPy loop to OpenCV's C++ `NMSBoxesBatched` cut TensorRT FP16 end-to-end from 20.0 to 14.2 ms (same kept boxes; checked against Ultralytics in `tests/test_inference.py`).
- TensorRT FP16 and CPU agree on every box class, and on scores within 0.02 (`test_gpu_providers_agree_with_cpu`).
- First start with TensorRT builds the engine (about 1–3 minutes); later starts load it from `TRT_CACHE_DIR` in about 2 s.

## Full pipeline (server, TensorRT FP16)

`python scripts/benchmark.py pipeline --video <clip>`: upload, then one session as fast as possible (`realtime=false`) and one paced at the clip's 30 fps. Latency is from frame read to the processed frame reaching the viewers.

| Clip | Mode | Frames | Processed | Dropped | fps (mean / peak) | Inference p50 ms | Latency p95 ms | Alerts |
|---|---|---|---|---|---|---|---|---|
| MONET dirt road, 800x600, 30 s | as fast as possible | 900 | 900 | 0 | 52.2 / 57.4 | 8.7 | 94* | 90 |
| MONET dirt road | real time | 900 | 900 | 0 | **30.0** / 30.2 | 14.0 | **32** | 90 |
| BIRDSAI animals only, 700x560, 15 s | as fast as possible | 450 | 450 | 0 | 45.6 / 49.5 | 9.0 | 94* | 66 |
| BIRDSAI animals only | real time | 450 | 450 | 0 | 29.9 / 30.2 | 13.6 | 32 | 66 |

\* In as-fast-as-possible mode the reader fills the queue and frames wait their turn; that is throughput mode, not the operator's view.

What this says:
- **Real time holds:** 30 fps with no dropped frames, and 95% of frames reach the screen within 32 ms on a laptop GPU. Headroom is about 1.7x (52 fps).
- **Alert volume is high.** 90 alerts in 30 s on a MONET clip with groups of people, because each new track (and each ID switch) is a new alert. On the BIRDSAI animals-only clip all 66 alerts are false: the model calls animals Person, which the research already showed (BIRDSAI is outside what the model was tested for). A stricter rule (for example 8-of-10 at 0.5) can be set per session with `PATCH /sessions/{id}/alert-rule`.
- About 1.05 GB of GPU memory in use during the run.
- **The deploy model behaves the same.** Re-run in real time with `yolo26s-p2-hitmonet20-s0.onnx` after it replaced the fold model: 30 fps with no dropped frames on every clip; 88 alerts on the MONET clip, 0 on the BIRDSAI clip with people (the model finds none of them) and 60 on the animals-only clip (all false).

## Video pipeline optimisation (11 Dec)

Per-frame profile on the MONET clip before the change (TensorRT FP16, in process): decode 1.2 ms, pre-processing 3.5, forward 7.6, post-processing 1.4, tracking 1.8, JPEG encode for a viewer 7.9. The inference thread did pre-processing, forward, post-processing and tracking one after another. Three changes:

1. **Pre-processing moved to the reader thread** (`Detector.prepare` / `Detector.infer`), so frame k+1 is letterboxed and converted while the GPU runs frame k.
2. **Post-processing drops low scores first.** The P2 head scores about 34,000 anchors per frame, nearly all near zero; taking the best class score on the model's own layout before transposing cuts that step from 2.8 to under 0.1 ms on a synthetic output. Same boxes: the Ultralytics equivalence test still passes.
3. **MJPEG frames are resized before boxes are drawn**, so drawing and encoding touch fewer pixels when a viewer asks for a smaller `width`, and no extra full-frame copy is made.

Tried and dropped: `cv2.dnn.blobFromImage` and four other tensor conversions were all slower than the current NumPy line.

Old code (a git worktree of the previous commit) and new code, run back to back on the same laptop under the same background CPU load, same settings, `scripts/benchmark.py pipeline`:

| Clip | Mode | Old fps | New fps | Old latency p95 | New latency p95 | Old / new dropped |
|---|---|---|---|---|---|---|
| MONET dirt road, 800x600, 900 frames | as fast as possible | 42.7 | **63.0** (+47%) | 140 ms | 94 ms | 0 / 0 |
| MONET dirt road | real time (30 fps) | 29.8 | 30.0 | 62 ms | **47 ms** | 4 / **0** |
| BIRDSAI animals only, 700x560, 450 frames | as fast as possible | 38.8 | **53.6** (+38%) | 157 ms | 110 ms | 0 / 0 |
| BIRDSAI animals only | real time (30 fps) | 29.7 | 29.8 | 78 ms | **62 ms** | 3 / 1 |

Model alone (pre + forward + post in one thread, `scripts/benchmark.py model --frames <MONET clip> --providers tensorrt:fp16`, old and new alternated twice): median **13.9 → 10.5 ms** per frame (15.5/12.4 → 10.1/10.8), serial **60 → 79 fps**; the gain is the post-processing change.

These numbers are lower than the table above because another heavy process was using the CPU during this run; the comparison is fair because both versions ran under it. Not done: hardware video decoding (decode is 1.2 ms a frame on these clips), a third thread for tracking, and CUDA graphs / I/O binding in ONNX Runtime.

## With the 11 Dec features on (TensorRT FP16)

MONET dirt-road clip, alert merging at its default and `ALERT_CLIPS=true`, background CPU load lighter than in the tables above:

| Mode | Processed / read | Dropped | fps | Latency p95 | Alerts |
|---|---|---|---|---|---|
| as fast as possible | 900 / 900 | 0 | 96.1 (peak 115) | 47 ms | 38 |
| real time | 900 / 900 | 0 | 29.6 | 32 ms | 38 |

- **Alert merging:** 38 alerts on this clip instead of 88 before (−57%); the Kaggle study on the full MONET test sequences measured −37% with no person losing their own alert ([report](../research/reports/alert_merge_2026-12-11.md)).
- **Clips:** every alert got its clip, written in worker threads without slowing the real-time run; about 670 KB each at the defaults.

## /detect under concurrent load (server, TensorRT FP16)

`python scripts/benchmark.py load --image <800x600 PNG> --concurrency 1 4 16 -n 200`

| Concurrent clients | Requests | Errors | Throughput req/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|
| 1 | 200 | 0 | 19.6 | 48.6 | 68.4 | 84.1 |
| 4 | 200 | 0 | 89.3 | 41.1 | 58.4 | 94.0 |
| 16 | 200 | 0 | 100.4 | 149.3 | 184.7 | 255.8 |

- No errors at any load. Throughput levels off at about 100 requests/s because one model instance serves requests one at a time (by design: one GPU session, predictable latency). Past 4 clients, extra clients only wait longer.
- Single-request latency is mostly upload, PNG decode and JSON, not the model (about 9 ms of the 49 ms).

## Test suite

`pytest` (137 tests, about 2 minutes including real-model and GPU tests), line and branch coverage of `app/` **97%**. CI also runs the 10 research self-checks and checks that the operator console's JavaScript parses. Not covered on purpose: GPU library loading in `engine.py` (machine-specific; the GPU tests cover it where a GPU exists) and two rare disk-write failures:

| Area | Covered by |
|---|---|
| Correctness | Letterbox, NMS and box mapping units; same boxes as Ultralytics `predict` on the real model; CUDA and TensorRT (FP16/FP32) vs CPU; alert rule identical to the research `alerts()` on 6 random cases; tracker keeps one ID |
| API contract | Every endpoint; status codes 200/201/204/400/401/404/409/413/415/422/503; one error body; request IDs |
| Security | API key on/off (header only, query only on stream endpoints), CORS allow/deny, upload size and type, oversized bodies refused while they arrive (with and without Content-Length), images, videos and files over `MAX_FRAME_PIXELS` (a few-KB PNG that decodes to 25 MP), stream passwords masked in responses and the database, path traversal (`..`, absolute paths), unknown classes, extra fields rejected |
| Concurrency | Session limit, slow MJPEG viewer does not block, shared encodes, bounded event queues, slow model drops and counts frames in real time, offline mode drops none |
| Failure paths | A database error, a source read error, a stream that never comes back (after `STREAM_RECONNECT_S`), a stream frame growing past `MAX_FRAME_PIXELS` and a failed session start each end or refuse the session with a reason, release the source and free the slot; a lost snapshot keeps its alert; a failed clip does not stop the session; a failed training export leaves no temp file; drawing never touches the shared frame; `models/download.py` refuses a bad checksum |
| Robustness | Deleting an ended session removes its alerts and snapshots (409 while running), corrupt image/video, empty files, a stream that stops sending frames fails the session with a reason, inference crash fails the session with its reason and frees the slot, TensorRT unavailable (clear error or fallback), restart keeps data and marks interrupted sessions failed, graceful shutdown stops threads |
| Settings | Every validation rule fails start-up with the variable named; comma lists, prefixes, relative paths |

## Raspberry Pi estimate (22 Dec)

No Raspberry Pi was used. The backend ran on the laptop's CPU with `CPU_THREADS=2`, which makes YOLO26n take 120 ms per frame, close to the 123 ms [Ultralytics](https://docs.ultralytics.com/guides/raspberry-pi/) measured for the same model size with ONNX on a Pi 5. Clip: MONET dirt road, 900 frames, 30 s, real time. One run each, with some other load on the computer.

| Model | Input | Processed | fps | Inference p50 ms | Latency p95 ms | Alerts | First alert | Memory |
|---|---|---|---|---|---|---|---|---|
| YOLO26n (`raspberry-pi.env`) | 640 | 238 / 900 | **8.1** | 120 | 206 | 8 | 0.8 s | 0.6 GB |
| YOLO26n | 416 | 559 / 900 | 19.1 | 48 | 125 | 7 | 0.2 s | 0.6 GB |
| YOLO26s-P2 (standard) | 640 | 67 / 900 | 2.1 | 480 | 610 | 1 | 4.5 s | 0.9 GB |
| YOLO26n, every frame (CUDA, for reference) | 640 | 900 / 900 | 50 | 16 | – | 47 | 0.1 s | 1.2 GB |

- Skipping frames costs alerts (8 against 47) with the standard alert settings, used in this table. With the settings now in `raspberry-pi.env` the same clip gives 45, or 24 with `ALERT_N=3`, `ALERT_M=6`. Alerts were only counted here; the [labelled study](../research/reports/alerts_pi_2026-12-22.md) says how many are right.
- The 416 px input is faster, but its accuracy has not been measured, so `raspberry-pi.env` stays at 640.
- The Pi's own video decoding, memory speed and heat are not covered by this estimate.
