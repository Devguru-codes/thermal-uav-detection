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

`pytest` (65 tests, about 70 s including real-model and GPU tests), statement coverage of `app/` **94%**:

| Area | Covered by |
|---|---|
| Correctness | Letterbox, NMS and box mapping units; same boxes as Ultralytics `predict` on the real model; CUDA and TensorRT (FP16/FP32) vs CPU; alert rule identical to the research `alerts()` on 6 random cases; tracker keeps one ID |
| API contract | Every endpoint; status codes 200/201/204/400/401/404/409/413/415/422/503; one error body; request IDs |
| Security | API key on/off (header only, query only on stream endpoints), CORS allow/deny, upload size and type, path traversal (`..`, absolute paths), unknown classes, extra fields rejected |
| Concurrency | Session limit, slow MJPEG viewer does not block, shared encodes, bounded event queues, slow model drops and counts frames in real time, offline mode drops none |
| Robustness | Corrupt image/video, empty files, inference crash fails the session with its reason and frees the slot, TensorRT unavailable (clear error or fallback), restart keeps data and marks interrupted sessions failed, graceful shutdown stops threads |
| Settings | Every validation rule fails start-up with the variable named; comma lists, prefixes, relative paths |
