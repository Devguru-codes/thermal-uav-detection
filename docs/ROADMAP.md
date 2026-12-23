# Roadmap

Updated 23 Dec 2026. Project 1 is complete as a portfolio project, with four accuracy targets not met by the deployed model ([PRD](PRD.md)); Project 2 has not started. Compute is Kaggle's free tier: 2x T4 and about 30 GPU-hours a week (the quota resets each week). Plans are counted in weeks of quota.

Legend: ✅ done · 🔄 running or in progress · ⏳ next · 💤 later

## Phase 0: data and pipeline ✅

- ✅ HIT-UAV pinned to a commit and analysed (`research/reports/data_analysis.md`)
- ✅ MONET and BIRDSAI built on Kaggle CPU (`research/kaggle/thermal-extra-data/`)
- ✅ One training script for YOLO and RF-DETR (`research/train/hituav_train.py`), with offline self-checks
- ✅ Notebook generator and a queue runner that keeps both GPUs busy (`research/kaggle/`)

## Phase 1: baselines ✅

- ✅ YOLO26n, YOLO26s, RF-DETR-S, YOLO26s on HIT+MONET (official split, 0.880–0.887 mAP50)
- ✅ RF-DETR-M at 960 px on HIT+MONET (0.879)
- ✅ The finding that the official split leaks: date-disjoint folds drop YOLO26s to about 0.50

## Phase 2: honest evaluation ✅

- ✅ Date-disjoint folds date0–2
- ✅ Shared scorer (`research/eval/score.py`): per class, size, altitude, day/night, frozen threshold, false alarms, bootstrap CIs
- ✅ Cross-domain dumps on MONET test and BIRDSAI dev
- ✅ Second seed on every fold. The spread is up to 0.06 mAP50, so single-seed gains below about 0.05 are noise.

## Phase 3: what improves held-out accuracy ✅

| Probe | Result | Decision |
|---|---|---|
| Vertical flips (`flipud`) | Mean 0.514 → 0.473 | ✅ Dropped |
| DontCare regions greyed out (`ignore`) | 0.483 vs 0.500 | ✅ Dropped |
| 960 / 1280 px, P2 head (date0) | mAP flat; Person recall at 0.1 FPPI 0.48 → 0.53–0.58 | ✅ Kept as a people-first option |
| HIT + small MONET dose (every 20th frame) | Mean 0.502 vs 0.500; Person better on 2 of 3 folds; MONET Person 0.3 → 0.6–0.7 | ✅ See seed 1 below |
| HIT + 1:1 MONET | 0.500 on date0, cars worse | ✅ Dropped |
| HIT + small MONET dose, seed 1 | Our scorer, 2-seed means: 0.526/0.478/0.499 (mean 0.501 vs 0.500); Person 0.846/0.809/0.718 vs 0.807/0.801/0.735 | ✅ People better on 2 of 3 folds; keep |
| P2 head + small MONET mix, 3 folds (seed 0) | Our scorer: 0.529/0.520/0.521, mean **0.523** vs 0.500; Person recall at 0.1 FPPI 0.61/0.41/0.32 (`scores_2026-12-05_mix2.json`) | ✅ Seed 0 was lucky: 3-seed mean 0.507 ± 0.014 (Phase 4), the same as the baseline on HIT; kept for MONET and false alarms |
| Animal hard negatives (`+animalneg`): BIRDSAI TrainReal split by sequence; half the animal-only sequences train as negatives, the rest form `birdsai_devB` | YOLO26s mix date0, 2 seeds: person-on-animal false alarms on `birdsai_devB` 104/96 → 42/32 per 100 frames; HIT date0 unchanged (0.530/0.522 vs 0.535/0.517); BIRDSAI Person AP still ≤ 0.002. RF-DETR-S: 316 per 100 frames, AP 0.006, no help (`research/reports/scores_2026-12-07_animalneg.json`) | ✅ Cuts animal false alarms for YOLO but finds no more people; not in the final recipe |
| Low-contrast copies of every training image (`+lowcon`), YOLO26s-P2 + mix, date0, 1 seed | BIRDSAI dev Person AP50 on animal-free frames 0.024 vs 0.013–0.022 (pass mark 0.072); HIT mAP50 0.499 vs 0.515–0.529 (`research/reports/scores_2026-12-23_lowcon.json`) | ✅ Dropped |
| Pretrain on MONET, then fine-tune on HIT | – | 💤 Not needed for the pick |

## Phase 4: final models 🔄

- ✅ Model-pick runs, all with the small MONET mix on the three date folds (`thermal-score-pick`, 10 Dec; `research/reports/scores_2026-12-10_pick.json`). Means over date0–2 on our scorer:

  | Model | HIT mAP50 | HIT mAP50-95 | MONET mAP50 | BIRDSAI person-on-animal /100 frames (`birdsai_devB`, fold mean) | T4 latency |
  |---|---|---|---|---|---|
  | RF-DETR-S (seed 0) | **0.628** | **0.362** | 0.731 | 216 | 47 ms PyTorch |
  | YOLO26s-P2 seed 0 | 0.523 | 0.291 | **0.804** | 52 | ~5 ms TensorRT FP16 (YOLO26s) |
  | YOLO26s-P2 seed 1 | 0.500 | 0.275 | 0.756 | 82 | same |
  | YOLO26s-P2 seed 2 | 0.499 | 0.271 | 0.755 | 48 | same |
  | **YOLO26s-P2, 3-seed mean** | **0.507 ± 0.014** | 0.279 | **0.772** | 61 | same |
  | YOLO26n (seed 0) | 0.495 | 0.269 | 0.717 | 39 | 4.3 ms TensorRT FP16 |

- ✅ Pick: **YOLO26s-P2 + mix is the deployed model** (better on MONET, fewer false alarms, about 9x faster with TensorRT). RF-DETR-S is reported as the accuracy ceiling: +0.10 HIT mAP50, well beyond the 0.02 seed spread
- ✅ Three seeds of the pick (`thermal-score-p2seeds`, `research/reports/scores_2026-12-10_p2seeds.json`): HIT mAP50 0.520/0.483/0.519 by fold, mean 0.507 ± 0.014 across seeds, level with plain YOLO26s (0.500). Seed 0's 0.523 was the best of the three. The pick stands on MONET, false alarms and speed, not on HIT accuracy
- 💤 HIT-only control, to see what MONET adds on BIRDSAI
- ✅ Edge model: YOLO26n on the date folds (above); D-FINE-N not started
- ⏳ Augmentation ablation for the final recipe

## Phase 5: deployment and video 🔄

- ✅ ONNX and TensorRT export on T4, batch 1, 640 px (`research/export/export_latency.py`, notebook `thermal-export`, 10 Dec; `research/reports/export_latency_2026-12-10.md`). End-to-end median: YOLO26n 11.1 ms PyTorch → 7.8 ms ONNX Runtime GPU → 4.3 ms TensorRT FP16; YOLO26s 11.7 → 5.1 ms TensorRT. TensorRT costs about 0.01 mAP50 (0.880 → 0.871). RF-DETR-S 47 ms PyTorch, 40 ms ONNX forward pass, no TensorRT step. Jetson figures cited, not measured. The P2 model was not in this run; the backend measures it on an RTX 3050 laptop (8.4 ms forward, TensorRT FP16)
- ✅ Deploy model (0.877 mAP50, Person 0.925 on the official test split): YOLO26s-P2 + mix retrained on the official train split (`thermal-yolo26s-p2-hitmonet20-s0`), exported to ONNX by `backend/scripts/export_model.py`
- ✅ Backend (`backend/`, 10 Dec): FastAPI; ONNX Runtime on CPU, CUDA or TensorRT FP16/FP32; ByteTrack + N-of-M alerts identical to the research code; MJPEG and SSE streaming; SQLite alerts with operator decisions; everything in `.env`; 137 tests, 97% coverage ([docs/backend.md](backend.md), [plan](development_plan_for_backend.md))
- ✅ Backend speed on an RTX 3050 laptop, TensorRT FP16: 8.4 ms forward, 30 fps real time with no drops, p95 latency 32 ms ([benchmarks](backend_benchmarks.md))
- ✅ Operator console (`frontend/`, [PR 1](https://github.com/Devguru-codes/thermal-uav-detection/pull/1), 22 Dec), replacing the basic test page
- ✅ Audit fixes and video-pipeline optimisation (11 Dec): upload limits enforced while the body arrives, pixel limits for images, videos and streams, lost streams fail with a reason, stream passwords masked, alerts reloaded after an SSE reconnect; pre-processing overlapped with inference and faster post-processing: +38–47% fps as fast as possible, lower real-time latency ([benchmarks](backend_benchmarks.md#video-pipeline-optimisation-11-dec))
- ✅ Operator features (11 Dec): one alert per person across tracker ID switches (measured: −37% alert events on MONET, nobody's own alert lost; `thermal-track-merge`), dismiss reasons and a YOLO training export, stream auto-reconnect, white-hot/black-hot setting, alert zones, alert positions from DJI .srt / CSV telemetry, evidence clips, Prometheus metrics, a CPU Docker image and a GitHub Actions workflow
- ✅ Raspberry Pi 5 / ARM Linux support (22 Dec): ARM install, a small-model setup (`backend/raspberry-pi.env`) and ARM jobs in CI. Speed is estimated (about 8 fps), not measured on a Pi
- ✅ Alert rule and tracker tuned for about 8 fps (22 Dec, `thermal-track-pi`): 61% of people alerted against 26% with the 30 fps settings, at about 6 false alerts a minute
- 💤 Measure on a real Raspberry Pi 5; try NCNN FP16, about twice as fast as ONNX on a Pi 5 in Ultralytics' test
- ✅ Demo clips for the backend (`thermal-demo-clips`: two MONET, two BIRDSAI)
- 💤 INT8 quantisation and its accuracy cost
- ✅ ByteTrack with an N-of-M track-confirmation rule (`research/eval/track_alerts.py`, notebook `thermal-track`, `research/reports/tracking_2026-12-10.md`; 30 fps assumed). MONET test at threshold 0.40: detector-only person recall 0.627; 1-of-2 gives 22.4 false alerts/min, 5-of-10 gives 6.2/min at recall 0.359 with 81 of 100 people tracks alerted. BIRDSAI recall is about 0.02, so the rule cannot help there
- 💤 SAHI sliced inference versus higher input resolution

## Phase 6: write-up 🔄

- ✅ README, PRD, experiment log, notebook index and weights release (`weights-2026-12-02`)
- ✅ Repository restructured: `backend/`, `frontend/`, `research/`, `notebooks/`, `models/`, `docs/`
- ✅ Experiment log and notebook index for the 3–10 Dec runs (11 Dec)
- ✅ Deploy-model weights release (`weights-2026-12-10`), checked with `models/download.py`

- ✅ One final scoring run on BIRDSAI TestReal (`FINAL = True`, 12 Dec; `eval-birdsai-final` + `thermal-score-final`, `research/reports/scores_2026-12-12_final.json`): deployed model Person AP50 0.002, best model RF-DETR-S 0.052. No model works at this site
- ✅ Error gallery for YOLO26s-P2 + mix on date0 (`research/reports/error_gallery/`): 31% of people missed, mostly at night and 12 px or larger; 947 of 1,176 BIRDSAI Person false alarms sit on animals
- ✅ Model card (`models/MODEL_CARD.md`); `models/download.py` fetches weights by manifest with SHA-256 checks
- ✅ Short demo video (22 Dec, `docs/images/demo.mp4`, 28 s): the live console on footage never used in training (a MONET test clip, then a BIRDSAI dev clip where elephants raise alerts)

## Later

- ✅ Why every model fails on BIRDSAI (22 Dec, [report](../research/reports/birdsai_study_2026-12-22.md)). On dev: animals cause most false alarms; on animal-free frames low contrast at test time is the largest cause measured, then labels looser than HIT-UAV's. Zoom does not help, and much of the failure stays unexplained
- 💤 Make a model work at a new site: training data from more sites and cameras, judged on BIRDSAI dev. Low-contrast training images were tried and did not help (23 Dec)
- 💤 RGB-thermal fusion (LLVIP or DroneVehicle) and RGB transfer (VisDrone); see [project_plan.md](project_plan.md)
- 💤 Project 2: counter-drone detection with bird and aircraft confusers (separate repository)
