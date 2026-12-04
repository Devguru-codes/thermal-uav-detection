# Roadmap

Updated 2 Dec 2026. Compute is Kaggle's free tier: 2x T4 and about 30 GPU-hours a week (the quota resets each week). Plans are counted in weeks of quota.

Legend: ✅ done · 🔄 running or in progress · ⏳ next · 💤 later

## Phase 0: data and pipeline ✅

- ✅ HIT-UAV pinned to a commit and analysed (`reports/data_analysis.md`)
- ✅ MONET and BIRDSAI built on Kaggle CPU (`kaggle/thermal-extra-data/`)
- ✅ One training script for YOLO and RF-DETR (`train/hituav_train.py`), with offline self-checks
- ✅ Notebook generator and a queue runner that keeps both GPUs busy (`kaggle/`)

## Phase 1: baselines ✅

- ✅ YOLO26n, YOLO26s, RF-DETR-S, YOLO26s on HIT+MONET (official split, 0.880–0.887 mAP50)
- ✅ RF-DETR-M at 960 px on HIT+MONET (0.879)
- ✅ The finding that the official split leaks: date-disjoint folds drop YOLO26s to about 0.50

## Phase 2: honest evaluation ✅

- ✅ Date-disjoint folds date0–2
- ✅ Shared scorer (`eval/score.py`): per class, size, altitude, day/night, frozen threshold, false alarms, bootstrap CIs
- ✅ Cross-domain dumps on MONET test and BIRDSAI dev
- ✅ Second seed on every fold. The spread is up to 0.06 mAP50, so single-seed gains below about 0.05 are noise.

## Phase 3: what improves held-out accuracy 🔄

| Probe | Result | Decision |
|---|---|---|
| Vertical flips (`flipud`) | Mean 0.514 → 0.473 | ✅ Dropped |
| DontCare regions greyed out (`ignore`) | 0.483 vs 0.500 | ✅ Dropped |
| 960 / 1280 px, P2 head (date0) | mAP flat; Person recall at 0.1 FPPI 0.48 → 0.53–0.58 | ✅ Kept as a people-first option |
| HIT + small MONET dose (every 20th frame) | Mean 0.502 vs 0.500; Person better on 2 of 3 folds; MONET Person 0.3 → 0.6–0.7 | ✅ See seed 1 below |
| HIT + 1:1 MONET | 0.500 on date0, cars worse | ✅ Dropped |
| HIT + small MONET dose, seed 1 | Ultralytics, 2-seed means: 0.530/0.494/0.497 vs plain 0.508/0.486/0.512 (mean 0.507 vs 0.502); Person 0.845/0.819/0.690 vs 0.798/0.800/0.706 | ✅ People better on 2 of 3 folds; keep |
| P2 head + small MONET mix, 3 folds | date0 0.529 (Person 0.838), date1 0.548 (Person 0.826); date2 running | 🔄 Scorer `thermal-score-mix2` queued |
| Animal hard negatives (`+animalneg`): BIRDSAI TrainReal split by sequence; half the animal-only sequences train as negatives, the rest form `birdsai_devB` | YOLO26s mix date0 (2 seeds) and RF-DETR-S official | 🔄 Queued for after the 5 Dec GPU reset |
| Pretrain on MONET, then fine-tune on HIT | – | ⏳ |

## Phase 4: final models ⏳

- ⏳ Pick the high-accuracy model (RF-DETR-M or YOLO26s-P2 + mix) from Phase 3
- ⏳ Three seeds of the pick (RF-DETR-M: about 12 GPU-hours)
- ⏳ HIT-only RF-DETR-M control, to see what MONET adds on BIRDSAI
- ⏳ Edge model (YOLO26n or D-FINE-N) under the same protocol
- ⏳ Augmentation ablation for the final recipe

## Phase 5: deployment and video 💤

- 💤 ONNX and TensorRT export; latency on T4 (Jetson figures cited, not measured)
- 💤 INT8 quantisation and its accuracy cost
- 💤 ByteTrack on BIRDSAI sequences; track-level metrics and a track-confirmation rule for alerts
- 💤 SAHI sliced inference versus higher input resolution

## Phase 6: write-up 💤

- 💤 One final scoring run on BIRDSAI TestReal (`FINAL = True`). It runs once, after every decision is made.
- 💤 Error gallery: misses and false alarms, with one sentence per pattern
- 💤 Model card: intended use, training data, failure conditions, licences
- 💤 Short demo video on held-out footage

## Later

- 💤 Find out why every model fails on BIRDSAI (≤ 0.03 Person AP50): altitude, sensor, polarity or label style
- 💤 RGB-thermal fusion (LLVIP or DroneVehicle) and RGB transfer (VisDrone); see [project_plan.md](project_plan.md)
- 💤 Project 2: counter-drone detection with bird and aircraft confusers (separate repository)
