# Roadmap

Updated 6 Dec 2026. Project 1 is about 60–65% done; Project 2 has not started. Compute is Kaggle's free tier: 2x T4 and about 30 GPU-hours a week (the quota resets each week). Plans are counted in weeks of quota.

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
| HIT + small MONET dose, seed 1 | Our scorer, 2-seed means: 0.526/0.478/0.499 (mean 0.501 vs 0.500); Person 0.846/0.809/0.718 vs 0.807/0.801/0.735 | ✅ People better on 2 of 3 folds; keep |
| P2 head + small MONET mix, 3 folds (seed 0) | Our scorer: 0.529/0.520/0.521, mean **0.523** vs 0.500; Person recall at 0.1 FPPI 0.61/0.41/0.32 (`scores_2026-12-05_mix2.json`) | ✅ Best and steadiest so far; seed 1 queued in Phase 4 |
| Animal hard negatives (`+animalneg`): BIRDSAI TrainReal split by sequence; half the animal-only sequences train as negatives, the rest form `birdsai_devB` | YOLO26s mix date0 seed 0 trained (eval running); seed 1 and RF-DETR-S official waiting in Kaggle's queue (6 Dec) | 🔄 Scorer `thermal-score-animalneg` queued |
| Pretrain on MONET, then fine-tune on HIT | – | ⏳ |

## Phase 4: final models 🔄

- 🔄 Model-pick runs queued (6 Dec), all with the small MONET mix on the three date folds: RF-DETR-S (Apache-2.0), YOLO26n (edge) and YOLO26s-P2 seed 1; scorer `thermal-score-pick`
- ⏳ Pick the high-accuracy model (RF-DETR-M or YOLO26s-P2 + mix) from Phase 3
- ⏳ Three seeds of the pick (RF-DETR-M: about 12 GPU-hours)
- ⏳ HIT-only RF-DETR-M control, to see what MONET adds on BIRDSAI
- 🔄 Edge model: YOLO26n on the date folds (queued above); D-FINE-N not started
- ⏳ Augmentation ablation for the final recipe

## Phase 5: deployment and video 🔄

- 🔄 ONNX and TensorRT export; end-to-end latency and export accuracy cost on T4 (`export/export_latency.py`, notebook `thermal-export` queued). Jetson figures cited, not measured
- 💤 INT8 quantisation and its accuracy cost
- 🔄 ByteTrack on raw MONET test and BIRDSAI TrainReal sequences; N-of-M track-confirmation rule, false alarms vs missed people (`eval/track_alerts.py`, notebook `thermal-track` queued)
- 💤 SAHI sliced inference versus higher input resolution

## Phase 6: write-up 🔄

- ✅ README, PRD, experiment log, notebook index and weights release (`weights-2026-12-02`)

- 💤 One final scoring run on BIRDSAI TestReal (`FINAL = True`). It runs once, after every decision is made.
- ✅ Error gallery for YOLO26s-P2 + mix on date0 (`reports/error_gallery/`): 31% of people missed, mostly at night and 12 px or larger; 947 of 1,176 BIRDSAI Person false alarms sit on animals
- 💤 Model card: intended use, training data, failure conditions, licences
- 💤 Short demo video on held-out footage

## Later

- 🔄 Find out why every model fails on BIRDSAI (≤ 0.03 Person AP50). Done: the label converter is correct (frame numbering checked on Kaggle); animals cause most false alarms, but animal-free frames still score ≤ 0.16. Left: size and brightness histograms vs HIT-UAV, SAHI or upscaling
- 💤 RGB-thermal fusion (LLVIP or DroneVehicle) and RGB transfer (VisDrone); see [project_plan.md](project_plan.md)
- 💤 Project 2: counter-drone detection with bird and aircraft confusers (separate repository)
