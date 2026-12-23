# Experiment log

The full record behind the summary in the [README](../README.md). Numbers marked "Ultralytics" come from the training run's own test pass; "our scorer" means `research/eval/score.py`, which scores every model family the same way. Raw scorer outputs are in `research/reports/scores_*.json`.

## Run-by-run status (updated 22 Dec 2026)

Rows up to the data-mix probe are from 30 Nov – 2 Dec. The 3–10 Dec runs have their own sections [below](#3-to-10-dec-model-pick-deploy-model-export-and-tracking).

| Step | State |
|---|---|
| Data checked, pinned and analysed (`research/reports/data_analysis.md`) | Done |
| MONET + BIRDSAI prep (`thermal-extra-data` v3, Kaggle CPU) | Done (`DATA.md`) |
| Baselines on the official split: YOLO26s, YOLO26n, RF-DETR-S, YOLO26s on HIT+MONET | Done (see Results) |
| Date-disjoint folds, YOLO26s on folds date0-2 | Done |
| Shared evaluator (prediction dumps + `research/eval/score.py`) | Done; first full scoring 30 Nov |
| Next-steps review (`research/reports/next_steps_review.md`, Fable 5.2) | Done; two-week plan in progress |
| RF-DETR-M, 960 px, HIT+MONET (plan headline model) | Seed 0 done: 0.879 mAP50 official test (best epoch 20, early-stopped ~35, 6.2 h on 2x T4). Cross-domain (our scorer, Person AP50): MONET test 0.837 (MONET was in its training data), BIRDSAI dev 0.004. Every model so far scores ≤ 0.03 on BIRDSAI |
| YOLO26m | Dropped, never run (the review recommended the date-disjoint split instead, and the pick went to faster models) |
| DontCare ignore regions + grey-image augmentation (`research/reports/replication_review.md`) | `flipud` tested: it hurts (see the date folds). The first `ignore` greyed nothing, now fixed (HIT-UAV's COCO files use the key `annotation`). `ignore`-only folds (148 greyed), our scorer: 0.480/0.444/0.524 vs plain 2-seed means 0.507/0.469/0.525. No gain; Bicycle drops. Dropped |
| Resolution probe, fold date0: YOLO26s at 960 and 1280, `yolo26s-p2` at 640 | 960 and 1280 done: 0.509 and 0.515 vs 0.507 at 640 (Ultralytics, date0); Person AP50 0.797 → 0.802 → 0.855. P2 at 640: 0.511 (Person 0.834). Our scorer: 640 0.506, 960 0.504, 1280 0.511, P2 0.505; Person recall at 0.1 false alarms per image 0.48 → 0.54/0.53/0.58. Helps people, not overall mAP |
| Seed spread: plain folds at seed 1 | Our scorer, seed 0 vs 1: date0 0.506/0.508, date1 0.499/0.439, date2 0.536/0.514. date1 and date2 swing 0.02–0.06, mostly Bicycle (137 test boxes on date1), so one-seed differences under ~0.05 are noise |
| Data-mix probe, fold date0, 960 px: HIT + every 20th MONET frame (`data=hitmonet20`, 219 frames) vs HIT-only | Our scorer: 0.528 vs 0.504 (Person 0.865 vs 0.816; MONET Person 0.730 vs 0.426). 1:1 arm (`hitmonet2`), our scorer: 0.500 (Car 0.76 vs 0.79; MONET Person 0.855), so more MONET buys MONET accuracy at HIT-UAV's cost; keep the small dose. At 640 on all three folds (our scorer, seed 0): mAP50 0.535/0.486/0.485 vs plain 2-seed means 0.507/0.469/0.525 (mean 0.502 vs 0.500); Person AP50 0.872/0.823/0.718 vs 0.807/0.801/0.735; Person recall at 0.1 FPPI 0.57/0.48/0.31 vs 0.49/0.36/0.34; MONET Person 0.60–0.71 vs 0.28–0.38. So: better for people on 2 of 3 folds, overall flat. Seed 1 and P2 + mix: done 5 Dec, [below](#small-monet-mix-seed-1-and-p2--mix-5-dec-thermal-score-mix2). Pretrain-then-fine-tune arm not built |

## Results (official HIT-UAV test split, in-domain; seed 0)

Official-split scores are in-domain (test frames neighbour training frames), so they mostly show memorisation. See the date folds below for honest numbers.

| Model | mAP50 | mAP50-95 | Person AP50 | Car | Bicycle | OtherVehicle | Inference (T4) | Notes |
|---|---|---|---|---|---|---|---|---|
| YOLO26s | 0.881 | 0.593 | 0.932 | 0.953 | 0.918 | 0.719 | 10.3 ms/img | 47 min on 2x T4, 150/150 epochs, Ultralytics 8.4.221 |
| YOLO26n | 0.880 | 0.582 | 0.916 | 0.964 | 0.913 | 0.726 | not measured | Ultralytics 8.4.220 |
| YOLO26s, HIT+MONET training | 0.880 | 0.593 | 0.925 | 0.971 | 0.920 | 0.706 | not measured | Ultralytics 8.4.220, 100-epoch cap |
| RF-DETR-S | 0.887 | 0.594 | see below | | | | not measured | 2x T4 (torchrun), early-stopped at epoch ~39 |
| RF-DETR-M, 960 px, HIT+MONET training | 0.879 | 0.599 | see below | | | | not measured | 2x T4, best epoch 20, 6.2 h |

RF-DETR's own per-class scores are AP50-95, so they aren't comparable with the AP50 columns: Person 0.525, Car 0.740, Bicycle 0.589, OtherVehicle 0.522. Its mAP75 is 0.688 and its recall 0.875. RF-DETR-M (AP50-95): Person 0.541, Car 0.743, Bicycle 0.597, OtherVehicle 0.514; mAP75 0.689, recall 0.860.

- **The official split hides the differences between models:** all five score 0.879-0.887.
- **Paper reference:** the HIT-UAV paper reports 84.75 mAP50 for YOLOv4, also on the official split.

### Date-disjoint folds (honest HIT-UAV numbers; YOLO26s, seed 0)

| Fold | Test images | mAP50 | mAP50-95 | Person | Car | Bicycle | OtherVehicle | Stopped at |
|---|---|---|---|---|---|---|---|---|
| date0 | 1,215 | 0.507 | 0.284 | 0.797 | 0.856 | 0.372 | 0.003 | epoch 84 (best 45) |
| date1 | 793 | 0.521 | 0.315 | 0.795 | 0.864 | 0.414 | 0.009 | epoch 87 (best 37) |
| date2 | 890 | 0.519 | 0.282 | 0.725 | 0.825 | 0.526 | 0.001 | epoch 85 (best 35) |
| **mean** | | **0.516** | **0.294** | **0.772** | **0.848** | **0.437** | **0.004** | |

- **Most of the drop is on rare classes.** Holding out whole capture dates drops mAP50 from 0.88 to about 0.52. OtherVehicle collapses (102 training boxes, spread across dates) and Bicycle halves. People and cars fall less, from about 0.93/0.95 to 0.77/0.85.
- **The folds agree closely** (0.507-0.521), so 0.52 is a stable honest number for YOLO26s.
- **Vertical flips hurt** (`flipud=0.5`, hue/saturation jitter off; runs named `…-flipud-ignore-s0`, but their `ignore` greyed nothing). Our scorer, held-out dates: mAP50 0.506/0.499/0.536 → 0.515/0.413/0.490 (mean 0.514 → 0.473). Person AP50 is flat (0.787 → 0.795), Bicycle drops (0.429 → 0.299, date1 0.355 → 0.034), MONET test drops (0.223 → 0.178). One seed, but no fold gains more than 0.01. Scores: `research/reports/scores_2026-12-01.json`.

### Cross-domain, preliminary (30 Nov; `thermal-score-prelim`, seed 0, AP only)

These four runs have no HIT validation dumps, so there are no frozen-threshold numbers (recall, false alarms) yet.

| Model (trained on) | MONET test mAP50 [95% CI] | MONET Person AP50 | BIRDSAI dev Person AP50 | BIRDSAI dev AP25 | BIRDSAI people found by any box (IoU ≥ 0.25, score ≥ 0.05) |
|---|---|---|---|---|---|
| YOLO26n (HIT) | 0.131 [0.102-0.189] | 0.198 | 0.005 | 0.022 | n/a |
| YOLO26s (HIT) | 0.163 [0.041-0.274] | 0.230 | 0.002 | 0.008 | 10.7% |
| RF-DETR-S (HIT) | 0.456 [0.310-0.547] | 0.389 | 0.025 | 0.036 | 61.2% |
| YOLO26s (HIT+MONET) | 0.864 (in-domain) | 0.772 | 0.001 | 0.002 | 5.2% |

- **RF-DETR generalises much better than YOLO.** It scores roughly 3x YOLO26s on MONET test, which neither model trained on.
- **No model works on BIRDSAI dev yet.** A Kaggle check (`birdsai-check`) looked at 12 dev frames by eye and found the labels on the people. *Corrected 22 Dec: this line used to say the check confirmed the dev labels, but its automatic part measured no dev boxes (n=0). The [22 Dec study](#22-dec-why-people-are-missed-on-birdsai-thermal-birdsai-why) measured 1,156 of them: they are in the right place but drawn looser than HIT-UAV's.* The YOLO models barely put a box near BIRDSAI people. RF-DETR finds 61% of them, but scores them below many false positives.
- **MONET did not transfer.** HIT+MONET is excellent on MONET test (in-domain), but on BIRDSAI it is no better than HIT-only.
- **Test-time intensity changes don't rescue it.** Stretch and CLAHE change little. Inverting polarity drops every model to zero, so the models depend on white-hot imagery.
- **Fold models (full `thermal-score`, 30 Nov):**
  - **Scorer agrees with Ultralytics.** Our scorer gives the YOLO26s date folds 0.506, 0.499 and 0.536 mAP50 on their held-out dates. Ultralytics reported 0.507, 0.521 and 0.519.
  - **Cross-domain scores are low:** 0.21-0.23 on MONET test, and 0.001-0.011 Person AP50 on BIRDSAI dev.
  - **A frozen threshold doesn't carry over to a new date.** The threshold is set for precision ≥ 0.9 on each fold's validation date, and it lands at 0.47-0.75. At that threshold, Person recall on the held-out dates swings from 0.65 to 0.10 to 0.27.
  - **The fold CIs are too narrow to trust.** Each fold's test set has only 3 capture dates, so the date-cluster bootstrap resamples just 3 clusters.
- **Scorer fix:** RF-DETR sometimes returns class id 4 (its extra "no class" slot) on low-score boxes. `score.py` now drops it.

### BIRDSAI: with and without animals (2 Dec, `thermal-score-birdsai`, Person AP50 on BIRDSAI dev)

In BIRDSAI dev, all 1,261 scored people are in the 2,754 frames without animals; the 1,325 animal frames hold no people. So animal frames can only add false positives.

| Model (trained on) | All frames | Animal-free frames only | All frames, Person boxes on animals removed |
|---|---|---|---|
| RF-DETR-S (HIT) | 0.025 | **0.155** | 0.113 |
| RF-DETR-M, 960 (HIT + MONET) | 0.004 | 0.062 | 0.031 |
| YOLO26n (HIT) | 0.005 | 0.029 | 0.015 |
| YOLO26s (HIT) | 0.002 | 0.015 | 0.013 |
| YOLO26s date0 (HIT) | 0.007 | 0.022 | 0.017 |
| YOLO26s date0 (HIT + every 20th MONET frame) | 0.004 | 0.023 | 0.013 |
| YOLO26s (HIT + MONET) | 0.001 | 0.015 | 0.005 |

- **Animals cost a lot:** they cut RF-DETR-S's score about 6x. The models read any warm, person-sized blob as a person.
- **Animals are not the whole story:** even on animal-free frames the best score is 0.155. People in these frames are missed or out-ranked by background false positives.
- **Inverted polarity is near zero in every view**, so the models depend on white-hot people.
- **Next step:** add animal hard negatives to training. They could come from some BIRDSAI TrainReal sequences, with the dev set re-cut from the others so the two never overlap, or from another thermal animal dataset. BIRDSAI TestReal stays untouched either way.

## 3 to 10 Dec: model pick, deploy model, export and tracking

All numbers in this part are from our scorer unless marked "Ultralytics". Fold models were scored on their held-out HIT-UAV dates, MONET test and BIRDSAI dev. Person-on-animal false alarms are counted on `birdsai_devB` (BIRDSAI dev minus the sequences used as animal negatives) at each model's frozen threshold, per 100 animal frames. Every run below has its notebook, log and result files in [notebooks/](../notebooks/README.md).

### Small MONET mix, seed 1, and P2 + mix (5 Dec, `thermal-score-mix2`)

Scores: `research/reports/scores_2026-12-05_mix2.json`.

| Run (640 px, HIT + every 20th MONET frame) | Fold | HIT mAP50 | Person AP50 | Person recall at 0.1 FPPI | MONET mAP50 | Person on animals /100 |
|---|---|---|---|---|---|---|
| YOLO26s, seed 1 | date0 | 0.517 | 0.820 | 0.52 | 0.780 | 96 |
| YOLO26s, seed 1 | date1 | 0.469 | 0.794 | 0.39 | 0.691 | 17 |
| YOLO26s, seed 1 | date2 | 0.513 | 0.717 | 0.36 | 0.804 | 45 |
| YOLO26s-P2, seed 0 | date0 | 0.529 | 0.850 | 0.61 | 0.830 | 94 |
| YOLO26s-P2, seed 0 | date1 | 0.520 | 0.820 | 0.41 | 0.794 | 19 |
| YOLO26s-P2, seed 0 | date2 | 0.521 | 0.722 | 0.32 | 0.787 | 42 |

- **The small mix stays flat overall.** 2-seed means 0.526/0.478/0.499 (mean 0.501) vs plain 0.507/0.469/0.525 (0.500). Person AP50 is better on 2 of 3 folds (0.846/0.809/0.718 vs 0.807/0.801/0.735).
- **P2 + mix looked like a gain on one seed** (mean 0.523, the best of any YOLO recipe). Three seeds later showed it was a lucky seed (see the 3-seed section below).

### Error gallery (6 Dec, `thermal-error-gallery`)

Where YOLO26s-P2 + mix (date0, seed 0) fails, as image sheets plus counts: [research/reports/error_gallery/error_gallery.md](../research/reports/error_gallery/error_gallery.md). Threshold 0.565 (HIT val precision ≥ 0.9).

- 1,737 of 5,583 held-out people missed (31%). People under 12 px are missed most often (54% at 8–12 px), but most misses are 12 px or larger, and many score just under the threshold.
- Day people in this fold are few (149) and seen from 110–130 m; 77% are missed. Night misses are 30%.
- 947 of 1,176 BIRDSAI Person false alarms sit on animals.

### Animal hard negatives (7 Dec, `thermal-score-animalneg`)

`+animalneg` adds BIRDSAI TrainReal frames from half the animal-only sequences as negatives (no boxes). The other half, plus all people sequences, form `birdsai_devB`. Scores: `research/reports/scores_2026-12-07_animalneg.json`.

| Run | HIT mAP50 | Person on animals /100 (`birdsai_devB`) | BIRDSAI devB Person AP50 |
|---|---|---|---|
| YOLO26s + mix, date0, seeds 0 / 1 | 0.535 / 0.517 | 104 / 96 | 0.004 / 0.003 |
| same + animal negatives, seeds 0 / 1 | 0.530 / 0.522 | **42 / 32** | 0.001 / 0.002 |
| RF-DETR-S, official split, + animal negatives | 0.880 (official, in-domain) | 316 | 0.006 |

- **For YOLO, animal negatives cut person-on-animal false alarms by about 60%** with no cost on HIT-UAV. They find no more BIRDSAI people.
- **For RF-DETR-S they do not help**: 316 false alarms per 100 animal frames, and Person AP50 falls from 0.028 to 0.006.
- Not in the final recipe: the gain is on one confuser at one site, and the BIRDSAI animal frames are part of the held-out test domain.

### Model pick (10 Dec, `thermal-score-pick`)

Three candidates, all trained on HIT + every 20th MONET frame, on the three date folds. Scores: `research/reports/scores_2026-12-10_pick.json`.

| Model | Fold | HIT mAP50 | mAP50-95 | Person | Car | Bicycle | Person recall at 0.1 FPPI | MONET mAP50 | Person on animals /100 |
|---|---|---|---|---|---|---|---|---|---|
| RF-DETR-S, seed 0 | date0 | 0.647 | 0.360 | 0.912 | 0.905 | 0.646 | 0.55 | 0.745 | 263 |
| | date1 | 0.604 | 0.376 | 0.879 | 0.909 | 0.580 | 0.57 | 0.737 | 162 |
| | date2 | 0.634 | 0.350 | 0.815 | 0.910 | 0.769 | 0.37 | 0.710 | 223 |
| YOLO26n, seed 0 | date0 | 0.494 | 0.269 | 0.851 | 0.813 | 0.310 | 0.57 | 0.708 | 50 |
| | date1 | 0.469 | 0.269 | 0.808 | 0.840 | 0.225 | 0.43 | 0.717 | 31 |
| | date2 | 0.523 | 0.268 | 0.728 | 0.797 | 0.567 | 0.33 | 0.725 | 35 |
| YOLO26s-P2, seed 1 | date0 | 0.516 | 0.286 | 0.871 | 0.800 | 0.380 | 0.59 | 0.775 | 134 |
| | date1 | 0.489 | 0.293 | 0.828 | 0.852 | 0.271 | 0.47 | 0.768 | 48 |
| | date2 | 0.495 | 0.246 | 0.714 | 0.798 | 0.467 | 0.28 | 0.726 | 65 |

Fold means: RF-DETR-S 0.628 mAP50 (0.362 mAP50-95), YOLO26n 0.495 (0.269), YOLO26s-P2 seed 1 0.500 (0.275).

- **RF-DETR-S is clearly the most accurate**: +0.12 mAP50 over the YOLO models, far beyond seed noise, and the best Bicycle scores by a wide margin. It is also the slowest (47 ms per frame on a T4) and calls animals Person 3–4x as often.
- **YOLO26n is within 0.01 of YOLO26s-P2 on HIT-UAV** and has the fewest animal false alarms, but is lower on MONET.
- **Pick: YOLO26s-P2 + mix** for real-time decision support: best on MONET (new scenery), far fewer false alarms than RF-DETR-S, about 5 ms with TensorRT. RF-DETR-S is the accuracy ceiling and the Apache-2.0 option. The README explains the pick: [Models tested and the one we chose](../README.md#models-tested-and-the-one-we-chose).

### Three seeds of the pick (10 Dec, `thermal-score-p2seeds`)

YOLO26s-P2 + mix, seeds 0, 1 and 2 on every fold. Scores: `research/reports/scores_2026-12-10_p2seeds.json`.

| Seed | date0 | date1 | date2 | Mean | MONET mAP50 (mean) | Person on animals /100 (mean) |
|---|---|---|---|---|---|---|
| 0 | 0.529 | 0.520 | 0.521 | 0.523 | 0.804 | 52 |
| 1 | 0.516 | 0.489 | 0.495 | 0.500 | 0.756 | 82 |
| 2 | 0.515 | 0.441 | 0.540 | 0.499 | 0.755 | 48 |
| **Fold mean** | **0.520** | **0.483** | **0.519** | **0.507 ± 0.014** | **0.772** | **61** |

- **Level with plain YOLO26s on HIT-UAV** (0.500, 2 seeds). Seed 0's 0.523 was the best of three. The spread across seeds on one fold reaches 0.08 (date1: 0.520 vs 0.441).
- Person AP50 by fold, 3-seed mean: 0.854/0.815/0.731 (plain: 0.807/0.801/0.735). Person recall at 0.1 FPPI: 0.56/0.43/0.32.
- The pick stands on MONET, false alarms and speed, not on HIT-UAV accuracy.

### Export and latency on a T4 (9 Dec, `thermal-export`)

Batch 1, 640 px, official test split. Full table: [research/reports/export_latency_2026-12-10.md](../research/reports/export_latency_2026-12-10.md). The first run (7 Dec) crashed after a mid-run onnxruntime-gpu swap; the re-run pins `onnxruntime==1.30.0`.

| Model | PyTorch FP32 | ONNX Runtime GPU | TensorRT FP16 | ONNX Runtime CPU (4 cores) | mAP50: PyTorch → TensorRT |
|---|---|---|---|---|---|
| YOLO26n | 11.1 ms | 7.8 ms | **4.3 ms** | 49 ms | 0.880 → 0.871 |
| YOLO26s | 11.7 ms | 15.2 ms | 5.1 ms | 135 ms | 0.881 → 0.870 |
| RF-DETR-S | 47.0 ms | 40.4 ms (forward only) | not built | 636 ms (forward only) | – |

End-to-end median (pre-processing, model, post-processing). Exporting costs about 0.01 mAP50. The P2 model was not in this run. The backend measures it on an RTX 3050 laptop instead: 8.4 ms forward and 14.2 ms end-to-end with TensorRT FP16 ([docs/backend_benchmarks.md](backend_benchmarks.md)).

### Tracking and alert rule (7 Dec, `thermal-track`)

ByteTrack on YOLO26s-P2 + mix (date0, seed 0) detections at score ≥ 0.1, over the raw MONET test videos and six BIRDSAI TrainReal sequences, at an assumed 30 fps. A track raises an alert once it scores ≥ t in N of its last M frames. Full table: [research/reports/tracking_2026-12-10.md](../research/reports/tracking_2026-12-10.md).

| Data, t = 0.40 | Rule | Person recall | False alerts / min | People tracks alerted | Median time to alert |
|---|---|---|---|---|---|
| MONET test | detector only | 0.627 | – | – | – |
| | 1 of 2 | 0.500 | 22.4 | 89 / 100 | 6 frames |
| | **5 of 10** | 0.359 | **6.2** | 81 / 100 | 18 frames |
| | 10 of 20 | 0.252 | 3.7 | 78 / 100 | 26 frames |
| BIRDSAI | detector only | 0.019 | – | – | – |
| | 5 of 10 | 0.003 | 38.6 (32.3 on animals) | 3 / 9 | 1,337 frames |

- **5-of-10 at 0.40 is the default alert rule**: it cuts false alerts 3.6x against 1-of-2 and still alerts on 81 of 100 people tracks within about 0.6 s.
- **On BIRDSAI the rule cannot help**: the detector finds almost no one, and most false alerts are animals.

### Merging alerts across tracker ID switches (11 Dec, `thermal-track-merge`)

At the default rule (5 of 10 at 0.40) MONET test raised 555 alert events in 4 minutes for 81 alerted people, about 6.6 per person, mostly because ByteTrack gives a person a new ID after losing them for a moment. The merge rule: a track confirmed within `merge_frames` of where an alerted track was lost, with its centre within `merge_dist` x that track's box size, continues the old alert. Tracks still visible are never merged into, so people walking side by side keep separate alerts. Re-scored on CPU from `thermal-track`'s saved tracks. Full grid: [research/reports/alert_merge_2026-12-11.md](../research/reports/alert_merge_2026-12-11.md).

| MONET test | Alert events | False alerts / min | People with an alert box | People with their own alert event |
|---|---|---|---|---|
| No merging | 555 | 6.2 | 81 / 100 | 80 |
| 30 frames, 1 box size | 364 (−34%) | 4.2 | 81 | 80 |
| **60 frames, 1 box size (backend default)** | **348 (−37%)** | **3.7** | 81 | **80** |
| 60 frames, 2 box sizes | 213 (−62%) | 3.0 | 81 | 73 |
| 90 frames, 3 box sizes | 163 (−71%) | 2.5 | 81 | 71 |

- **One box size is the safe setting:** wider merges cut more alerts but take away 6–9 people's own alert by merging them into a neighbour's.
- **Still about 4 alerts per person** at the default: the rest are not short ID switches (longer losses, or new tracks far from the old box).
- **BIRDSAI:** 164 → 110 events, but one of the only 3 alerted people loses their own alert at every merge setting. With 3 people the number is too small to judge.

### Deploy model (10 Dec, `thermal-yolo26s-p2-hitmonet20-s0`)

The picked recipe, YOLO26s-P2 + every 20th MONET frame, seed 0, retrained on the **official** train split (all capture dates), because a served model should see every date. Its held-out-date accuracy is the 3-seed fold result above; the official test split is the only score it can have, and it is in-domain.

| Official test split (Ultralytics) | mAP50 | mAP50-95 | Person | Car | Bicycle | OtherVehicle |
|---|---|---|---|---|---|---|
| YOLO26s-P2 + every 20th MONET frame, seed 0 | 0.877 | 0.576 | 0.925 | 0.978 | 0.921 | 0.685 |

The same as the other official-split models (0.879–0.887): the split cannot tell them apart. Trained 100 epochs on 2x T4; 13.9 ms per image in the training run's own test pass (PyTorch, T4).

Exported to ONNX with `backend/scripts/export_model.py` (38.6 MB). The backend's tests check its boxes against Ultralytics `predict`. Weights: GitHub release [`weights-2026-12-10`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-10); details: [models/MODEL_CARD.md](../models/MODEL_CARD.md).

### Demo clips (10 Dec, `thermal-demo-clips`)

`research/eval/track_alerts.py` with `MODE = "clips"` renders four held-out sequences to mp4 for the backend demo: MONET `dirtroad_02` and `runway_11`, one BIRDSAI sequence with people and one with only animals. Played through the backend in real time with TensorRT FP16 (30 fps, no dropped frames), the deploy model raised 88 alerts on the 30 s MONET clip, 0 on the BIRDSAI clip with people (it finds none of them) and 60 on the animals-only clip (all false). The clips are not in git (`data/videos/`).

### Backend (10 Dec, local)

The FastAPI backend was built and tested on a local RTX 3050 laptop (the only work not done on Kaggle). Its plan, API reference and speed are in [development_plan_for_backend.md](development_plan_for_backend.md), [backend.md](backend.md) and [backend_benchmarks.md](backend_benchmarks.md).

## 12 Dec: the one-time BIRDSAI TestReal score (`eval-birdsai-final`, `thermal-score-final`)

BIRDSAI TestReal had never been scored, and no decision had used it. (*Corrected 22 Dec: this used to say "or looked at", but `birdsai-check` had compared pixel brightness inside 236 of its labels, and `thermal-domain-stats` had computed its image statistics.*) With every decision made, `thermal_eval.py` ran once with `FINAL = True` (TestReal only, plain frames) for the deployed model and the three date0 pick candidates, and `score.py` scored the dumps (`research/reports/scores_2026-12-12_final.json`). 2,140 frames, 2,158 people, 1,184 frames with animals; 95% intervals bootstrapped over the 16 test sequences. Each model's threshold is the lowest score at which its own HIT-UAV val precision is at least 0.9, fixed before TestReal was seen.

| Model | Person AP50 [95% CI] | AP25 | AP50-95 | Recall at threshold | Recall at 1 false alarm/frame | False alarms /100 frames | Person on animal /100 animal frames |
|---|---|---|---|---|---|---|---|
| YOLO26s-P2 + mix, all dates (deployed) | 0.002 [0.000–0.004] | 0.163 | 0.000 | 0.034 | 0.028 | 166 | 143 |
| YOLO26s-P2 + mix, date0 | 0.020 [0.000–0.040] | 0.236 | 0.004 | 0.095 | 0.100 | 89 | 80 |
| YOLO26n + mix, date0 | 0.013 [0.000–0.025] | 0.247 | 0.002 | 0.061 | 0.086 | 91 | 48 |
| RF-DETR-S + mix, date0 | 0.052 [0.001–0.082] | 0.461 | 0.010 | 0.173 | 0.184 | 89 | 82 |

Person AP50 by animal split (scorer's `person_ap50_animal_split`):

| Model | All frames | Frames without animals (956 frames, 569 people) | Frames with animals (1,184 frames, 1,589 people) | Animals hidden |
|---|---|---|---|---|
| Deployed | 0.002 | 0.002 | 0.002 | 0.003 |
| YOLO26s-P2, date0 | 0.020 | 0.007 | 0.025 | 0.025 |
| YOLO26n, date0 | 0.013 | 0.009 | 0.015 | 0.018 |
| RF-DETR-S, date0 | 0.052 | 0.044 | 0.061 | 0.062 |

- **Nothing works at this site**, as BIRDSAI dev predicted. The best model, RF-DETR-S, finds about 1 person in 6 at its threshold; the deployed model finds 3%.
- **Animals are not the main cause on TestReal.** Unlike dev, people and animals share frames here (1,589 of 2,158 people). Hiding the animals moves AP50 by at most 0.01.
- **Box placement is.** Person AP at 0.25 overlap is 0.16–0.46, ten to a hundred times AP50: many detections sit on or near a person but do not overlap the labelled box enough. The next study is box sizes, BIRDSAI labels against HIT-UAV's, before any SAHI or upscaling work ([done on dev, 22 Dec](#22-dec-why-people-are-missed-on-birdsai-thermal-birdsai-why): there, box placement comes second to low contrast).
- **The deployed model is the weakest here** (0.002 vs 0.020 for the same recipe on the date0 fold, with a lower threshold, 0.37, and twice the false alarms). Both are near zero and the difference is under the 0.05 noise rule, so this does not change the pick; it is one more reason not to claim field use.
- The ranking matches dev: RF-DETR-S first, then YOLO26s-P2 and YOLO26n. Dev was a fair proxy for the test split.

## 22 Dec: alert rule at Raspberry Pi speed (`thermal-track-pi`)

The default rule and tracker were tuned at 30 fps. A Raspberry Pi 5 should reach about 8, so both were tuned again for the small model on every 4th frame of MONET test (7.5 fps). Report, method and limits: [research/reports/alerts_pi_2026-12-22.md](../research/reports/alerts_pi_2026-12-22.md).

| Setting at 7.5 fps | People alerted | False alerts/min | Median time to alert |
|---|---|---|---|
| Backend defaults | 25.9% | 1.3 | 3.3 s |
| Picked by the rule fixed before the run: 1 of 1 at 0.50, looser track matching | 72.9% | 16.0 | 0.8 s |
| **`raspberry-pi.env`: 3 of 6 at 0.50, same tracker** (chosen after the run, for fewer false alerts) | **60.8%** | 5.7 | 1.6 s |

- The tracker lost people between frames: `MATCH_THRESH=0.95` and `FUSE_SCORE=false` alone double the people alerted (53.0% with 5 of 10 at 0.40).
- Tuned on MONET test, so not a held-out result; picking on one sequence and scoring on the other gives the same conclusion.
- 3 of 6 alerts on 66.9% of people at 10 fps and 42.9% at 5 fps, so it needs the Pi to keep up.

## 22 Dec: why people are missed on BIRDSAI (`thermal-birdsai-why`)

BIRDSAI dev only, animal-free frames, date0 models with the MONET mix; TestReal not opened. Report with all tables, a picture and limits: [research/reports/birdsai_study_2026-12-22.md](../research/reports/birdsai_study_2026-12-22.md).

| Person AP50 on BIRDSAI dev, animal-free frames | YOLO26s-P2 | RF-DETR-S |
|---|---|---|
| Original frames | 0.013 | 0.118 |
| Contrast matched to HIT-UAV | 0.027 | 0.172 |
| Light blur | 0.105 | 0.133 |
| 2x zoom | 0.004 | 0.080 |
| People with no Person box nearby, original → contrast matched | 79% → 55% | 47% → 28% |

- **Low contrast is the largest cause measured.** People are 51 grey levels warmer than their surroundings, against 105 on HIT-UAV and 101 on MONET.
- **Loose labels come second.** A person's warm spot fills 59% x 66% of a BIRDSAI label and 75% x 81% of a HIT-UAV one, so tight boxes miss the 0.5 overlap.
- **Size is not the general cause:** people are as large as in HIT-UAV, except in one sequence (9 x 9 px), and zoom does not help.
- **Nothing here is switched on.** Contrast matching lowers MONET Person AP50 (0.758 → 0.720 and 0.691 → 0.579), and 0.17 is still unusable. Training on low-contrast images was tried next and did not help ([below](#23-dec-training-on-low-contrast-images-thermal-score-lowcon)).
- One seed per model and six sequences with people, three of which hold 85% of those measured.

## 23 Dec: training on low-contrast images (`thermal-score-lowcon`)

YOLO26s-P2 + MONET mix, fold date0, seed 0, plus a copy of every training image with 30-80% of its contrast (`+lowcon`, half the epochs, so the same number of steps). Rule fixed before the run: it helps if BIRDSAI dev Person AP50 on animal-free frames is above 0.072. Scores: `research/reports/scores_2026-12-23_lowcon.json`; details: [report](../research/reports/birdsai_study_2026-12-22.md#follow-up-training-on-low-contrast-images-23-dec).

| | `+lowcon` | Same recipe without, seeds 0 / 1 / 2 |
|---|---|---|
| BIRDSAI dev Person AP50, animal-free | **0.024** | 0.013 / 0.022 / 0.018 |
| People with no Person box nearby | 78% | 79% / 65% / 72% |
| HIT-UAV mAP50 (held-out date) | 0.499 | 0.529 / 0.516 / 0.515 |
| MONET Person AP50 | 0.699 | 0.758 / 0.695 / 0.691 |

- **It did not pass.** The result is inside the seed noise, so low contrast alone does not explain the failure. Not used.
- One seed, one fold, YOLO only.
