# Experiment log

The full record behind the summary in the [README](../README.md). Numbers marked "Ultralytics" come from the training run's own test pass; "our scorer" means `research/eval/score.py`, which scores every model family the same way. Raw scorer outputs are in `research/reports/scores_*.json`.

## Run-by-run status (2 Dec 2026)

| Step | State |
|---|---|
| Data checked, pinned and analysed (`research/reports/data_analysis.md`) | Done |
| MONET + BIRDSAI prep (`thermal-extra-data` v3, Kaggle CPU) | Done (`DATA.md`) |
| Baselines on the official split: YOLO26s, YOLO26n, RF-DETR-S, YOLO26s on HIT+MONET | Done (see Results) |
| Date-disjoint folds, YOLO26s on folds date0-2 | Done |
| Shared evaluator (prediction dumps + `research/eval/score.py`) | Done; first full scoring 30 Nov |
| Next-steps review (`research/reports/next_steps_review.md`, Fable 5.2) | Done; two-week plan in progress |
| RF-DETR-M, 960 px, HIT+MONET (plan headline model) | Seed 0 done: 0.879 mAP50 official test (best epoch 20, early-stopped ~35, 6.2 h on 2x T4). Cross-domain (our scorer, Person AP50): MONET test 0.837 (MONET was in its training data), BIRDSAI dev 0.004. Every model so far scores ≤ 0.03 on BIRDSAI |
| YOLO26m | On hold (the review recommends the date-disjoint split instead) |
| DontCare ignore regions + grey-image augmentation (`research/reports/replication_review.md`) | `flipud` tested: it hurts (see the date folds). The first `ignore` greyed nothing, now fixed (HIT-UAV's COCO files use the key `annotation`). `ignore`-only folds (148 greyed), our scorer: 0.480/0.444/0.524 vs plain 2-seed means 0.507/0.469/0.525. No gain; Bicycle drops. Dropped |
| Resolution probe, fold date0: YOLO26s at 960 and 1280, `yolo26s-p2` at 640 | 960 and 1280 done: 0.509 and 0.515 vs 0.507 at 640 (Ultralytics, date0); Person AP50 0.797 → 0.802 → 0.855. P2 at 640: 0.511 (Person 0.834). Our scorer: 640 0.506, 960 0.504, 1280 0.511, P2 0.505; Person recall at 0.1 false alarms per image 0.48 → 0.54/0.53/0.58. Helps people, not overall mAP |
| Seed spread: plain folds at seed 1 | Our scorer, seed 0 vs 1: date0 0.506/0.508, date1 0.499/0.439, date2 0.536/0.514. date1 and date2 swing 0.02–0.06, mostly Bicycle (137 test boxes on date1), so one-seed differences under ~0.05 are noise |
| Data-mix probe, fold date0, 960 px: HIT + every 20th MONET frame (`data=hitmonet20`, 219 frames) vs HIT-only | Our scorer: 0.528 vs 0.504 (Person 0.865 vs 0.816; MONET Person 0.730 vs 0.426). 1:1 arm (`hitmonet2`), our scorer: 0.500 (Car 0.76 vs 0.79; MONET Person 0.855), so more MONET buys MONET accuracy at HIT-UAV's cost; keep the small dose. At 640 on all three folds (our scorer, seed 0): mAP50 0.535/0.486/0.485 vs plain 2-seed means 0.507/0.469/0.525 (mean 0.502 vs 0.500); Person AP50 0.872/0.823/0.718 vs 0.807/0.801/0.735; Person recall at 0.1 FPPI 0.57/0.48/0.31 vs 0.49/0.36/0.34; MONET Person 0.60–0.71 vs 0.28–0.38. So: better for people on 2 of 3 folds, overall flat. Seed 1 and P2 + mix queued (`thermal-score-mix2`); pretrain-then-fine-tune arm not built |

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
- **No model works on BIRDSAI dev yet.** A Kaggle check (`birdsai-check`) confirmed the labels sit on the people in the frames, so this is a real failure, not a data bug. The YOLO models barely put a box near BIRDSAI people. RF-DETR finds 61% of them, but scores them below many false positives.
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
