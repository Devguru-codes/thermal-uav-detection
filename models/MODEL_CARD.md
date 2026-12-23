# Model card: YOLO26s-P2 + small MONET mix (thermal person and vehicle detector)

The model the backend serves. Research behind it: [README](../README.md), [EXPERIMENTS](../docs/EXPERIMENTS.md), [error gallery](../research/reports/error_gallery/error_gallery.md).

## Model

| Item | Value |
|---|---|
| Architecture | Ultralytics YOLO26s with an extra P2 (stride-4) detection head for small objects; standard head, so NMS is applied after the model |
| Input | One 640x640 frame (letterboxed), 3 channels; thermal frames are grey, white-hot, replicated to 3 channels |
| Output | Boxes for Person, Car, Bicycle, OtherVehicle |
| Files | `yolo26s-p2-hitmonet20-s0.pt` (Ultralytics weights) and `yolo26s-p2-hitmonet20-s0.onnx` (what the backend runs); checksums in [manifest.json](manifest.json); download from the [`weights-2026-12-10` release](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-10) with `python models/download.py` |
| Training run | Kaggle notebook `thermal-yolo26s-p2-hitmonet20-s0`: HIT-UAV official train split plus every 20th MONET training frame, 100 epochs, seed 0, `ultralytics==8.4.221` |
| Licence | AGPL-3.0 (Ultralytics). Code in this repo is AGPL-3.0 too |

## Intended use

Decision support for a human operator watching thermal drone video: it flags people (and draws vehicles) so the operator can confirm or dismiss. Alerts come from tracks confirmed over several frames (5-of-10 at score 0.40 by default), not from single detections.

**Not for:** identifying who someone is, any automatic action or targeting, or use at a new site without first measuring it there (see below).

## Training data

| Dataset | Use | Licence |
|---|---|---|
| HIT-UAV (2,898 images, 640x512, 60–130 m, day and night, urban) | Train / val (official split) | CC BY 4.0 |
| MONET (rural roads and runways, 20–130 m) | Every 20th training frame added | CC BY 4.0 |
| BIRDSAI (night, African reserves, people and animals) | Never trained on; held-out test only | CDLA-Permissive-1.0 |

## How well it works

Picked over YOLO26n and RF-DETR-S on the three held-out-date folds; numbers are means over the folds and, for this model, over three seeds.

| Test | Metric | Result |
|---|---|---|
| HIT-UAV, capture dates never seen in training | mAP50 (4 classes) | 0.507 ± 0.014 |
| Same | Person AP50 | 0.80 |
| MONET test (new scenery; MONET frames in training) | mAP50 | 0.772 |
| BIRDSAI TestReal (new site, camera and country; night; scored once, 12 Dec) | Person AP50 [95% CI] / recall at threshold | 0.002 [0.000–0.004] / 0.034 — **does not work** |
| BIRDSAI animals | Person false alarms per 100 animal frames | dev (`birdsai_devB`, fold models): 61 (RF-DETR-S: 216); TestReal (this model): 143 |
| HIT-UAV official test split (neighbouring frames of training flights; optimistic) | mAP50 / Person AP50 | 0.877 / 0.925 (this exact model) |

Tracking with the default alert rule on MONET test: 81 of 100 people tracks raised an alert; 6.2 false alerts per minute ([tracking report](../research/reports/tracking_2026-12-10.md)).

Speed on an RTX 3050 laptop GPU with TensorRT FP16: 8.4 ms per forward pass, 14 ms with pre- and post-processing, 30 fps real time with 32 ms p95 latency ([benchmarks](../docs/backend_benchmarks.md)).

## Where it fails

- **New sites.** Accuracy measured on HIT-UAV's own split (0.88) is optimistic; on unseen capture dates it drops to about 0.51, and at a new site (BIRDSAI TestReal) it finds 3% of people, with 166 false alarms per 100 frames. A [study](../research/reports/birdsai_study_2026-12-22.md) of the same recipe on BIRDSAI's dev split found that people there stand out half as much as in the training data, but training on low-contrast images did not help.
- **Animals.** Warm animals are called Person, which floods the operator with false alerts in wildlife areas.
- **Night and small people.** About a third of people are missed on held-out dates, mostly at night; people under about 12 px are rarely found.
- **Rare classes.** Bicycle and OtherVehicle have few training boxes and score near zero on unseen dates.
- **Black-hot or inverted imagery.** Inverting polarity drops every model to zero; the input must be white-hot.
- **Duplicate alerts.** An alert belongs to a track; when the tracker switches a person's ID, the operator sees a second alert.

## Responsible use

Keep a human in the loop: every alert needs an operator's confirm or dismiss, and the backend records both (with time to decide) so the false-alarm rate at a site can be measured. Measure on footage from the deployment site before relying on it. The backend stores only alert snapshots, not full video.
