# Kaggle notebooks

All 121 notebooks from this project that finished on Kaggle (30 Nov – 23 Dec 2026), pulled with `kaggle kernels pull` (the exact code that ran) and their metadata. Each `output/` folder holds the run's log as plain text (progress-bar redraws removed) and its small result files: test metrics, `results.csv`, `stats.json`, `scores.json`, latency or tracking tables. Weights, videos and prediction dumps are not archived; released weights are in [models/](../models/README.md).

The notebooks are private on Kaggle, so their Kaggle links will not open for others. Rebuild them from this repo with `research/kaggle/make_kernels.py`. What each run found: [docs/EXPERIMENTS.md](../docs/EXPERIMENTS.md).

## Data preparation and analysis (3)

| Notebook | Notes |
|---|---|
| [`hituav-data-analysis`](hituav-data-analysis/) | HIT-UAV statistics, figures, date folds |
| [`thermal-domain-stats`](thermal-domain-stats/) | MONET and BIRDSAI statistics |
| [`thermal-extra-data`](thermal-extra-data/) | builds MONET and BIRDSAI (CPU) |

## Training (48)

| Notebook | Notes |
|---|---|
| [`hituav-rfdetr-s-animalneg-s0`](hituav-rfdetr-s-animalneg-s0/) | weights not released (Kaggle output only) |
| [`hituav-rfdetr-s-s0`](hituav-rfdetr-s-s0/) | weights: [`hituav-rfdetr-s-s0.pth`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26n-s0`](hituav-yolo26n-s0/) | weights: [`hituav-yolo26n-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-baseline`](hituav-yolo26s-baseline/) | weights: [`hituav-yolo26s-baseline.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-1280-s0`](hituav-yolo26s-date0-1280-s0/) | weights: [`hituav-yolo26s-date0-1280-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-960-s0`](hituav-yolo26s-date0-960-s0/) | weights: [`hituav-yolo26s-date0-960-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-flipud-ignore-s0`](hituav-yolo26s-date0-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date0-flipud-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-ignore-s0`](hituav-yolo26s-date0-ignore-s0/) | weights: [`hituav-yolo26s-date0-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-s0`](hituav-yolo26s-date0-s0/) | weights: [`hituav-yolo26s-date0-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date0-s1`](hituav-yolo26s-date0-s1/) | weights: [`hituav-yolo26s-date0-s1.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date1-flipud-ignore-s0`](hituav-yolo26s-date1-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date1-flipud-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date1-ignore-s0`](hituav-yolo26s-date1-ignore-s0/) | weights: [`hituav-yolo26s-date1-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date1-s0`](hituav-yolo26s-date1-s0/) | weights: [`hituav-yolo26s-date1-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date1-s1`](hituav-yolo26s-date1-s1/) | weights: [`hituav-yolo26s-date1-s1.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date2-flipud-ignore-s0`](hituav-yolo26s-date2-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date2-flipud-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date2-ignore-s0`](hituav-yolo26s-date2-ignore-s0/) | weights: [`hituav-yolo26s-date2-ignore-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date2-s0`](hituav-yolo26s-date2-s0/) | weights: [`hituav-yolo26s-date2-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-date2-s1`](hituav-yolo26s-date2-s1/) | weights: [`hituav-yolo26s-date2-s1.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`hituav-yolo26s-p2-date0-s0`](hituav-yolo26s-p2-date0-s0/) | weights: [`hituav-yolo26s-p2-date0-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-rfdetr-m-hitmonet-960-e50-s0`](thermal-rfdetr-m-hitmonet-960-e50-s0/) | weights: [`thermal-rfdetr-m-hitmonet-960-e50-s0.pth`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-rfdetr-s-hitmonet20-date0-s0`](thermal-rfdetr-s-hitmonet20-date0-s0/) | weights not released (Kaggle output only) |
| [`thermal-rfdetr-s-hitmonet20-date1-s0`](thermal-rfdetr-s-hitmonet20-date1-s0/) | weights not released (Kaggle output only) |
| [`thermal-rfdetr-s-hitmonet20-date2-s0`](thermal-rfdetr-s-hitmonet20-date2-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26n-hitmonet20-date0-s0`](thermal-yolo26n-hitmonet20-date0-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26n-hitmonet20-date1-s0`](thermal-yolo26n-hitmonet20-date1-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26n-hitmonet20-date2-s0`](thermal-yolo26n-hitmonet20-date2-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-hitmonet-s0`](thermal-yolo26s-hitmonet-s0/) | weights: [`thermal-yolo26s-hitmonet-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet2-date0-960-s0`](thermal-yolo26s-hitmonet2-date0-960-s0/) | weights: [`thermal-yolo26s-hitmonet2-date0-960-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet20-date0-960-s0`](thermal-yolo26s-hitmonet20-date0-960-s0/) | weights: [`thermal-yolo26s-hitmonet20-date0-960-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet20-date0-animalneg-s0`](thermal-yolo26s-hitmonet20-date0-animalneg-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-hitmonet20-date0-animalneg-s1`](thermal-yolo26s-hitmonet20-date0-animalneg-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-hitmonet20-date0-s0`](thermal-yolo26s-hitmonet20-date0-s0/) | weights: [`thermal-yolo26s-hitmonet20-date0-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet20-date0-s1`](thermal-yolo26s-hitmonet20-date0-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-hitmonet20-date1-s0`](thermal-yolo26s-hitmonet20-date1-s0/) | weights: [`thermal-yolo26s-hitmonet20-date1-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet20-date1-s1`](thermal-yolo26s-hitmonet20-date1-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-hitmonet20-date2-s0`](thermal-yolo26s-hitmonet20-date2-s0/) | weights: [`thermal-yolo26s-hitmonet20-date2-s0.pt`](../models/README.md) (`weights-2026-12-02`) |
| [`thermal-yolo26s-hitmonet20-date2-s1`](thermal-yolo26s-hitmonet20-date2-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0`](thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date0-s0`](thermal-yolo26s-p2-hitmonet20-date0-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date0-s1`](thermal-yolo26s-p2-hitmonet20-date0-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date0-s2`](thermal-yolo26s-p2-hitmonet20-date0-s2/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date1-s0`](thermal-yolo26s-p2-hitmonet20-date1-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date1-s1`](thermal-yolo26s-p2-hitmonet20-date1-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date1-s2`](thermal-yolo26s-p2-hitmonet20-date1-s2/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date2-s0`](thermal-yolo26s-p2-hitmonet20-date2-s0/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date2-s1`](thermal-yolo26s-p2-hitmonet20-date2-s1/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-date2-s2`](thermal-yolo26s-p2-hitmonet20-date2-s2/) | weights not released (Kaggle output only) |
| [`thermal-yolo26s-p2-hitmonet20-s0`](thermal-yolo26s-p2-hitmonet20-s0/) | **deployed model**; served as `yolo26s-p2-hitmonet20-s0.onnx` ([model card](../models/MODEL_CARD.md), `weights-2026-12-10`) |

## Cross-domain prediction dumps (45)

| Notebook | Notes |
|---|---|
| [`eval-birdsai-final`](eval-birdsai-final/) | **the one-time BIRDSAI TestReal dump** (`FINAL = True`): the deployed model and the three date0 pick candidates |
| [`eval-hituav-rfdetr-s-animalneg-s0`](eval-hituav-rfdetr-s-animalneg-s0/) | for `hituav-rfdetr-s-animalneg-s0` |
| [`eval-hituav-rfdetr-s-s0`](eval-hituav-rfdetr-s-s0/) | for `hituav-rfdetr-s-s0` |
| [`eval-hituav-yolo26n-s0`](eval-hituav-yolo26n-s0/) | for `hituav-yolo26n-s0` |
| [`eval-hituav-yolo26s-baseline`](eval-hituav-yolo26s-baseline/) | for `hituav-yolo26s-baseline` |
| [`eval-hituav-yolo26s-date0-1280-s0`](eval-hituav-yolo26s-date0-1280-s0/) | for `hituav-yolo26s-date0-1280-s0` |
| [`eval-hituav-yolo26s-date0-960-s0`](eval-hituav-yolo26s-date0-960-s0/) | for `hituav-yolo26s-date0-960-s0` |
| [`eval-hituav-yolo26s-date0-flipud-ignore-s0`](eval-hituav-yolo26s-date0-flipud-ignore-s0/) | for `hituav-yolo26s-date0-flipud-ignore-s0` |
| [`eval-hituav-yolo26s-date0-ignore-s0`](eval-hituav-yolo26s-date0-ignore-s0/) | for `hituav-yolo26s-date0-ignore-s0` |
| [`eval-hituav-yolo26s-date0-s0`](eval-hituav-yolo26s-date0-s0/) | for `hituav-yolo26s-date0-s0` |
| [`eval-hituav-yolo26s-date1-flipud-ignore-s0`](eval-hituav-yolo26s-date1-flipud-ignore-s0/) | for `hituav-yolo26s-date1-flipud-ignore-s0` |
| [`eval-hituav-yolo26s-date1-ignore-s0`](eval-hituav-yolo26s-date1-ignore-s0/) | for `hituav-yolo26s-date1-ignore-s0` |
| [`eval-hituav-yolo26s-date1-s0`](eval-hituav-yolo26s-date1-s0/) | for `hituav-yolo26s-date1-s0` |
| [`eval-hituav-yolo26s-date2-flipud-ignore-s0`](eval-hituav-yolo26s-date2-flipud-ignore-s0/) | for `hituav-yolo26s-date2-flipud-ignore-s0` |
| [`eval-hituav-yolo26s-date2-ignore-s0`](eval-hituav-yolo26s-date2-ignore-s0/) | for `hituav-yolo26s-date2-ignore-s0` |
| [`eval-hituav-yolo26s-date2-s0`](eval-hituav-yolo26s-date2-s0/) | for `hituav-yolo26s-date2-s0` |
| [`eval-hituav-yolo26s-p2-date0-s0`](eval-hituav-yolo26s-p2-date0-s0/) | for `hituav-yolo26s-p2-date0-s0` |
| [`eval-thermal-rfdetr-m-hitmonet-960-e50-s0`](eval-thermal-rfdetr-m-hitmonet-960-e50-s0/) | for `thermal-rfdetr-m-hitmonet-960-e50-s0` |
| [`eval-thermal-rfdetr-s-hitmonet20-date0-s0`](eval-thermal-rfdetr-s-hitmonet20-date0-s0/) | for `thermal-rfdetr-s-hitmonet20-date0-s0` |
| [`eval-thermal-rfdetr-s-hitmonet20-date1-s0`](eval-thermal-rfdetr-s-hitmonet20-date1-s0/) | for `thermal-rfdetr-s-hitmonet20-date1-s0` |
| [`eval-thermal-rfdetr-s-hitmonet20-date2-s0`](eval-thermal-rfdetr-s-hitmonet20-date2-s0/) | for `thermal-rfdetr-s-hitmonet20-date2-s0` |
| [`eval-thermal-yolo26n-hitmonet20-date0-s0`](eval-thermal-yolo26n-hitmonet20-date0-s0/) | for `thermal-yolo26n-hitmonet20-date0-s0` |
| [`eval-thermal-yolo26n-hitmonet20-date1-s0`](eval-thermal-yolo26n-hitmonet20-date1-s0/) | for `thermal-yolo26n-hitmonet20-date1-s0` |
| [`eval-thermal-yolo26n-hitmonet20-date2-s0`](eval-thermal-yolo26n-hitmonet20-date2-s0/) | for `thermal-yolo26n-hitmonet20-date2-s0` |
| [`eval-thermal-yolo26s-hitmonet-s0`](eval-thermal-yolo26s-hitmonet-s0/) | for `thermal-yolo26s-hitmonet-s0` |
| [`eval-thermal-yolo26s-hitmonet2-date0-960-s0`](eval-thermal-yolo26s-hitmonet2-date0-960-s0/) | for `thermal-yolo26s-hitmonet2-date0-960-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-960-s0`](eval-thermal-yolo26s-hitmonet20-date0-960-s0/) | for `thermal-yolo26s-hitmonet20-date0-960-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-animalneg-s0`](eval-thermal-yolo26s-hitmonet20-date0-animalneg-s0/) | for `thermal-yolo26s-hitmonet20-date0-animalneg-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-animalneg-s1`](eval-thermal-yolo26s-hitmonet20-date0-animalneg-s1/) | for `thermal-yolo26s-hitmonet20-date0-animalneg-s1` |
| [`eval-thermal-yolo26s-hitmonet20-date0-s0`](eval-thermal-yolo26s-hitmonet20-date0-s0/) | for `thermal-yolo26s-hitmonet20-date0-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-s1`](eval-thermal-yolo26s-hitmonet20-date0-s1/) | for `thermal-yolo26s-hitmonet20-date0-s1` |
| [`eval-thermal-yolo26s-hitmonet20-date1-s0`](eval-thermal-yolo26s-hitmonet20-date1-s0/) | for `thermal-yolo26s-hitmonet20-date1-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date1-s1`](eval-thermal-yolo26s-hitmonet20-date1-s1/) | for `thermal-yolo26s-hitmonet20-date1-s1` |
| [`eval-thermal-yolo26s-hitmonet20-date2-s0`](eval-thermal-yolo26s-hitmonet20-date2-s0/) | for `thermal-yolo26s-hitmonet20-date2-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date2-s1`](eval-thermal-yolo26s-hitmonet20-date2-s1/) | for `thermal-yolo26s-hitmonet20-date2-s1` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0`](eval-thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0/) | for `thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date0-s0`](eval-thermal-yolo26s-p2-hitmonet20-date0-s0/) | for `thermal-yolo26s-p2-hitmonet20-date0-s0` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date0-s1`](eval-thermal-yolo26s-p2-hitmonet20-date0-s1/) | for `thermal-yolo26s-p2-hitmonet20-date0-s1` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date0-s2`](eval-thermal-yolo26s-p2-hitmonet20-date0-s2/) | for `thermal-yolo26s-p2-hitmonet20-date0-s2` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date1-s0`](eval-thermal-yolo26s-p2-hitmonet20-date1-s0/) | for `thermal-yolo26s-p2-hitmonet20-date1-s0` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date1-s1`](eval-thermal-yolo26s-p2-hitmonet20-date1-s1/) | for `thermal-yolo26s-p2-hitmonet20-date1-s1` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date1-s2`](eval-thermal-yolo26s-p2-hitmonet20-date1-s2/) | for `thermal-yolo26s-p2-hitmonet20-date1-s2` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date2-s0`](eval-thermal-yolo26s-p2-hitmonet20-date2-s0/) | for `thermal-yolo26s-p2-hitmonet20-date2-s0` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date2-s1`](eval-thermal-yolo26s-p2-hitmonet20-date2-s1/) | for `thermal-yolo26s-p2-hitmonet20-date2-s1` |
| [`eval-thermal-yolo26s-p2-hitmonet20-date2-s2`](eval-thermal-yolo26s-p2-hitmonet20-date2-s2/) | for `thermal-yolo26s-p2-hitmonet20-date2-s2` |

## Scoring (13)

| Notebook | Notes |
|---|---|
| [`thermal-score`](thermal-score/) | full scoring, 30 Nov (`scores_2026-12-01.json`) |
| [`thermal-score-animalneg`](thermal-score-animalneg/) | animal hard negatives (`scores_2026-12-07_animalneg.json`) |
| [`thermal-score-birdsai`](thermal-score-birdsai/) | BIRDSAI with and without animals (`scores_2026-12-02_birdsai_animals.json`) |
| [`thermal-score-final`](thermal-score-final/) | **BIRDSAI TestReal, scored once** (`scores_2026-12-12_final.json`) |
| [`thermal-score-lowcon`](thermal-score-lowcon/) | low-contrast training images (`scores_2026-12-23_lowcon.json`) |
| [`thermal-score-lowcon-boxes`](thermal-score-lowcon-boxes/) | the same models: what happens to each labelled person ([report](../research/reports/birdsai_study_2026-12-22.md)) |
| [`thermal-score-mix`](thermal-score-mix/) | MONET mix probe, 960 px (`scores_2026-12-02_mix.json`) |
| [`thermal-score-mix2`](thermal-score-mix2/) | mix seed 1 and P2 + mix seed 0 (`scores_2026-12-05_mix2.json`) |
| [`thermal-score-mix640`](thermal-score-mix640/) | MONET mix at 640 on all folds (`scores_2026-12-02_mix640.json`) |
| [`thermal-score-p2seeds`](thermal-score-p2seeds/) | three seeds of YOLO26s-P2 + mix (`scores_2026-12-10_p2seeds.json`) |
| [`thermal-score-pick`](thermal-score-pick/) | model pick: RF-DETR-S, YOLO26n, YOLO26s-P2 (`scores_2026-12-10_pick.json`) |
| [`thermal-score-prelim`](thermal-score-prelim/) | first scoring, 30 Nov |
| [`thermal-score-res`](thermal-score-res/) | resolution and P2 probes (`scores_2026-12-02_res.json`) |

## Analysis, export and deployment (7)

| Notebook | Notes |
|---|---|
| [`thermal-birdsai-why`](thermal-birdsai-why/) | why people are missed on BIRDSAI dev: label fit, contrast, box shape, changed inputs ([report](../research/reports/birdsai_study_2026-12-22.md)) |
| [`thermal-demo-clips`](thermal-demo-clips/) | renders the four demo clips for the backend (mp4 outputs not archived) |
| [`thermal-error-gallery`](thermal-error-gallery/) | error gallery for YOLO26s-P2 + mix, date0 ([report](../research/reports/error_gallery/error_gallery.md)) |
| [`thermal-export`](thermal-export/) | ONNX / TensorRT export and T4 latency ([report](../research/reports/export_latency_2026-12-10.md)) |
| [`thermal-track-merge`](thermal-track-merge/) | alert merging across tracker ID switches, from `thermal-track`'s saved tracks ([report](../research/reports/alert_merge_2026-12-11.md)) |
| [`thermal-track-pi`](thermal-track-pi/) | alert rule and tracker settings at Raspberry Pi frame rates, small model ([report](../research/reports/alerts_pi_2026-12-22.md)) |
| [`thermal-track`](thermal-track/) | ByteTrack + N-of-M alert rule on MONET and BIRDSAI video ([report](../research/reports/tracking_2026-12-10.md)) |

## One-off checks (5)

| Notebook | Notes |
|---|---|
| [`birdsai-check`](birdsai-check/) | BIRDSAI labels against the pixels; its automatic part measured no dev boxes, so see `thermal-birdsai-why` for dev |
| [`hituav-coco-keys`](hituav-coco-keys/) | printed HIT-UAV COCO structure (found the `annotation` key) |
| [`thermal-data-probe`](thermal-data-probe/) | early data-access probe |
| [`thermal-rfdetr-m-hitmonet-960-e2-s0`](thermal-rfdetr-m-hitmonet-960-e2-s0/) | 2-epoch smoke test before the full RF-DETR-M run |
| [`thermal-score-diag`](thermal-score-diag/) | scorer diagnostics |
