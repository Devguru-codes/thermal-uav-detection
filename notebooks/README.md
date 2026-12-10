# Kaggle notebooks

Every notebook from this project that finished on Kaggle, pulled with `kaggle kernels pull` (the exact code that ran) and its metadata. Each `output/` folder holds the run's log as plain text (progress-bar redraws removed) and its small result files: test metrics, `results.csv`, `stats.json` or `scores.json`. Weights are in [models/](../models/README.md).

The notebooks are private on Kaggle, so their Kaggle links will not open for others. Rebuild them from this repo with `research/kaggle/make_kernels.py`. Runs still training on 2 Dec 2026 are not included yet.

## Data preparation and analysis (3)

| Notebook | Notes |
|---|---|
| [`hituav-data-analysis`](hituav-data-analysis/) | HIT-UAV statistics, figures, date folds |
| [`thermal-domain-stats`](thermal-domain-stats/) | MONET and BIRDSAI statistics |
| [`thermal-extra-data`](thermal-extra-data/) | builds MONET and BIRDSAI (CPU) |

## Training (25)

| Notebook | Notes |
|---|---|
| [`hituav-rfdetr-s-s0`](hituav-rfdetr-s-s0/) | weights: [`hituav-rfdetr-s-s0.pth`](../models/README.md) |
| [`hituav-yolo26n-s0`](hituav-yolo26n-s0/) | weights: [`hituav-yolo26n-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-baseline`](hituav-yolo26s-baseline/) | weights: [`hituav-yolo26s-baseline.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-1280-s0`](hituav-yolo26s-date0-1280-s0/) | weights: [`hituav-yolo26s-date0-1280-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-960-s0`](hituav-yolo26s-date0-960-s0/) | weights: [`hituav-yolo26s-date0-960-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-flipud-ignore-s0`](hituav-yolo26s-date0-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date0-flipud-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-ignore-s0`](hituav-yolo26s-date0-ignore-s0/) | weights: [`hituav-yolo26s-date0-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-s0`](hituav-yolo26s-date0-s0/) | weights: [`hituav-yolo26s-date0-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date0-s1`](hituav-yolo26s-date0-s1/) | weights: [`hituav-yolo26s-date0-s1.pt`](../models/README.md) |
| [`hituav-yolo26s-date1-flipud-ignore-s0`](hituav-yolo26s-date1-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date1-flipud-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date1-ignore-s0`](hituav-yolo26s-date1-ignore-s0/) | weights: [`hituav-yolo26s-date1-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date1-s0`](hituav-yolo26s-date1-s0/) | weights: [`hituav-yolo26s-date1-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date1-s1`](hituav-yolo26s-date1-s1/) | weights: [`hituav-yolo26s-date1-s1.pt`](../models/README.md) |
| [`hituav-yolo26s-date2-flipud-ignore-s0`](hituav-yolo26s-date2-flipud-ignore-s0/) | weights: [`hituav-yolo26s-date2-flipud-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date2-ignore-s0`](hituav-yolo26s-date2-ignore-s0/) | weights: [`hituav-yolo26s-date2-ignore-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date2-s0`](hituav-yolo26s-date2-s0/) | weights: [`hituav-yolo26s-date2-s0.pt`](../models/README.md) |
| [`hituav-yolo26s-date2-s1`](hituav-yolo26s-date2-s1/) | weights: [`hituav-yolo26s-date2-s1.pt`](../models/README.md) |
| [`hituav-yolo26s-p2-date0-s0`](hituav-yolo26s-p2-date0-s0/) | weights: [`hituav-yolo26s-p2-date0-s0.pt`](../models/README.md) |
| [`thermal-rfdetr-m-hitmonet-960-e50-s0`](thermal-rfdetr-m-hitmonet-960-e50-s0/) | weights: [`thermal-rfdetr-m-hitmonet-960-e50-s0.pth`](../models/README.md) |
| [`thermal-yolo26s-hitmonet-s0`](thermal-yolo26s-hitmonet-s0/) | weights: [`thermal-yolo26s-hitmonet-s0.pt`](../models/README.md) |
| [`thermal-yolo26s-hitmonet2-date0-960-s0`](thermal-yolo26s-hitmonet2-date0-960-s0/) | weights: [`thermal-yolo26s-hitmonet2-date0-960-s0.pt`](../models/README.md) |
| [`thermal-yolo26s-hitmonet20-date0-960-s0`](thermal-yolo26s-hitmonet20-date0-960-s0/) | weights: [`thermal-yolo26s-hitmonet20-date0-960-s0.pt`](../models/README.md) |
| [`thermal-yolo26s-hitmonet20-date0-s0`](thermal-yolo26s-hitmonet20-date0-s0/) | weights: [`thermal-yolo26s-hitmonet20-date0-s0.pt`](../models/README.md) |
| [`thermal-yolo26s-hitmonet20-date1-s0`](thermal-yolo26s-hitmonet20-date1-s0/) | weights: [`thermal-yolo26s-hitmonet20-date1-s0.pt`](../models/README.md) |
| [`thermal-yolo26s-hitmonet20-date2-s0`](thermal-yolo26s-hitmonet20-date2-s0/) | weights: [`thermal-yolo26s-hitmonet20-date2-s0.pt`](../models/README.md) |

## Cross-domain prediction dumps (22)

| Notebook | Notes |
|---|---|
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
| [`eval-thermal-yolo26s-hitmonet-s0`](eval-thermal-yolo26s-hitmonet-s0/) | for `thermal-yolo26s-hitmonet-s0` |
| [`eval-thermal-yolo26s-hitmonet2-date0-960-s0`](eval-thermal-yolo26s-hitmonet2-date0-960-s0/) | for `thermal-yolo26s-hitmonet2-date0-960-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-960-s0`](eval-thermal-yolo26s-hitmonet20-date0-960-s0/) | for `thermal-yolo26s-hitmonet20-date0-960-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date0-s0`](eval-thermal-yolo26s-hitmonet20-date0-s0/) | for `thermal-yolo26s-hitmonet20-date0-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date1-s0`](eval-thermal-yolo26s-hitmonet20-date1-s0/) | for `thermal-yolo26s-hitmonet20-date1-s0` |
| [`eval-thermal-yolo26s-hitmonet20-date2-s0`](eval-thermal-yolo26s-hitmonet20-date2-s0/) | for `thermal-yolo26s-hitmonet20-date2-s0` |

## Scoring (5)

| Notebook | Notes |
|---|---|
| [`thermal-score`](thermal-score/) |  |
| [`thermal-score-mix`](thermal-score-mix/) |  |
| [`thermal-score-mix640`](thermal-score-mix640/) |  |
| [`thermal-score-prelim`](thermal-score-prelim/) | first scoring, 30 Nov |
| [`thermal-score-res`](thermal-score-res/) |  |

## One-off checks (5)

| Notebook | Notes |
|---|---|
| [`birdsai-check`](birdsai-check/) | confirmed BIRDSAI labels sit on the people |
| [`hituav-coco-keys`](hituav-coco-keys/) | printed HIT-UAV COCO structure (found the `annotation` key) |
| [`thermal-data-probe`](thermal-data-probe/) | early data-access probe |
| [`thermal-rfdetr-m-hitmonet-960-e2-s0`](thermal-rfdetr-m-hitmonet-960-e2-s0/) | 2-epoch smoke test before the full RF-DETR-M run |
| [`thermal-score-diag`](thermal-score-diag/) | scorer diagnostics |
