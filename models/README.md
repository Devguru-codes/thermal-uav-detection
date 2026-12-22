# Models

## The serving model

The backend serves **YOLO26s-P2 + small MONET mix**, trained on the HIT-UAV official train split (`thermal-yolo26s-p2-hitmonet20-s0`) and exported to ONNX. Why this model, its results and where it fails: [MODEL_CARD.md](MODEL_CARD.md).

```powershell
python models/download.py
```

downloads the serving `.onnx` and `.pt` into `models/weights/` (git-ignored) and checks their SHA-256 against [`manifest.json`](manifest.json) (`serving`). `python models/download.py --list` lists every downloadable file; pass names to fetch any checkpoint below. TensorRT engines are not downloaded: the backend builds one for your GPU on first start and caches it in `models/trt_cache/`.

## Research checkpoints

The best checkpoint of every finished training run, named after the Kaggle notebook that trained it (`<notebook id>.pt` or `.pth`). The source and log of each notebook are in [`../notebooks/<notebook id>/`](../notebooks/).

The weights are too large for git, so they are attached to the GitHub release [`weights-2026-12-02`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-02); the serving model is on [`weights-2026-12-10`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-10). [`manifest.json`](manifest.json) lists every file with its SHA-256 checksum, library version, HIT-UAV commit and metrics.

The checkpoints trained 3–10 Dec (the model-pick, seed and animal-negative runs on the date folds) are not released, except the small Raspberry Pi model: they are research-only and stay in their Kaggle notebooks' outputs. Their scores are in [EXPERIMENTS.md](../docs/EXPERIMENTS.md#3-to-10-dec-model-pick-deploy-model-export-and-tracking).

## Which one to use

| Need | File |
|---|---|
| Real-time serving (what the backend runs) | `yolo26s-p2-hitmonet20-s0.onnx` / `.pt` (0.877 official split; [model card](MODEL_CARD.md)) |
| Best on the official split, Apache-2.0 | `hituav-rfdetr-s-s0.pth` (0.887) |
| Best cross-domain (MONET in training), Apache-2.0 | `thermal-rfdetr-m-hitmonet-960-e50-s0.pth` |
| Raspberry Pi or no GPU ([guide](../backend/README.md#raspberry-pi-and-other-arm-linux-computers)) | `yolo26n-hitmonet20-date0-s0.onnx` (10 MB; HIT-UAV date0 0.494, MONET 0.708; [`weights-2026-12-22`](https://github.com/Devguru-codes/thermal-uav-detection/releases/tag/weights-2026-12-22)) |
| Smallest weights, HIT-UAV only | `hituav-yolo26n-s0.pt` (5 MB) |
| Best on held-out dates (date0) | `thermal-yolo26s-hitmonet20-date0-s0.pt` |

The date-fold models never saw their fold's test dates. Use the `official` models for anything outside this study.

## All checkpoints

Test mAP50 and Person AP50 are each run's own test pass (Ultralytics or RF-DETR), on the split shown. `official` is in-domain; `date0`–`date2` hold out whole capture dates. RF-DETR reports per-class AP only as AP50-95, so Person AP50 is blank for it.

| File | Model | Train data | Split | Size (px) | Seed | Options | Test mAP50 | Person AP50 | MB |
|---|---|---|---|---|---|---|---|---|---|
| [`hituav-rfdetr-s-s0.pth`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-rfdetr-s-s0.pth) | rfdetr-s | hit | official | 640 | 0 | – | 0.887 | – | 122.5 |
| [`hituav-yolo26n-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26n-s0.pt) | yolo26n | hit | official | 640 | 0 | – | 0.880 | 0.916 | 5.2 |
| [`hituav-yolo26s-baseline.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-baseline.pt) | yolo26s | hit | official | 640 | 0 | – | 0.881 | 0.932 | 19.4 |
| [`hituav-yolo26s-date0-1280-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-1280-s0.pt) | yolo26s | hit | date0 | 1280 | 0 | – | 0.515 | 0.855 | 19.5 |
| [`hituav-yolo26s-date0-960-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-960-s0.pt) | yolo26s | hit | date0 | 960 | 0 | – | 0.509 | 0.802 | 19.4 |
| [`hituav-yolo26s-date0-flipud-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-flipud-ignore-s0.pt) | yolo26s | hit | date0 | 640 | 0 | flipud | 0.516 | 0.851 | 19.4 |
| [`hituav-yolo26s-date0-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-ignore-s0.pt) | yolo26s | hit | date0 | 640 | 0 | ignore | 0.480 | 0.814 | 19.4 |
| [`hituav-yolo26s-date0-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-s0.pt) | yolo26s | hit | date0 | 640 | 0 | – | 0.507 | 0.797 | 19.4 |
| [`hituav-yolo26s-date0-s1.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date0-s1.pt) | yolo26s | hit | date0 | 640 | 1 | – | 0.509 | 0.798 | 19.4 |
| [`hituav-yolo26s-date1-flipud-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date1-flipud-ignore-s0.pt) | yolo26s | hit | date1 | 640 | 0 | flipud | 0.425 | 0.826 | 19.4 |
| [`hituav-yolo26s-date1-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date1-ignore-s0.pt) | yolo26s | hit | date1 | 640 | 0 | ignore | 0.455 | 0.829 | 19.4 |
| [`hituav-yolo26s-date1-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date1-s0.pt) | yolo26s | hit | date1 | 640 | 0 | – | 0.521 | 0.795 | 19.4 |
| [`hituav-yolo26s-date1-s1.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date1-s1.pt) | yolo26s | hit | date1 | 640 | 1 | – | 0.450 | 0.804 | 19.4 |
| [`hituav-yolo26s-date2-flipud-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date2-flipud-ignore-s0.pt) | yolo26s | hit | date2 | 640 | 0 | flipud | 0.497 | 0.702 | 19.4 |
| [`hituav-yolo26s-date2-ignore-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date2-ignore-s0.pt) | yolo26s | hit | date2 | 640 | 0 | ignore | 0.507 | 0.652 | 19.4 |
| [`hituav-yolo26s-date2-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date2-s0.pt) | yolo26s | hit | date2 | 640 | 0 | – | 0.519 | 0.725 | 19.4 |
| [`hituav-yolo26s-date2-s1.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-date2-s1.pt) | yolo26s | hit | date2 | 640 | 1 | – | 0.504 | 0.687 | 19.4 |
| [`hituav-yolo26s-p2-date0-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/hituav-yolo26s-p2-date0-s0.pt) | yolo26s-p2 | hit | date0 | 640 | 0 | – | 0.511 | 0.834 | 19.1 |
| [`thermal-rfdetr-m-hitmonet-960-e50-s0.pth`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-rfdetr-m-hitmonet-960-e50-s0.pth) | rfdetr-m | hitmonet | official | 960 | 0 | – | 0.879 | – | 131.0 |
| [`thermal-yolo26s-hitmonet-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet-s0.pt) | yolo26s | hitmonet | official | 640 | 0 | – | 0.880 | 0.925 | 19.4 |
| [`thermal-yolo26s-hitmonet2-date0-960-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet2-date0-960-s0.pt) | yolo26s | hitmonet2 | date0 | 960 | 0 | – | 0.506 | 0.826 | 19.4 |
| [`thermal-yolo26s-hitmonet20-date0-960-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet20-date0-960-s0.pt) | yolo26s | hitmonet20 | date0 | 960 | 0 | – | 0.532 | 0.864 | 19.4 |
| [`thermal-yolo26s-hitmonet20-date0-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet20-date0-s0.pt) | yolo26s | hitmonet20 | date0 | 640 | 0 | – | 0.534 | 0.864 | 19.4 |
| [`thermal-yolo26s-hitmonet20-date1-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet20-date1-s0.pt) | yolo26s | hitmonet20 | date1 | 640 | 0 | – | 0.499 | 0.834 | 19.4 |
| [`thermal-yolo26s-hitmonet20-date2-s0.pt`](https://github.com/Devguru-codes/thermal-uav-detection/releases/download/weights-2026-12-02/thermal-yolo26s-hitmonet20-date2-s0.pt) | yolo26s | hitmonet20 | date2 | 640 | 0 | – | 0.485 | 0.693 | 19.4 |

Train data: `hit` = HIT-UAV; `hitmonet` = HIT-UAV + MONET (every 10th frame); `hitmonet20` / `hitmonet2` = HIT-UAV + every 20th / 2nd MONET training frame.
Runs named `…-flipud-ignore-…` test vertical flips only, because their DontCare greying was a no-op (fixed in the `…-ignore-…` runs).

## Loading

```python
from ultralytics import YOLO          # ultralytics==8.4.221
model = YOLO("hituav-yolo26s-baseline.pt")
results = model("thermal_frame.jpg", imgsz=640)
```

```python
from rfdetr import RFDETRSmall        # rfdetr[train]==1.12.1; RFDETRMedium for the -m checkpoint
model = RFDETRSmall().from_checkpoint("hituav-rfdetr-s-s0.pth", trust_checkpoint=True)  # as in research/train/hituav_train.py
detections = model.predict("thermal_frame.jpg", threshold=0.5)
```

Classes: 0 Person, 1 Car, 2 Bicycle, 3 OtherVehicle.

## Licence

These weights were trained with code released under AGPL-3.0, and the YOLO weights fall under Ultralytics' AGPL-3.0 terms. The RF-DETR models are Apache-2.0. Training data: HIT-UAV and MONET (both CC BY 4.0). Decision support only, with a human in the loop. See the [README](../README.md#limitations) for known failure conditions, including no transfer to BIRDSAI.
