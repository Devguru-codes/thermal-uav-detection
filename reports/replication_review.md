# Can we replicate published HIT-UAV results? (30 Nov 2026)

Short answer: **yes**. On the same protocol, our numbers match the published ones. The higher numbers come from different protocols, not from better pipelines. Our honest number, 0.52 mAP50 with whole capture dates held out, is low because the official split leaks.

## 1. Like-for-like comparison

Setup: same split (2029/290/579), same 4 classes (DontCare dropped), 640 px, scored on the test split.

| Model | mAP50 | mAP50-95 | Person | Car | Bicycle | OtherVehicle | Source |
|---|---|---|---|---|---|---|---|
| YOLOv8s, up to 1000 epochs (patience 100), batch 64 | 0.884 | 0.606 | 0.925 | 0.972 | 0.920 | 0.717 | [arXiv 2507.06797, Table VI](https://arxiv.org/html/2507.06797) |
| **Ours: YOLO26s, 150 epochs, batch 32** | **0.881** | **0.593** | **0.932** | **0.953** | **0.918** | **0.719** | `README.md` |
| YOLO11n (5 classes) | 0.884 | 0.599 | | | | | [xyyhi1/yolo11n-ncnn-deploy](https://github.com/xyyhi1/yolo11n-ncnn-deploy) |
| YOLOv4, original paper (5 classes) | 0.848 | | | | | | [HIT-UAV paper](https://arxiv.org/abs/2204.03245) |

Per class, the gap is within 0.02 everywhere. The 0.898 in the same paper is a different dataset: it adds a synthetic "drone" class that scores 0.995. The four original classes actually drop slightly.

## 2. What Ultralytics publishes

**There is no HIT-UAV-only score.** HIT-UAV is one of 37 datasets in the [Ultralytics Benchmark](https://docs.ultralytics.com/datasets/detect/ultralytics-benchmark), which reports only the macro mAP50-95 averaged over all 37. The [Platform page](https://platform.ultralytics.com/ultralytics/datasets/hit-uav) shows no model metrics, and the ultralytics repo has no HIT-UAV dataset YAML.

Their protocol also differs from ours in five ways, so even an extracted per-dataset number would not be comparable:

| | Ultralytics Benchmark | Ours |
|---|---|---|
| Scored on | validation split; test split excluded | test split |
| Training images | at most 1,000 per dataset (`fraction=[1000, 1.0, 0.0]`) | all 2,029 |
| DontCare ("ignored region") | kept as ignore regions: predictions and labels at least half covered are dropped (VisDrone toolkit style) | labels deleted, so detections there count as false positives |
| Recipe | 100 epochs, patience 100, batch 16, seed 0, `channels_last` | 150 epochs, patience 50, batch 32 (2-GPU DDP) |
| Code | main branch | pinned 8.4.221 |

The mAP computation is the same on both sides: 101-point COCO interpolation, IoU 0.5-0.95, `conf=0.001`, `max_det=300`. Our own scorer agrees with Ultralytics within 0.02 on the date folds.

## 3. Why papers report 0.90-0.95

The protocol differences found:

1. **Leaky splits everywhere.** HIT-UAV's own `tools/utils/readXML.py` splits with `random.shuffle` over images. Frames about 15 video frames apart land in train, val and test; for example, test `0_100_30_0_03307` sits between train `03304` and `03309`. No paper found holds out flights or dates.
2. **Three classes.** Merging OtherVehicle into Car removes the weakest class, giving 0.907-0.946. Sources: [YOLO-UIR](https://mdpi.com/2504-446X/9/7/479) and [ITD-YOLOv8](https://www.mdpi.com/2504-446x/8/4/161), whose plain YOLOv8n baseline already scores 0.946.
3. **An extra easy class.** The synthetic drone class in 2507.06797, as above.
4. **A different 2,866-image split (2008/287/571).** This is the Kaggle copy we rejected on 29 Nov (`DATA.md`): it drops the 32 empty images and is relabelled LGPL.
5. **Unclear reporting.** Several papers don't say whether they report val or test, or whether they used pretrained weights. Baseline YOLOv8 scores in ablation tables range from 0.768 to 0.946, so improvements claimed in different papers can't be compared with each other.

BDK-YOLOv8 (0.943, IEEE Access 2024) is paywalled, so its protocol is unverified.

## 4. What we can copy

| # | Idea | Source | Expected effect on the honest number | Plan |
|---|---|---|---|---|
| 1 | DontCare as ignore regions: grey out those pixels in training images (as we already do for MONET `exclude`) and ignore them in the scorer | Ultralytics Benchmark; [mahdildarr/thermal-detection-hituav](https://github.com/mahdildarr/thermal-detection-hituav) | small: 148 boxes in total | cheap; add to `build_layout` |
| 2 | Grey-image augmentation: `hsv_h=0, hsv_s=0` (no-ops on grey images), plus brightness/contrast; `flipud=0.5` | [YOLO26 training recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe) ("if vertical orientation varies"); mahdildarr | unknown; oblique 30-60° views do have an "up" direction, so `flipud` could hurt them | add to the augmentation ablation; test on date folds only |
| 3 | Small-object head: `yolo26-p2.yaml`, which has no pretrained weights | [YOLO26 docs](https://docs.ultralytics.com/models/yolo26/), YOLO-SRMX | likely positive for people under 16 px | already in the resolution probe |
| 4 | Three-class reporting (Car + OtherVehicle) | YOLO-UIR, ITD-YOLOv8, Fable's review | makes our numbers comparable with papers | the scorer's vehicle view already does this; report it |
| 5 | More epochs (Ultralytics tips: start at 300) | [training tips](https://docs.ultralytics.com/guides/model-training-tips/) | **none on the honest number**: date folds early-stop at epoch ~85, best epoch 35-45. It helps only on the leaky official split | official split only, for paper comparison |
| 6 | Train-time CLAHE (applied the same way at test time) | [enesbuyuk/hituav-thermal-detection](https://github.com/enesbuyuk/hituav-thermal-detection) (no ablation) | unknown; test-time CLAHE alone did not help on BIRDSAI | optional ablation |
| 7 | Hyperparameter search | [willow0908/yolov8-hit-uav](https://github.com/willow0908/yolov8-hit-uav) (0.814 to 0.911 on their split) | tuning on the leaky split tunes for memorisation | only with date folds as the objective |
| 8 | Train on several thermal datasets, or fine-tune on the target | [MONET paper](https://arxiv.org/html/2304.05417): direct transfer 3.9-28.7 AP vs about 47 in-domain | the main lever for BIRDSAI | the dataset-mix probe in the plan |

**Not supported by any source:** SAHI slicing and polarity-inversion augmentation on HIT-UAV. Inputs above 960 px aren't tested either.

## 5. What this changes

- Our pipeline replicates the published numbers, so there is no preprocessing or pipeline bug to hunt for.
- For comparison with papers, report the official split with both 4 classes and the 3-class vehicle view. Lead with the date-fold number.
- Ideas 1 and 2 are cheap to add before the augmentation ablation. Idea 5 is not worth GPU hours.

**Done 30 Nov:** ideas 1 and 2 are run options (`+ignore`, `+flipud`). YOLO26s on the three date folds with both options is queued and will be scored against the plain fold runs. If the pair helps, the next step is to split them to see which option did it.

**1 Dec:** the first `+ignore` was a no-op: DontCare is only in the COCO files, not the YOLO labels, so the `+ignore+flipud` runs tested `flipud` alone. `flipud` lowers the held-out mAP50 from 0.514 to 0.473 (Bicycle and MONET drop, Person flat), so idea 2 is dropped. `ignore` now reads the COCO boxes and checks that all 148 are greyed; `ignore`-only folds are queued.
