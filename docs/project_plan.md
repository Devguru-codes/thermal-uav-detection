# Project plan: thermal person/vehicle detection and counter-drone detection

This plan details two projects from the earlier report: (1) thermal person and vehicle detection for drone and vehicle cameras, and (2) counter-drone detection that separates drones from birds and aircraft. Both are sensing and decision-support projects: they detect and flag, and a human decides.

How to read the confidence labels:

- **Unverified** means the research could not confirm the item (for example, a Kaggle copy found by name only).
- **Standard practice** means the item comes from general CV practice and was not part of the sourced research; check it before relying on it.

---

## 1. Shared foundations

### Compute budget (Kaggle free tier)

Figures come from third-party 2026 guides, not Kaggle's own pages; confirm in your account settings.

| Item | Figure |
|---|---|
| GPU | 2 x T4, 16 GB each (P100 retired 15 Sep 2026) |
| Weekly quota | About 30 GPU-hours; burns while a session is open |
| Session length | 12 hours |
| Machine | 4 CPU cores, 29 GB RAM |
| Persistent disk | 20 GB in `/kaggle/working` |

In practice one week buys about two full background runs plus a few hours of debugging. Plan in "weeks of quota".

### Working recipe

- Train on both cards: Ultralytics `device=[0, 1]`; mixed precision is on by default.
- Stop cleanly before the session cap with `time=11`, then continue next session with `resume=True` from `last.pt`.
- Save checkpoints to `/kaggle/working`, publish them as a Kaggle dataset, and attach that to the next run.
- Do data preparation, label conversion, tiling, evaluation and ONNX export in CPU-only sessions, which cost no GPU quota.
- Use SAHI to slice large images (and their labels) so small objects survive downscaling.
- For plain PyTorch multi-GPU, write the training code to a `.py` file and launch it with `!python`, not from notebook cells.

### Model licences

| Model family | Licence | Consequence |
|---|---|---|
| Ultralytics YOLO26 / YOLO11 | AGPL-3.0 or paid | Source must be released, or a licence bought |
| RF-DETR Nano to Large | Apache-2.0 | Safe for handover |
| D-FINE | Apache-2.0 | Safe for handover |

Train one YOLO model and one Apache-licensed DETR-family model under the same protocol. This gives a fair comparison and a handover-safe option.

---

## 2. Project 1: thermal person and vehicle detection

### 2.1 Need and problem definition

- **iDEX DISC 14 (2026) Army PS 22:** a 360-degree awareness kit for vehicles that detects humans, vehicles and obstacles, with thermal imagers of at least 640x480 and thermal detection at 300 m or more.
- **Army PS 16:** AI video analytics over aggregated multi-drone feeds.
- **Army Design Bureau 2020:** AI retrofitted to legacy surveillance cameras to cut operator fatigue.

**Task:** detect people and vehicles in real thermal imagery, from drone and ground viewpoints, day and night, and report how accuracy changes with altitude, angle, lighting and object size.

**Why it is a small-object problem (illustrative arithmetic, assumed lens):** a 640-pixel-wide sensor with a 32-degree field of view covers about 0.87 milliradians per pixel. A 1.8 m person at 300 m spans 6 milliradians, so about 7 pixels tall. The PS 22 range requirement therefore puts people in the "tiny object" regime unless the lens is narrower.

### 2.2 Datasets

| Dataset | Contents | Licence | Access | Role |
|---|---|---|---|---|
| HIT-UAV | 2,898 thermal drone images, 640x512; Person, Car, Bicycle, OtherVehicle; altitude 60-130 m, angle 30-90 degrees, day/night recorded | CC BY 4.0 | GitHub | Core training and evaluation |
| BIRDSAI | Night thermal aerial video of humans and animals, tracking-format labels | CDLA-Permissive-1.0 | LILA | Cross-dataset test; animal confusers; tracking |
| VisDrone-DET | 6,471 train / 548 val RGB drone images, 10 classes, about 2 GB | None stated | GitHub (Google Drive) | RGB small-object benchmark |
| DroneVehicle | 28,439 RGB+infrared pairs, 5 vehicle classes, oriented boxes | None stated | Official host is Baidu only | RGB-thermal fusion from the air |
| LLVIP | 15,488 aligned visible-infrared pairs, pedestrians, fixed elevated camera at night | Non-commercial | Email request form | Ground-level fusion; closest to a static surveillance post |
| Teledyne FLIR ADAS v2 | 26,442 annotated frames, 15 classes, driving scenes | Not shown on landing page | Web form | Vehicle-mounted viewpoint (matches PS 22) |
| KAIST Multispectral | About 95k colour-thermal pairs, 36 GB | CC BY-NC-SA badge | Google Drive via `gdown` | Optional; large and redundant |
| M3FD | 4,200 pairs, 6 classes | None stated | TarDAL GitHub repo | Optional fusion set |

Notes:

- **Kaggle copies (unverified):** `pandrii000/hituav-a-highaltitude-infrared-thermal-dataset`, `banuprasadb/visdrone-dataset`, `redzapdos123/dronevehicle-dataset-yolov11-obb`. Contents were not checked; compare counts against the originals.
- **Permissive core:** HIT-UAV and BIRDSAI are the only two with clearly permissive licences. Treat the rest as research and evaluation material.
- **Gap:** no public long-range thermal surveillance dataset was found, and none shows Indian terrain.

### 2.3 Training plan

1. **Baseline (week 1):** YOLO26s and RF-DETR-S on HIT-UAV at native 640 px, using the official split (2,029 / 290 / 579).
2. **Scale study (week 2):** nano, small and medium of each family, same protocol, to chart accuracy against speed.
3. **RGB transfer (week 2-3):** VisDrone with tiling; target roughly 26-28 AP on the validation set at 640 px for a large YOLO-class model.
4. **Fusion (week 3-4):** RGB-thermal on LLVIP or DroneVehicle; compare thermal-only, RGB-only and fused.
5. **Export and write-up (week 4):** ONNX export, T4 latency, error analysis.

Reference numbers to beat or match:

- HIT-UAV 2022 baselines: YOLOv4 84.75 mAP50; YOLOv4-tiny 50.38, with Person AP only 16.86.
- VisDrone val at 640 px: YOLO11-L 27.0 AP / 44.0 AP50 / 16.5 small-object AP; best research result found 33.1 AP on much larger hardware.
- Numbers for the same model differ by about 5 AP between papers, so retrain your own baselines and state the protocol.

### 2.4 How to improve it

**Evaluation depth**
- Report accuracy by altitude band, camera angle, day versus night and object pixel size, using HIT-UAV's metadata.
- Train on HIT-UAV and test on BIRDSAI without fine-tuning to measure domain shift.
- Report false alarms on BIRDSAI's animals, since animals are the main night-time confuser.
- Run three seeds and report mean and spread.

**Small-object accuracy**
- Train and infer at higher resolution, and compare against sliced inference with SAHI.
- Add a higher-resolution detection head (the "P2" variant) (standard practice).
- Simulate range by downscaling objects during augmentation, then test at each scale.

**Sensor fusion**
- Compare early fusion (stack RGB and thermal as input channels) with late fusion (merge two detectors' outputs) (standard practice).
- Test what happens when one sensor is missing or blinded.

**Video**
- Add a tracker such as ByteTrack or BoT-SORT on BIRDSAI's sequences and report track-level metrics (standard practice; trackers were not covered by the research).

**Robustness**
- Add fog, blur and sensor-noise augmentation, but keep the test data real. One published thermal paper simulates atmospheric turbulence as augmentation on FLIR ADAS.
- Never fake thermal by applying a colormap to RGB; a published military-drone paper did this and it is a known weakness.

**India relevance**
- Collect and label a few hundred real thermal frames in Indian conditions if you can borrow a thermal camera. Even a small held-out set is a contribution, because none exists publicly.

**Deployment**
- Quantize to INT8 and report the accuracy cost (about 2-4 mAP points in published Jetson figures).
- Distil a large model into a nano model (standard practice).

### 2.5 Risks

- Scenes are urban and short-range; results will not transfer to mountain or desert backgrounds without new data.
- Dense forest defeats EO and IR cameras; the Army is reported to be seeking foliage-penetrating radar for that. This project covers open terrain only.
- VisDrone, DroneVehicle and M3FD state no licence.

---

## 3. Project 2: counter-drone detection with bird and aircraft confusers

### 3.1 Need and problem definition

- **MoD ground-based counter-drone request (May 2025):** radar, RF and EO/IR detection fused with AI; EO/IR detection at 1,200-3,000 m; 25 simultaneous tracks; friend / adversary / unidentified classification.
- **DISC 14 Army PS 17:** detect and track nano, micro and small drones at 3-5 km.
- **Army's Nabh AI tool:** visual identification of aircraft and UAVs to reduce fratricide, which shows confuser discrimination is a recognised problem.

**Task:** detect small drones against sky and clutter in visible and infrared video, and separate them from birds, airplanes and helicopters. Scope is the camera sensing layer only; radar, RF and any response are outside it.

### 3.2 Datasets

| Dataset | Contents | Licence | Access | Role |
|---|---|---|---|---|
| Halmstad drone dataset | 650 videos (365 infrared, 285 visible); airplane, bird, drone, helicopter | CC0 | Zenodo; labels in MATLAB format | Core set; the only one with confuser classes and a public-domain dedication |
| Anti-UAV300 | 318 paired RGB (1920x1080) and infrared (640x512) sequences | Repo MIT; no separate dataset licence | Google Drive | RGB versus infrared; tracking |
| DUT Anti-UAV | 10,000 detection images plus 20 tracking sequences, varied backgrounds | Repo Apache-2.0 | Google Drive | Background diversity |
| Det-Fly | 13,000+ air-to-air images of a micro-UAV, 3840x2160 | Repo MIT | OneDrive | Drone-seen-from-drone viewpoint |
| CST Anti-UAV (2025) | 220 thermal sequences, 240k+ boxes, dominated by tiny targets | None stated | GitHub | Hard tiny-target test |
| Anti-UAV410 / 600 | Infrared only, 410 / 600 sequences | As Anti-UAV | Baidu / ModelScope | Optional; awkward hosting |
| Drone-vs-Bird | 77 RGB sequences | Signed agreement | Email request | Standard bird benchmark, if you obtain it |

Notes:

- **Kaggle copies (unverified):** `mm1991/anti-uav-dataset-300`, `huseyincavus/anti-uav-rgbt-300`, `tranvannha/det-fly`, `bninaayoub/dut-anti-uav-tracking-dataset`.
- **Do not assume** Kaggle uploads named "drone vs bird" are the challenge data.
- **DroneSOD-30K (2026)** is described in a paper but had no download link.

### 3.3 Training plan

1. **Data preparation (week 1, CPU only):** convert Halmstad's MATLAB labels; sample every Nth frame, since consecutive video frames are near-duplicates; split by video, never by frame, to avoid leakage.
2. **Baseline (week 2):** YOLO26s and RF-DETR-S on Halmstad, four classes, RGB and infrared trained separately.
3. **Resolution study (week 3):** 640 px versus 960-1280 px versus sliced inference.
4. **Cross-dataset (week 4):** train on Anti-UAV300 plus DUT, test on Halmstad and Det-Fly, and the reverse.
5. **Tiny-target stress test (week 5):** evaluate on CST Anti-UAV; add tracking; export.

No current published baselines for these datasets were retrieved, so your own retrained baselines are the reference.

### 3.4 How to improve it

**Evaluation depth**
- Bin results by target size in pixels (for example under 10, 10-20, 20-50, over 50) and report recall in each bin.
- Report false alarms per minute of bird, airplane and helicopter video, not only mAP.
- Split results by background: clear sky, cloud, trees, buildings.
- Use pixel size as a range proxy and say plainly that true range cannot be validated without range metadata.

**Temporal cues**
- Add a tracker (ByteTrack or BoT-SORT) and require a track to persist for several frames before raising an alert (standard practice).
- Feed short frame stacks or frame differences to the detector, since a tiny drone is often visible only by its motion (standard practice).

**Two-stage design**
- Stage one: a fast detector finds "small flying object" candidates on the full frame.
- Stage two: a classifier on the high-resolution crop decides drone, bird, airplane or helicopter. This keeps the edge model small and puts accuracy where it matters (standard practice).

**Data**
- Copy-paste drone cut-outs onto sky and clutter backgrounds to synthesise tiny targets (standard practice).
- Mine hard negatives from bird and aircraft footage.

**Modality**
- Compare RGB, infrared and fused on Anti-UAV300's paired sequences, and report which wins by time of day and target size.

**Deployment**
- Measure the cost of sliced inference: each extra tile multiplies per-frame time.
- Report end-to-end latency (including pre- and post-processing), not model-only time.

### 3.5 Risks

- EO/IR is one layer of a radar and RF fused system; a camera alone will not meet the stated ranges.
- The field is crowded with funded suppliers. The contribution is a model and an honest evaluation, not a product.
- Anti-UAV300 has no separate dataset licence; Halmstad is the only cleanly open set.

---

## 4. Model shortlist: edge devices and high-end devices

COCO accuracy and T4 latency are published figures for the base models. Fit judgements for Kaggle are estimates from parameter counts; no measured T4 training times were found.

### Edge devices (Raspberry Pi 5, Jetson Orin Nano class)

| Model | Params | COCO AP | Licence | Notes |
|---|---|---|---|---|
| YOLO26n | 2.4M | 40.9 | AGPL-3.0 | 4.57 ms on Orin Nano Super (TensorRT FP16); 67 ms on Pi 5 CPU with NCNN |
| YOLO26s | 9.5M | 48.6 | AGPL-3.0 | 7.17 ms on Orin Nano Super; 173 ms on Pi 5 CPU |
| D-FINE-N | 4M | 42.8 | Apache-2.0 | 2.12 ms on T4; no Jetson figures found |
| D-FINE-S | 10M | 48.5 | Apache-2.0 | Good Apache counterpart to YOLO26s |
| RF-DETR-N | 30.5M | 48.4 | Apache-2.0 | 2.3 ms on T4 at 384 px; no Jetson figures found |

- **Pi 5 without an accelerator:** nano models only, about 15 frames per second at best.
- **Jetson Orin Nano Super:** nano and small models run in single-digit milliseconds, leaving room for sliced inference or a second-stage classifier.
- **Hailo accelerators:** the only figures found came from an unsourced blog; treat as unverified.

### High-end devices (Jetson AGX Orin, workstation or server GPU)

| Model | Params | COCO AP | Licence | Notes |
|---|---|---|---|---|
| YOLO26m | 20.4M | 53.1 | AGPL-3.0 | 13.59 ms on Orin Nano Super; comfortable on Kaggle |
| YOLO26l / x | 24.8M / 55.7M | 55.0 / 57.5 | AGPL-3.0 | 6.2 / 11.8 ms on T4; trainable with smaller batches |
| RF-DETR-M / L | up to 33.9M | 54.7 / 56.5 | Apache-2.0 | 4.4 / 6.8 ms on T4 |
| D-FINE-L / X | 31M / 62M | 54.0 / 55.8 | Apache-2.0 | Objects365 pretraining lifts X to 59.3 |
| Any of the above + SAHI | - | - | - | Best small-object accuracy; cost scales with tile count |

- DETR-family models tend to beat YOLO at equal size on small-object benchmarks, which matters for both projects.
- Large foundation models (SAM 3, DINOv3 large variants) are inference-only on Kaggle and carry custom licences; not recommended as the core.

### Suggested pairing

| Project | Edge pick | High-end pick |
|---|---|---|
| 1. Thermal detection | YOLO26n or D-FINE-N at 640 px | RF-DETR-M/L or YOLO26m with sliced inference, plus tracker |
| 2. Counter-drone | D-FINE-S or YOLO26s at high resolution, alert after track confirmation | RF-DETR-L detector + crop classifier + tracker |

### What you can honestly claim from Kaggle alone

- ONNX export and measured T4 latency: yes.
- Jetson or Hailo performance: only by citing published reference numbers, unless you have the hardware. TensorRT engines must be built on the device itself.

---

## 5. Other outlines

### 5.1 Repository structure

```
project/
  README.md              problem, results table, how to reproduce
  DATA.md                every dataset: source link, licence, counts, checksum
  configs/               one YAML per experiment
  data_prep/             label conversion, frame sampling, tiling, splits
  train/                 training scripts (launchable with !python on Kaggle)
  eval/                  per-condition metrics, size bins, false-alarm counts
  export/                ONNX export, latency benchmark
  notebooks/             Kaggle notebooks that call the scripts
  reports/               figures, error analysis, model card
```

### 5.2 Evaluation protocol (state this in the README)

- Splits: official where they exist; otherwise by video or scene, never by frame.
- Metrics: AP, AP50, small-object AP; recall by pixel-size bin; false alarms per minute on confuser footage.
- Baselines: retrained by you under the same settings, not copied from papers.
- Seeds: three per headline result.
- Leakage check: confirm no video or scene appears in both train and test.

### 5.3 Deliverables

1. Trained weights for one edge and one high-end model per project.
2. Results tables with per-condition breakdowns.
3. Error analysis: a gallery of misses and false alarms with a sentence on each pattern.
4. ONNX files and a latency table.
5. A short demo video on held-out footage.
6. A model card: intended use (decision support with a human in the loop), training data, known failure conditions, licences.
7. A licence table covering every dataset and model.

### 5.4 Suggested order and timeline

| Weeks | Work |
|---|---|
| 1-4 | Project 1 (smaller data, lower risk; proves the pipeline) |
| 5-9 | Project 2 (reuses the pipeline; more data preparation) |
| 10 | Combined write-up, demo, model cards |

### 5.5 Route to an audience

- The iDEX Open Challenge application form has an individual-innovator option; the current deadline was not confirmed, so check idex.gov.in.
- DISC and ADITI rounds are aimed at startups and MSMEs.
- iDEX evaluation headings found (via a third-party site): relevance, innovation, feasibility, capability, viability, implementation potential, defence-mission fit.

### 5.6 Items to verify before starting

- Kaggle quota, disk and dataset-size limits in your own account.
- Contents and licence of every Kaggle copy against the original source.
- FLIR ADAS licence text shown at download.
- Whether attached Kaggle input datasets count against the 20 GB working disk.
- Whether Drone-vs-Bird access is still by signed agreement.

---

## Sources

**Needs**
- [iDEX DISC 14 problem statements](https://idex.gov.in/uploads/challenges/1774433728_800a3a04323d011d9303.pdf)
- [Army Design Bureau compendium 2020](https://www.sidm.in/files/1578051718_Compendium_Problem_Definition_Statement_2020.pdf)
- [The Tribune: counter-drone request, May 2025](https://www.tribuneindia.com/news/defence/army-outlines-its-operational-philosophy-for-deploying-counter-drone-systems)
- [ThePrint: Nabh AI at Inno-Yoddha](https://theprint.in/defence/drone-that-fires-rockets-to-anti-fratricide-ai-system-armys-in-house-innovations-shine-at-inno-yoddha/2391438)
- [iDEX Open Challenge notification](https://www.idex.gov.in//uploads/Open_Challenge_notofication_1.pdf)

**Project 1 datasets**
- [HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) and [paper](https://arxiv.org/pdf/2204.03245)
- [BIRDSAI](https://sites.google.com/view/elizabethbondi/dataset)
- [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)
- [DroneVehicle](https://github.com/VisDrone/DroneVehicle)
- [LLVIP](https://bupt-ai-cz.github.io/LLVIP)
- [Teledyne FLIR ADAS](https://oem.flir.com/solutions/automotive/adas-dataset-form/)
- [KAIST Multispectral](https://github.com/SoonminHwang/rgbt-ped-detection)
- [M3FD / TarDAL paper](https://arxiv.org/pdf/2203.16220)

**Project 2 datasets**
- [Halmstad drone dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset)
- [Anti-UAV](https://github.com/ZhaoJ9014/Anti-UAV)
- [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV)
- [Det-Fly](https://github.com/Jake-WU/Det-Fly)
- [CST Anti-UAV paper](https://arxiv.org/html/2507.23473v2)
- [Drone-vs-Bird challenge](https://wosdetc2020.wordpress.com/drone-vs-bird-detection-challenge/)
- [Anti-UAV survey](https://arxiv.org/html/2504.11967v3)

**Models, baselines and deployment**
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/), [training docs](https://docs.ultralytics.com/modes/train), [Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/), [Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi/)
- [RF-DETR](https://github.com/roboflow/rf-detr)
- [D-FINE](https://github.com/Peterande/D-FINE)
- [SAHI](https://github.com/obss/sahi)
- [VisDrone baselines (EFSI-DETR paper)](https://arxiv.org/pdf/2601.18597)
- [Military-drone YOLO paper trained on a Kaggle T4](https://arxiv.org/pdf/2605.21157)
- [Thermal turbulence augmentation paper](https://arxiv.org/pdf/2204.08745)

**Kaggle limits (secondary guides)**
- [Fastero Kaggle GPU guide](https://fastero.com/blog/kaggle-gpu), [Fastero notebooks guide](https://fastero.com/blog/kaggle-notebooks)
