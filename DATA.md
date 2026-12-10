# Data

## HIT-UAV (core training and evaluation)

| Item | Value |
|---|---|
| Source | https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset |
| Pinned commit | `c5ce70a049d38036fe767b68692c3411ef04e900` (13 Nov 2026) |
| Licence | CC BY 4.0 (GitHub repo licence) |
| Paper | Suo et al., *Scientific Data* 10, 227 (2023), https://doi.org/10.1038/s41597-023-02066-6 |
| Images | 2,898 thermal, 640x512, from `normal_json/{train,val,test}` |
| Labels | `yolo_labels/{train,val,test}` (standard boxes) |
| Split | Official: 2,029 / 290 / 579 |

Boxes per class (counted from the pinned labels on 29 Nov 2026):

| Split | Person | Car | Bicycle | OtherVehicle | Images with no boxes |
|---|---|---|---|---|---|
| train | 8,533 | 5,253 | 3,630 | 102 | 21 |
| val | 1,168 | 719 | 554 | 12 | 3 |
| test | 2,611 | 1,339 | 796 | 34 | 8 |

Notes:

- The COCO JSON also has a fifth class, DontCare (148 boxes in total). The YOLO labels leave it out, and so do we.
- Images with no boxes stay in their split as background images.
- OtherVehicle is rare (102 training boxes, 34 test boxes). Expect its per-class AP to be noisy.
- Filenames carry the capture conditions as `daynight_altitude_angle_weather_frame`, e.g. `0_100_30_0_03307.jpg` is day, 100 m, 30 degrees, sunny, frame 3307. The field meanings are inferred from the order in the repo's `tools/info/scenario.txt` and `weather.txt`. Capture dates are in the COCO JSON (`date_captured`).
- Frames from the same flights appear in train, val and test. See `research/reports/data_analysis.md`, finding 1.

## MONET (added to training)

| Item | Value |
|---|---|
| Source | https://github.com/fabiopoiesi/monet_dataset (data on the authors' FBK SharePoint) |
| Licence | CC BY 4.0 (GitHub repo licence) |
| Paper | Riz et al., CVPR Workshops 2023, https://arxiv.org/abs/2304.05417 |
| Content | About 53k thermal drone frames, 162k boxes, rural dirt-road and runway sites, 20-130 m altitude |
| Official split | 14 train sequences (24.6 GB), 2 val (0.9 GB), 2 test (3.6 GB), one zip per sequence |
| Our use | Every 10th frame in frame-number order. person -> Person, vehicle -> Car, `exclude` regions greyed out. Train and val are merged into HIT-UAV's train and val. MONET test is scored separately. |
| Built by | Kaggle notebook `devgurucodes/thermal-extra-data` (`research/kaggle/thermal-extra-data/prep_extra_data.py`), **version 2** (30 Nov 2026). Training runs copy its `stats.json` into their results file. |

Counts in the version 2 build:

| Split | Sequences | Images | Person boxes | Vehicle -> Car boxes |
|---|---|---|---|---|
| train | 14 | 4,373 | 9,432 | 3,195 |
| val | 2 | 189 | 380 | 98 |
| test | 2 | 724 | 2,238 | 958 |

879 `exclude` regions were greyed out across all splits. All frames are 800x600, 8-bit.

MONET has a single vehicle class, so mapping it to Car is a shortcut. Check that before trusting the Car numbers on MONET.

## BIRDSAI (held out: test only, never trained on)

| Item | Value |
|---|---|
| Source | https://lila.science/datasets/conservationdrones, file `conservation_drones_test_real.zip` (1.76 GB, Google Cloud mirror) |
| Licence | CDLA-Permissive-1.0 |
| Content | Real night thermal drone video of humans and wildlife (African reserves) |
| Our use | TestReal only, every 10th frame. Humans -> Person. Animal boxes are kept apart to count Person false alarms on animals. |
| What it measures | How the detector does somewhere new (different country, camera, terrain and altitude). It covers Person only, because BIRDSAI has no vehicles. |
| Build (test, v3) | 16 TestReal sequences (21,333 frames, no missing frames) -> 2,140 images kept, 649 with people. 2,211 person boxes (53 flagged noisy, i.e. interpolated, so the scorer ignores them); 5,682 animal boxes kept for false-alarm counting. Frames are padded to 5:4. Original sizes vary from about 580x330 to 700x520. |
| Dev set (v3) | `birdsai_dev`, from TrainReal (2.1 GB), never trained on and used for decisions: 32 sequences (40,661 frames, none skipped for gaps) -> 4,079 images kept, 803 with people. 1,262 person boxes (1 noisy); 7,465 animal boxes. |
| Animal-negative probe (7 Dec) | The `+animalneg` runs train on every other animal-only TrainReal sequence (frames with no people, empty labels) as hard negatives. The scorer reports `birdsai_devB`, the dev set without those sequences, for every model, so they are compared on frames none of them saw. The deployed model was not trained with this option, and TestReal is never trained on. |

Kaggle mirrors of BIRDSAI exist (e.g. `manitagarwal/birdsai`), but we use the official LILA file.

### Kaggle copy of HIT-UAV (not used)

`pandrii000/hituav-a-highaltitude-infrared-thermal-dataset` was checked on 29 Nov 2026:

- It has 2,866 images (2,008 / 287 / 571). The 32 missing images are exactly the empty ones listed above, so its split doesn't match the official one.
- It's labelled LGPL-3.0, which doesn't match the original's CC BY 4.0.
