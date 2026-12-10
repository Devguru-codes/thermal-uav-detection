# Product requirements: thermal person and vehicle detection from drones

Status: draft, 2 Dec 2026. Owner: project author. Scope: Project 1 of [the project plan](project_plan.md).

## 1. Problem

Operators who watch thermal drone feeds for people and vehicles tire quickly. They miss small, faint targets, especially at night. Indian defence problem statements ask for help with this:

- **iDEX DISC 14, Army PS 22:** a 360-degree awareness kit that detects humans, vehicles and obstacles with thermal imagers (at least 640x480, detection at 300 m or more).
- **iDEX DISC 14, Army PS 16:** AI video analytics over multi-drone feeds.
- **Army Design Bureau 2020:** AI added to existing surveillance cameras to cut operator fatigue.

Small objects make this hard. With a 640-pixel sensor and a 32-degree lens, a person at 300 m is about 7 pixels tall.

## 2. Product

A detector that marks people and vehicles in thermal drone frames and passes them to a human operator. It is **decision support**: it flags, and a person decides. It does not track individuals across feeds, identify anyone or take any action.

## 3. Users

| User | Need |
|---|---|
| Drone or surveillance operator | Fewer missed people and vehicles, few false alarms, at night as well as by day |
| Evaluator (iDEX panel, reviewer) | Honest numbers: how accuracy changes with altitude, light, object size and new terrain |
| Integrator | A model that runs on an edge board (Jetson class) and a licence that allows handover |

## 4. Goals and non-goals

**Goals**
1. Detect Person, Car, Bicycle and OtherVehicle in thermal aerial imagery.
2. Report accuracy by capture date, altitude, day/night and object size, not one headline number.
3. Measure how the detector does on footage from a new site, camera and country (cross-domain).
4. Provide one edge model and one high-accuracy model, with measured latency.
5. Make every result reproducible from this repo on Kaggle's free tier.

**Non-goals**
- RGB or RGB-thermal fusion in the first version (planned later, see [ROADMAP.md](ROADMAP.md)).
- Face, identity or re-identification of any kind.
- Weapons, targeting or any automatic response.
- Claims about Jetson or Hailo speed without hardware; those are cited, not measured.

## 5. Requirements

### Functional

| ID | Requirement | Status |
|---|---|---|
| F1 | Train YOLO26 and RF-DETR on HIT-UAV with one script and pinned library versions | Done |
| F2 | Splits that hold out whole capture dates, so test frames never neighbour training frames | Done (folds date0–2) |
| F3 | One scorer for every model family: AP25/AP50/AP50-95, per class, per size, altitude and day/night | Done (`research/eval/score.py`) |
| F4 | An operating threshold frozen on validation data (precision ≥ 0.9), then recall and false alarms at it | Done |
| F5 | Cross-domain tests: MONET test (new scenery) and BIRDSAI (held out, never trained on) | Done |
| F6 | Person false alarms on animals (BIRDSAI), the main night-time confuser | Done |
| F7 | Three seeds per headline result, mean and spread | In progress |
| F8 | Tracking (ByteTrack) on video sequences, track-level metrics | Planned |
| F9 | ONNX / TensorRT export with measured T4 latency | Planned |
| F10 | Error gallery and model card | Planned |

### Non-functional

| ID | Requirement |
|---|---|
| N1 | Compute: Kaggle free tier only (2x T4, about 30 GPU-hours a week, 12-hour sessions) |
| N2 | Reproducibility: pinned dataset commit, pinned libraries, seeds, every run's metrics saved |
| N3 | Honesty: in-domain and held-out numbers are labelled separately; no test set is used for decisions until the final run |
| N4 | Licences: a handover-safe (Apache-2.0) model alongside the AGPL-3.0 YOLO models; dataset licences listed |
| N5 | Edge: an edge model under about 10 ms per frame on a Jetson Orin Nano class device (cited figure) |

## 6. Success metrics

| Metric | Target | Current best (2 Dec 2026) |
|---|---|---|
| HIT-UAV mAP50, official split (in-domain) | ≥ 0.85 (paper: YOLOv4 0.8475) | 0.887 RF-DETR-S |
| HIT-UAV mAP50, held-out dates (mean of 3 folds) | Beat plain YOLO26s (0.500, 2 seeds) by more than the seed spread | 0.502 (small MONET mix, 1 seed) |
| Person AP50, held-out dates | ≥ 0.85 | 0.872 on date0, 0.72–0.82 on the other folds |
| Person recall at 0.1 false alarms per image, held-out dates | ≥ 0.6 | 0.58 (P2 head, date0) |
| BIRDSAI Person AP50 (never trained on) | Clearly above zero | ≤ 0.03 for every model so far |
| Edge latency | Measured on T4, cited for Jetson | Not measured yet |

## 7. Data

| Dataset | Role | Link | Licence |
|---|---|---|---|
| HIT-UAV | Core training and evaluation | [GitHub](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset), [paper](https://doi.org/10.1038/s41597-023-02066-6) | CC BY 4.0 |
| MONET | Extra training data; its test split scores new scenery | [GitHub](https://github.com/fabiopoiesi/monet_dataset), [paper](https://arxiv.org/abs/2304.05417) | CC BY 4.0 |
| BIRDSAI | Held-out test (night, new country and camera) | [LILA](https://lila.science/datasets/conservationdrones), [project page](https://sites.google.com/view/elizabethbondi/dataset) | CDLA-Permissive-1.0 |

Details, counts and pinned versions: [DATA.md](../DATA.md).

## 8. Constraints and risks

| Risk | Effect | Mitigation |
|---|---|---|
| HIT-UAV's official split leaks neighbouring frames | Inflated scores (0.88 vs 0.50 honest) | Date-disjoint folds for every decision |
| Only 3 capture dates per test fold | Wide seed spread (up to 0.06 mAP50) | Several seeds; report spread; treat small gains as noise |
| No model transfers to BIRDSAI | The detector may fail at new sites | Report it plainly; study why before claiming field use |
| Urban, short-range scenes | Won't transfer to mountain or desert without new data | State the limit; collect Indian thermal data if a camera is available |
| AGPL-3.0 on YOLO | Source must be released, or a licence bought | Keep RF-DETR (Apache-2.0) as the handover model |
| GPU quota | About 2 large runs a week | A queue that keeps both GPUs busy; short probes on one fold first |

## 9. Milestones

See [ROADMAP.md](ROADMAP.md).

## 10. Open questions

- Why does every model fail on BIRDSAI: altitude, sensor, polarity, or label style?
- Is the small MONET mix's gain for people real across seeds?
- Which model is the final pick: RF-DETR-M (best cross-domain, Apache-2.0) or a YOLO26s with a P2 head (best person recall, faster)?
