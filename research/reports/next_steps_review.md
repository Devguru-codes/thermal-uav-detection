# Next steps and best-model architecture: technical review

Written by Claude Fable 5.2 (high effort) on 30 Nov 2026, from a read-only pass over this project. It was asked two things: what would make the project better, and which architecture and pipeline (preprocessing, data feeding) to use for the best model, with a full discussion.

**Corrections since it was written (checked by Claude Code, 30 Nov 2026):**
- **Ultralytics pin:** it is now `ultralytics==8.4.221` (the baseline's version), not 8.4.220. YOLO26n seed 0 and HIT+MONET YOLO26s seed 0 ran 8.4.220.
- **MONET bit depth:** the version 2 build's stats show `mode_RGB` for every frame. So MONET is 8-bit, and the 16-bit percentile-stretch path in `to_8bit` never ran (item A6's "also check" is settled).
- **YOLO26m:** the HIT-only YOLO26m run on the official split, which this review calls wasteful, has not been pushed. The push loop is paused pending a decision.

Labels: **[verified]** means checked in project files or on the source's own page; **[estimate]** is the author's judgement or arithmetic; **[unverified]** is recollection or a third-party claim.

---

## Summary

- **The two baselines are tied, and the split cannot separate them.** RF-DETR-S scores 0.887 / 0.594 and YOLO26s 0.881 / 0.593 (mAP50 / mAP50-95), one seed each. Every test frame sits a median 3 frames from a training frame, so both are at the memorisation ceiling.
- **Evaluation is the bottleneck, not the model.** The next GPU-hours should go to a date-disjoint split, one shared evaluator, and a fair false-alarm metric. All of that is CPU work.
- **Headline pick:** RF-DETR-M (Apache-2.0) at about 960 px, trained on HIT-UAV plus balanced MONET with a 3-class taxonomy.
- **Edge pick:** RF-DETR-N at 640-768 px with FP16 TensorRT on Orin Nano. D-FINE-S is the fallback if an INT8 or NPU target appears.
- **YOLO26s is the cheap probe.** At about 0.8 GPU-hours per run, use it to settle resolution, data-mix and augmentation questions before spending DETR budget.
- **Do not judge ablations on BIRDSAI TestReal.** Use a separate out-of-domain dev set and touch TestReal once.

## What the RF-DETR-S result changes

1. **It is a tie.** A 0.006 mAP50 gap from one seed on 579 correlated test images is inside any plausible noise band (seed spread of 0.005-0.01 mAP50 is typical for a 2k-image fine-tune [estimate]). Do not write "RF-DETR beats YOLO".
2. **The protocols were not matched.** RF-DETR's training defaults are `square_resize_div_64=True`, `multi_scale="per-batch"` and `expanded_scales=True` [verified in RF-DETR `config.py`]. If that square resize is what the pinned 1.12.1 applies [unverified], a 640x512 frame is stretched to 640x640. That is a 1.25x vertical upsample of people (median aspect 0.6), plus multi-scale training, neither of which the YOLO run had.
3. **RF-DETR converged in about a quarter of the epochs.** It stopped near epoch 39 with patience 15, so the best epoch was about 24. YOLO was still rising at 150. With a leaky val set, "still rising" is at least partly memorisation, so do not buy longer YOLO runs on this split.
4. **The stride-16 worry is weakened, not removed.** Every Apache RF-DETR variant uses a single P4 (stride-16) feature map with patch size 16 [verified]. It still reached Person AP50-95 0.525 where 59% of people are under 16 px. Because the test set is near-duplicate frames, this needs re-checking on a disjoint split.
5. **Per-class numbers cannot be compared between families.** The training script saves per-class AP50 for YOLO, while RF-DETR reports per-class AP50-95.
6. **Multi-GPU RF-DETR works.** The single-GPU `# shortcut` fallback comment is stale for that run.
7. **The SciPy Hungarian-matching warning is not worth fixing.** It is a modest CPU cost on 4 cores [estimate]. Just log seconds per epoch.

---

# Part A: ranked improvements

GPU-hours are Kaggle session hours. All run-time figures are estimates scaled from the measured 47 minutes for YOLO26s (640 px, 150 epochs, 2x T4).

### 1. Date-disjoint HIT-UAV split, used for checkpoint selection too
- **Why here:** 100% of test images are within 50 frames of a training frame (`stats.json`), so no filter on the existing test set can rescue it. Retraining is required. The val set leaks the same way (median gap 2 frames, 22% near-duplicates), so early stopping and best-checkpoint selection currently reward memorisation.
- **How:** group the 9 capture dates into 3 folds, balanced on Person boxes and day/night. Run 3-fold for YOLO26s to show fold variance, and one fixed fold for the DETR runs. Carve the val set from a separate date.
- **Expected effect:** mAP50 falls from about 0.88 to somewhere in 0.70-0.82 [estimate, wide]. The ranking of resolution and model choices may change.
- **Cost:** 1 engineering day (CPU); 2.4 GPU-h for 3 YOLO26s folds.
- **Risk:** dates may map one-to-one to altitude or day/night, which would confound the fold. Tabulate date against altitude, angle and day/night first. Date-disjoint is also not place-disjoint, so say that in the write-up.

### 2. One family-agnostic evaluator over saved predictions
- **Why here:** YOLO and RF-DETR currently report different per-class metrics, and the false-alarm count uses a fixed confidence of 0.25 for both. A sigmoid score from a DETR and a YOLO score are not on a common scale.
- **How:** each model dumps predictions at confidence 0.001 as COCO JSON. One CPU script then computes everything:
  - AP50, AP50-95 and AP25;
  - recall by size bin (under 8, 8-12, 12-16, 16-24, 24-32, over 32 px sqrt-area);
  - breakdowns by altitude, angle and day/night;
  - recall against false positives per image;
  - a merged Vehicle class by remapping at scoring time;
  - cluster-bootstrap confidence intervals over flights or sequences.
- **Cost:** 1.5 engineering days; no GPU beyond the dump (minutes per model).
- **Effect:** no accuracy change. It makes every later comparison trustworthy and moves most evaluation off the GPU quota.

### 3. Fix the BIRDSAI false-alarm metric and protect the hold-out
Problems in `eval/thermal_eval.py`:
- **Narrow definition.** It counts only Person detections with IoU of at least 0.3 against an animal box. A person-sized box on an elephant flank has IoU far below 0.3 and is not counted. False alarms on bushes, rocks and warm ground are not counted at all.
- **Vehicle predictions are ignored.** BIRDSAI has no vehicles, so every Car, Bicycle or OtherVehicle prediction there is a false alarm, apart from any real vehicles the dataset left unlabelled.
- **Fixed threshold.** A model that detects nothing scores zero false alarms. Report false alarms at matched recall, or at a threshold frozen on in-domain val (for example, precision of at least 0.9).
- **Noise and occlusion flags are dropped.** `prep_extra_data.py` reads `r[:8]`, which discards the occlusion and noise columns [format verified on the LILA page]. Noise-flagged boxes should be ignore regions.
- **Wide frames.** If RF-DETR squares its input, BIRDSAI frames as wide as 2:1 get squashed. Pad to the training aspect before inference.

Also fix the protocol: if every ablation is scored on TestReal, it stops being a hold-out. Prepare BIRDSAI TrainReal as an out-of-domain dev set (never trained on, used for decisions) and score TestReal once at the end. The TrainReal download was not checked.

- **Cost:** 1 engineering day; about 1 GPU-h.
- **Risk:** only a handful of the 16 test sequences contain people, so confidence intervals will be wide. Report them anyway.

### 4. Resolution before any architecture change
- **Why here:** validation recall of 0.85 against precision of 0.94 says the model misses things rather than hallucinates them, and the misses are the 59% of people under 16 px. People shrink from 16 px at 60 m to 11-12 px at 120-130 m.
- **How:** YOLO26s at 640, 960 and 1280 on one disjoint fold, plus `yolo26-p2.yaml` at 640 (the file exists [verified]). A P2 head at 640 samples about as densely as P3 at 1280, but its new layers start from random weights.
- **Expected effect:** 5-10 points of recall in the under-16 px bin on the disjoint split; 1-3 mAP50 on the official split [estimate].
- **Cost:** about 6 GPU-h, half a day of engineering.
- **Risk:** `cache="ram"` will run out of memory at 1280 with MONET added. Ultralytics probably caches at the resized resolution and each DDP rank keeps its own copy [unverified], which comes to roughly 24 GB per rank. Use `cache=False` at 960 and above.
- **Tiling:** for 640x512 frames, tiling is an expensive way to upsample. Keep sliced inference as one ablation, for larger imagers.

### 5. Taxonomy: merge Car and OtherVehicle into Vehicle for cross-domain work
- **Why here:** OtherVehicle has 102 training boxes and 34 test boxes, so its AP (0.719) is noise that moves the 4-class mean. Mapping MONET `vehicle` to Car teaches the model that rural pickups and vans are Car, which contradicts HIT's own labels.
- **How:** first remap at scoring time (zero GPU). Then train the mixed runs as Person / Vehicle / Bicycle. Keep the 4-class HIT-only runs solely for the paper-comparable number.
- **Check:** look at about 50 MONET frames for unlabelled bicycles or motorbikes. Unlabelled two-wheelers become negatives for HIT's Bicycle class.
- **Cost:** half a day; no extra runs if folded into item 6.

### 6. Balanced MONET mixing instead of a raw merge
- **Why here:** `add_monet` makes MONET 68% of the training images (4,373 against 2,029), drawn from only 14 sequences at 2 sites. Frame count is not diversity. At 640 px MONET's 800x600 frames are also downscaled to 0.8x, shrinking already small objects.
- **How:** take every 20th MONET frame (about 2.2k, giving roughly 1:1 with HIT; one line at merge time) and train at 960 or above so MONET is not downscaled. Compare three arms on YOLO26s: HIT-only, balanced mix, and MONET-pretrain then HIT fine-tune.
- **Expected effect:** the main lever on out-of-domain Person AP, perhaps 5-15 AP50 on BIRDSAI [guess; the 9-13 AP cross-dataset figure cited in `data_analysis.md` has not been re-checked by the project].
- **Cost:** about 6 GPU-h, half a day.

### 7. Intensity harmonisation and thermal-specific augmentation
- **Why here:** three cameras with three gain-control behaviours. HIT has mean 0.50, std 0.13-0.17 and no clipping. MONET and BIRDSAI have not been measured.
- **Step 1, zero training:** score existing weights on the out-of-domain dev set with and without a test-time percentile stretch (p1-p99), CLAHE, and polarity inversion. About 0.5 GPU-h. If inversion collapses AP, the model is polarity-dependent, which matters because fielded imagers switch between white-hot and black-hot.
- **Step 2:** add train-time augmentation: random inversion (p about 0.3), gamma 0.5-2, contrast scaling, mild blur, row/column fixed-pattern noise, and downscale-then-upscale to simulate range. RF-DETR exposes `aug_config` [field verified, schema not checked].
- **Opinion:** use a global percentile stretch as the fixed step, and CLAHE only as random augmentation. Fixed CLAHE amplifies noise on low-contrast night frames and changes how 10 px targets look.
- **Cost:** 1 day; about 3.5 GPU-h.
- **Risk:** inversion can cost in-domain accuracy. Report both.

### 8. Seeds and confidence intervals, scoped
- Three seeds for the headline configuration only, one seed for ablations.
- Any ablation gap smaller than about twice the seed spread is noise.
- **Cost:** roughly 11 GPU-h for two extra RF-DETR-M seeds [estimate]. This is the single largest line in the budget, so do it last.

### 9. Track-confirmed alerts on BIRDSAI
- **Why here:** BIRDSAI is tracking-format video and the product is decision support. "Alerts per minute after 3-of-5 frame confirmation" is the number an operator cares about.
- **How:** ByteTrack over detections on 2-3 full-rate sequences. Use an MIT-licensed implementation, not the Ultralytics tracker.
- **Cost:** 1 day; about 0.5 GPU-h.
- **Skip:** frame stacking. From a moving drone it needs ego-motion compensation and is out of scope for two weeks.

### 10. Deployment table
- Export to ONNX, build TensorRT FP16 on the Kaggle T4, and time batch 1 end to end.
- The reported 10.3 ms for YOLO26s is PyTorch validation speed; the published TensorRT figure is 2.5 ms [verified on the Ultralytics page]. It is not a deployment number.
- Record which YOLO26 head (one-to-one, or one-to-many with NMS) produced each number. They differ by 0.8 AP on COCO for the `s` model [verified table]. Confirm which is the default for val and predict on the pinned version.
- INT8 only for the CNN models. Jetson numbers stay cited, not measured.
- **Cost:** 1 day; 1 GPU-h.

### 11. Presentation for iDEX
- **Range table.** Convert recall by pixel size into range per lens. At a 32-degree field of view on a 640 px sensor, a 1.8 m person at 300 m is about 7 x 2 px, under 4 px sqrt-area, which is below HIT's 10th percentile of 10.9 px [estimate]. A 35-40 mm lens on a 12 micron core (about 12 degrees) puts a person at 300 m near HIT's median footprint. Side-on ground views differ from aerial views, so label this as indicative.
- **Viewpoint honesty.** PS 22 is a vehicle-mounted kit, and all three datasets are aerial. Either pitch at PS 16 (multi-drone feeds) or add a ground-level test-only set. ITDAV-25 and FLIR ADAS are candidates; their licences and access are unverified.
- **Other items:** model card, licence table, and a miss / false-alarm gallery.
- **Cost:** 1.5 days; no GPU.

### 12. Lower priority
- **More datasets:** M3OT is vehicles only, and Person is the limiting class. RGBT-Tiny has no licence stated, so test-only at most. WIT-UAS and NII-CU are worth adding only as a second held-out person set. All unverified.
- **Tiny-object copy-paste:** Ultralytics `copy_paste` requires polygon labels [verified in docs], so box-only data needs custom code. About 1 day for an uncertain gain.
- **Animal hard negatives:** these would have to come from BIRDSAI TrainReal, which breaks the "never seen this camera" claim. Frame it instead as a separate adaptation experiment: how many target-domain frames buy how much.
- **Distillation:** MONET is already fully labelled, so pseudo-labelling adds little. Train the small model on the same data.

### Wrong or wasteful in the current setup
1. **Queued YOLO26n/m on the official split.** All sizes will land near 0.86-0.90 and the ranking will mean little. Keep `n` as the edge reference; cancel `m` and re-point it at the disjoint split.
2. **MONET val merged into leaky HIT val** for checkpoint selection (`add_monet`).
3. **MONET `exclude` regions painted with a flat median rectangle.** This is acceptable, but record the count; the model can learn the rectangle.
4. **Idle capacity.** If quota is charged per session rather than per GPU [unverified], run two single-GPU YOLO jobs in one session with `CUDA_VISIBLE_DEVICES` for short runs. Confirm on the quota page.
5. **RF-DETR patience of 15 on a 290-image leaky val.** Cut to about 8 and stop on the EMA metric.

---

# Part B: the model to bet on

## Picks

**Headline: RF-DETR-M at about 960 px, HIT + balanced MONET, 3 classes.**
- Apache-2.0 [verified], so handover-safe.
- Already wired into `hituav_train.py`, pinned, and multi-GPU works.
- It matched YOLO26s in a quarter of the epochs.
- The DINOv2 backbone is the most plausible source of cross-domain robustness [expectation, untested here], and cross-domain is the number that matters.

**Edge: RF-DETR-N at 640-768 px, FP16 TensorRT on Orin Nano.**
- Same code, same export path, Apache-2.0.
- 30.5M parameters; 2.3 ms on T4 at 384 px [verified], so roughly 6-9 ms on T4 at 640-768 px [estimate].
- Fallback: D-FINE-S (10M parameters, 3.49 ms at 640 px, Apache-2.0 [verified]) if the target becomes INT8, an NPU, or CPU-only.
- YOLO26n stays in the table as the AGPL speed reference.

## Architecture (RF-DETR-M; configuration verified from the repository)

| Part | Detail |
|---|---|
| Backbone | DINOv2-small with windowed attention (`dinov2_windowed_small`), patch 16, `num_windows=2`, features tapped at blocks 3, 6, 9, 12 |
| Neck | Multi-level projector fusing the four taps into one P4 map, stride 16, 256 channels |
| Head | 4-layer deformable-attention decoder, 2 sampling points, 300 queries, Group-DETR with 13 groups at training time |
| Post-processing | NMS-free; top-k by score |
| Parameters | 33.7M (fused) |
| Latency | 4.4 ms at 576 px on T4, TensorRT FP16, batch 1 [published]; about 13-18 ms at 960 px [estimate]; 35-50 ms on Orin Nano [rough estimate, no hardware] |

**Is a stride-4 level needed for 15 px people?** Not as a head change. Changing `projector_scale` would discard pretrained projector and decoder weights [unverified that only P4 weights exist]. Upsample the input instead. At 960 px one token covers about 10.7 x 8.5 native HIT pixels, close to a P3 level on the native frame, so a median person spans about 1.5-2 tokens instead of under 1. If the under-12 px bin is still poor, go to 1152-1280 px before touching the architecture.

## Input and preprocessing

- **Resolution:** 960 px (divisible by 64). Confirm memory with a 20-minute smoke test at 896, 960 and 1024; batch 2 per T4 with mixed precision is expected [estimate].
- **Resize:** keep RF-DETR's square resize for HIT (5:4) and MONET (4:3). The stretch is similar for both (1.25x and 1.33x) and needs no code.
- **BIRDSAI:** pad each frame to 5:4 with its median value first, so wide frames are not squashed.
- **Channels:** replicate grey to 3 channels. This keeps the pretrained patch embedding.
- **Normalisation:** ImageNet mean and std, because that is what the backbone was pretrained with. Dataset statistics gain nothing once a per-image stretch is applied.
- **Harmonisation:** per-image p1-p99 stretch at train and test, adopted only if the test-time comparison in A7 shows it helps. CLAHE is random augmentation only.
- **Report native pixel-size histograms** for MONET and BIRDSAI people beside HIT's, so scale mismatch is visible.

## Data feeding

- **Mix:** HIT train (about 2k, date-disjoint fold) plus every 20th MONET frame (about 2.2k). That gives about 1:1 by dataset with no sampler code.
- **Classes:** Person, Vehicle, Bicycle. No class re-weighting is needed after the merge.
- **Batch:** 2 per GPU x 2 GPUs x 4 accumulation steps, for an effective 16.
- **Augmentation:** RF-DETR defaults (per-batch multi-scale, expanded scales, horizontal flip), plus the thermal set from A7 through `aug_config`. No vertical flip, because the 30-60 degree oblique views are not flip-symmetric. No mosaic or mixup; RF-DETR does not use them and the baseline did not need them.
- **Tiling:** none for training or inference at these frame sizes.
- **Throughput on 4 cores:** at roughly 10 images per second on the GPUs [estimate], JPEG decode and resize are not the bottleneck. Keep the default 2 workers per rank and leave headroom for the CPU Hungarian matching.
- **Val for checkpoint selection:** one held-out HIT date plus the 2 MONET val sequences. Never BIRDSAI.

## Training recipe

- **Initialisation:** the released RF-DETR-M checkpoint.
- **Learning rates:** 1e-4 for the decoder and 1.5e-4 for the encoder (the defaults that produced 0.887). One ablation at an encoder rate of 3e-5, judged on the out-of-domain dev set.
- **EMA:** 0.993 (default).
- **Schedule:** 40-epoch cap, early stopping with patience 8 on the EMA metric.
- **Freezing and size curriculum:** none.
- **Seeds:** 3 for this configuration.
- **Time:** about 8 minutes per epoch, so 5-6 hours per run [estimate, plus or minus 50%]. That fits one 12-hour session. Use `resume` if it does not [field verified; behaviour untested].
- **Budget:** three seeds cost about 17 GPU-h, which is why seeds 2 and 3 go in week 2.

## Evaluation and thresholds

| Set | Report |
|---|---|
| HIT official (4-class, HIT-only models) | mAP50, mAP50-95; labelled in-domain, for paper comparison only |
| HIT date-disjoint | mAP50, mAP50-95, per-class AP at both IoU settings, recall by size bin, by altitude band (60-80, 90-110, 120-130 m), angle, day/night |
| MONET test (2 sequences) | Person AP and Vehicle AP, with predictions merged to Vehicle |
| BIRDSAI TestReal (once) | Person AP50 and AP25; recall at 0.1 and 1 false positives per image; all-class false alarms per 100 frames; Person-on-animal false alarms per 100 animal frames; per-sequence table |

- **IoU:** 0.5 primary; 0.25 secondary for boxes under 16 px.
- **Animal overlap:** prediction centre inside the animal box, or at least 50% of the prediction's area inside it, instead of IoU of at least 0.3.
- **Operating threshold:** frozen on in-domain val at precision of at least 0.9, per model.
- **Confidence intervals:** cluster bootstrap over flights or sequences, with seed mean and range.

## Pipeline

```
 HIT-UAV (date folds)   MONET (every 20th)      BIRDSAI TrainReal   BIRDSAI TestReal
 640x512, 4 classes     800x600, person/veh     OOD dev (no train)  final, scored once
        |                      |                       |                  |
        +----------+-----------+                       +--------+---------+
                   v                                            v
   class remap -> Person / Vehicle / Bicycle        pad to 5:4 (median fill),
   grey -> 3 channels, [p1-p99 stretch if A7 wins]  noise-flag boxes -> ignore
                   |                                            |
   ~1:1 dataset mix, effective batch 16                         |
                   v                                            |
   aug: multi-scale, hflip, inversion, gamma,                   |
        contrast, blur, stripe noise, down-up scale             |
                   v                                            |
   RF-DETR-M @ 960: DINOv2-S windowed (patch 16)                |
     -> P4 projector (stride 16, 256 ch)                        |
     -> 4-layer deformable decoder, 300 queries                 |
   EMA; checkpoint chosen on HIT held-out date + MONET val      |
                   v                                            v
   top-k, no NMS -> predictions at conf 0.001 -> COCO JSON  <---+
                   v
   one CPU evaluator: AP50 / AP50-95 / AP25, size-bin recall, altitude / angle /
   day-night, recall vs false positives per image, animal and all-class false
   alarms, cluster-bootstrap CI
                   v
   [stretch] ByteTrack 3-of-5 confirmation -> alerts per minute
   ONNX -> TensorRT FP16 -> batch-1 latency
```

---

# Part C: trade-offs, counter-arguments, and cheap deciders

### YOLO26 vs RF-DETR vs D-FINE for tiny thermal targets
- **For RF-DETR:** tied in-domain, converges fast, Apache-2.0, already integrated, and has a self-supervised backbone.
- **Against it:** a single stride-16 map is the wrong prior for 10 px targets, and the tie comes from a memorisable test set with a stretch advantage. Its cost grows faster with resolution than a CNN's, so "just upsample" is more expensive for it.
- **For D-FINE:** stride-8 features, a CNN backbone, a third of the parameters at the `S` size, and friendlier to INT8. On engineering merit it is probably the better edge model.
- **Against it:** it is research code and needs 1.5-2 days of integration. Its Objects365-pretrained weights carry a dataset-terms caveat [stated in its README], which complicates a handover story.
- **For YOLO26:** cheapest per experiment, a P2 config exists, and it has a small-target label-assignment change (STAL) [verified as described; effect here untested].
- **Against it:** AGPL-3.0.
- **Decider:** recall in the under-12 px and 12-16 px bins on the disjoint fold at matched input scale, for YOLO26s and RF-DETR-S/M. About 4 GPU-h. If RF-DETR trails by more than 5 points there, time-box a 1-day D-FINE-S spike.

### Higher resolution vs tiling vs P2
- **Position:** resolution.
- **Counter-argument:** a P2 head keeps input cost at 640 and is cheaper on the edge than 1280 everywhere. Tiling is what a 1280x1024 imager would need.
- **Decider:** the four YOLO26s runs in A4, plus one sliced-inference pass on the 640 model. Compare under-16 px recall against measured latency.

### Mixing MONET vs pretraining on it
- **Position:** mix, because the target is cross-domain and fine-tuning on HIT will forget rural scenes.
- **Counter-argument:** MONET has no bicycles and a different vehicle population, so mixing can hurt HIT Bicycle and Vehicle AP. Pretrain-then-fine-tune gives the best HIT number.
- **Decider:** the three-arm YOLO run in A6, scored on disjoint HIT, MONET test, and the out-of-domain dev set.

### Person-only vs multi-class
- **Position:** keep 3 classes. Both families use per-class sigmoid outputs, so vehicle classes cost Person little, and PS 22 asks for vehicles.
- **Counter-argument:** a person-only model avoids every taxonomy conflict and matches BIRDSAI exactly.
- **Decider:** one person-only YOLO26s run, about 1.5 GPU-h. If out-of-domain Person AP rises by more than the seed noise, ship a person-specialist alongside.

### What could make the BIRDSAI number misleading
- **Looks worse than reality:**
  - boxes are loose and partly interpolated (BIRDSAI's noise labels are interpolated from neighbouring frames [verified on the LILA page]), so IoU 0.5 fails on correct detections of 10 px targets;
  - noise-flagged frames are counted as ground truth;
  - wide frames are squashed;
  - gain control and polarity differ from the training cameras.
- **Looks better than reality:**
  - one or two long, easy sequences dominate frame-weighted AP;
  - every-10th-frame samples are still correlated;
  - a low-recall model reports few false alarms;
  - the current metric misses background and partial-animal false alarms and ignores vehicle-class predictions;
  - decisions tuned on TestReal inflate it.
- **Remedy:** AP25 beside AP50, the per-sequence table, matched-recall false alarms, and the dev/test separation.

### Counter-arguments to the headline pick
- The run-time and memory figures at 960 px are estimates. If RF-DETR-M needs batch 1 or 10 hours per run, three seeds do not fit.
- The cross-domain advantage of DINOv2 on thermal is a belief, not a measurement.
- If either fails, the fallback is RF-DETR-S at 768-896 px, and the YOLO26s reference becomes the practical best model with an AGPL caveat.

---

# Two-week Kaggle plan

Budget is 60 GPU-h; about 43 are planned and the rest is slack for failures. At most two GPU sessions run at once, so pair one long DETR run with a chain of short YOLO runs. All hours are estimates.

**Week 1 (about 21 GPU-h)**

| Order | Work | GPU-h | Parallel with |
|---|---|---|---|
| Days 1-2 | CPU: date folds, shared evaluator, BIRDSAI TrainReal dev set with noise flags and padding, MONET checks (vehicle types, bicycles), size histograms | 0 | Existing runs finishing |
| 1 | YOLO26s, 3 date folds, 640 px | 2.4 | Two folds in one or two sessions |
| 2 | Test-time harmonisation and polarity A/B on existing weights | 0.5 | Run 1 |
| 3 | Resolution probe: YOLO26s at 960 and 1280, P2 at 640, one fold | 6 | RF-DETR smoke test (0.5) |
| 4 | Data-mix probe: HIT-only, balanced mix, pretrain-then-fine-tune, 3 classes | 6 | Run 5 |
| 5 | RF-DETR-M headline, seed 0, 960 px | 5.5 | Run 4 |
| | Prediction dumps | 0.5 | |

**Week 2 (about 22 GPU-h)**

| Order | Work | GPU-h | Parallel with |
|---|---|---|---|
| 6 | RF-DETR-M seeds 1 and 2 | 11 | Each other |
| 7 | RF-DETR-M HIT-only at 960 px (control for the MONET effect) | 3 | Run 8 |
| 8 | RF-DETR-N edge model; YOLO26n on the same data | 4 | Run 7 |
| 9 | Thermal augmentation ablation, YOLO26s | 1.5 | Run 10 |
| 10 | TensorRT FP16 latency, ByteTrack on full-rate BIRDSAI, single final TestReal scoring | 2.5 | Run 9 |
| Optional | D-FINE-S spike, only if the Part C decider triggers it | 4 | From slack |

Cut order if short on quota: run 9, then seed 2, then run 7.

---

**Not checked by the reviewer:**
- measured RF-DETR epoch time and memory at 960 px;
- MONET's vehicle mix;
- BIRDSAI frame overlays and the TrainReal download;
- Kaggle's quota metering for T4 x2;
- the `aug_config` schema;
- RF-DETR's effective resize on the pinned 1.12.1.

**Main risk:** every expected-effect and run-time figure is an estimate, so run the 20-minute smoke test and the date-disjoint baseline before committing the DETR budget.

Sources:
- [RF-DETR repository](https://github.com/roboflow/rf-detr)
- [RF-DETR config.py](https://raw.githubusercontent.com/roboflow/rf-detr/develop/src/rfdetr/config.py)
- [D-FINE repository](https://github.com/Peterande/D-FINE)
- [Ultralytics YOLO26 model configs](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/26)
- [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- [Ultralytics configuration docs](https://docs.ultralytics.com/usage/cfg/)
- [BIRDSAI on LILA](https://lila.science/datasets/conservationdrones)
- [MONET paper abstract](https://arxiv.org/abs/2304.05417)
- [Free Cloud GPUs in 2026 (third-party, on Kaggle quota)](https://gpuperhour.com/blog/free-cloud-gpus-and-credits)
