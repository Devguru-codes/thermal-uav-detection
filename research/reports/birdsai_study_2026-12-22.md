# Why people are missed on BIRDSAI (22 Dec)

Notebook `thermal-birdsai-why` (`research/eval/birdsai_study.py`). It uses BIRDSAI **dev** only, on the 2,754 animal-free frames, which hold all 1,261 scored people. TestReal was not opened. Two fold-date0 models, both trained on HIT-UAV + every 20th MONET frame: YOLO26s-P2 (the deployed recipe, not the deployed weights) and RF-DETR-S. HIT-UAV's held-out date and MONET test are the comparison.

**Short answer:** the failure has several causes. Low contrast is the largest one measured, and loose labels lower the score on top of it. Labels are not misplaced, and size is a cause in only one sequence. The best changed input still reaches only 0.17 Person AP50, so no input trick tested here makes the detector usable at this site. **Training on low-contrast images did not help either** ([follow-up, 23 Dec](#follow-up-training-on-low-contrast-images-23-dec)), so low contrast alone does not explain the failure.

## What was found

| Possible cause | Evidence | Verdict |
|---|---|---|
| Labels in the wrong place | A labelled person's warm spot stands 4.2 standard deviations above its surroundings (HIT-UAV 5.3, MONET 2.5), and in the picture below the labels sit on warm spots | No |
| People too small | Median label 13 x 23 px, HIT-UAV 13 x 20, MONET 8 x 15. A 2x zoom does not help: AP50 0.013 → 0.004 (YOLO), 0.118 → 0.080 (RF-DETR) | No, except in one sequence (9 x 9 px) |
| Low contrast | People are 51 grey levels (of 255) warmer than their surroundings, against 105 on HIT-UAV and 101 on MONET. Matching each frame's brightness and contrast to HIT-UAV cuts people with no Person box nearby from 79% to 55% (YOLO) and from 47% to 28% (RF-DETR) | **Yes, the largest cause measured** |
| Loose labels | The warm spot fills 59% x 66% of the label's width and height, against 75% x 81% on HIT-UAV. YOLO's boxes are 68% x 77% of the label, so their median overlap is 0.35, under the 0.5 that counts as found | **Yes, second** |
| Called another class | 0.1% (YOLO), 2% (RF-DETR) | No |

- **Most people are not found at all.** With the original frames YOLO has no Person box (score ≥ 0.05) near 79% of people. Counting any detection whose centre is inside the label only lifts its score from 0.013 to 0.090, so box shape is not the main problem on dev.
- **RF-DETR finds more people but ranks them low.** 31% of people have a good box, yet AP50 is 0.118, because those boxes score 0.26 (median) and false alarms outrank them. Contrast matching raises that median to 0.69.
- **Loose labels matter once people are found.** With contrast matched, resizing every box by one constant takes RF-DETR from 0.172 to 0.292 AP50 and YOLO from 0.027 to 0.118. The constant is measured on the same people, so this shows how much label style costs; it is not a result to claim.
- **Light blur helps YOLO only:** AP50 0.013 → 0.105 (RF-DETR 0.118 → 0.133). Its boxes also grow to nearly the label's size, so part of the gain is label style again.
- **Every fix costs accuracy on MONET.** Contrast matching takes MONET Person AP50 from 0.758 to 0.720 (YOLO) and from 0.691 to 0.579 (RF-DETR); blur takes YOLO to 0.601. Nothing here should be switched on in the backend.
- **The sequences fail for different reasons:**

| Sequence | People measured | What is different | AP50, YOLO / RF-DETR |
|---|---|---|---|
| `067_059` | 6 | Large (51 px tall), high contrast: like the training data | 0.945 / 0.931 |
| `364_000` | 377 | Low contrast (57) | 0.000 / 0.254 |
| `363_000` | 342 | Lowest contrast (43), loose labels | 0.025 / 0.165 |
| `067_050` | 138 | Low contrast (44); boxes cover two people or are too large | 0.043 / 0.147 |
| `354_000` | 260 | Good contrast (84) but only 9 x 9 px, among warm rocks | 0.001 / 0.013 |
| `067_052` | 33 | People beside larger warm objects; boxes cover the whole group, 3.6x too wide | 0.000 / 0.019 |

![Green = label, yellow = warm spot, red = the highest-scoring Person box nearby from YOLO26s-P2](birdsai_study_2026-12-22.png)

## What it means

- Low contrast matters at test time, but teaching the model low contrast is not the fix (follow-up below). What is left is footage from more sites and cameras, which has not been tested.
- With contrast matched, 55% (YOLO) and 28% (RF-DETR) of people still have no box nearby. This study does not explain those.
- AP50 on BIRDSAI is harsher than on HIT-UAV because of the looser labels. Report AP25 next to it.

## Follow-up: training on low-contrast images (23 Dec)

Same recipe as the YOLO model above (YOLO26s-P2, HIT-UAV + every 20th MONET frame, fold date0, seed 0), plus a copy of each of the 1,587 training images with its contrast cut to 30-80% around the image mean (`+lowcon`). Epochs were halved, so the number of training steps is the same. Notebooks `thermal-yolo26s-p2-hitmonet20-date0-lowcon-s0`, `thermal-score-lowcon` and `thermal-score-lowcon-boxes`.

**Rule fixed before the run:** it helps if Person AP50 on the animal-free dev frames is above 0.072 (the best of the three existing seeds plus 0.05).

| | With low-contrast copies (1 seed) | Same recipe without, seeds 0 / 1 / 2 |
|---|---|---|
| **BIRDSAI dev Person AP50, animal-free** | **0.024: did not pass** | 0.013 / 0.022 / 0.018 |
| BIRDSAI dev Person AP25, animal-free | 0.077 | 0.057 / 0.093 / 0.089 |
| People with no Person box nearby | 78% | 79% / 65% / 72% |
| Person false alarms per 100 animal frames, all dev frames | 105 | 71 / 107 / 33 |
| HIT-UAV held-out date, mAP50 | 0.499 | 0.529 / 0.516 / 0.515 |
| HIT-UAV held-out date, Person AP50 | 0.825 | 0.850 / 0.871 / 0.841 |
| MONET test, Person AP50 | 0.699 | 0.758 / 0.695 / 0.691 |

- **No gain at the new site.** Every BIRDSAI number is inside, or within 0.003 of, the range of the three existing seeds.
- **A small cost at home, if any.** HIT-UAV mAP50 and Person AP50 are both below all three seeds, by less than the 0.05 noise rule.
- The option stays in the training script but is not used, and the deployed model is unchanged.
- One seed and one fold, on YOLO only. RF-DETR was not tried. A gain smaller than 0.05 would not have been noticed.

## Limits

- Six sequences with people, and three of them hold 85% of the people measured. Frames from one sequence look alike, so 1,261 labels are far fewer independent cases. No confidence intervals were computed.
- One seed per model, and the YOLO seed used here is the worst of three on this measure: the share of people with no box nearby is 79%, 65% and 72% for seeds 0, 1 and 2. Differences under 0.05 AP50 are noise by this project's rule; RF-DETR's gain from contrast matching (0.054) only just passes it.
- "Matched" changes brightness and contrast together, so the two are not separated.
- The warm-spot measure is made on 1,156 of the 1,261 people; labels at the frame edge or under 3 px are left out. It starts from the brightest pixel inside the label, so its near-zero offsets alone would not prove the labels are well placed.
- Fourteen model and input combinations were tried on dev. They explain the failure; they are not a tuned result. TestReal was not rescored.
- The original input, rerun here, reproduces the saved predictions' AP50 (0.013 and 0.118), so the changed-input rows are comparable with them.

## Full tables

blob = the warm spot, as a fraction of the label. pred = the highest-scoring Person box near the label, as a fraction of the label. AP50_resized uses the constant described above.

### 1. Labelled people (no model)

| data | people | median_w | median_h | median_contrast | median_snr | share_contrast_under_20 | share_colder_than_surroundings | blob_w | blob_h | blob_dx | blob_dy | blob_iou | share_blob_iou_50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hit_test | 4728 | 13.000 | 20.000 | 105.000 | 5.291 | 0.002 | 0.015 | 0.750 | 0.810 | 0.000 | 0.000 | 0.538 | 0.581 |
| monet_test | 2194 | 8.000 | 15.000 | 101.000 | 2.454 | 0.054 | 0.105 | 1.414 | 1.125 | 0.000 | 0.000 | 0.453 | 0.466 |
| birdsai_dev | 1156 | 13.000 | 23.000 | 51.000 | 4.234 | 0.010 | 0.039 | 0.593 | 0.655 | 0.000 | 0.000 | 0.337 | 0.173 |
| birdsai 0000000067_0000000050 | 138 | 11.000 | 17.000 | 43.975 | 5.030 | 0.007 | 0.000 | 0.569 | 0.643 | 0.000 | -0.069 | 0.286 | 0.029 |
| birdsai 0000000067_0000000052 | 33 | 11.000 | 19.000 | 50.000 | 3.391 | 0.000 | 0.000 | 1.786 | 1.130 | -0.536 | 0.239 | 0.304 | 0.182 |
| birdsai 0000000067_0000000059 | 6 | 21.500 | 51.000 | 86.000 | 5.791 | 0.000 | 0.000 | 0.660 | 0.686 | -0.010 | -0.024 | 0.422 | 0.167 |
| birdsai 0000000354_0000000000 | 260 | 9.000 | 9.000 | 84.175 | 3.888 | 0.038 | 0.173 | 0.556 | 0.551 | 0.000 | 0.042 | 0.254 | 0.015 |
| birdsai 0000000363_0000000000 | 342 | 13.000 | 24.000 | 43.000 | 3.961 | 0.003 | 0.000 | 0.583 | 0.625 | 0.031 | 0.000 | 0.360 | 0.067 |
| birdsai 0000000364_0000000000 | 377 | 26.000 | 41.000 | 57.000 | 4.641 | 0.000 | 0.000 | 0.615 | 0.818 | -0.028 | 0.012 | 0.461 | 0.430 |

### 2. Saved predictions against labels

| run | data | frames | AP50 | AP25 | AP_centre | AP50_resized | good box | seen, box off | called another class | nothing there | pred_w | pred_h | pred_dx | pred_dy | pred_iou | pred_score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26s-p2_hitmonet20_date0_s0 | hit_test | 1215 | 0.850 | 0.894 | 0.893 | 0.848 | 0.798 | 0.093 | 0.002 | 0.107 | 1.032 | 1.018 | 0.003 | 0.003 | 0.773 | 0.715 |
| yolo26s-p2_hitmonet20_date0_s0 | monet_test | 724 | 0.758 | 0.819 | 0.819 | 0.762 | 0.710 | 0.117 | 0.000 | 0.173 | 1.052 | 1.027 | 0.001 | -0.002 | 0.751 | 0.667 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai_dev | 2754 | 0.013 | 0.057 | 0.090 | 0.039 | 0.031 | 0.180 | 0.001 | 0.788 | 0.676 | 0.772 | -0.014 | -0.026 | 0.347 | 0.335 |
| rfdetr-s_hitmonet20_date0_s0 | hit_test | 1215 | 0.912 | 0.938 | 0.936 | 0.909 | 0.895 | 0.096 | 0.000 | 0.008 | 1.077 | 1.033 | 0.007 | 0.003 | 0.759 | 0.812 |
| rfdetr-s_hitmonet20_date0_s0 | monet_test | 724 | 0.691 | 0.766 | 0.763 | 0.697 | 0.719 | 0.191 | 0.000 | 0.089 | 1.089 | 1.061 | -0.012 | 0.006 | 0.701 | 0.782 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai_dev | 2754 | 0.118 | 0.170 | 0.173 | 0.125 | 0.313 | 0.198 | 0.020 | 0.469 | 0.860 | 0.946 | -0.030 | -0.022 | 0.574 | 0.260 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000067_0000000050 | 105 | 0.043 | 0.267 | 0.309 | 0.016 | 0.100 | 0.450 | 0.000 | 0.450 | 1.602 | 1.185 | 0.009 | -0.069 | 0.378 | 0.375 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000067_0000000052 | 88 | 0.000 | 0.001 | 0.001 | 0.000 | 0.000 | 0.394 | 0.000 | 0.606 | 3.569 | 1.839 | -0.770 | -0.047 | 0.137 | 0.519 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000067_0000000059 | 51 | 0.945 | 0.945 | 0.945 | 0.945 | 0.875 | 0.125 | 0.000 | 0.000 | 0.938 | 0.861 | 0.008 | -0.003 | 0.710 | 0.661 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000354_0000000000 | 176 | 0.001 | 0.002 | 0.002 | 0.002 | 0.004 | 0.000 | 0.000 | 0.996 | 0.597 | 0.983 | -0.006 | -0.075 | 0.526 | 0.060 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000363_0000000000 | 279 | 0.025 | 0.355 | 0.392 | 0.371 | 0.048 | 0.261 | 0.000 | 0.691 | 0.606 | 0.678 | 0.002 | -0.010 | 0.360 | 0.347 |
| yolo26s-p2_hitmonet20_date0_s0 | birdsai 0000000364_0000000000 | 796 | 0.000 | 0.008 | 0.059 | 0.017 | 0.000 | 0.125 | 0.002 | 0.873 | 0.468 | 0.434 | -0.043 | -0.072 | 0.200 | 0.132 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000067_0000000050 | 105 | 0.147 | 0.489 | 0.493 | 0.122 | 0.293 | 0.607 | 0.014 | 0.086 | 1.397 | 1.106 | -0.007 | -0.046 | 0.404 | 0.449 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000067_0000000052 | 88 | 0.019 | 0.075 | 0.084 | 0.003 | 0.000 | 0.758 | 0.000 | 0.242 | 3.631 | 1.965 | -0.686 | -0.113 | 0.137 | 0.334 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000067_0000000059 | 51 | 0.931 | 0.931 | 0.931 | 0.897 | 0.625 | 0.375 | 0.000 | 0.000 | 0.827 | 0.822 | -0.023 | 0.003 | 0.570 | 0.838 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000354_0000000000 | 176 | 0.013 | 0.017 | 0.017 | 0.001 | 0.069 | 0.118 | 0.065 | 0.748 | 1.225 | 1.454 | 0.038 | -0.015 | 0.297 | 0.110 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000363_0000000000 | 279 | 0.165 | 0.208 | 0.208 | 0.189 | 0.147 | 0.068 | 0.006 | 0.779 | 0.794 | 0.768 | -0.015 | -0.022 | 0.543 | 0.098 |
| rfdetr-s_hitmonet20_date0_s0 | birdsai 0000000364_0000000000 | 796 | 0.254 | 0.312 | 0.317 | 0.282 | 0.600 | 0.176 | 0.009 | 0.215 | 0.760 | 0.923 | -0.035 | -0.017 | 0.638 | 0.293 |

### 3. Changed inputs

| run | input | data | frames | AP50 | AP25 | AP_centre | AP50_resized | good box | seen, box off | called another class | nothing there | pred_w | pred_h | pred_dx | pred_dy | pred_iou | pred_score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolo26s-p2_hitmonet20_date0_s0 | plain | birdsai_dev | 2754 | 0.013 | 0.058 | 0.090 | 0.039 | 0.031 | 0.180 | 0.001 | 0.788 | 0.676 | 0.772 | -0.014 | -0.026 | 0.347 | 0.335 |
| yolo26s-p2_hitmonet20_date0_s0 | plain | monet_test | 724 | 0.758 | 0.819 | 0.819 | 0.762 | 0.710 | 0.117 | 0.000 | 0.173 | 1.052 | 1.027 | 0.001 | -0.002 | 0.751 | 0.667 |
| yolo26s-p2_hitmonet20_date0_s0 | match | birdsai_dev | 2754 | 0.027 | 0.151 | 0.198 | 0.118 | 0.070 | 0.377 | 0.000 | 0.554 | 0.621 | 0.651 | -0.015 | -0.015 | 0.330 | 0.492 |
| yolo26s-p2_hitmonet20_date0_s0 | match | monet_test | 724 | 0.720 | 0.803 | 0.802 | 0.735 | 0.689 | 0.132 | 0.000 | 0.179 | 1.088 | 1.046 | 0.001 | -0.004 | 0.734 | 0.647 |
| yolo26s-p2_hitmonet20_date0_s0 | flat | birdsai_dev | 2754 | 0.029 | 0.129 | 0.155 | 0.092 | 0.081 | 0.363 | 0.005 | 0.551 | 0.593 | 0.644 | -0.016 | -0.011 | 0.342 | 0.528 |
| yolo26s-p2_hitmonet20_date0_s0 | flat | monet_test | 724 | 0.667 | 0.760 | 0.761 | 0.687 | 0.655 | 0.132 | 0.000 | 0.212 | 1.105 | 1.059 | -0.002 | 0.006 | 0.715 | 0.679 |
| yolo26s-p2_hitmonet20_date0_s0 | blur | birdsai_dev | 2754 | 0.105 | 0.130 | 0.134 | 0.111 | 0.210 | 0.090 | 0.001 | 0.699 | 0.897 | 0.954 | -0.048 | -0.018 | 0.660 | 0.378 |
| yolo26s-p2_hitmonet20_date0_s0 | blur | monet_test | 724 | 0.601 | 0.732 | 0.731 | 0.658 | 0.557 | 0.131 | 0.000 | 0.311 | 1.170 | 1.110 | 0.001 | 0.010 | 0.710 | 0.610 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2 | birdsai_dev | 2754 | 0.004 | 0.043 | 0.096 | 0.028 | 0.025 | 0.239 | 0.003 | 0.732 | 0.621 | 0.669 | -0.024 | -0.016 | 0.277 | 0.295 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2 | monet_test | 724 | 0.744 | 0.789 | 0.792 | 0.741 | 0.713 | 0.106 | 0.000 | 0.181 | 0.979 | 0.990 | -0.003 | 0.006 | 0.757 | 0.703 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2+match | birdsai_dev | 2754 | 0.016 | 0.054 | 0.102 | 0.036 | 0.050 | 0.262 | 0.003 | 0.685 | 0.585 | 0.634 | -0.014 | -0.001 | 0.261 | 0.350 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2+match | monet_test | 724 | 0.735 | 0.794 | 0.795 | 0.744 | 0.730 | 0.116 | 0.000 | 0.154 | 1.011 | 1.001 | -0.002 | 0.002 | 0.757 | 0.695 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2+flat | birdsai_dev | 2754 | 0.015 | 0.057 | 0.075 | 0.033 | 0.047 | 0.273 | 0.007 | 0.673 | 0.546 | 0.646 | -0.020 | 0.002 | 0.286 | 0.415 |
| yolo26s-p2_hitmonet20_date0_s0 | zoom2+flat | monet_test | 724 | 0.678 | 0.727 | 0.726 | 0.680 | 0.665 | 0.112 | 0.000 | 0.223 | 1.011 | 1.023 | -0.004 | 0.014 | 0.755 | 0.717 |
| rfdetr-s_hitmonet20_date0_s0 | plain | birdsai_dev | 2754 | 0.118 | 0.170 | 0.173 | 0.125 | 0.313 | 0.198 | 0.020 | 0.469 | 0.860 | 0.946 | -0.030 | -0.022 | 0.574 | 0.260 |
| rfdetr-s_hitmonet20_date0_s0 | plain | monet_test | 724 | 0.691 | 0.766 | 0.763 | 0.697 | 0.719 | 0.191 | 0.000 | 0.089 | 1.089 | 1.061 | -0.012 | 0.006 | 0.701 | 0.782 |
| rfdetr-s_hitmonet20_date0_s0 | match | birdsai_dev | 2754 | 0.172 | 0.358 | 0.369 | 0.292 | 0.343 | 0.374 | 0.002 | 0.281 | 0.718 | 0.818 | -0.018 | -0.008 | 0.494 | 0.691 |
| rfdetr-s_hitmonet20_date0_s0 | match | monet_test | 724 | 0.579 | 0.661 | 0.663 | 0.594 | 0.580 | 0.157 | 0.000 | 0.263 | 1.154 | 1.072 | -0.012 | -0.001 | 0.690 | 0.769 |
| rfdetr-s_hitmonet20_date0_s0 | flat | birdsai_dev | 2754 | 0.167 | 0.312 | 0.317 | 0.248 | 0.361 | 0.356 | 0.009 | 0.274 | 0.739 | 0.849 | -0.015 | -0.004 | 0.502 | 0.671 |
| rfdetr-s_hitmonet20_date0_s0 | flat | monet_test | 724 | 0.551 | 0.648 | 0.648 | 0.581 | 0.600 | 0.169 | 0.000 | 0.231 | 1.138 | 1.096 | -0.014 | 0.011 | 0.673 | 0.791 |
| rfdetr-s_hitmonet20_date0_s0 | blur | birdsai_dev | 2754 | 0.133 | 0.167 | 0.170 | 0.134 | 0.342 | 0.165 | 0.017 | 0.477 | 0.978 | 0.973 | -0.025 | -0.023 | 0.642 | 0.252 |
| rfdetr-s_hitmonet20_date0_s0 | blur | monet_test | 724 | 0.642 | 0.733 | 0.731 | 0.661 | 0.682 | 0.202 | 0.000 | 0.116 | 1.169 | 1.082 | -0.018 | 0.008 | 0.674 | 0.773 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2 | birdsai_dev | 2754 | 0.080 | 0.142 | 0.152 | 0.097 | 0.312 | 0.245 | 0.036 | 0.407 | 0.844 | 0.927 | -0.022 | -0.021 | 0.537 | 0.302 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2 | monet_test | 724 | 0.782 | 0.824 | 0.823 | 0.787 | 0.800 | 0.143 | 0.000 | 0.056 | 1.002 | 0.971 | -0.009 | 0.005 | 0.745 | 0.823 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2+match | birdsai_dev | 2754 | 0.087 | 0.346 | 0.391 | 0.294 | 0.247 | 0.571 | 0.027 | 0.155 | 0.653 | 0.732 | -0.015 | -0.009 | 0.415 | 0.745 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2+match | monet_test | 724 | 0.642 | 0.688 | 0.691 | 0.642 | 0.645 | 0.130 | 0.000 | 0.224 | 1.087 | 1.020 | -0.007 | 0.001 | 0.732 | 0.792 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2+flat | birdsai_dev | 2754 | 0.100 | 0.300 | 0.350 | 0.244 | 0.327 | 0.559 | 0.004 | 0.110 | 0.667 | 0.749 | -0.014 | -0.001 | 0.436 | 0.698 |
| rfdetr-s_hitmonet20_date0_s0 | zoom2+flat | monet_test | 724 | 0.634 | 0.693 | 0.694 | 0.634 | 0.672 | 0.151 | 0.001 | 0.175 | 1.053 | 1.024 | -0.011 | 0.010 | 0.722 | 0.827 |
