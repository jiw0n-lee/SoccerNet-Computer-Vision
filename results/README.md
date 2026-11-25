# Results

All numbers: Macro-F1 on the **test set (75 events, 25 per class, every event evaluated)** unless marked CV.
CV = repeated stratified 5-fold × 3 on train+val (444 events). With 75 test events, ±≈0.05 is within noise;
CV numbers are the more reliable comparison.

## 0. Leakage-safe protocol (recommended numbers for the report)

Every method is selected the same way: candidates = geometry (2 tuned + 1 untuned default) × 6 classify settings ×
robust {0,1} × 20 SVM settings (720 options); selection by **game-grouped** StratifiedGroupKFold(5) × 2 on train+val;
refit on train+val; test once. 95 % CI = bootstrap over the 75 test events. (notebook B4, `protocol.py`)

| Method | Features | group-CV Macro-F1 | test Macro-F1 [95 % CI] |
|---|---|---|---|
| **Classical Calib + YOLO** | pitch + image | 0.815 | **0.845** [0.754, 0.919] |
| Classical Calib + YOLO | pitch | 0.776 | 0.790 [0.689, 0.869] |
| Classical Calib + YOLO | image | 0.718 | 0.839 [0.744, 0.919] |
| **Fully Classical** | pitch + image | 0.831 | **0.815** [0.721, 0.892] |
| Fully Classical | pitch | 0.773 | 0.622 [0.509, 0.726] |
| Fully Classical | image | 0.668 | 0.699 [0.585, 0.801] |

McNemar (same 75 test events, p < 0.05): YOLO-based beats Fully Classical when Fully Classical uses pitch or image
features alone; Fully Classical pitch+image beats Fully Classical pitch-only (p = 0.003).
The two best (pitch + image) models are **not** significantly different from each other.

Improvement study (notebook B5, `improve.py`, same CV; the variant is chosen by CV): temporal features (A),
homography-quality gating (B), A+B and image/pitch late fusion (C) all had **lower** group-CV than the base model
for both methods, so the base model is kept (test of the variants, for reference: YOLO 0.818–0.866, Fully Classical 0.708–0.802;
none significantly different from base).

## 0b. Learned-calibration baselines (same protocol)

Notebook B6 (`learned_calib.py`) replaces only the homography and keeps everything else of §0
(features, SVM, 720-option game-grouped CV selection, test once). Raw output: `learned_calib_results.json`
(§0: `protocol_results.json`).
- **CCBV**: the pretrained SoccerNet calibration (`calib_h*`, present when its confidence ≥ 0.5), used as-is.
- **Hybrid**: CCBV as initialisation, then classical refinement (project the pitch model, match to the nearest
  top-hat + Canny line pixel, RANSAC; kept only if the classical cost of `pure_geometry.py` drops).

Both cover the same frames (94.7 % of test frames, 73/75 test events have ≥ 1 H; classical: 57/75 events).

| Homography | Players | group-CV (pitch) | test (pitch) | group-CV (pitch + image) | test (pitch + image) [95 % CI] |
|---|---|---|---|---|---|
| CCBV | YOLO | 0.741 | 0.736 | 0.753 | 0.773 [0.669, 0.859] |
| Hybrid | YOLO | 0.725 | 0.725 | 0.751 | 0.840 [0.749, 0.915] |
| **Classical (ours)** | YOLO | **0.776** | **0.790** | **0.815** | **0.845** [0.754, 0.919] |
| CCBV | classical | 0.731 | 0.708 | 0.739 | 0.704 [0.599, 0.796] |
| Hybrid | classical | 0.736 | 0.657 | 0.756 | 0.736 [0.626, 0.827] |
| **Classical (ours, Fully Classical)** | classical | **0.773** | 0.622 | **0.831** | **0.815** [0.721, 0.892] |

McNemar on the same 75 test events: ours (YOLO, pitch + image) vs CCBV 13:8 correct-only, p = 0.38;
vs Hybrid 8:8, p = 1.0. No learned baseline differs significantly from ours on test.
In group-CV the classical homography is the best calibration in every row, and with pitch-space features
alone (where the homography matters most) it is also the best on test.

The headline numbers in §1 (0.894 / 0.803 / 0.815 / 0.667) come from the original selection
(val Macro-F1 + train CV, or repeated CV for Fully Classical). The same best method scores 0.845 under the stricter
protocol above; the difference is selection noise on a 75-event test set (CIs overlap).

## 1. Main comparison

| Method | Homography | Players | pitch-space | pitch-space + image |
|---|---|---|---|---|
| Pure Classical v0 (starting point) | classical (old) | YOLO | 0.327 (only 36/75 events evaluable) | – |
| **Fully Classical** | classical | classical | 0.667 | **0.815** |
| **Classical Calibration + YOLO** | classical | YOLO | **0.803** | **0.894** |
| Hybrid *(early run, superseded by §0b)* | CCBV + Hough refinement | YOLO | 0.745 | – |
| CCBV *(early run, superseded by §0b)* | CCBV | YOLO | ≈ 0.77 | – |

Per-class F1 (Classical Calibration + YOLO, pitch-space): Corner 0.746, Free kick 0.727, Penalty 0.936.
Remaining errors are mostly Free kick → Corner.

- A classical homography is competitive with a learned calibration prior; the baseline rows here are early runs
  (fixed SVM, simpler features). The like-for-like comparison is §0b.
- Without any deep learning the pipeline reaches 0.815 (with image features).

## 2. Step-wise improvement (Classical Calibration + YOLO, pitch-space features)

| Step | test Macro-F1 | test events with ≥1 H |
|---|---|---|
| v0: Canny on gray + quadrilateral templates, failed events dropped | 0.327 | 36 / 75 (others not evaluated) |
| v2: field-boundary suppression, top-hat lines, line↔model correspondences, geometric constraints, Viterbi, keep all events | 0.566 | 56 / 75 |
| + hyper-parameter search (val) | 0.750 | 69 / 75 |
| + centre-circle ellipse hypotheses | 0.803 | 65 / 75 |

## 3. Feature-group ablation (does the homography help?)

Same final configurations, only the feature set changes; identical protocol for every cell.

| Method | | image only | pitch-space only | both |
|---|---|---|---|---|
| Classical Calib + YOLO | CV | 0.70–0.71 | 0.76 | 0.79–0.80 |
| | test | 0.82–0.84 | 0.73–0.79 | 0.84–0.85 |
| Fully Classical | CV | 0.67 | 0.73–0.77 | 0.82–0.83 |
| | test | 0.71 | 0.68–0.73 | 0.76–0.82 |

Ranges = the two final configurations. In CV, pitch-space features (from the classical homography) beat
image-only features and the combination is best for both methods.

*image features* (8, no homography): player count / mean / spread in the image, grass ratio, white-line pixels, number of lines.

## 4. Component analysis (from the search logs, val, averaged over random configurations)

The hyper-parameter search scripts that produced these logs and `final_configs.json` ran on a server and are kept
in the git history only (commit `aeff99f`, `ablation/tuning/`); the final configurations are embedded in the notebook.

| Line extraction | pitch-space | + image | frames with H |
|---|---|---|---|
| Canny | 0.605 | 0.715 | 43.9 % |
| Top-hat | 0.616 | 0.736 | 42.3 % |
| **Top-hat + Canny** | **0.668** | **0.763** | **47.0 %** |

| Temporal weight λ | 0 (off) | 0.5 | 1.5 | 3.0 |
|---|---|---|---|---|
| val Macro-F1 (pitch-space) | 0.604 | **0.654** | 0.626 | 0.625 |

Ellipse on vs off with everything else fixed: +0.013 val Macro-F1, frames with H 53.5 → 55.5 %.

## 5. Player detection is the bottleneck

| Players (same classical homography) | pitch-space test Macro-F1 |
|---|---|
| Classical grass-blob detector | 0.667 |
| YOLO | 0.803 |

Classical detector vs YOLO (train frames, diagnostic): recall 0.52, precision 0.51.
Stronger classical detectors (adaptive grass model, projection splitting) matched YOLO better
(recall up to 0.65) but were not selected by CV.

## 6. Protocol notes

- Fully Classical: the final model is a top-5 probability ensemble chosen by repeated CV on train+val.
  This selection rule was adopted after a first fully classical test evaluation (0.677 / 0.763); both are reported.
- An earlier value of 0.828 for Fully Classical (+image) depended on feature-row order inside the SVM's
  probability calibration; with deterministic ordering the value is **0.815**.

## Appendix A. SIFT inter-frame homography propagation

Lecture-style keypoint pipeline applied **between the 4 frames of an event** (the camera mostly pans/zooms,
so two frames are related by a homography):
SIFT (DoG) keypoints on the pitch → 128-d descriptors → L2 + Lowe ratio test → RANSAC homography G_ij →
transfer pitch homographies H_j = G_ij H_i → re-score on frame j → temporal Viterbi.

SIFT matching: median 420 keypoints / frame, adjacent pairs matched 79 %, median 104 inliers.

Same protocol for both rows (repeated CV on train+val → test once):

| Method | Features | frames with H | CV Macro-F1 | test Macro-F1 |
|---|---|---|---|---|
| Classical Calib + YOLO | pitch-space | 62 % → 71 % | 0.764 → 0.783 | 0.786 → 0.800 |
| Classical Calib + YOLO | + image | 80 % → 85 % | 0.800 → 0.813 | 0.841 → 0.867 |
| Fully Classical | pitch-space | 73 % → 81 % | 0.770 → 0.767 | 0.680 → 0.681 |
| Fully Classical | + image | 73 % → 81 % | 0.828 → 0.831 | 0.816 → 0.774 |

Propagation recovers 5–9 pp more frames with a homography and helps when player positions are accurate
(YOLO); it does not help the fully classical pipeline, whose bottleneck is player detection.
Not part of the final models; run after the main test evaluation. The SIFT code is not in the final notebook; it is kept in the git history (commit `aeff99f`, `ablation/sift/`).

Why SIFT is not used to match frames to the pitch model directly: pitch markings are edges, not corners
(no localisation along the line); grass is a repetitive texture (low distinctiveness); the pitch model
has no texture to describe; and broadcast viewpoints differ strongly between games.
