# Results

All numbers: Macro-F1 on the **test set (75 events, 25 per class, every event evaluated)** unless marked CV.
Every number here comes from **protocol P2** (notebook B3, `protocol.py`), applied identically to every method:

- candidates = geometry (2 tuned + 1 untuned default) × 6 classify settings × robust {0,1} × 20 SVM settings (720 options;
  120 for image-only features, which do not depend on the geometry-selection settings)
- selection by **game-grouped** StratifiedGroupKFold(5) × 2 Macro-F1 on train+val (444 events)
- refit on train+val, **test evaluated once**; 95 % CI = bootstrap over the 75 test events; McNemar on the same events

With 75 test events, ±≈0.05 is within noise; group-CV is the more reliable comparison.
Raw outputs: `protocol_results.json` (B3), `improve_results.json` (B4), `learned_calib_results.json` (B5), `p2_best/` (B7).

> **Limitation.** The tuned geometry settings and classify settings that P2 chooses from were found during development,
> when test results were also looked at. P2 selects among them without test, but the candidate set itself is not fully
> independent of the test set, so the numbers may be somewhat optimistic.

## 1. Main results and feature-group ablation (P2)

For each method and each feature set the configuration is selected separately.

| Method | Features | group-CV Macro-F1 | test Macro-F1 [95 % CI] | test events with ≥ 1 H |
|---|---|---|---|---|
| **Classical Calib + YOLO** (best) | pitch + image | 0.815 | **0.845** [0.754, 0.919] | 66 / 75 |
| Classical Calib + YOLO | pitch | 0.776 | 0.790 [0.689, 0.869] | 66 / 75 |
| Classical Calib + YOLO | image | 0.718 | 0.839 [0.744, 0.919] | – |
| **Fully Classical** | pitch + image | 0.831 | **0.815** [0.721, 0.892] | 50 / 75 |
| Fully Classical | pitch | 0.773 | 0.622 [0.509, 0.726] | 66 / 75 |
| Fully Classical | image | 0.668 | 0.699 [0.585, 0.801] | – |

- In CV, pitch-space features (from the classical homography) beat image-only features, and the combination is best,
  for both methods.
- With pitch-space features only, YOLO players give 0.790 and classical players 0.622 (McNemar p = 0.012). The selected
  homographies also differ between the two, so the gap is not due to player detection alone. Against YOLO detections
  (training frames, match within 8 px, YOLO conf ≥ 0.3), the classical detector has recall 0.52 and precision 0.51
  (`classical_players.py --split 0 --agree 300`).
- McNemar (p < 0.05): YOLO-based beats Fully Classical when Fully Classical uses pitch or image features alone;
  Fully Classical pitch + image beats Fully Classical pitch-only (p = 0.003).
  The two pitch + image models are **not** significantly different from each other.
- Events without a homography in any frame get imputed pitch features and a `no_geometry` flag, so all 75 events are
  classified (image features carry them).

## 2. Best model (P2): per-class results

Classical Calib + YOLO, pitch + image. Selected configuration: geometry `tune2_E_G047_1`,
classify (w_fout, w_rec, w_gout, w_pout) = (2, 1, 2, 0.5), λ = 3.0, top-k 10, robust = 1 (count features dropped),
RBF-SVM C = 3, γ = 0.01; 49 features, of which 7 image features (`img_player_cnt` is dropped by robust = 1).
Notebook B7 (`visualize_best.py`) rebuilds this model from `protocol_results.json`.
Files: `p2_best/metrics.json`, `p2_best/test_predictions.csv`,
`figures/confusion_matrix.png` (B7 also draws representative events / best3, which contain SoccerNet frames and
are therefore not in the repository).

| | Corner | Free kick | Penalty |
|---|---|---|---|
| F1 | 0.806 | 0.864 | 0.864 |

Confusion matrix (rows = true, cols = predicted): Corner 25 / 0 / 0, Free kick 6 / 19 / 0, Penalty 6 / 0 / 19.
**All 12 errors are predicted as Corner.**

Errors vs homography coverage (frames of the event with a selected H):

| frames with H | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| test events | 9 | 16 | 16 | 13 | 21 |
| errors | 2 | 4 | 1 | 3 | 2 |

Errors are not concentrated on events without a homography (2 / 9 without H vs 10 / 66 with H).
The misclassified events, ordered by confidence, are listed in `p2_best/metrics.json` (`errors`).

## 3. Learned-calibration baselines (same protocol)

Notebook B5 (`learned_calib.py`) replaces only the homography and keeps everything else of §1
(features, SVM, game-grouped CV selection, test once).
- **CCBV**: the pretrained SoccerNet calibration (`calib_h*`, present when its confidence ≥ 0.5), used as-is.
- **Hybrid**: CCBV as initialisation, then classical refinement (project the pitch model, match to the nearest
  top-hat + Canny line pixel, RANSAC; kept only if the classical cost of `pure_geometry.py` drops).

| Homography | Players | group-CV (pitch) | test (pitch) | group-CV (pitch + image) | test (pitch + image) [95 % CI] |
|---|---|---|---|---|---|
| CCBV | YOLO | 0.741 | 0.736 | 0.753 | 0.773 [0.669, 0.859] |
| Hybrid | YOLO | 0.725 | 0.725 | 0.751 | 0.840 [0.749, 0.915] |
| **Classical (ours)** | YOLO | **0.776** | **0.790** | **0.815** | **0.845** [0.754, 0.919] |
| CCBV | classical | 0.731 | 0.708 | 0.739 | 0.704 [0.599, 0.796] |
| Hybrid | classical | 0.736 | 0.657 | 0.756 | 0.736 [0.626, 0.827] |
| **Classical (ours, Fully Classical)** | classical | **0.773** | 0.622 | **0.831** | **0.815** [0.721, 0.892] |

Test events with ≥ 1 H: CCBV / Hybrid 73 / 75, classical (ours, YOLO pitch + image) 66 / 75.

McNemar on the same 75 test events: ours (YOLO, pitch + image) vs CCBV 13 : 8 correct-only, p = 0.38;
vs Hybrid 8 : 8, p = 1.0. No learned baseline differs significantly from ours on test.
In group-CV the classical homography is the best calibration in every row, and with pitch-space features
alone (where the homography matters most) it is also the best on test.

## 4. Improvement attempts that were not adopted

Notebook B4 (`improve.py`, same CV splits; the variant is chosen by CV; raw output `improve_results.json`): temporal features (A),
homography-quality gating (B), A+B and image/pitch late fusion (C) all had **lower** group-CV than the base model
for both methods, so the base model is kept (test of the variants, for reference only: YOLO 0.818–0.866,
Fully Classical 0.708–0.802; none significantly different from base).

## Development history

An earlier selection procedure (P1: SVM chosen on val, configurations chosen while test results were also inspected)
gave higher test numbers (e.g. 0.894). It is not used for any reported number; its code, the step-wise development
table, the component analysis of the tuning logs and the SIFT inter-frame experiment are kept in the git history only
(commit `aeff99f`).
