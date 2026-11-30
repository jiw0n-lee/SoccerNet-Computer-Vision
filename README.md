# ⚽ Soccer Set-piece Recognition with Classical Homography
### Corner / Free kick / Penalty from the 4 broadcast frames before the kick — no learned camera calibration

---

## 🔍 Overview
Set-piece types differ mainly in **where the players stand on the pitch**, so the key step is mapping image
coordinates to pitch coordinates (a homography). Instead of a pretrained calibration network, we estimate the
homography with **classical computer vision** only:

```
4 frames (−2.0 … −0.5 s)
  → grass mask (HSV) → white lines (top-hat + Canny) → Hough lines
  → homography hypotheses (line correspondences + DLT, centre-circle ellipse) → geometric constraints + scoring
  → temporal Viterbi over the 4 frames
  → players (YOLO or classical blob detector) → pitch coordinates (H⁻¹) → features → RBF SVM
```

### Key results (test, all 75 events, Macro-F1, protocol P2)
| Homography | Players | Macro-F1 [95 % CI] |
|---|---|---|
| **Classical (ours)** | YOLO | **0.845** [0.754, 0.919] |
| **Classical (ours), no deep learning at all** | classical | **0.815** [0.721, 0.892] |
| Hybrid (CCBV + classical refinement) | YOLO | 0.840 [0.749, 0.915] |
| CCBV (pretrained SoccerNet calibration) | YOLO | 0.773 [0.669, 0.859] |

All rows use the same features, SVM and model selection; only the homography (and player detector) changes.
On test the differences are not significant (McNemar p ≥ 0.38); in game-grouped CV the classical homography is the best
(0.815 vs 0.753 / 0.751), so the classical homography is on par with or better than a learned calibration.
P2 = configuration selected by game-grouped CV on train+val, test evaluated once. The candidate settings were found
during development, when test results were also looked at, so the numbers may be somewhat optimistic.
Full tables, ablations and per-class results: [results/README.md](results/README.md).

---

## 📁 Project Structure
```bash
├── setpiece_final.ipynb   # full pipeline: all code, data preparation (Part A), experiments (Part B); with run outputs
├── results/
│   ├── README.md                    # all reported numbers (P2), ablations, per-class results
│   ├── protocol_results.json        # raw output of protocol P2 (notebook B3)
│   ├── learned_calib_results.json   # raw output of the learned-calibration baselines (notebook B5)
│   ├── p2_best/                     # best model (P2): metrics.json (per-class F1, confusion matrix, errors), test predictions
│   └── figures/confusion_matrix.png # best model (P2); figures with SoccerNet frames (best3 etc.) stay local
├── requirements.txt
└── README.md
```

## 🛠️ Installation
```bash
git clone https://github.com/jiw0n-lee/SoccerNet-Computer-Vision.git
cd SoccerNet-Computer-Vision
pip install -r requirements.txt
```
Results were verified with Python 3.11, OpenCV 5.0.0, scikit-learn 1.9.1 (the notebook pins these versions).

## 🚀 How to Run
The notebook keeps the Colab outputs of the cells whose code did not change (B3 protocol, B4 improvement study);
the cells changed when the repository was unified on P2 have no stored output. The whole of Part B was re-run
from scratch with the current code (B1–B7, Python 3.12, OpenCV 5.0.0, scikit-learn 1.9.1) and reproduced every
number in `results/` exactly.

**Run it (Google Colab, free CPU runtime is enough — YOLO detections are cached in the data package):**
1. Upload `setpiece_final.ipynb` to Colab and the data package `soccernet_balanced_4frames_with_yolo.tar.gz` to Drive.
2. In the first code cell set `DATA_TAR` to the package path (keep `BUILD_DATA = False`).
3. *Runtime → Run all.* Part B runs every experiment in order:

| Section | What | Output |
|---|---|---|
| B1 | homography candidates, Fully Classical (classical players + tuned geometries) | `final_fc_*/candidates.pkl` |
| B2 | homography candidates, Classical Calibration + YOLO | `final_yolo_*/candidates.pkl` |
| B3 | **protocol P2**: main results + feature-group ablation (image / pitch / both) | `protocol_results.json` |
| B4 | improvement study (temporal / gating / late fusion), not adopted | `improve_results.json` |
| B5 | learned-calibration baselines (CCBV, Hybrid) | `learned_calib_results.json` |
| B6 | summary tables | tables |
| B7 | best model (P2): predictions, per-class F1, errors, figures | `p2_best/`, `figures/` |

B1–B2 only build the candidates (no classifier, no test). Every reported number comes from B3–B5, where the same
game-grouped selection is applied to every method. B3–B5 can take tens of minutes on a 2-core Colab CPU.

## 📊 Data
**Source.** Broadcast videos and set-piece labels from **SoccerNet-v2** (Corner, Penalty, Direct / Indirect free-kick;
Direct + Indirect are merged into Free kick). SoccerNet videos are distributed under an NDA, so **no frames are in this
repository**. Request access at https://www.soccer-net.org; the data package is rebuilt once with Part A of the notebook
(`BUILD_DATA = True`, needs a Hugging Face token with SoccerNet access, ffmpeg).

**Preparation (Part A).** Visible events only; all 173 penalties; Corner and Free kick randomly down-sampled inside each
official split to the same count (the fixed list of 519 events is embedded in the notebook as `balanced_events.csv`).
For each event the 224p video is cut with `ffmpeg -ss t−4 -t 4 -vf fps=10` and the frames at −2.0 / −1.5 / −1.0 / −0.5 s
are kept (398 × 224 px, 2,076 frames). YOLO person detections (`yolo26n.pt`, conf ≥ 0.15) are extracted once and cached.

**Split** (official SoccerNet split, game-disjoint; never re-shuffled):

| split | Corner | Free kick | Penalty | events | games |
|---|---|---|---|---|---|
| train | 121 | 121 | 121 | 363 | 103 |
| val | 27 | 27 | 27 | 81 | 22 |
| test | 25 | 25 | 25 | 75 | 23 |

**Package layout** (`DATA_ROOT`): `outputs/frame_balanced.csv` (one row per frame: `event_id, class, split,
relative_time, frame_path`, SoccerNet metadata, `calib_*`), `outputs/player_bottom_centers_yolo.csv`,
`extracted_frames/{split}/{class}/<event_id>/frame_XXX.jpg`.
The proposed pipeline reads only the five identity columns; `calib_*` (the pretrained CCBV homography) is read
**only** by the learned baseline in B5.

## 📐 Evaluation Protocol
- Every test event is scored; events without a valid homography get imputed features and a `no_geometry` flag.
- **Protocol P2** (all reported numbers): configurations are selected on train + val only (game-grouped `StratifiedGroupKFold(5) × 2`); the test set is evaluated once.
- Limitation: the candidate settings P2 chooses from were found during development, when test results were also looked at; the numbers may be somewhat optimistic.
- 95 % CIs: bootstrap over the 75 test events; method comparisons: McNemar test on the same events.
- With 75 test events, differences of about ±0.05 are within noise; group-CV is the more reliable comparison.
