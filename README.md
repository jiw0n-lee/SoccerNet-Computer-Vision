# Pure Classical Homography for Soccer Set-piece Recognition

Classify the moment **before a set-piece kick** in broadcast soccer video as **Corner / Free kick / Penalty**,
using a **classical computer-vision** camera calibration (no learned calibration model).

```
4 frames (−2.0 … −0.5 s)
  → classical homography  (HSV mask, top-hat, Canny, Hough, ellipse, DLT, geometric constraints, temporal Viterbi)
  → players → pitch coordinates (H⁻¹)
  → pitch-space (+ image) features → RBF SVM → Corner / Free kick / Penalty
```

## Results (test, all 75 events evaluated, Macro-F1)

| Method | Homography | Players | pitch-space | pitch-space + image |
|---|---|---|---|---|
| **Classical Calibration + YOLO** (best) | classical | YOLO | 0.803 | **0.894** |
| Fully Classical (no deep learning) | classical | classical | 0.667 | 0.815 |

Under a stricter leakage-safe protocol (game-grouped CV selection, identical for every method) the two best models score
**0.845** [0.754, 0.919] (YOLO) and **0.815** [0.721, 0.892] (fully classical) — see [results/](results/README.md) §0.

Learned-calibration baselines under the **same** protocol, features and SVM (only the homography changes;
`ablation/baselines/learned_calib.py`, [results/](results/README.md) §0b):

| Homography (players = YOLO) | pitch-space | pitch-space + image | group-CV (pitch + image) |
|---|---|---|---|
| CCBV (pretrained, SoccerNet) | 0.736 | 0.773 [0.669, 0.859] | 0.753 |
| Hybrid (CCBV init + classical line refinement, RANSAC) | 0.725 | 0.840 [0.749, 0.915] | 0.751 |
| **Classical (ours)** | **0.790** | **0.845** [0.754, 0.919] | **0.815** |

On the test set the differences to the learned baselines are not significant (McNemar p ≥ 0.38);
in group-CV and with pitch-space features alone the classical homography is the best of the three.

`calib_*` columns (CCBV predictions) are never read by this code. Details and ablations: [results/README.md](results/README.md).

<p align="center"><img src="results/figures/confusion_matrix.png" width="360"></p>

## Repository layout

```
├── README.md
├── requirements.txt
├── setpiece_final.ipynb            # main Colab notebook (Part A data prep + Part B full pipeline)
├── setpiece_final_colab_run.ipynb  # the same notebook executed on free-tier Colab (reproduction log)
├── results/                        # all reported numbers (README.md) + confusion matrix
├── configs/final_configs.json      # final configurations (selected on train/val)
├── data/                           # data description, fixed event list, cached YOLO CSV (frames not included)
├── src/                            # shared library
│   ├── data_prep/                  #   one-time data preparation: frames + YOLO foot points
│   └── pure_classical/             #   classical homography, features + SVM, classical player detection
├── best/                           # best model: run_best.py
├── visualization/                  # plot code for the best model
├── ablation/                       # other methods, feature groups, protocol, improvements, SIFT, tuning record
├── tools/make_final_notebook.py    # builds the notebook from the sources
└── paper/                          # report (LaTeX, CVPR format)
```

## Quick start

```bash
pip install -r requirements.txt
export PROJECT_ROOT=/path/to/soccernet_balanced_4frames   # extracted data package (outputs/ + extracted_frames/)
export PURE_RESULTS=$PWD/outputs

python best/run_best.py          # best model -> test metrics
python visualization/visualize_best.py   # figures -> visualization/figures/
```
Other methods and ablations: [ablation/README.md](ablation/README.md).

### Data
519 events × 4 frames from SoccerNet (balanced, 173 per class; train/val/test = 363/81/75).
Frames are not redistributed (SoccerNet NDA). The package is built once with `src/data_prep/`
(or Part A of the notebook) and then reused. See [data/README.md](data/README.md).

### Colab
Upload `setpiece_final.ipynb` and the data package, set `DATA_TAR` in the first code cell, *Run all*
(`BUILD_DATA=True` only to rebuild the package from SoccerNet).
Part B runs on the free CPU runtime (no GPU needed: YOLO detections are cached in `data/`).
`setpiece_final_colab_run.ipynb` is a full run that reproduces the reported numbers
(0.894 / 0.815 / 0.667); its image outputs were removed because they contain SoccerNet frames.

## Evaluation protocol
- Event-level split fixed in the manifest (train/val/test are game-disjoint SoccerNet splits).
- Configurations selected on train/val only; the test set is evaluated once per final configuration.
- Events without a valid homography are kept (imputed features + `no_geometry` flag): every test event is scored.
- Deterministic (feature rows sorted by `event_id`). Verified with Python 3.11, OpenCV 5.0.0, scikit-learn 1.9.1.
