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
| Hybrid *(baseline)* | CCBV + Hough refinement | YOLO | 0.745 | – |
| CCBV *(baseline)* | pretrained CCBV | YOLO | ≈ 0.77 | – |

Under a stricter leakage-safe protocol (game-grouped CV selection, identical for every method) the two best models score
**0.845** [0.754, 0.919] (YOLO) and **0.815** [0.721, 0.892] (fully classical) — see RESULTS.md §0.

`calib_*` columns (CCBV predictions) are never read by this code. Details and ablations: [RESULTS.md](RESULTS.md).

<p align="center"><img src="visualization/figures/confusion_matrix.png" width="360"></p>

## Repository layout

```
├── src/                          # shared library
│   ├── data_prep/                #   one-time data preparation: frames (build_dataset.py) + YOLO (run_yolo_players.py)
│   └── pure_classical/           #   classical homography, features + SVM, classical player detection
├── best/                         # best model: run_best.py
├── visualization/                # plot code + figures of the best model
├── ablation/                     # everything else: other methods, feature groups, protocol, improvements, SIFT, tuning
├── configs/final_configs.json    # final configurations
├── data/                         # data description, fixed event list, cached YOLO CSV (frames not included)
├── notebooks/
│   ├── setpiece_final.ipynb            # self-contained Colab notebook (Part A data prep + Part B pipeline)
│   └── setpiece_final_colab_run.ipynb  # the same notebook executed on free-tier Colab (text outputs = reproduction log)
├── paper/                        # report (LaTeX, CVPR format)
├── tools/make_final_notebook.py  # builds the notebook from the sources
├── RESULTS.md
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
export PROJECT_ROOT=/path/to/soccernet_balanced_4frames   # extracted data package (outputs/ + extracted_frames/)
export PURE_RESULTS=$PWD/results

python best/run_best.py          # best model -> test metrics
python visualization/visualize_best.py   # figures -> visualization/figures/
```
Other methods and ablations: [ablation/README.md](ablation/README.md).

### Data
519 events × 4 frames from SoccerNet (balanced, 173 per class; train/val/test = 363/81/75).
Frames are not redistributed (SoccerNet NDA). The package is built once with `src/data_prep/`
(or Part A of the notebook) and then reused. See [data/README.md](data/README.md).

### Colab
Upload `notebooks/setpiece_final.ipynb` and the data package, set `DATA_TAR` in the first code cell, *Run all*
(`BUILD_DATA=True` only to rebuild the package from SoccerNet).
Part B runs on the free CPU runtime (no GPU needed: YOLO detections are cached in `data/`).
`notebooks/setpiece_final_colab_run.ipynb` is a full run that reproduces the reported numbers
(0.894 / 0.815 / 0.667); its image outputs were removed because they contain SoccerNet frames.

## Evaluation protocol
- Event-level split fixed in the manifest (train/val/test are game-disjoint SoccerNet splits).
- Configurations selected on train/val only; the test set is evaluated once per final configuration.
- Events without a valid homography are kept (imputed features + `no_geometry` flag): every test event is scored.
- Deterministic (feature rows sorted by `event_id`). Verified with Python 3.11, OpenCV 5.0.0, scikit-learn 1.9.1.
