# Best model — Classical Calibration + YOLO (pitch-space + image features)

| | |
|---|---|
| Homography | classical CV (`src/pure_classical/pure_geometry.py`, config `configs/final_configs.json` → `classical_calib_yolo.image_track`) |
| Players | YOLO foot points (extracted once, `data/player_bottom_centers_yolo.csv`) |
| Classifier | temporal Viterbi H selection → pitch-space + image features → RBF SVM |
| **Test (75 events)** | **Macro-F1 0.894, accuracy 0.893** with the original selection (val) — reproduced by `run_best.py` |
| Leakage-safe protocol | 0.845 [95 % CI 0.754–0.919] when selected by game-grouped CV like every other method (`ablation/protocol/protocol.py`; selected: same geometry, `lam=3.0, w_fout=2.0, w_gout=2.0, w_pout=0.5, topk=10, robust=1, C=3, gamma=0.01`) |

```bash
export PROJECT_ROOT=/path/to/soccernet_balanced_4frames
export PURE_RESULTS=$PWD/outputs
python best/run_best.py         # homography + classification, prints test metrics
python visualization/visualize_best.py   # -> visualization/figures/
```

Figures and plot code: [../visualization/](../visualization/).
