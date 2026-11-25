# Visualization

Plot code and figures of the best model (Classical Calibration + YOLO, pitch-space + image features).

| file | role |
|---|---|
| `visualize_best.py` | reads the outputs of `best/run_best.py` and draws all figures below |
| `viz_candidates.py` | debug sheet: detected Hough lines + projected pitch model for the first N frames of any run |
| `figures/` | generated figures |

```bash
python best/run_best.py                  # once: homography + classification
python visualization/visualize_best.py   # -> visualization/figures/
```
The same script is embedded in the Colab notebook (Part B8, `visualize_best.py --work-dir <WORK_DIR>`),
which draws the figures from the notebook's own results.

## How the figures are drawn
- The homography of each frame is re-selected with the same temporal Viterbi as the classifier
  (`pure_classify.select_event`), so the plotted H is exactly the one the model used.
- **Left (OpenCV):** the soccer pitch model (metres) is projected into the frame with H (cyan, `cv2.polylines`);
  YOLO foot points in yellow. The frame with the best alignment cost is shown.
- **Right (matplotlib):** top-down pitch; players of every frame with a homography mapped with H⁻¹ (colour = time
  before the kick); camera footprint = image grid mapped with H⁻¹ (convex hull). The attacked goal is always drawn on
  the right (the homography is canonicalised by a 180° rotation because left/right cannot be told from lines).

## Figures (`figures/`)
| file | content |
|---|---|
| `Corner.png`, `Free_kick.png`, `Penalty.png` | 3 representative test events per class. Selection: correctly classified with p ≥ 0.7, ranked by homography alignment cost; the best-aligned frame is shown. Left: frame + projected pitch model (cyan) + YOLO foot points (yellow). Right: players in pitch coordinates (colour = time before the kick) and camera footprint. |
| `best3.png` | best 3: the top representative event of each class (correct, confident, best-aligned homography) |
| `confusion_matrix.png` | test confusion matrix |

Note: the homography is only approximately aligned in many frames; classification stays robust because it relies on
coarse player layout in pitch coordinates (box / arc / corner zones), not on exact positions.
The per-class figures contain SoccerNet frames and are git-ignored (NDA); only the confusion matrix is committed (copied to `results/figures/`).
