# Appendix: SIFT inter-frame homography propagation

Run after `ablation/reported_methods/run_final.py --step yolo` and `--step fully` (same `PROJECT_ROOT` / `PURE_RESULTS`):

```bash
python ablation/sift/sift_propagation.py   # SIFT + ratio test + RANSAC between frames, transfer & re-score H
python ablation/sift/eval_sift.py          # baseline vs +propagation, identical CV protocol
```
Outputs go to `$PURE_RESULTS/sift/`. Results: see results/README.md, Appendix A.
