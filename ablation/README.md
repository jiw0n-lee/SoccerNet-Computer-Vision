# Ablations and other methods

Everything that is not the best model. All scripts import the shared library in `src/pure_classical/`.

| folder | what | result summary |
|---|---|---|
| `reported_methods/run_final.py` | all four reported tracks (Fully Classical / Classical Calib + YOLO × pitch / pitch+image) and the image / pitch / both feature-group ablation | results/README.md §1, §3 |
| `protocol/protocol.py` | leakage-safe protocol: game-grouped 5-fold × 2 CV on train+val selects every method the same way, test once, bootstrap 95 % CI, McNemar | notebook Part B4 |
| `baselines/learned_calib.py` | learned-calibration baselines (CCBV, Hybrid) with the same features / SVM / protocol | results/README.md §0b |
| `protocol/improve.py` | improvement study: A temporal features, B homography-quality gating, C image/pitch late fusion | notebook Part B5 |
| `baselines/learned_calib.py` | learned-calibration baselines: CCBV and Hybrid (CCBV init + classical line refinement) × YOLO / classical players, same features, SVM and protocol as `protocol.py`. The **only** script that reads `calib_h*` (baseline, not Pure Classical) | `$PURE_RESULTS/learned_calib_results.json` |
| `sift/` | appendix: SIFT inter-frame homography propagation | results/README.md Appendix A |
| `tuning/` | record of the hyper-parameter search that produced `configs/final_configs.json` (server scripts) | results/README.md §2, §4 |

```bash
export PROJECT_ROOT=/path/to/soccernet_balanced_4frames
export PURE_RESULTS=$PWD/outputs
python ablation/reported_methods/run_final.py --step fully      # Fully Classical (no deep learning)
python ablation/reported_methods/run_final.py --step yolo       # Classical Calib + YOLO
python ablation/reported_methods/run_final.py --step ablation   # feature groups
python ablation/protocol/protocol.py                            # needs the two steps above
python ablation/protocol/improve.py
python ablation/baselines/learned_calib.py               # learned baselines; needs protocol.py results
python ablation/sift/sift_propagation.py && python ablation/sift/eval_sift.py
```
