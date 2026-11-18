# Hyper-parameter search (record)

Scripts that produced `configs/final_configs.json`. They were run on a server inside docker
(`/workspace` paths, original module folder `src/pure_v2/`, 100+ CPU cores) and are kept as a record;
they are not needed to reproduce the reported numbers (`ablation/reported_methods/run_final.py`).

| script | what it searched | selection |
|---|---|---|
| `tune_pure_v2.py` | round 1: 61 geometry configs × 25 scoring/temporal configs | 0.5·val F1 + 0.5·train 5-fold CV |
| `tune_pure_v2_round2.py` | round 2: top-8 geometries × centre-circle ellipse variants | same |
| `tune_fullclassical.py` | fully classical: 2 player detectors × top-6 geometries | same |
| `tune_fullclassical_v2.py` | fully classical: 3 detectors, robust features, top-5 ensemble | repeated 5×3 CV on train+val |
| `ablation_feature_groups.py` | image / pitch / both feature groups | – (analysis only) |
