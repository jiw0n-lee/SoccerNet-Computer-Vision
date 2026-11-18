# NOTE: server-side search script (docker, /workspace paths, 100+ CPU cores, original module layout src/pure_v2/).
#       Kept as a record of the hyper-parameter search; not needed to reproduce the final numbers
#       (use ablation/reported_methods/run_final.py).
"""
Feature-group ablation: does the classical homography actually contribute?

For each FINAL (already selected) configuration, only the feature set is changed:
  image  : img_* features only (no homography at all)
  pitch  : homography / pitch-space features only
  both   : pitch + image
Same protocol for all three: SVM (C, gamma) chosen by repeated stratified 5x3 CV on train+val,
refit on train+val, test evaluated once. No configuration is re-selected from these results.

Output: /workspace/results/pure_v2/ablation_feature_groups/{results.csv, results.json}
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "src/pure_v2"))
import pure_classify as pc  # noqa: E402

OUT = ROOT / "results/pure_v2/ablation_feature_groups"
OUT.mkdir(parents=True, exist_ok=True)
YOLO = ROOT / "results/pitchspace_player_all/player_bottom_centers.csv"
CLS = json.load(open(ROOT / "results/pure_v2/tuning/search_space.json"))["cls"]
R2 = json.load(open(ROOT / "results/pure_v2/tuning_round2/final_summary.json"))
FC = json.load(open(ROOT / "results/pure_v2/tuning_fullclassical_v2/final_summary.json"))


def build(tag, players, c):
    pc.PLAYER_FILE = players
    R = pickle.load(open(ROOT / f"results/pure_v2/{tag}/candidates.pkl", "rb"))
    a = pc.get_parser().parse_args(["--tag", tag])
    for k, v in c.items():
        setattr(a, k, v)
    return pc.build_features(R, a)


def groups(df):
    a0 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "0"])
    a1 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "1"])
    both = pc.feature_cols(df, a1)
    return {"image": [c for c in both if c.startswith("img_")],
            "pitch": pc.feature_cols(df, a0),
            "both": both}


def fit_eval(df, cols):
    trv = df[df.split.isin(["train", "val"])]
    te = df[df.split == "test"].sort_values("event_id")
    f1cv, C, g = pc.cv_select(trv, cols)
    m = pc.make_model(C, g).fit(trv[cols], trv.cls)
    p = m.predict_proba(te[cols])
    return f1cv, (C, g), p, list(m.classes_), te


rows = []
settings = []
# Classical calibration + YOLO: the two final configurations
for track, key in (("pitch-track config", "overall_best_ic0"), ("image-track config", "overall_best_ic1")):
    s = R2[key]
    settings.append(dict(method="Classical Calib + YOLO", config=track,
                         members=[(s["geom_tag"], YOLO, s["cls"])]))
# Fully classical: ensemble members of the final model (both tracks)
for ic in ("ic0", "ic1"):
    mem = [(m["geom"], ROOT / f"results/pure_v2/{m['det']}.csv", m["cls"]) for m in FC[ic]["members"]]
    settings.append(dict(method="Fully Classical", config=f"{ic} top-5 ensemble", members=mem))

for s in settings:
    feats = [build(t, p, c) for t, p, c in s["members"]]
    for gname in ("image", "pitch", "both"):
        probs, cvs = [], []
        for df in feats:
            cols = groups(df)[gname]
            f1cv, _, p, classes, te = fit_eval(df, cols)
            probs.append(p)
            cvs.append(f1cv)
        P = np.mean(probs, 0)
        pred = np.array(classes)[P.argmax(1)]
        m = pc.metrics(te.cls, pred, P, classes)
        row = dict(method=s["method"], config=s["config"], features=gname, n_features=len(groups(feats[0])[gname]),
                   cv_f1=float(np.mean(cvs)), test_macro_f1=float(m["macro_f1"]), test_acc=float(m["accuracy"]),
                   test_auc=float(m["macro_auc"]))
        rows.append(row)
        print(row, flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "results.csv", index=False)
json.dump(rows, open(OUT / "results.json", "w"), indent=2)
print()
print(df.pivot_table(index=["method", "config"], columns="features",
                     values=["cv_f1", "test_macro_f1"]).round(3).to_string())
