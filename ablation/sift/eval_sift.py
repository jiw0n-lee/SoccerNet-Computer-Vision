"""
Baseline (no SIFT) vs + SIFT inter-frame propagation, for the 4 final configurations.
Identical protocol for both: SVM (C, gamma) by repeated 5x3 CV on train+val -> refit -> test once.
Fully Classical tracks use the same top-5 member ensemble as the final model.
Output: $PURE_RESULTS/sift/eval_summary.{csv,json}
Usage:  python ablation/sift/eval_sift.py   (after sift_propagation.py)
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/pure_classical"))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402

SRC = pg.RESULTS
OUT = SRC / "sift"
YOLO = Path(os.getenv("YOLO_PLAYER_FILE", str(REPO / "data/player_bottom_centers_yolo.csv")))
CP = SRC / "classical_players_cp_nosplit.csv"
CFG = json.load(open(REPO / "configs/final_configs.json"))


def feats(base, tag, players, c):
    pc.PLAYER_FILE = players
    R = pickle.load(open(base / tag / "candidates.pkl", "rb"))
    a = pc.get_parser().parse_args(["--tag", tag])
    for k, v in c.items():
        setattr(a, k, v)
    return pc.build_features(R, a), R


settings = []
for track, t in CFG["classical_calib_yolo"].items():
    settings.append(("Classical Calib + YOLO", track, t["image_cues"],
                     [("final_yolo_" + t["geom_tag"], YOLO, t["classify"], 0)]))
for track in ("pitch_track", "image_track"):
    t = CFG["fully_classical"][track]
    settings.append(("Fully Classical", track, t["image_cues"],
                     [("final_fc_" + m["geom_tag"], CP, m["classify"], m["robust"]) for m in t["members"]]))

rows = []
for method, track, ic, members in settings:
    for variant, base in (("baseline", SRC), ("+SIFT propagation", OUT)):
        probs, cvs, fh = [], [], []
        for tag, players, c, robust in members:
            df, R = feats(base, tag, players, c)
            a = pc.get_parser().parse_args(["--tag", "x", "--image-cues", str(ic), "--robust", str(robust)])
            cols = pc.feature_cols(df, a)
            trv = df[df.split.isin(["train", "val"])]
            te = df[df.split == "test"].sort_values("event_id")
            f1, C, g = pc.cv_select(trv, cols)
            m = pc.make_model(C, g).fit(trv[cols], trv.cls)
            probs.append(m.predict_proba(te[cols]))
            cvs.append(f1)
            classes = list(m.classes_)
            fh.append(np.mean([bool(r["cands"]) for r in R]))
        P = np.mean(probs, 0)
        pred = np.array(classes)[P.argmax(1)]
        met = pc.metrics(te.cls, pred, P, classes)
        rows.append(dict(method=method, track=track, variant=variant, cv_f1=round(float(np.mean(cvs)), 4),
                         test_macro_f1=round(float(met["macro_f1"]), 4), test_acc=round(float(met["accuracy"]), 4),
                         frame_H_ratio=round(float(np.mean(fh)), 4),
                         test_events_with_H=int((te.n_frames_h > 0).sum()),
                         trv_events_with_H=int((trv.n_frames_h > 0).sum())))
        print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "eval_summary.csv", index=False)
json.dump(rows, open(OUT / "eval_summary.json", "w"), indent=2)
print(df.to_string(index=False))
