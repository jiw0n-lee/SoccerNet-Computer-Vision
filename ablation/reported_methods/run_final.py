"""
Reproduce the FINAL results reported in the report (no tuning; configs are fixed in configs/final_configs.json).

Steps (choose with --step, default: all)
  yolo      Classical Calibration + YOLO   (classical homography, YOLO players)        -> needs YOLO CSV
  fully     Fully Classical                (classical homography, classical players)   -> no deep learning
  ablation  Feature-group ablation (image / pitch / both) for both methods

Environment variables
  PROJECT_ROOT      data root that contains outputs/frame_balanced.csv and extracted_frames/
  PURE_RESULTS      where results are written            (default: $PROJECT_ROOT/results/pure_v2)
  YOLO_PLAYER_FILE  YOLO foot-point CSV                  (default: data/player_bottom_centers_yolo.csv)

calib_h*, calib_confidence and CCBV predictions are never read by any step.
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PC_DIR = REPO / "src/pure_classical"
sys.path.insert(0, str(PC_DIR))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402

CFG = json.load(open(REPO / "configs/final_configs.json"))
RESULTS = pg.RESULTS
YOLO_CSV = Path(os.getenv("YOLO_PLAYER_FILE", str(REPO / "data/player_bottom_centers_yolo.csv")))
CP_CSV = RESULTS / "classical_players_cp_nosplit.csv"
PY = sys.executable


def sh(cmd, env_extra=None):
    env = dict(os.environ, PYTHONWARNINGS="ignore", **(env_extra or {}))
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def run_geometry(tag, geom, players):
    if (RESULTS / tag / "candidates.pkl").exists():
        print(f"[skip] geometry {tag} exists")
        return
    argv = [PY, PC_DIR / "pure_geometry.py", "--tag", tag]
    for k, v in geom.items():
        argv += ["--" + k.replace("_", "-"), v]
    sh(argv, {"PURE_PLAYER_FILE": str(players)})


def cls_args(c):
    out = []
    for k, v in c.items():
        out += ["--" + k.replace("_", "-"), str(v)]
    return out


def features(tag, players, c):
    pc.PLAYER_FILE = Path(players)
    R = pickle.load(open(RESULTS / tag / "candidates.pkl", "rb"))
    a = pc.get_parser().parse_args(["--tag", tag] + cls_args(c))
    return pc.build_features(R, a)


def gamma(g):
    return g if g == "scale" else float(g)


# ----------------------------------------------------------------------------------------------
def step_yolo():
    assert YOLO_CSV.exists(), f"YOLO CSV not found: {YOLO_CSV} (run src/data_prep/run_yolo_players.py)"
    out = {}
    for track, t in CFG["classical_calib_yolo"].items():
        tag = "final_yolo_" + t["geom_tag"]
        run_geometry(tag, t["geometry"], YOLO_CSV)
        # protocol of the reported result: SVM chosen on val, refit on train+val, test once
        sh([PY, PC_DIR / "pure_classify.py", "--tag", tag, "--image-cues", t["image_cues"], "--final",
            "--out-suffix", f"_final_{track}"] + cls_args(t["classify"]), {"PURE_PLAYER_FILE": str(YOLO_CSV)})
        m = json.load(open(RESULTS / tag / f"classify_final_{track}" / "metrics_final.json"))
        out[track] = dict(test=m["test"], val=m["val"], reported_test_macro_f1=t["reported_test_macro_f1"])
        print(f"[Classical Calib + YOLO | {track}] test macro-F1 = {m['test']['macro_f1']:.4f} "
              f"(reported {t['reported_test_macro_f1']:.4f})", flush=True)
    return out


def ensure_classical_players():
    if not CP_CSV.exists():
        sh([PY, PC_DIR / "classical_players.py", "--out", CP_CSV] + CFG["fully_classical"]["player_detector"]["args"])


def step_fully():
    ensure_classical_players()
    fc = CFG["fully_classical"]
    for g, geom in fc["geometries"].items():
        run_geometry("final_fc_" + g, geom, CP_CSV)
    out = {}
    for track in ("pitch_track", "image_track"):
        t = fc[track]
        probs = []
        for m in t["members"]:
            df = features("final_fc_" + m["geom_tag"], CP_CSV, m["classify"])
            a = pc.get_parser().parse_args(["--tag", "x", "--image-cues", str(t["image_cues"]),
                                            "--robust", str(m["robust"])])
            cols = pc.feature_cols(df, a)
            trv = df[df.split.isin(["train", "val"])]
            te = df[df.split == "test"].sort_values("event_id")
            model = pc.make_model(float(m["C"]), gamma(m["gamma"])).fit(trv[cols], trv.cls)
            probs.append(model.predict_proba(te[cols]))
            classes = list(model.classes_)
        P = np.mean(probs, 0)
        pred = np.array(classes)[P.argmax(1)]
        met = {k: float(v) for k, v in pc.metrics(te.cls, pred, P, classes).items()}
        out[track] = dict(test=met, reported_test_macro_f1=t["reported_test_macro_f1"],
                          test_events_with_H=int((te.n_frames_h > 0).sum()))
        pd.DataFrame(dict(event_id=te.event_id.values, cls=te.cls.values, prediction=pred)).to_csv(
            RESULTS / f"final_fully_classical_{track}_test_predictions.csv", index=False)
        print(f"[Fully Classical | {track}] test macro-F1 = {met['macro_f1']:.4f} "
              f"(reported {t['reported_test_macro_f1']:.4f})", flush=True)
    return out


def step_ablation():
    """image / pitch / both with an identical protocol (repeated 5x3 CV on train+val -> test once)."""
    def groups(df):
        a0 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "0"])
        a1 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "1"])
        both = pc.feature_cols(df, a1)
        return {"image": [c for c in both if c.startswith("img_")], "pitch": pc.feature_cols(df, a0), "both": both}

    settings = []
    if YOLO_CSV.exists():
        for track, t in CFG["classical_calib_yolo"].items():
            settings.append(("Classical Calib + YOLO", track, [("final_yolo_" + t["geom_tag"], YOLO_CSV, t["classify"])]))
    fc = CFG["fully_classical"]
    for track in ("pitch_track", "image_track"):
        settings.append(("Fully Classical", track,
                         [("final_fc_" + m["geom_tag"], CP_CSV, m["classify"]) for m in fc[track]["members"]]))
    rows = []
    for method, track, members in settings:
        feats = [features(*m) for m in members]
        for gname in ("image", "pitch", "both"):
            probs, cvs = [], []
            for df in feats:
                cols = groups(df)[gname]
                trv = df[df.split.isin(["train", "val"])]
                te = df[df.split == "test"].sort_values("event_id")
                f1cv, C, g = pc.cv_select(trv, cols)
                model = pc.make_model(C, g).fit(trv[cols], trv.cls)
                probs.append(model.predict_proba(te[cols]))
                cvs.append(f1cv)
                classes = list(model.classes_)
            P = np.mean(probs, 0)
            pred = np.array(classes)[P.argmax(1)]
            met = pc.metrics(te.cls, pred, P, classes)
            rows.append(dict(method=method, config=track, features=gname, cv_f1=float(np.mean(cvs)),
                             test_macro_f1=float(met["macro_f1"])))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "final_ablation_feature_groups.csv", index=False)
    print(df.pivot_table(index=["method", "config"], columns="features",
                         values=["cv_f1", "test_macro_f1"]).round(3).to_string())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["all", "yolo", "fully", "ablation"])
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    if a.step in ("all", "yolo"):
        summary["classical_calib_yolo"] = step_yolo()
    if a.step in ("all", "fully"):
        summary["fully_classical"] = step_fully()
    if a.step in ("all", "ablation"):
        summary["ablation_feature_groups"] = step_ablation()
    json.dump(summary, open(RESULTS / f"final_summary_{a.step}.json", "w"), indent=2, default=str)
    print("saved", RESULTS / f"final_summary_{a.step}.json")


if __name__ == "__main__":
    main()
