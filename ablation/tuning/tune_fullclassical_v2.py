# NOTE: server-side search script (docker, /workspace paths, 100+ CPU cores, original module layout src/pure_v2/).
#       Kept as a record of the hyper-parameter search; not needed to reproduce the final numbers
#       (use ablation/reported_methods/run_final.py).
"""
FULLY classical pipeline, round 2 (no CCBV, no calib_*, no YOLO).

Changes vs tune_fullclassical.py (decided BEFORE looking at any new test number):
  * stronger classical player detectors (adaptive grass model, Hough-only line removal, projection split)
  * robust feature option (drop count features)
  * selection by repeated stratified 5-fold x3 CV on train+val (instead of the 81-event val split)
  * PRIMARY result = ensemble (mean probability) of the top-5 CV configs, fit on train+val
    (single best config is reported as secondary)
Test is evaluated exactly once at the end.
Output: /workspace/results/pure_v2/tuning_fullclassical_v2/
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "src/pure_v2"))
import pure_classify as pc  # noqa: E402

OUT = ROOT / "results/pure_v2/tuning_fullclassical_v2"
OUT.mkdir(parents=True, exist_ok=True)
TOPK_ENSEMBLE = 5

DETECTORS = {
    "cp_nosplit": None,  # already built (fixed grass model, no split)
    "cp_adapt": ["--split", "0", "--grass-model", "adaptive", "--remove-lines", "2"],
    "cp_adapt_split": ["--split", "2", "--grass-model", "adaptive", "--remove-lines", "2",
                       "--split-wmult", "2.5", "--split-valley", "0.3"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def cls_namespace(tag, c, ic, robust):
    a = pc.get_parser().parse_args(["--tag", tag, "--image-cues", str(ic), "--robust", str(robust)])
    for k, v in c.items():
        setattr(a, k, v)
    return a


FEAT_CACHE = {}


def features(det, tag, c):
    pc.PLAYER_FILE = ROOT / f"results/pure_v2/{det}.csv"
    import pickle
    R = pickle.load(open(ROOT / f"results/pure_v2/{tag}/candidates.pkl", "rb"))
    return pc.build_features(R, cls_namespace(tag, c, 0, 0))


def job(j):
    det, tag, ci, c = j
    try:
        df = features(det, tag, c)
        trv = df[df.split.isin(["train", "val"])]
        out = []
        for ic in (0, 1):
            for robust in (0, 1):
                cols = pc.feature_cols(df, cls_namespace(tag, c, ic, robust))
                f1, C, g = pc.cv_select(trv, cols)
                out.append(dict(det=det, geom=tag, cls_id=ci, image_cues=ic, robust=robust, cv_f1=f1, C=C,
                                gamma=g, trv_events_with_H=int((trv.n_frames_h > 0).sum())))
        return out
    except Exception as e:
        return [dict(det=det, geom=tag, cls_id=ci, error=str(e)[-300:])]


def main():
    for det, args in DETECTORS.items():
        p = ROOT / f"results/pure_v2/{det}.csv"
        if args is not None and not p.exists():
            log("detecting players:", det)
            subprocess.run(["python", str(ROOT / "src/pure_v2/classical_players.py"), "--out", str(p)] + args,
                           check=True)
    allr = pd.read_csv(ROOT / "results/pure_v2/tuning_round2/all_rounds.csv")
    allr = allr[allr.val_f1.notna()]
    top = allr.groupby("geom").sel_score.max().sort_values(ascending=False).head(6).index.tolist()
    s1 = json.load(open(ROOT / "results/pure_v2/tuning/search_space.json"))
    s2 = json.load(open(ROOT / "results/pure_v2/tuning_round2/search_space.json"))
    gmap = {**{"tune_" + k: v for k, v in s1["geoms"].items()},
            **{"tune2_" + k: v for k, v in s2["geoms"].items()}}
    clss = s1["cls"]

    rows = []
    for det in DETECTORS:
        env = dict(os.environ, PURE_PLAYER_FILE=str(ROOT / f"results/pure_v2/{det}.csv"), PYTHONWARNINGS="ignore")
        for g in top:
            tag = f"fc_{det}_{g}"
            if not (ROOT / f"results/pure_v2/{tag}/candidates.pkl").exists():
                argv = ["python", str(ROOT / "src/pure_v2/pure_geometry.py"), "--tag", tag, "--workers", "110"]
                for k, v in gmap[g].items():
                    argv += ["--" + k.replace("_", "-"), str(v)]
                with open(ROOT / f"logs/pure_v2/{tag}.log", "w") as f:
                    subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
            t0 = time.time()
            with Pool(26) as pool:
                res = pool.map(job, [(det, tag, ci, c) for ci, c in enumerate(clss)])
            res = [r for rr in res for r in rr]
            rows += res
            cur = pd.DataFrame(res)
            pd.DataFrame(rows).to_csv(OUT / "all_experiments.csv", index=False)
            log(f"{tag} {time.time() - t0:.0f}s  " + " ".join(
                f"ic{ic}: cv_f1={cur[cur.image_cues == ic].cv_f1.max():.3f}" for ic in (0, 1))
                + f"  trvEvH={cur.trv_events_with_H.iloc[0]}/444")

    df = pd.DataFrame(rows)
    df = df[df.cv_f1.notna()].copy()
    summary = {}
    for ic in (0, 1):
        sub = df[df.image_cues == ic].sort_values("cv_f1", ascending=False).head(TOPK_ENSEMBLE)
        probs, singles = [], []
        for rank, (_, b) in enumerate(sub.iterrows()):
            c = clss[int(b.cls_id)]
            fdf = features(b.det, b.geom, c)
            cols = pc.feature_cols(fdf, cls_namespace(b.geom, c, ic, int(b.robust)))
            trv = fdf[fdf.split.isin(["train", "val"])]
            te = fdf[fdf.split == "test"].sort_values("event_id")
            g = b.gamma if b.gamma == "scale" else float(b.gamma)
            m = pc.make_model(float(b.C), g).fit(trv[cols], trv.cls)
            p = m.predict_proba(te[cols])
            probs.append(p)
            classes = list(m.classes_)
            if rank == 0:
                single = pc.metrics(te.cls, m.predict(te[cols]), p, classes)
                surv = dict(test_events_with_H=int((te.n_frames_h > 0).sum()))
            singles.append(dict(det=b.det, geom=b.geom, cls=c, robust=int(b.robust), cv_f1=float(b.cv_f1),
                                C=float(b.C), gamma=b.gamma))
        P = np.mean(probs, 0)
        pred = np.array(classes)[P.argmax(1)]
        ens = pc.metrics(te.cls, pred, P, classes)
        from sklearn.metrics import confusion_matrix, f1_score
        summary[f"ic{ic}"] = dict(
            primary_ensemble_top5={k: float(v) for k, v in ens.items()},
            ensemble_per_class_f1=dict(zip(classes, f1_score(te.cls, pred, average=None, labels=classes).round(4).tolist())),
            ensemble_confusion=confusion_matrix(te.cls, pred, labels=classes).tolist(),
            secondary_single_best={k: float(v) for k, v in single.items()},
            members=singles, **surv)
        pd.DataFrame(dict(event_id=te.event_id.values, cls=te.cls.values, prediction=pred,
                          **{f"prob_{c}": P[:, i] for i, c in enumerate(classes)})).to_csv(
            OUT / f"test_predictions_ensemble_ic{ic}.csv", index=False)
        log(f"FULL-CLASSICAL v2 ic{ic}: ENSEMBLE(top{TOPK_ENSEMBLE}) TEST macro_f1={ens['macro_f1']:.4f} "
            f"acc={ens['accuracy']:.4f} | single best TEST macro_f1={single['macro_f1']:.4f} "
            f"(cv_f1={sub.cv_f1.iloc[0]:.4f}, {sub.det.iloc[0]})")
    json.dump(summary, open(OUT / "final_summary.json", "w"), indent=2, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
