"""
Leakage-safe, uniform evaluation protocol for all methods.

For every (method, feature set):
  1. Candidate configs = geometry tags x classify params x robust x SVM grid.
  2. Select the config with the best GROUP-K-fold macro-F1 on train+val
     (groups = game, so no game appears in both the fitting and the scoring fold,
      exactly like the game-disjoint test split).          -> test is never touched
  3. Refit the selected config on train+val, evaluate ONCE on test.
  4. Report test macro-F1 with a bootstrap 95% CI, and paired McNemar tests.

Usage:
  python ablation/protocol/protocol.py   # steps 1-4, writes $PURE_RESULTS/protocol_results.json
"""
import argparse
import itertools
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/pure_classical"))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402

RESULTS = pg.RESULTS
YOLO_CSV = Path(os.getenv("YOLO_PLAYER_FILE", str(pg.PLAYER_FILE)))
CP_CSV = RESULTS / "classical_players_cp_nosplit.csv"

# classify-parameter candidates: every distinct setting in final_configs.json + the code default
CLASSIFY_GRID = [
    dict(w_fout=1.0, w_rec=1.0, w_gout=1.0, w_pout=0.5, max_cost=1.2, lam=0.5, topk=8),   # default
    dict(w_fout=0.5, w_rec=1.0, w_gout=0.5, w_pout=0.0, max_cost=1.5, lam=0.5, topk=5),
    dict(w_fout=1.0, w_rec=2.0, w_gout=2.0, w_pout=1.0, max_cost=1.5, lam=1.5, topk=10),
    dict(w_fout=2.0, w_rec=1.0, w_gout=2.0, w_pout=0.5, max_cost=1.5, lam=3.0, topk=10),
    dict(w_fout=2.0, w_rec=0.5, w_gout=1.0, w_pout=0.5, max_cost=1.2, lam=3.0, topk=5),
    dict(w_fout=2.0, w_rec=2.0, w_gout=2.0, w_pout=0.0, max_cost=1.2, lam=1.5, topk=5),
]

METHODS = {
    # geometry candidates: the tuned tags from final_configs.json + the untuned code default
    "Classical Calib + YOLO": dict(players=YOLO_CSV, geoms=["final_yolo_tune2_E_G043_0",
                                                            "final_yolo_tune2_E_G047_1",
                                                            "proto_yolo_default"]),
    "Fully Classical": dict(players=CP_CSV, geoms=["final_fc_tune2_E_G006_0",
                                                   "final_fc_tune2_E_G006_1",
                                                   "proto_fc_default"]),
}
FEATURE_SETS = ("image", "pitch", "both")


def ensure_inputs():
    """the tuned geometry runs + classical players come from run_final.py (--step fully / yolo);
    the untuned default geometry runs are computed here if missing."""
    here = Path(__file__).resolve().parents[2] / "src/pure_classical"
    need = [RESULTS / t / "candidates.pkl" for m in METHODS.values() for t in m["geoms"] if not t.startswith("proto_")]
    missing = [str(p) for p in need if not p.exists()] + ([str(CP_CSV)] if not CP_CSV.exists() else [])
    if missing:
        raise SystemExit("run `run_final.py --step fully` and `--step yolo` first; missing: " + ", ".join(missing))
    for tag, players in (("proto_yolo_default", YOLO_CSV), ("proto_fc_default", CP_CSV)):
        if not (RESULTS / tag / "candidates.pkl").exists():
            env = dict(os.environ, PURE_PLAYER_FILE=str(players), PYTHONWARNINGS="ignore")
            subprocess.run([sys.executable, str(here / "pure_geometry.py"), "--tag", tag], check=True, env=env)


def game_map():
    m = pd.read_csv(pg.MANIFEST, usecols=["event_id", "game"]).drop_duplicates("event_id")
    return dict(zip(m.event_id.astype(str), m.game))


def build(tag, players, c):
    pc.PLAYER_FILE = Path(players)
    R = pickle.load(open(RESULTS / tag / "candidates.pkl", "rb"))
    a = pc.get_parser().parse_args(["--tag", tag] + sum([["--" + k.replace("_", "-"), str(v)] for k, v in c.items()], []))
    return pc.build_features(R, a)


def cols_for(df, fset, robust):
    a0 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "0", "--robust", str(robust)])
    a1 = pc.get_parser().parse_args(["--tag", "x", "--image-cues", "1", "--robust", str(robust)])
    if fset == "pitch":
        return pc.feature_cols(df, a0)
    both = pc.feature_cols(df, a1)
    if fset == "image":
        return [c for c in both if c.startswith("img_")]
    return both


def cv_score(X, y, splits, C, g):
    s = []
    for tr, va in splits:
        m = pc.make_model(C, g, prob=False).fit(X[tr], y[tr])
        s.append(f1_score(y[va], m.predict(X[va]), average="macro"))
    return float(np.mean(s))


def bootstrap_ci(y, pred, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    v = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        v.append(f1_score(y[b], pred[b], average="macro"))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def mcnemar(y, p1, p2):
    a, b = (p1 == y), (p2 == y)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=int(os.getenv("PURE_WORKERS", 32)))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=str(RESULTS / "protocol_results.json"))
    a = ap.parse_args()

    ensure_inputs()
    games = game_map()
    out = {"protocol": vars(a), "results": []}
    preds = {}
    for method in a.methods.split(","):
        spec = METHODS[method]
        # ---- build all feature tables once
        tables = {}
        for gtag in spec["geoms"]:
            for ci, c in enumerate(CLASSIFY_GRID):
                tables[(gtag, ci)] = build(gtag, spec["players"], c)
        ref = next(iter(tables.values()))
        trv_mask = ref.split.isin(["train", "val"]).values
        te_mask = (ref.split == "test").values
        ev = ref.event_id.values
        for df in tables.values():
            assert (df.event_id.values == ev).all()
        y = ref.cls.values
        grp = np.array([games[e] for e in ev])
        ytv, gtv = y[trv_mask], grp[trv_mask]
        splits = []
        for r in range(a.n_repeats):
            sgk = StratifiedGroupKFold(n_splits=a.n_splits, shuffle=True, random_state=r)
            splits += list(sgk.split(np.zeros(len(ytv)), ytv, gtv))

        for fset in FEATURE_SETS:
            options = []
            for (gtag, ci), df in tables.items():
                if fset == "image" and ci > 0:
                    continue          # image cues do not depend on classify params
                for robust in (0, 1):
                    cols = cols_for(df, fset, robust)
                    X = df[cols].to_numpy(float)
                    for C, g in pc.SVM_GRID:
                        options.append(((gtag, ci, robust, C, g), X))
            scores = Parallel(n_jobs=a.jobs)(
                delayed(cv_score)(X[trv_mask], ytv, splits, k[3], k[4]) for k, X in options)
            best_i = int(np.argmax(scores))
            (gtag, ci, robust, C, g), X = options[best_i]
            model = pc.make_model(C, g).fit(X[trv_mask], ytv)
            pred = model.predict(X[te_mask])
            prob = model.predict_proba(X[te_mask])
            met = pc.metrics(y[te_mask], pred, prob, list(model.classes_))
            lo, hi = bootstrap_ci(y[te_mask], pred)
            res = dict(method=method, features=fset, n_options=len(options),
                       selected=dict(geometry=gtag, classify=CLASSIFY_GRID[ci], robust=robust, C=C, gamma=g),
                       group_cv_f1=scores[best_i],
                       test={k: float(v) for k, v in met.items()},
                       test_f1_ci95=[lo, hi],
                       test_events=int(te_mask.sum()),
                       test_events_with_H=int((ref.n_frames_h.values[te_mask] > 0).sum()))
            out["results"].append(res)
            preds[(method, fset)] = pred
            print(json.dumps(dict(method=method, features=fset, cv=round(res["group_cv_f1"], 4),
                                  test=round(met["macro_f1"], 4), ci=[round(lo, 3), round(hi, 3)],
                                  sel=res["selected"]["geometry"], ci_idx=ci, robust=robust, C=C, g=g)), flush=True)
        yte = y[te_mask]

    # ---- paired comparisons on the same test events
    keys = list(preds)
    comp = []
    for k1, k2 in itertools.combinations(keys, 2):
        p, n01, n10 = mcnemar(yte, preds[k1], preds[k2])
        comp.append(dict(a=" | ".join(k1), b=" | ".join(k2), a_only_correct=n01, b_only_correct=n10, p_value=p))
    out["mcnemar"] = comp
    out["test_predictions"] = {" | ".join(k): list(map(str, v)) for k, v in preds.items()}
    json.dump(out, open(a.out, "w"), indent=2, default=str)
    print("saved", a.out)


if __name__ == "__main__":
    main()
