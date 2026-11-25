"""
[v2] Improvement study, evaluated with the SAME leakage-safe protocol as protocol.py
(game-grouped 5-fold x 2 CV on train+val; the variant is chosen on CV only; test once).

Variants (for each method):
  base  : pitch + image features in one RBF-SVM                       (= protocol.py 'both')
  A     : base + 4-frame temporal features   (pure_classify --temporal 1)
  B     : base + H-quality gating: pitch features of events with an unreliable H are
          set to missing (-> train median) and flagged with 'gated'
  A+B   : both of the above
  C     : late fusion: separate image-SVM and pitch-SVM, probabilities averaged with
          weight w (chosen by CV). Each sub-model may use A and/or B (chosen by CV).

Usage:
  python ablation/protocol/improve.py   # writes $PURE_RESULTS/improve_results.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/pure_classical"))
import protocol as P  # noqa: E402
import pure_classify as pc  # noqa: E402

GATES = ["none", "valid<0.5", "hcost>q75", "valid<0.5|hcost>q75"]
WEIGHTS = [0.25, 0.5, 0.75]          # weight of the image model in late fusion
META = {"event_id", "cls", "split", "n_frames_h"}
INDICATORS = {"valid_ratio", "no_geometry", "gated"}


def apply_gate(df, mode, trv_mask):
    """[B] hide pitch features of events whose homography is unreliable.
    Thresholds use train+val feature values only (no labels, no test)."""
    if mode == "none":
        return df
    df = df.copy()
    bad = np.zeros(len(df), bool)
    if "valid<0.5" in mode:
        bad |= df["valid_ratio"].values < 0.5
    if "hcost>q75" in mode and "h_cost" in df:
        hc = df["h_cost"].values
        thr = np.nanpercentile(hc[trv_mask], 75)
        bad |= np.nan_to_num(hc, nan=-np.inf) > thr
    pitch = [c for c in df.columns if c not in META and c not in INDICATORS and not c.startswith("img_")]
    df.loc[bad, pitch] = np.nan
    df["gated"] = bad.astype(float)
    return df


def cv_full(X, y, splits, C, g):
    """group-CV macro-F1; splits index the full table (train+val rows only)."""
    s = []
    for tr, va in splits:
        m = pc.make_model(C, g, prob=False).fit(X[tr], y[tr])
        s.append(f1_score(y[va], m.predict(X[va]), average="macro"))
    return float(np.mean(s))


def search(tables, fset, gates, trv_mask, y, splits, jobs):
    """grid search by group-CV. returns list of (score, key, X) sorted best-first."""
    options = []
    for (tkey, gtag, ci), df0 in tables.items():
        if fset == "image" and ci > 0:
            continue
        for gate in (gates if fset != "image" else ["none"]):
            df = apply_gate(df0, gate, trv_mask)
            for robust in (0, 1):
                cols = P.cols_for(df, fset, robust)
                X = df[cols].to_numpy(float)
                for C, g in pc.SVM_GRID:
                    options.append(((tkey, gtag, ci, gate, robust, C, g), X))
    scores = Parallel(n_jobs=jobs)(
        delayed(cv_full)(X, y, splits, k[5], k[6]) for k, X in options)
    order = np.argsort(scores)[::-1]
    return [(float(scores[i]), options[i][0], options[i][1]) for i in order]


def oof_proba(X, y, splits, C, g):
    """out-of-fold probabilities per split (list of (va_idx, proba))."""
    out = []
    for tr, va in splits:
        m = pc.make_model(C, g, prob=True).fit(X[tr], y[tr])
        out.append((va, m.predict_proba(X[va]), list(m.classes_)))
    return out


def fusion_cv(oi, op, y, w):
    s = []
    for (va, pi, cls), (_, pp, _) in zip(oi, op):
        pr = np.array(cls)[(w * pi + (1 - w) * pp).argmax(1)]
        s.append(f1_score(y[va], pr, average="macro"))
    return float(np.mean(s))


def describe(key):
    tkey, gtag, ci, gate, robust, C, g = key
    return dict(temporal=int(tkey == "T"), geometry=gtag, classify=P.CLASSIFY_GRID[ci],
                gate=gate, robust=robust, C=C, gamma=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=int(os.getenv("PURE_WORKERS", 32)))
    ap.add_argument("--methods", default=",".join(P.METHODS))
    ap.add_argument("--out", default=str(P.RESULTS / "improve_results.json"))
    a = ap.parse_args()

    games = P.game_map()
    out = {"results": []}
    for method in a.methods.split(","):
        spec = P.METHODS[method]
        tables = {}
        for gtag in spec["geoms"]:
            for ci, c in enumerate(P.CLASSIFY_GRID):
                tables[("0", gtag, ci)] = P.build(gtag, spec["players"], c)
                tables[("T", gtag, ci)] = P.build(gtag, spec["players"], {**c, "temporal": 1})
        ref = next(iter(tables.values()))
        for df in tables.values():
            assert (df.event_id.values == ref.event_id.values).all()
        trv = ref.split.isin(["train", "val"]).values
        te = (ref.split == "test").values
        y = ref.cls.values
        grp = np.array([games[e] for e in ref.event_id.values])
        # identical splits to protocol.py (indices are into the train+val subset)
        ytv, gtv = y[trv], grp[trv]
        sub = []
        for r in range(2):
            sub += list(StratifiedGroupKFold(5, shuffle=True, random_state=r).split(np.zeros(len(ytv)), ytv, gtv))
        tv_idx = np.nonzero(trv)[0]
        splits = [(tv_idx[tr], tv_idx[va]) for tr, va in sub]

        def pick(sel):
            return {k: v for k, v in tables.items() if k[0] in sel}

        def fit_eval(X, C, g):
            m = pc.make_model(C, g).fit(X[trv], y[trv])
            return m.predict(X[te]), m.predict_proba(X[te]), list(m.classes_)

        # gate thresholds are computed on train+val rows only

        variants = {}
        for name, tsel, gates in [("base", "0", ["none"]), ("A", "T", ["none"]),
                                  ("B", "0", GATES[1:]), ("A+B", "T", GATES[1:])]:
            best = search(pick(tsel), "both", gates, trv, y, splits, a.jobs)[0]
            variants[name] = dict(cv=best[0], key=best[1], X=best[2], kind="single")
            print(json.dumps(dict(method=method, variant=name, cv=round(best[0], 4), sel=describe(best[1]))), flush=True)

        # ---- C: late fusion (sub-models may use A / B, chosen by CV)
        bi = search(pick("0T"), "image", ["none"], trv, y, splits, a.jobs)[0]
        bp = search(pick("0T"), "pitch", GATES, trv, y, splits, a.jobs)[0]
        oi = oof_proba(bi[2], y, splits, bi[1][5], bi[1][6])
        op = oof_proba(bp[2], y, splits, bp[1][5], bp[1][6])
        ws = [(fusion_cv(oi, op, y, w), w) for w in WEIGHTS]
        cvC, w = max(ws)
        variants["C"] = dict(cv=cvC, kind="fusion", w=w, img=bi, pit=bp)
        print(json.dumps(dict(method=method, variant="C", cv=round(cvC, 4), w=w,
                              image_sub=describe(bi[1]), pitch_sub=describe(bp[1]),
                              all_w={str(w_): round(s, 4) for s, w_ in ws})), flush=True)

        # ---- test: every variant is evaluated (reported as ablation), but the
        #      FINAL choice is the variant with the best CV, decided before looking at test.
        final = max(variants, key=lambda k: variants[k]["cv"])
        yte = y[te]
        preds = {}
        for name, v in variants.items():
            if v["kind"] == "single":
                pr, prob, cls = fit_eval(v["X"], v["key"][5], v["key"][6])
                sel = describe(v["key"])
            else:
                _, pi, cls = fit_eval(v["img"][2], v["img"][1][5], v["img"][1][6])
                _, pp, _ = fit_eval(v["pit"][2], v["pit"][1][5], v["pit"][1][6])
                prob = v["w"] * pi + (1 - v["w"]) * pp
                pr = np.array(cls)[prob.argmax(1)]
                sel = dict(w_image=v["w"], image_sub=describe(v["img"][1]), pitch_sub=describe(v["pit"][1]))
            met = pc.metrics(yte, pr, prob, cls)
            lo, hi = P.bootstrap_ci(yte, pr)
            preds[name] = pr
            res = dict(method=method, variant=name, final_choice=(name == final), cv_f1=v["cv"],
                       test={k: float(x) for k, x in met.items()}, test_f1_ci95=[lo, hi], selected=sel)
            if name != "base":
                p, n01, n10 = P.mcnemar(yte, pr, preds["base"])
                res["vs_base_mcnemar"] = dict(variant_only_correct=n01, base_only_correct=n10, p_value=p)
            out["results"].append(res)
            print(json.dumps(dict(method=method, variant=name, final=(name == final), cv=round(v["cv"], 4),
                                  test=round(met["macro_f1"], 4), ci=[round(lo, 3), round(hi, 3)],
                                  mcnemar=res.get("vs_base_mcnemar"))), flush=True)
    json.dump(out, open(a.out, "w"), indent=2, default=str)
    print("saved", a.out)


if __name__ == "__main__":
    main()
