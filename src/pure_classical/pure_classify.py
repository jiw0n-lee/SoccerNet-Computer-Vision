"""
Pure Classical v2 - temporal H selection + pitch-space features + RBF SVM.

Protocol (no test leakage):
  * default      : fit on train, select SVM hyper-params on val, print VAL metrics only.
  * --final      : the chosen config is refit on train+val and evaluated ONCE on test.
Every event is kept (survival = 100 %): events with no valid H get imputed geometry
features + a 'no_geometry' indicator, so the reported metric is over all events.

calib_h*, calib_confidence and CCBV are never read.

Usage (from the repository root, with PROJECT_ROOT / PURE_RESULTS set):
  python src/pure_classical/pure_classify.py --tag v2_default
  python src/pure_classical/pure_classify.py --tag v2_default --final
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import os
ROOT = Path(os.getenv("PROJECT_ROOT", "/workspace"))
# player foot points: PURE_PLAYER_FILE > YOLO_PLAYER_FILE > package YOLO CSV > repo data/ YOLO CSV
_pf = [os.getenv("PURE_PLAYER_FILE"), os.getenv("YOLO_PLAYER_FILE"),
       str(ROOT / "outputs/player_bottom_centers_yolo.csv"),
       str(Path(__file__).resolve().parents[2] / "data/player_bottom_centers_yolo.csv"),
       str(ROOT / "results/pitchspace_player_all/player_bottom_centers.csv")]
PLAYER_FILE = Path(next(f for f in _pf if f and Path(f).exists()) if any(f and Path(f).exists() for f in _pf) else _pf[-1])
REL_TIMES = [-2.0, -1.5, -1.0, -0.5]
IMG_W, IMG_H = 398.0, 224.0
PROBES = np.array([[IMG_W * fx, IMG_H * fy] for fx in (0.25, 0.5, 0.75) for fy in (0.55, 0.85)])


def to_world(Hi, pts):
    P = np.c_[pts, np.ones(len(pts))] @ Hi.T
    w = P[:, 2]
    ok = w > 1e-9
    out = np.full((len(pts), 2), np.nan)
    out[ok] = P[ok, :2] / w[ok, None]
    return out


def recost(c, a):
    return (c["prec"] + a.w_fout * c["fout"] + a.w_rec * (1 - c["rec"])
            + a.w_gout * c["gout"] + a.w_pout * c["pout"])


def select_event(frames, a):
    """frames: dict rt -> list of cands. Viterbi over 4 frames with a null state."""
    T = REL_TIMES
    states = []
    for t in T:
        cs = []
        for c in frames.get(t, []):
            cc = recost(c, a)
            if cc <= a.max_cost:
                d = dict(c)
                d["cc"] = cc
                d["Hi"] = np.linalg.inv(c["H"])
                d["probe"] = to_world(d["Hi"], PROBES)
                cs.append(d)
        cs.sort(key=lambda d: d["cc"])
        states.append(cs[: a.topk] + [None])            # None = failure state
    unary = [[(s["cc"] if s is not None else a.max_cost + a.null_pen) for s in st] for st in states]

    def trans(s1, s2):
        if s1 is None or s2 is None or a.lam == 0:
            return 0.0
        d = np.nanmedian(np.linalg.norm(s1["probe"] - s2["probe"], axis=1))
        if not np.isfinite(d):
            d = a.dmax
        return a.lam * min(d, a.dmax) / a.dmax

    acc = [np.array(unary[0])]
    back = []
    for t in range(1, len(T)):
        cur = np.zeros(len(states[t]))
        bp = np.zeros(len(states[t]), int)
        for j, s2 in enumerate(states[t]):
            vals = [acc[-1][i] + trans(s1, s2) for i, s1 in enumerate(states[t - 1])]
            bp[j] = int(np.argmin(vals))
            cur[j] = vals[bp[j]] + unary[t][j]
        acc.append(cur)
        back.append(bp)
    j = int(np.argmin(acc[-1]))
    path = [j]
    for bp in reversed(back):
        j = bp[j]
        path.append(j)
    path = path[::-1]
    return {T[t]: states[t][path[t]] for t in range(len(T))}


def fold(xy):
    """canonical half: candidates are already canonicalised so the view looks at x>=0;
    fold y (left/right side of the goal is irrelevant for the set-piece type)."""
    return np.c_[xy[:, 0], np.abs(xy[:, 1])]


def event_features(sel, players, frame_meta):
    f = {}
    valid = [t for t in REL_TIMES if sel.get(t) is not None]
    f["valid_ratio"] = len(valid) / len(REL_TIMES)
    f["no_geometry"] = float(len(valid) == 0)
    # ---- image-space / H-free classical cues (always available)
    ps = [players.get(t, np.zeros((0, 2))) for t in REL_TIMES]
    cnt = [len(p) for p in ps]
    f["img_player_cnt"] = np.mean(cnt)
    allp = np.vstack([p for p in ps if len(p)]) if sum(cnt) else np.zeros((0, 2))
    if len(allp):
        f["img_px_mean"] = allp[:, 0].mean() / IMG_W
        f["img_py_mean"] = allp[:, 1].mean() / IMG_H
        f["img_px_std"] = allp[:, 0].std() / IMG_W
        f["img_py_std"] = allp[:, 1].std() / IMG_H
    for k in ("field_frac", "line_px", "n_lines"):
        vals = [frame_meta.get(t, {}).get(k, np.nan) for t in REL_TIMES]
        f[f"img_{k}"] = np.nanmean(vals) if np.isfinite(vals).any() else np.nan
    if not valid:
        return f
    # ---- camera-view geometry (where is the camera looking on the pitch?)
    geo = []
    for t in valid:
        s = sel[t]
        W = to_world(s["Hi"], np.array([[IMG_W / 2, IMG_H * 0.6], [IMG_W / 2, IMG_H * 0.95],
                                        [IMG_W / 2, IMG_H * 0.3]]))
        c = fold(W)
        geo.append([c[0, 0], c[0, 1], c[1, 0], c[1, 1], c[2, 0], c[2, 1], s["cc"], s["rec"]])
    geo = np.nanmean(np.array(geo, float), 0)
    for k, v in zip(["view_x", "view_y", "view_bx", "view_by", "view_tx", "view_ty", "h_cost", "h_rec"], geo):
        f[k] = v
    f["view_d_goal"] = np.hypot(52.5 - f["view_x"], f["view_y"])
    f["view_d_spot"] = np.hypot(41.5 - f["view_x"], f["view_y"])
    f["view_d_corner"] = np.hypot(52.5 - f["view_x"], 34 - f["view_y"])
    # ---- players in pitch space
    pw = []
    for t in valid:
        p = players.get(t, np.zeros((0, 2)))
        if len(p):
            w = to_world(sel[t]["Hi"], p)
            w = w[np.isfinite(w).all(1)]
            w = w[(np.abs(w[:, 0]) <= 58) & (np.abs(w[:, 1]) <= 40)]
            pw.append(fold(w))
    pw = np.vstack(pw) if pw else np.zeros((0, 2))
    f["pl_valid_cnt"] = len(pw) / len(valid)
    if len(pw) == 0:
        return f
    x, y = pw[:, 0], pw[:, 1]
    dg = np.hypot(52.5 - x, y)
    f.update(pl_x_mean=x.mean(), pl_x_std=x.std(), pl_y_mean=y.mean(), pl_y_std=y.std(),
             pl_x_q25=np.percentile(x, 25), pl_x_q75=np.percentile(x, 75),
             pl_dgoal_mean=dg.mean(), pl_dgoal_min=dg.min(), pl_dgoal_q25=np.percentile(dg, 25),
             pl_in_box=np.mean((x > 36) & (y < 20.16)),
             pl_in_garea=np.mean((x > 47) & (y < 9.16)),
             pl_arc_zone=np.mean((x > 25) & (x <= 36) & (y < 20.16)),
             pl_corner_zone=np.mean((x > 42) & (y > 24)),
             pl_mid=np.mean(x < 25))
    hist, _, _ = np.histogram2d(x, y, bins=[[-60, 0, 25, 36, 47, 60], [0, 9.16, 20.16, 40]])
    hist = hist.ravel() / max(hist.sum(), 1)
    for i, v in enumerate(hist):
        f[f"grid_{i}"] = v
    return f


def _slope(vals):
    """least-squares slope over REL_TIMES (per second); NaN if < 2 finite frames."""
    t = np.array(REL_TIMES, float)
    v = np.asarray(vals, float)
    m = np.isfinite(v)
    if m.sum() < 2:
        return np.nan
    return float(np.polyfit(t[m], v[m], 1)[0])


def temporal_features(sel, players):
    """[v2 / A] how the scene changes over the 4 pre-kick frames.
    The original features average the 4 frames, so motion (players gathering in the box,
    a wall forming, the camera panning to the spot) is lost.
    img_t_*  : image space, always available (counted as image cues)
    pl_t_*, view_t_* : pitch space, only frames with a valid H (counted as pitch features)"""
    f = {}
    cnt, mx, my, sx, sy = [], [], [], [], []
    for t in REL_TIMES:
        p = players.get(t, np.zeros((0, 2)))
        cnt.append(len(p))
        if len(p):
            mx.append(p[:, 0].mean() / IMG_W); my.append(p[:, 1].mean() / IMG_H)
            sx.append(p[:, 0].std() / IMG_W); sy.append(p[:, 1].std() / IMG_H)
        else:
            mx.append(np.nan); my.append(np.nan); sx.append(np.nan); sy.append(np.nan)
    f["img_t_cnt_slope"] = _slope(cnt)
    f["img_t_cnt_std"] = float(np.std(cnt))
    f["img_t_px_slope"] = _slope(mx)
    f["img_t_py_slope"] = _slope(my)
    f["img_t_pxstd_slope"] = _slope(sx)
    f["img_t_pystd_slope"] = _slope(sy)
    # pitch space (per valid frame)
    vx, pxm, pxs, pys, pdg = [], [], [], [], []
    for t in REL_TIMES:
        s = sel.get(t)
        if s is None:
            vx.append(np.nan); pxm.append(np.nan); pxs.append(np.nan); pys.append(np.nan); pdg.append(np.nan)
            continue
        c = fold(to_world(s["Hi"], np.array([[IMG_W / 2, IMG_H * 0.6]])))
        vx.append(c[0, 0])
        p = players.get(t, np.zeros((0, 2)))
        w = to_world(s["Hi"], p) if len(p) else np.zeros((0, 2))
        w = w[np.isfinite(w).all(1)] if len(w) else w
        w = w[(np.abs(w[:, 0]) <= 58) & (np.abs(w[:, 1]) <= 40)] if len(w) else w
        if len(w):
            w = fold(w)
            pxm.append(w[:, 0].mean()); pxs.append(w[:, 0].std()); pys.append(w[:, 1].std())
            pdg.append(np.hypot(52.5 - w[:, 0], w[:, 1]).mean())
        else:
            pxm.append(np.nan); pxs.append(np.nan); pys.append(np.nan); pdg.append(np.nan)
    f["view_t_x_slope"] = _slope(vx)
    f["pl_t_x_slope"] = _slope(pxm)
    f["pl_t_xstd_slope"] = _slope(pxs)
    f["pl_t_ystd_slope"] = _slope(pys)
    f["pl_t_dgoal_slope"] = _slope(pdg)
    return f


def build_features(R, a):
    pl = pd.read_csv(PLAYER_FILE, usecols=["event_id", "relative_time", "bottom_x", "bottom_y", "det_conf"])
    pl["event_id"] = pl.event_id.astype(str)
    pl = pl[pl.relative_time.isin(REL_TIMES) & (pl.det_conf >= a.min_det_conf)]
    P = {}
    for (e, t), g in pl.groupby(["event_id", "relative_time"]):
        P.setdefault(e, {})[float(t)] = g[["bottom_x", "bottom_y"]].to_numpy(float)
    ev = {}
    for r in R:
        e, t = r["key"]
        d = ev.setdefault(e, dict(cls=r["class"], split=r["split"], frames={}, meta={}))
        d["frames"][t] = r["cands"]
        d["meta"][t] = {k: r.get(k, np.nan) for k in ("field_frac", "line_px", "n_lines")}
    rows = []
    for e, d in ev.items():
        sel = select_event(d["frames"], a)
        f = event_features(sel, P.get(e, {}), d["meta"])
        if getattr(a, "temporal", 0):
            f.update(temporal_features(sel, P.get(e, {})))
        f.update(event_id=e, cls=d["cls"], split=d["split"],
                 n_frames_h=sum(sel[t] is not None for t in REL_TIMES))
        rows.append(f)
    # deterministic row order (results must not depend on multiprocessing order)
    return pd.DataFrame(rows).sort_values("event_id").reset_index(drop=True)


META = {"event_id", "cls", "split", "n_frames_h"}


def feature_cols(df, a):
    cols = [c for c in df.columns if c not in META]
    if not a.image_cues:
        cols = [c for c in cols if not c.startswith("img_")]
    if getattr(a, "robust", 0):
        # drop raw counts (most sensitive to detector misses / false alarms)
        cols = [c for c in cols if "cnt" not in c]
    return cols


def cv_select(trv, cols, n_splits=5, n_repeats=3):
    """Repeated stratified K-fold on train+val; returns (best_f1, C, gamma). Test never touched."""
    from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
    trv = trv.sort_values("event_id")   # deterministic fold assignment (independent of row order)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=0)
    best = None
    for C, g in SVM_GRID:
        f = cross_val_score(make_model(C, g, prob=False), trv[cols], trv.cls, scoring="f1_macro", cv=cv).mean()
        if best is None or f > best[0] + 1e-9:
            best = (float(f), C, g)
    return best


def make_model(C, gamma, prob=True):
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=False)),
                     ("sc", StandardScaler()),
                     ("svc", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced",
                                 probability=prob, random_state=42))])


SVM_GRID = [(C, g) for C in (0.3, 1, 3, 10, 30) for g in ("scale", 0.01, 0.03, 0.1)]


def select_svm(tr, va, cols):
    """Pick (C, gamma) on VAL macro-F1. Also returns train 5-fold CV F1 (for robustness)."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    best = None
    for C, g in SVM_GRID:
        m = make_model(C, g, prob=False).fit(tr[cols], tr.cls)
        f1 = f1_score(va.cls, m.predict(va[cols]), average="macro")
        if best is None or f1 > best[0] + 1e-9:
            best = (f1, C, g)
    f1v, C, g = best
    cv = cross_val_score(make_model(C, g, prob=False), tr[cols], tr.cls, scoring="f1_macro",
                         cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
    return f1v, float(cv), C, g


def metrics(y, pred, prob, classes):
    out = dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, average="macro"))
    try:
        Y = pd.get_dummies(y).reindex(columns=classes, fill_value=0).values
        out["macro_auc"] = roc_auc_score(Y, prob, multi_class="ovr", average="macro")
    except Exception:
        out["macro_auc"] = float("nan")
    return out


def get_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--w-fout", type=float, default=1.0)
    ap.add_argument("--w-rec", type=float, default=1.0)
    ap.add_argument("--w-gout", type=float, default=1.0)
    ap.add_argument("--w-pout", type=float, default=0.5)
    ap.add_argument("--max-cost", type=float, default=1.2)
    ap.add_argument("--null-pen", type=float, default=0.0)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--dmax", type=float, default=15.0)
    ap.add_argument("--min-det-conf", type=float, default=0.3)
    ap.add_argument("--image-cues", type=int, default=0)
    ap.add_argument("--robust", type=int, default=0)
    ap.add_argument("--temporal", type=int, default=0, help="[v2] add 4-frame temporal features")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)

    base = Path(os.getenv("PURE_RESULTS", str(ROOT / "results/pure_v2"))) / a.tag
    R = pickle.load(open(base / "candidates.pkl", "rb"))
    df = build_features(R, a)
    cols = feature_cols(df, a)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

    # survival / H statistics
    surv = {s: dict(events=int(len(g)), events_with_H=int((g.n_frames_h > 0).sum()),
                    frame_H_ratio=float(g.n_frames_h.sum() / (4 * max(len(g), 1))))
            for s, g in (("train", tr), ("val", va), ("test", te))}

    f1v, cvf1, C, g = select_svm(tr, va, cols)
    m = make_model(C, g).fit(tr[cols], tr.cls)
    pv = m.predict(va[cols])
    val_m = metrics(va.cls, pv, m.predict_proba(va[cols]), list(m.classes_))
    res = dict(tag=a.tag, config={k: v for k, v in vars(a).items() if k not in ("final", "quiet")},
               svm=dict(C=C, gamma=g), train_cv_f1=cvf1, n_features=len(cols), survival=surv,
               val={k: float(v) for k, v in val_m.items()},
               val_events_with_H=surv["val"]["events_with_H"])
    print(json.dumps(dict(val=res["val"], svm=res["svm"], survival=surv)))
    if not a.quiet:
        print(classification_report(va.cls, pv, digits=4))
        print(confusion_matrix(va.cls, pv, labels=list(m.classes_)))

    out = base / f"classify{a.out_suffix}"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "event_features.csv", index=False)

    if a.final:
        trv = pd.concat([tr, va])
        mf = make_model(C, g).fit(trv[cols], trv.cls)
        pt = mf.predict(te[cols])
        prob = mf.predict_proba(te[cols])
        test_m = metrics(te.cls, pt, prob, list(mf.classes_))
        res["test"] = {k: float(v) for k, v in test_m.items()}
        print("=" * 70)
        print("PURE CLASSICAL v2 - FINAL TEST (one-time, all test events kept)")
        print("=" * 70)
        for k, v in test_m.items():
            print(f"{k:18s}: {v:.4f}")
        print(f"test events evaluated : {len(te)} / 75   (events with >=1 H: {surv['test']['events_with_H']})")
        print(classification_report(te.cls, pt, digits=4))
        print(confusion_matrix(te.cls, pt, labels=list(mf.classes_)))
        pdf = te[["event_id", "cls", "n_frames_h"]].copy()
        pdf["prediction"] = pt
        for i, c in enumerate(mf.classes_):
            pdf[f"prob_{c}"] = prob[:, i]
        pdf.to_csv(out / "test_predictions.csv", index=False)
    json.dump(res, open(out / ("metrics_final.json" if a.final else "metrics_val.json"), "w"),
              indent=2, default=str)
    return res


if __name__ == "__main__":
    main()
