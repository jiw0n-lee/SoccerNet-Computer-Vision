"""
Learned-calibration baselines, evaluated with exactly the same features / SVM / protocol as the
classical pipeline, so only the CALIBRATION (and the player detector) changes.

  calibration \\ players |  YOLO                     | classical (grass blobs)
  ----------------------+---------------------------+------------------------------
  CCBV (learned)        |  CCBV + YOLO              |  CCBV + classical players
  Hybrid (CCBV init +   |  Hybrid + YOLO            |  Hybrid + classical players
   classical refinement)|                           |
  classical (ours)      |  protocol.py              |  protocol.py

CCBV  : the pretrained SoccerNet CCBV homography stored in the manifest (calib_h0..8, world metres
        -> 1280x720 image; only present when calib_confidence >= 0.5). Rescaled to the 398x224 frames.
        Used as-is: one candidate per frame, accepted unconditionally (no classical gating).
Hybrid: CCBV H as initialisation, then classical refinement: project the pitch model, match every
        visible model point to the nearest detected line pixel (top-hat + Canny, distance transform),
        re-estimate H with RANSAC; iterate with a shrinking radius; keep the result only if the
        classical cost (same score as pure_geometry.py) improves, otherwise keep the CCBV H.
        Like CCBV it is accepted unconditionally, so both cover the same frames and differ only in H.

THIS SCRIPT (and only this script) reads calib_h* - it is a learned baseline, NOT Pure Classical.

Image-space features (field_frac, line_px, n_lines, players in the image) are copied from the
classical run of the same player detector, so they are identical across calibrations.

Usage:
  python ablation/baselines/learned_calib.py --stage build   # candidates.pkl for 4 (calib, players) runs
  python ablation/baselines/learned_calib.py --stage eval    # P2 protocol (run protocol.py first for McNemar)
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/pure_classical"))
sys.path.insert(0, str(REPO / "ablation/protocol"))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402
import protocol as proto  # noqa: E402

RESULTS = pg.RESULTS
CFG = json.load(open(REPO / "configs/final_configs.json"))
CCBV_W, CCBV_H = 1280.0, 720.0

# line extraction + scoring parameters = the final Classical Calib + YOLO image-track geometry
GEOM = dict(h_lo=28, h_hi=95, s_lo=40, v_lo=35, min_field_frac=0.03, erode=3,
            line_mode="tophat_canny", gauss_k=3, tophat_k=9, tophat_thr=18, canny_low=30, canny_high=90,
            min_comp_extent=12, tau=5.0, min_vis=40, w_fout=1.0, w_rec=1.0, w_gout=1.0, w_pout=0.5,
            recall_thick=5, world_margin=6.0)
GEOM.update({k: v for k, v in CFG["classical_calib_yolo"]["image_track"]["geometry"].items() if k in GEOM})

# (run tag, player csv, classical tag whose image-space meta is reused)
RUNS = {
    "ccbv_yolo":   ("ccbv",   "yolo", "final_yolo_tune2_E_G047_1"),
    "ccbv_cp":     ("ccbv",   "cp",   "final_fc_tune2_E_G006_0"),
    "hybrid_yolo": ("hybrid", "yolo", "final_yolo_tune2_E_G047_1"),
    "hybrid_cp":   ("hybrid", "cp",   "final_fc_tune2_E_G006_0"),
}
PLAYERS = {"yolo": proto.YOLO_CSV, "cp": proto.CP_CSV}
NAMES = {"ccbv_yolo": "CCBV + YOLO", "ccbv_cp": "CCBV + classical players",
         "hybrid_yolo": "Hybrid + YOLO", "hybrid_cp": "Hybrid + classical players"}

DENSE = np.vstack(pg.model_polylines(0.5)).astype(np.float64)
G = {}


# ---------------------------------------------------------------------------------------- scoring
def frame_ctx(img, a):
    green, filled, inner, outer = pg.field_masks(img, a)
    lp = pg.line_pixels(img, inner, a)
    dt, lab = cv2.distanceTransformWithLabels((lp == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(lp > 0)                 # line pixels are the zeros of the DT input
    zero_xy = np.zeros((lab.max() + 1, 2))
    zero_xy[lab[lp > 0]] = np.c_[xs, ys]        # label -> coordinates of that line pixel
    return dict(inner=inner, outer=outer, lp=lp, dt=dt, lab=lab, zero_xy=zero_xy,
                Hh=img.shape[0], Ww=img.shape[1])


def score(H, ctx, ppts, a):
    """same cost terms as pure_geometry.process_frame (stage 1 + stage 2), for one H."""
    Hh, Ww, inner, outer, lp = ctx["Hh"], ctx["Ww"], ctx["inner"], ctx["outer"], ctx["lp"]
    dtc = np.minimum(ctx["dt"], a.tau)
    (uv,), (w,) = pg.apply_H(H[None], pg.MODEL_PTS.astype(float))
    u, v = uv[:, 0], uv[:, 1]
    vis = (w > 0) & (u >= 0) & (u < Ww - 1) & (v >= 0) & (v < Hh - 1)
    ui, vi = np.clip(u, 0, Ww - 1).astype(int), np.clip(v, 0, Hh - 1).astype(int)
    ins, outs = vis & (inner[vi, ui] > 0), vis & (outer[vi, ui] == 0)
    if ins.sum() < a.min_vis:
        return None
    prec = float((dtc[vi, ui] * ins).sum() / ins.sum() / a.tau)
    fout = float(outs.sum() / max(vis.sum(), 1))
    ys, xs = np.nonzero(lp)
    if len(xs) > 600:
        s = np.random.RandomState(0).choice(len(xs), 600, replace=False)
        xs, ys = xs[s], ys[s]
    canvas = np.zeros((Hh, Ww), np.uint8)
    for poly in pg.MODEL_POLYS:
        (pp,), (ww,) = pg.apply_H(H[None], poly)
        m = ww > 0
        if m.sum() >= 2:
            cv2.polylines(canvas, [np.round(np.clip(pp[m], -1e4, 1e4)).astype(np.int32)], False, 255, a.recall_thick)
    rec = float((canvas[ys, xs] > 0).mean()) if len(xs) else 0.0
    Hi = np.linalg.inv(H)
    gy, gx = np.nonzero(inner[::4, ::4])
    gpts = np.c_[gx * 4, gy * 4].astype(float)
    if len(gpts) > 400:
        gpts = gpts[np.random.RandomState(1).choice(len(gpts), 400, replace=False)]
    if len(gpts):
        (gw,), (gww,) = pg.apply_H(Hi[None], gpts)
        gout = float(((gww <= 0) | (np.abs(gw[:, 0]) > 52.5 + a.world_margin) |
                      (np.abs(gw[:, 1]) > 34 + a.world_margin)).mean())
    else:
        gout = 0.0
    if len(ppts):
        (pw,), (pww,) = pg.apply_H(Hi[None], ppts)
        pout = float(((pww <= 0) | (np.abs(pw[:, 0]) > 54) | (np.abs(pw[:, 1]) > 36)).mean())
    else:
        pout = 0.0
    cost = prec + a.w_fout * fout + a.w_rec * (1 - rec) + a.w_gout * gout + a.w_pout * pout
    return dict(cost=float(cost), prec=prec, fout=fout, rec=rec, gout=gout, pout=pout, nvis=int(ins.sum()))


def refine(H0, ctx, ppts, a, radii=(10, 7, 5, 3)):
    """CCBV-initialised classical refinement (nearest line pixel + RANSAC), accepted only if cost drops."""
    best_H, best_s = H0, score(H0, ctx, ppts, a)
    if best_s is None:
        return H0, None, 0
    H, steps = H0, 0
    for r in radii:
        (uv,), (w,) = pg.apply_H(H[None], DENSE)
        u, v = uv[:, 0], uv[:, 1]
        vis = (w > 0) & (u >= 0) & (u < ctx["Ww"] - 1) & (v >= 0) & (v < ctx["Hh"] - 1)
        if vis.sum() < 20:
            break
        ui, vi = u[vis].astype(int), v[vis].astype(int)
        d = ctx["dt"][vi, ui]
        near = ctx["zero_xy"][ctx["lab"][vi, ui]]
        ok = (d < r) & (ctx["inner"][vi, ui] > 0)
        if ok.sum() < 15:
            break
        src, dst = DENSE[vis][ok], near[ok]
        Hn, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0, maxIters=2000, confidence=0.999)
        if Hn is None or inl.sum() < 15:
            break
        s = score(Hn, ctx, ppts, a)
        if s is None or s["cost"] >= best_s["cost"]:
            break
        H, best_H, best_s, steps = Hn, Hn, s, steps + 1
    return best_H, best_s, steps


def canonical(H):
    """same 180-degree canonicalisation as pure_geometry: the image centre looks at x >= 0."""
    a = G["a"]
    (cw,), _ = pg.apply_H(np.linalg.inv(H)[None], np.array([[G["Ww"] / 2, G["Hh"] * 0.6]]))
    if cw[0, 0] < 0:
        R = np.diag([-1.0, -1.0, 1.0])
        H = H @ R
        cw = -cw
    return H, float(cw[0, 0]), float(cw[0, 1])


def work(job):
    a = G["a"]
    key, path, Hc, players_key = job
    img = cv2.imread(str(pg.ROOT / path))
    G["Hh"], G["Ww"] = img.shape[:2]
    out = {}
    if Hc is None:
        return key, {m: [] for m in ("ccbv", "hybrid")}, None
    H0 = np.diag([G["Ww"] / CCBV_W, G["Hh"] / CCBV_H, 1.0]) @ Hc
    ppts = G["players"][players_key].get(key, np.zeros((0, 2)))
    ctx = frame_ctx(img, a)
    # CCBV: accepted unconditionally -> zero classical cost terms (h_cost / h_rec are constants)
    H, cx, cy = canonical(H0)
    out["ccbv"] = [dict(H=H, cost=0.0, prec=0.0, fout=0.0, rec=1.0, gout=0.0, pout=0.0, nvis=0, cx=cx, cy=cy)]
    # Hybrid: refined H (falls back to CCBV H when refinement does not lower the cost); like CCBV it is
    # accepted unconditionally, so CCBV and Hybrid cover exactly the same frames and differ only in H.
    Hr, s, steps = refine(H0, ctx, ppts, a)
    H, cx, cy = canonical(Hr)
    out["hybrid"] = [dict(H=H, cost=0.0, prec=0.0, fout=0.0, rec=1.0, gout=0.0, pout=0.0, nvis=0, cx=cx, cy=cy,
                          refined_cost=(s or {}).get("cost", np.nan), refine_steps=steps)]
    return key, out, steps


def init(a, players):
    G["a"], G["players"] = a, players


def load_players(csv):
    pl = pd.read_csv(csv, usecols=["event_id", "relative_time", "bottom_x", "bottom_y"])
    pl["event_id"] = pl.event_id.astype(str)
    pl = pl[pl.relative_time.isin(pg.REL_TIMES)]
    return {(e, float(t)): g[["bottom_x", "bottom_y"]].to_numpy(float)
            for (e, t), g in pl.groupby(["event_id", "relative_time"])}


def stage_build(workers):
    a = SimpleNamespace(**GEOM)
    man = pd.read_csv(pg.MANIFEST)
    man = man[man.relative_time.isin(pg.REL_TIMES)].copy()
    man["event_id"] = man.event_id.astype(str)
    hcols = [f"calib_h{i}" for i in range(9)]
    players = {k: load_players(v) for k, v in PLAYERS.items()}
    for pk in PLAYERS:
        jobs = []
        for r in man.itertuples():
            h = np.array([getattr(r, c) for c in hcols], float)
            Hc = h.reshape(3, 3) if np.isfinite(h).all() else None
            jobs.append(((r.event_id, float(r.relative_time)), r.frame_path, Hc, pk))
        with Pool(workers, initializer=init, initargs=(a, players)) as pool:
            res = pool.map(work, jobs, chunksize=4)
        cand = {k: (o, st) for k, o, st in res}
        steps = [st for _, _, st in res if st is not None]
        print(f"[{pk}] frames with CCBV H: {len(steps)}/{len(jobs)}; refinement accepted "
              f"(>=1 step): {np.mean(np.array(steps) > 0):.3f}", flush=True)
        for run, (calib, players_key, meta_tag) in RUNS.items():
            if players_key != pk:
                continue
            ref = {r["key"]: r for r in pickle.load(open(RESULTS / meta_tag / "candidates.pkl", "rb"))}
            R = []
            for key, (o, _) in cand.items():
                r0 = ref[key]
                R.append(dict(key=key, cands=o[calib], status="ok" if o[calib] else "no_ccbv",
                              field_frac=r0.get("field_frac", np.nan), line_px=r0.get("line_px", np.nan),
                              n_lines=r0.get("n_lines", np.nan), **{"class": r0["class"], "split": r0["split"]}))
            d = RESULTS / run
            d.mkdir(parents=True, exist_ok=True)
            pickle.dump(R, open(d / "candidates.pkl", "wb"))
            ok = np.mean([len(r["cands"]) > 0 for r in R])
            print(f"  saved {d/'candidates.pkl'}  frames with H: {ok:.3f}", flush=True)


# ---------------------------------------------------------------------------------------- eval
def stage_eval(n_splits, n_repeats, jobs):
    games = proto.game_map()
    out = {"protocol": dict(n_splits=n_splits, n_repeats=n_repeats), "results": []}
    preds = {}
    yte = None
    for run, (calib, pk, _) in RUNS.items():
        tables = {ci: proto.build(run, PLAYERS[pk], c) for ci, c in enumerate(proto.CLASSIFY_GRID)}
        ref = tables[0]
        trv = ref.split.isin(["train", "val"]).values
        te = (ref.split == "test").values
        y = ref.cls.values
        grp = np.array([games[e] for e in ref.event_id.values])
        splits = []
        for r in range(n_repeats):
            sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=r)
            splits += list(sgk.split(np.zeros(trv.sum()), y[trv], grp[trv]))
        for fset in ("pitch", "both"):
            options = []
            for ci, df in tables.items():
                assert (df.event_id.values == ref.event_id.values).all()
                for robust in (0, 1):
                    X = df[proto.cols_for(df, fset, robust)].to_numpy(float)
                    for C, g in pc.SVM_GRID:
                        options.append(((ci, robust, C, g), X))
            scores = Parallel(n_jobs=jobs)(delayed(proto.cv_score)(X[trv], y[trv], splits, k[2], k[3])
                                           for k, X in options)
            bi = int(np.argmax(scores))
            (ci, robust, C, g), X = options[bi]
            model = pc.make_model(C, g).fit(X[trv], y[trv])
            pred = model.predict(X[te])
            met = pc.metrics(y[te], pred, model.predict_proba(X[te]), list(model.classes_))
            lo, hi = proto.bootstrap_ci(y[te], pred)
            res = dict(method=NAMES[run], features=fset, n_options=len(options),
                       selected=dict(classify=proto.CLASSIFY_GRID[ci], robust=robust, C=C, gamma=g),
                       group_cv_f1=scores[bi], test={k: float(v) for k, v in met.items()},
                       test_f1_ci95=[lo, hi], test_events=int(te.sum()),
                       test_events_with_H=int((ref.n_frames_h.values[te] > 0).sum()),
                       frame_H_ratio_test=float(ref.n_frames_h.values[te].sum() / (4 * te.sum())))
            out["results"].append(res)
            preds[(NAMES[run], fset)] = pred
            yte = y[te]
            print(json.dumps(dict(method=NAMES[run], features=fset, cv=round(res["group_cv_f1"], 4),
                                  test=round(met["macro_f1"], 4), ci=[round(lo, 3), round(hi, 3)],
                                  ev_H=res["test_events_with_H"])), flush=True)
    # McNemar against the classical methods of protocol.py (same 75 test events, same order)
    pr = RESULTS / "protocol_results.json"
    comp = []
    if pr.exists():
        P = json.load(open(pr))
        for k, v in P["test_predictions"].items():
            m, f = k.split(" | ")
            if f in ("pitch", "both"):
                preds[(m, f)] = np.array(v)
        for (m1, f1), p1 in preds.items():
            for (m2, f2), p2 in preds.items():
                if f1 == f2 and m1 < m2:
                    p, n01, n10 = proto.mcnemar(yte, p1, p2)
                    comp.append(dict(a=m1, b=m2, features=f1, a_only_correct=n01, b_only_correct=n10, p_value=p))
    out["mcnemar"] = comp
    out["test_predictions"] = {f"{m} | {f}": list(map(str, v)) for (m, f), v in preds.items()}
    dst = RESULTS / "learned_calib_results.json"
    json.dump(out, open(dst, "w"), indent=2, default=str)
    print("saved", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "eval", "all"], default="all")
    ap.add_argument("--workers", type=int, default=int(os.getenv("PURE_WORKERS", 32)))
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=2)
    a = ap.parse_args()
    if a.stage in ("build", "all"):
        stage_build(a.workers)
    if a.stage in ("eval", "all"):
        stage_eval(a.n_splits, a.n_repeats, a.workers)
