"""
SIFT inter-frame homography propagation (Week-8 lecture: keypoints / SIFT / matching / alignment).

Idea (= panorama stitching steps applied between the 4 frames of one event, 0.5 s apart):
  Step 1  SIFT keypoints (DoG scale-space extrema) + 128-d SIFT descriptors on the pitch region
  Step 2  descriptor matching: L2 distance + Lowe ratio test
  Step 3  alignment: RANSAC image-to-image homography G_ij  (broadcast camera ~ pure pan/tilt/zoom
          -> two views are related by a homography)
  Then a pitch->image homography found in frame i is transferred to frame j:  H_j = G_ij @ H_i.
  Transferred candidates are re-scored on frame j with exactly the same score as pure_geometry.py
  and added to frame j's candidate list (temporal Viterbi then chooses).

Input : the homography candidates written by ablation/reported_methods/run_final.py (in $PURE_RESULTS).
Output: $PURE_RESULTS/sift/<tag>/candidates.pkl  (the original candidates are not modified).
No calib_* / CCBV.

Usage:  python ablation/sift/sift_propagation.py   (after ablation/reported_methods/run_final.py --step yolo / fully)
"""
import argparse
import json
import os
import pickle
import sys
import time
from argparse import Namespace
from itertools import permutations
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src/pure_classical"))
import pure_geometry as pg  # noqa: E402

cv2.setNumThreads(1)
ROOT = pg.ROOT                          # data root (frames are read relative to it)
SRC = pg.RESULTS                        # run_final.py outputs
OUT = SRC / "sift"
OUT.mkdir(parents=True, exist_ok=True)
REL = pg.REL_TIMES
YOLO = Path(os.getenv("YOLO_PLAYER_FILE", str(REPO / "data/player_bottom_centers_yolo.csv")))
CP = SRC / "classical_players_cp_nosplit.csv"
CFG = json.load(open(REPO / "configs/final_configs.json"))
# final configurations: geometry candidates tag -> player file
TAGS = {**{"final_yolo_" + t["geom_tag"]: YOLO for t in CFG["classical_calib_yolo"].values()},
        **{"final_fc_" + g: CP for g in CFG["fully_classical"]["geometries"]}}


# ------------------------------------------------------------------ Step 1-3: SIFT + RANSAC
def sift_features(img, a):
    _, filled, _, _ = pg.field_masks(img, a.fm)
    mask = cv2.dilate(filled, np.ones((7, 7), np.uint8))
    mask[: int(0.08 * img.shape[0])] = 0                 # broadcast overlays at the top
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    s = a.upscale
    g2 = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    m2 = cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    sift = cv2.SIFT_create(nfeatures=a.nfeatures, contrastThreshold=a.contrast)
    kp, des = sift.detectAndCompute(g2, m2)
    pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
    return pts, des


def match_homography(f1, f2, a):
    (p1, d1), (p2, d2) = f1, f2
    if d1 is None or d2 is None or len(p1) < 8 or len(p2) < 8:
        return None, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)          # L2 descriptor distance
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < a.ratio * n.distance]
    if len(good) < a.min_inliers:
        return None, len(good)
    src = p1[[m.queryIdx for m in good]]
    dst = p2[[m.trainIdx for m in good]]
    G, inl = cv2.findHomography(src, dst, cv2.RANSAC, a.ransac_px)
    if G is None:
        return None, 0
    n_in = int(inl.sum())
    A = G[:2, :2] / G[2, 2]
    det = np.linalg.det(A)
    if n_in < a.min_inliers or n_in / len(good) < a.min_inlier_ratio or not (0.5 < det < 2.0) \
            or np.abs(G[2, :2] / G[2, 2]).max() > 2e-3:
        return None, n_in
    return G / G[2, 2], n_in


def event_pairs(job):
    eid, paths, a = job
    feats = {}
    for t, p in paths.items():
        img = cv2.imread(str(ROOT / p))
        feats[t] = sift_features(img, a) if img is not None else (np.zeros((0, 2)), None)
    out = {}
    for ti, tj in permutations(sorted(feats), 2):
        if (tj, ti) in out:                       # reuse inverse of the reverse pair
            G, n = out[(tj, ti)]
            out[(ti, tj)] = ((np.linalg.inv(G) if G is not None else None), n)
            continue
        out[(ti, tj)] = match_homography(feats[ti], feats[tj], a)
    return eid, out, {t: len(f[0]) for t, f in feats.items()}


# ------------------------------------------------------------------ re-scoring (same as pure_geometry)
def frame_context(img, a, ppts):
    Hh, W = img.shape[:2]
    _, filled, inner, outer = pg.field_masks(img, a)
    lp = pg.line_pixels(img, inner, a)
    dt = cv2.distanceTransform((lp == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dtc = np.minimum(dt, a.tau).astype(np.float32)
    ys, xs = np.nonzero(lp)
    if len(xs) > 600:
        sel = np.random.RandomState(0).choice(len(xs), 600, replace=False)
        xs, ys = xs[sel], ys[sel]
    gy, gx = np.nonzero(inner[::4, ::4])
    gpts = np.c_[gx * 4, gy * 4].astype(float)
    if len(gpts) > 400:
        gpts = gpts[np.random.RandomState(1).choice(len(gpts), 400, replace=False)]
    return dict(W=W, H=Hh, inner=inner, outer=outer, dtc=dtc, xs=xs, ys=ys, gpts=gpts, ppts=ppts)


def score_H(H, c, a):
    W, Hh = c["W"], c["H"]
    q = H.astype(np.float32) @ pg.MODEL_PTS_H
    w = q[2]
    u = q[0] / np.where(np.abs(w) < 1e-9, 1e-9, w)
    v = q[1] / np.where(np.abs(w) < 1e-9, 1e-9, w)
    vis = (w > 0) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < Hh - 1)
    ui = np.clip(u, 0, W - 1).astype(np.int32)
    vi = np.clip(v, 0, Hh - 1).astype(np.int32)
    ins = vis & (c["inner"][vi, ui] > 0)
    outs = vis & (c["outer"][vi, ui] == 0)
    n_in = int(ins.sum())
    if n_in < a.min_vis:
        return None
    prec = float((c["dtc"][vi, ui] * ins).sum() / max(n_in, 1) / a.tau)
    fout = float(outs.sum() / max(vis.sum(), 1))
    Hi = np.linalg.inv(H)
    canvas = np.zeros((Hh, W), np.uint8)
    for poly in pg.MODEL_POLYS:
        pp, ww = pg.apply_H(H[None], poly)
        m = ww[0] > 0
        if m.sum() >= 2:
            cv2.polylines(canvas, [np.round(np.clip(pp[0][m], -1e4, 1e4)).astype(np.int32)], False, 255,
                          a.recall_thick)
    rec = float((canvas[c["ys"], c["xs"]] > 0).mean()) if len(c["xs"]) else 0.0
    gw, gww = pg.apply_H(Hi[None], c["gpts"])
    g_out = float(((gww[0] <= 0) | (np.abs(gw[0][:, 0]) > 52.5 + a.world_margin) |
                   (np.abs(gw[0][:, 1]) > 34 + a.world_margin)).mean()) if len(c["gpts"]) else 0.0
    if len(c["ppts"]):
        pw, pww = pg.apply_H(Hi[None], c["ppts"])
        p_out = float(((pww[0] <= 0) | (np.abs(pw[0][:, 0]) > 54) | (np.abs(pw[0][:, 1]) > 36)).mean())
    else:
        p_out = 0.0
    cost = prec + a.w_fout * fout + a.w_rec * (1 - rec) + a.w_gout * g_out + a.w_pout * p_out
    cw, _ = pg.apply_H(Hi[None], np.array([[W / 2, Hh * 0.6]]))
    if cw[0, 0, 0] < 0:                       # same 180-degree canonicalisation as pure_geometry
        R = np.diag([-1.0, -1.0, 1.0])
        H, cw = H @ R, -cw
    return dict(H=H, cost=float(cost), prec=prec, fout=fout, rec=rec, gout=g_out, pout=p_out,
                nvis=n_in, cx=float(cw[0, 0, 0]), cy=float(cw[0, 0, 1]), sift_prop=True)


def nms(cands, keep):
    out = []
    for c in sorted(cands, key=lambda d: d["cost"]):
        ld = np.log(abs(np.linalg.det(c["H"][:2, :2])) + 1e-12)
        if any(np.hypot(c["cx"] - k["cx"], c["cy"] - k["cy"]) < 1.0 and
               abs(ld - np.log(abs(np.linalg.det(k["H"][:2, :2])) + 1e-12)) < 0.1 for k in out):
            continue
        out.append(c)
        if len(out) >= keep:
            break
    return out


G_ = {}


def init(a, pairs, players, paths):
    G_.update(a=a, pairs=pairs, players=players, paths=paths)


def propagate_event(item):
    eid, frames = item                      # frames: {t: result dict}
    a, pairs = G_["a"], G_["pairs"].get(eid, {})
    new = {}
    stats = dict(added=0, rescued=0)
    for tj, rj in frames.items():
        prop = []
        for ti, ri in frames.items():
            if ti == tj or not ri["cands"]:
                continue
            Gm, _ = pairs.get((ti, tj), (None, 0))
            if Gm is None:
                continue
            for c in sorted(ri["cands"], key=lambda d: d["cost"])[: a.prop_top]:
                prop.append(Gm @ c["H"])
        rj = dict(rj)
        if prop:
            img = cv2.imread(str(ROOT / G_["paths"][(eid, tj)]))
            ctx = frame_context(img, a, G_["players"].get((eid, tj), np.zeros((0, 2))))
            scored = [s for s in (score_H(H, ctx, a) for H in prop) if s is not None]
            if scored:
                had = bool(rj["cands"])
                rj["cands"] = nms(list(rj["cands"]) + scored, a.keep + a.prop_top)
                stats["added"] += len(scored)
                if not had:
                    stats["rescued"] += 1
                    rj["status"] = "ok_sift"
        new[tj] = rj
    return eid, new, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.75)
    ap.add_argument("--ransac-px", type=float, default=3.0)
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--min-inlier-ratio", type=float, default=0.3)
    ap.add_argument("--nfeatures", type=int, default=2000)
    ap.add_argument("--contrast", type=float, default=0.02)
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--prop-top", type=int, default=3)
    ap.add_argument("--workers", type=int, default=100)
    a = ap.parse_args()
    t0 = time.time()
    man = pd.read_csv(pg.MANIFEST, usecols=["event_id", "relative_time", "frame_path"])
    man["event_id"] = man.event_id.astype(str)
    paths = {(r.event_id, float(r.relative_time)): r.frame_path for r in man.itertuples()}

    # ---- Step 1-3 once for all events (independent of the geometry config)
    pair_file = OUT / "sift_pairs.pkl"
    if pair_file.exists():
        pairs = pickle.load(open(pair_file, "rb"))
    else:
        a.fm = Namespace(h_lo=28, h_hi=95, s_lo=40, v_lo=35, min_field_frac=0.03, erode=3)
        jobs = [(e, {t: p for (ee, t), p in paths.items() if ee == e}, a) for e in man.event_id.unique()]
        with Pool(a.workers) as pool:
            res = pool.map(event_pairs, jobs, chunksize=2)
        pairs = {e: d for e, d, _ in res}
        nkp = [n for _, _, k in res for n in k.values()]
        pickle.dump(pairs, open(pair_file, "wb"))
        ok = [G is not None for d in pairs.values() for G, _ in d.values()]
        adj = [d[(t1, t2)][0] is not None for d in pairs.values() for t1, t2 in zip(REL[:-1], REL[1:]) if (t1, t2) in d]
        st = dict(median_keypoints=float(np.median(nkp)), pair_success_all=float(np.mean(ok)),
                  pair_success_adjacent=float(np.mean(adj)),
                  median_inliers=float(np.median([n for d in pairs.values() for G, n in d.values() if G is not None])))
        json.dump(st, open(OUT / "sift_pair_stats.json", "w"), indent=2)
        print("SIFT pairs:", st, f"{time.time() - t0:.0f}s", flush=True)

    # ---- propagation for each final geometry config
    for tag, pfile in TAGS.items():
        cfg = json.load(open(SRC / tag / "geometry_config.json"))
        ga = Namespace(**cfg)
        ga.prop_top = a.prop_top
        pl = pd.read_csv(pfile, usecols=["event_id", "relative_time", "bottom_x", "bottom_y"])
        pl["event_id"] = pl.event_id.astype(str)
        players = {(e, float(t)): g[["bottom_x", "bottom_y"]].to_numpy(float)
                   for (e, t), g in pl.groupby(["event_id", "relative_time"])}
        R = pickle.load(open(SRC / tag / "candidates.pkl", "rb"))
        by_ev = {}
        for r in R:
            by_ev.setdefault(r["key"][0], {})[r["key"][1]] = r
        with Pool(a.workers, initializer=init, initargs=(ga, pairs, players, paths)) as pool:
            res = pool.map(propagate_event, list(by_ev.items()), chunksize=2)
        newR = [r for _, d, _ in res for r in d.values()]
        (OUT / tag).mkdir(exist_ok=True)
        pickle.dump(newR, open(OUT / tag / "candidates.pkl", "wb"))
        json.dump(cfg, open(OUT / tag / "geometry_config.json", "w"), indent=2)
        before = np.mean([bool(r["cands"]) for r in R])
        after = np.mean([bool(r["cands"]) for r in newR])
        print(f"[{tag}] frames with H: {before:.3f} -> {after:.3f}  "
              f"(rescued frames {sum(s['rescued'] for _, _, s in res)}, added cands {sum(s['added'] for _, _, s in res)})"
              f"  {time.time() - t0:.0f}s", flush=True)
    print("DONE geometry")


if __name__ == "__main__":
    main()
