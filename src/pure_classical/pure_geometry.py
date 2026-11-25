"""
Pure Classical Homography Estimation (v2)

NO learned calibration is used: calib_h*, calib_confidence and CCBV are never read.

Per frame:
  Gaussian blur -> filled field mask (boundary edges suppressed)
  -> white-line enhancement (top-hat) [-> Canny]
  -> HoughLinesP -> collinear segment merging
  -> 2+2 line pairs  <->  soccer model lines  (batched 4-point DLT, ~10^5 H / frame)
  -> geometric constraints (handedness, finite model segments, in-front-of-camera)
  -> scoring: precision (projected model -> line DT), recall (detected line pixels explained),
              field-mask consistency, green->world consistency, players-in-pitch
  -> top-K candidates (with all score components) saved for temporal selection.

Usage (from the repository root, with PROJECT_ROOT / PURE_RESULTS set):
  python src/pure_classical/pure_geometry.py --tag v2_default
  python src/pure_classical/pure_geometry.py --tag t15 --tophat-thr 15 --hough-thr 20
"""
import argparse
import json
import os
import pickle
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)

# ---- paths (override with environment variables; see README.md)
ROOT = Path(os.getenv("PROJECT_ROOT", "/workspace"))
_default_manifest = ROOT / "outputs/frame_balanced.csv"          # Colab package layout
if not _default_manifest.exists():
    _default_manifest = ROOT / "outputs/frame_manifest_balanced_visible_2sec_2fps.csv"  # server layout
MANIFEST = Path(os.getenv("PURE_MANIFEST", str(_default_manifest)))
RESULTS = Path(os.getenv("PURE_RESULTS", str(ROOT / "results/pure_v2")))
# player foot points: PURE_PLAYER_FILE > YOLO_PLAYER_FILE > package YOLO CSV > repo data/ YOLO CSV
_pf = [os.getenv("PURE_PLAYER_FILE"), os.getenv("YOLO_PLAYER_FILE"),
       str(ROOT / "outputs/player_bottom_centers_yolo.csv"),
       str(Path(__file__).resolve().parents[2] / "data/player_bottom_centers_yolo.csv"),
       str(ROOT / "results/pitchspace_player_all/player_bottom_centers.csv")]
PLAYER_FILE = Path(next(f for f in _pf if f and Path(f).exists()) if any(f and Path(f).exists() for f in _pf) else _pf[-1])
REL_TIMES = [-2.0, -1.5, -1.0, -0.5]

# ------------------------------------------------------------------
# Soccer pitch model (metres, centre origin, 105 x 68)
# ------------------------------------------------------------------
XL = np.array([-52.5, -47.0, -36.0, 0.0, 36.0, 47.0, 52.5])  # lines x = const
YL = np.array([-34.0, -20.16, -9.16, 9.16, 20.16, 34.0])     # lines y = const
# extent of each x=const line along y  (|y| <= ext)
X_EXT = {52.5: 34.0, 47.0: 9.16, 36.0: 20.16, 0.0: 34.0}
# extent of each y=const line along x  (|x| in [lo, hi])
Y_EXT = {34.0: (0.0, 52.5), 20.16: (36.0, 52.5), 9.16: (47.0, 52.5)}


def model_segments():
    s = []
    for sx in (-1, 1):
        s.append(((sx * 52.5, -34), (sx * 52.5, 34)))                 # goal line
        s.append(((sx * 36.0, -20.16), (sx * 36.0, 20.16)))           # penalty front
        s.append(((sx * 36.0, -20.16), (sx * 52.5, -20.16)))
        s.append(((sx * 36.0, 20.16), (sx * 52.5, 20.16)))
        s.append(((sx * 47.0, -9.16), (sx * 47.0, 9.16)))             # goal area
        s.append(((sx * 47.0, -9.16), (sx * 52.5, -9.16)))
        s.append(((sx * 47.0, 9.16), (sx * 52.5, 9.16)))
    s.append(((-52.5, -34), (52.5, -34)))                              # touchlines
    s.append(((-52.5, 34), (52.5, 34)))
    s.append(((0, -34), (0, 34)))                                      # halfway
    return s


def model_polylines(step=1.0):
    """List of (P,2) polylines incl. centre circle and penalty arcs."""
    polys = []
    for a, b in model_segments():
        a, b = np.array(a, float), np.array(b, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        t = np.linspace(0, 1, n)[:, None]
        polys.append(a * (1 - t) + b * t)
    r = 9.15
    n = int(2 * np.pi * r / step)
    t = np.linspace(0, 2 * np.pi, n)
    polys.append(np.c_[r * np.cos(t), r * np.sin(t)])
    # penalty arcs: the part of circle (spot at 41.5) outside the box (x < 36)
    ang = np.arccos((41.5 - 36.0) / r)
    t = np.linspace(np.pi - ang, np.pi + ang, 20)
    arc = np.c_[41.5 + r * np.cos(t), r * np.sin(t)]
    polys.append(arc)
    polys.append(arc * np.array([-1, 1]))
    return polys


MODEL_POLYS = model_polylines(1.0)
MODEL_PTS = np.vstack(model_polylines(1.5)).astype(np.float32)          # for stage 1
MODEL_PTS_H = np.c_[MODEL_PTS, np.ones(len(MODEL_PTS), np.float32)].T   # (3,P)

# model line correspondences: (kind, value) kind 0 -> x=v, kind 1 -> y=v
X_PAIRS = [(a, b) for a in XL for b in XL if a != b]   # ordered, 42
Y_PAIRS = [(a, b) for a in YL for b in YL if a != b]   # ordered, 30


def build_model_combos():
    """For a quad formed by image lines (a1,a2) x (b1,b2) with corners
    c11=a1^b1, c12=a1^b2, c21=a2^b1, c22=a2^b2, return world corners (M,4,2)
    and meta (M, 5): [a_is_x, a1v, a2v, b1v, b2v]."""
    W, meta = [], []
    for (xa1, xa2) in X_PAIRS:            # a-lines are x=const, b-lines y=const
        for (yb1, yb2) in Y_PAIRS:
            W.append([(xa1, yb1), (xa1, yb2), (xa2, yb1), (xa2, yb2)])
            meta.append([1, xa1, xa2, yb1, yb2])
    for (ya1, ya2) in Y_PAIRS:            # a-lines are y=const, b-lines x=const
        for (xb1, xb2) in X_PAIRS:
            W.append([(xb1, ya1), (xb2, ya1), (xb1, ya2), (xb2, ya2)])
            meta.append([0, ya1, ya2, xb1, xb2])
    return np.array(W, np.float64), np.array(meta, np.float64)


WORLD_COMBOS, COMBO_META = build_model_combos()   # (2520,4,2)


# ------------------------------------------------------------------
# Image processing
# ------------------------------------------------------------------
def field_masks(img, a):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.inRange(hsv, np.array([a.h_lo, a.s_lo, a.v_lo]), np.array([a.h_hi, 255, 255]))
    g = cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(g)
    H, W = g.shape
    filled = np.zeros_like(g)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > a.min_field_frac * H * W:
            comp = (lab == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(filled, cnts, -1, 255, -1)   # fills lines / players inside
    k = np.ones((2 * a.erode + 1, 2 * a.erode + 1), np.uint8)
    inner = cv2.erode(filled, k)
    outer = cv2.dilate(filled, k)
    return g, filled, inner, outer


def line_pixels(img, inner, a):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if a.gauss_k > 1:
        gray = cv2.GaussianBlur(gray, (a.gauss_k, a.gauss_k), 0)
    if a.line_mode == "canny":
        e = cv2.Canny(gray, a.canny_low, a.canny_high)
        e[inner == 0] = 0          # suppress field-boundary / stadium edges
        return e
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (a.tophat_k, a.tophat_k))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    if a.line_mode == "tophat_canny":
        e = cv2.Canny(th, a.canny_low, a.canny_high)
    else:
        e = (th > a.tophat_thr).astype(np.uint8) * 255
    e[inner == 0] = 0
    # remove compact bright blobs (shirts, ball): keep elongated components
    n, lab, st, _ = cv2.connectedComponentsWithStats(e)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        w, h, ar = st[i, 2], st[i, 3], st[i, 4]
        ext = max(w, h)
        if ext >= a.min_comp_extent and ar / float(w * h) < 0.6 or ext >= 3 * a.min_comp_extent:
            keep[i] = True
    return (keep[lab] * 255).astype(np.uint8)


def seg_line(x1, y1, x2, y2):
    l = np.array([y1 - y2, x2 - x1, x1 * y2 - x2 * y1], float)
    return l / (np.hypot(l[0], l[1]) + 1e-12)


def merge_segments(segs, W, H, ang_tol=np.deg2rad(3.0), rho_tol=4.0):
    """Greedy collinear merging. Returns list of dict(line, p1, p2, length)."""
    if len(segs) == 0:
        return []
    segs = sorted(segs, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    cx, cy = W / 2, H / 2
    clusters = []
    for s in segs:
        x1, y1, x2, y2 = s
        th = np.arctan2(y2 - y1, x2 - x1) % np.pi
        nrm = np.array([-np.sin(th), np.cos(th)])
        mid = np.array([(x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy])
        rho = nrm @ mid
        for c in clusters:
            dth = abs(th - c["th"])
            dth = min(dth, np.pi - dth)
            if dth < ang_tol:
                # distance of this segment's endpoints to the cluster line
                cn = c["nrm"]
                d1 = abs(cn @ np.array([x1 - cx, y1 - cy]) - c["rho"])
                d2 = abs(cn @ np.array([x2 - cx, y2 - cy]) - c["rho"])
                if max(d1, d2) < rho_tol:
                    c["pts"] += [(x1, y1), (x2, y2)]
                    c["len"] += np.hypot(x2 - x1, y2 - y1)
                    break
        else:
            clusters.append(dict(th=th, nrm=nrm, rho=rho, pts=[(x1, y1), (x2, y2)],
                                 len=np.hypot(x2 - x1, y2 - y1)))
    out = []
    for c in clusters:
        P = np.array(c["pts"], np.float32)
        vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        d = np.array([vx, vy])
        t = (P - [x0, y0]) @ d
        p1 = np.array([x0, y0]) + d * t.min()
        p2 = np.array([x0, y0]) + d * t.max()
        out.append(dict(line=seg_line(*p1, *p2), p1=p1, p2=p2,
                        length=float(c["len"]), span=float(t.max() - t.min())))
    out.sort(key=lambda s: -s["length"])
    return out


def intersect(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return p[:2] / p[2]


# ------------------------------------------------------------------
# Batched homography
# ------------------------------------------------------------------
def batched_dlt(src, dst):
    """src,dst (N,4,2) -> H (N,3,3) mapping src->dst; invalid rows -> nan."""
    N = src.shape[0]
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    A = np.zeros((N, 8, 8))
    b = np.zeros((N, 8))
    z = np.zeros_like(x)
    o = np.ones_like(x)
    A[:, 0::2] = np.stack([x, y, o, z, z, z, -u * x, -u * y], -1)
    A[:, 1::2] = np.stack([z, z, z, x, y, o, -v * x, -v * y], -1)
    b[:, 0::2] = u
    b[:, 1::2] = v
    det = np.linalg.det(A)
    ok = np.abs(det) > 1e-9
    Hs = np.full((N, 3, 3), np.nan)
    if ok.any():
        h = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
        Hs[ok] = np.concatenate([h, np.ones((ok.sum(), 1))], 1).reshape(-1, 3, 3)
    return Hs


def apply_H(Hs, pts):
    """Hs (N,3,3), pts (P,2) -> (N,P,2), w (N,P)"""
    P = np.c_[pts, np.ones(len(pts))]
    q = np.einsum("nij,pj->npi", Hs, P)
    w = q[..., 2]
    return q[..., :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[..., None], w


# ------------------------------------------------------------------
# Centre-circle ellipse hypotheses (projective geometry, no learning)
#   circle (r=9.15) + its diameter (halfway line x=0):
#   line ^ ellipse          -> (0, +-9.15)
#   pole of line  (C^-1 L)  -> x-direction vanishing point v_x
#   centre image c on L (1-DOF, sampled); line(c, v_x) ^ ellipse -> (+-9.15, 0)
# ------------------------------------------------------------------
R_CIRCLE = 9.15


def conic_from_ellipse(e):
    (cx, cy), (w, h), ang = e
    a_, b_ = w / 2.0, h / 2.0
    t = np.deg2rad(ang)
    c, s = np.cos(t), np.sin(t)
    T = np.array([[c, s, -(c * cx + s * cy)], [-s, c, (s * cx - c * cy)], [0, 0, 1.0]])
    return T.T @ np.diag([1 / a_ ** 2, 1 / b_ ** 2, -1.0]) @ T


def line_conic(l, C):
    n = np.hypot(l[0], l[1])
    if n < 1e-12:
        return None
    a_, b_, c_ = l / n
    p0 = np.array([-a_ * c_, -b_ * c_, 1.0])
    d = np.array([-b_, a_, 0.0])
    A = d @ C @ d
    B = 2 * p0 @ C @ d
    Cc = p0 @ C @ p0
    disc = B * B - 4 * A * Cc
    if abs(A) < 1e-15 or disc <= 0:
        return None
    r = np.sqrt(disc)
    return (p0 + (-B - r) / (2 * A) * d)[:2], (p0 + (-B + r) / (2 * A) * d)[:2]


def detect_ellipses(lp, lines, dt, inner, a, W, H):
    m = lp.copy()
    for l in lines:
        if l["span"] >= a.ell_line_span:
            cv2.line(m, tuple(int(v) for v in np.round(l["p1"])), tuple(int(v) for v in np.round(l["p2"])), 0, 5)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    comps = [i for i in range(1, n) if st[i, 4] >= a.ell_min_pts and max(st[i, 2], st[i, 3]) >= 12]
    comps = sorted(comps, key=lambda i: -st[i, 4])[:6]
    sets = [[i] for i in comps] + [[i, j] for i, j in combinations(comps, 2)]
    found = []
    canvas = np.zeros((H, W), np.uint8)
    for sset in sets:
        P = np.column_stack(np.nonzero(np.isin(lab, sset)))[:, ::-1].astype(np.float32)
        if len(P) < 20:
            continue
        try:
            e = cv2.fitEllipse(P)
        except cv2.error:
            continue
        (cx, cy), (ew, eh), ang = e
        maj, mnr = max(ew, eh), min(ew, eh)
        if not np.isfinite([cx, cy, ew, eh]).all():
            continue
        if not (0.15 * W <= maj <= 2.5 * W) or mnr < 6 or mnr / maj > 0.85:
            continue
        if not (0 <= cy < H and 0 <= cx < W) or inner[int(cy), int(cx)] == 0:
            continue
        # broadcast view: centre circle appears as a horizontally elongated ellipse
        maj_ang = ang if ew >= eh else ang + 90.0
        maj_ang = (maj_ang + 90.0) % 180.0 - 90.0
        if abs(maj_ang) > a.ell_max_tilt:
            continue
        # residual of the fitted pixels to the ellipse curve
        canvas[:] = 0
        try:
            cv2.ellipse(canvas, e, 255, 1)
        except cv2.error:
            continue
        de = cv2.distanceTransform((canvas == 0).astype(np.uint8), cv2.DIST_L2, 3)
        resid = float(de[P[:, 1].astype(int), P[:, 0].astype(int)].mean())
        # support: fraction of in-image curve samples that lie on line pixels
        cy_, cx_ = np.nonzero(canvas)
        if len(cx_) < 30:
            continue
        sup = float((dt[cy_, cx_] <= 2).mean())
        if (inner[cy_, cx_] > 0).mean() < 0.7:
            continue
        if resid > a.ell_max_resid or sup < a.ell_min_support:
            continue
        found.append(dict(e=e, C=conic_from_ellipse(e), score=sup * len(cx_), sup=sup, resid=resid,
                          maj_dir=np.array([np.cos(np.deg2rad(maj_ang)), np.sin(np.deg2rad(maj_ang))])))
    found.sort(key=lambda d: -d["score"])
    kept = []
    for f in found:
        if all(np.hypot(f["e"][0][0] - k["e"][0][0], f["e"][0][1] - k["e"][0][1]) > 10 for k in kept):
            kept.append(f)
        if len(kept) >= 2:
            break
    return kept


W_ELL = np.array([[(0, R_CIRCLE), (0, -R_CIRCLE), (R_CIRCLE, 0), (-R_CIRCLE, 0)],
                  [(0, -R_CIRCLE), (0, R_CIRCLE), (R_CIRCLE, 0), (-R_CIRCLE, 0)],
                  [(0, R_CIRCLE), (0, -R_CIRCLE), (-R_CIRCLE, 0), (R_CIRCLE, 0)],
                  [(0, -R_CIRCLE), (0, R_CIRCLE), (-R_CIRCLE, 0), (R_CIRCLE, 0)]], float)


def ellipse_hypotheses(ells, lines, a):
    src, dst = [], []
    for el in ells:
        C = el["C"]
        mnr = min(el["e"][1])
        maj = max(el["e"][1])
        ctr = np.array(el["e"][0])
        for l in lines:
            L = l["line"]
            if l["span"] < a.ell_line_span:
                continue
            # halfway line: passes near the ellipse centre, roughly perpendicular to the major axis
            if abs(L[:2] @ ctr + L[2]) > 0.2 * maj:
                continue
            ldir = np.array([L[1], -L[0]])
            if abs(ldir @ el["maj_dir"]) > np.cos(np.deg2rad(45)):
                continue
            inter = line_conic(L, C)
            if inter is None:
                continue
            P1, P2 = inter
            if np.linalg.norm(P1 - P2) < 0.5 * mnr:
                continue
            try:
                vx = np.linalg.solve(C, L)
            except np.linalg.LinAlgError:
                continue
            for t in np.linspace(0.15, 0.85, a.ell_samples):
                c = np.r_[P1 * (1 - t) + P2 * t, 1.0]
                q = line_conic(np.cross(c, vx), C)
                if q is None:
                    continue
                img = np.array([P1, P2, q[0], q[1]])
                for Wd in W_ELL:
                    src.append(Wd)
                    dst.append(img)
    if not src:
        return np.zeros((0, 3, 3))
    return batched_dlt(np.array(src), np.array(dst))


def orient_filter(Hs, cen):
    """sign-normalise (w>0 at cen) and keep only non-reflecting (camera-above-ground) H."""
    ok = np.isfinite(Hs).all((1, 2))
    Hs, cen = Hs[ok], cen[ok]
    if len(Hs) == 0:
        return Hs, ok
    P0 = np.c_[cen, np.ones(len(cen))]
    w = np.einsum("nij,nj->ni", Hs, P0)[:, 2]
    Hs = Hs * np.sign(w)[:, None, None]

    def proj(P):
        q = np.einsum("nij,nj->ni", Hs, P)
        return q[:, :2] / q[:, 2:3], q[:, 2]
    p0, w0 = proj(P0)
    px, _ = proj(P0 + [0.5, 0, 0])
    py, _ = proj(P0 + [0, 0.5, 0])
    dx, dy = px - p0, py - p0
    good = ((dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]) > 0) & (w0 > 0)
    idx = np.nonzero(ok)[0]
    ok2 = np.zeros(len(ok), bool)
    ok2[idx[good]] = True
    return Hs[good], ok2


# ------------------------------------------------------------------
# Per-frame estimation
# ------------------------------------------------------------------
G = {}  # globals for workers


def process_frame(job):
    a = G["args"]
    key, path = job
    t0 = time.time()
    res = dict(key=key, status="failed", n_seg=0, n_lines=0, n_quads=0, n_hyp=0,
               n_valid=0, cands=[])
    img = cv2.imread(str(ROOT / path))
    if img is None:
        res["status"] = "missing_image"
        return res
    Himg, Wimg = img.shape[:2]
    green, filled, inner, outer = field_masks(img, a)
    res["field_frac"] = float((filled > 0).mean())
    lp = line_pixels(img, inner, a)
    res["line_px"] = int((lp > 0).sum())
    raw = cv2.HoughLinesP(lp, 1, np.pi / 180, a.hough_thr,
                          minLineLength=a.min_len, maxLineGap=a.max_gap)
    raw = [] if raw is None else raw.reshape(-1, 4).astype(float).tolist()
    res["n_seg"] = len(raw)
    lines = merge_segments(raw, Wimg, Himg)
    lines = [l for l in lines if l["span"] >= a.min_span][: a.top_lines]
    res["n_lines"] = len(lines)
    res["lines"] = [(l["p1"].tolist(), l["p2"].tolist(), l["length"]) for l in lines]
    if len(lines) < (2 if a.ellipse else 4):
        res["status"] = "few_lines"
        return res

    # ---- line pairs that may be parallel in the world (no intersection inside image)
    mx, my = a.vp_margin * Wimg, a.vp_margin * Himg

    def inside(p):
        return p is not None and (-mx <= p[0] <= Wimg + mx) and (-my <= p[1] <= Himg + my)

    par = []
    for i, j in combinations(range(len(lines)), 2):
        p = intersect(lines[i]["line"], lines[j]["line"])
        if not inside(p):
            par.append((i, j))
    # ---- quads: pairs of "parallel" pairs; cross lines must intersect at a sane angle
    quads, qlines = [], []
    for (i, j), (k, l) in combinations(par, 2):
        if len({i, j, k, l}) < 4:
            continue
        L = [lines[t]["line"] for t in (i, j, k, l)]
        ang_ok = True
        for p in (0, 1):
            for q in (2, 3):
                c = abs(L[p][0] * L[q][0] + L[p][1] * L[q][1])
                if c > np.cos(np.deg2rad(a.min_cross_deg)):
                    ang_ok = False
        if not ang_ok:
            continue
        C = [intersect(L[0], L[2]), intersect(L[0], L[3]), intersect(L[1], L[2]), intersect(L[1], L[3])]
        if any(c is None for c in C):
            continue
        C = np.array(C)
        if (np.abs(C[:, 0] - Wimg / 2) > a.quad_margin * Wimg).any() or \
           (np.abs(C[:, 1] - Himg / 2) > a.quad_margin * Himg).any():
            continue
        quads.append(C)
        qlines.append((i, j, k, l))
    res["n_quads"] = len(quads)

    # ---- distance transform of line pixels
    dt = cv2.distanceTransform((lp == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dtc = np.minimum(dt, a.tau).astype(np.float32)

    H_ell = np.zeros((0, 3, 3))
    res["n_ell"] = 0
    if a.ellipse:
        ells = detect_ellipses(lp, lines, dt, inner, a, Wimg, Himg)
        res["n_ell"] = len(ells)
        res["ellipses"] = [e["e"] for e in ells]
        if ells:
            He = ellipse_hypotheses(ells, lines, a)
            if len(He):
                H_ell, _ = orient_filter(He, np.zeros((len(He), 2)))
    res["n_ell_hyp"] = int(len(H_ell))
    if not quads and len(H_ell) == 0:
        res["status"] = "no_quad"
        return res

    M = len(WORLD_COMBOS)
    seg_pts = np.array([[l["p1"], l["p2"]] for l in lines])  # (L,2,2)
    allH, allMeta = [], []
    for qi, C in enumerate(quads):
        src = WORLD_COMBOS
        dst = np.repeat(C[None], M, 0)
        Hs = batched_dlt(src, dst)
        ok = np.isfinite(Hs).all((1, 2))
        if not ok.any():
            continue
        Hs, meta = Hs[ok], COMBO_META[ok]
        # sign normalisation: w > 0 at world corners
        cen = src[ok].mean(1)
        w = np.einsum("nij,nj->ni", Hs, np.c_[cen, np.ones(len(cen))])[:, 2]
        Hs = Hs * np.sign(w)[:, None, None]
        # handedness: camera above ground -> no reflection (det of local Jacobian > 0)
        e = 0.5
        P0 = np.c_[cen, np.ones(len(cen))]
        def proj(P):
            q = np.einsum("nij,nj->ni", Hs, P)
            return q[:, :2] / q[:, 2:3], q[:, 2]
        p0, w0 = proj(P0)
        px, _ = proj(P0 + [e, 0, 0])
        py, _ = proj(P0 + [0, e, 0])
        dx, dy = px - p0, py - p0
        cross = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
        ok = (cross > 0) & (w0 > 0)
        if not ok.any():
            continue
        Hs, meta = Hs[ok], meta[ok]
        # finite model segments: detected segments must fall on the real extent of the model line
        try:
            Hi = np.linalg.inv(Hs)
        except np.linalg.LinAlgError:
            continue
        i, j, k, l = qlines[qi]
        good = np.ones(len(Hs), bool)
        for li, (sidx, col) in enumerate([(i, 1), (j, 2), (k, 3), (l, 4)]):
            ep = seg_pts[sidx]                              # (2,2)
            wp, ww = apply_H(Hi, ep)                        # (n,2,2)
            good &= (ww > 0).all(1)
            is_a = li < 2
            line_is_x = (meta[:, 0] == 1) if is_a else (meta[:, 0] == 0)
            val = meta[:, col]
            # along-line coordinate of endpoints
            along = np.where(line_is_x[:, None], wp[..., 1], wp[..., 0])
            av = np.abs(val)
            # x=const lines: |y| <= ext ; y=const lines: |x| in [lo,hi]
            ext = np.select([av == 52.5, av == 47.0, av == 36.0, av == 0.0], [34.0, 9.16, 20.16, 34.0], 34.0)
            lo = np.select([av == 34.0, av == 20.16, av == 9.16], [-52.5, 36.0, 47.0], 0)
            hi = np.full_like(av, 52.5)
            tol = a.extent_tol
            okx = (np.abs(along) <= ext[:, None] + tol).all(1)
            sgn = np.sign(along.mean(1))[:, None]
            aa = np.abs(along)
            oky = ((aa >= lo[:, None] - tol) & (aa <= hi[:, None] + tol)).all(1) & \
                  ((np.sign(along) == sgn) | (lo[:, None] <= 0)).all(1)
            good &= np.where(line_is_x, okx, oky)
        if not good.any():
            continue
        allH.append(Hs[good])
        allMeta.append(np.c_[meta[good], np.full(good.sum(), qi)])
    res["n_hyp"] = len(quads) * M + len(H_ell)
    if len(H_ell):
        allH.append(H_ell)
    if not allH:
        res["status"] = "no_valid_hyp"
        return res
    Hs = np.concatenate(allH)
    res["n_valid"] = len(Hs)

    # ---- stage 1: precision + field-mask consistency on model samples
    cost1 = np.full(len(Hs), np.inf)
    prec = np.full(len(Hs), np.nan)
    fout = np.full(len(Hs), np.nan)
    nvis = np.zeros(len(Hs))
    CH = 4000
    for s in range(0, len(Hs), CH):
        q = np.einsum("nij,jp->nip", Hs[s:s + CH].astype(np.float32), MODEL_PTS_H)
        w = q[:, 2]
        u = q[:, 0] / np.where(np.abs(w) < 1e-9, 1e-9, w)
        v = q[:, 1] / np.where(np.abs(w) < 1e-9, 1e-9, w)
        vis = (w > 0) & (u >= 0) & (u < Wimg - 1) & (v >= 0) & (v < Himg - 1)
        ui = np.clip(u, 0, Wimg - 1).astype(np.int32)
        vi = np.clip(v, 0, Himg - 1).astype(np.int32)
        ins = vis & (inner[vi, ui] > 0)
        outs = vis & (outer[vi, ui] == 0)
        d = dtc[vi, ui]
        n_in = ins.sum(1)
        n_vis = vis.sum(1)
        pr = (d * ins).sum(1) / np.maximum(n_in, 1) / a.tau
        fo = outs.sum(1) / np.maximum(n_vis, 1)
        c = pr + a.w_fout * fo
        c[n_in < a.min_vis] = np.inf
        cost1[s:s + CH] = c
        prec[s:s + CH] = pr
        fout[s:s + CH] = fo
        nvis[s:s + CH] = n_in
    order = np.argsort(cost1)[: a.stage2]
    order = order[np.isfinite(cost1[order])]
    if len(order) == 0:
        res["status"] = "no_visible_hyp"
        return res

    # ---- stage 2: recall / green->world / players
    ys, xs = np.nonzero(lp)
    if len(xs) > 600:
        sel = np.random.RandomState(0).choice(len(xs), 600, replace=False)
        xs, ys = xs[sel], ys[sel]
    gy, gx = np.nonzero(inner[::4, ::4])
    gpts = np.c_[gx * 4, gy * 4].astype(float)
    if len(gpts) > 400:
        gpts = gpts[np.random.RandomState(1).choice(len(gpts), 400, replace=False)]
    ppts = G["players"].get(key, np.zeros((0, 2)))
    cand = []
    canvas = np.zeros((Himg, Wimg), np.uint8)
    for idx in order:
        H = Hs[idx]
        Hi = np.linalg.inv(H)
        canvas[:] = 0
        for poly in MODEL_POLYS:
            pp, ww = apply_H(H[None], poly)
            pp, ww = pp[0], ww[0]
            m = ww > 0
            if m.sum() < 2:
                continue
            pp = np.clip(pp[m], -1e4, 1e4)
            cv2.polylines(canvas, [np.round(pp).astype(np.int32)], False, 255, a.recall_thick)
        rec = float((canvas[ys, xs] > 0).mean()) if len(xs) else 0.0
        gw, gww = apply_H(Hi[None], gpts)
        gw, gww = gw[0], gww[0]
        g_out = float(((gww <= 0) | (np.abs(gw[:, 0]) > 52.5 + a.world_margin) |
                       (np.abs(gw[:, 1]) > 34 + a.world_margin)).mean()) if len(gpts) else 0.0
        if len(ppts):
            pw, pww = apply_H(Hi[None], ppts)
            pw, pww = pw[0], pww[0]
            p_out = float(((pww <= 0) | (np.abs(pw[:, 0]) > 54) | (np.abs(pw[:, 1]) > 36)).mean())
        else:
            p_out = 0.0
        cost = (prec[idx] + a.w_fout * fout[idx] + a.w_rec * (1 - rec)
                + a.w_gout * g_out + a.w_pout * p_out)
        # canonicalise 180deg symmetry: image centre looks at x >= 0
        c_img = np.array([[Wimg / 2, Himg * 0.6]])
        cw, _ = apply_H(Hi[None], c_img)
        if cw[0, 0, 0] < 0:
            R = np.diag([-1.0, -1.0, 1.0])
            H = H @ R
            Hi = R @ Hi
            cw = -cw
        cand.append(dict(H=H.astype(np.float64), cost=float(cost), prec=float(prec[idx]),
                         fout=float(fout[idx]), rec=rec, gout=g_out, pout=p_out,
                         nvis=int(nvis[idx]), cx=float(cw[0, 0, 0]), cy=float(cw[0, 0, 1])))
    cand.sort(key=lambda c: c["cost"])
    # NMS on image-centre world location + scale
    kept = []
    for c in cand:
        dup = False
        for k in kept:
            if np.hypot(c["cx"] - k["cx"], c["cy"] - k["cy"]) < 1.0 and \
               abs(np.log(abs(np.linalg.det(c["H"][:2, :2])) + 1e-12) -
                   np.log(abs(np.linalg.det(k["H"][:2, :2])) + 1e-12)) < 0.1:
                dup = True
                break
        if not dup:
            kept.append(c)
        if len(kept) >= a.keep:
            break
    res["cands"] = kept
    res["status"] = "ok"
    res["sec"] = time.time() - t0
    return res


def init_worker(args, players):
    G["args"] = args
    G["players"] = players


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2_default")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N frames")
    ap.add_argument("--workers", type=int, default=int(os.getenv("PURE_WORKERS", min(110, os.cpu_count() or 2))))
    # field mask
    ap.add_argument("--h-lo", type=int, default=28)
    ap.add_argument("--h-hi", type=int, default=95)
    ap.add_argument("--s-lo", type=int, default=40)
    ap.add_argument("--v-lo", type=int, default=35)
    ap.add_argument("--min-field-frac", type=float, default=0.03)
    ap.add_argument("--erode", type=int, default=3)
    # line pixels
    ap.add_argument("--line-mode", default="tophat", choices=["tophat", "canny", "tophat_canny"])
    ap.add_argument("--gauss-k", type=int, default=3)
    ap.add_argument("--tophat-k", type=int, default=9)
    ap.add_argument("--tophat-thr", type=int, default=18)
    ap.add_argument("--canny-low", type=int, default=30)
    ap.add_argument("--canny-high", type=int, default=90)
    ap.add_argument("--min-comp-extent", type=int, default=12)
    # Hough
    ap.add_argument("--hough-thr", type=int, default=20)
    ap.add_argument("--min-len", type=int, default=18)
    ap.add_argument("--max-gap", type=int, default=6)
    ap.add_argument("--min-span", type=float, default=20)
    ap.add_argument("--top-lines", type=int, default=8)
    # hypotheses
    ap.add_argument("--vp-margin", type=float, default=0.15)
    ap.add_argument("--min-cross-deg", type=float, default=12)
    ap.add_argument("--quad-margin", type=float, default=4.0)
    ap.add_argument("--extent-tol", type=float, default=3.0)
    # centre-circle ellipse hypotheses
    ap.add_argument("--ellipse", type=int, default=0)
    ap.add_argument("--ell-line-span", type=float, default=40)
    ap.add_argument("--ell-min-pts", type=int, default=25)
    ap.add_argument("--ell-max-resid", type=float, default=1.2)
    ap.add_argument("--ell-min-support", type=float, default=0.35)
    ap.add_argument("--ell-max-tilt", type=float, default=25.0)
    ap.add_argument("--ell-samples", type=int, default=121)
    # scoring
    ap.add_argument("--tau", type=float, default=5.0)
    ap.add_argument("--min-vis", type=int, default=40)
    ap.add_argument("--w-fout", type=float, default=1.0)
    ap.add_argument("--w-rec", type=float, default=1.0)
    ap.add_argument("--w-gout", type=float, default=1.0)
    ap.add_argument("--w-pout", type=float, default=0.5)
    ap.add_argument("--recall-thick", type=int, default=5)
    ap.add_argument("--world-margin", type=float, default=6.0)
    ap.add_argument("--stage2", type=int, default=200)
    ap.add_argument("--keep", type=int, default=15)
    a = ap.parse_args()

    out = RESULTS / a.tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "geometry_config.json", "w"), indent=2)

    man = pd.read_csv(MANIFEST)
    man = man[man.relative_time.isin(REL_TIMES) & man.split.isin(a.splits.split(","))]
    # NOTE: only identity/meta columns are used. calib_* columns are dropped here.
    man = man[["event_id", "class", "split", "relative_time", "frame_path"]].copy()
    man["event_id"] = man.event_id.astype(str)
    if a.limit:
        man = man.sample(a.limit, random_state=0)
    pl = pd.read_csv(PLAYER_FILE, usecols=["event_id", "relative_time", "bottom_x", "bottom_y"])
    pl["event_id"] = pl.event_id.astype(str)
    pl = pl[pl.relative_time.isin(REL_TIMES)]
    players = {(e, float(t)): g[["bottom_x", "bottom_y"]].to_numpy(float)
               for (e, t), g in pl.groupby(["event_id", "relative_time"])}
    jobs = [((r.event_id, float(r.relative_time)), r.frame_path) for r in man.itertuples()]
    print(f"[{a.tag}] frames={len(jobs)}  (calib_* NOT used)", flush=True)
    t0 = time.time()
    results = []
    with Pool(a.workers, initializer=init_worker, initargs=(a, players)) as pool:
        for i, r in enumerate(pool.imap_unordered(process_frame, jobs, chunksize=2)):
            results.append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)
    meta = man.set_index(["event_id", "relative_time"])
    for r in results:
        r["class"], r["split"] = meta.loc[r["key"], ["class", "split"]]
    pickle.dump(results, open(out / "candidates.pkl", "wb"))
    st = pd.Series([r["status"] for r in results]).value_counts()
    print(st.to_string())
    ok = np.mean([r["status"] == "ok" for r in results])
    print(f"frames with >=1 candidate: {ok:.3f}   time {time.time()-t0:.0f}s")
    print("saved", out / "candidates.pkl")


if __name__ == "__main__":
    main()
