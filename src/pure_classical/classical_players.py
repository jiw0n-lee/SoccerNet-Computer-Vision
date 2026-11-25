"""
Classical player detection (no deep learning) -> replaces the YOLO cache for a fully classical pipeline.

Players = non-grass blobs inside the (filled) pitch region:
  HSV grass mask -> filled field region -> non-grass pixels inside it
  -> remove thin white line structures (top-hat line mask)
  -> morphology -> connected components
  -> size / aspect / fill-ratio filters -> foot point = bottom-centre of the blob
Large merged blobs (walls, crowded boxes) are split into k players by width.

Output (same schema as the YOLO cache):
  $PURE_RESULTS/classical_players.csv  [event_id, relative_time, bottom_x, bottom_y, det_conf]

Usage (from the repository root, with PROJECT_ROOT / PURE_RESULTS set):
  python src/pure_classical/classical_players.py            # all frames
  python src/pure_classical/classical_players.py --viz 16   # debug sheet vs YOLO
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pure_geometry as pg  # noqa: E402

cv2.setNumThreads(1)
ROOT = pg.ROOT
OUT = pg.RESULTS / "classical_players.csv"


class FieldArgs:
    h_lo, h_hi, s_lo, v_lo, min_field_frac, erode = 28, 95, 40, 35, 0.03, 3
    line_mode, gauss_k, tophat_k, tophat_thr, min_comp_extent = "tophat", 3, 9, 10, 12
    canny_low, canny_high = 30, 90


A = None


def in_field_ok(lab, i, x, y, w, h, filled, a):
    return True


def detect(img, a):
    H, W = img.shape[:2]
    _, filled, inner, _ = pg.field_masks(img, FieldArgs)
    # RAW grass mask (field_masks closes holes, which would swallow small players)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([a.green_h_lo, a.green_s_lo, a.green_v_lo]),
                        np.array([a.green_h_hi, 255, 255]))
    if a.grass_model == "adaptive" and (green > 0).sum() > 500:
        # per-frame grass colour model: robust (median / MAD) statistics of the grass pixels
        g = hsv[(green > 0) & (filled > 0)].astype(np.float32)
        if len(g) > 500:
            med = np.median(g, 0)
            mad = np.median(np.abs(g - med), 0) * 1.4826 + 1e-3
            d = np.abs(hsv.astype(np.float32) - med)
            dh = np.minimum(d[..., 0], 180 - d[..., 0])
            is_grass = (dh <= a.k_h * max(mad[0], 2.0)) & (d[..., 1] <= a.k_s * max(mad[1], 8.0)) & \
                       (d[..., 2] <= a.k_v * max(mad[2], 10.0))
            green = is_grass.astype(np.uint8) * 255
    # only the pitch region; players standing on the top boundary are partly outside -> dilate up
    region = cv2.dilate(filled, np.ones((a.region_dilate, 1), np.uint8), anchor=(0, a.region_dilate - 1))
    fg = ((green == 0) & (region > 0)).astype(np.uint8) * 255
    # remove pitch lines (thin bright structures) so they do not become "players"
    lines = pg.line_pixels(img, inner, FieldArgs)
    if a.remove_lines == 1:
        fg[lines > 0] = 0
    elif a.remove_lines == 2:
        # remove only long straight pitch lines (Hough); white shirts survive
        L = cv2.HoughLinesP(lines, 1, np.pi / 180, 20, minLineLength=a.line_min_len, maxLineGap=4)
        if L is not None:
            lm = np.zeros_like(fg)
            for x1, y1, x2, y2 in L.reshape(-1, 4):
                cv2.line(lm, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
            fg[lm > 0] = 0
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    dets = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < a.min_area or area > a.max_area_frac * H * W:
            continue
        if h < a.min_h or w > W * 0.5:
            continue
        aspect = h / max(w, 1)
        fill = area / float(w * h)
        # most of the blob must lie on the pitch (players stand on grass; boards/stands do not)
        comp = lab[y:y + h, x:x + w] == i
        if (filled[y:y + h, x:x + w][comp] > 0).mean() < a.min_in_field:
            continue
        if fill < a.min_fill:
            continue
        # blob touching the image top = stands / boards, not players
        if y <= 1:
            continue
        if w <= 2:          # thin vertical structures (posts, line fragments)
            continue
        # the foot point must stand on the pitch (not on ad boards / stands)
        fy, fx = min(y + h + 1, H - 1), int(np.clip(x + w / 2, 0, W - 1))
        if filled[fy, max(fx - 2, 0):fx + 3].max() == 0 and filled[min(fy + 3, H - 1), fx] == 0:
            continue
        exp_w = h / a.single_aspect
        if a.split == 2 and w > a.split_wmult * exp_w and h >= a.min_h and in_field_ok(lab, i, x, y, w, h, filled, a):
            # projection-profile splitting of merged players (valleys in column occupancy)
            comp = (lab[y:y + h, x:x + w] == i)
            prof = np.convolve(comp.sum(0).astype(float), np.ones(3) / 3, mode="same")
            cuts = [0]
            for c in range(2, w - 2):
                if prof[c] <= prof[c - 1] and prof[c] <= prof[c + 1] and prof[c] < a.split_valley * prof.max() \
                        and c - cuts[-1] >= max(2, 0.5 * exp_w):
                    cuts.append(c)
            cuts.append(w)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                seg = comp[:, c0:c1]
                if seg.sum() < a.min_area / 2:
                    continue
                ys_, xs_ = np.nonzero(seg)
                dets.append((x + c0 + xs_.mean(), y + ys_.max() + 1, 0.7))
            continue
        if aspect >= a.min_aspect:
            dets.append((x + w / 2.0, y + h, 1.0))
        elif a.split and aspect >= a.split_min_aspect and h >= a.min_h:
            # merged group (e.g. wall): split by expected single-player width
            k = int(np.clip(round(w / (h / a.single_aspect)), 2, 8))
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
            for j in range(k):
                sel = (xs >= j * w / k) & (xs < (j + 1) * w / k)
                if sel.sum() < a.min_area / 2:
                    continue
                dets.append((x + xs[sel].mean(), y + ys[sel].max() + 1, 0.5))
    return dets


def work(job):
    key, path = job
    img = cv2.imread(str(ROOT / path))
    if img is None:
        return key, []
    return key, detect(img, A)


def init(a):
    global A
    A = a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-area", type=int, default=12)
    ap.add_argument("--max-area-frac", type=float, default=0.05)
    ap.add_argument("--min-h", type=int, default=6)
    ap.add_argument("--min-aspect", type=float, default=0.9)
    ap.add_argument("--single-aspect", type=float, default=2.2)
    ap.add_argument("--min-fill", type=float, default=0.25)
    ap.add_argument("--region-dilate", type=int, default=6)
    ap.add_argument("--green-h-lo", type=int, default=35)
    ap.add_argument("--green-h-hi", type=int, default=90)
    ap.add_argument("--green-s-lo", type=int, default=50)
    ap.add_argument("--green-v-lo", type=int, default=40)
    ap.add_argument("--remove-lines", type=int, default=0)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--min-in-field", type=float, default=0.6)
    ap.add_argument("--grass-model", default="fixed", choices=["fixed", "adaptive"])
    ap.add_argument("--k-h", type=float, default=3.0)
    ap.add_argument("--k-s", type=float, default=3.0)
    ap.add_argument("--k-v", type=float, default=3.0)
    ap.add_argument("--line-min-len", type=int, default=25)
    ap.add_argument("--split-wmult", type=float, default=1.4)
    ap.add_argument("--split-valley", type=float, default=0.5)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--split-min-aspect", type=float, default=0.4)
    ap.add_argument("--viz", type=int, default=0)
    ap.add_argument("--agree", type=int, default=0)
    ap.add_argument("--match-px", type=float, default=8.0)
    ap.add_argument("--workers", type=int, default=int(os.getenv("PURE_WORKERS", min(100, os.cpu_count() or 2))))
    a = ap.parse_args()

    man = pd.read_csv(pg.MANIFEST, usecols=["event_id", "split", "relative_time", "frame_path"])
    man = man[man.relative_time.isin(pg.REL_TIMES)]
    man["event_id"] = man.event_id.astype(str)

    if a.agree:
        init(a)
        yolo = pd.read_csv(pg.PLAYER_FILE, usecols=["event_id", "relative_time", "bottom_x", "bottom_y", "det_conf"])
        yolo["event_id"] = yolo.event_id.astype(str)
        yolo = yolo[yolo.det_conf >= 0.3]
        Y = {k: g[["bottom_x", "bottom_y"]].to_numpy() for k, g in yolo.groupby(["event_id", "relative_time"])}
        sub = man[man.split == "train"].sample(a.agree, random_state=0)
        jobs = [((r.event_id, float(r.relative_time)), r.frame_path) for r in sub.itertuples()]
        with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
            res = pool.map(work, jobs)
        tp_r = n_y = tp_p = n_c = 0
        for k, d in res:
            y = Y.get(k, np.zeros((0, 2)))
            c = np.array([[x, yy] for x, yy, _ in d]).reshape(-1, 2)
            n_y += len(y); n_c += len(c)
            if len(y) and len(c):
                D = np.linalg.norm(y[:, None] - c[None], axis=2)
                tp_r += (D.min(1) <= a.match_px).sum()
                tp_p += (D.min(0) <= a.match_px).sum()
        print(f"vs YOLO (diagnostic): recall={tp_r / max(n_y, 1):.3f} precision={tp_p / max(n_c, 1):.3f} "
              f"yolo/frame={n_y / len(jobs):.1f} classical/frame={n_c / len(jobs):.1f}")
        return

    if a.viz:
        init(a)
        yolo = pd.read_csv(pg.PLAYER_FILE, usecols=["event_id", "relative_time", "bottom_x", "bottom_y"])
        yolo["event_id"] = yolo.event_id.astype(str)
        sub = man[man.split == "val"].sample(a.viz, random_state=5)
        tiles = []
        for r in sub.itertuples():
            img = cv2.imread(str(ROOT / r.frame_path))
            for x, y, c in detect(img, a):
                cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255) if c == 1 else (0, 165, 255), -1)
            yy = yolo[(yolo.event_id == r.event_id) & (yolo.relative_time == r.relative_time)]
            for x, y in yy[["bottom_x", "bottom_y"]].to_numpy():
                cv2.circle(img, (int(x), int(y)), 4, (255, 255, 0), 1)
            tiles.append(img)
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        p = pg.RESULTS / "classical_players_viz.jpg"
        cv2.imwrite(str(p), np.vstack(rows))
        print("saved", p)
        return

    jobs = [((r.event_id, float(r.relative_time)), r.frame_path) for r in man.itertuples()]
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        res = pool.map(work, jobs, chunksize=4)
    rows = [dict(event_id=k[0], relative_time=k[1], bottom_x=x, bottom_y=y, det_conf=c)
            for k, d in res for x, y, c in d]
    df = pd.DataFrame(rows, columns=["event_id", "relative_time", "bottom_x", "bottom_y", "det_conf"])
    df.to_csv(a.out, index=False)
    per = df.groupby(["event_id", "relative_time"]).size()
    print(f"detections: {len(df)}  frames with dets: {len(per)}/{len(jobs)}  median per frame: {per.median():.0f}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
