"""
Visualise the best model (Classical Calibration + YOLO, pitch-space + image features).

Works on the outputs of either
  * the repository:     python best/run_best.py        then  python visualization/visualize_best.py
  * the main notebook:  (after Part B2)                      python visualize_best.py --work-dir <WORK_DIR>
                        (uses <WORK_DIR>/code for the modules and <WORK_DIR>/results for the outputs)

For every class, 3 representative test events: correctly classified with probability >= 0.7, ranked by the
quality of the selected homography (lowest alignment cost = projected pitch lines fit the detected white lines best);
the best-aligned frame of each event is shown:
  left  : broadcast frame + soccer pitch model projected with the estimated H (cyan) + YOLO foot points (yellow)
  right : top-down pitch view: players mapped with H^-1 (colour = time before the kick) + camera footprint
Also: confusion matrix of the test set.

Outputs: <fig-dir>/{Corner,Free_kick,Penalty,best3,confusion_matrix}.png
(the left panels contain SoccerNet frames -> keep them out of public repositories, see data/README.md)
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AP = argparse.ArgumentParser()
AP.add_argument("--work-dir", default=None, help="WORK_DIR of the main notebook (code/ + results/)")
AP.add_argument("--fig-dir", default=None)
ARGS = AP.parse_args()
if ARGS.work_dir:                                   # main notebook layout
    W = Path(ARGS.work_dir)
    CODE, CONFIG = W / "code", W / "code/final_configs.json"
    os.environ.setdefault("PURE_RESULTS", str(W / "results"))
    TAG, PRED_DIR = "final_yolo_tune2_E_G047_1", "classify_final_image_track"
    FIG = Path(ARGS.fig_dir or W / "figures")
else:                                               # repository layout
    CODE, CONFIG = REPO / "src/pure_classical", REPO / "configs/final_configs.json"
    TAG, PRED_DIR = "best", "classify"
    FIG = Path(ARGS.fig_dir or HERE / "figures")
sys.path.insert(0, str(CODE))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402

CFG = json.load(open(CONFIG))["classical_calib_yolo"]["image_track"]
YOLO_CSV = Path(os.getenv("YOLO_PLAYER_FILE", str(pg.PLAYER_FILE)))


def args_from(d):
    out = []
    for k, v in d.items():
        out += ["--" + k.replace("_", "-"), str(v)]
    return out

CLASSES = ["Corner", "Free kick", "Penalty"]
N_PER_CLASS = 3
MIN_PROB = 0.7
TIME_COLORS = {-2.0: "#3b82f6", -1.5: "#22c55e", -1.0: "#f59e0b", -0.5: "#ef4444"}


def draw_pitch(ax):
    for poly in pg.MODEL_POLYS:
        ax.plot(poly[:, 0], poly[:, 1], color="white", lw=1)
    ax.set_facecolor("#2e7d32")
    ax.set_xlim(-56, 56)
    ax.set_ylim(38, -38)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def overlay(img, H, feet):
    vis = img.copy()
    for poly in pg.MODEL_POLYS:
        pp, ww = pg.apply_H(H[None], poly)
        m = ww[0] > 0
        if m.sum() > 1:
            cv2.polylines(vis, [np.clip(pp[0][m], -1e4, 1e4).astype(np.int32)], False, (255, 255, 0), 1, cv2.LINE_AA)
    for x, y in feet:
        cv2.circle(vis, (int(x), int(y)), 3, (0, 220, 255), -1, cv2.LINE_AA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def footprint(Hi, w, h):
    g = np.array([[x, y] for x in np.linspace(0, w, 25) for y in np.linspace(h * 0.25, h, 15)])
    p = pc.to_world(Hi, g)
    p = p[np.isfinite(p).all(1) & (np.abs(p[:, 0]) < 70) & (np.abs(p[:, 1]) < 50)]
    if len(p) < 3:
        return None
    return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = pg.RESULTS / TAG
    pred = pd.read_csv(out / PRED_DIR / "test_predictions.csv")
    R = pickle.load(open(out / "candidates.pkl", "rb"))
    a = pc.get_parser().parse_args(["--tag", TAG, "--image-cues", "1"] + args_from(CFG["classify"]))
    frames = {}
    for r in R:
        frames.setdefault(r["key"][0], {})[r["key"][1]] = r["cands"]
    man = pd.read_csv(pg.MANIFEST, usecols=["event_id", "relative_time", "frame_path"])
    fpath = {(str(e), float(t)): p for e, t, p in man.itertuples(index=False)}
    yolo = pd.read_csv(YOLO_CSV)
    yolo = yolo[yolo.det_conf >= a.min_det_conf]
    feet = {(str(e), float(t)): g[["bottom_x", "bottom_y"]].to_numpy()
            for (e, t), g in yolo.groupby(["event_id", "relative_time"])}

    # ---- confusion matrix
    cm = confusion_matrix(pred.cls, pred.prediction, labels=CLASSES)
    f1 = json.load(open(out / PRED_DIR / "metrics_final.json"))["test"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Best model, test (Macro-F1 {f1:.3f})")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    sel_cache = {}

    def sel_of(e):
        if e not in sel_cache:
            sel_cache[e] = pc.select_event(frames[e], a)
        return sel_cache[e]

    def h_cost(e):
        v = [s["cc"] for s in sel_of(e).values() if s is not None]
        return min(v) if v else np.inf

    def draw_events(c, title, path):
        """one row per event: frame (+ projected pitch if a homography exists) | top-down pitch."""
        fig, axes = plt.subplots(len(c), 2, figsize=(11, 3.3 * len(c)), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[1.15, 1]))
        for row, ev in zip(axes, c.itertuples()):
            sel = sel_of(ev.event_id)
            ts = [t for t in pc.REL_TIMES if sel.get(t) is not None]
            t_show = min(ts, key=lambda t: sel[t]["cc"]) if ts else pc.REL_TIMES[-1]
            img = cv2.imread(str(pg.ROOT / fpath[(ev.event_id, t_show)]))
            h, w = img.shape[:2]
            fe = feet.get((ev.event_id, t_show), [])
            if ts:
                row[0].imshow(overlay(img, sel[t_show]["H"], fe))
                info = f"H in {len(ts)}/4 frames, cost {sel[t_show]['cc']:.2f}"
            else:
                vis = img.copy()
                for x, y in fe:
                    cv2.circle(vis, (int(x), int(y)), 3, (0, 220, 255), -1, cv2.LINE_AA)
                row[0].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                info = "no homography in any frame"
            row[0].set_title(f"{ev.event_id}  frame {t_show:+.1f} s  ({info})", fontsize=9)
            row[0].axis("off")
            draw_pitch(row[1])
            if ts:
                fp = footprint(sel[t_show]["Hi"], w, h)
                if fp is not None:
                    row[1].fill(fp[:, 0], fp[:, 1], color="white", alpha=0.12, lw=0)
                for t in ts:
                    p = feet.get((ev.event_id, t), np.zeros((0, 2)))
                    if len(p):
                        wp = pc.to_world(sel[t]["Hi"], p)
                        wp = wp[np.isfinite(wp).all(1)]
                        row[1].scatter(wp[:, 0], wp[:, 1], s=14, color=TIME_COLORS[t], label=f"{t:+.1f} s",
                                       edgecolors="black", linewidths=0.3)
                row[1].legend(loc="lower left", fontsize=7, framealpha=0.6)
            else:
                row[1].text(0, 0, "no homography\n(image features only)", ha="center", va="center", color="white")
            probs = ", ".join(f"{k[:4]} {c.loc[ev.Index, f'prob_{k}']:.2f}" for k in CLASSES)
            ok = "correct" if ev.cls == ev.prediction else "WRONG"
            row[1].set_title(f"true {ev.cls} | pred {ev.prediction} ({ok})\np: {probs}", fontsize=9)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("saved", path)

    # ---- 3 representative events per class
    best_rows = []
    for cls in CLASSES:
        c = pred[(pred.cls == cls) & (pred.prediction == cls) & (pred.n_frames_h > 0) &
                 (pred[f"prob_{cls}"] >= MIN_PROB)].copy()
        c["h_cost"] = [h_cost(e) for e in c.event_id]
        c = c.sort_values("h_cost").head(N_PER_CLASS)
        best_rows.append(c.head(1))
        draw_events(c, f"{cls}: representative test events (best model)", FIG / f"{cls.replace(' ', '_')}.png")

    # ---- best 3: the top representative event of each class
    draw_events(pd.concat(best_rows), "Best 3: correct, confident, best-aligned homography (one per class)",
                FIG / "best3.png")
    print("saved", FIG / "confusion_matrix.png")


if __name__ == "__main__":
    main()
