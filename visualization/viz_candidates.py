"""Debug sheet: detected Hough lines (red) + pitch model projected with the best H (cyan) for the first N frames.
Usage:  python visualization/viz_candidates.py <tag> [N]   ->  $PURE_RESULTS/<tag>/viz.jpg"""
import sys, pickle, cv2, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src/pure_classical"))
from pure_geometry import MODEL_POLYS, apply_H, ROOT, RESULTS, MANIFEST
import pandas as pd
tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
R = pickle.load(open(RESULTS/tag/"candidates.pkl", "rb"))
man = pd.read_csv(MANIFEST, usecols=["event_id","relative_time","frame_path"])
fp = {(str(a), float(b)): c for a, b, c in man.itertuples(index=False)}
tiles = []
for r in R[:n]:
    img = cv2.imread(str(ROOT/fp[r["key"]]))
    for p1, p2, L in r.get("lines", []):
        cv2.line(img, tuple(map(int, p1)), tuple(map(int, p2)), (0, 0, 255), 2)
    if r["cands"]:
        c = r["cands"][0]
        for poly in MODEL_POLYS:
            pp, ww = apply_H(c["H"][None], poly)
            m = ww[0] > 0
            if m.sum() > 1:
                cv2.polylines(img, [np.clip(pp[0][m], -1e4, 1e4).astype(np.int32)], False, (255, 255, 0), 1)
        txt = f"{c['cost']:.2f} p{c['prec']:.2f} r{c['rec']:.2f} g{c['gout']:.2f} pl{c['pout']:.2f}"
    else:
        txt = r["status"]
    cv2.putText(img, f"{r['class'][:4]} {txt}", (2, 12), 0, .38, (0, 255, 255), 1)
    tiles.append(img)
while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]
cv2.imwrite(str(RESULTS/tag/"viz.jpg"), np.vstack(rows)); print("saved", RESULTS/tag/"viz.jpg")
