"""
YOLO player detection (DEEP LEARNING) -> player foot points.

Used ONLY by "Classical Calibration + YOLO" (and the CCBV / Hybrid baselines).
The "Fully Classical" pipeline does NOT use this file (it uses pure_classical/classical_players.py).

Same settings as the original server run (src/run_pitchspace_player_all.py):
  model yolo26n.pt, class 0 (person), conf 0.15, imgsz 640, foot point = bottom-centre of the box.

Output schema: event_id, relative_time, bottom_x, bottom_y, det_conf   (+ frame_path, image size)

Usage:
  pip install ultralytics
  python src/data_prep/run_yolo_players.py      # -> $PROJECT_ROOT/outputs/player_bottom_centers_yolo.csv
Run once during data preparation; afterwards the saved CSV is used.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(os.getenv("PROJECT_ROOT", "/content/soccer_data/soccernet_balanced_4frames"))
MANIFEST = Path(os.getenv("PURE_MANIFEST", str(ROOT / "outputs/frame_balanced.csv")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs/player_bottom_centers_yolo.csv"))
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(a.model)
    man = pd.read_csv(MANIFEST, usecols=["event_id", "relative_time", "frame_path"])
    recs = man.to_dict("records")
    rows = []
    for s in tqdm(range(0, len(recs), a.batch), desc="YOLO"):
        batch = recs[s:s + a.batch]
        preds = model.predict(source=[str(ROOT / r["frame_path"]) for r in batch], classes=[0],
                              conf=a.conf, imgsz=a.imgsz, verbose=False, device=device)
        for r, p in zip(batch, preds):
            h, w = p.orig_shape
            if p.boxes is None or len(p.boxes) == 0:
                continue
            for (x1, y1, x2, y2), c in zip(p.boxes.xyxy.cpu().numpy(), p.boxes.conf.cpu().numpy()):
                rows.append(dict(event_id=str(r["event_id"]), relative_time=float(r["relative_time"]),
                                 frame_path=r["frame_path"], image_width=int(w), image_height=int(h),
                                 bottom_x=float((x1 + x2) / 2), bottom_y=float(y2), det_conf=float(c)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"saved {len(rows)} detections -> {a.out}")


if __name__ == "__main__":
    main()
