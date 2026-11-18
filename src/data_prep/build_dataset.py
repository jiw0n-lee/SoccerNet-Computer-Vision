"""
One-time dataset construction (run ONCE, then the pipeline only uses the saved package).

  SoccerNet labels (Labels-v2.json) + 224p broadcast videos
    -> the 519 balanced events listed in data/balanced_events.csv
    -> 4 pre-kick frames per event (-2.0, -1.5, -1.0, -0.5 s)
    -> outputs/frame_balanced.csv  (manifest)
    -> [optional] CCBV calibration columns (only for the deep-learning baselines; never read by the pipeline)
    -> YOLO player foot points (src/data_prep/run_yolo_players.py)
    -> soccernet_balanced_4frames_with_yolo.tar.gz

Frame extraction reproduces the original server extraction exactly in timing:
  ffmpeg -ss (event-4 s) -t 4 -vf fps=10  -> 40 frames, frame_001 = -4.0 s ... frame_040 = -0.1 s
  kept: frame_021 (-2.0), frame_026 (-1.5), frame_031 (-1.0), frame_036 (-0.5)

Balanced event selection (how data/balanced_events.csv was made):
  events with visibility == "visible"; all 173 penalties; Corner and Free kick (Direct + Indirect)
  randomly down-sampled inside each official SoccerNet split to the penalty count (121/27/25).
  The original random seed was not recorded, so the fixed list is used for exact reproduction.

Usage (Colab or local; needs ffmpeg):
  python src/data_prep/build_dataset.py --labels <dir with Labels-v2.json> --videos <dir or "hf"> --out <package root>
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
EVENTS = Path(os.getenv("BALANCED_EVENTS", str(REPO / "data/balanced_events.csv")))
REL_TIMES = [-2.0, -1.5, -1.0, -0.5]
FPS, WINDOW = 10, 4.0
KEEP = {-2.0: 21, -1.5: 26, -1.0: 31, -0.5: 36}           # frame index in the 4 s / 10 fps window
TARGET = {"Corner": "Corner", "Penalty": "Penalty",
          "Direct free-kick": "Free kick", "Indirect free-kick": "Free kick"}
MANIFEST_COLS = ["event_id", "game", "label", "class", "split", "gameTime", "position", "team",
                 "visibility", "half", "event_sec", "relative_time", "frame_path"]


# ------------------------------------------------------------------ labels
def load_events(labels_dir):
    """match the fixed event list against the raw SoccerNet labels (by game, half, position, label)."""
    keys = pd.read_csv(EVENTS)
    found = {}
    for fp in Path(labels_dir).rglob("Labels-v2.json"):
        game = str(fp.parent.relative_to(labels_dir))
        for ann in json.load(open(fp, encoding="utf-8")).get("annotations", []):
            if ann.get("label") in TARGET:
                half = int(ann["gameTime"].split(" - ")[0])
                found[(game, half, int(ann["position"]), ann["label"])] = ann
    rows, missing = [], []
    for r in keys.itertuples():
        ann = found.get((r.game, int(r.half), int(r.position), r.label))
        if ann is None:
            missing.append(r.event_id)
            continue
        rows.append(dict(event_id=r.event_id, game=r.game, label=r.label, **{"class": TARGET[r.label]},
                         split=r.split, gameTime=ann["gameTime"], position=int(ann["position"]),
                         team=ann.get("team"), visibility=ann.get("visibility"), half=int(r.half),
                         event_sec=int(ann["position"]) / 1000.0))
    if missing:
        print(f"WARNING: {len(missing)} events not found in the labels: {missing[:5]} ...")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ videos
def video_path(videos, game, half, tmp):
    if videos != "hf":
        return Path(videos) / game / f"{half}_224p.mkv"
    from huggingface_hub import hf_hub_download          # SoccerNet videos (access token required)
    return Path(hf_hub_download(repo_id="SoccerNet/SoccerNet_raw_HQ", repo_type="dataset",
                                revision="videos-224p", filename=f"{game}/{half}_224p.mkv", local_dir=tmp))


def extract_event(video, event_sec, out_dir, ffmpeg="ffmpeg"):
    """same ffmpeg call as the original extraction; keeps the 4 frames in KEEP."""
    start = max(0.0, event_sec - WINDOW)
    with tempfile.TemporaryDirectory() as td:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
               "-t", f"{WINDOW:.3f}", "-vf", f"fps={FPS}", "-q:v", "3", str(Path(td) / "frame_%03d.jpg")]
        if subprocess.run(cmd).returncode != 0:
            return {}
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = {}
        for rt, idx in KEEP.items():
            src = Path(td) / f"frame_{idx:03d}.jpg"
            if src.exists():
                shutil.copy(src, out_dir / src.name)
                saved[rt] = out_dir / src.name
        return saved


# ------------------------------------------------------------------ optional: CCBV columns (baselines only)
def add_ccbv(man, calib_dir):
    """pretrained CCBV homography closest to each frame (2 Hz predictions). NOT used by the pipeline."""
    import numpy as np
    cache, recs = {}, []
    for r in man.itertuples():
        key = (r.game, r.half)
        if key not in cache:
            fp = Path(calib_dir) / r.game / f"{r.half}_field_calib_ccbv.json"
            cache[key] = json.load(open(fp))["predictions"] if fp.exists() else None
        preds, rec = cache[key], dict(calib_status="missing")
        idx = int(round((r.event_sec + r.relative_time) * 2.0))
        if preds is not None and 0 <= idx < len(preds):
            cands = preds[idx] if isinstance(preds[idx], list) else [preds[idx]]
            cands = [c for c in cands if isinstance(c, dict) and c.get("homography") is not None]
            if cands:
                b = max(cands, key=lambda c: float(c.get("confidence") or 0))
                H = np.asarray(b["homography"], float).reshape(-1)
                conf = float(b.get("confidence") or 0)
                rec = dict(calib_frame_time=idx / 2.0, calib_index=idx, calib_confidence=conf,
                           calib_valid_05=conf >= 0.5, calib_status="valid" if conf >= 0.5 else "low_confidence",
                           **{f"calib_h{i}": float(H[i]) for i in range(9)})
        recs.append(rec)
    return pd.concat([man.reset_index(drop=True), pd.DataFrame(recs)], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="folder containing <game>/Labels-v2.json")
    ap.add_argument("--videos", required=True, help='folder <game>/{1,2}_224p.mkv, or "hf" to download')
    ap.add_argument("--out", required=True, help="package root, e.g. /content/soccernet_balanced_4frames")
    ap.add_argument("--ccbv", default=None, help="optional: folder with <game>/{half}_field_calib_ccbv.json")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N events")
    a = ap.parse_args()

    out = Path(a.out)
    ev = load_events(a.labels)
    if a.limit:
        ev = ev.head(a.limit)
    print(f"events: {len(ev)}  game-halves: {ev.groupby(['game', 'half']).ngroups}")
    rows, failed = [], []
    tmp = tempfile.mkdtemp()
    for (game, half), g in tqdm(ev.groupby(["game", "half"], sort=False), desc="game-halves"):
        try:
            vp = video_path(a.videos, game, int(half), tmp)
        except Exception as e:                       # noqa: BLE001
            failed += [(x, f"video: {e}") for x in g.event_id]
            continue
        for r in g.to_dict("records"):
            d = out / "extracted_frames" / r["split"] / r["class"] / r["event_id"]
            saved = extract_event(vp, r["event_sec"], d, a.ffmpeg)
            if len(saved) != 4:
                failed.append((r["event_id"], f"{len(saved)}/4 frames"))
            for rt, p in saved.items():
                rows.append({**r, "relative_time": rt, "frame_path": str(p.relative_to(out))})
        if a.videos == "hf":
            shutil.rmtree(tmp, ignore_errors=True)      # remove the downloaded half video
            tmp = tempfile.mkdtemp()
    man = pd.DataFrame(rows)[MANIFEST_COLS].sort_values(["event_id", "relative_time"]).reset_index(drop=True)
    if a.ccbv:
        man = add_ccbv(man, a.ccbv)
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "outputs/frame_balanced.csv", index=False)
    print(f"frames: {len(man)}  events: {man.event_id.nunique()}  failed: {len(failed)}")
    for f in failed[:10]:
        print("  failed:", f)
    print("saved", out / "outputs/frame_balanced.csv")


if __name__ == "__main__":
    main()
