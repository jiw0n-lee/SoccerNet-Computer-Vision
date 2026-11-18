"""
Best model: Classical Calibration + YOLO, pitch-space + image features (test Macro-F1 0.894).

  frames -> classical homography (src/pure_classical/pure_geometry.py, tuned config)
         -> temporal Viterbi H selection + pitch-space / image features
         -> RBF SVM (C, gamma chosen on val) -> refit on train+val -> test once

Usage:
  export PROJECT_ROOT=/path/to/soccernet_balanced_4frames   # data package
  export PURE_RESULTS=$PWD/results
  python best/run_best.py
  python visualization/visualize_best.py
Outputs: $PURE_RESULTS/best/  (candidates.pkl, metrics, test_predictions.csv)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / "src/pure_classical"
sys.path.insert(0, str(LIB))
import pure_classify as pc  # noqa: E402
import pure_geometry as pg  # noqa: E402

CFG = json.load(open(REPO / "configs/final_configs.json"))["classical_calib_yolo"]["image_track"]
TAG = "best"
YOLO_CSV = Path(os.getenv("YOLO_PLAYER_FILE", str(pg.PLAYER_FILE)))


def args_from(d):
    out = []
    for k, v in d.items():
        out += ["--" + k.replace("_", "-"), str(v)]
    return out


def main():
    assert YOLO_CSV.exists(), f"YOLO CSV not found: {YOLO_CSV}"
    env = dict(os.environ, PURE_PLAYER_FILE=str(YOLO_CSV), PYTHONWARNINGS="ignore")
    if not (pg.RESULTS / TAG / "candidates.pkl").exists():
        subprocess.run([sys.executable, str(LIB / "pure_geometry.py"), "--tag", TAG] + args_from(CFG["geometry"]),
                       check=True, env=env)
    pc.PLAYER_FILE = YOLO_CSV
    res = pc.main(["--tag", TAG, "--image-cues", "1", "--final", "--out-suffix", ""] + args_from(CFG["classify"]))
    print(f"\nBEST  test Macro-F1 = {res['test']['macro_f1']:.4f}  (reported {CFG['reported_test_macro_f1']:.4f})")
    print(f"outputs: {pg.RESULTS / TAG}")


if __name__ == "__main__":
    main()
