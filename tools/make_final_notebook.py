"""Builds notebooks/setpiece_final.ipynb = data preparation (data_calib_fix) + pipeline (pure_classical_setpiece_v2).
Code cells of the v2 pipeline are taken verbatim from the v2 notebook; data-prep code comes from src/data_prep."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
V2 = Path(sys.argv[1])                     # pure_classical_setpiece_v2.ipynb
OUT = Path(sys.argv[2])
v2 = json.load(open(V2))["cells"]
src = lambda i: "".join(v2[i]["source"])
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
wf = lambda fn, s: code(f"%%writefile {{CODE_DIR}}/{fn}\n" + s)

def v2_module(i, name):
    s = src(i)
    assert s.startswith(f"%%writefile {{CODE_DIR}}/{name}"), (i, s[:60])
    return code(s)

yolo_src = src(10).split("\n", 1)[1]
build_src = (REPO / "src/data_prep/build_dataset.py").read_text()
viz_src = (REPO / "visualization/visualize_best.py").read_text()
events_csv = (REPO / "data/balanced_events.csv").read_text()

cells = [
    md("# Pure Classical Homography for Soccer Set-piece Recognition\n"
       "**Corner / Free kick / Penalty** from 4 broadcast frames before the kick (-2.0, -1.5, -1.0, -0.5 s).\n\n"
       "| Method | Homography | Player detection | Deep learning |\n|---|---|---|---|\n"
       "| **Fully Classical** | classical CV | classical CV (grass blobs) | none |\n"
       "| **Classical Calibration + YOLO** | classical CV | YOLO (extracted once in Part A) | player detection only |\n\n"
       "`calib_h*`, `calib_confidence` and CCBV predictions are **never used** by the pipeline "
       "(only `event_id, class, split, relative_time, frame_path` are read).\n\n"
       "### Notebook structure\n"
       "| Part | What | When |\n|---|---|---|\n"
       "| **0. Settings** | paths, mode | always (edit this cell only) |\n"
       "| **1. Code** | writes all modules to `CODE_DIR` | always (seconds) |\n"
       "| **A. Data preparation** | SoccerNet labels + videos → 4 frames/event → YOLO → data package `.tar.gz` | **once** (`BUILD_DATA=True`) |\n"
       "| **B. Pipeline** | classical homography → features → SVM, reported results, protocol, improvements, figures | every run, from the package |\n\n"
       "Normal use: keep `BUILD_DATA=False`, point `DATA_TAR` to the saved package, *Runtime → Run all*."),
    md("## 0. Settings (edit here)"),
    code("# ===== EDIT ONLY THIS CELL =====\n"
         "BUILD_DATA = False   # True only once: rebuild the data package from SoccerNet (Part A; needs HF access to SoccerNet)\n"
         "DATA_TAR  = '/content/drive/MyDrive/soccernet_balanced_4frames_with_yolo.tar.gz'   # data package (read in Part B, written by Part A)\n"
         "DATA_ROOT = '/content/soccer_data/soccernet_balanced_4frames'                       # where the package is extracted\n"
         "WORK_DIR  = '/content/pure_classical_work'   # code + results (a Drive folder keeps results across sessions)\n"
         "CACHE_TAR = None     # optional: path to pure_classical_cache.tar.gz (precomputed homographies) -> skips the slow passes\n"
         "PIN_VERSIONS = True  # install the library versions the results were verified with (OpenCV 5.0.0.93, scikit-learn 1.9.1)\n"
         "# Part A only\n"
         "ADD_CCBV_COLUMNS = False   # also store CCBV calibration columns (only needed for the deep-learning baselines)\n"
         "# ===============================\n"
         "import os\n"
         "CODE_DIR = f'{WORK_DIR}/code'\nRESULTS = f'{WORK_DIR}/results'\n"
         "os.makedirs(CODE_DIR, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)\n"
         "os.environ.update(PROJECT_ROOT=DATA_ROOT, PURE_RESULTS=RESULTS, PYTHONWARNINGS='ignore',\n"
         "                  YOLO_PLAYER_FILE=f'{DATA_ROOT}/outputs/player_bottom_centers_yolo.csv',\n"
         "                  BALANCED_EVENTS=f'{CODE_DIR}/balanced_events.csv')\n"
         "if any(str(p).startswith('/content/drive') for p in (DATA_TAR, WORK_DIR, CACHE_TAR or '')):\n"
         "    from google.colab import drive\n    drive.mount('/content/drive')"),
    code(src(3)),
    md("## 1. Code\nWrites every module to `CODE_DIR`.\n\n"
       "| file | role |\n|---|---|\n"
       "| `balanced_events.csv` | fixed list of the 519 balanced events (Part A) |\n"
       "| `build_dataset.py` | labels + videos → 4 frames / event + manifest (Part A) |\n"
       "| `run_yolo_players.py` | YOLO player foot points, run once (Part A, deep learning) |\n"
       "| `pure_geometry.py` | classical homography per frame (HSV mask, top-hat, Canny, Hough, ellipse, DLT, constraints, scoring) |\n"
       "| `pure_classify.py` | temporal Viterbi H selection, pitch-space / image features, RBF SVM |\n"
       "| `classical_players.py` | classical player detection (Fully Classical) |\n"
       "| `final_configs.json` | final configurations |\n"
       "| `run_final.py` | reproduces the reported numbers |\n"
       "| `protocol.py` | leakage-safe game-grouped CV protocol, bootstrap CI, McNemar |\n"
       "| `improve.py` | improvement study A / B / C |\n"
       "| `viz_candidates.py` | homography debug sheet |\n"
       "| `visualize_best.py` | figures of the best model (representative events, best 3, confusion matrix) |"),
    wf("balanced_events.csv", events_csv),
    wf("build_dataset.py", build_src),
    wf("run_yolo_players.py", yolo_src),
    v2_module(6, "pure_geometry.py"), v2_module(7, "pure_classify.py"), v2_module(8, "classical_players.py"),
    v2_module(11, "final_configs.json"), v2_module(12, "run_final.py"), v2_module(13, "protocol.py"),
    v2_module(14, "improve.py"), v2_module(9, "viz_candidates.py"), wf("visualize_best.py", viz_src),
    md("# Part A. Data preparation (run once)\n"
       "Skipped unless `BUILD_DATA=True`. Requires a Hugging Face token with access to the SoccerNet datasets (NDA).\n\n"
       "1. SoccerNet labels (`SoccerNet/SN-Labels`) → match the 519 events of `balanced_events.csv` (game, half, position, label)\n"
       "2. For each of the 250 game-halves: download the 224p video, extract the 4 frames with **ffmpeg**, delete the video\n"
       "   (`ffmpeg -ss t-4 -t 4 -vf fps=10` → keep frames 21/26/31/36 = -2.0/-1.5/-1.0/-0.5 s; same call as the original extraction.\n"
       "   OpenCV seeking in mkv returned a different frame for ~29 % of frames, so it is not used.)\n"
       "3. *(optional)* CCBV calibration columns for the baselines\n"
       "4. YOLO player detection once → `outputs/player_bottom_centers_yolo.csv`\n"
       "5. Pack everything into `DATA_TAR`\n\n"
       "Selection rule behind `balanced_events.csv`: visible events only; all 173 penalties; Corner and Free kick "
       "(Direct + Indirect) randomly down-sampled inside each official split to the penalty count (121/27/25)."),
    code("if BUILD_DATA:\n"
         "    !pip -q install huggingface_hub ultralytics tqdm\n"
         "    from huggingface_hub import login, snapshot_download\n"
         "    login()   # token with SoccerNet access\n"
         "    LABELS = '/content/soccernet_work/labels'\n"
         "    snapshot_download(repo_id='SoccerNet/SN-Labels', repo_type='dataset', local_dir=LABELS)\n"
         "    ccbv_arg = ''\n"
         "    if ADD_CCBV_COLUMNS:\n"
         "        CALIB = '/content/soccernet_work/calib'\n"
         "        snapshot_download(repo_id='SoccerNet/SN-Features', repo_type='dataset', revision='field-calib-ccbv', local_dir=CALIB)\n"
         "        ccbv_arg = f'--ccbv {CALIB}'\n"
         "    # 1-3: frames + manifest\n"
         "    !python \"{CODE_DIR}/build_dataset.py\" --labels \"{LABELS}\" --videos hf --out \"{DATA_ROOT}\" {ccbv_arg}\n"
         "    # 4: YOLO once (GPU runtime recommended)\n"
         "    !python \"{CODE_DIR}/run_yolo_players.py\" --out \"{DATA_ROOT}/outputs/player_bottom_centers_yolo.csv\"\n"
         "    # 5: package\n"
         "    import subprocess\n"
         "    subprocess.run(['tar', 'czf', DATA_TAR, '-C', os.path.dirname(DATA_ROOT), os.path.basename(DATA_ROOT)], check=True)\n"
         "    print('data package written:', DATA_TAR)\n"
         "else:\n"
         "    print('BUILD_DATA=False -> using the saved data package:', DATA_TAR)"),
    md("# Part B. Pipeline (from the saved package)\n## B0. Load the data package"),
    code("import subprocess, pandas as pd\n"
         "if not os.path.exists(f'{DATA_ROOT}/outputs/frame_balanced.csv'):\n"
         "    os.makedirs(os.path.dirname(DATA_ROOT), exist_ok=True)\n"
         "    subprocess.run(['tar', 'xzf', DATA_TAR, '-C', os.path.dirname(DATA_ROOT)], check=True)\n"
         "m = pd.read_csv(f'{DATA_ROOT}/outputs/frame_balanced.csv')\n"
         "print('frames', len(m), '| events', m.event_id.nunique(), '| frames/event', m.groupby('event_id').size().unique())\n"
         "print(m.drop_duplicates('event_id').groupby(['split', 'class']).size().unstack())\n"
         "print('missing images:', sum(not os.path.exists(f'{DATA_ROOT}/{p}') for p in m.frame_path))\n"
         "print('YOLO CSV:', os.path.exists(os.environ['YOLO_PLAYER_FILE']), '| CPU cores:', os.cpu_count())\n"
         "if CACHE_TAR:\n"
         "    subprocess.run(['tar', 'xzf', CACHE_TAR, '-C', RESULTS, '--strip-components=1'], check=True)\n"
         "    print('CACHE MODE: precomputed homographies ->', sorted(os.listdir(RESULTS)))"),
    md("## B1. Fully Classical (no deep learning) — reported result\nClassical player detection → 2 homography passes → top-5 SVM probability ensemble."),
    code(src(18)),
    md("## B2. Classical Calibration + YOLO — reported result"),
    code(src(20)),
    md("## B3. Feature-group ablation\nimage only / pitch-space only / both — identical protocol (repeated 5×3 CV on train+val → test once)."),
    code(src(22)),
    md(src(23).replace("## 8. [v2]", "## B4.").replace("3–4장을", "B1–B2를")),
    code(src(24)),
    md(src(25).replace("## 9. [v2]", "## B5.").replace("8장과", "B4와")),
    code(src(26)),
    md("## B6. Results summary"),
    code(src(29)),
    code(src(27)),
    md("## B7. Homography visualisation\nCyan: soccer pitch model projected with the estimated H. Red: detected Hough lines."),
    code(src(31)),
    md("## B8. Best-model figures\n"
       "Best model = Classical Calibration + YOLO, pitch-space + image features (results of B2).\n"
       "- **Corner / Free kick / Penalty**: 3 representative test events each (correct, p ≥ 0.7, best-aligned homography)\n"
       "- **best3**: the top event of each class · **confusion_matrix**: test set\n\n"
       "Left: frame + pitch model projected with H (cyan) + YOLO foot points (yellow). "
       "Right: players in pitch coordinates (H⁻¹, colour = time before the kick) + camera footprint."),
    code("!python \"{CODE_DIR}/visualize_best.py\" --work-dir \"{WORK_DIR}\"\n"
         "from IPython.display import Image, display\n"
         "for name in ['best3', 'Corner', 'Free_kick', 'Penalty', 'confusion_matrix']:\n"
         "    print(name); display(Image(f'{WORK_DIR}/figures/{name}.png'))"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), indent=1, ensure_ascii=False)
print("written", OUT, len(cells), "cells")
