# Data

## Source

Broadcast videos and set-piece annotations come from **SoccerNet** (action spotting labels:
Corner, Penalty, Direct free-kick, Indirect free-kick).
SoccerNet videos are distributed under an NDA, so **the frames are not included in this repository**.
Request access at https://www.soccer-net.org and rebuild the package, or use the package you were given
(`soccernet_balanced_4frames_with_yolo.tar.gz`).

## Dataset used in this project

| | |
|---|---|
| Events | 519 (balanced: 173 per class) |
| Classes | Corner, Free kick (= Direct 44 + Indirect 129 events), Penalty |
| Frames per event | 4, sampled before the kick at −2.0, −1.5, −1.0, −0.5 s (2 fps) |
| Total frames | 2,076 (398 × 224 px JPEG) |
| Games | 148 games, 6 competitions (La Liga, UCL, Serie A, EPL, Ligue 1, Bundesliga) |
| Filter | only events whose annotation visibility is `visible` |

Split (event level, fixed in the manifest; never re-shuffled):

| split | Corner | Free kick | Penalty | total |
|---|---|---|---|---|
| train | 121 | 121 | 121 | 363 |
| val | 27 | 27 | 27 | 81 |
| test | 25 | 25 | 25 | 75 |

## Files in this folder

| file | content |
|---|---|
| `balanced_events.csv` | the 519 events (event_id, game, half, gameTime, position, label, class, split, team, visibility) — fixed list used to rebuild the package |
| `player_bottom_centers_yolo.csv` | YOLO foot points for the 2,076 frames (extracted once) |

## How the package is built (once)

`src/data_prep/build_dataset.py` (also Part A of the notebook):
1. SoccerNet `Labels-v2.json` → match the events of `balanced_events.csv` by (game, half, position, label)
2. per game-half: 224p video → `ffmpeg -ss t−4 -t 4 -vf fps=10` → keep frames 21/26/31/36 (−2.0/−1.5/−1.0/−0.5 s)
   (rebuilt frames match the packaged ones at PSNR ≈ 45 dB; OpenCV seeking picked a different frame for ~29 % of frames)
3. *(optional)* CCBV calibration columns for the deep-learning baselines
4. `src/data_prep/run_yolo_players.py` → YOLO foot points
5. `tar czf soccernet_balanced_4frames_with_yolo.tar.gz soccernet_balanced_4frames/`

Selection rule behind `balanced_events.csv`: visible events only; all 173 penalties; Corner and Free kick randomly
down-sampled inside each official SoccerNet split to the penalty count. The seed was not recorded, hence the fixed list.

## Package layout

```
soccernet_balanced_4frames/            <- PROJECT_ROOT
├── outputs/
│   ├── frame_balanced.csv                 # manifest: one row per frame (2,076 rows)
│   └── player_bottom_centers_yolo.csv     # cached YOLO player foot points (same file as data/ here)
└── extracted_frames/
    └── {train,val,test}/{Corner,Free kick,Penalty}/<event_id>/frame_XXX.jpg   # 4 jpgs per event
```

### `outputs/frame_balanced.csv` (manifest)

| column | used by this code | meaning |
|---|---|---|
| `event_id` | ✅ | event identifier (`all_event_000122`) |
| `class` | ✅ | label: Corner / Free kick / Penalty |
| `split` | ✅ | train / val / test |
| `relative_time` | ✅ | −2.0, −1.5, −1.0, −0.5 (s before the kick) |
| `frame_path` | ✅ | jpg path relative to `PROJECT_ROOT` |
| `game, label, gameTime, position, team, visibility, half, event_sec` | – | SoccerNet metadata (`label` keeps Direct/Indirect) |
| `calib_*` (`calib_h0..h8`, `calib_confidence`, …) | ❌ **never read** | homography predicted by a pretrained deep calibration model (CCBV); only used by the deep-learning baselines, not by this repository |

The pipeline keeps only the five ✅ columns right after loading the manifest.

### `data/player_bottom_centers_yolo.csv` (in this repo, 20,790 rows)

YOLO person detections for all 2,076 frames (`yolo26n.pt`, class person, conf ≥ 0.15, imgsz 640),
produced once by `src/data_prep/run_yolo_players.py` and cached.

| column | meaning |
|---|---|
| `event_id`, `relative_time` | frame key |
| `image_width`, `image_height` | 398, 224 |
| `bottom_x`, `bottom_y` | foot point = bottom-centre of the box (pixels) |
| `det_conf` | detection confidence (features use ≥ 0.3) |

Used only by **Classical Calibration + YOLO**. The **Fully Classical** method detects players itself
(`src/pure_classical/classical_players.py`) and does not need this file.

## Generated files (not in git)

Written to `$PURE_RESULTS` by the code:

| file | content |
|---|---|
| `<tag>/candidates.pkl` | per frame: detected lines, ellipses, top-K homography candidates with score terms |
| `<tag>/geometry_config.json` | parameters of that homography run |
| `classical_players_cp_nosplit.csv` | classical player foot points (same schema as the YOLO CSV) |
| `<tag>/classify_*/` | event features, metrics, test predictions |
| `final_summary_*.json`, `final_ablation_feature_groups.csv` | reported numbers |
| `sift/` | ablation: SIFT inter-frame propagation |
