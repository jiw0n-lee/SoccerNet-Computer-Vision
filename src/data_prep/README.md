# Data preparation (run once)

| script | output |
|---|---|
| `build_dataset.py` | SoccerNet labels + 224p videos → 4 frames per event (ffmpeg, same timing as the original extraction) → `outputs/frame_balanced.csv` (+ optional CCBV columns for the baselines) |
| `run_yolo_players.py` | YOLO person detection once → `outputs/player_bottom_centers_yolo.csv` |

The events are the fixed list `data/balanced_events.csv`. After these two steps the folder is packed into
`soccernet_balanced_4frames_with_yolo.tar.gz`; every later run only reads that package.
