# F1 Battle Vision

Team recognition, speed and gap estimation from aerial Formula 1 footage (CS 5330 final project, Yinqi Cai and Pan Yao).

Given a short helicopter, drone or broadcast clip of two cars battling, the system finds every car and names its team (one of the ten 2025 teams), measures the **ground speed** of the two battling cars in km/h, and the **gap** between them in metres and seconds. It returns an annotated video, a speed/gap chart and a per-frame CSV. For a **single image** it returns boxes, teams and the distance between every pair of cars. Recognition is a YOLO11s detector fine-tuned on 2025 broadcast frames, compared against an OWLv2 + CLIP zero-shot baseline. Speed comes from geometry, not learning. Camera motion is removed with a ground-plane homography after masking static TV graphics. Each car's known length (5.63 m) sets the metric scale, and a Kalman/RTS smoother turns the chained ground displacements into speed. Main results (details in the final report, which is submitted separately and not part of this repository):

| | Result |
|---|---|
| Team mAP@0.5, held-out Austrian GP | 0.67 (YOLO11s) vs. 0.40 zero-shot, same evaluation code for both (0.70 with Ultralytics' validator) |
| Speed MAE vs. OpenF1, 8 clips | 34.0 km/h (time-gap MAE 0.062 s vs. official timing) |
| Single-image distance MAE, 427 frames | 2.52 m |
| Speed / gap on synthetic video with exact truth | 1–2 km/h / ≤ 0.05 m |

## 1. Setup

Tested with Python 3.13 on macOS (Apple M2 Pro, PyTorch MPS backend). CUDA and CPU work too; the device is picked automatically (`orchestration/diplomat.py`).

```bash
git clone https://github.com/dividedjoy/f1-battle-vision.git
cd f1-battle-vision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # versions pinned to the ones used for the report
brew install ffmpeg                      # or apt install ffmpeg; needed for video. tesseract only for new clip ground truth
python download_weights.py               # the two fine-tuned YOLO11s checkpoints (GitHub release v1.0, 19 MB each)
```

`download_weights.py` puts the checkpoints where the code expects them:
`runs/yolo11s_2025/weights/best.pt` (**YOLO-GP**, the main model) and `runs/yolo11s_2025_random/weights/best.pt` (**YOLO-Random**).
The zero-shot models (OWLv2 `google/owlv2-base-patch16-ensemble`, CLIP ViT-B/32 `laion2b_s34b_b79k`) download automatically on first use.

## 2. Inference on a folder of images (demo command)

```bash
python infer.py --input path/to/images --output outputs/demo
```

For every image this writes `<name>_annotated.jpg`, with boxes, team, confidence and the distance from each car to its nearest neighbour. For the whole folder it writes `detections.csv` (one row per car: team, confidence, box, pixels-per-metre) and `distances.csv` (one row per pair of cars: distance, along/lateral split). Options: `--model yolo_gp|yolo_random|zero_shot` (default `yolo_gp`), `--conf` (default 0.25 for YOLO, 0.20 for OWLv2), `--car-length` (default 5.63 m). Distances are only meaningful for views from above or the side.

**Video:**

```bash
python tests/run_cli.py path/to/clip.mov 15 yolo_gp      # clip, max seconds, models (comma list), [homography|local_flow]
python app.py                                            # web app at http://127.0.0.1:7860 (PORT=7861 to change)
```

`run_cli.py` writes the annotated video, chart and per-frame CSV to `outputs/run_<time>/<model>/`. The web app does the same for an uploaded clip or photo. It also compares all three models side by side, lets you pick the pair of cars, and scores a run against an uploaded ground-truth CSV. Its interface labels are in Chinese and English. The interface uses the Formula1 display fonts in `ui/fonts/` and falls back to system fonts if they are missing.

Best inputs: 2025 daylight footage with regular liveries, cars at least about 40 px long, and high aerial shots of a two-car battle. Night races, onboard cameras and one-off liveries are out of scope.

## 3. Data

No dataset images or videos are in the repository. All commands in this README are run from the repository root; the evaluation scripts in `training/` find the data in `datasets/` next to the code wherever they are started from, or in another folder given with `--data-root DIR` (`training/data_paths.py`).

Download the Roboflow exports in **YOLOv8** format and unzip them into `datasets/`:

| Folder | Dataset | Used for |
|---|---|---|
| `datasets/f1_2025` | [F1 Team Identifier v9](https://universe.roboflow.com/formula-1-driverteam-identifier/f1-team-identifier-jg6xz) (1,306 frames, 2025, CC BY 4.0) | training and testing |
| `datasets/f1_2021` | [f1-2021-cars v3](https://universe.roboflow.com/dev-drone-bhowmik/f1-2021-cars) (2021 TV frames, public domain) | cross-season test |
| `datasets/f1_2023` | [f1-car-2023 v7](https://universe.roboflow.com/f1detectionaiclass/f1-car-2023) (2023 press photos, CC BY 4.0) | cross-season test |

Then build the two splits:

```bash
python training/split_2025_by_gp.py datasets/f1_2025 datasets/f1_2025_gpsplit                  # leak-free: test = Austrian GP, val = Singapore window
python training/write_random_split_yaml.py datasets/f1_2025 datasets/f1_2025_random/data.yaml   # Roboflow's own random split (leaks)
python training/check_split_leakage.py datasets/f1_2025/train/images datasets/f1_2025/test/images  # 89 % of random test frames have a ±3 neighbour in train
```

**Telemetry clips.** `datasets/clips/` holds the ground truth for eight 2025 battle clips. Each clip has a per-frame `<clip>_gt.csv` (OpenF1 speed, position, gap and official interval, aligned to the video to about 10 ms) and the raw OpenF1 data in `openf1/`. `clips.csv` lists race, lap, drivers and the UTC time of frame 0. `datasets/clips/README.md` explains the columns and how to build the truth for a new clip (`datasets/telemetry/align_clip_to_timing.py`, `build_clip_gt.py`).

The trimmed videos themselves (F1TV screen recordings, 8 files, 216 MB) are not in the repository. Download [`f1bv_clip_videos.zip`](https://drive.google.com/file/d/18CMIlN3CZ4MmiLue0HLzswm89MR8oNap/view?usp=sharing) from Google Drive (for research and course use only) and unzip it into `datasets/clips/`:

```bash
unzip f1bv_clip_videos.zip -d datasets/clips/      # adds datasets/clips/<clip>/<clip>.mov next to each <clip>_gt.csv
# or from the command line: pip install gdown && gdown 18CMIlN3CZ4MmiLue0HLzswm89MR8oNap -O f1bv_clip_videos.zip
```

Each video must end up in the folder of its ground truth, for example `datasets/clips/2025_JPN_L43_NOR_PIA/2025_JPN_L43_NOR_PIA.mov`. Only the clip evaluations (Table III, Figs. 5–7) need them. To re-record a clip instead, `clips.csv` gives the race, lap, UTC time of frame 0 and which frames of the original recording were kept.

## 4. Training

```bash
python training/train_team_detector.py datasets/f1_2025_gpsplit/data.yaml yolo11s_2025            # YOLO-GP
python training/train_team_detector.py datasets/f1_2025_random/data.yaml yolo11s_2025_random      # YOLO-Random
```

Defaults are the reported settings: COCO-pretrained `yolo11s.pt`, 20 epochs, 640 px, batch 12, seed 0, hue and rotation augmentation off (livery colour is the team cue). Ultralytics' automatic optimiser picks AdamW with lr 7.14e-4. Weights go to `runs/<name>/weights/best.pt`. One run took about 75 min on an M2 Pro. MPS is not bit-deterministic, so a rerun gives close but not identical weights; use the released checkpoints to reproduce the numbers exactly. The training curves and arguments of the reported runs are in `runs/yolo11s_2025*/` (`results.csv`, `args.yaml`).

## 5. Reproducing the results in the report

Each script writes the JSON in `runs/` that the report's tables and figures are built from. The committed copies are the reported results. Table, figure and section numbers refer to the final report.

| Report | Command | Output |
|---|---|---|
| Table I, Sec. III-A (split leakage) | `python training/eval_split_comparison.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt` | `runs/eval_split_comparison.json` |
| Table II, Fig. 2b (detection vs. zero-shot) | `python training/eval_zero_shot_detection.py runs/yolo11s_2025/weights/best.pt` | `runs/eval_zero_shot_detection.json` |
| Per-box accuracy / macro-F1, Fig. 3 | `python training/eval_team_recognition.py runs/yolo11s_2025/weights/best.pt` | `runs/eval_report.json`, `runs/eval_test_austria/` |
| Table II, 2021 / 2023 rows | `python training/eval_cross_season_end_to_end.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt` | `runs/eval_cross_season_end_to_end.json` |
| Hybrid OWLv2 + YOLO | `python training/eval_owlv2_yolo_hybrid.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt` | `runs/eval_owlv2_yolo_hybrid.json` |
| Table III, Fig. 6 (final speed / gap / runtime) | `python training/eval_clips_vs_telemetry.py homography --out runs/eval_clips_main.json --save-dir runs/clips_main` | `runs/eval_clips_main.json`, `runs/clips_main/` |
| Fig. 5 (ablations) | `python training/eval_clips_vs_telemetry.py homography --box 1.0` (also `local_flow --box 1.0`, `homography_nomask --box 1.0`) | printed; collected in `runs/eval_clips_table1_final.json` |
| Fig. 7 (single-image distance) | `python training/eval_still_gap_vs_telemetry.py --frames-csv runs/still_gap_frames.csv` | `runs/eval_still_gap.json` |
| Synthetic check, Sec. III-C | `python tests/synthetic_geometry_check.py outputs/synthetic/syn.mp4 homography` | printed; videos in `outputs/synthetic/` |

The clip evaluations need the clip videos from Google Drive (Section 3). The two track IDs that were checked by hand (AZE L6, AZE L22) are pinned in `PAIRS` in `eval_clips_vs_telemetry.py`. The box-overshoot factor 6.45/5.63 (`BOX_OVERSHOOT`, `molecules/measure_battle.py`) and the single-image factor 1.0 (`molecules/measure_photo_distances.py`) were calibrated on these same clips; the report discusses this.

## 6. Repository layout

The code is layered: each layer calls only the one below it. Every atom is one self-contained function in its own file, and atom contracts are in `orchestration/atom_api.md`.

```
app.py, infer.py          L1 entry: web app; one-command image inference
download_weights.py       fetch the fine-tuned checkpoints
orchestration/            L2: commander.py (workflows), data_officer.py (validation, shaping),
                          diplomat.py (models, files, ffmpeg, web server)
molecules/                L3: track_cars*, identify_teams*, measure_battle (speed/gap), measure_photo_distances,
                          compare_photo_models, evaluate_against_truth, render_result, align_frame_truth
atoms/                    L4: detection (YOLO / OWLv2), CLIP team, tracking, overlay mask, ground homography,
                          local flow, car scale, content clock, kinematics (Kalman/RTS), drawing, plots
training/                 dataset splits, leakage check, YOLO training, every evaluation script (data_paths.py: --data-root)
tests/                    run_cli.py (video without the UI), synthetic_geometry_check.py (exact ground truth)
datasets/clips/           telemetry ground truth for the 8 evaluation clips (videos from Google Drive, Section 3)
datasets/telemetry/       building ground truth for new clips (OCR alignment to OpenF1)
runs/                     training curves and arguments, evaluation results (JSON / CSV); checkpoints via the release
ui/                       the web page
```

## 7. Method in brief

1. **Working copy.** The clip is downscaled to 1280 px and frozen (repeated) frames are dropped with `mpdecimate`, keeping original timestamps. For screen recordings, the content frame rate is recovered from the camera motion (`atoms/recover_content_clock.py`).
2. **Detection and tracking.** YOLO11s on every frame (or OWLv2 every 2nd frame, interpolated). Hungarian assignment on IoU with constant-velocity prediction; a lost track survives 12 frames. The team is a confidence-weighted vote over the track (YOLO) or CLIP over crops (baseline).
3. **Camera motion.** Static TV graphics are masked: pixels that are textured but never change (`atoms/estimate_static_overlay_mask.py`). Then one ground homography per frame pair: Shi–Tomasi corners around the pair with all cars masked, pyramidal LK with a forward–backward check, MAGSAC++, and a similarity fallback (`atoms/estimate_ground_motion.py`). Local optical flow per car is the ablation (`atoms/estimate_local_background_flow.py`).
4. **Scale.** The car is a rectangle along its direction of travel; inverting its box gives its length in pixels, which is divided by 5.63 m × 1.146 (box overshoot). Measurements are fused with a log-scale Kalman/RTS filter that uses the camera zoom as control input (`atoms/estimate_car_scale.py`).
5. **Speed and gap.** Ground displacements are chained into a position track, smoothed with a constant-acceleration Kalman/RTS filter, and speed = |v|. The separation uses the geometric mean of both scales; the gap is its projection on the direction of travel, and the time gap = gap ÷ trailing car's speed (`atoms/compute_battle_kinematics.py`).
6. **Single image.** The box aspect gives the heading under an assumed 2:1 top-down aspect; distance = centre separation ÷ the geometric mean of the scales (`atoms/estimate_photo_car_scale.py`, `atoms/measure_photo_gaps.py`).

Known limits: a car seen head-on or driving towards the camera gets no scale, only two cars are measured in a video, and speeds are in the clip's own time base (slow motion gives proportionally lower speeds).
