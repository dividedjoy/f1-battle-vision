"""Still-image gap vs. OpenF1 on the 8 telemetry clips (needs the clip videos in <data root>/clips, see data_paths.py).

Every `--step`-th frame is downscaled to 1280 px (as in the web app) and run through YOLO; only frames
where exactly two cars are detected are scored, so the pair is unambiguous. The single-image centre
distance (molecules/measure_photo_distances) is compared with the telemetry straight-line distance
`xy_dist_m`. Writes runs/eval_still_gap.json.

    .venv/bin/python training/eval_still_gap_vs_telemetry.py [--model yolo_gp] [--step 5] [--frames-csv runs/still_gap_frames.csv]
"""
import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))

import cv2
import numpy as np

from atoms.detect_teams_in_photo_yolo import detect_teams_in_photo_yolo
from molecules.measure_photo_distances import measure_photo_distances
from orchestration import diplomat
from data_paths import data_root


def main():
    """Score the single-image centre distance against telemetry xy_dist_m on every clip.

    Reads <data root>/clips/*/*.mov with their *_gt.csv (one row per frame), prints per-clip MAE and
    writes overall and per-clip frames, MAE (m) and bias (m) to runs/eval_still_gap.json."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo_gp", choices=list(diplomat.YOLO_WEIGHTS))
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--data-root", default=data_root(), help="dataset folder (default <repo>/datasets)")
    ap.add_argument("--car-length", type=float, default=5.63)
    ap.add_argument("--frames-csv", help="also write every scored frame (clip, frame, predicted, true distance)")
    args = ap.parse_args()
    yolo = diplomat.load_yolo(args.model)
    per_clip, all_err, frame_rows = {}, [], []
    for mov in sorted(glob.glob(os.path.join(args.data_root, "clips", "*", "*.mov"))):
        name = os.path.basename(mov)[:-4]
        rows = list(csv.DictReader(open(mov[:-4] + "_gt.csv", encoding="utf-8-sig")))
        cap = cv2.VideoCapture(mov)
        i, errs = -1, []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % args.step or i >= len(rows) or not rows[i].get("xy_dist_m"):
                continue
            h, w = frame.shape[:2]
            s = min(1.0, 1280 / max(h, w))
            if s < 1.0:
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(frame[..., ::-1])
            dets, _ = detect_teams_in_photo_yolo(rgb, yolo["model"], yolo["device"], 0.25, yolo["imgsz"])
            if len(dets) != 2:
                continue
            run = {"key": args.model, "detections": dets}
            dist = measure_photo_distances([run], (rgb.shape[1], rgb.shape[0]), args.car_length)
            d = dist["runs"][0]["gaps"]["distance_m"][0, 1]
            if np.isfinite(d):
                errs.append(float(d) - float(rows[i]["xy_dist_m"]))
                frame_rows.append([name, i, round(float(d), 3), float(rows[i]["xy_dist_m"])])
        cap.release()
        errs = np.array(errs)
        per_clip[name] = {"frames": int(len(errs)),
                          "mae_m": round(float(np.mean(np.abs(errs))), 3) if len(errs) else None,
                          "bias_m": round(float(np.mean(errs)), 3) if len(errs) else None}
        print(f"{name:24s} n={len(errs):3d} MAE={per_clip[name]['mae_m']} m")
        all_err += list(errs)
    all_err = np.array(all_err)
    out = {"model": args.model, "step": args.step, "car_length_m": args.car_length,
           "frames": int(len(all_err)), "mae_m": round(float(np.mean(np.abs(all_err))), 3),
           "bias_m": round(float(np.mean(all_err)), 3), "per_clip": per_clip}
    print(f"ALL n={out['frames']} MAE={out['mae_m']} m")
    with open(os.path.join(ROOT, "runs", "eval_still_gap.json"), "w") as f:
        json.dump(out, f, indent=1)
    if args.frames_csv:
        with open(args.frames_csv, "w", newline="") as f:
            csv.writer(f).writerows([["clip", "frame", "pred_m", "truth_m"], *frame_rows])


if __name__ == "__main__":
    main()
