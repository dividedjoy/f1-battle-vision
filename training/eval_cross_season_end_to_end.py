"""Offline tool: end-to-end comparison on seasons no model was trained on — every method finds the cars itself.

eval_team_recognition.py / eval_split_comparison.py hand CLIP the ground-truth box, which skips detection
and favours the zero-shot baseline. Here all three run from the raw image and are scored with the same AP
code as eval_zero_shot_detection.py (IoU 0.5, all-point interpolation):
  * yolo_gp      = runs/yolo11s_2025        (GP split)
  * yolo_random  = runs/yolo11s_2025_random (Roboflow random split)
  * owlv2_clip   = OWLv2 boxes + CLIP team over all 10 2025 prompts (the deployed zero-shot pipeline)
Metrics: class-agnostic car AP50 (all cars, every team) and team AP50 over the teams that keep their name
in 2025 (2021 and 2023 Alfa Romeo / AlphaTauri boxes count as cars only), plus mAP over the big four.
Usage: python training/eval_cross_season_end_to_end.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt [--data-root DIR]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_paths import data_path, data_root  # noqa: E402
data_root()                                        # consume --data-root before argv is hidden below
_argv, sys.argv = sys.argv, sys.argv[:1]          # eval_zero_shot_detection reads an optional imgsz from argv at import
from eval_zero_shot_detection import TEAMS, average_precision, yolo_predictions, zero_shot_predictions  # noqa: E402
sys.argv = _argv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TO_2025 = {"Alpine": "alpine", "Aston Martin": "astonmartin", "Ferarri": "ferrari", "Ferrari": "ferrari", "Haas": "haas",
           "McLaren": "mclaren", "Mclaren": "mclaren", "Mercedes": "mercedes", "Red Bull": "redbull", "Williams": "williams"}
BIG4 = ["ferrari", "mclaren", "mercedes", "redbull"]
SETS = {
    "season_2021_tv": {"dirs": ["f1_2021/valid/images"],
                       "names": ['Alfa Romeo', 'Alpha Tauri', 'Alpine', 'Aston Martin', 'Ferarri', 'Haas', 'McLaren', 'Mercedes', 'Red Bull', 'Williams']},
    "season_2023_press": {"dirs": ["f1_2023/valid/images", "f1_2023/test/images"],
                          "names": ['Alfa Romeo', 'Alphatauri', 'Alpine', 'Aston Martin', 'Ferarri', 'Haas', 'Mclaren', 'Mercedes', 'Red Bull', 'Williams']},
}


def ground_truth(spec):
    """{image: [(2025 team index or -1, xyxy)]}; -1 = a car whose team has no 2025 namesake."""
    gts = {}
    for d in spec["dirs"]:
        for path in sorted(p for p in glob.glob(data_path(d, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))):
            h, w = cv2.imread(path).shape[:2]
            rows = []
            for line in open(path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"):
                v = line.split()
                if len(v) >= 5:
                    cx, cy, bw, bh = map(float, v[1:5])
                    team = TO_2025.get(spec["names"][int(v[0])])
                    rows.append((TEAMS.index(team) if team else -1,
                                 np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])))
            gts[path] = rows
    return gts


def score(preds, gts):
    """AP50 metrics of one method's predictions against the ground truth.

    Args:
        preds: list of (image, team index, team score, box xyxy, detection score).
        gts: ground_truth output {image: [(team index or -1, box)]}.

    Returns:
        {"car_AP50" (class-agnostic, ranked by detection score), "team_mAP50" (mean over teams present
        in gts), "team_mAP50_big4", "team_AP50": {team: AP}}, rounded to 4 decimals."""
    agnostic = [(im, 0, det_score, b) for im, _, _, b, det_score in preds]
    team_preds = [(im, c, s, b) for im, c, s, b, _ in preds]
    present = sorted({c for rows in gts.values() for c, _ in rows if c >= 0})
    per_team = {TEAMS[c]: round(average_precision(team_preds, gts, c), 4) for c in present}
    return {"car_AP50": round(average_precision(agnostic, gts, None), 4),
            "team_mAP50": round(float(np.mean(list(per_team.values()))), 4),
            "team_mAP50_big4": round(float(np.mean([per_team[t] for t in BIG4 if t in per_team])), 4),
            "team_AP50": per_team}


if __name__ == "__main__":
    report = {}
    for set_name, spec in SETS.items():
        gts = ground_truth(spec)
        images = list(gts)
        report[set_name] = {"images": len(images), "cars": sum(len(v) for v in gts.values()),
                            "yolo_gp": score(yolo_predictions(images, sys.argv[1]), gts),
                            "yolo_random": score(yolo_predictions(images, sys.argv[2]), gts),
                            "owlv2_clip": score(zero_shot_predictions(images), gts)}
        print("\n" + set_name, json.dumps({k: v if not isinstance(v, dict) else {m: v[m] for m in ("car_AP50", "team_mAP50", "team_mAP50_big4")}
                                          for k, v in report[set_name].items()}), flush=True)
    out = os.path.join(ROOT, "runs", "eval_cross_season_end_to_end.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
