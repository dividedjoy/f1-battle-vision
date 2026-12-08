"""Offline tool: OWLv2 finds the cars, a fine-tuned YOLO names their team — does the hybrid beat both parents?

OWLv2 is the better car finder on unseen seasons; YOLO is the better team classifier on similar liveries
(eval_cross_season_end_to_end.py). For every OWLv2 box (threshold 0.01, NMS 0.3, top 50, as in the
zero-shot evaluation) the team comes from YOLO in one of two ways:
  * match: YOLO on the whole image once; the team of its highest-confidence box with IoU >= 0.5;
  * crop:  YOLO on the box cropped with 10 % padding; the team of its highest-confidence box with
           IoU >= 0.3 to the OWLv2 box inside the crop (the car is bigger there, so YOLO misses less).
No YOLO answer -> CLIP's team (the zero-shot pipeline's own answer). Box score = OWLv2 score x team score.
Scored with the same AP code as the other evaluations; car AP is OWLv2's by construction.
Usage: python training/eval_owlv2_yolo_hybrid.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt [--data-root DIR]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_paths import data_root  # noqa: E402
data_root()                                        # consume --data-root before argv is hidden below
_argv, sys.argv = sys.argv, sys.argv[:1]          # the imported evaluations read optional args at import
from eval_cross_season_end_to_end import SETS, ground_truth, score  # noqa: E402
from eval_zero_shot_detection import iou, load_ground_truth, zero_shot_predictions  # noqa: E402
sys.argv = _argv

from ultralytics import YOLO  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PAD, BATCH = 0.10, 32


def owl_boxes(zs_preds):
    """zero-shot predictions -> {image: [(box, owl score, clip team, clip prob)]}"""
    out = {}
    for path, c, s, box, owl in zs_preds:
        out.setdefault(path, []).append((box, owl, c, s / max(owl, 1e-9)))
    return out


def team_by_match(model, owl):
    """Team of each OWLv2 box from one whole-image YOLO pass per image.

    Args:
        model: YOLO model; owl: owl_boxes output {image: [(box, owl score, clip team, clip prob)]}.

    Returns:
        {(image, box index): (team index, confidence) of the highest-confidence YOLO box with
        IoU >= 0.5, or None}."""
    teams = {}
    for path, boxes in owl.items():
        r = model.predict(path, imgsz=640, conf=0.001, iou=0.7, max_det=300, verbose=False, device=DEVICE)[0]
        pb, pc, ps = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
        for k, (box, *_ ) in enumerate(boxes):
            best = None
            if len(pb):
                ov = iou(box, pb)
                ok = np.where(ov >= 0.5)[0]
                if len(ok):
                    j = ok[ps[ok].argmax()]
                    best = (int(pc[j]), float(ps[j]))
            teams[(path, k)] = best
    return teams


def team_by_crop(model, owl):
    """Team of each OWLv2 box from YOLO run on the box cropped with PAD padding (batched).

    Args:
        model: YOLO model; owl: owl_boxes output {image: [(box, owl score, clip team, clip prob)]}.

    Returns:
        {(image, box index): (team index, confidence) of the highest-confidence YOLO box with
        IoU >= 0.3 to the OWLv2 box inside the crop, or None (also for crops under 4 px)}."""
    jobs = []                                   # (key, crop BGR, OWL box in crop coordinates)
    for path, boxes in owl.items():
        img = cv2.imread(path)
        h, w = img.shape[:2]
        for k, (box, *_ ) in enumerate(boxes):
            x1, y1, x2, y2 = box
            px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
            cx1, cy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
            cx2, cy2 = int(min(w, x2 + px)), int(min(h, y2 + py))
            if cx2 - cx1 < 4 or cy2 - cy1 < 4:
                jobs.append(((path, k), None, None))
                continue
            jobs.append(((path, k), img[cy1:cy2, cx1:cx2], np.array([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1])))
    teams = {}
    valid = [j for j in jobs if j[1] is not None]
    teams.update({key: None for key, crop, _ in jobs if crop is None})
    for i in range(0, len(valid), BATCH):
        chunk = valid[i:i + BATCH]
        results = model.predict([c for _, c, _ in chunk], imgsz=640, conf=0.01, iou=0.7, verbose=False, device=DEVICE)
        for (key, _, inner), r in zip(chunk, results):
            pb, pc, ps = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()
            best = None
            if len(pb):
                ok = np.where(iou(inner, pb) >= 0.3)[0]
                if len(ok):
                    j = ok[ps[ok].argmax()]
                    best = (int(pc[j]), float(ps[j]))
            teams[key] = best
    return teams


def hybrid(owl, teams):
    """Combine OWLv2 boxes with YOLO teams, falling back to CLIP's team where YOLO gave none.

    Args:
        owl: owl_boxes output; teams: team_by_match or team_by_crop output.

    Returns:
        (preds as (image, team, owl score x team score, box, owl score), share of boxes that fell
        back to CLIP, 3 decimals)."""
    preds, fallback, total = [], 0, 0
    for path, boxes in owl.items():
        for k, (box, owl_score, clip_c, clip_p) in enumerate(boxes):
            total += 1
            t = teams[(path, k)]
            if t is None:
                fallback += 1
                c, p = clip_c, clip_p
            else:
                c, p = t
            preds.append((path, c, owl_score * p, box, owl_score))
    return preds, round(fallback / max(total, 1), 3)


if __name__ == "__main__":
    yolos = {"yolo_gp": YOLO(sys.argv[1]), "yolo_random": YOLO(sys.argv[2])}
    austria_images, austria_gts = load_ground_truth()
    datasets = {"austria_2025_gp_test": (austria_gts, ["yolo_gp"])}   # yolo_random trained on Austria frames
    for name, spec in SETS.items():
        datasets[name] = (ground_truth(spec), list(yolos))
    report = {}
    for set_name, (gts, model_keys) in datasets.items():
        zs = zero_shot_predictions(list(gts))
        owl = owl_boxes(zs)
        row = {"images": len(gts), "owlv2_clip": score(zs, gts)}
        for key in model_keys:
            for how, fn in (("match", team_by_match), ("crop", team_by_crop)):
                preds, fb = hybrid(owl, fn(yolos[key], owl))
                row[f"owlv2_{key}_{how}"] = {**score(preds, gts), "clip_fallback_share": fb}
        report[set_name] = row
        print("\n" + set_name, json.dumps({k: (v if not isinstance(v, dict) else {m: v.get(m) for m in ("car_AP50", "team_mAP50", "team_mAP50_big4", "clip_fallback_share")})
                                          for k, v in row.items()}), flush=True)
    out = os.path.join(ROOT, "runs", "eval_owlv2_yolo_hybrid.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
