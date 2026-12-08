"""Offline tool: detection mAP of the zero-shot baseline vs the fine-tuned YOLO on the held-out race.

Both models are scored by the same AP code (IoU 0.5, all-point interpolated precision-recall):
  * class-agnostic AP: every box is just "car" (pure detection ability);
  * 10-team mAP: YOLO's team classes vs the zero-shot pipeline (OWLv2 boxes, team = CLIP argmax
    on the crop, score = OWLv2 score x CLIP probability).
Usage: python training/eval_zero_shot_detection.py runs/yolo11s_2025/weights/best.pt [imgsz] [--data-root DIR]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor
from ultralytics import YOLO

from data_paths import data_path  # noqa: E402  (reads --data-root; see data_paths.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = data_path("f1_2025_gpsplit", "test", "images")
TEAMS = ["alpine", "astonmartin", "ferrari", "haas", "kick", "mclaren", "mercedes", "racingbulls", "redbull", "williams"]
PROMPTS = {
    "alpine": "a blue and pink Alpine Formula 1 car", "astonmartin": "a dark green Aston Martin Formula 1 car",
    "ferrari": "a red Ferrari Formula 1 car", "haas": "a white, black and red Haas Formula 1 car",
    "kick": "a neon green and black Kick Sauber Formula 1 car", "mclaren": "a papaya orange and black McLaren Formula 1 car",
    "mercedes": "a black and silver Mercedes Formula 1 car", "racingbulls": "a white and blue Racing Bulls Formula 1 car",
    "redbull": "a dark navy blue Red Bull Racing Formula 1 car", "williams": "a dark blue Williams Formula 1 car",
}
IMGSZ = int(sys.argv[2]) if len(sys.argv) > 2 else 640
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def iou(a, b):
    """IoU of one box a [4] against boxes b [n, 4] (xyxy); returns [n]."""
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def average_precision(preds, gts, cls):
    """preds: list of (image, cls, score, box); gts: {image: [(cls, box)]}; cls=None = class-agnostic."""
    gt = {im: np.array([b for c, b in v if cls is None or c == cls]).reshape(-1, 4) for im, v in gts.items()}
    n_gt = sum(len(v) for v in gt.values())
    if n_gt == 0:
        return float("nan")
    used = {im: np.zeros(len(v), bool) for im, v in gt.items()}
    tp = []
    for im, c, score, box in sorted((p for p in preds if cls is None or p[1] == cls), key=lambda p: -p[2]):
        g = gt[im]
        hit = False
        if len(g):
            ov = iou(box, g)
            ov[used[im]] = 0
            j = int(ov.argmax())
            if ov[j] >= 0.5:
                used[im][j] = hit = True
        tp.append(hit)
    tp = np.array(tp, float)
    recall = np.concatenate([[0], np.cumsum(tp) / n_gt, [1]])
    precision = np.concatenate([[1], np.cumsum(tp) / np.maximum(np.arange(1, len(tp) + 1), 1), [0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def load_ground_truth():
    """Read the held-out test images and their YOLO labels.

    Returns:
        (sorted image paths, {image: [(class id, box xyxy pixels)]})."""
    # only image files: training with cache="disk" leaves .npy files next to the images
    gts, images = {}, sorted(p for p in glob.glob(os.path.join(TEST, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png")))
    for path in images:
        h, w = cv2.imread(path).shape[:2]
        rows = []
        for line in open(path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"):
            v = line.split()
            if len(v) >= 5:
                cx, cy, bw, bh = map(float, v[1:5])
                rows.append((int(v[0]), np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])))
        gts[path] = rows
    return images, gts


def zero_shot_predictions(images):
    """Zero-shot predictions on each image: OWLv2 boxes, team = CLIP argmax on the crop.

    OWLv2 runs at threshold 0.01 with NMS 0.3 and the top 50 boxes; boxes under 2 px are dropped.

    Returns:
        list of (image, team index, OWLv2 score x CLIP probability, box xyxy, OWLv2 score)."""
    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble", use_fast=True)
    owl = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble", dtype=torch.float16).to(DEVICE).eval()
    clip, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip = clip.to(DEVICE).eval()
    with torch.no_grad():
        txt = clip.encode_text(open_clip.get_tokenizer("ViT-B-32")([PROMPTS[t] for t in TEAMS]).to(DEVICE))
        txt = txt / txt.norm(dim=-1, keepdim=True)
    preds = []
    for k, path in enumerate(images):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inputs = proc(text=[["a formula one race car"]], images=rgb, return_tensors="pt").to(DEVICE)
        inputs["pixel_values"] = inputs["pixel_values"].to(owl.dtype)
        with torch.no_grad():
            out = owl(**inputs)
        side = max(w, h)
        r = proc.post_process_grounded_object_detection(out, threshold=0.01, target_sizes=torch.tensor([[side, side]]))[0]
        boxes, scores = r["boxes"].float().cpu(), r["scores"].float().cpu()
        if len(boxes):
            keep = nms(boxes, scores, 0.3)[:50]
            boxes, scores = boxes[keep].numpy(), scores[keep].numpy()
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, w - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, h - 1)
            crops = [pre(rgb.crop(tuple(int(v) for v in b))) for b in boxes if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
            valid = [b for b in boxes if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
            vscores = [s for b, s in zip(boxes, scores) if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
            if crops:
                with torch.no_grad():
                    f = clip.encode_image(torch.stack(crops).to(DEVICE))
                    f = f / f.norm(dim=-1, keepdim=True)
                    probs = (100 * f @ txt.T).softmax(-1).cpu().numpy()
                for b, s, p in zip(valid, vscores, probs):
                    c = int(p.argmax())
                    preds.append((path, c, float(s) * float(p[c]), b, float(s)))
        print(f"zero-shot {k + 1}/{len(images)}", end="\r", flush=True)
    return preds


def yolo_predictions(images, weights):
    """YOLO predictions on each image (conf 0.001, NMS IoU 0.7, up to 100 boxes).

    Returns:
        list of (image, team index, confidence, box xyxy, confidence)."""
    model, preds = YOLO(weights), []
    for path in images:
        r = model.predict(path, imgsz=IMGSZ, conf=0.001, iou=0.7, max_det=100, verbose=False, device=DEVICE)[0]
        for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
            preds.append((path, int(c), float(s), b, float(s)))
    return preds


if __name__ == "__main__":
    images, gts = load_ground_truth()
    report = {}
    for name, preds in (("yolo11s_finetuned", yolo_predictions(images, sys.argv[1])),
                        ("owlv2_clip_zero_shot", zero_shot_predictions(images))):
        agnostic = [(im, 0, det_score, b) for im, _, _, b, det_score in preds]
        per_team = {TEAMS[c]: average_precision([(im, cc, s, b) for im, cc, s, b, _ in preds], gts, c) for c in range(len(TEAMS))}
        report[name] = {"car_AP50_class_agnostic": average_precision(agnostic, gts, None),
                        "team_mAP50": float(np.nanmean(list(per_team.values()))), "team_AP50": per_team}
    out = os.path.join(ROOT, "runs", "eval_zero_shot_detection.json")
    json.dump(report, open(out, "w"), indent=2)
    print("\n" + json.dumps(report, indent=2))
