"""Offline tool: evaluate team recognition of the fine-tuned YOLO against the CLIP zero-shot baseline.

1. Detection on the held-out test GP: mAP@0.5, mAP@0.5:0.95, per-team AP@0.5 (ultralytics val).
2. Team recognition per ground-truth box: YOLO = class of the best-IoU prediction (IoU >= 0.5,
   otherwise "missed", counted wrong); CLIP = zero-shot on the ground-truth crop itself (it is
   handed the box, so this setting favours CLIP). Accuracy and macro-F1 over the 10 teams.
3. Cross-season: the same per-box protocol on 2021 frames, four big teams only.
Usage: python training/eval_team_recognition.py runs/yolo11s_2025/weights/best.pt [imgsz, same as training] [--data-root DIR]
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
from ultralytics import YOLO

from data_paths import data_path  # noqa: E402  (reads --data-root; see data_paths.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_2025 = data_path("f1_2025_gpsplit")
CROSS_2021 = data_path("f1_2021", "valid")     # clean, un-augmented 2021 frames
TEAMS = ["alpine", "astonmartin", "ferrari", "haas", "kick", "mclaren", "mercedes", "racingbulls", "redbull", "williams"]
NAMES_2021 = ['Alfa Romeo', 'Alpha Tauri', 'Alpine', 'Aston Martin', 'Ferarri', 'Haas', 'McLaren', 'Mercedes', 'Red Bull', 'Williams']
BIG4_2021 = {"Ferarri": "ferrari", "McLaren": "mclaren", "Mercedes": "mercedes", "Red Bull": "redbull"}
PROMPTS = {  # 2025 liveries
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


def ground_truth(image_dir, names, keep):
    """Yield (path, image BGR, [(team label, box xyxy pixels)]) for every image with a kept class.

    Args:
        image_dir: image folder (YOLO labels in the sibling labels/ folder).
        names: dataset class names by class id; keep: {dataset name: team label} of classes to keep."""
    for path in sorted(p for p in glob.glob(os.path.join(image_dir, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        label = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        boxes = []
        for line in open(label):
            v = line.split()
            if len(v) >= 5 and names[int(v[0])] in keep:
                cx, cy, bw, bh = map(float, v[1:5])
                boxes.append((keep[names[int(v[0])]], np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])))
        if boxes:
            yield path, img, boxes


def macro_f1(truth, pred, labels):
    """Macro-averaged F1 over `labels` that occur in `truth`."""
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        if tp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def per_box(model, clip, image_dir, names, keep, labels, yolo_to_label):
    """Per ground-truth box team accuracy of the YOLO model and of CLIP zero-shot on one folder.

    Args:
        model: YOLO model; clip: (clip_model, preprocess, normalised text features of `labels`).
        image_dir, names, keep: as for ground_truth; labels: team labels for macro-F1 and CLIP.
        yolo_to_label: maps a YOLO team class to an evaluation label.

    Returns:
        {"boxes", "yolo": {"accuracy", "macro_f1", "missed"}, "clip_zero_shot": {"accuracy", "macro_f1"}}."""
    clip_model, preprocess, text = clip
    truth, yolo_pred, clip_pred = [], [], []
    for path, img, boxes in ground_truth(image_dir, names, keep):
        r = model.predict(img, imgsz=IMGSZ, conf=0.25, verbose=False, device=DEVICE)[0]
        pb, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
        crops = []
        for team, box in boxes:
            truth.append(team)
            if len(pb):
                ov = iou(box, pb)
                yolo_pred.append(yolo_to_label(TEAMS[pc[ov.argmax()]]) if ov.max() >= 0.5 else "missed")
            else:
                yolo_pred.append("missed")
            x1, y1, x2, y2 = box.astype(int)
            crops.append(preprocess(Image.fromarray(cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2RGB))))
        with torch.no_grad():
            f = clip_model.encode_image(torch.stack(crops).to(DEVICE))
            f = f / f.norm(dim=-1, keepdim=True)
            clip_pred += [labels[i] for i in (f @ text.T).argmax(-1).cpu().tolist()]
    acc = lambda p: float(np.mean([a == b for a, b in zip(truth, p)]))
    return {"boxes": len(truth),
            "yolo": {"accuracy": acc(yolo_pred), "macro_f1": macro_f1(truth, yolo_pred, labels),
                     "missed": yolo_pred.count("missed")},
            "clip_zero_shot": {"accuracy": acc(clip_pred), "macro_f1": macro_f1(truth, clip_pred, labels)}}


def clip_for(labels):
    """Load CLIP ViT-B-32 and encode the prompts of `labels`.

    Returns:
        (model, preprocess, L2-normalised text features [len(labels), D])."""
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(DEVICE).eval()
    with torch.no_grad():
        t = model.encode_text(open_clip.get_tokenizer("ViT-B-32")([PROMPTS[l] for l in labels]).to(DEVICE))
    return model, preprocess, t / t.norm(dim=-1, keepdim=True)


if __name__ == "__main__":
    model = YOLO(sys.argv[1])
    report = {}
    m = model.val(data=os.path.join(TEST_2025, "data.yaml"), split="test", imgsz=IMGSZ, batch=8, device=DEVICE,
                  plots=True, project=os.path.join(ROOT, "runs"), name="eval_test_austria", exist_ok=True, verbose=False)
    report["detection_test_austria"] = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                                        "AP50_per_team": {TEAMS[c]: float(ap) for c, ap in zip(m.box.ap_class_index, m.box.ap50)}}
    report["team_per_box_test_austria"] = per_box(model, clip_for(TEAMS), os.path.join(TEST_2025, "test/images"),
                                                  TEAMS, {t: t for t in TEAMS}, TEAMS, lambda t: t)
    big4 = ["ferrari", "mclaren", "mercedes", "redbull"]
    report["team_per_box_cross_season_2021_big4"] = per_box(
        model, clip_for(big4), os.path.join(CROSS_2021, "images"), NAMES_2021, BIG4_2021, big4,
        lambda t: t if t in big4 else "other team")
    out = os.path.join(ROOT, "runs", "eval_report.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
