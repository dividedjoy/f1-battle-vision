"""Offline tool: does training on Roboflow's random split give a better model, or only a better score?

Compares two YOLO checkpoints trained on the same 2025 images with different splits:
  gp     = runs/yolo11s_2025         (test = whole Austrian GP, never seen in training)
  random = runs/yolo11s_2025_random  (Roboflow's own random split of the same frames)

Test sets, and who has seen what:
  1. random test (121 frames, Roboflow split): the random model saw neighbouring frames of the same
     videos; the GP model trained on the non-Austrian ones outright.            -> leaky for both
  2. Austrian GP (146 frames, GP split test): never seen by gp; most frames are in random's train.
  3. 2021 season, big-4 teams (TV frames, Roboflow f1-2021-cars valid)          -> unseen by both
  4. 2023 season, 8 teams that exist in 2025 (press photos, f1-car-2023 valid+test, un-augmented)
                                                                                -> unseen by both
1-2: ultralytics mAP. 3-4: per ground-truth box team accuracy (as eval_team_recognition.py:
YOLO = class of best-IoU prediction at IoU>=0.5, else "missed"; CLIP zero-shot is handed the GT crop).
Usage: python training/eval_split_comparison.py runs/yolo11s_2025/weights/best.pt runs/yolo11s_2025_random/weights/best.pt [--data-root DIR]
"""
import collections
import glob
import json
import os
import re
import sys

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image
from ultralytics import YOLO

from data_paths import data_path  # noqa: E402  (reads --data-root; see data_paths.py)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMGSZ = 640
TEAMS = ["alpine", "astonmartin", "ferrari", "haas", "kick", "mclaren", "mercedes", "racingbulls", "redbull", "williams"]
PROMPTS = {  # 2025 liveries, same as the other evaluations
    "alpine": "a blue and pink Alpine Formula 1 car", "astonmartin": "a dark green Aston Martin Formula 1 car",
    "ferrari": "a red Ferrari Formula 1 car", "haas": "a white, black and red Haas Formula 1 car",
    "kick": "a neon green and black Kick Sauber Formula 1 car", "mclaren": "a papaya orange and black McLaren Formula 1 car",
    "mercedes": "a black and silver Mercedes Formula 1 car", "racingbulls": "a white and blue Racing Bulls Formula 1 car",
    "redbull": "a dark navy blue Red Bull Racing Formula 1 car", "williams": "a dark blue Williams Formula 1 car",
}
CROSS = {
    "cross_season_2021_big4_tv": {
        "dirs": ["f1_2021/valid/images"],
        "names": ['Alfa Romeo', 'Alpha Tauri', 'Alpine', 'Aston Martin', 'Ferarri', 'Haas', 'McLaren', 'Mercedes', 'Red Bull', 'Williams'],
        "keep": {"Ferarri": "ferrari", "McLaren": "mclaren", "Mercedes": "mercedes", "Red Bull": "redbull"}},
    "cross_season_2023_8teams_press": {
        "dirs": ["f1_2023/valid/images", "f1_2023/test/images"],
        "names": ['Alfa Romeo', 'Alphatauri', 'Alpine', 'Aston Martin', 'Ferarri', 'Haas', 'Mclaren', 'Mercedes', 'Red Bull', 'Williams'],
        "keep": {"Alpine": "alpine", "Aston Martin": "astonmartin", "Ferarri": "ferrari", "Haas": "haas",
                 "Mclaren": "mclaren", "Mercedes": "mercedes", "Red Bull": "redbull", "Williams": "williams"}},
}


def iou(a, b):
    """IoU of one box a [4] against boxes b [n, 4] (xyxy); returns [n]."""
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter + 1e-9)


def frame_key(name):
    """(video, frame number) from a Roboflow file name `<video>_mp4-<frame>_jpg.rf.<hash>.jpg`.

    The video name is lower-cased; frame is -1 when the name has no frame number."""
    stem = name.split(".rf.")[0]
    m = re.match(r"(.*?)[-_]?(\d+)_(jpg|jpeg|png)$", stem)
    return ((m.group(1) if m else stem).lower(), int(m.group(2)) if m else -1)


def neighbour_leak(train_dir, test_dir, radius=3):
    """Share of test frames with a frame of the same video within +-radius in the training set."""
    images = lambda d: [n for n in os.listdir(d) if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    train = collections.defaultdict(set)
    for n in images(train_dir):
        v, i = frame_key(n)
        train[v].add(i)
    test = [frame_key(n) for n in images(test_dir)]
    hits = sum(any(i + d in train[v] for d in range(-radius, radius + 1)) for v, i in test)
    return round(hits / len(test), 3)


def detection_map(model, data, tag):
    """Ultralytics test-split validation of one model; returns {"mAP50", "mAP50_95"} (4 decimals)."""
    m = model.val(data=data, split="test", imgsz=IMGSZ, batch=8, device=DEVICE, plots=False, verbose=False,
                  project=os.path.join(ROOT, "runs", "eval_split_comparison"), name=tag, exist_ok=True)
    return {"mAP50": round(float(m.box.map50), 4), "mAP50_95": round(float(m.box.map), 4)}


def ground_truth(dirs, names, keep):
    """Yield (image BGR, [(team label, box xyxy pixels)]) for every image with a kept class.

    Args:
        dirs: image folders relative to the dataset folder (data_paths.py) (YOLO labels in the sibling labels/ folder).
        names: dataset class names by class id; keep: {dataset name: team label} of classes to keep.

    Images without a kept box are skipped."""
    for d in dirs:
        for path in sorted(p for p in glob.glob(data_path(d, "*")) if p.lower().endswith((".jpg", ".jpeg", ".png"))):
            img = cv2.imread(path)
            h, w = img.shape[:2]
            boxes = []
            for line in open(path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"):
                v = line.split()
                if len(v) >= 5 and names[int(v[0])] in keep:
                    cx, cy, bw, bh = map(float, v[1:5])
                    boxes.append((keep[names[int(v[0])]],
                                  np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])))
            if boxes:
                yield img, boxes


def macro_f1(truth, pred, labels):
    """Macro-averaged F1 over `labels` that occur in `truth` (4 decimals)."""
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(truth, pred))
        fp = sum(t != c and p == c for t, p in zip(truth, pred))
        fn = sum(t == c and p != c for t, p in zip(truth, pred))
        if tp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return round(float(np.mean(f1s)), 4)


def per_box(models, clip, spec):
    """Per ground-truth box team accuracy of each YOLO model and of CLIP zero-shot.

    Args:
        models: {name: YOLO model}; clip: (clip_model, preprocess, tokenizer).
        spec: a CROSS entry {"dirs", "names", "keep"}.

    Returns:
        {"boxes", "teams", <model name>: {"accuracy", "macro_f1", "missed"}} including "clip_zero_shot".
        YOLO predictions of a team outside the kept set count as "other team"; CLIP is given the GT crop."""
    labels = sorted(set(spec["keep"].values()))
    clip_model, preprocess, tokenizer = clip
    with torch.no_grad():
        text = clip_model.encode_text(tokenizer([PROMPTS[l] for l in labels]).to(DEVICE))
        text = text / text.norm(dim=-1, keepdim=True)
    to_label = lambda t: t if t in labels else "other team"
    truth, preds = [], {name: [] for name in list(models) + ["clip_zero_shot"]}
    for img, boxes in ground_truth(spec["dirs"], spec["names"], spec["keep"]):
        truth += [t for t, _ in boxes]
        for name, model in models.items():
            r = model.predict(img, imgsz=IMGSZ, conf=0.25, verbose=False, device=DEVICE)[0]
            pb, pc = r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            for _, box in boxes:
                ov = iou(box, pb) if len(pb) else np.zeros(0)
                preds[name].append(to_label(TEAMS[pc[ov.argmax()]]) if len(ov) and ov.max() >= 0.5 else "missed")
        crops = []
        for _, box in boxes:
            x1, y1, x2, y2 = box.astype(int)
            crops.append(preprocess(Image.fromarray(cv2.cvtColor(img[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2RGB))))
        with torch.no_grad():
            f = clip_model.encode_image(torch.stack(crops).to(DEVICE))
            f = f / f.norm(dim=-1, keepdim=True)
            preds["clip_zero_shot"] += [labels[i] for i in (f @ text.T).argmax(-1).cpu().tolist()]
    out = {"boxes": len(truth), "teams": labels}
    for name, p in preds.items():
        out[name] = {"accuracy": round(float(np.mean([a == b for a, b in zip(truth, p)])), 4),
                     "macro_f1": macro_f1(truth, p, labels), "missed": p.count("missed")}
    return out


if __name__ == "__main__":
    models = {"yolo_gp_split": YOLO(sys.argv[1]), "yolo_random_split": YOLO(sys.argv[2])}
    report = {"leak_share_test_frames_with_train_neighbour_pm3": {
        "random_test_vs_random_train": neighbour_leak(data_path("f1_2025", "train", "images"), data_path("f1_2025", "test", "images")),
        "austria_vs_random_train": neighbour_leak(data_path("f1_2025", "train", "images"), data_path("f1_2025_gpsplit", "test", "images")),
        "austria_vs_gp_train": neighbour_leak(data_path("f1_2025_gpsplit", "train", "images"), data_path("f1_2025_gpsplit", "test", "images"))}}
    for set_name, data in (("random_split_test", data_path("f1_2025_random", "data.yaml")),
                           ("austria_gp_test", data_path("f1_2025_gpsplit", "data.yaml"))):
        report[set_name] = {name: detection_map(m, data, f"{name}_{set_name}") for name, m in models.items()}
        print(set_name, report[set_name], flush=True)
    clip_model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip = (clip_model.to(DEVICE).eval(), preprocess, open_clip.get_tokenizer("ViT-B-32"))
    for set_name, spec in CROSS.items():
        report[set_name] = per_box(models, clip, spec)
        print(set_name, report[set_name], flush=True)
    out = os.path.join(ROOT, "runs", "eval_split_comparison.json")
    json.dump(report, open(out, "w"), indent=2)
    print(json.dumps(report, indent=2))
