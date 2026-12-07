"""L1 Entry: run the single-image pipeline on every image in a folder (the demo command).

For each image: detect every car and name its team, estimate each car's metric scale from its box
and the known car length, and measure the distance between every pair of cars. Writes, per image,
an annotated copy (boxes, teams, nearest-neighbour distances) and, for the whole folder,
detections.csv (one row per car) and distances.csv (one row per pair of cars).

    python infer.py --input path/to/images --output outputs/demo                 # fine-tuned YOLO11s (GP split)
    python infer.py --input path/to/images --output outputs/demo --model zero_shot   # OWLv2 + CLIP baseline

Distances are only meaningful for views from above or the side (see atoms/estimate_photo_car_scale.py).
Speed needs a video: use the web app (app.py) or tests/run_cli.py for clips.
"""
import argparse
import csv
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from atoms.classify_photo_teams_clip import classify_photo_teams_clip
from atoms.detect_cars_in_photo_owlv2 import detect_cars_in_photo_owlv2
from atoms.detect_teams_in_photo_yolo import detect_teams_in_photo_yolo
from atoms.draw_photo_distances import draw_photo_distances
from atoms.draw_photo_labels import draw_photo_labels
from molecules.measure_photo_distances import measure_photo_distances
from orchestration import diplomat

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    """Command-line options; defaults match the web app's photo mode (orchestration/data_officer.py)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of images (searched non-recursively)")
    ap.add_argument("--output", default=os.path.join("outputs", "infer"), help="folder for the results")
    ap.add_argument("--model", default="yolo_gp", choices=[*diplomat.YOLO_WEIGHTS, "zero_shot"],
                    help="yolo_gp = YOLO11s trained on the leak-free GP split (default, as in the paper)")
    ap.add_argument("--conf", type=float, default=None,
                    help="detection threshold (default 0.25 for YOLO, 0.20 for OWLv2)")
    ap.add_argument("--car-length", type=float, default=5.63,
                    help="car length in metres (2025 cars: about 5.63 m)")
    ap.add_argument("--prompt", default="a formula one race car", help="OWLv2 text query (zero_shot only)")
    return ap.parse_args()


def detect(image_rgb, args, models):
    """Boxes [n, 5] (xyxy + score) and per-box team dicts from the chosen model."""
    if args.model == "zero_shot":
        det, clf = models
        boxes = detect_cars_in_photo_owlv2(image_rgb, det["processor"], det["model"], det["device"], args.prompt,
                                           0.20 if args.conf is None else args.conf)
        teams = classify_photo_teams_clip(image_rgb, boxes, clf["model"], clf["preprocess"], clf["tokenizer"],
                                          clf["device"])
        return boxes, teams
    yolo = models
    return detect_teams_in_photo_yolo(image_rgb, yolo["model"], yolo["device"],
                                      0.25 if args.conf is None else args.conf, yolo["imgsz"])


def main():
    """Process every image in --input and write annotated images plus two CSV tables to --output."""
    args = parse_args()
    paths = sorted(p for p in glob.glob(os.path.join(args.input, "*")) if p.lower().endswith(IMAGE_EXTENSIONS))
    if not paths:
        sys.exit(f"no images ({', '.join(IMAGE_EXTENSIONS)}) in {args.input}")
    os.makedirs(args.output, exist_ok=True)
    models = ((diplomat.load_detector(), diplomat.load_classifier()) if args.model == "zero_shot"
              else diplomat.load_yolo(args.model))

    det_rows, pair_rows = [], []
    for path in paths:
        name = os.path.basename(path)
        image = diplomat.read_image(path)                      # RGB uint8
        t0 = time.perf_counter()
        boxes, teams = detect(image, args, models)
        size = (image.shape[1], image.shape[0])
        dist = measure_photo_distances([{"key": args.model, "detections": boxes}], size, args.car_length)["runs"][0]
        seconds = time.perf_counter() - t0
        scale, gaps = dist["scale"], dist["gaps"]

        annotated = draw_photo_labels(image, boxes, teams)
        annotated = draw_photo_distances(annotated, boxes[:, :4], gaps["distance_m"], gaps["one_scale"])
        diplomat.write_image(os.path.join(args.output, os.path.splitext(name)[0] + "_annotated.jpg"), annotated)

        for i, (b, t) in enumerate(zip(boxes, teams)):
            det_rows.append([name, i + 1, t["team"], round(t["prob"], 3), round(float(b[4]), 3),
                             *[round(float(v), 1) for v in b[:4]],
                             "" if np.isnan(scale["px_per_m"][i]) else round(float(scale["px_per_m"][i]), 2),
                             bool(scale["cut"][i])])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                d = gaps["distance_m"][i, j]
                if np.isfinite(d):
                    pair_rows.append([name, i + 1, j + 1, round(float(d), 2),
                                      round(float(gaps["along_m"][i, j]), 2) if np.isfinite(gaps["along_m"][i, j]) else "",
                                      round(float(gaps["lateral_m"][i, j]), 2) if np.isfinite(gaps["lateral_m"][i, j]) else "",
                                      bool(gaps["one_scale"][i, j])])
        print(f"{name}: {len(boxes)} car(s) [{', '.join(t['team'] for t in teams)}] in {seconds:.2f} s")

    diplomat.write_csv(os.path.join(args.output, "detections.csv"),
                       ["image", "car", "team", "team_prob", "det_score", "x1", "y1", "x2", "y2", "px_per_m", "cut_by_edge"],
                       det_rows)
    diplomat.write_csv(os.path.join(args.output, "distances.csv"),
                       ["image", "car_a", "car_b", "distance_m", "along_m", "lateral_m", "one_scale"], pair_rows)
    print(f"{len(paths)} image(s) -> {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
