"""L3 Molecule: run every fine-tuned YOLO and the zero-shot baseline (OWLv2 + CLIP) on the same photo,
time each, and group the boxes they found into physical cars so they can be compared car by car."""
import time

from atoms.classify_photo_teams_clip import classify_photo_teams_clip
from atoms.detect_cars_in_photo_owlv2 import detect_cars_in_photo_owlv2
from atoms.detect_teams_in_photo_yolo import detect_teams_in_photo_yolo
from atoms.match_photo_detections import match_photo_detections


def compare_photo_models(image_rgb, yolos, detector, classifier, params):
    """Run every YOLO model and OWLv2 + CLIP on one photo, timing each, and match their boxes.

    Args:
        image_rgb: uint8 RGB photo [H, W, 3].
        yolos: list of {"key", "model", "device", "imgsz"}.
        detector: {"processor", "model", "device"} for OWLv2.
        classifier: {"model", "preprocess", "tokenizer", "device"} for CLIP.
        params: needs "yolo_thresh", "prompt", "zero_shot_thresh", "match_iou".

    Returns:
        {"runs": [{"key", "kind" ("yolo" / "zero_shot"), "detections" [n, 5], "teams", "seconds"}],
        "cars": match_photo_detections output over the runs, in run order}."""
    runs = []
    for yolo in yolos:
        t0 = time.perf_counter()
        dets, teams = detect_teams_in_photo_yolo(image_rgb, yolo["model"], yolo["device"], params["yolo_thresh"], yolo["imgsz"])
        runs.append({"key": yolo["key"], "kind": "yolo", "detections": dets, "teams": teams,
                     "seconds": time.perf_counter() - t0})
    t0 = time.perf_counter()
    dets = detect_cars_in_photo_owlv2(image_rgb, detector["processor"], detector["model"], detector["device"],
                                      params["prompt"], params["zero_shot_thresh"])
    teams = classify_photo_teams_clip(image_rgb, dets, classifier["model"], classifier["preprocess"],
                                      classifier["tokenizer"], classifier["device"])
    runs.append({"key": "zero_shot", "kind": "zero_shot", "detections": dets, "teams": teams,
                 "seconds": time.perf_counter() - t0})
    cars = match_photo_detections([r["detections"][:, :4] for r in runs], params["match_iou"])
    return {"runs": runs, "cars": cars}
