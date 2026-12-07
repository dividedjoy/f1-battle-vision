"""L4 Atom: fine-tuned YOLO on one still photo — every car's box and team in a single pass.

Contract (see orchestration/atom_api.md): boxes are xyxy in original photo pixels with the class
confidence as score; class-agnostic NMS so each car gets one box (one team) even when two team
classes fire on it. Team names use the same display spelling as the CLIP baseline.
"""
import numpy as np

YOLO_TEAM_NAMES = {"alpine": "Alpine", "astonmartin": "Aston Martin", "ferrari": "Ferrari", "haas": "Haas",
                   "kick": "Kick Sauber", "mclaren": "McLaren", "mercedes": "Mercedes",
                   "racingbulls": "Racing Bulls", "redbull": "Red Bull", "williams": "Williams"}


def detect_teams_in_photo_yolo(image_rgb, model, device, score_thresh, imgsz=640, max_boxes=50):
    """Detect every car and its team in one RGB photo with a fine-tuned YOLO model.

    Args:
        image_rgb: uint8 RGB photo [H, W, 3] (converted to BGR for ultralytics).
        model: ultralytics YOLO model; device: inference device; score_thresh: confidence threshold.
        imgsz: inference image size (px); max_boxes: maximum detections.

    Returns:
        (detections, teams): detections float [n, 5] (xyxy pixels + confidence) sorted by
        descending score, and a matching list of {"team", "prob"} dicts."""
    # ultralytics reads numpy arrays as BGR; handing it RGB would swap red and blue liveries.
    bgr = np.ascontiguousarray(image_rgb[..., ::-1])
    result = model.predict(bgr, imgsz=imgsz, conf=score_thresh, iou=0.5, agnostic_nms=True,
                           max_det=max_boxes, device=device, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy().reshape(-1, 4)
    scores = result.boxes.conf.cpu().numpy().reshape(-1)
    classes = result.boxes.cls.cpu().numpy().astype(int).reshape(-1)
    order = np.argsort(-scores)
    detections = np.concatenate([boxes[order], scores[order, None]], axis=1)
    teams = [{"team": YOLO_TEAM_NAMES.get(result.names[c], result.names[c]), "prob": float(s)}
             for c, s in zip(classes[order], scores[order])]
    return detections, teams
