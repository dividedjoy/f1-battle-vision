"""L4 Atom: fine-tuned YOLO on every k-th frame of a video — each car's box and team class.

Contract (see orchestration/atom_api.md): same per-frame structure and true presentation
timestamps as detect_cars_owlv2 (so the same tracker runs on it), plus the team name of every
detection. Class-agnostic NMS so each car gets one box (one team) even when two classes fire.
"""
import cv2
import numpy as np

YOLO_TEAM_NAMES = {"alpine": "Alpine", "astonmartin": "Aston Martin", "ferrari": "Ferrari", "haas": "Haas",
                   "kick": "Kick Sauber", "mclaren": "McLaren", "mercedes": "Mercedes",
                   "racingbulls": "Racing Bulls", "redbull": "Red Bull", "williams": "Williams"}


def detect_teams_yolo(video_path, model, device, score_thresh, max_seconds, stride=1, imgsz=640,
                      max_boxes=50, on_progress=None):
    """Run the fine-tuned YOLO team detector on every `stride`-th frame of a video.

    Args:
        video_path: input video; model: ultralytics YOLO model; device: inference device.
        score_thresh: confidence threshold; max_seconds: stop after this time (s).
        stride: detect on every stride-th frame (skipped frames get empty detections and teams).
        imgsz: inference image size (px); max_boxes: maximum detections per frame.
        on_progress: optional callback(fraction, message).

    Returns:
        {"timestamps": float [T] s, "detections": list of T arrays [n_t, 5] (xyxy pixels + confidence),
        "teams": list of T lists of team names, "frame_size": (w, h)}.

    Raises:
        IOError if the video cannot be opened; ValueError if no frame was decoded."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    timestamps, detections, teams = [], [], []
    frame_size = None
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if ts > max_seconds:
            break
        h, w = frame.shape[:2]
        frame_size = (w, h)
        timestamps.append(ts)
        index += 1
        if (index - 1) % stride:
            # skipped frame: no detector call; the track interpolation fills it in
            detections.append(np.zeros((0, 5)))
            teams.append([])
            continue
        # OpenCV frames are BGR, which is what ultralytics expects for numpy input.
        result = model.predict(frame, imgsz=imgsz, conf=score_thresh, iou=0.5, agnostic_nms=True,
                               max_det=max_boxes, device=device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        scores = result.boxes.conf.cpu().numpy().reshape(-1)
        classes = result.boxes.cls.cpu().numpy().astype(int).reshape(-1)
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, w - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, h - 1)
        detections.append(np.concatenate([boxes, scores[:, None]], axis=1))
        teams.append([YOLO_TEAM_NAMES.get(result.names[c], result.names[c]) for c in classes])
        if on_progress is not None:
            on_progress(min(index / total, 1.0), f"detecting cars {index}/{total}")
    cap.release()
    if not timestamps:
        raise ValueError("video has no decodable frames")
    return {"timestamps": np.asarray(timestamps, dtype=np.float64),
            "detections": detections, "teams": teams, "frame_size": frame_size}
