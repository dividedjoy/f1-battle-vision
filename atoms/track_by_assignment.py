"""L4 Atom: multi-object tracking by Hungarian assignment with constant-velocity prediction.

Lost tracks are kept alive for `max_age` frames and matched against their predicted
box, so a car briefly missed by the detector (or occluded during an overtake) keeps
its id instead of spawning a new tracklet.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou(a, b):
    """Pairwise IoU between box arrays a [n, 4] and b [m, 4] (xyxy); returns [n, m]."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def track_by_assignment(detections, min_iou=0.1, max_age=12, min_length=8):
    """Link per-frame detections into tracks by IoU Hungarian matching against predicted boxes.

    Args:
        detections: list of T arrays [n_t, 5], xyxy pixels + score.
        min_iou: minimum IoU between a predicted box and a detection to match.
        max_age: frames a track survives without a match.
        min_length: tracks with fewer detections are dropped.

    Returns:
        {track_id: {"frames": int [n], "boxes": [n, 4], "mean_score": float}} (detected frames only)."""
    active = []      # dicts: id, last_box, velocity, age
    tracks = {}      # id -> {"frames": [...], "boxes": [...], "scores": [...]}
    next_id = 1
    for t, det in enumerate(detections):
        boxes = det[:, :4] if len(det) else np.zeros((0, 4))
        predicted = np.array([tr["last_box"] + tr["velocity"] * tr["age"] for tr in active]).reshape(-1, 4)
        matched_tracks, matched_dets = set(), set()
        if len(active) and len(boxes):
            iou = _iou(predicted, boxes)
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= min_iou:
                    matched_tracks.add(r); matched_dets.add(c)
                    tr = active[r]
                    tr["velocity"] = (boxes[c] - tr["last_box"]) / tr["age"]
                    tr["last_box"] = boxes[c]; tr["age"] = 1
                    rec = tracks[tr["id"]]
                    rec["frames"].append(t); rec["boxes"].append(boxes[c]); rec["scores"].append(det[c, 4])
        survivors = []
        for i, tr in enumerate(active):
            if i not in matched_tracks:
                tr["age"] += 1
            if tr["age"] <= max_age:
                survivors.append(tr)
        for c in range(len(boxes)):
            if c not in matched_dets:
                survivors.append({"id": next_id, "last_box": boxes[c], "velocity": np.zeros(4), "age": 1})
                tracks[next_id] = {"frames": [t], "boxes": [boxes[c]], "scores": [det[c, 4]]}
                next_id += 1
        active = survivors
    return {tid: {"frames": np.asarray(r["frames"]), "boxes": np.asarray(r["boxes"]),
                  "mean_score": float(np.mean(r["scores"]))}
            for tid, r in tracks.items() if len(r["frames"]) >= min_length}
