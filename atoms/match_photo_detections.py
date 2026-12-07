"""L4 Atom: group the cars found by several detectors on the same photo into physical cars.

Detector sets are merged one after another: each new set is assigned one-to-one (Hungarian on IoU)
to the cars found so far, a pair counting only at IoU >= `min_iou` (0.5, the same threshold the
offline AP evaluation uses for a hit); its leftover boxes become new cars. A car's reference box
is the box of the first detector that found it, so the result depends on the order of `box_sets`.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_matrix(a, b):
    """Pairwise IoU between box arrays a [n, 4] and b [m, 4] (xyxy); returns [n, m]."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_photo_detections(box_sets, min_iou=0.5):
    """Group boxes from several detectors on one photo into physical cars.

    Args:
        box_sets: list of box arrays, each reshaped to [n_s, 4] xyxy pixels.
        min_iou: minimum IoU for a Hungarian match to count.

    Returns:
        List of cars, each {"members": {set index: box index}, "iou": {set index: IoU with the car's
        reference box}} (the first detector's own entry has no IoU)."""
    cars, refs = [], np.zeros((0, 4))          # cars: [{"members": {set index: box index}, "iou": {set index: iou}}]
    for s, boxes in enumerate(box_sets):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        taken = set()
        if len(boxes) and len(refs):
            iou = _iou_matrix(refs, boxes)
            for r, b in zip(*linear_sum_assignment(-iou)):
                if iou[r, b] >= min_iou:
                    cars[r]["members"][s] = int(b)
                    cars[r]["iou"][s] = float(iou[r, b])
                    taken.add(int(b))
        for b in range(len(boxes)):
            if b not in taken:
                cars.append({"members": {s: b}, "iou": {}})
                refs = np.vstack([refs, boxes[b]])
    return cars
