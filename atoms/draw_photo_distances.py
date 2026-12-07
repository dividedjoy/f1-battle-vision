"""L4 Atom: draw the single-image distance from each car to its nearest neighbour.

Only the nearest neighbour is drawn so that a frame with five cars stays legible; the full pair
matrix goes to the CSV written by infer.py. A distance that rests on one car's scale only (the other
box is cut by the frame edge) is marked with "~".
"""
import cv2
import numpy as np


def draw_photo_distances(image_rgb, boxes, distance_m, one_scale):
    """Draw a line between each car and its nearest neighbour, labelled with the distance in metres.

    Args:
        image_rgb: uint8 [H, W, 3] image (usually already carrying the box labels).
        boxes: [n, 4] xyxy boxes in image pixels.
        distance_m: [n, n] pairwise centre distances in metres (NaN = no scale for the pair).
        one_scale: [n, n] bool, True where only one car of the pair had a scale.
    Returns:
        A new uint8 [H, W, 3] image; the input is not modified.
    """
    canvas = image_rgb.copy()
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    if n < 2:
        return canvas
    unit = max(canvas.shape[:2]) / 1280.0
    thickness = max(1, int(round(2 * unit)))
    font_scale, text_thick = 0.6 * unit, max(1, int(round(1.5 * unit)))
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    drawn = set()
    for i in range(n):
        row = np.where(np.arange(n) == i, np.nan, distance_m[i])
        if not np.isfinite(row).any():
            continue
        j = int(np.nanargmin(row))
        pair = (min(i, j), max(i, j))
        if pair in drawn:          # i and j are each other's nearest neighbour: draw once
            continue
        drawn.add(pair)
        p, q = centers[i].astype(int), centers[j].astype(int)
        cv2.line(canvas, tuple(p), tuple(q), (255, 255, 255), thickness, cv2.LINE_AA)
        label = f"{'~' if one_scale[i, j] else ''}{distance_m[i, j]:.1f} m"
        mid = tuple(((p + q) / 2).astype(int))
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick)
        cv2.rectangle(canvas, (mid[0] - 3, mid[1] - th - 3), (mid[0] + tw + 3, mid[1] + base + 3), (0, 0, 0), -1)
        cv2.putText(canvas, label, mid, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thick, cv2.LINE_AA)
    return canvas
