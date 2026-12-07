"""L4 Atom: pixels-per-metre at each car in a single still image, from its box alone.

A video gets the car's direction of travel from its motion and inverts the box exactly
(estimate_car_scale). A single image has no motion, so the car's top-down silhouette is assumed to
have a fixed length / thickness ratio `aspect` (the same 2.0 the video uses for cars that stay
diagonal); then the box's own shape fixes the heading. For a rectangle (L, L/a) at angle theta
    w = L (c + s/a),   h = L (s + c/a)        c = |cos theta|, s = |sin theta|
so r = w/h gives  tan theta = (a - r) / (a r - 1)  and L is the least-squares solution of the two
equations. A box more elongated than `aspect` (r >= a or r <= 1/a) is taken as axis-aligned and
its long side is the length. The heading is known only up to a mirror (/ or \\): the box is the
same for both.

A box touching the frame edge is cut off and gives no scale (`cut`). The solved length is the
metres spanned by the box, so the car length is multiplied by `box_overshoot` (box length / car
length) before it becomes the scale, exactly as in the video.

Only meaningful for views from above or the side: a car seen head-on has a wide, short box whose
long side is the car's width, and the scale comes out about 2.8x too large.
"""
import numpy as np


def estimate_photo_car_scale(boxes, car_length_m, frame_size=None, aspect=2.0, box_overshoot=1.0, edge_px=3.0):
    """Pixels per metre at each car of a single image from its box shape and an assumed aspect.

    Args:
        boxes: [n, 4] xyxy pixels.
        car_length_m: real car length in m; box_overshoot: box length / car length.
        frame_size: optional (w, h) px; boxes within edge_px of the border are flagged as cut.
        aspect: assumed top-down length / thickness ratio of the car.

    Returns:
        {"px_per_m": [n] (NaN if cut or degenerate), "length_px": [n], "heading_deg": [n] in 0..90,
        "cut": bool [n]}."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    length_px = np.full(n, np.nan)
    heading = np.full(n, np.nan)              # degrees from the image x axis, 0..90 (mirror ambiguous)
    cut = np.zeros(n, bool)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            continue
        if frame_size is not None:
            cut[i] = x1 <= edge_px or y1 <= edge_px or x2 >= frame_size[0] - 1 - edge_px or y2 >= frame_size[1] - 1 - edge_px
        r = w / h
        if r >= aspect:
            length_px[i], heading[i] = w, 0.0
        elif r <= 1 / aspect:
            length_px[i], heading[i] = h, 90.0
        else:
            theta = np.arctan2(aspect - r, aspect * r - 1)
            c, s = np.cos(theta), np.sin(theta)
            u1, u2 = c + s / aspect, s + c / aspect
            length_px[i], heading[i] = (w * u1 + h * u2) / (u1 * u1 + u2 * u2), np.degrees(theta)
    px_per_m = length_px / (car_length_m * box_overshoot)
    px_per_m[cut] = np.nan
    return {"px_per_m": px_per_m, "length_px": length_px, "heading_deg": heading, "cut": cut}
