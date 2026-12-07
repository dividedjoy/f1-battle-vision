"""L4 Atom: draw each detected car's box, team and confidences onto the photo.

Line width and text size scale with the photo, so labels stay legible from phone shots to 4K frames.
"""
import cv2
import numpy as np

TEAM_RGB = {"Alpine": (255, 105, 180), "Aston Martin": (0, 111, 98), "Ferrari": (220, 0, 0),
            "Haas": (182, 186, 189), "Kick Sauber": (82, 226, 82), "McLaren": (255, 128, 0),
            "Mercedes": (39, 244, 210), "Racing Bulls": (102, 146, 255), "Red Bull": (54, 113, 198),
            "Williams": (100, 196, 255)}


def draw_photo_labels(image_rgb, detections, teams):
    """Draw boxes and "#i team prob | det score" labels on a copy of the photo.

    Args:
        image_rgb: uint8 RGB photo [H, W, 3].
        detections: float [n, 5], xyxy pixels + detector score.
        teams: n dicts with "team" and "prob".

    Returns:
        The annotated RGB copy; boxes are drawn in ascending score order (highest on top)."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    unit = max(w, h) / 1280.0
    thickness = max(2, int(round(2 * unit)))
    font, font_scale = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * unit
    text_thick = max(1, int(round(1.5 * unit)))
    pad = max(3, int(round(4 * unit)))
    order = np.argsort(detections[:, 4]) if len(detections) else []
    for i in order:   # highest score drawn last, so its label stays on top
        x1, y1, x2, y2 = detections[i, :4].astype(int)
        team = teams[i]
        color = TEAM_RGB.get(team["team"], (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        label = f"#{i + 1} {team['team']} {team['prob']:.0%} | det {detections[i, 4]:.2f}"
        (tw, th), base = cv2.getTextSize(label, font, font_scale, text_thick)
        top = y1 - th - base - 2 * pad
        if top < 0:   # no room above the box: put the label inside its top edge
            top = y1
        left = int(np.clip(x1, 0, max(0, w - tw - 2 * pad)))
        cv2.rectangle(canvas, (left, top), (left + tw + 2 * pad, top + th + base + 2 * pad), color, -1)
        luminance = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
        ink = (0, 0, 0) if luminance > 140 else (255, 255, 255)
        cv2.putText(canvas, label, (left + pad, top + pad + th), font, font_scale, ink, text_thick, cv2.LINE_AA)
    return canvas
