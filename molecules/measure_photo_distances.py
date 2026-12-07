"""L3 Molecule: single-image distance between the cars each model found (photo, or one video frame).

Every model's boxes get their own scale (box shape + known car length, see estimate_photo_car_scale)
and their own pairwise distances, so the models can be compared on distance just like on detection.

Box overshoot. The video's speed path divides box length by 6.45 / 5.63 (measure_battle.BOX_OVERSHOOT,
tuned on speed). For a distance in one frame that correction hurts: on the 8 telemetry clips
(datasets/clips, YOLO Old, every 5th frame with exactly two cars detected, 427 frames) the
centre distance against the telemetry `xy_dist_m` has MAE 2.52 m with no correction (median
ratio 0.99) and 3.01 m with it. So the photo path uses 1.0.
"""
from atoms.estimate_photo_car_scale import estimate_photo_car_scale
from atoms.measure_photo_gaps import measure_photo_gaps

PHOTO_ASPECT = 2.0          # top-down box length / thickness, the video's default_aspect
PHOTO_BOX_OVERSHOOT = 1.0   # see the module docstring


def measure_photo_distances(runs, frame_size, car_length_m):
    """Per model, estimate each car's scale and the pairwise distances between its boxes.

    Args:
        runs: list of {"key", "detections" [n, >=4] xyxy pixels}.
        frame_size: (w, h) px, used to flag boxes cut by the frame edge.
        car_length_m: real car length in m.

    Returns:
        {"runs": [{"key", "scale" (estimate_photo_car_scale), "gaps" (measure_photo_gaps)}],
        "car_length_m", "box_overshoot", "aspect"}."""
    out = []
    for run in runs:
        boxes = run["detections"][:, :4]
        scale = estimate_photo_car_scale(boxes, car_length_m, frame_size=frame_size, aspect=PHOTO_ASPECT,
                                         box_overshoot=PHOTO_BOX_OVERSHOOT)
        gaps = measure_photo_gaps(boxes, scale["px_per_m"], scale["heading_deg"])
        out.append({"key": run["key"], "scale": scale, "gaps": gaps})
    return {"runs": out, "car_length_m": car_length_m, "box_overshoot": PHOTO_BOX_OVERSHOOT, "aspect": PHOTO_ASPECT}
