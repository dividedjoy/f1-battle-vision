"""L3 Molecule: metric speed of both cars and the gap between them.

Camera motion (params["motion"], the comparison in the proposal):
  "homography"  baseline — one ground homography per frame pair, shared by both cars.
  "local_flow"  proposed — the median optical flow of the ground right around each car, so a
                translating camera's parallax (stands vs track) does not leak into the speed.
The car scale (camera zoom as its control input) and the content clock use the ground
homography in both cases, so the two runs differ only in how a car's displacement is
compensated for camera motion.
"""
import numpy as np

# Detector boxes are slightly larger than the car, so the box length is divided by this factor
# before it becomes the metric scale. Calibrated on the 8 telemetry clips (datasets/clips):
# homography speed MAE was lowest with an effective car length of 6.45 m for a real 5.63 m car.
BOX_OVERSHOOT = 6.45 / 5.63

from atoms.compute_battle_kinematics import compute_battle_kinematics
from atoms.estimate_car_scale import estimate_car_scale
from atoms.estimate_ground_motion import estimate_ground_motion
from atoms.estimate_local_background_flow import estimate_local_background_flow
from atoms.estimate_static_overlay_mask import estimate_static_overlay_mask
from atoms.recover_content_clock import recover_content_clock

MOTION_METHODS = ("homography", "local_flow")


def _stage(on_progress, start, end):
    """Wrap on_progress so a stage's 0..1 progress maps onto [start, end]; None if no callback."""
    if on_progress is None:
        return None
    return lambda frac, msg: on_progress(start + (end - start) * frac, msg)


def _flow_to_translations(flow):
    """[cars,T,2] ground flow -> [cars,T,3,3] pure-translation homographies (NaN where no flow)."""
    n, T = flow.shape[:2]
    H = np.tile(np.eye(3), (n, T, 1, 1))
    H[..., 0, 2], H[..., 1, 2] = flow[..., 0], flow[..., 1]
    H[np.isnan(flow).any(-1)] = np.nan
    return H


def measure_battle(video_path, car_boxes, all_boxes_per_frame, timestamps, params, on_progress=None):
    """Measure both cars' speed and the gap between them for one clip.

    Args:
        video_path: the clip.
        car_boxes: float [2, T, 4], xyxy pixels of the analysed pair, NaN where missing.
        all_boxes_per_frame: per frame, every detected car box (masked out of the ground).
        timestamps: frame times [T] s.
        params: needs "car_length_m" (m); optional "motion" ("homography" / "local_flow", default
            "homography") and "box_overshoot" (default BOX_OVERSHOOT).
        on_progress: optional callback(fraction, message).

    Returns:
        compute_battle_kinematics output plus "px_per_m" [2, T], "ground_inliers" [T], "clock",
        "motion" and "overlay_cover".

    Raises:
        ValueError for an unknown motion method."""
    motion = params.get("motion", "homography")
    if motion not in MOTION_METHODS:
        raise ValueError(f"unknown camera-motion method: {motion}")
    split = 1.0 if motion == "homography" else 0.5
    overlay = estimate_static_overlay_mask(video_path, len(timestamps))   # timing tower, insets, logos
    ground = estimate_ground_motion(video_path, car_boxes, all_boxes_per_frame, len(timestamps),
                                    overlay_mask=overlay["mask"], on_progress=_stage(on_progress, 0.0, split))
    clock = recover_content_clock(timestamps, ground["homography"], car_boxes)
    scale = estimate_car_scale(car_boxes, ground["homography"], params["car_length_m"],
                               frame_size=ground["frame_size"], timestamps=timestamps,
                               box_overshoot=params.get("box_overshoot", BOX_OVERSHOOT))
    if motion == "local_flow":
        flow = estimate_local_background_flow(video_path, car_boxes, all_boxes_per_frame, len(timestamps),
                                              overlay_mask=overlay["mask"], on_progress=_stage(on_progress, split, 1.0))
        displacement_model = _flow_to_translations(flow)
    else:
        displacement_model = ground["homography"]
    kin = compute_battle_kinematics(car_boxes, displacement_model, scale, timestamps,
                                    content_time=clock["content_time"], stall=clock["stall"],
                                    timing_sigma=clock["timing_sigma"],
                                    frame_size=ground["frame_size"])
    kin["px_per_m"] = scale
    kin["ground_inliers"] = ground["inliers"]
    kin["clock"] = clock
    kin["motion"] = motion
    kin["overlay_cover"] = overlay["cover"] if overlay["applied"] else 0.0
    return kin
