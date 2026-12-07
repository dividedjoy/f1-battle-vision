"""L3 Molecule: find every F1 car in the clip and follow it through time."""
from atoms.detect_cars_owlv2 import detect_cars_owlv2
from atoms.interpolate_track_gaps import interpolate_track_gaps
from atoms.track_by_assignment import track_by_assignment


def track_cars(video_path, detector, params, on_progress=None):
    """Detect cars with OWLv2 on every detect_stride-th frame, track them and fill short gaps.

    Args:
        video_path: the clip; detector: {"processor", "model", "device"}.
        params: needs "prompt", "score_thresh", "max_seconds", "detect_stride".
        on_progress: optional callback(fraction, message).

    Returns:
        {"timestamps": [T] s, "frame_size": (w, h), "tracks": {id: {"frames", "boxes", "mean_score"}}}.
        Tracking tolerances (max_age, max_gap, min_length) are scaled by the stride."""
    detected = detect_cars_owlv2(video_path, detector["processor"], detector["model"], detector["device"],
                                 params["prompt"], params["score_thresh"], params["max_seconds"],
                                 params["detect_stride"], on_progress)
    stride = params["detect_stride"]
    tracks = track_by_assignment(detected["detections"], max_age=12 * stride,
                                 min_length=max(2, 8 // stride))
    tracks = interpolate_track_gaps(tracks, max_gap=12 * stride)
    return {"timestamps": detected["timestamps"], "frame_size": detected["frame_size"],
            "tracks": tracks}
