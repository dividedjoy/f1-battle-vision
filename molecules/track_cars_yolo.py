"""L3 Molecule: find every F1 car in the clip with a fine-tuned YOLO and follow it through time.

Same tracker and gap filling as track_cars (OWLv2); the per-frame team classes are kept so the
team of each track can be voted afterwards."""
from atoms.detect_teams_yolo import detect_teams_yolo
from atoms.interpolate_track_gaps import interpolate_track_gaps
from atoms.track_by_assignment import track_by_assignment


def track_cars_yolo(video_path, yolo, params, on_progress=None):
    """Detect cars and teams with a YOLO model, track them and fill short gaps.

    Args:
        video_path: the clip; yolo: {"model", "device", "imgsz"}.
        params: needs "score_thresh", "max_seconds", "detect_stride".
        on_progress: optional callback(fraction, message).

    Returns:
        {"timestamps", "frame_size", "tracks"} as in track_cars, plus "frame_detections" (per-frame
        [n_t, 5] arrays) and "frame_teams" (per-frame team names)."""
    detected = detect_teams_yolo(video_path, yolo["model"], yolo["device"], params["score_thresh"],
                                 params["max_seconds"], params["detect_stride"], yolo["imgsz"],
                                 on_progress=on_progress)
    stride = params["detect_stride"]
    tracks = track_by_assignment(detected["detections"], max_age=12 * stride,
                                 min_length=max(2, 8 // stride))
    tracks = interpolate_track_gaps(tracks, max_gap=12 * stride)
    return {"timestamps": detected["timestamps"], "frame_size": detected["frame_size"], "tracks": tracks,
            "frame_detections": detected["detections"], "frame_teams": detected["teams"]}
