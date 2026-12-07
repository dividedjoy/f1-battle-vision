"""L4 Atom: fill the frames inside each track that had no detection, by linear interpolation.

Used when the detector runs on every k-th frame (and for short detector misses). Boxes
are interpolated per coordinate between the two surrounding detections; gaps longer than
`max_gap` frames are left empty rather than invented.
"""
import numpy as np


def interpolate_track_gaps(tracks, max_gap=12):
    """Linearly interpolate boxes for missing frames inside each track.

    Args:
        tracks: {track_id: {"frames": int [n], "boxes": [n, 4], "mean_score": float}}.
        max_gap: gaps of more than this many frames are left unfilled.

    Returns:
        New dict with the same keys and filled "frames" / "boxes"; "mean_score" is copied."""
    filled = {}
    for tid, tr in tracks.items():
        frames, boxes = tr["frames"], tr["boxes"]
        out_frames, out_boxes = [frames[0]], [boxes[0]]
        for i in range(1, len(frames)):
            gap = frames[i] - frames[i - 1]
            if 1 < gap <= max_gap:
                for step in range(1, gap):
                    w = step / gap
                    out_frames.append(frames[i - 1] + step)
                    out_boxes.append((1 - w) * boxes[i - 1] + w * boxes[i])
            out_frames.append(frames[i])
            out_boxes.append(boxes[i])
        filled[tid] = {"frames": np.asarray(out_frames), "boxes": np.asarray(out_boxes),
                       "mean_score": tr["mean_score"]}
    return filled
