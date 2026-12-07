"""L3 Molecule: team of each of the two analysed cars from the fine-tuned YOLO's own class votes."""
from atoms.vote_track_team import vote_track_team


def identify_teams_yolo(pair_tracks, found):
    """Vote the team of each given track from the YOLO per-frame classes.

    Args:
        pair_tracks: tracks with "frames" and "boxes".
        found: track_cars_yolo output (uses "frame_detections" and "frame_teams").

    Returns:
        One vote_track_team result ({"team", "probs", "votes"}) per track."""
    return [vote_track_team(tr["frames"], tr["boxes"], found["frame_detections"], found["frame_teams"])
            for tr in pair_tracks]
