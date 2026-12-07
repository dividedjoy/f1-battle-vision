"""L3 Molecule: decide which team each of the two analysed cars belongs to."""
from atoms.classify_team_clip import classify_team_clip


def identify_teams(video_path, pair_tracks, classifier):
    """Classify the team of each given track with zero-shot CLIP.

    Args:
        video_path: the clip; pair_tracks: tracks with "frames" and "boxes".
        classifier: {"model", "preprocess", "tokenizer", "device"}.

    Returns:
        One classify_team_clip result ({"team", "probs"}) per track."""
    return [classify_team_clip(video_path, tr["frames"], tr["boxes"], classifier["model"],
                               classifier["preprocess"], classifier["tokenizer"], classifier["device"])
            for tr in pair_tracks]
