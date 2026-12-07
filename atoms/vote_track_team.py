"""L4 Atom: team of one tracked car from the per-frame team classes of a detector (fine-tuned YOLO).

Only frames where the track box *is* a detection count (interpolated boxes carry no class);
each such frame votes for its detection's team with the detection confidence as weight. The
posterior is the normalised vote weight, so a car flickering between two classes shows both.
"""
import numpy as np


def _iou(box, boxes):
    """IoU between one box [4] and an array of boxes [n, 4] (xyxy); returns [n]."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter + 1e-9)


def vote_track_team(frames, boxes, frame_detections, frame_teams, min_iou=0.99):
    """Team of one track by confidence-weighted votes of the detections it coincides with.

    Args:
        frames: int frame indices of the track; boxes: matching xyxy pixel boxes.
        frame_detections: list of per-frame arrays [n_t, 5] (xyxy + confidence).
        frame_teams: list of per-frame lists of team names, aligned with frame_detections.
        min_iou: a track box counts only if it overlaps a detection at least this much.

    Returns:
        {"team": best team or "Unknown", "probs": {team: vote share}, sorted descending,
        "votes": number of voting frames}."""
    votes, n_votes = {}, 0
    for t, box in zip(frames, boxes):
        det = frame_detections[t] if t < len(frame_detections) else np.zeros((0, 5))
        if not len(det):
            continue
        iou = _iou(box, det[:, :4])
        j = int(np.argmax(iou))
        if iou[j] < min_iou:
            continue
        team = frame_teams[t][j]
        votes[team] = votes.get(team, 0.0) + float(det[j, 4])
        n_votes += 1
    if not votes:
        return {"team": "Unknown", "probs": {}, "votes": 0}
    total = sum(votes.values())
    probs = {name: w / total for name, w in sorted(votes.items(), key=lambda kv: -kv[1])}
    return {"team": next(iter(probs)), "probs": probs, "votes": n_votes}
