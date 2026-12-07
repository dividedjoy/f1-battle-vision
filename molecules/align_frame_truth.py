"""L3 Molecule: a ground-truth table put on the frames of an uploaded clip, so any single frame can be
scored against the truth at that moment."""
from atoms.interpolate_truth_to_frames import interpolate_truth_to_frames


def align_frame_truth(frame_times, truth):
    """Interpolate a ground-truth table onto the clip's frame times.

    Args:
        frame_times: frame times [T] s.
        truth: {"t": truth sample times [N] s, "series": {name: values [N]}}.

    Returns:
        interpolate_truth_to_frames output: {"series": {name: [T]}, "covered": bool [T]}."""
    return interpolate_truth_to_frames(frame_times, truth["t"], truth["series"])
