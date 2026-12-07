"""L4 Atom: ground-truth series resampled onto the times of a clip's frames.

Linear interpolation between the finite truth samples on either side of each frame; no
extrapolation beyond the first / last sample, and nothing across a hole longer than `max_gap_s`
(a missing stretch in the truth stays missing). A truth table with one row per frame comes back
unchanged.
"""
import numpy as np


def interpolate_truth_to_frames(frame_t, truth_t, series, max_gap_s=1.0):
    """Resample ground-truth series onto frame times by linear interpolation.

    Args:
        frame_t: frame times [T] s; truth_t: truth sample times [N] s.
        series: {name: values [N]}.
        max_gap_s: no interpolation across truth holes longer than this (s).

    Returns:
        {"series": {name: [T] values, NaN where not covered}, "covered": bool [T], true where any
        series has a value}."""
    frame_t = np.asarray(frame_t, float)
    truth_t = np.asarray(truth_t, float)
    out, covered = {}, np.zeros(len(frame_t), bool)
    for name, values in series.items():
        values = np.asarray(values, float)
        ok = np.isfinite(truth_t) & np.isfinite(values)
        res = np.full(len(frame_t), np.nan)
        if ok.sum() >= 2:
            t, v = truth_t[ok], values[ok]
            right = np.clip(np.searchsorted(t, frame_t), 1, len(t) - 1)
            hole = t[right] - t[right - 1]
            inside = (frame_t >= t[0] - 1e-6) & (frame_t <= t[-1] + 1e-6) & (hole <= max_gap_s)
            res[inside] = np.interp(frame_t[inside], t, v)
        out[name] = res
        covered |= np.isfinite(res)
    return {"series": out, "covered": covered}
