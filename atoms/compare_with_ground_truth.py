"""L4 Atom: one model's per-frame battle measurement against a ground-truth table (e.g. telemetry).

Time. Both tables are in the clip's own time base (seconds from its first frame). The ground truth
is interpolated onto the prediction's frames, never extrapolated past its first / last valid row.
Sparse reference points (e.g. official timing-loop intervals) go to the nearest prediction frame
within `point_tol_s`.

Identity. Ground-truth car 0 is the front car. The prediction car that leads more often (its
leader share) is matched to it, so a model that follows the right two cars but has their order
wrong shows up as a low `leader_agree` instead of being silently re-paired. Without any leader
information the pairing with the smaller total speed error is used.

Gaps are compared as magnitudes (the prediction's along-track gap is signed by column order).
"""
import numpy as np


def _interp(t_src, v_src, t_dst):
    """Linearly interpolate (t_src, v_src) onto t_dst, NaN outside the valid source time range."""
    out = np.full(len(t_dst), np.nan)
    ok = np.isfinite(t_src) & np.isfinite(v_src)
    if ok.sum() < 2:
        return out
    ts, vs = t_src[ok], v_src[ok]
    inside = np.isfinite(t_dst) & (t_dst >= ts[0]) & (t_dst <= ts[-1])
    out[inside] = np.interp(t_dst[inside], ts, vs)
    return out


def _errors(pred, ref):
    """Error statistics of pred against ref over frames where both are finite.

    Returns:
        {"n", "coverage" (share of finite ref values that are matched), "mae", "rmse", "bias", "max_abs"}."""
    both = np.isfinite(pred) & np.isfinite(ref)
    n_ref = int(np.isfinite(ref).sum())
    if not both.any():
        return {"n": 0, "coverage": 0.0 if n_ref else None, "mae": None, "rmse": None, "bias": None, "max_abs": None}
    e = pred[both] - ref[both]
    return {"n": int(both.sum()), "coverage": float(both.sum() / n_ref) if n_ref else None,
            "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(np.mean(e)), "max_abs": float(np.max(np.abs(e)))}


def compare_with_ground_truth(pred, truth, point_tol_s=0.06):
    """pred:  {"t": float[T], "speed": float[2,T] km/h, "gap": float[T] m (signed ok), "time_gap": float[T] s,
               "leader": int[T] (0 / 1 = prediction column, -1 unknown)}
    truth: {"t": float[N], "speed": float[2,N] km/h (row 0 = front car), "gap": float[N] m or None,
            "time_gap": float[N] s or None, "points": list of (t, time_gap_s) or []}
    Returns the ground truth on the prediction's frames, per prediction column, plus error statistics."""
    t = np.asarray(pred["t"], float)
    T = len(t)
    p_speed = np.asarray(pred["speed"], float)
    leader = np.asarray(pred["leader"], int)
    tt = np.asarray(truth["t"], float)
    g_speed = np.array([_interp(tt, np.asarray(truth["speed"][k], float), t) for k in range(2)])

    known = leader >= 0
    if known.any():
        share0 = float(np.mean(leader[known] == 0))
        front = 0 if share0 >= 0.5 else 1
    else:
        straight = sum(_errors(p_speed[k], g_speed[k])["mae"] or np.inf for k in range(2))
        swapped = sum(_errors(p_speed[k], g_speed[1 - k])["mae"] or np.inf for k in range(2))
        front = 0 if straight <= swapped else 1
    # ground truth re-indexed by prediction column: column `front` gets the front car's truth
    gt_by_col = g_speed if front == 0 else g_speed[::-1]

    def series(key):
        """Interpolate the magnitude of truth[key] onto the prediction's frames (all NaN if absent)."""
        v = truth.get(key)
        return _interp(tt, np.abs(np.asarray(v, float)), t) if v is not None else np.full(T, np.nan)

    g_gap, g_tgap = series("gap"), series("time_gap")
    p_gap = np.abs(np.asarray(pred["gap"], float))
    p_tgap = np.asarray(pred["time_gap"], float)

    points = []
    for pt, val in truth.get("points") or []:
        if not (np.isfinite(pt) and np.isfinite(val)) or T == 0:
            continue
        i = int(np.argmin(np.abs(t - pt)))
        if abs(t[i] - pt) <= point_tol_s:
            points.append({"t": float(pt), "row": i, "truth": abs(float(val)),      # magnitudes, like the gaps
                           "pred": abs(float(p_tgap[i])) if np.isfinite(p_tgap[i]) else None})
    pp = np.array([p["pred"] if p["pred"] is not None else np.nan for p in points], float)
    pr = np.array([p["truth"] for p in points], float)

    return {
        "front_col": front,
        "truth_speed": gt_by_col,            # [2,T] truth for prediction column k
        "truth_gap": g_gap, "truth_time_gap": g_tgap, "points": points,
        "metrics": {
            "speed": [_errors(p_speed[k], gt_by_col[k]) for k in range(2)],
            "gap_m": _errors(p_gap, g_gap),
            "time_gap_s": _errors(p_tgap, g_tgap),
            "points_time_gap_s": _errors(pp, pr),
            "leader_agree": float(np.mean(leader[known] == front)) if known.any() else None,
            "overlap_frames": int(np.sum(np.isfinite(g_speed[0]))),
            "frames": T,
        },
    }
