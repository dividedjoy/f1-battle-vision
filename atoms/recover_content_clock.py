"""L4 Atom: recover the content clock of a screen recording from the motion itself.

A screen recorder stamps each frame with the moment it *captured* it, not the moment the
content was meant to be shown: a 50 fps broadcast shown on a 120 Hz display and captured at
60 Hz arrives at 16.7 / 25 / 33 ms intervals while the content advanced by exactly one
broadcast frame each time (and by two when the recorder skipped one). Dividing a displacement
by those intervals swings the per-frame speed by up to 2x.

The image motion per frame tells the truth: measured at the battling pair (ground motion from
the shared homography plus the cars' own motion), it is constant per content frame. So each
interval holds n_t = round(motion_t / local motion-per-step) content frames, the content rate
is f = sum(n) / elapsed time over non-stalled intervals. The iteration settles on the most common
motion, which is several content frames when the recorder usually catches two (50 fps shown,
~30 fps captured: 1 / 2 / 3 steps); so the unit is then divided by k = 2, 3, 4 when that leaves the
motions clearly closer to whole steps — the smallest unit that explains the data. The content rate (the player runs in real time on
average), and the content time is the running sum of n_t / f.

This is used only when it explains the data clearly better than the timestamps do (motion
proportional to the interval instead of constant per step); a clip with honest timestamps —
camera footage, a clean export — is passed through unchanged. Intervals with no measurable
motion keep their recorded duration. A long gap (stall) whose step count is known from the
motion is no longer a stall; one without is reported so downstream can break its motion chain.

`timing_sigma` (seconds) is how far the returned times may still be off per frame: 0 when the
clock was recovered or the timestamps proved honest, otherwise (undecided — too little motion
to tell) the spread of the frame intervals / sqrt(2), so a filter downstream can treat timestamp
jitter as measurement noise instead of chasing it as motion.
"""
import numpy as np


def _h_apply(Hm, p):
    """Apply the 3x3 homography Hm to the 2-D point p and return the dehomogenised point."""
    q = Hm @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def _local_median(values, ts, half_window_s, allowed):
    """Median of `values` within +-half_window_s of each time, over allowed finite entries.

    Returns NaN at times with fewer than 5 such entries in the window."""
    out = np.full(len(values), np.nan)
    ok = allowed & ~np.isnan(values)
    for t in range(len(values)):
        sel = ok & (np.abs(ts - ts[t]) <= half_window_s)
        if sel.sum() >= 5:
            out[t] = np.median(values[sel])
    return out


def recover_content_clock(timestamps, homography, car_boxes, stall_factor=4.0, window_s=0.6,
                          min_motion_px=3.0, max_steps=40, min_reliable=0.5, min_gain=0.7):
    """Recover the content clock of a clip from per-frame image motion, or pass timestamps through.

    Args:
        timestamps: recorded frame times [>=T] s.
        homography: ground motion [T, 3, 3] (frame t-1 -> t), NaN where unknown.
        car_boxes: float [2, T, 4], xyxy pixels, NaN where missing.
        stall_factor: an interval longer than this x the median interval is a stall.
        window_s, min_motion_px, max_steps, min_reliable, min_gain: see the module docstring.

    Returns:
        {"content_time": [T] s, "stall": bool [T], "steps": int [T] content frames per interval,
        "content_fps": float, "recovered": bool, "timing_sigma": float s}."""
    T = homography.shape[0]
    ts = np.asarray(timestamps[:T], dtype=np.float64)
    dt = np.zeros(T)
    dt[1:] = np.diff(ts)
    median_dt = float(np.median(dt[1:])) if T > 1 else 1.0
    stall_raw = dt > stall_factor * median_dt
    stall_raw[0] = False
    # an interval is the difference of two jittered times: var(dt) = 2 sigma^2
    jitter = float(np.std(dt[1:][~stall_raw[1:]]) / np.sqrt(2)) if T > 2 else 0.0
    passthrough = {"content_time": ts.copy(), "stall": stall_raw, "steps": np.ones(T, int),
                   "content_fps": 1.0 / median_dt, "recovered": False, "timing_sigma": jitter}
    if T < 10:
        return passthrough

    centers = np.stack([(car_boxes[:, :T, 0] + car_boxes[:, :T, 2]) / 2,
                        (car_boxes[:, :T, 1] + car_boxes[:, :T, 3]) / 2], axis=2)   # [2,T,2]
    motion = np.full(T, np.nan)
    for t in range(1, T):
        if np.isnan(homography[t]).any():
            continue
        prev = centers[:, t - 1][~np.isnan(centers[:, t - 1]).any(1)]
        if not len(prev):
            continue
        p = prev.mean(0)
        m = np.linalg.norm(_h_apply(homography[t], p) - p)
        own = [np.linalg.norm(centers[k, t] - _h_apply(homography[t], centers[k, t - 1]))
               for k in range(2) if not np.isnan(centers[k, t - 1:t + 1]).any()]
        motion[t] = m + (np.mean(own) if own else 0.0)

    normal = ~stall_raw
    normal[0] = False
    # model A: the timestamps are right, motion is proportional to the interval
    rate = motion / np.where(dt > 0, dt, np.nan)
    mu_a = _local_median(rate, ts, window_s / 2, normal)
    # model B: motion is constant per content frame, n_t content frames per interval
    n = np.ones(T)
    for _ in range(3):
        mu_b = _local_median(motion / n, ts, window_s / 2, normal)
        reliable = ~np.isnan(motion) & ~np.isnan(mu_b) & (mu_b >= min_motion_px)
        n = np.where(reliable, np.clip(np.round(motion / np.where(reliable, mu_b, 1.0)), 1, max_steps), 1.0)
    # fundamental step: the most common motion may be 2-3 content frames, not one
    r = motion / np.where(reliable, mu_b, np.nan)
    sel = reliable & normal
    if sel.sum() >= 10:
        # mean, not median: when two-step frames are the majority the median misfit of k = 1 is 0
        frac = lambda k: float(np.mean(np.abs(k * r[sel] - np.round(k * r[sel]))))
        e1 = frac(1)
        for k in (2, 3, 4):
            if e1 > 0.08 and frac(k) < 0.15 and frac(k) < 0.5 * e1:
                mu_b = mu_b / k
                n = np.where(reliable, np.clip(np.round(k * r), 1, max_steps), 1.0)
                break
    use = reliable & normal & ~np.isnan(mu_a)
    if use.sum() < min_reliable * (T - 1):
        return passthrough
    res_a = np.median(np.abs(np.log(motion[use] / (mu_a[use] * dt[use]))))
    res_b = np.median(np.abs(np.log(motion[use] / (mu_b[use] * n[use]))))
    if not res_b < min_gain * res_a:
        return dict(passthrough, timing_sigma=0.0)      # the timestamps explain the motion: trust them

    fps = n[use].sum() / dt[use].sum()
    step = np.where(reliable, n / fps, dt)
    step[0] = 0.0
    content = ts[0] + np.cumsum(step)
    steps = np.where(reliable, n, 0).astype(int)
    return {"content_time": content, "stall": stall_raw & ~reliable, "steps": steps,
            "content_fps": float(fps), "recovered": True, "timing_sigma": 0.0}
