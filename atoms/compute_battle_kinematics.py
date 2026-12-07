"""L4 Atom: ground speed of both cars, their separation, who leads, and the time gap.

Motion. Between frames t-1 and t a car's motion relative to the ground is
    d_t = (c_t - H_t c_{t-1}) / s_t            [metres, image-aligned axes]
with c the box centre, H_t the ground motion model and s_t the car's pixels-per-metre. H is either
one homography per frame shared by both cars [T,3,3] or one per car [2,T,3,3] (e.g. the
translation of the ground right around each car from local optical flow).
Summing d_t gives a chained position whose box-centre noise does *not* accumulate (it
telescopes: each c_t enters once with + and once with -), so the chained position is
"true position + independent per-frame noise" — exactly what a Kalman filter wants.
The chain is broken (a new segment starts, re-anchored by dead reckoning) wherever a
displacement cannot be measured (no homography, car missing), where the recording stalled
(interval > stall_factor x the median frame interval: the elapsed *content* time is
unknown — see recover_content_clock), or where a displacement is an outlier against its neighbours (Hampel test on the
per-frame velocity). A box touching the frame edge is cut off, so its centre is biased: such
frames give no measurement and the filter carries the car through them. In the filter a break is a large position disturbance, so the
smoother stays exact across it.

Filter. Per car, a constant-acceleration model [p, v, a] per image axis driven by white
jerk (`jerk_psd`, m^2/s^5), measured by the chained position (variance (pos_sigma_px / s_t)^2, plus
(speed x timing_sigma)^2 when the clock is uncertain), run forward and then RTS-smoothed (offline: zero lag, uses future frames). Speed is |v|;
its smoothed standard deviation is returned and frames whose speed is too uncertain
(`max_speed_std_kmh`) are left empty. All dynamics run on the content clock (when the
recording's timestamps jitter, recover_content_clock supplies it; otherwise it is the true
presentation time); the returned "timestamps" are the recorded ones, for display.

Separation. c_0 - c_1 in the same frame, divided by the geometric mean of the two scales,
smoothed by the same filter with innovation gating (no camera model involved, so camera
errors cancel). The along-track gap is its projection on the common direction of travel
(sum of the smoothed velocity vectors); the sign says who leads; the time gap is that
distance divided by the trailing car's speed.
"""
import numpy as np


def _apply_h(Hm, p):
    """Apply the 3x3 homography Hm to the 2-D point p and return the dehomogenised point."""
    q = Hm @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def _ca_smooth(ts, z, r, new_seg, stall, jerk_psd, median_dt, init_v=None, gate_chi2=None,
               reanchor_var=1e4, stall_vel_var=25.0):
    """Constant-acceleration Kalman + RTS smoother, two independent axes sharing one covariance.
    z [T,2] positions (NaN = no measurement), r [T] measurement variance per axis.
    Returns smoothed states [T,3,2], covariances [T,3,3], or None if nothing was measured."""
    T = len(ts)
    measured = ~np.isnan(z).any(1)
    if not measured.any():
        return None
    first, last = np.flatnonzero(measured)[[0, -1]]
    xs = np.full((T, 3, 2), np.nan)
    Ps = np.full((T, 3, 3), np.nan)
    xf, Pf, xp, Pp, Fs = (np.zeros((T, 3, 2)), np.zeros((T, 3, 3)), np.zeros((T, 3, 2)),
                          np.zeros((T, 3, 3)), np.zeros((T, 3, 3)))
    x = np.zeros((3, 2))
    x[0] = z[first]
    if init_v is not None:
        x[1] = init_v
    P = np.diag([r[first], 30.0 ** 2 if init_v is not None else 60.0 ** 2, 30.0 ** 2])
    F = np.eye(3)
    for t in range(first, last + 1):
        if t > first:
            h = median_dt if stall[t] else ts[t] - ts[t - 1]
            F = np.array([[1.0, h, h * h / 2], [0.0, 1.0, h], [0.0, 0.0, 1.0]])
            Q = jerk_psd * np.array([[h ** 5 / 20, h ** 4 / 8, h ** 3 / 6],
                                     [h ** 4 / 8, h ** 3 / 3, h ** 2 / 2],
                                     [h ** 3 / 6, h ** 2 / 2, h]])
            if new_seg[t]:
                Q[0, 0] += reanchor_var
            if stall[t]:
                Q[1, 1] += stall_vel_var
            x, P = F @ x, F @ P @ F.T + Q
        xp[t], Pp[t], Fs[t] = x, P, F
        if measured[t]:
            S = P[0, 0] + r[t]
            innov = z[t] - x[0]
            if gate_chi2 is None or (innov ** 2).sum() / S <= gate_chi2:
                K = P[:, 0] / S
                x = x + np.outer(K, innov)
                P = P - np.outer(K, P[0])
        xf[t], Pf[t] = x, P
    xs[last], Ps[last] = xf[last], Pf[last]
    for t in range(last - 1, first - 1, -1):
        G = np.linalg.solve(Pp[t + 1].T, (Pf[t] @ Fs[t + 1].T).T).T     # Pf F' Pp^-1
        xs[t] = xf[t] + G @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + G @ (Ps[t + 1] - Pp[t + 1]) @ G.T
    return xs, Ps


def _hampel_flags(v, ts, half_window_s, k_sigma, floor, rel_tol):
    """rel_tol[t]: relative velocity error that timestamp jitter alone can cause on interval t."""
    flags = np.zeros(len(v), bool)
    valid = ~np.isnan(v).any(1)
    for t in np.flatnonzero(valid):
        sel = valid & (np.abs(ts - ts[t]) <= half_window_s)
        if sel.sum() < 5:
            continue
        med = np.median(v[sel], axis=0)
        spread = 1.4826 * np.median(np.linalg.norm(v[sel] - med, axis=1))
        flags[t] = np.linalg.norm(v[t] - med) > max(floor, k_sigma * spread,
                                                     k_sigma * rel_tol[t] * np.linalg.norm(med))
    return flags


def compute_battle_kinematics(car_boxes, homography, scale, timestamps, content_time=None, stall=None,
                              timing_sigma=0.0, frame_size=None, edge_px=3.0, pos_sigma_px=1.5, jerk_psd=2000.0, stall_factor=4.0, outlier_window_s=0.3,
                              outlier_sigma=3.0, outlier_floor_mps=6.0, max_speed_std_kmh=10.0,
                              sep_gate_chi2=16.0):
    """Smoothed speed of both cars, their separation, the leader and the time gap per frame.

    Args:
        car_boxes: float array [2, T, 4], xyxy pixels, NaN where the car is missing.
        homography: ground motion [T, 3, 3] shared by both cars, or [2, T, 3, 3] per car.
        scale: pixels per metre at each car [2, T].
        timestamps: recorded presentation times [T] in s; content_time: optional recovered clock [T] s.
        stall: optional bool [T] marking stalled intervals (default: dt > stall_factor x median dt).
        timing_sigma: timestamp jitter std in s; frame_size: (w, h) px, enables the frame-edge test.

    Returns:
        dict with "timestamps", "content_time" [T] s; "speed_kmh", "speed_std_kmh" [2, T];
        "distance_m", "along_gap_m" [T] m; "leader" [T] (0 / 1, -1 unknown); "time_gap_s" [T];
        "chain_breaks" [2]; "stalls" (number of stalled intervals)."""
    homography = np.asarray(homography, dtype=np.float64)
    per_car = homography.ndim == 4
    T = homography.shape[-3]
    recorded = np.asarray(timestamps[:T], dtype=np.float64)
    ts = recorded if content_time is None else np.asarray(content_time[:T], dtype=np.float64)
    dt = np.zeros(T)
    dt[1:] = np.diff(ts)
    median_dt = float(np.median(dt[1:])) if T > 1 else 1.0
    if stall is None:
        stall = dt > stall_factor * median_dt
    stall = np.asarray(stall[:T], bool).copy()
    stall[0] = False
    centers = np.stack([(car_boxes[:, :T, 0] + car_boxes[:, :T, 2]) / 2,
                        (car_boxes[:, :T, 1] + car_boxes[:, :T, 3]) / 2], axis=2)   # [2,T,2]
    present = ~np.isnan(centers).any(2) & ~np.isnan(scale[:, :T])
    measurable = present.copy()
    if frame_size is not None:
        b = car_boxes[:, :T]
        with np.errstate(invalid="ignore"):
            at_edge = ((b[..., 0] <= edge_px) | (b[..., 1] <= edge_px) |
                       (b[..., 2] >= frame_size[0] - 1 - edge_px) | (b[..., 3] >= frame_size[1] - 1 - edge_px))
        measurable &= ~at_edge

    speed = np.full((2, T), np.nan)
    speed_std = np.full((2, T), np.nan)
    velocity = np.full((2, T, 2), np.nan)          # smoothed, m/s, image-aligned axes
    n_breaks = np.zeros(2, int)
    for k in range(2):
        Hk = homography[k] if per_car else homography
        d = np.full((T, 2), np.nan)
        for t in range(1, T):
            if measurable[k, t] and measurable[k, t - 1] and not stall[t] and not np.isnan(Hk[t]).any():
                d[t] = (centers[k, t] - _apply_h(Hk[t], centers[k, t - 1])) / scale[k, t]
        v_raw = d / np.where(dt > 0, dt, np.nan)[:, None]
        rel_tol = np.sqrt(2) * timing_sigma / np.where(dt > 0, dt, np.inf)
        outlier = _hampel_flags(v_raw, ts, outlier_window_s / 2, outlier_sigma, outlier_floor_mps, rel_tol)
        d[outlier] = np.nan
        v_ok = v_raw.copy()
        v_ok[outlier] = np.nan

        # chained position, re-anchored by dead reckoning at every break
        z = np.full((T, 2), np.nan)
        new_seg = np.zeros(T, bool)
        last_t = None
        for t in np.flatnonzero(measurable[k]):
            if last_t is not None and t == last_t + 1 and not np.isnan(d[t]).any():
                z[t] = z[last_t] + d[t]
            else:
                if last_t is None:
                    z[t] = 0.0
                else:
                    near = ~np.isnan(v_ok).any(1) & (np.abs(ts - ts[t]) <= 0.5)
                    v_est = np.median(v_ok[near], axis=0) if near.any() else np.zeros(2)
                    z[t] = z[last_t] + v_est * (ts[t] - ts[last_t])
                    new_seg[t] = True
                    n_breaks[k] += 1
            last_t = t
        good_v = v_ok[~np.isnan(v_ok).any(1)]
        typical_speed = float(np.median(np.linalg.norm(good_v, axis=1))) if len(good_v) else 0.0
        r = np.where(measurable[k], (pos_sigma_px / scale[k, :T]) ** 2 + (typical_speed * timing_sigma) ** 2, np.nan)
        init_v = np.median(good_v[:10], axis=0) if len(good_v) else None
        out = _ca_smooth(ts, z, r, new_seg, stall, jerk_psd, median_dt, init_v=init_v)
        if out is None:
            continue
        xs, Ps = out
        sp = np.linalg.norm(xs[:, 1], axis=1) * 3.6
        sd = np.sqrt(np.clip(Ps[:, 1, 1], 0, None)) * 3.6
        ok = present[k] & ~np.isnan(sp) & (sd <= max_speed_std_kmh)
        speed[k, ok], speed_std[k, ok] = sp[ok], sd[ok]
        velocity[k, ok] = xs[ok, 1]

    both = present[0] & present[1]
    pair_scale = np.sqrt(scale[0, :T] * scale[1, :T])
    sep = np.full((T, 2), np.nan)
    both_meas = measurable[0] & measurable[1]
    sep[both_meas] = (centers[0, both_meas] - centers[1, both_meas]) / pair_scale[both_meas, None]
    r_sep = np.where(both_meas, 2 * (pos_sigma_px / pair_scale) ** 2, np.nan)
    out = _ca_smooth(ts, sep, r_sep, np.zeros(T, bool), stall, jerk_psd, median_dt, gate_chi2=sep_gate_chi2)

    distance_m = np.full(T, np.nan)
    along_m = np.full(T, np.nan)
    leader = np.full(T, -1)
    time_gap_s = np.full(T, np.nan)
    if out is not None:
        sep_s = out[0][:, 0]
        for t in np.flatnonzero(both & ~np.isnan(sep_s).any(1)):
            distance_m[t] = np.linalg.norm(sep_s[t])
            h = np.nansum(velocity[:, t], axis=0)
            if np.isnan(velocity[:, t]).all() or np.linalg.norm(h) < 1e-6:
                continue
            along = float(sep_s[t] @ (h / np.linalg.norm(h)))
            along_m[t] = abs(along)
            leader[t] = 0 if along > 0 else 1
            trailing_speed = speed[1 - leader[t], t] / 3.6
            if trailing_speed > 1.0:
                time_gap_s[t] = abs(along) / trailing_speed
    return {"timestamps": recorded, "content_time": ts, "speed_kmh": speed, "speed_std_kmh": speed_std,
            "distance_m": distance_m, "along_gap_m": along_m, "leader": leader,
            "time_gap_s": time_gap_s, "chain_breaks": n_breaks, "stalls": int(stall.sum())}
