"""L4 Atom: pixels-per-metre at each car, from the car's own known length.

The car silhouette is modelled as a rectangle (apparent length L, apparent thickness T)
oriented along its on-screen direction of travel theta. Its axis-aligned box satisfies
    w = L|cos| + T|sin|,   h = L|sin| + T|cos|
which inverts exactly to  L = (w|cos| - h|sin|) / (cos^2 - sin^2).
with the thickness T = (h|cos| - w|sin|) / (cos^2 - sin^2). Near 45 deg the inversion is
ill-conditioned, and a box cut off by the frame edge is shorter than the car, so neither gives a
measurement. The rectangle is a top-down model: seen from above a car is ~2.8x longer than wide.
When the solution says otherwise (L < min_aspect x T, or T <= 0) the view is not top-down — a car
driving towards or away from the camera, foreshortened, its box height mostly the car's own
height — and the frame gives no measurement either.

Diagonal cars. Between ~25 and ~65 deg the exact inversion is ill-conditioned or returns a
silhouette that is not car-shaped (the body is not a rectangle and a cornering car's yaw is not its
direction of travel) — a whole hairpin can go unmeasured while the zoom control drifts. There the
car's own apparent aspect (median L/T over its well-conditioned frames) is assumed and L is the
least-squares solution of w = L(c + s/a), h = L(s + c/a), which is well-conditioned at every angle;
these fallback measurements get a looser `fallback_sigma`. A car with fewer than
`min_aspect_samples` well-conditioned frames (one that stays diagonal for the whole clip) uses
`default_aspect` instead, so it still gets a scale. Steep headings (a car driving towards
or away from the camera) get no fallback: there the aspect itself does not hold.

Box overshoot. A detector's box is slightly larger than the car itself (wing endplates, tyres,
shadow and a loose fit), so the length solved from it is too long; `box_overshoot` (box length /
car length) divides it out. 1.0 = boxes fit the car exactly (synthetic data).

Between measurements the scale is carried by the filter, but only up to `max_extrapolate_s`
seconds from the nearest one (when `timestamps` are given): the camera zoom says nothing about a
car moving to a different depth, so beyond that the scale, and with it the speed, is left unknown
instead of drifting.

Measurements are fused over time per car with a 1-D Kalman filter + RTS smoother in
log-scale. The ground homography supplies the camera's local zoom at the car between
frames (sqrt|det J| of H_t at the car) as a known control input, so the filter's random
walk only has to absorb what the camera model misses; without a homography the walk is
looser.
"""
import numpy as np


def _apply(Hm, p):
    """Apply the 3x3 homography Hm to the 2-D point p and return the dehomogenised point."""
    q = Hm @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def _local_zoom(Hm, p):
    """Local zoom factor of homography Hm at point p: sqrt(|det J|) of its Jacobian there."""
    x, y = p
    w = Hm[2, 0] * x + Hm[2, 1] * y + Hm[2, 2]
    u = (Hm[0, 0] * x + Hm[0, 1] * y + Hm[0, 2]) / w
    v = (Hm[1, 0] * x + Hm[1, 1] * y + Hm[1, 2]) / w
    J = np.array([[Hm[0, 0] - u * Hm[2, 0], Hm[0, 1] - u * Hm[2, 1]],
                  [Hm[1, 0] - v * Hm[2, 0], Hm[1, 1] - v * Hm[2, 1]]]) / w
    return np.sqrt(abs(np.linalg.det(J)))


def estimate_car_scale(car_boxes, homography, car_length_m, frame_size=None, edge_px=3.0, heading_window=7,
                       min_conditioning=0.35, process_sigma=0.01, free_sigma=0.03, meas_sigma=0.08,
                       min_aspect=1.5, timestamps=None, max_extrapolate_s=1.0, fallback_sigma=0.15,
                       diagonal_deg=(25.0, 65.0), min_aspect_samples=5, default_aspect=2.0, box_overshoot=1.0):
    """Estimate pixels per metre at each car per frame from its box and known length.

    Args:
        car_boxes: float array [n_cars, T, 4], xyxy pixels, NaN where missing.
        homography: ground motion [T, 3, 3] (frame t-1 -> t), NaN where unknown.
        car_length_m: real car length in m; box_overshoot: box length / car length.
        frame_size: optional (w, h) px; boxes within edge_px of the border give no measurement.
        timestamps: optional [T] s; limits extrapolation to max_extrapolate_s from a measurement.

    Returns:
        px_per_m float [n_cars, T], NaN where the car is absent or the scale is not estimated."""
    n_cars, T = car_boxes.shape[0], homography.shape[0]
    car_length_m = car_length_m * box_overshoot      # metres spanned by the box, not by the car
    scale = np.full((n_cars, T), np.nan)
    for k in range(n_cars):
        boxes = car_boxes[k, :T]
        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
        rel = np.full((T, 2), np.nan)          # car motion relative to the ground, frame t pixels
        log_zoom = np.zeros(T)
        has_zoom = np.zeros(T, bool)
        for t in range(1, T):
            if np.isnan(homography[t]).any() or np.isnan(centers[t - 1]).any():
                continue
            log_zoom[t], has_zoom[t] = np.log(_local_zoom(homography[t], centers[t - 1])), True
            if not np.isnan(centers[t]).any():
                rel[t] = centers[t] - _apply(homography[t], centers[t - 1])
        z = np.full(T, np.nan)
        zr = np.full(T, meas_sigma ** 2)            # per-measurement variance (log-scale)
        aspects, diag = [], {}                     # well-conditioned L/T; diagonal frames to retry
        half = heading_window // 2
        for t in range(T):
            if np.isnan(boxes[t]).any():
                continue
            if frame_size is not None and (boxes[t, 0] <= edge_px or boxes[t, 1] <= edge_px or
                                           boxes[t, 2] >= frame_size[0] - 1 - edge_px or
                                           boxes[t, 3] >= frame_size[1] - 1 - edge_px):
                continue
            window = rel[max(0, t - half): t + half + 1]
            window = window[~np.isnan(window).any(1)]
            if len(window) < 2:
                continue
            d = window.sum(0)
            if np.linalg.norm(d) < 1e-6:
                continue
            c, s = abs(d[0]) / np.linalg.norm(d), abs(d[1]) / np.linalg.norm(d)
            den = c * c - s * s
            w, h = boxes[t, 2] - boxes[t, 0], boxes[t, 3] - boxes[t, 1]
            heading = np.degrees(np.arctan2(s, c))
            is_diag = diagonal_deg[0] <= heading <= diagonal_deg[1]
            if abs(den) < min_conditioning:
                if is_diag:
                    diag[t] = (c, s, w, h)
                continue
            # w = L c + T s, h = L s + T c  =>  L = (w c - h s) / (c^2 - s^2), for either sign of den
            # (a mostly vertical car has den < 0 and L close to h)
            length_px = (w * c - h * s) / den
            thickness_px = (h * c - w * s) / den
            if length_px > 1 and thickness_px > 0 and length_px >= min_aspect * thickness_px:
                z[t] = np.log(length_px / car_length_m)
                aspects.append(length_px / thickness_px)
            elif is_diag:
                diag[t] = (c, s, w, h)
        if diag:
            a = float(np.median(aspects)) if len(aspects) >= min_aspect_samples else default_aspect
            for t, (c, s, w, h) in diag.items():
                u1, u2 = c + s / a, s + c / a
                length_px = (w * u1 + h * u2) / (u1 * u1 + u2 * u2)
                if length_px > 1:
                    z[t], zr[t] = np.log(length_px / car_length_m), fallback_sigma ** 2
        valid = ~np.isnan(z)
        if not valid.any():
            continue
        # forward Kalman with the camera zoom as control input, then RTS smoothing
        q = np.where(has_zoom, process_sigma ** 2, free_sigma ** 2)
        u = np.where(has_zoom, log_zoom, 0.0)
        xf, pf, xp, pp = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
        x, p = z[valid][0], 1.0
        for t in range(T):
            if t:
                x, p = x + u[t], p + q[t]
            xp[t], pp[t] = x, p
            if valid[t]:
                gain = p / (p + zr[t])
                x, p = x + gain * (z[t] - x), (1 - gain) * p
            xf[t], pf[t] = x, p
        xs = xf.copy()
        for t in range(T - 2, -1, -1):
            g = pf[t] / pp[t + 1]
            xs[t] = xf[t] + g * (xs[t + 1] - xp[t + 1])
        present = ~np.isnan(boxes).any(1)
        if timestamps is not None:
            ts = np.asarray(timestamps[:T], dtype=np.float64)
            measured_t = ts[valid]
            nearest = np.abs(ts[:, None] - measured_t[None, :]).min(1)
            present &= nearest <= max_extrapolate_s
        scale[k, present] = np.exp(xs[present])
    return scale
