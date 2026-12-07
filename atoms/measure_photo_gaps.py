"""L4 Atom: metric distance between every pair of cars in a single still image.

The separation of the box centres is divided by the geometric mean of the two cars' pixels-per-metre
(the same pair scale the video uses, so a perspective view with the cars at different depths is
split fairly). When one car has no scale (box cut by the frame edge) the other car's scale alone
is used and the pair is marked `one_scale`.

Distance = centre to centre. Along / lateral split it on the cars' common axis: each car's heading
is known only up to a mirror (/ or \\) from one image, so per car the mirror candidate that lines up
better with the line between the two cars is taken, and the two unit axes are averaged. Two cars
racing in line are close to that line, so the choice is safe for them; for side-by-side cars the
lateral part is the meaningful one.
"""
import numpy as np


def measure_photo_gaps(boxes, px_per_m, heading_deg):
    """Centre-to-centre, along-axis and lateral distance in metres between every pair of cars.

    Args:
        boxes: [n, 4] xyxy pixels.
        px_per_m: [n] pixels per metre per car (NaN = no scale).
        heading_deg: [n] heading in degrees, 0..90 and mirror-ambiguous (NaN = unknown).

    Returns:
        {"distance_m", "along_m", "lateral_m": symmetric float [n, n] in m (NaN where unmeasured),
        "one_scale": bool [n, n], true where only one car's scale was available}."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    n = len(boxes)
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    dist, along, lateral = (np.full((n, n), np.nan) for _ in range(3))
    one_scale = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = px_per_m[i], px_per_m[j]
            ok = np.isfinite([si, sj])
            if not ok.any():
                continue
            scale = np.sqrt(si * sj) if ok.all() else (si if ok[0] else sj)
            d = (centers[j] - centers[i]) / scale
            norm = np.linalg.norm(d)
            dist[i, j] = dist[j, i] = norm
            one_scale[i, j] = one_scale[j, i] = not ok.all()
            if norm < 1e-9:
                continue
            axes = []
            for k in (i, j):
                if not np.isfinite(heading_deg[k]):
                    continue
                th = np.radians(heading_deg[k])
                cands = [np.array([np.cos(th), np.sin(th)]), np.array([np.cos(th), -np.sin(th)])]
                u = max(cands, key=lambda c: abs(c @ d))
                axes.append(u if u @ d >= 0 else -u)
            if not axes:
                continue
            u = np.sum(axes, 0)
            u /= np.linalg.norm(u)
            along[i, j] = along[j, i] = abs(d @ u)
            lateral[i, j] = lateral[j, i] = abs(d[0] * u[1] - d[1] * u[0])
    return {"distance_m": dist, "along_m": along, "lateral_m": lateral, "one_scale": one_scale}
