"""Harness: validate the speed / gap geometry against exact ground truth.

Renders a textured ground seen by a moving camera and two rectangular cars with known
trajectories, then feeds ground-truth boxes (+ detector-like noise) to the measure_battle
molecule. Two scenarios:

  basic  pan + 15 % zoom, constant speeds 288 / 281 km/h, 15 m gap, clean 30 fps video.
  hard   the same plus a perspective tilt (scale differs across the frame), both cars
         braking 288 -> 162 km/h at 3.5 g, a 7 m gap, and a screen recording: 60 Hz slots
         showing 30 fps content (every frame repeated) after a 0.4 s initial freeze. The
         recording goes through the real working-copy step (frozen-frame removal) first.
  jitter the hard scene recorded like a real screen capture of a 50 fps broadcast: shown on a
         120 Hz display with 0-1 vsync of random latency, captured at 60 Hz, so the kept frames
         arrive at 16.7 / 33 ms intervals that do not match the content clock (tests
         recover_content_clock). Errors are measured against each frame's true content time.

Usage: python tests/synthetic_geometry_check.py [OUT.mp4] [homography|local_flow]
OUT.mp4 defaults to outputs/synthetic/syn.mp4 in the repository; the hard and jitter scenarios
are written next to it as syn_hard.mp4 and syn_jitter.mp4.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from molecules.measure_battle import measure_battle

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "synthetic", "syn.mp4")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
MOTION = sys.argv[2] if len(sys.argv) > 2 else "homography"
W, H = 1280, 720
S = 9.0                       # texture pixels per metre
L, WIDTH = 5.63, 2.0
heading = np.deg2rad(12)
u = np.array([np.cos(heading), np.sin(heading)])
start = np.array([60.0, 150.0])           # metres, position of car A at t=0

rng = np.random.default_rng(0)
# multi-scale texture (like gravel, kerbs and grass) so coarse pyramid levels have structure
tex = sum(cv2.GaussianBlur(rng.normal(0, 1, (3000, 7000)).astype(np.float32), (0, 0), s) * s for s in (1.5, 5, 14))
tex = cv2.normalize(tex, None, 30, 220, cv2.NORM_MINMAX).astype(np.uint8)
tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)


def braking_profile(v0, v1, t_brake, decel):
    """distance(t), speed(t) for: constant v0, brake at `decel` from t_brake until v1, then v1."""
    t_end = t_brake + (v0 - v1) / decel
    def speed(t):
        """Speed (m/s) at times t."""
        return np.where(t < t_brake, v0, np.where(t < t_end, v0 - decel * (t - t_brake), v1))
    def dist(t):
        """Distance travelled (m) since t = 0 at times t."""
        d1 = v0 * np.minimum(t, t_brake)
        tb = np.clip(t - t_brake, 0, t_end - t_brake)
        d2 = v0 * tb - decel * tb ** 2 / 2
        d3 = v1 * np.clip(t - t_end, 0, None)
        return d1 + d2 + d3
    return dist, speed


SCENARIOS = {
    "basic": dict(seconds=6, tilt=0.0, gap0=15.0,
                  car_a=braking_profile(80.0, 80.0, 99, 1), car_b=braking_profile(78.0, 78.0, 99, 1),
                  recording=None),
    "hard": dict(seconds=6, tilt=3.5e-4, gap0=7.0,
                 car_a=braking_profile(80.0, 45.0, 2.0, 35.0), car_b=braking_profile(79.0, 45.0, 2.25, 35.0),
                 recording=dict(slot_hz=60, content_fps=30, freeze_s=0.4)),
    "jitter": dict(seconds=6, tilt=3.5e-4, gap0=7.0,
                   car_a=braking_profile(80.0, 45.0, 2.0, 35.0), car_b=braking_profile(79.0, 45.0, 2.25, 35.0),
                   recording=dict(slot_hz=60, content_fps=50, display_hz=120, jitter_vsyncs=1, freeze_s=0.0)),
}


def slot_content(rec, seconds):
    """Content time shown in each recorder slot."""
    slots = np.arange(int(seconds * rec["slot_hz"])) / rec["slot_hz"]
    if rec.get("display_hz"):
        tau = np.arange(int(seconds * rec["content_fps"]) + 1) / rec["content_fps"]
        shown = (np.ceil(tau * rec["display_hz"] - 1e-9)
                 + rng.integers(0, rec["jitter_vsyncs"] + 1, len(tau))) / rec["display_hz"]
        shown = np.maximum.accumulate(shown)
        content = tau[np.clip(np.searchsorted(shown, slots, side="right") - 1, 0, None)]
    else:
        content = np.floor(slots * rec["content_fps"]) / rec["content_fps"]
    content[slots < rec["freeze_s"]] = 0.0
    return slots, content


def camera(tau, sc, pa, pb):
    """Ground-texture-to-image 3x3 matrix at content time tau.

    The camera follows the pair's midpoint with a sinusoidal lag along the heading, zooms in
    linearly by 15 % over the scenario, and applies the scenario's perspective tilt about the
    image centre."""
    cam = (pa + pb) / 2 - u * (3.0 * np.sin(1.3 * tau))     # camera lags / leads the pair
    zoom = 1.0 + 0.15 * tau / sc["seconds"]
    A = np.array([[zoom, 0, W / 2 - zoom * cam[0] * S], [0, zoom, H / 2 - zoom * cam[1] * S], [0, 0, 1]])
    c = np.array([[1, 0, W / 2], [0, 1, H / 2], [0, 0, 1.0]])
    tilt = np.array([[1, 0, 0], [0, 1, 0], [0, sc["tilt"], 1.0]])
    return c @ tilt @ np.linalg.inv(c) @ A


def render(tau, sc):
    """Render the synthetic frame at content time tau.

    Returns:
        (frame BGR uint8 [H, W, 3], exact boxes float [2, 4] xyxy pixels of car A then car B)."""
    (dist_a, _), (dist_b, _) = sc["car_a"], sc["car_b"]
    pa = start + u * dist_a(tau)
    pb = start + u * dist_b(tau) - u * sc["gap0"]
    M = camera(tau, sc, pa, pb)
    frame = cv2.warpPerspective(tex, M, (W, H))
    boxes = []
    for p, color in ((pa, (0, 135, 255)), (pb, (40, 30, 220))):
        corners = cv2.boxPoints(((p[0] * S, p[1] * S), (L * S, WIDTH * S), float(np.rad2deg(heading))))
        img = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), M).reshape(-1, 2)
        cv2.fillPoly(frame, [img.astype(np.int32)], color)
        boxes.append(np.concatenate([img.min(0), img.max(0)]))
    return frame, np.array(boxes)


def run(name, sc, out_path):
    """Render one scenario, run measure_battle on noisy exact boxes and print the errors.

    Scenarios with a recording are rendered per recorder slot and passed through the real
    working-copy step; errors are measured against each kept frame's true content time,
    over the inner part of the clip (0.5 s trimmed at each end, plus any initial freeze).

    Returns:
        (kin, times [n] s, gt_speed [2, n] km/h, gt_gap [n] m)."""
    rec = sc["recording"]
    if rec is None:
        fps = 30
        times = np.arange(sc["seconds"] * fps) / fps
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        for tau in times:
            writer.write(render(tau, sc)[0])
        writer.release()
        video = out_path
    else:
        slots, content = slot_content(rec, sc["seconds"])
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), rec["slot_hz"], (W, H))
        cache = {}
        for tau in content:
            if tau not in cache:
                cache = {tau: render(tau, sc)[0]}
            writer.write(cache[tau])
        writer.release()
        from orchestration.diplomat import make_working_copy
        video = make_working_copy(out_path, os.path.dirname(out_path) or ".", sc["seconds"])
        os.replace(video, out_path.replace(".mp4", "_working.mp4"))
        video = out_path.replace(".mp4", "_working.mp4")
        cap = cv2.VideoCapture(video)
        times = []
        while cap.read()[0]:
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        cap.release()
        times = np.asarray(times)
        content_of_kept = content[np.clip(np.round(times * rec["slot_hz"]).astype(int), 0, len(content) - 1)]
        print(f"[{name}] recording: {len(slots)} frames -> {len(times)} after frozen-frame removal")
    true_t = times if rec is None else content_of_kept
    n = len(times)
    boxes = np.full((2, n, 4), np.nan)
    for i, tau in enumerate(true_t):
        boxes[:, i] = render(tau, sc)[1] + rng.normal(0, 1.0, (2, 4))

    kin = measure_battle(video, boxes, [b for b in boxes.transpose(1, 0, 2)], times, {"car_length_m": L, "motion": MOTION, "box_overshoot": 1.0})   # exact boxes
    (dist_a, speed_a), (dist_b, speed_b) = sc["car_a"], sc["car_b"]
    gt_speed = np.stack([speed_a(true_t), speed_b(true_t)]) * 3.6
    gt_gap = dist_a(true_t) - dist_b(true_t) + sc["gap0"]
    t_from = 0.5 if rec is None else rec["freeze_s"] + 0.5
    inner = (true_t >= t_from) & (true_t <= sc["seconds"] - 0.5)
    print(f"[{name}]")
    for k, label in enumerate("AB"):
        err = kin["speed_kmh"][k, inner] - gt_speed[k, inner]
        print(f"  speed {label}: MAE {np.nanmean(np.abs(err)):.2f} km/h, max err {np.nanmax(np.abs(err)):.1f} km/h, "
              f"true {gt_speed[k, inner].min():.0f}-{gt_speed[k, inner].max():.0f} km/h")
    err_gap = kin["along_gap_m"][inner] - gt_gap[inner]
    err_tg = kin["time_gap_s"][inner] - gt_gap[inner] / (gt_speed[1, inner] / 3.6)
    print(f"  gap MAE {np.nanmean(np.abs(err_gap)):.2f} m (max {np.nanmax(np.abs(err_gap)):.2f}, true "
          f"{gt_gap[inner].min():.1f}-{gt_gap[inner].max():.1f} m), time-gap MAE {np.nanmean(np.abs(err_tg)):.3f} s, "
          f"leader correct {np.mean(kin['leader'][inner] == 0):.0%}")
    print(f"  valid speed frames {np.mean(~np.isnan(kin['speed_kmh'][:, inner])):.0%}, "
          f"chain breaks {kin['chain_breaks'].tolist()}, stalls {kin['stalls']}"
          + (f", content clock recovered at {kin['clock']['content_fps']:.2f} fps" if kin.get("clock", {}).get("recovered") else ""))
    return kin, times, gt_speed, gt_gap


if __name__ == "__main__":
    for name, sc in SCENARIOS.items():
        run(name, sc, OUT if name == "basic" else OUT.replace(".mp4", f"_{name}.mp4"))
