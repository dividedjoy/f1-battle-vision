"""L4 Atom: per-car local background image motion (camera-motion compensation under parallax).

A drone/helicopter camera translates, so distant stands and the track next to the car
move differently on screen. For each car we track features only on the ground band
around and below the car's contact patch (all car boxes masked out), with a
forward-backward LK consistency check, and take the median flow. That vector is how a
*stationary* point at the car's location would move between frames. Static TV graphics are
excluded with `overlay_mask` when given.
"""
import cv2
import numpy as np


def estimate_local_background_flow(video_path, car_boxes, all_boxes_per_frame, max_frames,
                                   min_points=8, overlay_mask=None, on_progress=None):
    """Median background optical flow in a ground band around each car, per frame pair.

    Args:
        video_path: input video.
        car_boxes: float [n_cars, T, 4], xyxy pixels, NaN where missing.
        all_boxes_per_frame: per frame, every detected car box (masked out, dilated).
        max_frames: upper bound on T; min_points: minimum forward-backward-consistent features.
        overlay_mask: optional uint8 [H, W], 255 = static graphics to exclude.
        on_progress: optional callback(fraction, message).

    Returns:
        flow float [n_cars, T, 2], px per frame from t-1 to t, NaN where not measured (row 0 always NaN).

    Raises:
        IOError if the first frame cannot be read."""
    n_cars, T = car_boxes.shape[0], min(car_boxes.shape[1], max_frames)
    flow = np.full((n_cars, T, 2), np.nan)
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    if not ok:
        raise IOError(f"cannot read video: {video_path}")
    prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = prev.shape
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for t in range(1, T):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        car_mask = np.full((H, W), 255, np.uint8) if overlay_mask is None else cv2.bitwise_not(overlay_mask)
        for b in all_boxes_per_frame[t - 1]:
            bw, bh = b[2] - b[0], b[3] - b[1]
            cv2.rectangle(car_mask, (int(b[0] - 0.15 * bw), int(b[1] - 0.3 * bh)),
                          (int(b[2] + 0.15 * bw), int(b[3] + 0.3 * bh)), 0, -1)
        for k in range(n_cars):
            b = car_boxes[k, t - 1]
            if np.isnan(b).any():
                continue
            bw, bh = b[2] - b[0], b[3] - b[1]
            x1, x2 = int(max(0, b[0] - bw)), int(min(W, b[2] + bw))
            y1, y2 = int(max(0, (b[1] + b[3]) / 2)), int(min(H, b[3] + 1.5 * bh))
            region = np.zeros((H, W), np.uint8)
            region[y1:y2, x1:x2] = 255
            region &= car_mask
            p0 = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.005,
                                         minDistance=4, mask=region)
            if p0 is None or len(p0) < min_points:
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **lk)
            pb, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **lk)
            fb_err = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 1.0)
            if good.sum() < min_points:
                continue
            flow[k, t] = np.median((p1 - p0).reshape(-1, 2)[good], axis=0)
        prev = gray
        if on_progress is not None:
            on_progress(t / T, f"background motion {t}/{T}")
    cap.release()
    return flow
