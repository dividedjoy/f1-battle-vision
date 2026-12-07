"""L4 Atom: one camera-motion model per frame pair — a RANSAC homography of the ground.

The track surface around the battling pair is close to a plane, so the image motion of every
stationary ground point between frames t-1 and t is a single homography H_t. Features are
tracked (forward-backward checked pyramidal LK) on the ground in a window around the pair,
with every car box (dilated, to cover shadow and spray) masked out; MAGSAC++ then rejects
whatever does not move with the ground — car remnants, shadows, stands with parallax, static
TV overlays. Both cars share the same model, so features contaminating one car's
neighbourhood can no longer drag only that car's speed down.

Static TV graphics (timing tower, insets, logos) are removed with `overlay_mask` when given:
they are the most corner-rich thing in a tracked-car shot and, as the majority, would win the
RANSAC vote for "no camera motion".

Periodic ground texture (kerb stripes, painted lettering) lets LK lock one period off when the
ground moves fast, and the forward-backward check cannot see it (the wrong match is consistent
both ways). So LK is started from three guesses — zero motion, the previous frame's model and
that model applied twice (a screen recording advances 1-3 broadcast frames per captured frame) —
and the fit with the most inliers wins.

When the inliers are few or cover too small an area for a stable projective fit, a 4-DoF
similarity (pan, rotation, zoom) is fitted instead. If even that fails the frame pair has no
model (NaN) and downstream treats it as a break in the motion chain.
"""
import cv2
import numpy as np


def _similarity_to_h(a):
    """Turn a 2x3 affine (similarity) matrix into a 3x3 homography."""
    return np.vstack([a, [0.0, 0.0, 1.0]])


def _fit(prev, gray, p0, guess, region, lk, fb_max_px, ransac_px, min_inliers,
         min_projective_inliers, min_projective_cover):
    """LK (optionally started from a guessed model) + MAGSAC homography, similarity fallback."""
    if guess is None:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, None, **lk)
    else:
        init = cv2.perspectiveTransform(p0.astype(np.float32), guess).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p0, init, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    pb, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, p0.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
    good = (st.ravel() == 1) & (st_b.ravel() == 1) & (fb < fb_max_px)
    a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
    if len(a) < 2 * min_inliers:
        return None, 0
    Hm, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, ransac_px, maxIters=3000, confidence=0.999)
    if Hm is not None:
        inl = inl.ravel().astype(bool)
        count = int(inl.sum())
        cover = cv2.contourArea(cv2.convexHull(a[inl].astype(np.float32))) / float(region.sum() / 255 + 1)
        if count >= min_projective_inliers and cover >= min_projective_cover:
            return Hm, count
    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=ransac_px,
                                         maxIters=3000, confidence=0.999)
    if A is not None and int(inl.sum()) >= min_inliers:
        return _similarity_to_h(A), int(inl.sum())
    return None, 0


def estimate_ground_motion(video_path, pair_boxes, all_boxes_per_frame, max_frames,
                           margin_lengths=4.0, max_corners=800, min_inliers=12,
                           min_projective_inliers=40, min_projective_cover=0.08,
                           ransac_px=1.5, fb_max_px=0.7, overlay_mask=None, on_progress=None):
    """Fit one ground homography per consecutive frame pair around the battling pair.

    Args:
        video_path: input video (read sequentially with OpenCV).
        pair_boxes: float [n_cars, T, 4], xyxy pixels of the analysed cars, NaN where missing.
        all_boxes_per_frame: per frame, every detected car box (masked out of the ground).
        max_frames: upper bound on T; overlay_mask: optional uint8 [H, W], 255 = static graphics.
        margin_lengths: half-size of the local window around the pair, in car box lengths.
        on_progress: optional callback(fraction, message).

    Returns:
        {"homography": [T, 3, 3] mapping frame t-1 -> t pixels (NaN where no model; row 0 always NaN),
        "inliers": int [T], "frame_size": (W, H)}.

    Raises:
        IOError if the first frame cannot be read."""
    T = min(pair_boxes.shape[1], max_frames)
    homography = np.full((T, 3, 3), np.nan)
    n_inliers = np.zeros(T, int)
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    if not ok:
        raise IOError(f"cannot read video: {video_path}")
    prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = prev.shape
    lk = dict(winSize=(21, 21), maxLevel=4,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    last = None
    for t in range(1, T):
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ground = np.full((H, W), 255, np.uint8) if overlay_mask is None else cv2.bitwise_not(overlay_mask)
        for b in all_boxes_per_frame[t - 1]:
            bw, bh = b[2] - b[0], b[3] - b[1]
            cv2.rectangle(ground, (int(b[0] - 0.25 * bw), int(b[1] - 0.4 * bh)),
                          (int(b[2] + 0.25 * bw), int(b[3] + 0.4 * bh)), 0, -1)
        regions = []
        pair = pair_boxes[:, t - 1]
        pair = pair[~np.isnan(pair).any(1)]
        if len(pair):
            size = np.max(np.maximum(pair[:, 2] - pair[:, 0], pair[:, 3] - pair[:, 1]))
            m = margin_lengths * size
            x1, y1 = int(max(0, pair[:, 0].min() - m)), int(max(0, pair[:, 1].min() - m))
            x2, y2 = int(min(W, pair[:, 2].max() + m)), int(min(H, pair[:, 3].max() + m))
            local = np.zeros((H, W), np.uint8)
            local[y1:y2, x1:x2] = 255
            regions.append(local & ground)
        regions.append(ground)          # whole frame as the fallback

        guesses = [None] if last is None else [None, last, last @ last]
        for region in regions:
            p0 = cv2.goodFeaturesToTrack(prev, maxCorners=max_corners, qualityLevel=0.003,
                                         minDistance=5, mask=region)
            if p0 is None or len(p0) < 2 * min_inliers:
                continue
            best = (None, 0)
            for guess in guesses:
                model, count = _fit(prev, gray, p0, guess, region, lk, fb_max_px, ransac_px, min_inliers,
                                    min_projective_inliers, min_projective_cover)
                if model is not None and count > best[1]:
                    best = (model, count)
            if best[0] is not None:
                homography[t], n_inliers[t] = best[0] / best[0][2, 2], best[1]
                break
        last = None if np.isnan(homography[t]).any() else homography[t]
        prev = gray
        if on_progress is not None:
            on_progress(t / T, f"ground motion {t}/{T}")
    cap.release()
    return {"homography": homography, "inliers": n_inliers, "frame_size": (W, H)}
