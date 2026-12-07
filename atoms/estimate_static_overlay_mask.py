"""L4 Atom: where the TV graphics are — textured pixels that never move while the picture does.

A broadcast / screen-recorded clip carries static overlays (timing tower, on-board inset frame,
logos). Their text is the most corner-rich thing in the picture, while a tracked car's ground is
motion-blurred tarmac, so a feature tracker fed the whole frame mostly sees overlays and the
"camera motion" it fits is the identity — the car's ground speed then collapses to its small
on-screen motion. RANSAC cannot fix that: the overlays are the majority.

Per pixel, over sampled frame pairs: is it textured (gradient), and if so, did its grey level stay
put? Pixels static in at least `static_share` of their textured samples are overlay; the mask is
closed and dilated so whole text blocks are covered. If the mask covers more than `max_cover` of
the frame, the camera itself is still (the ground is static too) and no mask is returned — masking
would remove the very ground the motion model needs. (Area, not the static share of textured
pixels: tracked-car shots have so little ground texture that overlay text dominates that share.)
Returns {"mask": uint8[H,W] (255 = overlay), "cover": area share, "static_share", "applied"}.
"""
import cv2
import numpy as np


def estimate_static_overlay_mask(video_path, max_frames, step=3, diff_grey=6.0, grad_min=25.0,
                                 static_share=0.9, min_textured_share=0.5, max_cover=0.45,
                                 close_px=15, dilate_px=6):
    """Estimate a mask of static, textured TV-graphic pixels from sampled frame pairs.

    Args:
        video_path: input video; max_frames: number of frames to scan.
        step: sample every step-th frame; diff_grey: max grey change still counted as static.
        grad_min: gradient magnitude for a pixel to count as textured.
        static_share, min_textured_share, max_cover: thresholds described in the module docstring.
        close_px, dilate_px: morphology sizes (px) applied to the mask.

    Returns:
        {"mask": uint8 [H, W] (255 = overlay), "cover", "static_share", "applied"}; an all-zero mask
        with applied=False when fewer than 4 frame pairs were sampled or cover > max_cover.

    Raises:
        IOError if no frame can be read."""
    cap = cv2.VideoCapture(video_path)
    prev, n_tex, n_static, pairs, t = None, None, None, 0, 0
    while t < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if t % step == 0:
            g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
            if prev is not None:
                grad = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
                tex = grad > grad_min
                if n_tex is None:
                    n_tex, n_static = np.zeros(g.shape, np.int32), np.zeros(g.shape, np.int32)
                n_tex += tex
                n_static += tex & (np.abs(g - prev) < diff_grey)
                pairs += 1
            prev = g
        t += 1
    cap.release()
    if prev is None:
        raise IOError(f"cannot read video: {video_path}")
    H, W = prev.shape
    if pairs < 4:
        return {"mask": np.zeros((H, W), np.uint8), "cover": 0.0, "static_share": float("nan"), "applied": False}
    seen = n_tex >= min_textured_share * pairs
    static = seen & (n_static >= static_share * np.maximum(n_tex, 1))
    share = float(static.sum() / max(seen.sum(), 1))
    mask = static.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * dilate_px + 1, 2 * dilate_px + 1)))
    cover = float(mask.mean() / 255)
    if cover > max_cover:
        return {"mask": np.zeros((H, W), np.uint8), "cover": cover, "static_share": share, "applied": False}
    return {"mask": mask, "cover": cover, "static_share": share, "applied": True}
