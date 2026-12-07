"""L4 Atom: zero-shot F1 car detection on every frame of a video (OWLv2).

Contract (see orchestration/atom_api.md): returns per-frame detections in original
pixel coordinates plus the true presentation timestamp of every decoded frame
(screen recordings are variable-frame-rate, so nominal fps must never be used).
"""
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms


def detect_cars_owlv2(video_path, processor, model, device, prompt, score_thresh,
                      max_seconds, stride=1, on_progress=None):
    """Run OWLv2 car detection on every `stride`-th frame of a video up to `max_seconds`.

    Args:
        video_path: input video; processor, model, device: OWLv2 processor, model and torch device.
        prompt: text query; score_thresh: minimum detection score; max_seconds: stop after this time (s).
        stride: detect on every stride-th frame (skipped frames get an empty detection array).
        on_progress: optional callback(fraction, message).

    Returns:
        {"timestamps": float [T] s (decoder presentation times), "detections": list of T arrays
        [n_t, 5] (xyxy pixels + score), "frame_size": (w, h)}.

    Raises:
        IOError if the video cannot be opened; ValueError if no frame was decoded."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    text = [[prompt]]
    timestamps, detections = [], []
    frame_size = None
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if ts > max_seconds:
            break
        h, w = frame.shape[:2]
        frame_size = (w, h)
        if index % stride:
            # skipped frame: no detector call; the track interpolation fills it in
            detections.append(np.zeros((0, 5)))
            timestamps.append(ts)
            index += 1
            continue
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(text=text, images=image, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
        with torch.no_grad():
            outputs = model(**inputs)
        # OWLv2 pads to a square of the longer side before resizing.
        side = max(w, h)
        result = processor.post_process_grounded_object_detection(
            outputs, threshold=score_thresh, target_sizes=torch.tensor([[side, side]]))[0]
        boxes = result["boxes"].float().cpu()
        scores = result["scores"].float().cpu()
        if len(boxes):
            keep = nms(boxes, scores, 0.3)
            boxes, scores = boxes[keep], scores[keep]
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h - 1)
        detections.append(np.concatenate(
            [boxes.numpy().reshape(-1, 4), scores.numpy().reshape(-1, 1)], axis=1))
        timestamps.append(ts)
        index += 1
        if on_progress is not None:
            on_progress(min(index / total, 1.0), f"detecting cars {index}/{total}")
    cap.release()
    if not timestamps:
        raise ValueError("video has no decodable frames")
    return {"timestamps": np.asarray(timestamps, dtype=np.float64),
            "detections": detections,
            "frame_size": frame_size}
