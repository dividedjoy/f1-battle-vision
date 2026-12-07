"""L4 Atom: zero-shot F1 car detection in one still photo (OWLv2).

Contract (see orchestration/atom_api.md): boxes are xyxy in original photo pixels,
non-maximum-suppressed at IoU 0.3, sorted by score, capped at `max_boxes`.
"""
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms


def detect_cars_in_photo_owlv2(image_rgb, processor, model, device, prompt, score_thresh, max_boxes=50):
    """Detect F1 cars in one RGB photo with OWLv2 and a single text prompt.

    Args:
        image_rgb: uint8 RGB photo [H, W, 3].
        processor, model, device: Hugging Face OWLv2 processor and model, and their torch device.
        prompt: text query (e.g. "a Formula 1 car"); score_thresh: minimum detection score.
        max_boxes: maximum number of boxes kept after NMS.

    Returns:
        float array [n, 5]: x1, y1, x2, y2 (pixels, clamped to the photo) and score; boxes smaller
        than 2 px on a side are dropped."""
    image = Image.fromarray(image_rgb)
    w, h = image.size
    inputs = processor(text=[[prompt]], images=image, return_tensors="pt").to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        outputs = model(**inputs)
    # OWLv2 pads to a square of the longer side before resizing.
    side = max(w, h)
    result = processor.post_process_grounded_object_detection(
        outputs, threshold=score_thresh, target_sizes=torch.tensor([[side, side]]))[0]
    boxes = result["boxes"].float().cpu()
    scores = result["scores"].float().cpu()
    if not len(boxes):
        return np.zeros((0, 5))
    keep = nms(boxes, scores, 0.3)[:max_boxes]
    boxes, scores = boxes[keep], scores[keep]
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w - 1)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h - 1)
    sizes_ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
    boxes, scores = boxes[sizes_ok], scores[sizes_ok]
    return np.concatenate([boxes.numpy().reshape(-1, 4), scores.numpy().reshape(-1, 1)], axis=1)
