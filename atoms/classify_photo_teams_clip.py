"""L4 Atom: zero-shot team of every detected car in a photo with CLIP (the proposal baseline).

Same 10 classes and one livery prompt per team as training/eval_zero_shot_detection.py, so the
annotated photo shows exactly the baseline that the evaluation scores; no "Other" class.
"""
import numpy as np
import torch
from PIL import Image

TEAM_PROMPTS = {
    "Alpine": "a blue and pink Alpine Formula 1 car",
    "Aston Martin": "a dark green Aston Martin Formula 1 car",
    "Ferrari": "a red Ferrari Formula 1 car",
    "Haas": "a white, black and red Haas Formula 1 car",
    "Kick Sauber": "a neon green and black Kick Sauber Formula 1 car",
    "McLaren": "a papaya orange and black McLaren Formula 1 car",
    "Mercedes": "a black and silver Mercedes Formula 1 car",
    "Racing Bulls": "a white and blue Racing Bulls Formula 1 car",
    "Red Bull": "a dark navy blue Red Bull Racing Formula 1 car",
    "Williams": "a dark blue Williams Formula 1 car",
}


def classify_photo_teams_clip(image_rgb, boxes, clip_model, preprocess, tokenizer, device):
    """Classify the team of each detected car in a photo with zero-shot CLIP.

    Args:
        image_rgb: uint8 RGB photo [H, W, 3].
        boxes: detections [n, >=4], xyxy pixels (extra columns such as score are ignored).
        clip_model, preprocess, tokenizer: an open_clip-style model, its image transform and tokenizer.
        device: torch device the model lives on.

    Returns:
        One dict per box: {"team", "prob" (softmax probability of the best team), "probs" (all 10 teams)};
        an empty list when there are no boxes."""
    if not len(boxes):
        return []
    image = Image.fromarray(image_rgb)
    crops = [preprocess(image.crop(tuple(int(v) for v in b[:4]))) for b in boxes]
    teams = list(TEAM_PROMPTS)
    dtype = next(clip_model.parameters()).dtype
    with torch.no_grad():
        img = clip_model.encode_image(torch.stack(crops).to(device).to(dtype))
        txt = clip_model.encode_text(tokenizer([TEAM_PROMPTS[t] for t in teams]).to(device))
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        probs = (100.0 * img @ txt.T).softmax(dim=-1).float().cpu().numpy()
    results = []
    for p in probs:
        best = int(np.argmax(p))
        results.append({"team": teams[best], "prob": float(p[best]),
                        "probs": {name: float(v) for name, v in zip(teams, p)}})
    return results
