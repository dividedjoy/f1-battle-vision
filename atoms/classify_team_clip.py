"""L4 Atom: zero-shot team identification of one tracked car with CLIP.

Each team is described by several livery prompts; non-target teams are folded into an
explicit "Other" class (open-set by negative classes, so a Haas is not forced into one
of the four). Per-crop team probability = mean of its prompts' softmax probabilities (equal class prior
regardless of how many prompts a class has), renormalised;
the track's posterior is the normalised mean log-probability over sampled crops.
"""
import cv2
import numpy as np
import torch
from PIL import Image

TEAM_PROMPTS = {
    "Ferrari": ["a red Ferrari Formula 1 car", "a red and white Scuderia Ferrari F1 race car"],
    "Mercedes": ["a silver and black Mercedes Formula 1 car", "a Mercedes AMG Petronas F1 race car"],
    "Red Bull": ["a dark navy blue Red Bull Racing Formula 1 car", "an Oracle Red Bull Racing F1 car with a red bull logo"],
    "McLaren": ["a papaya orange McLaren Formula 1 car", "an orange and black McLaren F1 race car"],
    "Other": ["a white and red Haas Formula 1 car", "a green Aston Martin Formula 1 car",
              "a blue and white Williams Formula 1 car", "a pink and blue Alpine Formula 1 car",
              "a white and blue Racing Bulls Formula 1 car", "a silver and red Audi Formula 1 car",
              "a black and white Cadillac Formula 1 car"],
}


def classify_team_clip(video_path, frames, boxes, clip_model, preprocess, tokenizer, device,
                       samples=16, pad=0.12):
    """Identify the team of one tracked car from up to `samples` padded crops along its track.

    Args:
        video_path: video file the track was detected in (frames are re-read with OpenCV).
        frames: int frame indices of the track; boxes: matching xyxy pixel boxes [len(frames), 4].
        clip_model, preprocess, tokenizer, device: open_clip-style model, transform, tokenizer, device.
        samples: number of evenly spaced track frames to crop.
        pad: crop padding as a fraction of box width / height on each side.

    Returns:
        {"team": best class name, "probs": {class: posterior}}; team "Unknown" with NaN probs if no
        usable crop (at least 8x4 px) was obtained."""
    order = np.linspace(0, len(frames) - 1, num=min(samples, len(frames))).round().astype(int)
    wanted = {int(frames[i]): boxes[i] for i in order}
    crops = []
    cap = cv2.VideoCapture(video_path)
    t = 0
    while wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if t in wanted:
            b = wanted.pop(t)
            bw, bh = b[2] - b[0], b[3] - b[1]
            x1, y1 = int(max(0, b[0] - pad * bw)), int(max(0, b[1] - pad * bh))
            x2, y2 = int(min(frame.shape[1], b[2] + pad * bw)), int(min(frame.shape[0], b[3] + pad * bh))
            if x2 - x1 >= 8 and y2 - y1 >= 4:
                crops.append(preprocess(Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))))
        t += 1
    cap.release()
    teams = list(TEAM_PROMPTS)
    if not crops:
        return {"team": "Unknown", "probs": {name: float("nan") for name in teams}}
    prompts = [p for name in teams for p in TEAM_PROMPTS[name]]
    owner = np.array([i for i, name in enumerate(teams) for _ in TEAM_PROMPTS[name]])
    with torch.no_grad():
        img = clip_model.encode_image(torch.stack(crops).to(device).to(next(clip_model.parameters()).dtype))
        txt = clip_model.encode_text(tokenizer(prompts).to(device))
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        prompt_probs = (100.0 * img @ txt.T).softmax(dim=-1).float().cpu().numpy()
    team_probs = np.stack([prompt_probs[:, owner == i].mean(1) for i in range(len(teams))], 1)
    team_probs /= team_probs.sum(1, keepdims=True)
    log_mean = np.log(team_probs + 1e-9).mean(0)
    posterior = np.exp(log_mean - log_mean.max()); posterior /= posterior.sum()
    return {"team": teams[int(posterior.argmax())],
            "probs": {name: float(p) for name, p in zip(teams, posterior)}}
