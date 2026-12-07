"""Download the two fine-tuned YOLO11s checkpoints from the GitHub release into runs/<name>/weights/.

orchestration/diplomat.py loads them from there; the zero-shot models (OWLv2, CLIP ViT-B/32) are
downloaded automatically by transformers / open_clip on first use, and yolo11s.pt (COCO, the starting
point for fine-tuning) by Ultralytics.

    python download_weights.py
"""
import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
RELEASE = "https://github.com/dividedjoy/f1-battle-vision/releases/download/v1.0"
WEIGHTS = {   # release asset -> local path
    "yolo11s_2025_best.pt": os.path.join("runs", "yolo11s_2025", "weights", "best.pt"),               # YOLO-GP
    "yolo11s_2025_random_best.pt": os.path.join("runs", "yolo11s_2025_random", "weights", "best.pt"), # YOLO-Random
}


def main():
    """Fetch every checkpoint that is not on disk yet."""
    for asset, rel in WEIGHTS.items():
        dst = os.path.join(ROOT, rel)
        if os.path.exists(dst):
            print("exists:", rel)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("downloading", asset, "->", rel)
        urllib.request.urlretrieve(f"{RELEASE}/{asset}", dst + ".part")
        os.replace(dst + ".part", dst)


if __name__ == "__main__":
    main()
