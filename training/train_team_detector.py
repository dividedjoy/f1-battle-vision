"""Offline tool: fine-tune YOLO11s to detect F1 cars and classify their team in one pass.

The defaults are the settings of both models reported in the paper (runs/*/args.yaml):
20 epochs, 640 px, batch 12, seed 0, COCO-pretrained yolo11s.pt as the starting point.

Hue augmentation is off: livery colour is the main cue for the team, and a hue shift
turns a red Ferrari into a car of another team's colour while keeping the Ferrari label.
Rotation is off too: broadcast and aerial cameras keep the horizon level.

    python training/train_team_detector.py datasets/f1_2025_gpsplit/data.yaml yolo11s_2025          # "YOLO-GP"
    python training/train_team_detector.py datasets/f1_2025_random/data.yaml yolo11s_2025_random    # "YOLO-Random"

Weights end up in runs/<name>/weights/best.pt, which is where orchestration/diplomat.py loads them.
960 px with batch 8 needs ~9 GB of unified memory and thrashed a 16 GB Mac; 640 is the default.
Data loading was the bottleneck (GPU 67 % busy, CPU 70 % idle): 6 workers + decoded images cached on disk.
"""
import argparse
import os

import torch
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def default_device():
    """Apple GPU (MPS) when present, else CUDA GPU 0, else CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    return "0" if torch.cuda.is_available() else "cpu"


def main():
    """Parse the command line and run one Ultralytics training job."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="Ultralytics data.yaml of the split to train on")
    ap.add_argument("name", help="run name: weights go to runs/<name>/weights/best.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=default_device(), help="mps | cpu | 0 (CUDA index)")
    ap.add_argument("--base", default="yolo11s.pt",
                    help="starting weights; Ultralytics downloads yolo11s.pt (COCO) when it is not found locally")
    args = ap.parse_args()

    base = os.path.join(ROOT, "weights", args.base)
    model = YOLO(base if os.path.exists(base) else args.base)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                workers=6, cache="disk", hsv_h=0.0, degrees=0.0, fliplr=0.5, mosaic=1.0,
                close_mosaic=max(1, args.epochs // 4),
                # deterministic=False: MPS lacks deterministic kernels for some ops. The seed still fixes
                # data order and augmentation, but a rerun is not bit-identical to the reported weights.
                patience=args.epochs, seed=args.seed, deterministic=False, plots=True,
                project=os.path.join(ROOT, "runs"), name=args.name, exist_ok=True)


if __name__ == "__main__":
    main()
