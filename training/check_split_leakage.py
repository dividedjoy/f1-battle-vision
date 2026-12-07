"""Offline tool: how much of a test split leaks from its training split, for frames cut from videos.

Two checks, same numbers as the "随机划分的数据泄漏分析" write-up:
  1. frame proximity: Roboflow keeps the source name `<video>_mp4-<frame>_jpg.rf.<hash>.jpg`, so a test
     frame "has a neighbour" when train holds a frame of the same video within +-RADIUS;
  2. grayscale similarity: each image shrunk to 96x54 grey, standardised, Pearson correlation of a test
     frame with its most similar +-RADIUS neighbour, against two baselines (same video >= 50 frames apart,
     another video). Neighbour pairs above ~0.3 are the same shot a moment later; below it, a camera cut.
Usage: python training/check_split_leakage.py datasets/f1_2025/train/images datasets/f1_2025/test/images
"""
import collections
import os
import re
import sys

import cv2
import numpy as np

RADIUS, FAR, THRESHOLDS = 3, 50, (0.2, 0.3, 0.5)


def frame_key(name):
    """(video, frame number) from a Roboflow file name `<video>_mp4-<frame>_jpg.rf.<hash>.jpg`.

    The video name is lower-cased; frame is -1 when the name has no frame number."""
    stem = name.split(".rf.")[0]
    m = re.match(r"(.*?)[-_]?(\d+)_(jpg|jpeg|png)$", stem)
    return ((m.group(1) if m else stem).lower(), int(m.group(2)) if m else -1)


def index(image_dir):
    """Index the images of a folder as {video: {frame number: path}}."""
    frames = collections.defaultdict(dict)
    for name in os.listdir(image_dir):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            video, i = frame_key(name)
            frames[video][i] = os.path.join(image_dir, name)
    return frames


def thumb(path):
    """96x54 greyscale thumbnail of an image, standardised to zero mean and unit std."""
    g = cv2.cvtColor(cv2.resize(cv2.imread(path), (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(float)
    return (g - g.mean()) / (g.std() + 1e-6)


if __name__ == "__main__":
    train, test = index(sys.argv[1]), index(sys.argv[2])
    keys = [(v, i) for v, frames in train.items() for i in frames]
    vecs = np.stack([thumb(train[v][i]).ravel() for v, i in keys])          # every train thumbnail once
    videos, frame_no = np.array([v for v, _ in keys]), np.array([i for _, i in keys])
    tests = [(v, i, p) for v, frames in test.items() for i, p in frames.items()]
    best, by_distance, far, other = [], collections.defaultdict(list), [], []
    for video, i, path in tests:
        c = vecs @ thumb(path).ravel() / vecs.shape[1]                       # correlation with every train frame
        same = videos == video
        gap = np.abs(frame_no - i)
        near = same & (gap <= RADIUS)
        for d, score in zip(gap[near], c[near]):
            by_distance[int(d)].append(float(score))                         # every neighbour pair, no tie-breaking
        best.append(float(c[near].max()) if near.any() else float("nan"))
        far += c[same & (gap >= FAR)].tolist()
        other += c[~same].tolist()
    best = np.array(best)
    n = len(tests)
    med = lambda x: f"{np.median(x):.2f}" if len(x) else " -- "
    print(f"test frames: {n}")
    print(f"1. frame proximity: {np.sum(~np.isnan(best))} / {n} ({np.mean(~np.isnan(best)):.0%}) have a train frame within +-{RADIUS}")
    print("2. grayscale correlation, median over all pairs:")
    for d in sorted(by_distance):
        print(f"   test vs train frame {d} apart, same video: {med(by_distance[d])}  ({len(by_distance[d])} pairs)")
    print(f"   same video, >= {FAR} frames apart:   {med(far)}  ({len(far)} pairs)")
    print(f"   another video:                    {med(other)}  ({len(other)} pairs)")
    for t in THRESHOLDS:
        print(f"   best +-{RADIUS} neighbour > {t}: {np.sum(best > t) / n:.0%} of all test frames")
