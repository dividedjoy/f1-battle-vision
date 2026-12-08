"""Offline tool: leak-free re-split of the Roboflow "F1 Team Identifier" 2025 export (v9).

The export is frames of eight 2025 highlight videos, randomly split, so ~90 % of its
valid/test frames have a neighbouring frame (±3) of the same video in train. Here:
  test  = the whole Austrian GP (never seen in training; all 10 teams present),
  val   = the contiguous 10 % of the Singapore GP video that best covers all teams, with
          `BUFFER` frames dropped on each side so no near-duplicate of a val frame is in train,
  train = everything else.
Usage: python training/split_2025_by_gp.py datasets/f1_2025 datasets/f1_2025_gpsplit
"""
import collections
import os
import re
import shutil
import sys

SRC, DST = sys.argv[1], sys.argv[2]
TEST_GP, VAL_GP = "austrian", "singapore"
VAL_FRACTION, BUFFER = 0.1, 5
NAMES = ["alpine", "astonmartin", "ferrari", "haas", "kick", "mclaren", "mercedes", "racingbulls", "redbull", "williams"]

items = []                                    # (source split, filename, video, frame index)
for split in ("train", "valid", "test"):
    for name in os.listdir(os.path.join(SRC, split, "images")):
        stem = name.split(".rf.")[0]
        m = re.match(r"(.*?)[-_]?(\d+)_(jpg|jpeg|png)$", stem)
        items.append((split, name, (m.group(1) if m else stem).lower(), int(m.group(2)) if m else -1))

def frame_classes(split, name):
    """Class ids of every box in one frame, read from its YOLO label file in SRC/<split>/labels."""
    label = os.path.join(SRC, split, "labels", name.rsplit(".", 1)[0] + ".txt")
    return [int(line.split()[0]) for line in open(label) if line.strip()]


# val window: the contiguous stretch of the VAL_GP video whose rarest team has the most
# boxes, so checkpoint selection sees every team (only val-video labels are used)
val_items = sorted((i, frame_classes(s, n)) for s, n, v, i in items if VAL_GP in v)
width = int(len(val_items) * VAL_FRACTION)
best = max(range(len(val_items) - width + 1),
           key=lambda start: min(collections.Counter(c for _, cs in val_items[start:start + width] for c in cs)
                                 .get(k, 0) for k in range(len(NAMES))))
lo, hi = val_items[best][0], val_items[best + width - 1][0]


def target(video, index):
    """Destination split of a frame: "test", "val", "train", or None for a dropped buffer frame.

    Args:
        video: lower-case source video name (from the Roboflow file name).
        index: frame index within that video (-1 when the name has none)."""
    if TEST_GP in video:
        return "test"
    if VAL_GP in video:
        if lo <= index <= hi:
            return "val"
        if lo - BUFFER <= index < lo or hi < index <= hi + BUFFER:
            return None                       # buffer: dropped
    return "train"


for sub in ("train", "val", "test"):
    for kind in ("images", "labels"):
        os.makedirs(os.path.join(DST, sub, kind), exist_ok=True)
images, boxes = collections.Counter(), collections.defaultdict(collections.Counter)
for split, name, video, index in items:
    sub = target(video, index)
    if sub is None:
        images["dropped"] += 1
        continue
    label = name.rsplit(".", 1)[0] + ".txt"
    shutil.copy(os.path.join(SRC, split, "images", name), os.path.join(DST, sub, "images", name))
    shutil.copy(os.path.join(SRC, split, "labels", label), os.path.join(DST, sub, "labels", label))
    images[sub] += 1
    for line in open(os.path.join(SRC, split, "labels", label)):
        if line.strip():
            boxes[sub][NAMES[int(line.split()[0])]] += 1

with open(os.path.join(DST, "data.yaml"), "w") as f:
    f.write(f"path: {os.path.abspath(DST)}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            f"nc: {len(NAMES)}\nnames: {NAMES}\n")
print("images:", dict(images))
for sub in ("train", "val", "test"):
    print(f"{sub:5s} boxes:", {n: boxes[sub][n] for n in NAMES})
