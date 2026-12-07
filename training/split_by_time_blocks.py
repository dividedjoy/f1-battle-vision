"""Offline tool: leak-free re-split of the Roboflow f1-2021-cars export.

The export is frames sampled every 49 frames (~2 s) from ONE broadcast (2021 Dutch GP),
randomly split, so near-identical neighbours sit in train and valid. Here the timeline
of source frames is cut into contiguous blocks; whole blocks go to train / val / test,
frames within `buffer` positions of a block of another split are dropped, and val/test
keep one image per source frame, the un-augmented one when it exists.

Usage: python training/split_by_time_blocks.py datasets/f1_2021 datasets/f1_2021_timesplit
"""
import collections
import os
import re
import shutil
import sys

SRC, DST = sys.argv[1], sys.argv[2]
BLOCK, BUFFER = 20, 2                      # source frames per block, frames dropped at borders
PATTERN = ["train"] * 6 + ["val"] * 2 + ["test"] * 2           # 60/20/20 of blocks

frame_re = re.compile(r"image_(\d+)_jpg\.rf\.")
copies = collections.defaultdict(list)     # frame id -> [(split, filename)]
for split in ("train", "valid"):
    for name in os.listdir(os.path.join(SRC, split, "images")):
        m = frame_re.match(name)
        if m:
            copies[int(m.group(1))].append((split, name))

frames = sorted(copies)
assign = {}
for pos, fid in enumerate(frames):
    assign[fid] = PATTERN[(pos // BLOCK) % len(PATTERN)]
drop = set()
for pos, fid in enumerate(frames):
    near = frames[max(0, pos - BUFFER): pos + BUFFER + 1]
    if any(assign[n] != assign[fid] for n in near):
        drop.add(fid)

counts = collections.Counter()
for sub in ("train", "val", "test"):
    for kind in ("images", "labels"):
        os.makedirs(os.path.join(DST, sub, kind), exist_ok=True)
for fid in frames:
    if fid in drop:
        counts["dropped_buffer_frames"] += 1
        continue
    target = assign[fid]
    chosen = copies[fid]
    if target != "train":
        # val/test: one image per source frame (the clean one when it exists), so the
        # three augmented copies of a frame are never scored as three test samples
        chosen = sorted(chosen, key=lambda c: c[0] != "valid")[:1]
        counts[f"{target}_augmented"] += chosen[0][0] != "valid"
    for split, name in chosen:
        stem = name.rsplit(".", 1)[0]
        shutil.copy(os.path.join(SRC, split, "images", name), os.path.join(DST, target, "images", name))
        shutil.copy(os.path.join(SRC, split, "labels", stem + ".txt"), os.path.join(DST, target, "labels", stem + ".txt"))
        counts[target] += 1

names = ['Alfa Romeo', 'Alpha Tauri', 'Alpine', 'Aston Martin', 'Ferrari', 'Haas', 'McLaren', 'Mercedes', 'Red Bull', 'Williams']
with open(os.path.join(DST, "data.yaml"), "w") as f:
    f.write(f"path: {os.path.abspath(DST)}\ntrain: train/images\nval: val/images\ntest: test/images\n"
            f"nc: {len(names)}\nnames: {names}\n")
print(f"source frames {len(frames)}; images per split:", dict(counts))
