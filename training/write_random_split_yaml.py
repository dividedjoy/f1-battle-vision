"""Offline tool: Ultralytics data.yaml for the original (random) Roboflow split of F1 Team Identifier v9.

Roboflow's own data.yaml uses paths relative to a sub-folder ("../train/images"), which Ultralytics
resolves against its global datasets directory, not the export. This writes an absolute `path:` so
the export can live anywhere. The images are not copied: the random split *is* the export
(943 / 242 / 121 frames). It leaks neighbouring frames across splits, see training/check_split_leakage.py.

    python training/write_random_split_yaml.py datasets/f1_2025 datasets/f1_2025_random/data.yaml
"""
import argparse
import os

NAMES = ["alpine", "astonmartin", "ferrari", "haas", "kick", "mclaren", "mercedes", "racingbulls", "redbull", "williams"]


def main():
    """Write the data.yaml pointing at the export's train / valid / test folders."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="unzipped Roboflow export (contains train/, valid/, test/)")
    ap.add_argument("out", help="data.yaml to write")
    args = ap.parse_args()
    for split in ("train", "valid", "test"):
        if not os.path.isdir(os.path.join(args.export, split, "images")):
            raise SystemExit(f"missing {split}/images in {args.export}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(f"path: {os.path.abspath(args.export)}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
                f"nc: {len(NAMES)}\nnames: {NAMES}\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
