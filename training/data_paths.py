"""Where the evaluation scripts look for the datasets.

Default: `<repo>/datasets`, resolved from this file, so a script works from any working directory.
Override with `--data-root DIR` on the command line of any evaluation script, or with the
`F1BV_DATA_ROOT` environment variable. The folder layout below the root is the one in the README
(`f1_2025/`, `f1_2025_gpsplit/`, `f1_2025_random/`, `f1_2021/`, `f1_2023/`, `clips/`).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_data_root = None


def data_root():
    """Return the absolute dataset folder.

    The first call reads `--data-root DIR` (or `--data-root=DIR`) and removes it from sys.argv, so the
    scripts that index sys.argv by position keep working; later calls return the same folder. Without the
    flag, F1BV_DATA_ROOT is used, else <repo>/datasets."""
    global _data_root
    if _data_root is None:
        root = os.environ.get("F1BV_DATA_ROOT") or os.path.join(ROOT, "datasets")
        argv = sys.argv
        for i, arg in enumerate(argv):
            if arg == "--data-root" and i + 1 < len(argv):
                root = argv[i + 1]
                del argv[i:i + 2]
                break
            if arg.startswith("--data-root="):
                root = arg.split("=", 1)[1]
                del argv[i]
                break
        _data_root = os.path.abspath(os.path.expanduser(root))
    return _data_root


def data_path(*parts):
    """Path below the dataset folder, e.g. data_path("f1_2025_gpsplit", "test", "images")."""
    return os.path.join(data_root(), *parts)
