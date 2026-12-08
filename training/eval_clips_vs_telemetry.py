"""Offline tool: speed / time-gap error of one configuration on the telemetry clips (Table 1 of the
progress update). Works from any directory; clips are read from <data root>/clips (data_paths.py):

    python training/eval_clips_vs_telemetry.py homography                    # main method (box correction on)
    python training/eval_clips_vs_telemetry.py homography --box 1.0          # without the box correction
    python training/eval_clips_vs_telemetry.py local_flow --box 1.0
    python training/eval_clips_vs_telemetry.py homography_nomask --box 1.0   # timing tower not masked

The two measured cars were checked by hand in every clip. Where the automatic choice (two longest
tracks) is wrong, PAIRS pins the track IDs (YOLO GP detector): AZE L6 has four cars in view; in
AZE L22 LAW's track breaks at 5.9 s, so the clip is measured in two windows and merged.
Prints one JSON line per clip and the mean. With --out the summary is also written as JSON, and with
--save-dir each clip's merged per-frame prediction-vs-truth table is saved as <clip>.csv (used for the
report's speed figures). "seconds" is the wall-clock analysis time of the clip (detection, tracking,
geometry, rendering), excluding the one-off working-copy step.
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))
from data_paths import data_root  # noqa: E402
import molecules.measure_battle as mb
from orchestration import commander

PAIRS = {"2025_AZE_L6_LEC_NOR": ["4,3"], "2025_AZE_L22_ANT_LAW": ["3,2", "6,5"]}

ap = argparse.ArgumentParser()
ap.add_argument("config", choices=["homography", "local_flow", "homography_nomask"])
ap.add_argument("--box", type=float, default=mb.BOX_OVERSHOOT, help="box overshoot (1.0 = none)")
ap.add_argument("--model", default="yolo_gp")
ap.add_argument("--out", help="write the per-clip rows and the mean to this JSON file")
ap.add_argument("--save-dir", help="save each clip's per-frame prediction-vs-truth table here")
ap.add_argument("--data-root", default=data_root(), help="dataset folder (default <repo>/datasets); clips are in <data root>/clips")
ap.add_argument("clips", nargs="*")
a = ap.parse_args()

if a.config == "homography_nomask":
    mb.estimate_static_overlay_mask = lambda v, T: {"mask": None, "cover": 0.0, "applied": False}
_scale = mb.estimate_car_scale
mb.estimate_car_scale = lambda *x, **k: _scale(*x, **{**k, "box_overshoot": a.box})
motion = "local_flow" if a.config == "local_flow" else "homography"

rows = []
for c in a.clips or sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.data_root, "clips", "2025_*"))):
    d = os.path.join(a.data_root, "clips", c); truth = open(f"{d}/{c}_gt.csv").read()
    parts, seconds = [], 0.0
    for pin in PAIRS.get(c, [""]) if a.model == "yolo_gp" else [""]:
        r = commander.analyze_video(f"{d}/{c}.mov", {"max_seconds": 20, "models": [a.model], "motion": motion,
                                                      "pair_ids": {a.model: pin}})["results"][0]
        if not r["ok"]:
            continue
        seconds += r["seconds"]
        commander.compare_ground_truth(r["files"]["csv"], truth)
        t = pd.read_csv(os.path.join(os.path.dirname(r["files"]["csv"]), "truth_comparison.csv"))
        t.columns = [re.sub(r"_#\d+=", "_", x) for x in t.columns]      # key by driver, not track ID
        parts.append(t)
    if not parts:
        print(json.dumps({"clip": c, "error": "no result"})); continue
    m = parts[0].copy()
    for p in parts[1:]:
        for col in [x for x in m.columns if x.startswith("pred_")]:
            m[col] = m[col].where(m[col].notna(), p[col])
    drivers = [x[len("truth_speed_kmh_"):] for x in m.columns if x.startswith("truth_speed_kmh_")]
    e = pd.concat([(m[f"pred_speed_kmh_{n}"] - m[f"truth_speed_kmh_{n}"]).dropna() for n in drivers])
    pts = m[m.official_interval_s.notna()]
    pe = (pts.pred_time_gap_s.abs() - pts.official_interval_s.abs()).abs().dropna()
    ge = (m.pred_gap_m.abs() - m.truth_gap_m.abs()).abs().dropna()   # magnitudes: who leads may swap
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
        m.to_csv(os.path.join(a.save_dir, f"{c}.csv"), index=False)
    row = {"clip": c, "speed_mae": round(float(e.abs().mean()), 2) if len(e) else None,
           "bias": round(float(e.mean()), 2) if len(e) else None,
           "coverage": [round(float(m[f"pred_speed_kmh_{n}"].notna().mean()), 3) for n in drivers],
           "official_gap_mae_s": round(float(pe.mean()), 3) if len(pe) else None,
           "gap_mae_m": round(float(ge.mean()), 2) if len(ge) else None,
           "duration_s": round(float(m.time_s.max()), 2), "seconds": round(seconds, 1)}
    rows.append(row); print(json.dumps(row), flush=True)
v = [r["speed_mae"] for r in rows if r.get("speed_mae") is not None]
p = [r["official_gap_mae_s"] for r in rows if r.get("official_gap_mae_s") is not None]
g = [r["gap_mae_m"] for r in rows if r.get("gap_mae_m") is not None]
summary = {"config": a.config, "box": a.box, "mean_speed_mae": round(float(np.mean(v)), 2),
           "mean_official_gap_mae_s": round(float(np.mean(p)), 3), "mean_gap_mae_m": round(float(np.mean(g)), 2),
           "seconds_per_10s_clip": round(float(10 * sum(r["seconds"] for r in rows) / sum(r["duration_s"] for r in rows)), 1),
           "clips": len(v)}
print(json.dumps(summary))
if a.out:
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "clips": rows}, f, indent=1)
