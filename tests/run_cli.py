"""Harness: run the video workflow on one clip without the UI.

    run_cli.py clip.mov [seconds] [models] [motion]
        models: comma list of yolo_gp,yolo_random,zero_shot (default all); motion: homography (default) | local_flow
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
from orchestration import commander
last = [0.0]
def prog(f, m):
    """Progress callback: print fraction and message at most every 0.1 of progress, and at 1.0."""
    if f - last[0] >= 0.1 or f >= 1.0:
        last[0] = f; print(f"{f:.2f} {m}", flush=True)
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 15
models = sys.argv[3].split(",") if len(sys.argv) > 3 else commander.video_model_keys()
t0 = time.time()
motion = sys.argv[4] if len(sys.argv) > 4 else "homography"
out = commander.analyze_video(sys.argv[1], {"max_seconds": seconds, "models": models, "motion": motion}, prog)
for r in out["results"]:
    if not r["ok"]:
        print(f"[{r['key']}] FAILED: {r['error']}"); continue
    cars = " | ".join(f"#{c['id']} {c['team']} {c['team_prob']} avg {c['mean_speed_kmh']} km/h lead {c['lead_share']}"
                      for c in r["cars"])
    print(f"[{r['key']}] {r['seconds']}s  {cars}  gap {r['gap']}")
    print("   ", r["files"])
print("elapsed", round(time.time() - t0, 1))
