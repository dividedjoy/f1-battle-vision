"""L2 Diplomat: every external interaction — model weights, files, ffmpeg, the web UI.

No business logic lives here.
"""
import csv
import math
import os
import subprocess
import sys
import time
from functools import lru_cache

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_detector():
    """Load the OWLv2 detector once (cached): float16 on GPU / MPS, float32 on CPU.

    Returns:
        {"processor", "model", "device"}."""
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    name = "google/owlv2-base-patch16-ensemble"
    dtype = torch.float32 if DEVICE == "cpu" else torch.float16   # half the memory, ~25 % faster on MPS
    return {"processor": Owlv2Processor.from_pretrained(name, use_fast=True),
            "model": Owlv2ForObjectDetection.from_pretrained(name, dtype=dtype).to(DEVICE).eval(),
            "device": DEVICE}


YOLO_WEIGHTS = {   # display order on the comparison page; both trained at 640 px (args.yaml)
    "yolo_gp": os.path.join(ROOT, "runs", "yolo11s_2025", "weights", "best.pt"),
    "yolo_random": os.path.join(ROOT, "runs", "yolo11s_2025_random", "weights", "best.pt"),
}


@lru_cache(maxsize=None)
def load_yolo(key):
    """Load the fine-tuned YOLO weights for `key` (cached per key).

    Returns:
        {"key", "model", "device", "imgsz": 640}.

    Raises:
        ValueError when the weights file does not exist."""
    from ultralytics import YOLO
    path = YOLO_WEIGHTS[key]
    if not os.path.exists(path):
        raise ValueError(f"找不到微调好的 YOLO 权重：{path}")
    return {"key": key, "model": YOLO(path), "device": DEVICE, "imgsz": 640}


def load_yolos():
    """Load every YOLO model in YOLO_WEIGHTS, in display order."""
    return [load_yolo(key) for key in YOLO_WEIGHTS]


@lru_cache(maxsize=1)
def load_classifier():
    """Load the open_clip ViT-B-32 (LAION-2B) classifier once (cached); half precision off CPU.

    Returns:
        {"model", "preprocess", "tokenizer", "device"}."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(DEVICE).eval()
    if DEVICE != "cpu":
        model = model.half()
    return {"model": model, "preprocess": preprocess,
            "tokenizer": open_clip.get_tokenizer("ViT-B-32"), "device": DEVICE}


OUTPUTS = os.path.join(ROOT, "outputs")


def make_run_dir(prefix="run"):
    """Create and return a new timestamped folder outputs/<prefix>_YYYYmmdd_HHMMSS[_n]."""
    base = os.path.join(OUTPUTS, time.strftime(f"{prefix}_%Y%m%d_%H%M%S"))
    path, n = base, 1
    while True:   # two jobs started within the same second must not share (and overwrite) a folder
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            n += 1
            path = f"{base}_{n}"


# Frozen-frame removal. Screen recordings repeat frames (player slower than the recorder,
# buffering stalls); a repeat carries no new motion but a later timestamp, which drags the
# measured speed towards zero. A frame is dropped when ≥ 95 % of its 8×8 blocks differ from the
# last *kept* frame by < 4 grey levels on average; hi is disabled so a small overlay change
# (race clock, timing tower) cannot keep a frozen frame alive. Comparing to the last kept frame
# means a wrongly dropped real frame only lengthens the next interval, it never biases speed.
FREEZE_FILTER = "mpdecimate=hi=64*255:lo=64*4:frac=0.05"


def make_working_copy(src_path, run_dir, max_seconds, max_side=1280):
    """Downscale the upload (often 4K from a phone) so every stage reads a small video, and drop
    frozen (repeated) frames. Kept frames keep their original timestamps (passthrough), i.e. the
    time their content first appeared, so VFR timing survives."""
    out_path = os.path.join(run_dir, "working.mp4")
    hwaccel = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []   # Apple decoder only on macOS
    subprocess.run(["ffmpeg", "-v", "error", "-y", *hwaccel, "-i", src_path,
                    "-t", str(max_seconds), "-an", "-fps_mode", "passthrough",
                    "-vf", f"scale='min({max_side},iw)':'min({max_side},ih)':"
                           f"force_original_aspect_ratio=decrease:force_divisible_by=2,{FREEZE_FILTER}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", out_path],
                   check=True)
    return out_path


FRAME_DIGITS = 6


def frame_path(clip_dir, index):
    """Path of frame `index` of a clip: <clip_dir>/frames/<6-digit index>.jpg."""
    return os.path.join(clip_dir, "frames", f"{index:0{FRAME_DIGITS}d}.jpg")


def extract_frames(src_path, clip_dir, max_side=1280, max_frames=3000, quality=92):
    """Every frame of a clip as a JPEG (downscaled like the working copy), with its presentation time.
    OpenCV reads in decode order with the container's timestamps, the same reader the video
    pipeline uses, so frame i here is frame i of a per-frame ground truth built from the recording."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(clip_dir, "frames"))
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise ValueError("无法读取这个视频")
    times, size, source_size, truncated = [], None, None, False

    def save(index, frame):
        """Downscale one frame to max_side if larger, write it as JPEG and return its (w, h)."""
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(frame_path(clip_dir, index), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return frame.shape[1], frame.shape[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if len(times) >= max_frames:
                truncated = True
                break
            times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
            source_size = source_size or (frame.shape[1], frame.shape[0])
            pending.append(pool.submit(save, len(times) - 1, frame))
            if len(pending) >= 16:
                size = pending.pop(0).result()
        for f in pending:
            size = f.result()
    cap.release()
    if not times:
        raise ValueError("无法读取这个视频")
    return {"times": times, "frame_size": size, "source_size": source_size, "truncated": truncated}


def write_json(path, data):
    """Write data as UTF-8 JSON (non-ASCII kept) and return the path."""
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    return path


def read_json(path):
    """Read and return a UTF-8 JSON file."""
    import json
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clip_dir(clip_id):
    """Folder of an uploaded clip from its id, refusing anything that is not one."""
    import re
    clip_id = str(clip_id or "")
    path = os.path.join(OUTPUTS, clip_id)
    if not re.fullmatch(r"clip_\d{8}_\d{6}(_\d+)?", clip_id) or not os.path.isfile(os.path.join(path, "clip.json")):
        raise ValueError("找不到这段视频的帧（服务的输出目录可能被清理过），请重新上传视频")
    return path


def transcode_h264(raw_path, out_path):
    """Re-encode raw_path to browser-playable H.264 (faststart) at out_path, delete raw_path.

    Returns:
        out_path."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", raw_path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "veryfast", "-crf", "20", "-movflags", "+faststart", out_path], check=True)
    os.remove(raw_path)
    return out_path


def read_image(path):
    """Read an image file as a uint8 RGB array [H, W, 3].

    Raises:
        ValueError when OpenCV cannot read it."""
    import cv2
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取这张照片")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_image(path, image_rgb):
    """Write an RGB image to path (converted to BGR for OpenCV) and return the path."""
    import cv2
    cv2.imwrite(path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    return path


def encode_preview(image_rgb, max_side=1600, quality=88):
    """The exact pixels the models saw (EXIF-rotated by OpenCV), downscaled, as a JPEG data URL."""
    import base64
    import cv2
    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image_rgb = cv2.resize(image_rgb, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def write_csv(path, header, rows):
    """Write header and rows as CSV; floats rounded to 3 decimals, NaN written as empty."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(["" if isinstance(v, float) and math.isnan(v) else
                             (round(v, 3) if isinstance(v, float) else v) for v in row])
    return path


def read_text(path):
    """Read a UTF-8 text file (a leading BOM is stripped)."""
    with open(path, encoding="utf-8-sig") as f:
        return f.read()


def output_path(url):
    """/outputs/... URL of a result file -> its path, refusing anything outside the outputs folder."""
    rel = str(url or "").split("?")[0]
    if not rel.startswith("/outputs/"):
        raise ValueError("结果文件路径无效")
    root = os.path.realpath(OUTPUTS)
    path = os.path.realpath(os.path.join(root, rel[len("/outputs/"):]))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        raise ValueError("找不到这个模型的结果文件（可能已被删除）")
    return path


def _output_url(path):
    """/outputs/... URL of a file inside the outputs folder."""
    return "/outputs/" + os.path.relpath(path, OUTPUTS).replace(os.sep, "/")


def _save_upload(upload, default_suffix):
    """Copy an uploaded file to a temporary file (keeping its suffix) and return its path."""
    import shutil
    import tempfile
    suffix = os.path.splitext(upload.filename or "")[1].lower() or default_suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        shutil.copyfileobj(upload.file, f)
        return f.name


def _read_csv_upload(upload):
    """Read an uploaded CSV as UTF-8 text (BOM stripped).

    Raises:
        HTTPException 400 when it exceeds 20 MB or is not valid UTF-8."""
    from fastapi import HTTPException
    raw = upload.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="真值 CSV 太大（上限 20 MB）")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="真值 CSV 需要 UTF-8 编码")


class _VideoJobs:
    """Background battle-analysis jobs: one thread per upload, run one at a time under the model lock.

    Keeps the 20 most recent jobs; older finished ones are dropped when a new job is submitted."""

    def __init__(self, analyze_video, model_lock):
        """analyze_video: commander.analyze_video; model_lock: the lock shared with the photo routes."""
        import threading
        self.analyze_video, self.model_lock = analyze_video, model_lock
        self.jobs, self.lock = {}, threading.Lock()

    def update(self, job_id, **fields):
        """Update the fields of job `job_id` under the jobs lock."""
        with self.lock:
            self.jobs[job_id].update(fields)

    def _run(self, job_id, path, raw):
        """Background thread: run analyze_video for one job, recording progress, results and status.

        Waits for the model lock; any exception ends the job with status "error". The uploaded video is
        deleted at the end."""
        def on_progress(frac, msg):
            """Store the job's progress fraction (4 decimals) and message."""
            self.update(job_id, progress=round(float(frac), 4), message=msg)

        def on_model_done(result):
            """Append one model's result to the job, with its file paths turned into /outputs URLs."""
            if result.get("ok"):
                result = {**result, "files": {k: _output_url(v) for k, v in result["files"].items()}}
            with self.lock:
                self.jobs[job_id]["results"].append(result)

        try:
            self.update(job_id, message="排队中：等待上一个任务结束")
            with self.model_lock:
                self.update(job_id, status="running", started=time.time())
                self.analyze_video(path, raw, on_progress, on_model_done)
            self.update(job_id, status="done", progress=1.0, message="完成", finished=time.time())
        except ValueError as e:
            self.update(job_id, status="error", message=str(e), finished=time.time())
        except Exception as e:   # ffmpeg / IO / model errors: report instead of leaving the page polling forever
            self.update(job_id, status="error", message=f"{type(e).__name__}: {e}", finished=time.time())
        finally:
            os.remove(path)

    def submit(self, path, raw):
        """Register a queued job for the uploaded video at `path`, start its thread and return its id."""
        import threading
        import uuid
        job_id = uuid.uuid4().hex[:12]
        with self.lock:
            for old in sorted(self.jobs, key=lambda k: self.jobs[k]["created"])[:-20]:   # keep the 20 most recent jobs
                if self.jobs[old]["status"] in ("done", "error"):
                    del self.jobs[old]
            self.jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0, "message": "排队中",
                                 "models": raw["models"], "results": [], "created": time.time()}
        threading.Thread(target=self._run, args=(job_id, path, raw), daemon=True).start()
        return job_id

    def snapshot(self, job_id):
        """A copy of the job with its elapsed time in s, or None if the id is unknown."""
        with self.lock:
            if job_id not in self.jobs:
                return None
            job = dict(self.jobs[job_id])
            job["results"] = list(job["results"])
        now = job.get("finished") or time.time()
        job["elapsed_s"] = round(now - job["started"], 1) if job.get("started") else 0.0
        return job


def _add_page_routes(app):
    """GET / (the single-page UI) and /compare (old URL, redirected to the image tab)."""
    from fastapi.responses import FileResponse, RedirectResponse

    @app.get("/")
    def index_page():
        """GET /: serve the single-page UI (ui/index.html)."""
        return FileResponse(os.path.join(ROOT, "ui", "index.html"))

    @app.get("/compare")
    def old_compare_page():
        """GET /compare: redirect the old comparison page to the image tab of the main page."""
        return RedirectResponse("/#image")


def _add_photo_routes(app, model_lock, compare_photo, compare_models):
    """GET /api/models and POST /api/compare: all photo models on one uploaded image."""
    from fastapi import File, Form, HTTPException, UploadFile

    @app.get("/api/models")
    def models_api():
        """GET /api/models: the models the photo comparison runs."""
        return compare_models()

    @app.post("/api/compare")
    def compare_api(image: UploadFile = File(...), yolo_thresh: float = Form(0.25),
                    zero_shot_thresh: float = Form(0.2), prompt: str = Form("a formula one race car"),
                    car_length_m: float = Form(5.63)):
        """POST /api/compare: run all models on an uploaded photo under the model lock.

        The temporary upload is deleted afterwards; a ValueError becomes HTTP 400."""
        path = _save_upload(image, ".jpg")
        try:
            with model_lock:
                return compare_photo(path, {"yolo_thresh": yolo_thresh, "zero_shot_thresh": zero_shot_thresh,
                                            "prompt": prompt, "car_length_m": car_length_m})
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        finally:
            os.remove(path)


def _add_clip_routes(app, model_lock, prepare_clip, clip_truth, compare_clip_frame):
    """POST /api/clip[...]: split a clip into frames, attach its truth CSV, run the photo models on one frame."""
    from fastapi import File, Form, HTTPException, UploadFile

    @app.post("/api/clip")
    def clip_api(video: UploadFile = File(...)):
        """Split a clip into frames so the page can pick one; no model runs, so no lock."""
        path = _save_upload(video, ".mp4")
        try:
            clip = prepare_clip(path, os.path.basename(video.filename or "video"))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        finally:
            os.remove(path)
        return {**clip, "frame_url": f"/outputs/{clip['id']}/frames/", "frame_digits": FRAME_DIGITS}

    @app.post("/api/clip/{clip_id}/truth")
    def clip_truth_api(clip_id: str, truth: UploadFile = File(...)):
        """POST /api/clip/{clip_id}/truth: resample an uploaded truth CSV onto the clip's frames."""
        text = _read_csv_upload(truth)
        try:
            return clip_truth(clip_id, text)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/api/clip/{clip_id}/frame")
    def clip_frame_api(clip_id: str, index: int = Form(...), yolo_thresh: float = Form(0.25),
                       zero_shot_thresh: float = Form(0.2), prompt: str = Form("a formula one race car"),
                       car_length_m: float = Form(5.63)):
        """POST /api/clip/{clip_id}/frame: run the photo comparison on one clip frame under the model lock."""
        try:
            with model_lock:
                return compare_clip_frame(clip_id, index, {"yolo_thresh": yolo_thresh, "zero_shot_thresh": zero_shot_thresh,
                                                           "prompt": prompt, "car_length_m": car_length_m})
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))


def _add_video_routes(app, jobs, compare_ground_truth):
    """POST /api/video (queue an analysis), GET /api/video/{id} (poll it), POST /api/groundtruth (score it)."""
    import json
    from fastapi import File, Form, HTTPException, UploadFile

    @app.post("/api/video")
    def video_api(video: UploadFile = File(...), models: str = Form(""), car_length_m: float = Form(5.63),
                  max_seconds: float = Form(15), detect_stride: int = Form(2), yolo_thresh: float = Form(0.25),
                  zero_shot_thresh: float = Form(0.25), prompt: str = Form("a formula one race car"),
                  pair_ids: str = Form("{}"), motion: str = Form("homography")):
        """POST /api/video: queue a battle analysis of an uploaded video and return its job id.

        Invalid pair_ids JSON gives HTTP 400."""
        try:
            pairs = json.loads(pair_ids or "{}")
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="pair_ids 不是合法的 JSON")
        raw = {"models": [m.strip() for m in models.split(",") if m.strip()], "car_length_m": car_length_m,
               "max_seconds": max_seconds, "detect_stride": detect_stride, "yolo_thresh": yolo_thresh,
               "zero_shot_thresh": zero_shot_thresh, "prompt": prompt, "pair_ids": pairs, "motion": motion}
        return {"job": jobs.submit(_save_upload(video, ".mp4"), raw)}

    @app.get("/api/video/{job_id}")
    def video_status(job_id: str):
        """GET /api/video/{job_id}: a snapshot of the job with its elapsed time in s (404 if unknown)."""
        job = jobs.snapshot(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在（服务可能已重启）")
        return job

    @app.post("/api/groundtruth")
    def groundtruth_api(truth: UploadFile = File(...), pred_csv: str = Form(...)):
        """Score one finished model result (its per-frame CSV URL) against an uploaded ground-truth CSV.
        Pure CSV work, so it does not wait for the model lock."""
        text = _read_csv_upload(truth)
        try:
            out = compare_ground_truth(output_path(pred_csv), text)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        out["files"] = {k: _output_url(v) for k, v in out["files"].items()}
        return out


def serve_ui(analyze_video, compare_photo, compare_models, compare_ground_truth,
             prepare_clip, clip_truth, compare_clip_frame):
    """One page at / (image: all three models on a photo; video: battle analysis with the models
    picked), a JSON API for both, and the run folders under /outputs for the result files."""
    import threading

    import uvicorn
    from fastapi import FastAPI
    from fastapi.staticfiles import StaticFiles

    app = FastAPI()
    model_lock = threading.Lock()   # one inference at a time: the MPS models are shared and not thread-safe
    os.makedirs(OUTPUTS, exist_ok=True)
    _add_page_routes(app)
    _add_photo_routes(app, model_lock, compare_photo, compare_models)
    _add_clip_routes(app, model_lock, prepare_clip, clip_truth, compare_clip_frame)
    _add_video_routes(app, _VideoJobs(analyze_video, model_lock), compare_ground_truth)
    app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
    app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "ui")), name="static")   # fonts
    port = int(os.environ.get("PORT", 7860))
    print(f"F1 Battle Vision:  http://127.0.0.1:{port}")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
