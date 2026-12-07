"""L2 Commander: the workflow, in order. Calls molecules; delegates data shaping to the
Data Officer and every external interaction to the Diplomat. Implements no logic itself."""
import os
import time

from molecules.align_frame_truth import align_frame_truth
from molecules.compare_photo_models import compare_photo_models
from molecules.evaluate_against_truth import evaluate_against_truth
from molecules.identify_teams import identify_teams
from molecules.identify_teams_yolo import identify_teams_yolo
from molecules.measure_battle import measure_battle
from molecules.measure_photo_distances import measure_photo_distances
from molecules.render_result import render_result
from molecules.track_cars import track_cars
from molecules.track_cars_yolo import track_cars_yolo
from orchestration import data_officer, diplomat


def _stage(on_progress, start, end):
    """Wrap on_progress so a stage's 0..1 progress maps onto [start, end] of the overall bar."""
    return lambda frac, msg: on_progress(start + (end - start) * frac, msg)


def video_model_keys():
    """Keys of every model available for video analysis: the YOLO weights, then "zero_shot"."""
    return [*diplomat.YOLO_WEIGHTS, "zero_shot"]


def analyze_video(video_path, raw_params, on_progress=lambda frac, msg: None, on_model_done=lambda result: None):
    """Battle analysis of one clip with every selected model on the same working copy.
    A model that fails (e.g. tracks fewer than two cars) is reported and the others still run."""
    params = data_officer.validate_video_params(raw_params, video_model_keys())
    run_dir = diplomat.make_run_dir()

    on_progress(0.0, "准备视频（缩放、去除重复帧）")
    working = diplomat.make_working_copy(video_path, run_dir, params["max_seconds"])

    results, n = [], len(params["models"])
    for i, key in enumerate(params["models"]):
        label = data_officer.MODEL_INFO[key]["label"]
        stage = _stage(on_progress, 0.04 + 0.96 * i / n, 0.04 + 0.96 * (i + 1) / n)
        t0 = time.perf_counter()
        try:
            result = _analyze_with_model(key, working, os.path.join(run_dir, key),
                                         data_officer.params_for_model(params, key),
                                         lambda frac, msg: stage(frac, f"{label}（{i + 1}/{n}）· {msg}"), t0)
        except ValueError as e:
            result = data_officer.video_failure(key, params["motion"], str(e), time.perf_counter() - t0)
        results.append(result)
        on_model_done(result)
    on_progress(1.0, "完成")
    return {"run_dir": run_dir, "params": params, "results": results}


def _analyze_with_model(key, working, out_dir, params, on_progress, t0):
    """Run one model on the working copy: track, pick the pair, measure, identify teams, render.

    Args:
        key: model key ("zero_shot" or a YOLO_WEIGHTS key); working: working-copy video path.
        out_dir: per-model output directory (created); params: params_for_model output.
        on_progress: callback(fraction, message); t0: perf_counter start, for the elapsed time.

    Returns:
        data_officer.shape_video_result output (annotated video, charts and per-frame CSV in files).

    Raises:
        ValueError from pair selection or measurement (caught by analyze_video)."""
    os.makedirs(out_dir, exist_ok=True)
    on_progress(0.0, "加载模型")
    if key == "zero_shot":
        found = track_cars(working, diplomat.load_detector(), params, _stage(on_progress, 0.0, 0.6))
    else:
        found = track_cars_yolo(working, diplomat.load_yolo(key), params, _stage(on_progress, 0.0, 0.6))
    n_frames = len(found["timestamps"])
    pair_ids, car_boxes, pair_tracks = data_officer.select_pair(found["tracks"], n_frames, params["pair_ids"])

    kin = measure_battle(working, car_boxes, data_officer.boxes_per_frame(found["tracks"], n_frames),
                         found["timestamps"], params, _stage(on_progress, 0.6, 0.85))

    on_progress(0.85, "识别车队")
    if key == "zero_shot":
        teams = identify_teams(working, pair_tracks, diplomat.load_classifier())
    else:
        teams = identify_teams_yolo(pair_tracks, found)

    on_progress(0.9, "渲染视频与图表")
    title = f'{data_officer.MODEL_INFO[key]["ascii"]} · {data_officer.MOTION_INFO[params["motion"]]["ascii"]}'
    rendered = render_result(working, out_dir, found["tracks"], pair_ids, car_boxes, teams, kin, title)
    video = diplomat.transcode_h264(rendered["raw_video"], os.path.join(out_dir, "annotated.mp4"))
    header, rows = data_officer.table_rows(kin, teams, pair_ids)
    csv_path = diplomat.write_csv(os.path.join(out_dir, "battle_per_frame.csv"), header, rows)
    files = {"video": video, "chart": rendered["chart"], "chart_dark": rendered["chart_dark"], "csv": csv_path}
    return data_officer.shape_video_result(key, params["motion"], teams, kin, pair_ids, found["tracks"], files,
                                           time.perf_counter() - t0)


def compare_photo(image_path, raw_params):
    """Validate the parameters and run the photo comparison on one image file (see _compare_image)."""
    params = data_officer.validate_compare_params(raw_params)
    return _compare_image(diplomat.read_image(image_path), params)


def _compare_image(image, params):
    """All three models on one image, plus the single-image distance between every pair of cars."""
    size = (image.shape[1], image.shape[0])
    result = compare_photo_models(image, diplomat.load_yolos(), diplomat.load_detector(), diplomat.load_classifier(), params)
    distances = measure_photo_distances(result["runs"], size, params["car_length_m"])
    shaped = data_officer.shape_comparison(result, size[0], size[1], params, distances)
    shaped["image"] = diplomat.encode_preview(image)
    return shaped


def prepare_clip(video_path, name):
    """An uploaded clip split into frames (downscaled like the video working copy, every frame kept,
    so frame i lines up with row i of a per-frame ground truth)."""
    clip_dir = diplomat.make_run_dir("clip")
    frames = diplomat.extract_frames(video_path, clip_dir)
    clip = data_officer.shape_clip(os.path.basename(clip_dir), {**frames, "name": name})
    diplomat.write_json(os.path.join(clip_dir, "clip.json"), clip)
    return clip


def clip_truth(clip_id, truth_text):
    """A ground-truth CSV resampled onto the clip's frame times."""
    clip_dir = diplomat.clip_dir(clip_id)
    clip = diplomat.read_json(os.path.join(clip_dir, "clip.json"))
    truth = data_officer.parse_frame_truth_csv(truth_text)
    return data_officer.shape_frame_truth(truth, align_frame_truth(clip["times"], truth), clip)


def compare_clip_frame(clip_id, index, raw_params):
    """One frame of an uploaded clip through the photo comparison (detection, team, distance)."""
    params = data_officer.validate_compare_params(raw_params)
    clip_dir = diplomat.clip_dir(clip_id)
    clip = diplomat.read_json(os.path.join(clip_dir, "clip.json"))
    index = data_officer.validate_frame_index(index, clip)
    shaped = _compare_image(diplomat.read_image(diplomat.frame_path(clip_dir, index)), params)
    shaped["frame"] = {"clip": clip_id, "index": index, "t": clip["times"][index]}
    return shaped


def compare_models():
    """List the models the photo comparison runs, for the page (YOLO models, then zero-shot)."""
    return data_officer.compare_model_list(list(diplomat.YOLO_WEIGHTS))


def compare_ground_truth(pred_csv_path, truth_text):
    """A finished model result (its per-frame CSV) against an uploaded ground-truth CSV."""
    pred = data_officer.parse_prediction_csv(diplomat.read_text(pred_csv_path))
    truth = data_officer.parse_truth_csv(truth_text)
    result = evaluate_against_truth(pred, truth)
    header, rows = data_officer.truth_table_rows(result, pred, truth)
    out = diplomat.write_csv(os.path.join(os.path.dirname(pred_csv_path), "truth_comparison.csv"), header, rows)
    return data_officer.shape_truth_comparison(result, pred, truth, {"csv": out})


def launch():
    """Start the web UI with the Commander's workflow functions as its handlers."""
    diplomat.serve_ui(analyze_video, compare_photo, compare_models, compare_ground_truth,
                      prepare_clip, clip_truth, compare_clip_frame)
