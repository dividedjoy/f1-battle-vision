"""L2 Data Officer: validate inputs, normalise track structures, shape result tables.

No business decisions and no IO live here.
"""
import numpy as np


def _pair_ids(text):
    """Parse "a,b" (full-width comma allowed) into two int track ids; [] when empty.

    Raises:
        ValueError when the text is not integers or not exactly two ids."""
    text = str(text or "").replace("，", ",").strip()
    try:
        ids = [int(x) for x in text.split(",") if x.strip()] if text else []
    except ValueError:
        raise ValueError(f"车辆 ID 应为两个整数，例如 3,7（收到「{text}」）")
    if ids and len(ids) != 2:
        raise ValueError("指定车辆 ID 需要正好两个，例如 3,7")
    return ids


def validate_video_params(raw, model_keys):
    """Validate and clamp the raw video-analysis form into the parameter set.

    Args:
        raw: request dict (models, motion, car_length_m, thresholds, max_seconds, prompt,
            detect_stride, pair_ids per model).
        model_keys: available model keys, in display order.

    Returns:
        {"models", "motion", "car_length_m", "yolo_thresh", "zero_shot_thresh", "max_seconds" (1-120 s),
        "prompt", "detect_stride" (1-4), "pair_ids": {model: [] or [id, id]}}.

    Raises:
        ValueError when no model is selected, the motion method is unknown, the car length is out of
        3-7 m, or pair ids are malformed."""
    models = [k for k in model_keys if k in set(raw.get("models") or [])]   # display order, de-duplicated
    if not models:
        raise ValueError("请至少选择一个模型")
    car_length = _car_length(raw)
    pair_ids = raw.get("pair_ids") or {}
    motion = str(raw.get("motion") or "homography")
    if motion not in MOTION_INFO:
        raise ValueError("未知的运动算法：" + motion)
    return {"models": models, "motion": motion, "car_length_m": car_length,
            "yolo_thresh": float(np.clip(float(raw.get("yolo_thresh") or 0.25), 0.01, 0.9)),
            "zero_shot_thresh": float(np.clip(float(raw.get("zero_shot_thresh") or 0.25), 0.05, 0.9)),
            "max_seconds": float(np.clip(float(raw.get("max_seconds") or 15), 1, 120)),
            "prompt": str(raw.get("prompt") or "a formula one race car").strip() or "a formula one race car",
            "detect_stride": int(np.clip(int(raw.get("detect_stride") or 2), 1, 4)),
            "pair_ids": {k: _pair_ids(pair_ids.get(k)) for k in models}}


def params_for_model(params, key):
    """The single-model parameter set the tracking / measuring molecules read."""
    return {"car_length_m": params["car_length_m"], "max_seconds": params["max_seconds"], "motion": params["motion"],
            "detect_stride": params["detect_stride"], "prompt": params["prompt"],
            "score_thresh": params["zero_shot_thresh"] if key == "zero_shot" else params["yolo_thresh"],
            "pair_ids": params["pair_ids"][key]}


def boxes_per_frame(tracks, n_frames):
    """Collect every track's box per frame index.

    Returns:
        list of n_frames arrays [n_t, 4] (xyxy pixels); frames beyond n_frames are ignored."""
    per_frame = [[] for _ in range(n_frames)]
    for tr in tracks.values():
        for t, b in zip(tr["frames"], tr["boxes"]):
            if t < n_frames:
                per_frame[t].append(b)
    return [np.asarray(b).reshape(-1, 4) for b in per_frame]


def select_pair(tracks, n_frames, requested_ids):
    """Choose the two analysed tracks and lay their boxes out per frame.

    Args:
        tracks: {id: {"frames", "boxes"}}; n_frames: T.
        requested_ids: two ids chosen by the user, or empty to take the two longest tracks.

    Returns:
        (pair_ids, car_boxes float [2, T, 4] NaN where absent, [the two track dicts]).

    Raises:
        ValueError if a requested id does not exist or fewer than two tracks were found."""
    if requested_ids:
        missing = [i for i in requested_ids if i not in tracks]
        if missing:
            raise ValueError(f"找不到车辆 ID {missing}；可选 ID：{sorted(tracks)}")
        pair_ids = list(requested_ids)
    else:
        if len(tracks) < 2:
            raise ValueError(f"只稳定跟踪到 {len(tracks)} 辆车，至少需要两辆")
        pair_ids = sorted(tracks, key=lambda i: len(tracks[i]["frames"]), reverse=True)[:2]
    car_boxes = np.full((2, n_frames, 4), np.nan)
    for k, tid in enumerate(pair_ids):
        tr = tracks[tid]
        car_boxes[k, tr["frames"]] = tr["boxes"]
    return pair_ids, car_boxes, [tracks[i] for i in pair_ids]


def _stat(values, fn):
    """Apply fn to the non-NaN values; NaN when there are none."""
    values = values[~np.isnan(values)]
    return float(fn(values)) if len(values) else float("nan")


def _num(value, digits=2):
    """Round to `digits` decimals for JSON; None for None or non-finite values."""
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def shape_video_result(key, motion, teams, kin, pair_ids, tracks, files, seconds):
    """One model's battle result for the page. Cars ordered front car first (share of time in the
    lead), so the same physical car sits in the same column for every model."""
    leader = kin["leader"][kin["leader"] >= 0]
    share = np.bincount(leader, minlength=2) / len(leader) if len(leader) else np.full(2, np.nan)
    cars = []
    for k in range(2):
        probs = teams[k]["probs"]
        cars.append({"id": int(pair_ids[k]), "team": teams[k]["team"],
                     "team_prob": _num(probs.get(teams[k]["team"]), 4),
                     "probs": {n: _num(p, 4) for n, p in sorted(probs.items(), key=lambda kv: -np.nan_to_num(kv[1], nan=-1.0))},
                     "votes": teams[k].get("votes"),
                     "mean_speed_kmh": _num(_stat(kin["speed_kmh"][k], np.mean), 1),
                     "max_speed_kmh": _num(_stat(kin["speed_kmh"][k], np.max), 1),
                     "lead_share": _num(share[k], 3),
                     "frames": int(len(tracks[pair_ids[k]]["frames"]))})
    if cars[1]["lead_share"] is not None and cars[1]["lead_share"] > (cars[0]["lead_share"] or 0):
        cars.reverse()
    t = kin["timestamps"]
    return {"key": key, **MODEL_INFO[key], "motion": motion, "ok": True, "seconds": round(seconds, 1),
            "frames": int(len(t)), "duration_s": _num(t[-1] - t[0], 2),
            "track_ids": sorted(int(i) for i in tracks), "pair_ids": [int(i) for i in pair_ids], "cars": cars,
            "gap": {"mean_m": _num(_stat(kin["along_gap_m"], np.mean), 2), "min_m": _num(_stat(kin["along_gap_m"], np.min), 2),
                    "mean_s": _num(_stat(kin["time_gap_s"], np.mean), 3), "min_s": _num(_stat(kin["time_gap_s"], np.min), 3)},
            "files": files}


def video_failure(key, motion, message, seconds):
    """Result entry for a model whose analysis raised an error (ok=False, with the message)."""
    return {"key": key, **MODEL_INFO[key], "motion": motion, "ok": False, "error": message, "seconds": round(seconds, 1)}


def table_rows(kin, teams, pair_ids):
    """Per-frame CSV table of one model's result.

    Returns:
        (header, rows): time_s from the first frame, both speeds (km/h), gap_along_m, distance_m,
        time_gap_s, and the leader's track id ("" when unknown)."""
    header = ["time_s", f"speed_kmh_#{pair_ids[0]}_{teams[0]['team']}", f"speed_kmh_#{pair_ids[1]}_{teams[1]['team']}",
              "gap_along_m", "distance_m", "time_gap_s", "leader_id"]
    t0 = kin["timestamps"][0]
    rows = []
    for t in range(len(kin["timestamps"])):
        lead = kin["leader"][t]
        rows.append([round(kin["timestamps"][t] - t0, 3), kin["speed_kmh"][0, t], kin["speed_kmh"][1, t],
                     kin["along_gap_m"][t], kin["distance_m"][t], kin["time_gap_s"][t],
                     pair_ids[lead] if lead >= 0 else ""])
    return header, rows


def _car_length(raw):
    """Read car_length_m (default 5.63 m) from the raw params.

    Raises:
        ValueError when it is outside 3-7 m."""
    car_length = float(raw.get("car_length_m") or 5.63)
    if not 3.0 <= car_length <= 7.0:
        raise ValueError("车长应在 3–7 m 之间")
    return car_length


def validate_compare_params(raw):
    """Validate and clamp the raw photo-comparison form.

    Returns:
        {"yolo_thresh", "zero_shot_thresh" (each clipped to 0.01-0.9), "prompt", "car_length_m",
        "match_iou": 0.5}."""
    return {"yolo_thresh": float(np.clip(float(raw.get("yolo_thresh") or 0.25), 0.01, 0.9)),
            "zero_shot_thresh": float(np.clip(float(raw.get("zero_shot_thresh") or 0.2), 0.01, 0.9)),
            "prompt": str(raw.get("prompt") or "a formula one race car").strip() or "a formula one race car",
            "car_length_m": _car_length(raw), "match_iou": 0.5}


MODEL_INFO = {   # how each model is named on the page; "ascii" is burnt into the video / chart (no CJK glyphs there)
    "yolo_gp": {"label": "YOLO 旧", "title": "YOLO11s · 按大奖赛划分", "detail": "1107 张训练图，不含奥地利站",
                "ascii": "YOLO old (GP split)"},
    "yolo_random": {"label": "YOLO 新", "title": "YOLO11s · 随机划分", "detail": "943 张训练图，含奥地利站",
                    "ascii": "YOLO new (random split)"},
    "zero_shot": {"label": "Zero Shot", "title": "Zero Shot", "detail": "OWLv2 零样本检测 + CLIP 零样本识别车队",
                  "ascii": "Zero Shot (OWLv2 + CLIP)"},
}


MOTION_INFO = {   # camera-motion compensation for speed (proposal: baseline vs proposed); "ascii" goes on the video
    "homography": {"label": "全局单应性", "ascii": "global homography"},
    "local_flow": {"label": "局部光流", "ascii": "local flow"},
}


def compare_model_list(yolo_keys):
    """Model entries ({"key", label fields from MODEL_INFO}) for the given YOLO keys plus zero-shot."""
    return [{"key": k, **MODEL_INFO[k]} for k in [*yolo_keys, "zero_shot"]]


def _box(det):
    """First four values of a detection (xyxy) as floats rounded to 0.1 px."""
    return [round(float(v), 1) for v in det[:4]]


def shape_comparison(result, width, height, params, distances=None):
    """One row per physical car, numbered left to right, with what each model said about it.
    With `distances` (measure_photo_distances) each box carries its scale and the result lists every
    pair's distance per model, keyed by the physical car numbers."""
    runs = result["runs"]
    keys = [r["key"] for r in runs]
    dist_runs = {d["key"]: d for d in distances["runs"]} if distances else {}

    def side(run, j):
        """What run `run` said about its detection j: box, team, score, plus extras.

        Zero-shot runs add the detector score and the runner-up team; runs with distances add the
        car's scale (px_per_m, length_px, heading_deg, cut)."""
        det, team = run["detections"][j], run["teams"][j]
        out = {"box": _box(det), "team": team["team"], "score": round(team["prob"], 4)}
        if run["kind"] == "zero_shot":
            runner = sorted(team["probs"].items(), key=lambda kv: -kv[1])[1]
            out.update(det=round(float(det[4]), 4), runner_up={"team": runner[0], "prob": round(runner[1], 4)})
        if run["key"] in dist_runs:
            sc = dist_runs[run["key"]]["scale"]
            out["scale"] = {"px_per_m": _num(sc["px_per_m"][j], 3), "length_px": _num(sc["length_px"][j], 1),
                            "heading_deg": _num(sc["heading_deg"][j], 1), "cut": bool(sc["cut"][j])}
        return out

    cars = []
    for group in result["cars"]:
        dets = {keys[s]: side(runs[s], j) for s, j in group["members"].items()}
        n_teams = len({d["team"] for d in dets.values()})
        status = "disagree" if n_teams > 1 else ("agree" if len(dets) == len(runs) else "partial")
        cars.append({"status": status, "found": [k for k in keys if k in dets], "missing": [k for k in keys if k not in dets],
                     "ref_box": dets[keys[min(group["members"])]]["box"], "dets": dets,
                     "_members": {keys[s]: j for s, j in group["members"].items()}})
    cars.sort(key=lambda c: (c["ref_box"][0] + c["ref_box"][2]) / 2)
    for k, car in enumerate(cars):
        car["id"] = k + 1
    dist_out = None
    if distances:
        by_model = {}
        for key, d in dist_runs.items():
            g, rows = d["gaps"], []
            for a in range(len(cars)):
                for b in range(a + 1, len(cars)):
                    i, j = cars[a]["_members"].get(key), cars[b]["_members"].get(key)
                    if i is None or j is None:
                        continue
                    rows.append({"a": cars[a]["id"], "b": cars[b]["id"], "distance_m": _num(g["distance_m"][i, j], 2),
                                 "along_m": _num(g["along_m"][i, j], 2), "lateral_m": _num(g["lateral_m"][i, j], 2),
                                 "one_scale": bool(g["one_scale"][i, j])})
            by_model[key] = rows
        dist_out = {"car_length_m": distances["car_length_m"], "box_overshoot": round(distances["box_overshoot"], 4),
                    "aspect": distances["aspect"], "by_model": by_model}
    for car in cars:
        del car["_members"]
    pairs = []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            both = [c for c in cars if keys[a] in c["dets"] and keys[b] in c["dets"]]
            pairs.append({"a": keys[a], "b": keys[b], "both": len(both),
                          "same_team": sum(c["dets"][keys[a]]["team"] == c["dets"][keys[b]]["team"] for c in both)})
    return {"width": int(width), "height": int(height), "distances": dist_out,
            "params": {k: params[k] for k in ("yolo_thresh", "zero_shot_thresh", "prompt", "car_length_m", "match_iou")},
            "models": [{"key": r["key"], "kind": r["kind"], **MODEL_INFO[r["key"]],
                        "count": len(r["detections"]), "ms": round(r["seconds"] * 1000)} for r in runs],
            "summary": {"cars": len(cars), **{s: sum(c["status"] == s for c in cars) for s in ("agree", "disagree", "partial")}},
            "pairs": pairs, "cars": cars}


# ---------- ground truth (telemetry) vs a model's per-frame CSV ----------
TRUTH_TIME_COLS = ("video_t", "time_s", "t")
TRUTH_GAP_COLS = ("gap_m_smooth", "gap_m")
TRUTH_TGAP_COLS = ("gap_s_smooth", "gap_s")
TRUTH_POINT_COLS = ("official_interval_s",)


def _read_table(text):
    """Parse CSV text into its stripped header and a column reader.

    Returns:
        (head, col): col(name) gives that column as a float array, NaN for empty or non-numeric cells.

    Raises:
        ValueError when there is no header plus at least one data row."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("CSV 至少需要表头和一行数据")
    head = [h.strip() for h in rows[0]]

    def col(name):
        """Column `name` as a float array, NaN for empty, missing or non-numeric cells."""
        i = head.index(name)
        out = []
        for r in rows[1:]:
            v = r[i].strip() if i < len(r) else ""
            try:
                out.append(float(v) if v else np.nan)
            except ValueError:
                out.append(np.nan)
        return np.array(out, float)
    return head, col


def parse_truth_csv(text):
    """Ground-truth table. Time column: video_t / time_s / t (seconds from the clip's first frame).
    Exactly two `<NAME>_speed_kmh` columns, the first is the front car. Optional: gap_m(_smooth),
    gap_s(_smooth) (positive = front car ahead) and sparse official_interval_s points."""
    head, col = _read_table(text)
    tcol = next((c for c in TRUTH_TIME_COLS if c in head), None)
    if tcol is None:
        raise ValueError("真值 CSV 缺少时间列（video_t / time_s / t，单位秒，从视频第一帧算起）")
    speed_cols = [h for h in head if h.endswith("_speed_kmh")]
    if len(speed_cols) != 2:
        raise ValueError(f"真值 CSV 需要正好两列 <车手>_speed_kmh（第一列为前车），找到 {len(speed_cols)} 列")
    t = col(tcol)
    if np.isfinite(t).sum() < 2 or np.any(np.diff(t[np.isfinite(t)]) < 0):
        raise ValueError("真值 CSV 的时间列需要至少两行且单调递增")
    pick = lambda names: next((c for c in names if c in head), None)
    gcol, scol, pcol = pick(TRUTH_GAP_COLS), pick(TRUTH_TGAP_COLS), pick(TRUTH_POINT_COLS)
    points = []
    if pcol:
        pv = col(pcol)
        points = [(float(a), float(b)) for a, b in zip(t, pv) if np.isfinite(a) and np.isfinite(b)]
    return {"t": t, "speed": np.array([col(c) for c in speed_cols]),
            "names": [c[: -len("_speed_kmh")] for c in speed_cols],
            "gap": col(gcol) if gcol else None, "time_gap": col(scol) if scol else None, "points": points,
            "columns": {"time": tcol, "speed": speed_cols, "gap": gcol, "time_gap": scol, "points": pcol}}


def parse_prediction_csv(text):
    """A model's battle_per_frame.csv (see table_rows)."""
    head, col = _read_table(text)
    if len(head) < 7 or head[0] != "time_s":
        raise ValueError("不是本工具导出的逐帧 CSV")
    import re
    ids = [int(re.search(r"#(\d+)", h).group(1)) for h in head[1:3]]
    lead_id = col(head[6])
    leader = np.where(lead_id == ids[0], 0, np.where(lead_id == ids[1], 1, -1))
    return {"t": col("time_s"), "speed": np.array([col(head[1]), col(head[2])]), "ids": ids,
            "gap": col("gap_along_m"), "time_gap": col("time_gap_s"), "leader": leader}


def _spans(pred, truth):
    """Clip length vs truth length: a clear mismatch usually means the wrong truth file."""
    span = lambda t: float(np.nanmax(t) - np.nanmin(t)) if np.isfinite(t).any() else 0.0
    p, g = span(pred["t"]), span(truth["t"])
    return {"pred_s": round(p, 2), "truth_s": round(g, 2), "mismatch": bool(abs(p - g) > max(0.5, 0.1 * max(p, g)))}


def shape_truth_comparison(result, pred, truth, files):
    """What the page needs: truth series on the prediction's rows (null where missing), the sparse
    official points, and the error table. Speeds keyed by prediction car ID."""
    arr = lambda a, d=3: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    m = result["metrics"]
    rnd = lambda st: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}
    front = result["front_col"]
    names = {pred["ids"][front]: truth["names"][0], pred["ids"][1 - front]: truth["names"][1]}
    return {"ids": pred["ids"], "front_id": pred["ids"][front], "names": {str(k): v for k, v in names.items()},
            "columns": truth["columns"],
            "span": _spans(pred, truth),
            "speed": {str(pred["ids"][k]): arr(result["truth_speed"][k], 2) for k in range(2)},
            "gap": arr(result["truth_gap"]), "time_gap": arr(result["truth_time_gap"]),
            "points": [{**p, "t": round(p["t"], 3), "pred": None if p["pred"] is None else round(p["pred"], 3)}
                       for p in result["points"]],
            "metrics": {"speed": {str(pred["ids"][k]): rnd(m["speed"][k]) for k in range(2)},
                        "gap_m": rnd(m["gap_m"]), "time_gap_s": rnd(m["time_gap_s"]),
                        "points_time_gap_s": rnd(m["points_time_gap_s"]),
                        "leader_agree": None if m["leader_agree"] is None else round(m["leader_agree"], 3),
                        "overlap_frames": m["overlap_frames"], "frames": m["frames"]},
            "files": files}


def truth_table_rows(result, pred, truth):
    """Per-frame prediction next to the truth, for download."""
    front = result["front_col"]
    order = [front, 1 - front]
    tag = lambda k: f"#{pred['ids'][order[k]]}={truth['names'][k]}"
    header = ["time_s"] + [f"{w}_speed_kmh_{tag(k)}" for k in range(2) for w in ("pred", "truth")] + \
             ["pred_gap_m", "truth_gap_m", "pred_time_gap_s", "truth_time_gap_s", "official_interval_s"]
    pts = {p["row"]: p["truth"] for p in result["points"]}
    rows = []
    for i, t in enumerate(pred["t"]):
        r = [t]
        for k in range(2):
            r += [pred["speed"][order[k], i], result["truth_speed"][order[k], i]]
        r += [abs(pred["gap"][i]), result["truth_gap"][i], pred["time_gap"][i], result["truth_time_gap"][i],
              pts.get(i, float("nan"))]
        rows.append([float(v) for v in r])
    return header, rows


# ---------- one video frame as a photo, with the ground truth at that frame ----------
FRAME_TRUTH_DIST_COLS = ("xy_dist_m", "distance_m")      # centre to centre (straight line)
FRAME_TRUTH_GAP_COLS = ("gap_m_smooth", "gap_m")          # along the track; magnitudes are compared


def shape_clip(clip_id, frames):
    """Clip metadata for the page; times are shifted to start at 0 s.

    Returns:
        {"id", "frames", "times" (s, 4 decimals), "width", "height", "source_size", "duration_s",
        "fps" (from the median interval, None for one frame), "truncated", "name"}."""
    t = np.asarray(frames["times"], float)
    t = t - t[0]
    dt = np.diff(t)
    return {"id": clip_id, "frames": int(len(t)), "times": [round(float(v), 4) for v in t],
            "width": int(frames["frame_size"][0]), "height": int(frames["frame_size"][1]),
            "source_size": [int(v) for v in frames["source_size"]],
            "duration_s": round(float(t[-1]), 3), "fps": round(float(1 / np.median(dt)), 2) if len(dt) else None,
            "truncated": bool(frames["truncated"]), "name": frames["name"]}


def validate_frame_index(index, clip):
    """Parse a frame index and check it lies inside the clip.

    Raises:
        ValueError when it is not an integer or outside 0..frames-1."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        raise ValueError("帧序号应为整数")
    if not 0 <= index < clip["frames"]:
        raise ValueError(f"帧序号超出范围（0–{clip['frames'] - 1}）")
    return index


def parse_frame_truth_csv(text):
    """Ground truth for single frames: time column (video_t / time_s / t, seconds from the clip's first
    frame) and at least one distance column: xy_dist_m / distance_m (straight line between the cars)
    or gap_m(_smooth) (along the track, may be signed). `<NAME>_speed_kmh` columns are optional."""
    head, col = _read_table(text)
    tcol = next((c for c in TRUTH_TIME_COLS if c in head), None)
    if tcol is None:
        raise ValueError("真值 CSV 缺少时间列（video_t / time_s / t，单位秒，从视频第一帧算起）")
    t = col(tcol)
    if np.isfinite(t).sum() < 2 or np.any(np.diff(t[np.isfinite(t)]) < 0):
        raise ValueError("真值 CSV 的时间列需要至少两行且单调递增")
    pick = lambda names: next((c for c in names if c in head), None)
    dcol, gcol = pick(FRAME_TRUTH_DIST_COLS), pick(FRAME_TRUTH_GAP_COLS)
    graw = "gap_m" if gcol == "gap_m_smooth" and "gap_m" in head else None
    if not dcol and not gcol:
        raise ValueError("真值 CSV 需要距离列：xy_dist_m / distance_m（两车直线距离）或 gap_m / gap_m_smooth（沿赛道间距）")
    speed_cols = [h for h in head if h.endswith("_speed_kmh")][:2]
    series = {"distance_m": col(dcol) if dcol else None, "gap_m": np.abs(col(gcol)) if gcol else None,
              "gap_raw_m": np.abs(col(graw)) if graw else None}
    series.update({f"speed:{c[: -len('_speed_kmh')]}": col(c) for c in speed_cols})
    return {"t": t, "series": {k: v for k, v in series.items() if v is not None},
            "names": [c[: -len("_speed_kmh")] for c in speed_cols],
            "columns": {"time": tcol, "distance": dcol, "gap": gcol, "gap_raw": graw, "speed": speed_cols}}


def shape_frame_truth(truth, aligned, clip):
    """Shape the per-frame truth for the page.

    Args:
        truth: parse_frame_truth_csv output; aligned: align_frame_truth output; clip: shape_clip output.

    Returns:
        Per-frame distance_m / gap_m / gap_raw_m (m) and speeds (km/h) as lists (None where missing),
        the number of covered frames, and clip vs truth span with a mismatch flag."""
    arr = lambda a, d=3: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    series = aligned["series"]
    span = float(np.nanmax(truth["t"]) - np.nanmin(truth["t"]))
    return {"names": truth["names"], "columns": truth["columns"], "frames": clip["frames"],
            "distance_m": arr(series["distance_m"], 2) if "distance_m" in series else None,
            "gap_m": arr(series["gap_m"], 2) if "gap_m" in series else None,
            "gap_raw_m": arr(series["gap_raw_m"], 2) if "gap_raw_m" in series else None,
            "speed": {n: arr(series[f"speed:{n}"], 1) for n in truth["names"]},
            "covered": int(aligned["covered"].sum()),
            "span": {"clip_s": clip["duration_s"], "truth_s": round(span, 2),
                     "mismatch": bool(abs(span - clip["duration_s"]) > max(0.5, 0.1 * max(span, clip["duration_s"])))}}
