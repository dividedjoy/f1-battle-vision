"""L4 Atom: render the annotated battle video (all tracks faint, the analysed pair highlighted).

`title` (ASCII; OpenCV has no CJK glyphs) names the model in the top-right corner, so frames from
different models can be told apart side by side."""
import cv2
import numpy as np

TEAM_BGR = {"Ferrari": (40, 30, 220), "Mercedes": (200, 200, 190), "Red Bull": (140, 40, 30),
            "McLaren": (0, 135, 255), "Alpine": (180, 105, 255), "Aston Martin": (98, 111, 0),
            "Haas": (189, 186, 182), "Kick Sauber": (82, 226, 82), "Racing Bulls": (255, 146, 102),
            "Williams": (255, 196, 100), "Other": (180, 180, 180), "Unknown": (128, 128, 128)}


def _ink(bgr):
    """Return black or white text colour, whichever contrasts with the BGR background colour."""
    b, g, r = bgr
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 120 else (255, 255, 255)


def _fmt(value, unit, digits=0):
    """Format value with `digits` decimals and a unit, or "--" when it is None or NaN."""
    return "--" if value is None or np.isnan(value) else f"{value:.{digits}f} {unit}"


def draw_battle_overlay(video_path, out_path, tracks, pair_ids, car_boxes, teams, kin, title=None):
    """Write an annotated copy of the video with the analysed pair, speeds, gap and leader HUD.

    Args:
        video_path: source video; out_path: output .mp4 path (mp4v codec, fps from the timestamps).
        tracks: {track_id: {"frames", "boxes"}}; tracks not in pair_ids are drawn faint grey.
        pair_ids: the two analysed track ids; car_boxes: float [2, T, 4] xyxy pixels, NaN if missing.
        teams: two dicts with a "team" key; kin: output of compute_battle_kinematics.
        title: optional ASCII label drawn top-right (e.g. the model name).

    Returns:
        out_path."""
    cap = cv2.VideoCapture(video_path)
    T = len(kin["timestamps"])
    duration = max(kin["timestamps"][-1] - kin["timestamps"][0], 1e-3)
    fps = max((T - 1) / duration, 1.0)
    writer = None
    font = cv2.FONT_HERSHEY_SIMPLEX
    for t in range(T):
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for tid, tr in tracks.items():
            if tid in pair_ids:
                continue
            hit = np.where(tr["frames"] == t)[0]
            if len(hit):
                b = tr["boxes"][hit[0]].astype(int)
                cv2.rectangle(frame, tuple(b[:2]), tuple(b[2:]), (160, 160, 160), 1)
                cv2.putText(frame, f"#{tid}", (b[0], b[1] - 4), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        centers = []
        for k in range(2):
            b = car_boxes[k, t]
            if np.isnan(b).any():
                centers.append(None); continue
            b = b.astype(int)
            color = TEAM_BGR.get(teams[k]["team"], (255, 255, 255))
            cv2.rectangle(frame, tuple(b[:2]), tuple(b[2:]), color, 2)
            label = f"#{pair_ids[k]} {teams[k]['team']}  {_fmt(kin['speed_kmh'][k, t], 'km/h')}"
            (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
            cv2.rectangle(frame, (b[0], b[1] - th - 10), (b[0] + tw + 8, b[1]), color, -1)
            cv2.putText(frame, label, (b[0] + 4, b[1] - 5), font, 0.55, _ink(color), 1, cv2.LINE_AA)
            centers.append(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2))
        if centers[0] is not None and centers[1] is not None:
            cv2.line(frame, centers[0], centers[1], (255, 255, 255), 1, cv2.LINE_AA)
            mid = ((centers[0][0] + centers[1][0]) // 2, (centers[0][1] + centers[1][1]) // 2 + 22)
            cv2.putText(frame, f"{_fmt(kin['along_gap_m'][t], 'm', 1)} | {_fmt(kin['time_gap_s'][t], 's', 2)}",
                        mid, font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        lead = kin["leader"][t]
        hud = (f"LEADER: {teams[lead]['team']} (#{pair_ids[lead]})   GAP {_fmt(kin['time_gap_s'][t], 's', 2)}"
               f" / {_fmt(kin['along_gap_m'][t], 'm', 1)}") if lead >= 0 else "LEADER: --"
        (hw, _), _ = cv2.getTextSize(hud, font, 0.6, 1)
        cv2.rectangle(frame, (10, 10), (26 + hw, 44), (0, 0, 0), -1)
        cv2.putText(frame, hud, (18, 33), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if title:
            (tw, _), _ = cv2.getTextSize(title, font, 0.6, 1)
            x = frame.shape[1] - tw - 26
            cv2.rectangle(frame, (x, 10), (x + tw + 16, 44), (0, 0, 0), -1)
            cv2.putText(frame, title, (x + 8, 33), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
    cap.release()
    if writer is not None:
        writer.release()
    return out_path
