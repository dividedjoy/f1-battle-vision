"""L3 Molecule: produce the annotated video and the speed / gap chart (light and dark versions)."""
import os

from atoms.draw_battle_overlay import draw_battle_overlay
from atoms.plot_battle_series import plot_battle_series


def render_result(video_path, out_dir, tracks, pair_ids, car_boxes, teams, kin, title=None):
    """Draw the annotated video and the light / dark speed-gap charts into out_dir.

    Args:
        video_path: the clip; out_dir: output directory.
        tracks, pair_ids, car_boxes, teams, kin, title: as for draw_battle_overlay.

    Returns:
        {"raw_video": annotated_raw.mp4 path, "chart": battle_chart.png path,
        "chart_dark": battle_chart_dark.png path}."""
    raw_video = draw_battle_overlay(video_path, os.path.join(out_dir, "annotated_raw.mp4"),
                                    tracks, pair_ids, car_boxes, teams, kin, title)
    chart = plot_battle_series(os.path.join(out_dir, "battle_chart.png"), kin, teams, pair_ids, title)
    chart_dark = plot_battle_series(os.path.join(out_dir, "battle_chart_dark.png"), kin, teams, pair_ids, title, "dark")
    return {"raw_video": raw_video, "chart": chart, "chart_dark": chart_dark}
