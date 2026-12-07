"""L4 Atom: time-series chart of both cars' speed and the gap between them.

`theme` "light" or "dark" (the page shows the one matching its colour scheme); dark uses brighter
team colours so navy liveries stay visible on the dark background."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAM_HEX = {"Ferrari": "#DC1E28", "Mercedes": "#7A8C8C", "Red Bull": "#1E2A8C", "McLaren": "#FF8700",
            "Alpine": "#FF69B4", "Aston Martin": "#006F62", "Haas": "#9A9EA1", "Kick Sauber": "#3CC43C",
            "Racing Bulls": "#6692FF", "Williams": "#3FA7E8", "Other": "#888888", "Unknown": "#555555"}
TEAM_HEX_DARK = {**TEAM_HEX, "Mercedes": "#27F4D2", "Red Bull": "#4A7FE0", "Aston Martin": "#229971",
                 "Haas": "#C9CDD0", "Williams": "#64C4FF", "Other": "#A8A8B3", "Unknown": "#8A8A95"}
THEMES = {
    "light": {"bg": "#FFFFFF", "fg": "#15151E", "muted": "#67676F", "grid": "#D0D0D6", "gap": "#15151E",
              "time": "#2A9D8F", "teams": TEAM_HEX},
    "dark": {"bg": "#15151E", "fg": "#FFFFFF", "muted": "#9A9AA8", "grid": "#38384A", "gap": "#FFFFFF",
             "time": "#3FD1BD", "teams": TEAM_HEX_DARK},
}


def plot_battle_series(out_path, kin, teams, pair_ids, title=None, theme="light"):
    """Save a two-panel chart: both cars' speed (km/h), and along-track gap (m) with time gap (s).

    Args:
        out_path: image file to write (110 dpi).
        kin: output of compute_battle_kinematics (timestamps, speed_kmh, along_gap_m, time_gap_s).
        teams: two dicts with a "team" key; pair_ids: the two track ids, shown in the legend.
        title: optional chart title; theme: "light" or "dark".

    Returns:
        out_path."""
    c = THEMES[theme]
    t = kin["timestamps"] - kin["timestamps"][0]
    with plt.rc_context({"text.color": c["fg"], "axes.labelcolor": c["muted"], "axes.edgecolor": c["grid"],
                         "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.facecolor": c["bg"],
                         "figure.facecolor": c["bg"], "legend.facecolor": c["bg"], "legend.edgecolor": c["grid"],
                         "grid.color": c["grid"]}):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        same_team = teams[0]["team"] == teams[1]["team"]   # same colour: tell the cars apart by line style
        for k in range(2):
            name = teams[k]["team"]
            ax1.plot(t, kin["speed_kmh"][k], color=c["teams"].get(name, c["fg"]), lw=2,
                     ls="--" if same_team and k == 1 else "-", label=f"#{pair_ids[k]} {name}")
        ax1.set_ylabel("speed (km/h)"); ax1.grid(alpha=0.6); ax1.legend(loc="best")
        ax2.plot(t, kin["along_gap_m"], color=c["gap"], lw=2, label="gap along track (m)")
        ax2.set_ylabel("gap (m)"); ax2.grid(alpha=0.6)
        ax3 = ax2.twinx()
        ax3.plot(t, kin["time_gap_s"], color=c["time"], lw=1.5, ls="--", label="time gap (s)")
        ax3.set_ylabel("time gap (s)")
        lines = ax2.get_legend_handles_labels()[0] + ax3.get_legend_handles_labels()[0]
        ax2.legend(lines, [l.get_label() for l in lines], loc="best")
        ax2.set_xlabel("time (s)")
        for ax in (ax1, ax2, ax3):
            for side in ("top", "right") if ax is not ax3 else ("top",):
                ax.spines[side].set_visible(False)
        if title:
            ax1.set_title(title, loc="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(out_path, dpi=110, facecolor=c["bg"])
        plt.close(fig)
    return out_path
