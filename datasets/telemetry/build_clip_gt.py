"""Per-frame ground truth for one screen-recorded clip from OpenF1 telemetry (no login needed).

usage: python build_clip_gt.py OUT_DIR VIDEO T0_UTC SESSION_KEY A B [LIVE_FROM_S]
    OUT_DIR   clip folder; the truth goes to OUT_DIR/<folder name>_gt.csv, raw OpenF1 CSVs are cached
              in OUT_DIR/openf1/
    T0_UTC    UTC time of the video's first frame, e.g. 2025-10-19T19:09:40.747Z
              (found by matching timing-tower changes to OpenF1 `intervals`, see align_clip_to_timing.py)
    A / B     NUMBER:NAME of the two battling cars, e.g. 16:LEC 4:NOR, in any order: the car ahead for
              most of the clip is written first
    LIVE_FROM_S  optional: frames before this video time (a replay / transition at the start of the
              recording, not on T0's clock) get no telemetry

One row per video frame with each car's speed / throttle / brake / gear (car_data, ~4 Hz, linearly
interpolated; *_nearest_sample_s = distance to a real sample), x / y in metres, the along-track gap
(rear car projected onto the front car's path from `location`, noisy: ~±5 m; signed — negative while
the "rear" car is ahead, i.e. during an overtake), its 1 s centred mean, and the official time gap
between the two cars at each timing loop (difference of their gap_to_leader at consecutive
crossings: ms-accurate, sparse, signed) on the nearest frame. The column layout is what the
web UI's ground-truth upload expects (video_t, <NAME>_speed_kmh front first, gap_*, official_interval_s).
"""
import json, os, sys, time, urllib.error, urllib.request
import cv2, numpy as np, pandas as pd

B = "https://api.openf1.org/v1"


def fetch(ep, sk, d, t0, t1):
    """GET OpenF1 endpoint `ep` for driver d in session sk between UTC times t0 and t1.

    Retries up to 8 times with growing waits on HTTP 429; returns [] on 404.

    Raises:
        urllib.error.HTTPError for other HTTP errors; RuntimeError if still rate-limited."""
    u = f"{B}/{ep}?session_key={sk}&driver_number={d}&date>={t0}&date<={t1}"
    for k in range(8):
        try:
            with urllib.request.urlopen(u, timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            if e.code != 429:
                raise
            time.sleep(2 + 2 * k)                  # OpenF1 rate limit
    raise RuntimeError(f"OpenF1 rate limit: {u}")


def signed_gap(g, front_xy, rear_xy):
    """Rear car projected onto the front car's densified path within +-3 s: (gap_m, gap_s), > 0 = rear behind."""
    th, fx, fy = front_xy
    td = np.arange(th[0], th[-1], 0.005)
    hx, hy = np.interp(td, th, fx), np.interp(td, th, fy)
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(hx), np.diff(hy)))])
    gm, gs = [], []
    for t, vx, vy in zip(g, *rear_xy):
        w = (td > t - 3) & (td < t + 3)
        if not w.any() or not np.isfinite(vx):
            gm.append(np.nan); gs.append(np.nan); continue
        j = np.argmin(np.hypot(hx[w] - vx, hy[w] - vy)); tj = td[w][j]
        gs.append(t - tj); gm.append(np.interp(t, td, arc) - arc[w][j])
    return np.array(gm), np.array(gs)


def main(out_dir, video, t0_utc, sk, a, b, live_from=None):
    """Build the per-frame ground-truth CSV for one clip from OpenF1 telemetry.

    Args:
        out_dir: clip folder (raw OpenF1 CSVs cached in out_dir/openf1/).
        video: clip path; t0_utc: UTC time of the first frame; sk: OpenF1 session key.
        a, b: "NUMBER:NAME" of the two cars; the car ahead for most of the live part goes first.
        live_from: optional video time (s) before which rows carry no telemetry.

    Writes out_dir/<folder name>_gt.csv (columns as in the module docstring) and prints a summary.

    Returns:
        (front car name, rear car name)."""
    raw_dir = os.path.join(out_dir, "openf1")
    os.makedirs(raw_dir, exist_ok=True)
    cars = [(int(x.split(":")[0]), x.split(":")[1]) for x in (a, b)]
    T0 = pd.Timestamp(t0_utc)
    live_from = float(live_from) if live_from is not None else -1.0
    cap = cv2.VideoCapture(video); ts = []; prev = None; cut = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        h = cv2.calcHist([cv2.cvtColor(cv2.resize(f, (320, 180)), cv2.COLOR_BGR2HSV)], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(h, h); cut.append(0 if prev is None else cv2.compareHist(prev, h, cv2.HISTCMP_BHATTACHARYYA)); prev = h
    g = np.array(ts)
    live = g >= live_from
    w0 = (T0 - pd.Timedelta(seconds=20.0)).strftime("%Y-%m-%dT%H:%M:%S")
    w1 = (T0 + pd.Timedelta(seconds=float(g[-1]) + 20.0)).strftime("%Y-%m-%dT%H:%M:%S")
    raw = {}
    for ep in ("car_data", "location", "intervals"):
        path = f"{raw_dir}/{ep}.csv"
        if not os.path.exists(path):
            pd.DataFrame([r for d, _ in cars for r in fetch(ep, sk, d, w0, w1)]).sort_values(["date", "driver_number"]).to_csv(path, index=False)
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df.date, format="ISO8601", utc=True)   # some stamps lack fractional seconds
        raw[ep] = df
    sec = lambda t: (pd.Series(t) - T0).dt.total_seconds().to_numpy()
    cd, loc = raw["car_data"], raw["location"]
    xy = {}
    for d, _ in cars:
        p = loc[loc.driver_number == d].drop_duplicates("date")
        xy[d] = (sec(p.date), p.x.to_numpy() / 10, p.y.to_numpy() / 10)
    # which car is ahead for most of the live part of the clip
    gm, gs = signed_gap(g, xy[cars[0][0]], [np.interp(g, xy[cars[1][0]][0], xy[cars[1][0]][k]) for k in (1, 2)])
    if np.nanmedian(gs[live]) < 0:
        cars = cars[::-1]
        gm, gs = signed_gap(g, xy[cars[0][0]], [np.interp(g, xy[cars[1][0]][0], xy[cars[1][0]][k]) for k in (1, 2)])
    (fn, fname), (rn, rname) = cars
    out = pd.DataFrame({"frame": np.arange(len(g)), "video_t": g, "utc": T0 + pd.to_timedelta(g, unit="s"),
                        "shot": np.cumsum(np.array(cut) > 0.35)})
    for d, tag in cars:
        c = cd[cd.driver_number == d].drop_duplicates("date"); tc = sec(c.date)
        out[f"{tag}_speed_kmh"] = np.interp(g, tc, c.speed)
        out[f"{tag}_nearest_sample_s"] = np.min(np.abs(g[:, None] - tc[None, :]), axis=1)
        out[f"{tag}_throttle"] = np.interp(g, tc, c.throttle); out[f"{tag}_brake"] = np.interp(g, tc, c.brake)
        out[f"{tag}_gear"] = np.interp(g, tc, c.n_gear).round()
        for k, ax in ((1, "x"), (2, "y")):
            out[f"{tag}_{ax}_m"] = np.interp(g, xy[d][0], xy[d][k])
    out["gap_m"], out["gap_s"] = gm, gs
    # official pair gap: consecutive timing-loop crossings of the two cars (same loop, <3 s apart);
    # the difference of their gap_to_leader is the time gap at that loop, ms-accurate, signed
    # (> 0 = rear car behind). Placed on the frame of the second crossing. (OpenF1 `interval` is the
    # gap to whichever car is directly ahead — another car, or stale, around an overtake.)
    iv = raw["intervals"]; iv = iv[iv.driver_number.isin([fn, rn])].copy()
    iv["gl"] = pd.to_numeric(iv.gap_to_leader, errors="coerce")
    iv = iv.dropna(subset=["gl"]).sort_values("date")
    out["official_interval_s"] = np.nan
    recs = list(zip(iv.date, iv.driver_number, iv.gl))
    for (d1, n1, g1), (d2, n2, g2) in zip(recs, recs[1:]):
        dt = (d2 - d1).total_seconds()
        if n1 == n2 or not 0 <= dt < 3 or abs((g2 - g1) - dt) > 0.5:
            continue
        tt = sec([d2])[0]
        if max(g[0], live_from) <= tt <= g[-1]:
            out.loc[int(np.argmin(np.abs(g - tt))), "official_interval_s"] = round((g2 - g1) * (1 if n2 == rn else -1), 3)
    out["xy_dist_m"] = np.hypot(out[f"{fname}_x_m"] - out[f"{rname}_x_m"], out[f"{fname}_y_m"] - out[f"{rname}_y_m"])
    keep = ["frame", "video_t", "shot"]
    out.loc[~live, [c for c in out.columns if c not in keep]] = np.nan
    out["gap_m_smooth"] = out.gap_m.rolling(31, center=True, min_periods=10).mean()
    out["gap_s_smooth"] = out.gap_s.rolling(31, center=True, min_periods=10).mean()
    cols = [c for c in out.columns if c not in ("official_interval_s", "xy_dist_m")] + ["official_interval_s", "xy_dist_m"]
    out = out[cols]
    name = f"{os.path.basename(os.path.normpath(out_dir))}_gt.csv"
    out.to_csv(os.path.join(out_dir, name), index=False, float_format="%.3f")
    print("wrote", os.path.join(out_dir, name), f"(front {fname}, rear {rname})")
    show = ["frame", "video_t", "shot", f"{fname}_speed_kmh", f"{rname}_speed_kmh", "gap_m", "gap_m_smooth", "gap_s_smooth", "official_interval_s"]
    print(out.iloc[::max(1, len(out) // 12)][show].to_string(index=False))
    print(out[out.official_interval_s.notna()][show].to_string(index=False))
    print("shot cuts at frames:", [int(i) for i in np.where(np.array(cut) > 0.35)[0]])
    return fname, rname


if __name__ == "__main__":
    main(*sys.argv[1:8])
