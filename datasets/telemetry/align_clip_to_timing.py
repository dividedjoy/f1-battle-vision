"""Find the UTC time of a screen-recorded clip's first frame from its timing tower (no login needed).

usage: python align_clip_to_timing.py VIDEO SESSION_KEY LAP [LIVE_FROM_S]
    SESSION_KEY  OpenF1 race session (e.g. 9888 = 2025 United States GP)
    LAP          lap shown on the tower (bounds the search window)
    LIVE_FROM_S  ignore frames before this video time (a replay / transition at the start)

Every frame's tower is OCR'd (tesseract, re-run only when the tower changed). A tower value that
changes and then holds for 3 frames is an event (driver, video time, new value); every OpenF1
`intervals` record of that driver with the same `interval` or `gap_to_leader` (±0.6 ms) votes for
offset = record time - video time. The densest 0.15 s cluster wins; T0 is its median. A clean result
has dozens of supporting events, a median residual of ~10 ms and no residual trend (slope ~0 = the
recording plays in real time). Prints T0 for build_clip_gt.py.
"""
import json, re, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd

B = "https://api.openf1.org/v1"


def q(u):
    """GET an OpenF1 endpoint path (appended to B) and return the parsed JSON.

    Retries up to 8 times with growing waits on HTTP 429; returns [] on 404.

    Raises:
        urllib.error.HTTPError for other HTTP errors; RuntimeError if still rate-limited."""
    for k in range(8):
        try:
            with urllib.request.urlopen(B + u, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return []
            if e.code != 429:
                raise
            time.sleep(2 + 2 * k)                  # OpenF1 rate limit
    raise RuntimeError("OpenF1 rate limit")


def ocr_tower(video, box=(90, 100, 440, 1320)):
    """Tower text per frame -> [(t, {NAME: text after the name})]. box = x0, y0, x1, y1 at 2388 px width."""
    cap = cv2.VideoCapture(video); crops, ts = [], []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        k = f.shape[1] / 2388
        x0, y0, x1, y1 = [int(v * k) for v in box]
        g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        crops.append(255 - cv2.resize(g, None, fx=2 / k, fy=2 / k, interpolation=cv2.INTER_CUBIC))
    def ocr(img):
        """OCR one tower crop with tesseract (--psm 6) and return its text."""
        buf = cv2.imencode(".png", img)[1].tobytes()
        return subprocess.run(["tesseract", "stdin", "stdout", "--psm", "6"], input=buf, capture_output=True).stdout.decode("utf8", "ignore")
    todo, same, prev = [], {}, None
    for i, c in enumerate(crops):                 # re-OCR only when the tower changed
        if prev is not None and np.abs(c.astype(int) - prev).mean() < 0.5:
            same[i] = i - 1; continue
        todo.append(i); prev = c.astype(int)
    texts = [None] * len(crops)
    with ThreadPoolExecutor(10) as ex:
        for i, txt in zip(todo, ex.map(lambda i: ocr(crops[i]), todo)):
            texts[i] = txt
    for i in range(len(texts)):
        if texts[i] is None:
            texts[i] = texts[same[i]]
    out = []
    for t, txt in zip(ts, texts):
        rows = {}
        for line in txt.splitlines():
            m = re.search(r"\b([A-Z]{3})\b\W*(.*)$", line)
            if m and m.group(1) != "LAP":
                rows.setdefault(m.group(1), m.group(2).strip())
        out.append((t, rows))
    return out


def value(s):
    """Parse a tower value with three decimals ("+0401" -> 0.401, "5.909" -> 5.909); None if none."""
    m = re.match(r"\+?(\d+)[.,]?(\d{3})(?!\d)", s.replace(" ", ""))   # "+0401" / "5909m" -> 0.401 / 5.909
    return int(m.group(1)) + int(m.group(2)) / 1000 if m else None


def main(video, sk, lap, live_from=0.0):
    """Estimate T0, the UTC time of the clip's first frame, by matching tower events to OpenF1 intervals.

    Args:
        video: clip path; sk: OpenF1 session key; lap: lap shown on the tower.
        live_from: ignore frames before this video time (s).

    Prints the supporting events, residual statistics and playback rate, then "T0 <ISO time>".

    Returns:
        T0 as a UTC pandas Timestamp; exits if no event matched."""
    sk, lap, live_from = int(sk), int(lap), float(live_from)
    drv = {d["name_acronym"]: d["driver_number"] for d in q(f"/drivers?session_key={sk}")}
    laps = pd.DataFrame(q(f"/laps?session_key={sk}&lap_number={lap}")).dropna(subset=["date_start"])
    st = pd.to_datetime(laps.date_start, format="ISO8601", utc=True)
    w0, w1 = st.min() - pd.Timedelta(seconds=60), st.max() + pd.Timedelta(seconds=200)
    iv = pd.DataFrame(q(f"/intervals?session_key={sk}&date>={w0:%Y-%m-%dT%H:%M:%S}&date<={w1:%Y-%m-%dT%H:%M:%S}"))
    iv["date"] = pd.to_datetime(iv.date, format="ISO8601", utc=True)
    for c in ("interval", "gap_to_leader"):
        iv[c] = pd.to_numeric(iv[c], errors="coerce")
    frames = [(t, r) for t, r in ocr_tower(video) if t >= live_from]
    events = []
    for name, num in drv.items():
        held, run = None, []
        for t, rows in frames:
            v = value(rows.get(name, ""))
            run = run + [(t, v)] if v is not None and run and v == run[-1][1] else ([(t, v)] if v is not None else [])
            if len(run) == 3 and run[0][1] != held:
                if held is not None:
                    events.append((name, num, run[0][0], run[0][1]))
                held = run[0][1]
    votes = []
    for name, num, t, v in events:
        d = iv[iv.driver_number == num]
        for col in ("interval", "gap_to_leader"):
            for dt in d[(d[col] - v).abs() < 0.0006].date:
                votes.append(((dt - w0).total_seconds() - t, name, col, t, v))
    if not votes:
        sys.exit("no tower event matched OpenF1 - wrong session / lap, or the tower was not read")
    off = np.array([x[0] for x in votes])
    best = max(off, key=lambda o: np.sum(np.abs(off - o) < 0.15))
    sel = sorted([x for x in votes if abs(x[0] - best) < 0.15], key=lambda x: x[3])
    o = np.array([x[0] for x in sel]); mid = float(np.median(o)); t_ev = np.array([x[3] for x in sel])
    T0 = w0 + pd.Timedelta(seconds=mid)
    for x in sel:
        print(f"  {x[1]} {x[2]:13s} video {x[3]:6.3f}s  {x[4]:7.3f}  resid {x[0] - mid:+.3f}")
    slope = np.polyfit(t_ev, o - mid, 1)[0] if len(sel) > 2 else float("nan")
    print(f"events {len(events)}, supporting {len(sel)}/{len(votes)} votes, median |resid| "
          f"{np.median(np.abs(o - mid)) * 1000:.0f} ms, playback rate {1 + slope:.4f}")
    print("T0", T0.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z")
    return T0


if __name__ == "__main__":
    main(*sys.argv[1:5])
