# Battle clips with telemetry ground truth

One folder per clip: `<clip>_gt.csv` (one row per video frame, ready for the web UI's ground-truth upload)
and `<clip>.mov` (F1TV screen recording, trimmed to the single battle shot). The videos are not in the
repository: download `f1bv_clip_videos.zip` from the Google Drive link in the main README (Section 3) and
run `unzip f1bv_clip_videos.zip -d datasets/clips/` from the repository root, which puts each `<clip>.mov` next to its CSV. `openf1/` holds the
raw OpenF1 data the truth was built from. `clips.csv` lists every clip: race, OpenF1 session, lap, front /
rear car, the UTC time of frame 0, alignment quality, and which frames of the original recording were kept.

Clip name: `<year>_<race>_L<lap>_<FRONT>_<REAR>`. FRONT is the car ahead for most of the clip; where the
cars swap places (`position_swap` = yes: CHN, BEL, AZE L22) the gap columns go negative while REAR is ahead.

## Truth columns
- `video_t`: seconds from the first frame (the recording's own timestamps; variable frame rate).
- `<NAME>_speed_kmh`, `_throttle`, `_brake`, `_gear`: OpenF1 `car_data` (~4 Hz) interpolated to each frame;
  `<NAME>_nearest_sample_s` is the distance to a real sample. `<NAME>_x_m / _y_m`: track position.
- `gap_m`, `gap_s`: rear car projected onto the front car's path (`location`). This is noisy: about ±5 m,
  so ±0.1 s at low speed. `_smooth` is a 1 s centred mean.
- `official_interval_s`: the time gap between the two cars at a timing loop: the difference of their
  `gap_to_leader` at consecutive crossings. Accurate to the millisecond, sparse (1–4 per clip), signed.
  The most reliable gap value.

## Adding a clip
```
python datasets/telemetry/align_clip_to_timing.py VIDEO SESSION_KEY LAP      # prints T0 (needs tesseract)
python datasets/telemetry/build_clip_gt.py datasets/clips/<clip> datasets/clips/<clip>/<clip>.mov T0 SESSION_KEY 16:LEC 4:NOR
```
The alignment OCRs the timing tower on every frame and matches its value changes to OpenF1 `intervals`.
A good result has 20+ supporting events, a median residual of about 10 ms and a playback rate of about 1.000.
Trim the video first (frame-accurate, timestamps kept: `ffmpeg -vf "select='between(n,A,B)',setpts=PTS-STARTPTS" -fps_mode passthrough -c:v libx264 -crf 12 -video_track_timescale 600`),
or align the trimmed file directly.
