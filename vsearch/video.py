"""Video discovery and time-based frame sampling."""
from pathlib import Path

import cv2

EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(folder):
    """Return {video_id: path}, where the video ID is the file name without its extension."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"error: video folder not found: {folder}")
    videos = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            if path.stem in videos:
                raise SystemExit(f"error: two videos share the ID '{path.stem}'")
            videos[path.stem] = path
    if not videos:
        raise SystemExit(f"error: no videos found in {folder}")
    return videos


def sample_frames(path, fps, start=0.0):
    """Yield (time_s, RGB frame) about `fps` times per second, from `start` seconds on.

    Times come from the container's presentation timestamps, so they stay correct for
    variable-frame-rate files. Every frame is grabbed in order (seeking is unreliable with
    inter-coded video) but only the sampled ones are converted to pixels.
    """
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open {path}")
        native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        frame_number, last_time, next_time = 0, -1.0, start
        while capture.grab():
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if time_s <= last_time:  # missing or broken timestamp: use the frame number
                time_s = max(frame_number / native_fps, last_time + 1 / native_fps)
            last_time = time_s
            frame_number += 1
            if time_s + 1e-6 < next_time:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            yield time_s, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            while next_time <= time_s + 1e-6:
                next_time += 1 / fps
    finally:
        capture.release()


def read_frame(path, time_s):
    """Return the RGB frame at `time_s`, as reported by `sample_frames`."""
    # Jump close to the frame, but accept it only if its timestamp matches exactly.
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, time_s - 0.5) * 1000)
        while capture.grab():
            now = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if abs(now - time_s) <= 0.002:
                ok, frame = capture.retrieve()
                if ok:
                    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if now > time_s:
                break
    finally:
        capture.release()
    # Otherwise read from the beginning, which is slower but works for any file.
    for _, frame in sample_frames(path, fps=1, start=time_s - 0.002):  # times are rounded to 1 ms
        return frame
    raise ValueError(f"no frame at {time_s}s in {path}")
