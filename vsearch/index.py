"""Build, save, load and search the frame index."""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .video import list_videos, read_frame, sample_frames


CHECKED = "checked"  # folder inside the index with the detector's results for frames already checked


def log(message):
    print(message, file=sys.stderr, flush=True)


CROP_WEIGHT = 0.7  # share of the score that comes from the best quarter-frame crop


def split_views(frame, crops):
    """The whole frame, then (optionally) its four quarters so small objects keep more pixels."""
    if not crops:
        return [frame]
    h, w = frame.shape[0] // 2, frame.shape[1] // 2
    return [frame] + [np.ascontiguousarray(frame[y:y + h, x:x + w]) for y in (0, h) for x in (0, w)]


def has_changed(view, previous):
    """Compare small blurred copies. Tuned to notice a small moving person but not video noise."""
    difference = np.abs(view.astype(np.int16) - previous.astype(np.int16))
    return (difference > 20).mean() > 0.001


def thumbnail(view):
    grey = cv2.resize(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), (240, 135), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(grey, (3, 3), 0)


def build(videos_dir, out_dir, fps, batch_size, crops=False, model="siglip2"):
    from .encoder import MODELS, ImageEncoder

    videos = list_videos(videos_dir)
    started = time.perf_counter()
    model_id, revision = MODELS[model]
    encoder = ImageEncoder(model_id, revision)
    load_s = time.perf_counter() - started

    started = time.perf_counter()
    vectors, frames, views, failed, batch = [], [], [], [], []
    encoded = 0

    def flush():
        if batch:
            vectors.append(encoder.encode(batch))
            batch.clear()

    for video_id, path in videos.items():
        count, last = 0, {}  # last: crop number -> (thumbnail, row of its embedding)
        try:
            for time_s, frame in sample_frames(path, fps):
                rows = []
                for number, view in enumerate(split_views(frame, crops)):
                    small = thumbnail(view)
                    # The whole frame is always encoded; an unchanged crop reuses its last embedding.
                    if number == 0 or number not in last or has_changed(small, last[number][0]):
                        last[number] = (small, encoded)
                        batch.append(encoder.preprocess(view))
                        encoded += 1
                        if len(batch) == batch_size:
                            flush()
                    rows.append(last[number][1])
                frames.append([video_id, round(time_s, 3)])
                views.append(rows)
                count += 1
        except ValueError as error:
            log(f"warning: {error}")
        if not count:
            failed.append(video_id)
            log(f"warning: no frames read from {path}")
        log(f"{video_id}: {count} frames")
    flush()
    if not frames:
        raise SystemExit("error: no frames could be read from any video")
    index_s = time.perf_counter() - started

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in (out / CHECKED).glob("*.npy"):  # these may belong to different footage
        old.unlink()
    np.save(out / "embeddings.npy", np.concatenate(vectors).astype(np.float16))
    np.save(out / "views.npy", np.array(views, dtype=np.int32))
    meta = {
        "model_id": model_id, "revision": revision, "device": encoder.device,
        "sample_fps": fps, "crops": crops, "frame_count": len(frames), "images_encoded": encoded,
        "failed_videos": failed,
        "video_files": {video_id: str(Path(path).resolve()) for video_id, path in videos.items()},
        "model_load_s": round(load_s, 2), "index_s": round(index_s, 2),
        "frames": frames,
    }
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    size = sum((out / name).stat().st_size for name in ("embeddings.npy", "views.npy", "meta.json"))
    log(f"indexed {len(frames)} frames ({encoded} images) in {index_s:.1f}s on {encoder.device} "
        f"(model load {load_s:.1f}s); index size {size / 1024:.0f} KB")


def load(index_dir):
    path = Path(index_dir)
    if not (path / "meta.json").is_file():
        raise SystemExit(f"error: no index found in {path}; run the index command first")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    meta["views"] = np.load(path / "views.npy")
    return np.load(path / "embeddings.npy").astype(np.float32), meta


def score_frames(vectors, views, text_vector, crop_weight):
    """Similarity of every frame: a mix of the whole frame and its best-matching crop."""
    scores = (vectors @ text_vector)[views]
    if scores.shape[1] == 1:
        return scores[:, 0]
    return (1 - crop_weight) * scores[:, 0] + crop_weight * scores[:, 1:].max(axis=1)


def rank(vectors, meta, encoder, text, crop_weight=CROP_WEIGHT):
    """Return (frame numbers from best to worst, score of every frame) for one query."""
    from .encoder import split_query

    main, order, event = split_query(text)
    features = encoder.encode([main, event] if order else [main])
    scores = score_frames(vectors, meta["views"], features[0], crop_weight)
    ranking = scores.copy()
    if order:
        # In each video, find when the reference event matches best and keep only frames on the right
        # side of it. Adding that match favours videos in which the event really happens.
        event_scores = score_frames(vectors, meta["views"], features[1], crop_weight)
        names = np.array([video_id for video_id, _ in meta["frames"]])
        times = np.array([time_s for _, time_s in meta["frames"]])
        for name in np.unique(names):
            rows = np.flatnonzero(names == name)
            peak = rows[event_scores[rows].argmax()]
            wrong = times[rows] <= times[peak] if order == "after" else times[rows] >= times[peak]
            ranking[rows] += event_scores[peak] - 10 * wrong
    return np.argsort(-ranking, kind="stable"), scores


def load_queries(path):
    queries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list) or not all(
            isinstance(q, dict) and "id" in q and isinstance(q.get("text"), str) for q in queries):
        raise SystemExit("error: queries must be a JSON array of objects with 'id' and 'text'")
    return queries


def search(index_dir, queries_path, out_path, reject=True, reuse=True):
    from .encoder import TextEncoder

    vectors, meta = load(index_dir)
    queries = load_queries(queries_path)
    answers, latencies = [], []
    if queries:
        encoder = TextEncoder(meta["model_id"], meta["revision"])
        encoder.encode(["warm up"])
    for query in queries:
        started = time.perf_counter()
        order, scores = rank(vectors, meta, encoder, query["text"])
        best = int(order[0])
        latencies.append((time.perf_counter() - started) * 1000)
        video_id, time_s = meta["frames"][best]
        answers.append({"id": query["id"], "status": "FOUND", "video_id": video_id,
                        "time_s": time_s, "score": round(float(scores[best]), 4)})
    if latencies:
        log(f"{len(queries)} queries; warm latency median {np.median(latencies):.0f} ms, "
            f"max {max(latencies):.0f} ms")
    if queries and reject:
        del encoder  # free its memory before the detector is loaded
        answers = reject_missing(queries, answers, meta, Path(index_dir) / CHECKED if reuse else None)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2), encoding="utf-8")


def frame_features(detector, meta, moment, folder):
    """Return (the detector's features for one frame, whether they were already on disk).

    Encoding a frame takes several seconds and doesn't depend on the query, so the result is kept.
    """
    video_id, time_s = moment
    path = folder / f"{video_id}_{time_s:.3f}_{detector.version}.npy" if folder else None
    if path and path.is_file():
        try:
            return detector.unpack(np.load(path)), True
        except (OSError, ValueError, EOFError):
            log(f"warning: {path.name} is damaged and will be made again")
    packed = detector.pack(detector.encode_frame(read_frame(meta["video_files"][video_id], time_s)))
    if path:
        try:
            folder.mkdir(exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.tmp")
            with open(temporary, "wb") as file:
                np.save(file, packed)
            os.replace(temporary, path)  # a stopped run can't leave half a file behind
        except OSError as error:
            log(f"warning: could not save the checked frame: {error}")
    return detector.unpack(packed), False


def reject_missing(queries, answers, meta, folder=None, detector=None, latencies=None):
    """Replace an answer with NOT_FOUND when the detector can't see something the query names."""
    from .detector import Detector

    detector = detector or Detector()
    latencies = [] if latencies is None else latencies
    encoded, checked, reused = {}, [], 0
    for query, answer in zip(queries, answers):
        started = time.perf_counter()
        moment = answer["video_id"], answer["time_s"]
        try:
            if moment not in encoded:
                encoded[moment], from_disk = frame_features(detector, meta, moment, folder)
                reused += from_disk
        except (KeyError, ValueError):
            log(f"warning: could not read the video for {query['id']}; its answer was not checked")
            checked.append(answer)
            continue
        missing = detector.find_missing(encoded[moment], query["text"])
        if missing:
            log(f"{query['id']}: NOT_FOUND, no good match for \"{missing}\"")
            answer = {"id": query["id"], "status": "NOT_FOUND"}
        checked.append(answer)
        latencies.append(time.perf_counter() - started)
    if latencies:
        log(f"object check: median {np.median(latencies):.1f} s, max {max(latencies):.1f} s per query; "
            f"{reused} of {len(encoded)} frames reused from earlier searches")
    return checked
