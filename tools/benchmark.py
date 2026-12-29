"""Time repeated searches.

    python tools/benchmark.py --index index --queries queries.json --out results/timing.json
    python tools/benchmark.py --index index --queries queries.json --out results/timing.json --no-reuse

Cold start: the search command with one query, from starting Python to the answer being written, three times.
Warm: models already loaded, one warm-up pass over all queries, then three timed passes. Each query's time
covers text encoding, ranking, reading the video frame and the object check. Saved frame checks are deleted
first, so the warm-up pass shows what frames cost when they are new.
"""
import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsearch.detector import Detector  # noqa: E402
from vsearch.encoder import TextEncoder, pick_device  # noqa: E402
from vsearch.index import CHECKED, load, load_queries, rank, reject_missing  # noqa: E402

PASSES = 3


def clear(folder):
    for path in folder.glob("*.npy"):
        path.unlink()


def cold_starts(index, query, reuse):
    """Seconds for the whole search command: with no saved check, then twice more."""
    with tempfile.TemporaryDirectory() as folder:
        queries = Path(folder) / "one.json"
        queries.write_text(json.dumps([query]), encoding="utf-8")
        command = [sys.executable, str(ROOT / "main.py"), "search", "--index", str(index), "--queries", str(queries),
                   "--out", str(Path(folder) / "out.json")] + ([] if reuse else ["--no-reuse"])
        times = []
        for _ in range(3):
            started = time.perf_counter()
            subprocess.run(command, check=True, capture_output=True)
            times.append(round(time.perf_counter() - started, 2))
    return times


def summary(times):
    return {"median_s": round(float(np.median(times)), 3), "p95_s": round(float(np.percentile(times, 95)), 3),
            "samples": len(times)}


def main():
    parser = argparse.ArgumentParser()
    for name in ("index", "queries", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--no-reuse", action="store_true", help="measure the Stage 3 behaviour")
    args = parser.parse_args()
    if pick_device() != "cpu":
        raise SystemExit("error: this script is written for a CPU; a GPU would need synchronising before each reading")

    reuse, index = not args.no_reuse, Path(args.index)
    folder = index / CHECKED
    queries = load_queries(args.queries)
    clear(folder)
    cold = cold_starts(index, queries[0], reuse)
    print("cold starts", cold, flush=True)
    clear(folder)

    # As in the search command, the two models are used one after the other to save memory.
    vectors, meta = load(index)
    encoder = TextEncoder(meta["model_id"], meta["revision"])
    ranking, answers = [], []
    for number in range(1 + PASSES):
        times = []
        for query in queries:
            started = time.perf_counter()
            order, scores = rank(vectors, meta, encoder, query["text"])
            times.append(time.perf_counter() - started)
            if number == 0:
                video_id, time_s = meta["frames"][order[0]]
                answers.append({"id": query["id"], "status": "FOUND", "video_id": video_id, "time_s": time_s})
        ranking.append(times)
    del encoder

    detector, checking, results = Detector(), [], []
    for number in range(1 + PASSES):
        times = []
        results.append(reject_missing(queries, answers, meta, folder if reuse else None, detector, times))
        checking.append(times)
        print(f"pass {number}: {sum(times):.1f} s of checks", flush=True)

    total = np.array(ranking) + np.array(checking)
    saved = list(folder.glob("*.npy"))
    report = {
        "saved_checks_reused": reuse, "device": platform.processor(), "queries": len(queries), "passes": PASSES,
        "indexed_frames": meta["frame_count"], "index_build_s": meta["index_s"],
        "index_kb": round(sum(p.stat().st_size for p in index.glob("*") if p.is_file()) / 1024),
        "saved_checks": len(saved), "saved_checks_kb": round(sum(p.stat().st_size for p in saved) / 1024),
        "cold_start_s": cold, "warm_up_pass": summary(total[0]), "warm": summary(total[1:].ravel()),
        "warm_ranking_only": summary(np.array(ranking)[1:].ravel()),
        "answers_same_every_pass": all(r == results[0] for r in results),
        "warm_times_s": total[1:].round(3).tolist(),
    }
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "warm_times_s"}, indent=1))


if __name__ == "__main__":
    main()
