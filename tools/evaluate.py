"""Measure rank-1 accuracy against hand-labelled time ranges.

    python tools/evaluate.py --index index --queries eval/dev_queries.json --labels eval/labels.json

A labels file maps a query ID to the time ranges where the answer is visible:
    {"Q01": [{"video_id": "V1", "start": 3.0, "end": 9.5}]}
Labels are only used here. main.py never reads them.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import TextEncoder  # noqa: E402
from vsearch.index import CROP_WEIGHT, load, load_queries, rank  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--crop-weights", type=float, nargs="+", default=[CROP_WEIGHT],
                        help="try several weights; 0 uses whole frames only")
    args = parser.parse_args()

    vectors, meta = load(args.index)
    queries = load_queries(args.queries)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    encoder = TextEncoder(meta["model_id"], meta["revision"])
    for weight in args.crop_weights:
        hits = 0
        print(f"\ncrop weight {weight:g}")
        for query in queries:
            order, scores = rank(vectors, meta, encoder, query["text"], weight)
            video_id, time_s = meta["frames"][order[0]]
            hit = any(r["video_id"] == video_id and r["start"] <= time_s <= r["end"]
                      for r in labels[query["id"]])
            hits += hit
            print(f"  {query['id']} {'hit ' if hit else 'MISS'} {video_id} @ {time_s:.2f}s "
                  f"score {scores[order[0]]:.3f}")
        print(f"  correct at rank 1: {hits}/{len(queries)}")


if __name__ == "__main__":
    main()
