"""Draw the top three frames per query for two indexes, side by side.

    python tools/compare.py --before index_old --after index --videos videos \
        --queries results/queries_stage2.json --out results/stage2_comparison.jpg

Frames less than two seconds apart in one video count as the same moment and are shown once.
"""
import argparse
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import TextEncoder  # noqa: E402
from vsearch.index import load, load_queries, rank  # noqa: E402
from vsearch.video import list_videos, read_frame  # noqa: E402

WIDTH, HEIGHT, CAPTION, TITLE, GAP = 300, 169, 22, 26, 24


def top_moments(index_dir, queries, count=3):
    vectors, meta = load(index_dir)
    encoder = TextEncoder(meta["model_id"], meta["revision"])
    results = []
    for query in queries:
        order, scores = rank(vectors, meta, encoder, query["text"])
        moments = []
        for row in order:
            video_id, time_s = meta["frames"][row]
            if all(video_id != v or abs(time_s - t) >= 2 for v, t, _ in moments):
                moments.append((video_id, time_s, float(scores[row])))
            if len(moments) == count:
                break
        results.append(moments)
    return results


def main():
    parser = argparse.ArgumentParser()
    for name in ("before", "after", "videos", "queries", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()

    videos, queries = list_videos(args.videos), load_queries(args.queries)
    sides = [top_moments(args.before, queries), top_moments(args.after, queries)]
    row_height = TITLE + HEIGHT + CAPTION
    sheet = Image.new("RGB", (WIDTH * 6 + GAP, 30 + row_height * len(queries)), "white")
    pen, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=15)
    for side, name in enumerate(("BEFORE", "AFTER")):
        pen.text((side * (WIDTH * 3 + GAP) + 6, 6), f"{name}: ranks 1, 2 and 3", fill="black", font=font)
    for i, query in enumerate(queries):
        y = 30 + i * row_height
        pen.text((6, y + 5), textwrap.shorten(f"{query['id']}  {query['text']}", 150), fill="black", font=font)
        for side, results in enumerate(sides):
            for j, (video_id, time_s, score) in enumerate(results[i]):
                x = side * (WIDTH * 3 + GAP) + j * WIDTH
                frame = Image.fromarray(read_frame(videos[video_id], time_s))
                sheet.paste(frame.resize((WIDTH - 4, HEIGHT)), (x, y + TITLE))
                pen.text((x + 4, y + TITLE + HEIGHT + 2), f"{video_id} @ {time_s:.1f}s   {score:.3f}",
                         fill="black", font=font)
    sheet.save(args.out, quality=85)


if __name__ == "__main__":
    main()
