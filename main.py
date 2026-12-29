"""Search a folder of videos with natural-language queries.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet  --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
"""
import argparse


def positive(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return number


def main():
    parser = argparse.ArgumentParser(description="Natural-language video search")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("index", help="embed sampled frames and save them to disk")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=positive, default=2.0, help="frames sampled per second (default 2)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--model", choices=["siglip2", "siglip"], default="siglip2",
                   help="siglip2 is stronger; siglip is the Stage 1 model")
    p.add_argument("--crops", action="store_true",
                   help="also embed the four quarters of each frame (experimental, about 3x slower)")

    p = commands.add_parser("search", help="find the best frame for each query")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-reject", action="store_true",
                   help="always return the best frame, as in Stages 1 and 2")
    p.add_argument("--no-reuse", action="store_true",
                   help="check every frame again, as in Stage 3, instead of reusing saved results")

    p = commands.add_parser("sheet", help="draw the best frame for each query")
    p.add_argument("--videos", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.command == "index":
        from vsearch.index import build
        build(args.videos, args.out, args.fps, max(1, args.batch_size), args.crops, args.model)
    elif args.command == "search":
        from vsearch.index import search
        search(args.index, args.queries, args.out, not args.no_reject, not args.no_reuse)
    else:
        from vsearch.sheet import draw
        draw(args.videos, args.queries, args.answers, args.out)


if __name__ == "__main__":
    main()
