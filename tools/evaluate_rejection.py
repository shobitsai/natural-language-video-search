"""Compare answers before and after adding rejection.

    python tools/evaluate_rejection.py --queries eval/stage3_heldout.json --labels eval/stage3_labels.json \
        --before before.json --after after.json

The queries file marks each query with "present": true or false. The labels file gives the correct time
ranges, in the format described in tools/evaluate.py. main.py never reads either of these.
"""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    for name in ("queries", "labels", "before", "after"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    labels = read(args.labels)
    before, after = ({a["id"]: a for a in read(path)} for path in (args.before, args.after))

    def correct(answer):
        return any(r["video_id"] == answer["video_id"] and r["start"] <= answer["time_s"] <= r["end"]
                   for r in labels[answer["id"]])

    counts = dict.fromkeys(("absent", "rejected", "present", "right before", "kept", "wrong rejected"), 0)
    for query in read(args.queries):
        name, found = query["id"], after[query["id"]]["status"] == "FOUND"
        if not query["present"]:
            counts["absent"] += 1
            counts["rejected"] += not found
            result = "WRONG: false match" if found else "right: rejected"
        else:
            counts["present"] += 1
            right = correct(before[name])
            counts["right before"] += right
            counts["kept"] += right and found
            counts["wrong rejected"] += not right and not found
            result = ("right: kept" if found else "WRONG: match lost") if right else (
                "WRONG: wrong moment" if found else "WRONG: wrong moment, now rejected")
        print(f"  {name}  {result:36}{query['text']}")
    print(f"absent queries rejected:     {counts['rejected']}/{counts['absent']}")
    print(f"correct matches kept:        {counts['kept']}/{counts['right before']}  (of {counts['present']} present)")
    print(f"wrong moments also rejected: {counts['wrong rejected']}")
    print(f"total right: {counts['right before']} before, {counts['kept'] + counts['rejected']} after, "
          f"of {counts['absent'] + counts['present']}")


if __name__ == "__main__":
    main()
