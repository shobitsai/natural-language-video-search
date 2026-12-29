# Changelog

## Stage 4
- The object check saves its result for each frame inside the index (`index/checked`, about 2 MB per frame), so
  later searches that land on the same frame skip the slow step. `search --no-reuse` keeps the Stage 3 behaviour.
  Rebuilding the index deletes the saved results.
- Before/after wording is also recognised with pronouns and "-ing" words: "before it stops", "after sitting down",
  "after someone in red has arrived".
- Added a timing tool, two sets of time-order queries and tests.

## Stage 3
- `search` returns `NOT_FOUND` when an object named in the query is not visible, using OWLv2.
- `search --no-reject` keeps the Stage 2 behaviour.
- The index records where the videos are, because the check reads the chosen frame again.
- Frames are read by jumping to the timestamp instead of from the start.
- Added calibration and held-out queries, a rejection evaluation tool and tests.

## Stage 2
- SigLIP 2 is the default model. The Stage 1 model is available with `--model siglip`.
- Queries are lower-cased before encoding, as both models expect.
- Added a before/after comparison tool and a regression test for the backpack query.
- Results for all 13 supplied queries over four videos.

## Stage 1
- Index and search commands using SigLIP B/16 at 2 frames per second.
- Query cleaning, and real time ordering for before/after queries.
- Optional quarter-frame crops (`--crops`), off by default.
- Contact sheet, evaluation script with tuning and held-out queries, and basic tests.
