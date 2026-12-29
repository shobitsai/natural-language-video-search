# Changelog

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
