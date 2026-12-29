# Stage 4 report: repeated search and event order

**Speed:** a repeated query now takes 0.37 s instead of 5.84 s, with the same answers. A query that lands on a
frame not checked before still takes about 6 s.

**Accuracy:** 18 of the 24 public queries are right, before and after, including 3 of the 4 new ones.

## The bottleneck and the change

Ranking all 480 frames takes 0.14 s. The object check, added in Stage 3, takes about 5.7 s, nearly all of it
running the OWLv2 detector on the chosen frame.

That work depends only on the frame, not on the query. So the detector's result for each checked frame is now
saved in the index folder and reused by later searches. Only the short comparison with the query's words is
repeated. Rebuilding the index deletes the saved results, and a damaged file is made again.

## Measurements

Same laptop (Intel i5-1135G7, 8 GB, no GPU used), same 24 queries, same index, same 960-pixel detector input, run
one after the other. Warm times come from three passes over all queries after one warm-up pass, 72 timings in
all. They cover text encoding, ranking, reading the video frame and the object check.

| | Before | After |
|---|---|---|
| Frames indexed | 480 | 480 |
| Index build | 184 s | 184 s (same build) |
| Index size | 729 KB | 729 KB + 42 MB of saved checks (21 frames) |
| Cold start, one query, three runs | 31.9, 33.5, 32.7 s | 42.7, 32.9, 38.3 s |
| New frames (warm-up pass), median / p95 | 5.99 / 6.56 s | 5.89 / 6.30 s |
| **Warm, median / p95** | **5.84 / 6.45 s** | **0.37 / 0.57 s** |

Raw data: [before](results/stage4_timing_before.json), [after](results/stage4_timing_after.json). "Before" is
the same code with `--no-reuse`, which checks every frame again on each pass.

**What is cached:** the after column's warm times are all cache hits, because the warm-up pass checks the same
frames. Within one pass, queries that share a frame share its result in both versions. The operating system also
keeps recently read files in memory.

**Trade-offs**

- New queries only gain when they land on a frame that was checked before.
- Cold start did not improve. Most of it is starting Python and loading two models, and it varied by 10 s.
- Each checked frame adds 2 MB. Checking all 480 frames would take about 1 GB.
- Saved values are rounded to 16-bit. All 24 answers were the same with and without reuse, in every pass.

## Event order

The brief says some queries depend on order. Q24 did, but the tool ignored its "after someone in light blue has
arrived there", because it only recognised events starting with words like "the" or "a". It now also recognises
pronouns and "-ing" words, as in "before it stops" or "after sitting down".

Other ideas were tested on the Stage 3 calibration queries and 12 new time-order queries. Another 12 were written,
labelled and committed before the choice was run on them once.

| Right frame ranked first | Calibration | Order, tuning | Order, held-out |
|---|---|---|---|
| Stage 3 | 14/23 | 0/12 | 4/12 |
| Middle of the event instead of its best frame | 12 to 13/23 | not run | not run |
| Wording fix + best pair of events in order + correction for frames that match everything | 14/23 | 5/12 | 3/12 |
| **Wording fix only (chosen)** | **14/23** | **3/12** | **5/12** |

The combined version looked best on tuning and worse on held-out queries, so only the wording fix was kept. Its
5/12 is not a clean held-out result: "before they walk" was added after seeing how those queries were split, and
that gave the extra one. Order questions remain weak. Most misses pick the wrong video or the wrong pose.

## Two failures

Chosen and right frames: [results/stage4_failures.jpg](results/stage4_failures.jpg).

1. **Q22, bus crossing in front of the orange lift. Chosen V2 at 17.0 s, right from 18.0 to 21.7 s.** The order
   part worked, since the cyclist comes later. But at 17.0 s the bus has not reached the lift. That frame scores
   0.1159 and the right one at 20.5 s scores 0.1153. The model sees a bus and a lift in both and barely
   separates "near" from "in front of". The object check passes too, as it ignores positions. A next step would be
   comparing the detector's boxes for the bus and the lift.
2. **Q12, someone in light blue reaching toward the drinks. Chosen V3 at 0.0 s, right from 42.7 to 51.5 s.** At
   0.0 s the person in light blue is by the chairs and nobody is at the table. All the named things are visible,
   so the check passes. The first right frame is only seventh (0.117 against 0.128). The person is small and the
   action is short, and a single 224-pixel frame does not show it well. A model that looks at several frames
   would be the next thing to test.

## AI suggestions

- **Changed:** the agent proposed the three combined changes above. The held-out queries showed no gain, so two
  were dropped.
- **Rejected:** running the detector with 8-bit numbers. Encoding a frame fell from about 5.6 s to 3.8 s, but
  8 of 28 object checks changed, and it no longer recognised the white bus in Q02.

The AI agent also wrote the test queries and labels, so they may share its blind spots. See
[AGENT_LOG.md](AGENT_LOG.md).
