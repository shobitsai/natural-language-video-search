# Stage 2 notes: small objects and interactions

**Result:** switching from SigLIP to SigLIP 2 raised the supplied queries from 8/13 to 10/13, with no
change on Q01 to Q05 and no extra indexing time. Searching needs about twice the memory.

Top three frames per query, before and after: [results/stage2_comparison.jpg](results/stage2_comparison.jpg).
Answers: [before](results/stage2_before.json), [after](results/stage2_after.json).

## The miss studied: Q06, the camouflage backpack

The frozen Stage 1 version returned a bus. The explanation and prediction were
[written down first](results/stage2_prediction.md): the backpack is too small once a 1920x1080 frame is
shrunk to 224x224, so quarter-frame crops should fix Q06 but not Q10 or Q13.

The prediction held: with crops, Q06 moved to V1 and Q10 and Q13 stayed wrong. However, SigLIP 2 also fixes
Q06 **without** crops at the same 224x224 size. So lost pixels were not the whole story: enough detail
survives for a stronger model to use. Its score is still only about 0.00, so this is a weak match.

## Four versions compared

All searched four videos. Correct at rank 1:

| Version | Supplied, Q01 to Q05 | Supplied, Q06 to Q13 | Own tuning queries | Own held-out queries | Total |
|---|---|---|---|---|---|
| SigLIP (Stage 1) | 5/5 | 3/8 | 4/10 | 3/10 | 15/33 |
| SigLIP with crops | 5/5 | 4/8 | 5/10 | 3/10 | 17/33 |
| **SigLIP 2 (chosen)** | **5/5** | **5/8** | **4/10** | **4/10** | **18/33** |
| SigLIP 2 with crops | 5/5 | 4/8 | 3/10 | 3/10 | 15/33 |

SigLIP 2 was chosen because it has the best total and does not need the extra crop encoding. The lead over
SigLIP with crops is one query, so accuracy alone does not settle it. Combining both was worse than either.

**Limits of this comparison.** The time ranges were set by the AI agent from still frames. The own queries
were labelled for V1 and V2 only, so a valid match in V3 or V4 counts as wrong. The held-out set had already
been used once in Stage 1. In Q10 the person in red is walking slowly at the chosen moment.

## Regressions

None on Q01 to Q05. Among the own tuning queries, D05 and D06 were gained, but D01 (man in a fur-hooded
coat) and D07 (bus behind a red SUV) were lost.

## Cost

Four 60 s videos, 480 frames, on the same CPU:

| | SigLIP | SigLIP 2 | SigLIP 2 with crops |
|---|---|---|---|
| Images encoded | 480 | 480 | 1819 |
| Indexing time | 206 s | 186 s | 641 s |
| Index size | 729 KB | 729 KB | 2745 KB |
| Search, peak memory | 779 MB | 1521 MB | not measured |
| Search, warm median | 173 ms | 125 ms | not measured |
| Model download | 813 MB | 1.5 GB | 1.5 GB |

The two whole-frame versions do the same image work; the time difference is normal variation on this laptop.

## Still wrong

- **Q13, getting up from the chair:** the right moment (V4 at 9.5 s) is now ranked second.
- **Q12, reaching for the drinks:** the right moment (V3 at 49.0 s) is ranked third.
- **Q11, bending over a bag:** right video, wrong moment.

All three are short actions that a single frame shows poorly. Comparing neighbouring frames is the next
thing to try.

---

# Stage 1 notes

These describe the Stage 1 version, which used SigLIP. Reproduce it with `index --model siglip`.

## Measurements

| | |
|---|---|
| Model | `google/siglip-base-patch16-224`, revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` |
| Device | CPU, Intel Core i5-1135G7, 8 GB RAM |
| Frames processed | 240 (two 60 s videos at 2 frames per second) |
| Indexing time | 98.5 s, plus 1.1 s to load the model |
| Index size | 365 KB |
| Warm query latency | median 141 to 507 ms across runs, depending on what else the laptop was doing |

A new search process takes about 30 s to start on this laptop. Most of that is importing PyTorch and
Transformers; the text model itself loads in under 2 s.

## Design

- **SigLIP B/16** is stronger than OpenAI's CLIP B/16 at matching text to images (COCO text-to-image
  recall@1 of 47.2 against 33.1, SigLIP 2 paper, table 1) and fits in 8 GB of RAM.
- **Half the model at a time.** Indexing loads only the image half and searching only the text half.
  The embeddings were checked against the full model and match (cosine 1.0000).
- **Two frames per second**, so no moment is more than about 0.25 s from a sampled frame.
- **No duplicate removal.** The cameras are fixed, so frames where only a small cyclist moved look
  almost identical and could be dropped by mistake.
- **No vector database.** A few hundred vectors are compared directly.
- **Query cleaning.** "Find" and "Show" are removed, because image captions don't start that way.
- **Before and after.** "X after Y has left" is split into X and Y. In each video the tool finds the
  frame that best matches Y, then only considers frames of X later than that. "Before" works the other
  way round. It relies on wording rules and on finding Y correctly.

## Experiments

Two query sets, both written and labelled by the AI agent from sampled frames, in `eval/`:

- **Tuning set** (15): the 5 supplied queries plus 10 deliberately harder ones.
- **Held-out set** (10): written before any of the changes below were tried, and scored once settings
  were fixed. Same two videos, so it does not show how the tool handles new scenes.

Correct at rank 1, at 2 fps:

| Version | Tuning | Held-out |
|---|---|---|
| Original query text, whole frames | 6/15 | not measured |
| Cleaned query text (first version) | 8/15 | not measured |
| **Plus before/after ordering (current default)** | **9/15** | **3/10** |
| Plus quarter-frame crops (`--crops`) | 10/15 | 3/10 |

All 5 supplied queries are correct from the first cleaned version onwards.

- **Crops were rejected as the default.** Each frame was also embedded as four quarters, so small objects
  keep more pixels. On the tuning set the mean reciprocal rank rose from 0.64 to 0.73, but on the held-out
  set it fell from 0.41 to 0.36. Indexing took 297 s instead of 98 s. The tuning gain did not carry over.
- **Background subtraction** (removing each video's average embedding) changed nothing at low strength
  and dropped the first version from 8/15 to 5/15 at full strength.
- **Frame rate** barely matters: 7, 8 and 7 out of 15 at 1, 2 and 4 fps, measured before the ordering step
  was added. 2 fps was kept for its time coverage at half the cost of 4 fps.
- With this few queries, a difference of one or two is not meaningful.

Reproduce with `python tools/evaluate.py --index index --queries eval/dev_queries.json --labels eval/labels.json`.

## A surprising result: Q05

*"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."*

The first version returned the **cyclist** at 34.0 s (score 0.107).

**Explanation:** the model matches the things a sentence mentions and mostly ignores "after" and "gone",
so naming the bicycle pulls the match towards the bicycle.

**Test:** remove "after the bus and bicycle are gone" and change nothing else. The top result moved to
51.5 s, where the pedestrian is walking left. Swapping in "after the car is gone" also returned the
pedestrian, at 54.0 s. Both agree with the explanation.

## Known failures

- **Clothing and small details**, such as striped leggings (H03) or a green jacket (D08). The model often
  finds the right room but not the right person.
- **Position and direction**, such as "arriving from the left" (H01) or "leaving on the right" (H06). It
  finds the cyclist and the bus, but at the wrong moment.
- **Before/after wording** outside the patterns in `vsearch/encoder.py` is treated as plain description.
