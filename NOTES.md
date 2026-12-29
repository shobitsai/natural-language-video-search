# Stage 3 notes: when to return nothing

**Result:** right answers rose from 12/20 to 15/20 on the supplied queries, and from 14/39 to 28/39 on
held-out ones. The cost is about 6 s more per query on this CPU, and a second model (620 MB).

Answers: [before](results/stage3_before.json), [after](results/stage3_after.json).
Frames: [before](results/stage3_before.jpg), [after](contact_sheet.jpg).

## The rule

After the search picks its best frame, the query is split into the objects it names ("a red bicycle",
"the pink bench"). OWLv2, an open-vocabulary object detector, looks for each one in that frame. The answer
becomes `NOT_FOUND` if, for any object:

1. its best detection score is below **0.106**, or
2. the query gives a colour, and another colour fits the same spot better by more than **0.55** (logits).

Words that name no object, such as "the foreground" or "a pink", are ignored.

## How it was chosen

Queries were written and labelled before any rejection method was tested:

- [calibration](eval/stage3_calibration.json), 39 queries: Q01 to Q13, D01 to D10 and 16 impossible ones
- [held-out](eval/stage3_heldout.json), 39 queries: Q14 to Q20, H01 to H10, 8 new possible and 14 new
  impossible ones

Each limit is the midpoint between the nearest right answer and the nearest impossible query in the
calibration set. The rule was committed before the held-out queries were scored, and not changed afterwards.

Signals compared on calibration, for telling the 23 possible queries from the 16 impossible ones (AUC: 0.5 is
guessing, 1.0 is perfect):

| Signal | AUC |
|---|---|
| Search score | 0.50 |
| Search score compared with the query's other frames | 0.56 |
| Wording: does removing an object from the query lower its score? | 0.67 |
| Detector: weakest phrase, including non-objects | 0.67 |

Ignoring non-objects raised the detector to 0.89, measured on the 14 queries whose frame was right. Asking
whether one of 80 common objects fits better gave 0.88, so it was left out.

## Results

| | Calibration | Held-out | Supplied, Q01 to Q20 |
|---|---|---|---|
| Impossible queries rejected | 10/16 | 16/18 | 4/4 |
| Right answers kept | 14/14 | 12/14 | 11/12 |
| Total right, before | 14/39 | 14/39 | 12/20 |
| Total right, after | 24/39 | 28/39 | 15/20 |

The columns overlap: the supplied queries are also in the other two sets. The rest of each total is queries
whose frame was already at the wrong moment.

**Why not a simple score cut-off?** The best one on calibration (0.164) rejects every held-out query, so it
finds nothing. On Q01 to Q20 no cut-off beats 12/20: the missing yellow helmet scores 0.150, and the real
backpack about 0.00.

## Mistakes that remain

- **Genuine matches lost:** Q17, because "a light top" is too vague for the detector, and P01 ("striped track
  trousers"). Q11 is now rejected too, but its frame was already wrong.
- **False matches kept in held-out:** a shopping cart (R08) and an ambulance (R11).
- **False matches kept in calibration:** a skateboard, a stroller, a lab coat, a purple backpack, a fire truck
  and a basketball.
- **The limit is close to the detector's noise.** While writing a test, "a horse" scored 0.115 in a frame with
  only a bus and cars, so it would pass. The limit was left alone.
- **Only objects and colours are checked,** not actions or positions. "A dog under the bench" passes if a dog
  and a bench are both visible anywhere. R13 was rejected for "a game", which is right partly by luck.
- Only the best frame is checked. If the search picks the wrong moment, a genuine match can be rejected.

**Limits of this test.** The AI agent wrote the queries and labels. It had read Q14 to Q20 and seen their old
scores before choosing the method. The impossible queries mostly name clearly absent objects, so subtler ones
may do worse.

## Tried and not kept: fixing the wrong moments

Q11, Q12, Q13 and Q19 are short actions, and the right frame is already among the 20 best in the right video.
Two ways of choosing again among that video's 24 best frames were tested on the 23 possible calibration queries:

| Second look | Calibration | Held-out |
|---|---|---|
| None (current) | 14/23 | 14/21 |
| Zoom in on the named objects and compare again | 12 to 14/23 | not run |
| For action queries, prefer frames with more movement | 15/23 | 14/21 |

- **Zooming in** never fixed Q11 or Q13, and fixed Q12 at only one setting that broke others. So small size is
  not the main problem: the model does not recognise these actions in a still image. This test ignored
  before/after wording, which may explain one of its losses (D03). It would also add about 9 s per query.
- **Movement** fixed Q13 and lost nothing, at almost no cost, but gained nothing on held-out queries. One query is
  not enough evidence to add it.

## Cost

| | Stage 2 | Stage 3 |
|---|---|---|
| Indexing, four videos | 186 s | 225 s (same work, other programs running) |
| Search, warm median | 0.2 s | 0.2 s + 6.1 s object check |
| Search, peak memory | 1521 MB | 1505 MB |
| Downloads | 1.5 GB | 2.1 GB |

- OWLv2 pads widescreen frames to a square. Leaving the padding out cut its time from 12.4 s to 5.7 s per
  frame, with nearly the same scores.
- Frames are read by jumping near the timestamp and checking it: about 0.5 s each, and 28 of 28 were identical
  to a full read.
- The text encoder is unloaded before the detector loads, so peak memory did not rise.
- Queries that share a best frame reuse its features.

The Stage 2 behaviour is available with `search --no-reject`.

---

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
