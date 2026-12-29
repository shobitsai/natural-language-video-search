# Agent log

An AI coding agent was used to write and test the code, as the assessment allows.

- **Instruction:** "go with SigLIP B/16, download it and build", after comparing models and sampling rates.
- **Check:** the agent drew the chosen frames on a contact sheet and looked at each one. Q05 showed the
  cyclist when it should have shown a pedestrian. Searching again without the "after the bus and bicycle
  are gone" part returned the pedestrian.
- **Decision:** search only for the event being asked for in before/after queries. Time order was added later.

## Accuracy work

- **Instruction:** "try improving its accuracy", with a target of at least 9 out of 10.
- **Check:** ten new queries were written before tuning and scored once at the end. Quarter-frame crops
  gained one query on the tuning set but none on the new queries, and tripled indexing time.
- **Decision:** leave crops off by default, keep the before/after ordering, and report that the target was
  not reached.

## Stage 2

- **Instruction:** test quarter-frame crops and SigLIP 2 separately, then together.
- **Check:** all four versions were scored on the same 33 queries, including the earlier ones. A regression
  test for the backpack query was run with both models: it fails with SigLIP and passes with SigLIP 2.
- **Decision:** use SigLIP 2 without crops. Crops added cost, and combining the two scored worse.

## Stage 3

- **Instruction:** add an object detector to reject queries with no match, and compare it with a check that
  needs no download.
- **Check:** both were measured on calibration queries. The rule was committed, then run once on 39 held-out
  queries. A plain score cut-off was scored the same way.
- **Decision:** use the detector. The cut-off rejected every held-out query. Q17 was lost, but the rule was not
  adjusted for it, because that would be tuning on the test set.

## Stage 4

- **Instruction:** save checked frames for reuse, and test a better way of picking the moment, with no new
  downloads.
- **Check:** methods were tuned on calibration queries and 12 time-order queries, then the choice was run once on
  12 new ones that were labelled and committed first.
- **Decision (changed):** the agent's suggestion was three changes together. It rose from 0/12 to 5/12 on the
  tuning queries but fell from 4/12 to 3/12 on the new ones. Two changes were dropped and only the wording fix
  was kept.
- **Decision (rejected):** running the detector with 8-bit numbers. It was about a third faster, but 8 of 28 object
  checks changed and it no longer saw the white bus.
