# Video search with natural language

Finds the single best frame, across a folder of videos, for each text query. It embeds sampled
frames once with SigLIP 2, saves them to disk, and compares each query with every saved frame. An object
detector (OWLv2) then checks the best frame, and the answer is `NOT_FOUND` if something named in the query is
not there.

![Best frame per query](contact_sheet.jpg)

## Setup

Python 3.12 or newer.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads the models (about 2.1 GB) from Hugging Face and caches them. To fetch them ahead of
time for offline use:

    hf download google/siglip2-base-patch16-224 --revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
    hf download google/owlv2-base-patch16-ensemble --revision cfd3195ba4ea9592eec887ded089f4c08eff231d

It uses an NVIDIA or Apple GPU if PyTorch can see one, and otherwise the CPU. Only the CPU path has been tested.
Allow about 2 GB of free memory.

## Use

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg

- The video ID is the file name without its extension.
- `time_s` is the frame's own timestamp, in seconds from the start of the supplied file.
- `score` is the cosine similarity between the query and the frame. Higher is better. It is only for
  ranking: it is not a probability, and scores from different queries are not comparable.
- `status` is `FOUND` or `NOT_FOUND`. A `NOT_FOUND` answer has only `id` and `status`. The reason is printed
  while searching.
- `search` needs the videos to still be where they were indexed. If one is missing, it prints a warning and
  returns the best frame unchecked.
- The check takes about 6 s per new frame on a laptop CPU. The result is saved in `index/checked` (about 2 MB
  per frame) and reused by later searches. Rebuilding the index clears it, and `search --no-reuse` ignores it.
- `search --no-reject` skips the check and always returns the best frame.

The Stage 1 model is still available with `index --model siglip`; `search` uses whichever model built the index.

Tests: `python -m unittest discover tests`. Two of them need the models and the V1 and V2 footage in
`videos/`, and are skipped without the footage.

Timing: `python tools/benchmark.py --index index --queries queries.json --out timing.json`. It deletes the saved
checks first.

See [REPORT.md](REPORT.md) for the Stage 4 results, and [NOTES.md](NOTES.md) for the earlier design choices,
measurements and known failures. Footage credit: [CREDIT.txt](CREDIT.txt).
