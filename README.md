# Video search with natural language

Finds the single best frame, across a folder of videos, for each text query. It embeds sampled
frames once with SigLIP 2, saves them to disk, and compares each query with every saved frame.

![Best frame per query](contact_sheet.jpg)

## Setup

Python 3.12 or newer.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

The first run downloads the model (about 1.5 GB) from Hugging Face and caches it. To fetch it ahead of
time for offline use:

    hf download google/siglip2-base-patch16-224 --revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2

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
- `status` is always `FOUND`; this version does not reject queries.

The Stage 1 model is still available with `index --model siglip`; `search` uses whichever model built the index.

Tests: `python -m unittest discover tests`. One of them needs the model and the V1 and V2 footage in
`videos/`, and is skipped without the footage.

See [NOTES.md](NOTES.md) for design choices, measurements and known failures. Footage credit: [CREDIT.txt](CREDIT.txt).
