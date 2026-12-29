"""SigLIP and SigLIP 2 image and text encoders. Each is loaded separately to keep memory use low."""
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, SiglipTextModel, SiglipVisionModel
from transformers.utils import logging

# Loading one half of the checkpoint prints a long report about the unused other half.
logging.set_verbosity_error()
logging.disable_progress_bar()

MODELS = {  # short name: (Hugging Face model, exact revision)
    "siglip": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
    "siglip2": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
}

# Captions describe a scene; they don't start with "Find ..." or "Show me ...".
COMMAND = re.compile(r"^\s*(please\s+)?(find|show|locate|search for|look for)(\s+me)?\s+", re.I)
# "X after Y has left" asks for X, but naming Y pulls the match towards frames of Y, so the two
# parts are searched separately. The lookahead wants a verb: "a man running after a dog" is one part.
VERB = r"(?=.*\b(is|are|was|were|has|have|had|\w{3,}(?<!s)s|\w+ed)\b)"
LEADING_TIME = re.compile(r"^\s*(after|before|once|when)\b\s*([^,]*),\s*", re.I)
ACTION = r"\w+ing\b"
TRAILING_TIME = re.compile(r"[\s,]+(after|before|once|until)\s+((?:(?:the|a|an|all|both|every\w*|"
                           r"someone|somebody|anyone|anybody|people)\b" + VERB + r"|(?:it|he|she|they)\s+\w|"
                           + ACTION + ").*)$", re.I)
# "the bus turning left" -> "the bus". Used to complete "before it stops" and "before stopping".
SUBJECT = re.compile(r"(.+?)(?:,|\s+(?:" + ACTION + r"|is|are|was|were|in front|with|by|beside|behind|near|at|across)\b|$)",
                     re.I)
ORDER = {"after": "after", "once": "after", "before": "before", "until": "before", "when": None}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_query(text):
    """Return (moment being asked for, "after"/"before"/None, reference event or None)."""
    match = LEADING_TIME.search(text) or TRAILING_TIME.search(text)
    main = text[:match.start()] + text[match.end():] if match else text
    main = COMMAND.sub("", main).strip() or text
    order = ORDER[match[1].lower()] if match else None
    if not order:
        return main, None, None
    event = match[2].strip()
    pronoun = re.match(r"(it|he|she|they)\s+", event, re.I)
    if pronoun or re.match(ACTION, event, re.I):  # say who does it, so the event can be searched on its own
        event = f"{SUBJECT.match(main)[1]} {event[pronoun.end():] if pronoun else event}"
    return main, order, event


def _normalise(features):
    return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()


class ImageEncoder:
    def __init__(self, model_id, revision, device=None):
        self.device = device or pick_device()
        self.model = SiglipVisionModel.from_pretrained(model_id, revision=revision)
        self.model.eval().to(self.device)
        self.size = self.model.config.image_size

    def preprocess(self, frame):
        """Match SigLIP's own preprocessing: bicubic resize, then scale pixels to [-1, 1]."""
        image = Image.fromarray(frame).resize((self.size, self.size), Image.Resampling.BICUBIC)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1

    @torch.inference_mode()
    def encode(self, inputs):
        pixels = torch.from_numpy(np.stack(inputs)).to(self.device)
        return _normalise(self.model(pixel_values=pixels).pooler_output)


class TextEncoder:
    def __init__(self, model_id, revision, device=None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = SiglipTextModel.from_pretrained(model_id, revision=revision)
        self.model.eval().to(self.device)
        self.length = self.model.config.max_position_embeddings

    @torch.inference_mode()
    def encode(self, texts):
        # Both models were trained on lower-case text padded to a fixed length.
        tokens = self.tokenizer([t.lower() for t in texts], padding="max_length", truncation=True,
                                max_length=self.length, return_tensors="pt")
        return _normalise(self.model(input_ids=tokens["input_ids"].to(self.device)).pooler_output)
