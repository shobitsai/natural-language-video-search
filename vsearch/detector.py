"""Decide whether the objects named in a query are really visible in a frame, using OWLv2."""
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer, Owlv2ForObjectDetection

from .encoder import pick_device, split_query

MODEL_ID = "google/owlv2-base-patch16-ensemble"
REVISION = "cfd3195ba4ea9592eec887ded089f4c08eff231d"

ARTICLES = {"a", "an", "the", "some", "several", "two", "three", "his", "her", "their", "another"}
PEOPLE = {"someone", "somebody", "anyone", "people", "it", "them"}  # nothing specific to check
# Words that end one phrase and start the next.
BREAKS = set("""in on at of to from with without into onto across behind beside next near under over above below
    between through past by along against around toward towards down up out off away and or while as is are was were
    that who which being be after before during inside outside for wearing""".split())
# "-ing" words that belong to an object's name; the others are treated as actions.
NAMES_ING = {"parking", "waiting", "folding", "rolling", "seating", "dining", "swimming", "building", "ceiling",
             "clothing", "shopping", "washing", "vending", "living", "sleeping"}
COLOURS = "red orange yellow green blue purple pink brown black white grey".split()
# A phrase made only of these words names a place in the picture or a property, not an object.
NOT_OBJECTS = ARTICLES | set(COLOURS) | set("""foreground background front back side left right edge middle center
    centre corner row rows block group pair line scene view end part way area floor ground wall ceiling room air light
    dark bright entire whole small large big""".split())

# Both limits sit midway between the nearest right answer and the nearest impossible query in
# eval/stage3_calibration.json. See NOTES.md.
MIN_SCORE = 0.106  # OWLv2's own 0-1 score for the best match in the frame
COLOUR_MARGIN = 0.55  # how much better (in logits) another colour may fit before the phrase is rejected


def object_phrases(text):
    """Split a query into the object phrases it mentions: "a dog on a bench" -> ["a dog", "a bench"]."""
    phrases, current = [], []

    def flush():
        if any(word not in NOT_OBJECTS for word in current):
            phrases.append(" ".join(current))
        current.clear()

    words = re.findall(r"[a-z][a-z'-]*", split_query(text)[0].lower())
    for previous, word in zip([""] + words, words):
        action = word.endswith("ing") and word not in NAMES_ING and previous not in ARTICLES
        if word in BREAKS or word in PEOPLE or action:
            flush()
            continue
        if word in ARTICLES:
            flush()
        current.append(word)
    flush()
    return phrases


class Detector:
    version = REVISION[:8]

    def __init__(self, device=None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID, revision=REVISION).eval().to(self.device)

    @torch.inference_mode()
    def encode_texts(self, texts):
        tokens = self.tokenizer(texts, padding="max_length", truncation=True, max_length=16, return_tensors="pt")
        features = self.model.owlv2.text_model(**tokens.to(self.device)).pooler_output
        return torch.nn.functional.normalize(self.model.owlv2.text_projection(features), dim=-1)

    @torch.inference_mode()
    def encode_frame(self, frame):
        """Return the features, shift and scale of every image patch.

        OWLv2 expects a square picture padded with grey. The padded patches are left out here, which
        saves nearly half of the work for a widescreen frame.
        """
        config = self.model.config.vision_config
        side, patch = config.image_size, config.patch_size
        ratio = side / max(frame.shape[:2])
        height, width = (max(1, round(n * ratio)) for n in frame.shape[:2])
        rows, cols = -(-height // patch), -(-width // patch)
        pixels = np.full((rows * patch, cols * patch, 3), 0.5, dtype=np.float32)
        image = Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR)
        pixels[:height, :width] = np.asarray(image, dtype=np.float32) / 255
        pixels = (pixels - (0.48145466, 0.4578275, 0.40821073)) / (0.26862954, 0.26130258, 0.27577711)
        pixels = torch.from_numpy(pixels.astype(np.float32).transpose(2, 0, 1))[None].to(self.device)

        # Keep each remaining patch's original position in the square (position 0 is the class token).
        grid = torch.arange(rows)[:, None] * (side // patch) + torch.arange(cols) + 1
        vision = self.model.owlv2.vision_model
        vision.embeddings.position_ids = torch.cat([torch.zeros(1, dtype=torch.long), grid.flatten()])[None].to(self.device)
        # From here on this follows Owlv2ForObjectDetection.image_embedder and Owlv2ClassPredictionHead.
        hidden = vision.post_layernorm(vision(pixel_values=pixels).last_hidden_state)
        hidden = self.model.layer_norm(hidden[:, 1:] * hidden[:, :1])[0]
        head = self.model.class_head
        features = torch.nn.functional.normalize(head.dense0(hidden), dim=-1)
        return features, head.logit_shift(hidden), head.elu(head.logit_scale(hidden)) + 1

    @staticmethod
    def pack(encoded):
        """Turn the result of encode_frame into one small array (about 2 MB) that can be saved."""
        return torch.cat(encoded, dim=1).cpu().numpy().astype(np.float16)

    def unpack(self, packed):
        table = torch.from_numpy(packed.astype(np.float32)).to(self.device)
        return table[:, :-2], table[:, -2:-1], table[:, -1:]

    def inspect(self, encoded, phrase):
        """Return the phrase's best score (0-1) and how far it trails the best other colour (logits)."""
        features, shift, scale = encoded
        colour = next((word for word in phrase.split() if word in COLOURS), None)
        others = [re.sub(rf"\b{colour}\b", c, phrase) for c in COLOURS if c != colour] if colour else []
        texts = self.encode_texts([phrase] + others)
        logits = (features @ texts.T + shift) * scale  # one row per patch, one column per text
        best = logits[logits[:, 0].argmax()]
        behind = float(best[1:].max() - best[0]) if colour else 0.0
        return float(torch.sigmoid(best[0])), behind

    def find_missing(self, encoded, text):
        """Return the first object phrase in the query that the frame doesn't support, or None."""
        for phrase in object_phrases(text):
            score, behind = self.inspect(encoded, phrase)
            if score < MIN_SCORE or behind > COLOUR_MARGIN:
                return phrase
        return None
