"""Tests for time-order wording and for reusing saved frame checks (Stage 4)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch import index  # noqa: E402
from vsearch.detector import Detector  # noqa: E402
from vsearch.encoder import split_query  # noqa: E402


class OrderWording(unittest.TestCase):
    def test_pronouns_and_ing_words(self):
        cases = {
            "Show the bus turning left, before it stops at the gate.":
                ("the bus turning left", "before", "the bus stops at the gate."),
            "Find the woman beside the door before they walk away":
                ("the woman beside the door", "before", "the woman walk away"),
            "Show the chef stirring a pot after chopping onions":
                ("the chef stirring a pot", "after", "the chef chopping onions"),
            "Show a man waving after someone in red has arrived":
                ("a man waving", "after", "someone in red has arrived"),
            # These name a thing or a time of day, not an event.
            "a man running after a dog": ("a man running after a dog", None, None),
            "a street after sunset": ("a street after sunset", None, None),
            "a sign before the bridge": ("a sign before the bridge", None, None),
        }
        for text, expected in cases.items():
            self.assertEqual(split_query(text), expected)


class FakeDetector:
    """Stands in for OWLv2. "Encodes" a frame as its mean brightness and counts how often it is asked."""
    version = "test"
    pack, unpack = staticmethod(Detector.pack), Detector.unpack
    device = "cpu"

    def __init__(self):
        self.encoded = 0

    def encode_frame(self, frame):
        self.encoded += 1
        level = torch.full((3, 1), float(frame.mean()))
        return level, level + 1, level + 2

    def find_missing(self, encoded, text):
        return "a dog" if encoded[0][0, 0] < 5 else None


class SavedChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "checked"
        self.queries = [{"id": "A", "text": "a dog"}, {"id": "B", "text": "a cat"}]
        self.answers = [{"id": "A", "status": "FOUND", "video_id": "V", "time_s": 1.0},
                        {"id": "B", "status": "FOUND", "video_id": "V", "time_s": 9.0}]
        reader = mock.patch.object(index, "read_frame", lambda path, time_s: np.full((2, 2, 3), time_s))
        reader.start()
        self.addCleanup(reader.stop)

    def check(self, folder):
        detector = FakeDetector()
        result = index.reject_missing(self.queries, self.answers, {"video_files": {"V": "x"}}, folder, detector)
        return result, detector.encoded

    def test_reuse_gives_the_same_answers(self):
        fresh, encoded = self.check(None)
        self.assertEqual(encoded, 2)
        self.assertEqual([a["status"] for a in fresh], ["NOT_FOUND", "FOUND"])
        self.assertEqual(self.check(self.folder), (fresh, 2))  # first search saves
        self.assertEqual(self.check(self.folder), (fresh, 0))  # second search reuses

    def test_damaged_file_is_made_again(self):
        fresh, _ = self.check(self.folder)
        next(self.folder.glob("*.npy")).write_bytes(b"broken")
        self.assertEqual(self.check(self.folder), (fresh, 1))
        self.assertEqual(self.check(self.folder), (fresh, 0))


if __name__ == "__main__":
    unittest.main()
