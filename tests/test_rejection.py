"""Tests for rejecting queries that have no match (Stage 3)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsearch.detector import Detector, object_phrases  # noqa: E402
from vsearch.video import read_frame  # noqa: E402

VIDEO = ROOT / "videos" / "V2.mp4"


class ObjectPhrases(unittest.TestCase):
    def test_splits_objects_from_actions_and_places(self):
        self.assertEqual(object_phrases("Show a dog running under the parking sign."), ["a dog", "the parking sign"])
        # "the foreground" and "a pink" name no object, so they must not cause a rejection.
        self.assertEqual(object_phrases("Find a white bus in the foreground."), ["a white bus"])
        self.assertEqual(object_phrases("Find a pink or red bench."), ["red bench"])
        self.assertEqual(object_phrases("Someone waving"), [])


@unittest.skipUnless(VIDEO.exists(), "footage not available")
class WhiteBusFrame(unittest.TestCase):
    """The bus in V2 is white. Before Stage 3, a query for a yellow one (Q16) was answered with it."""

    def test_accepts_the_right_colour_and_rejects_the_wrong_one(self):
        detector = Detector()
        encoded = detector.encode_frame(read_frame(VIDEO, 18.5))
        self.assertIsNone(detector.find_missing(encoded, "Show a large white bus in the foreground."))
        self.assertIsNotNone(detector.find_missing(encoded, "Find a bright yellow school bus."))
        self.assertEqual(detector.find_missing(encoded, "Show a dog beside a white bus."), "a dog")


if __name__ == "__main__":
    unittest.main()
