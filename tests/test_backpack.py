"""Regression test for a Stage 2 failure: "camouflage-pattern backpack" (Q06) returned a bus.

Needs the supplied V1 and V2 footage in videos/, which is not in the repository, and the model
download. It is skipped if the footage is missing.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vsearch.encoder import MODELS, ImageEncoder, TextEncoder, split_query  # noqa: E402
from vsearch.video import read_frame  # noqa: E402

VIDEOS = ROOT / "videos"
QUERY = "Find a camouflage-pattern backpack resting on a black bench."
MODEL = "siglip2"


@unittest.skipUnless((VIDEOS / "V1.mp4").exists() and (VIDEOS / "V2.mp4").exists(), "footage not available")
class SmallBackpack(unittest.TestCase):
    def test_backpack_beats_bus(self):
        encoder = ImageEncoder(*MODELS[MODEL])
        frames = [read_frame(VIDEOS / "V1.mp4", 8.0), read_frame(VIDEOS / "V2.mp4", 18.5)]
        images = encoder.encode([encoder.preprocess(frame) for frame in frames])
        backpack, bus = images @ TextEncoder(*MODELS[MODEL]).encode([split_query(QUERY)[0]])[0]
        self.assertGreater(backpack, bus)


if __name__ == "__main__":
    unittest.main()
