"""Fast checks that need no model download:  python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import split_query  # noqa: E402
from vsearch.index import rank  # noqa: E402
from vsearch.video import list_videos, read_frame, sample_frames  # noqa: E402


class QuerySplitting(unittest.TestCase):
    def test_cases(self):
        cases = {
            "Find the red car.": ("the red car.", None, None),
            "Show me a dog": ("a dog", None, None),
            "Show a man walking after the bus has left.": ("a man walking", "after", "the bus has left."),
            "After the bus leaves, show a cyclist": ("a cyclist", "after", "the bus leaves"),
            "Show the road before the bus arrives": ("the road", "before", "the bus arrives"),
            "a man running after a bus": ("a man running after a bus", None, None),
            "Find ": ("Find ", None, None),
        }
        for text, expected in cases.items():
            self.assertEqual(split_query(text), expected)


class Ranking(unittest.TestCase):
    def test_time_order_and_crops(self):
        """Frames at 0-4 s; x matches frames 1 and 3, y matches frame 2."""
        x, y, other = np.eye(3, dtype=np.float32)

        class Encoder:
            def encode(self, texts):
                return np.stack([y if "bus" in text else x for text in texts])

        vectors = np.stack([other, x, y, 0.9 * x])
        frames = [["V", float(i)] for i in range(5)]
        meta = {"frames": frames, "views": np.array([[0], [1], [2], [3], [0]])}
        self.assertEqual(rank(vectors, meta, Encoder(), "a man")[0][0], 1)
        self.assertEqual(rank(vectors, meta, Encoder(), "a man after the bus has left")[0][0], 3)
        self.assertEqual(rank(vectors, meta, Encoder(), "a man before the bus arrives")[0][0], 1)
        # The same matches are found when they only appear in a crop.
        meta["views"] = np.array([[0, 0, 0], [0, 0, 1], [0, 2, 0], [0, 3, 0], [0, 0, 0]])
        self.assertEqual(rank(vectors, meta, Encoder(), "a man after the bus has left")[0][0], 3)


class Sampling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "my clip.mp4"
        writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
        for i in range(75):  # 3 seconds, getting brighter
            writer.write(np.full((48, 64, 3), i * 3, np.uint8))
        writer.release()

    def tearDown(self):
        self.tmp.cleanup()

    def test_times_are_even_and_match_pixels(self):
        frames = list(sample_frames(self.path, 2))
        self.assertEqual(len(frames), 6)
        for i, (time_s, frame) in enumerate(frames):
            self.assertLess(abs(time_s - i / 2), 0.041)
            self.assertLess(abs(frame.mean() - round(time_s * 25) * 3), 6)

    def test_read_frame_returns_the_same_frame(self):
        time_s, frame = list(sample_frames(self.path, 2))[3]
        self.assertTrue(np.array_equal(frame, read_frame(self.path, round(time_s, 3))))

    def test_video_id_is_file_stem(self):
        self.assertEqual(list(list_videos(self.tmp.name)), ["my clip"])

    def test_unreadable_video_raises(self):
        bad = Path(self.tmp.name) / "bad.mp4"
        bad.write_bytes(b"not a video")
        with self.assertRaises(ValueError):
            list(sample_frames(bad, 2))


if __name__ == "__main__":
    unittest.main()
