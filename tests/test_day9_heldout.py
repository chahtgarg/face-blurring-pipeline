"""Check that held-out labels are bound to the decoded timeline."""

from fractions import Fraction
from types import SimpleNamespace
import unittest

from research.day9_heldout import aligned_annotations


class Day9LabelsTests(unittest.TestCase):
    def setUp(self):
        time_base = Fraction(1, 8000)
        self.info = SimpleNamespace(width=640, height=360, time_base=time_base)
        self.frames = [SimpleNamespace(pts=pts, duration=1000) for pts in (0, 1000)]
        self.clip = dict(
            fps=8, time_base="1/8000", width=640, height=360,
            frames=[{"pts": 0, "faces": {}},
                    {"pts": 1000, "faces": {"A": [1, 2, 11, 12]}}],
        )

    def reader(self):
        class Reader:
            def __iter__(reader):
                return iter(self.frames)

        reader = Reader()
        reader.info = self.info
        return reader

    def test_extracts_frames_in_timestamp_order(self):
        self.assertEqual(aligned_annotations(self.reader(), self.clip),
                         [{}, {"A": [1, 2, 11, 12]}])

    def test_rejects_shifted_timestamps(self):
        self.clip["frames"][1]["pts"] = 2000
        with self.assertRaisesRegex(ValueError, "timestamp"):
            aligned_annotations(self.reader(), self.clip)

    def test_rejects_missing_label_frame(self):
        self.clip["frames"].pop()
        with self.assertRaises(ValueError):
            aligned_annotations(self.reader(), self.clip)
