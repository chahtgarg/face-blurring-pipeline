import unittest

import numpy as np

from face_detection import FaceDetection
from research.day14_coverage import AuditDetector, padded_box, raw_matches


class Day14CoverageTests(unittest.TestCase):
    def test_detector_downscales_and_restores_mask_to_source_coordinates(self):
        class Detector:
            def detect(self, image):
                if image.shape != (360, 640, 3):
                    raise AssertionError(image.shape)
                return (FaceDetection(20, 30, 12, 16, 0.91),)

        audit = AuditDetector(Detector(), 640, 0.25, {0: [[20, 30, 32, 46]]})
        self.assertEqual(audit.detect(np.zeros((720, 1280, 3), dtype=np.uint8)),
                         (FaceDetection(40, 60, 24, 32, 0.91),))
        self.assertEqual(audit.audit[0]["rectangles"], [(34, 52, 70, 100)])
        self.assertEqual(audit.audit[0]["raw_scores"], [0.91])

    def test_padding_is_clipped_on_all_sides(self):
        self.assertEqual(padded_box(FaceDetection(2, 2, 16, 16, 0.9), 0.25, 20, 20),
                         (0, 0, 20, 20))

    def test_raw_match_does_not_reuse_a_detection(self):
        scores = raw_matches((FaceDetection(20, 30, 12, 16, 0.95),),
                             [[20, 30, 32, 46], [21, 31, 33, 47]], 640, 360)
        self.assertEqual(scores, [0.95, None])
