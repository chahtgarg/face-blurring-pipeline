"""Checks for the experimental detector geometry and comparison aggregation."""

import unittest

import numpy as np

from research.day8_compare import aggregate
from research.day8_detectors import detections_from_xyxy, retina_boxes, scrfd_boxes


class Day8Tests(unittest.TestCase):
    def test_nms_keeps_the_stronger_overlap_and_the_partly_visible_box(self):
        detections = detections_from_xyxy(
            [(-5, 1, 8, 13), (-4, 2, 8, 13), (41, 41, 55, 55), (15, 15, 17, 19)],
            [0.9, 0.7, 0.8, 0.6], 40, 40, nms=0.40,
        )
        self.assertEqual([(box.x, box.width, box.confidence) for box in detections],
                         [(-5, 13, 0.9), (15, 2, 0.6)])
        self.assertEqual(detections_from_xyxy([], [], 40, 40), ())

    def test_scrfd_distances_use_stride_and_repeat_two_anchors_per_location(self):
        counts = (32, 8, 2)
        scores = [np.arange(n).reshape(-1, 1) / n for n in counts]
        distances = [np.ones((n, 4)) for n in counts]
        boxes, decoded_scores = scrfd_boxes(scores + distances + [None] * 3, size=32)
        np.testing.assert_array_equal(boxes[[0, 1, 2, 32, 40]],
                                      [[-8, -8, 8, 8], [-8, -8, 8, 8], [0, -8, 16, 8],
                                       [-16, -16, 16, 16], [-32, -32, 32, 32]])
        np.testing.assert_array_equal(decoded_scores[32:40], scores[1].reshape(-1))

    def test_retinaface_zero_regression_reproduces_the_prior_box(self):
        np.testing.assert_allclose(
            retina_boxes(np.zeros((1, 4)), np.array([[0.5, 0.5, 0.4, 0.2]]), 200, 100),
            [[60, 40, 140, 60]],
        )

    def test_aggregation_sums_instances_and_uses_the_maximum_gap(self):
        first = dict(frames=2, face_instances=2, detections=0, misses=2, undercovered=2,
                     unmasked=2, false_blurs=0, longest_exposure_seconds=0.25)
        second = dict(frames=4, face_instances=3, detections=2, misses=1, undercovered=1,
                      unmasked=0, false_blurs=1, longest_exposure_seconds=0.125)
        self.assertEqual(aggregate({"a": first, "b": second}),
                         dict(frames=6, face_instances=5, detections=2, misses=3,
                              undercovered=3, unmasked=2, false_blurs=1, longest_exposure_seconds=0.25))
