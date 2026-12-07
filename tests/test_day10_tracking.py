"""Check bounded tracker behavior with timestamped boxes and encoded videos."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from face_blurring import GaussianFaceBlur
from face_detection import FaceDetection, FaceDetectionError
from research.day10_experiment import BoxReplay, process_clip, run_experiment, synthetic_dataset
from research.day10_tracker import SortFaceTracker, TrackerSettings, box_iou


def detection(x, y=40, score=0.95):
    return FaceDetection(x, y, 36, 34, score)


def frame_at(tracker, index, *boxes):
    return tracker.update(boxes, time=Fraction(index, 8), width=256, height=144)


class TrackingTests(unittest.TestCase):
    def test_iou_and_motion_prediction_with_fresh_detections(self):
        tracker = SortFaceTracker()
        a, b = detection(40), detection(42)
        self.assertEqual(box_iou(a, a), 1)
        self.assertEqual(box_iou(a, b), 34 / 38)
        self.assertEqual(box_iou(a, detection(100)), 0)
        first = frame_at(tracker, 0, a)[0]
        second = frame_at(tracker, 1, b)[0]
        predicted = frame_at(tracker, 2)[0]
        self.assertIs(second.box, b)
        self.assertEqual(first.track_id, second.track_id)
        self.assertEqual(second.track_id, predicted.track_id)
        self.assertEqual((predicted.origin, predicted.missed), ("predicted", 1))
        self.assertGreater(predicted.box.x, b.x)

    def test_single_or_weak_detection_cannot_seed_prediction(self):
        tracker = SortFaceTracker()
        self.assertEqual(frame_at(tracker, 0, detection(40))[0].origin, "detected")
        self.assertEqual(frame_at(tracker, 1), ())
        for i in (2, 3):
            self.assertEqual(frame_at(tracker, i, detection(40, score=0.76))[0].origin, "detected")
        self.assertEqual(frame_at(tracker, 4), ())

    def test_low_confidence_correction_revokes_confirmation(self):
        tracker = SortFaceTracker()
        frame_at(tracker, 0, detection(40))
        frame_at(tracker, 1, detection(40))
        low = detection(40, score=0.76)
        self.assertIs(frame_at(tracker, 2, low)[0].box, low)
        self.assertEqual(frame_at(tracker, 3), ())

    def test_missed_frame_cap_and_new_id(self):
        tracker = SortFaceTracker(TrackerSettings(max_missed=1, max_gap_seconds=1))
        first = frame_at(tracker, 0, detection(40))[0]
        frame_at(tracker, 1, detection(42))
        self.assertEqual(frame_at(tracker, 2)[0].missed, 1)
        self.assertEqual(frame_at(tracker, 3), ())
        self.assertNotEqual(frame_at(tracker, 4, detection(42))[0].track_id, first.track_id)

    def test_presentation_gap_drops_tracks_and_duplicate_time_fails(self):
        tracker = SortFaceTracker(TrackerSettings(max_missed=9))
        frame_at(tracker, 0, detection(40))
        frame_at(tracker, 1, detection(41))
        self.assertEqual(frame_at(tracker, 4), ())
        with self.assertRaisesRegex(ValueError, "increasing"):
            frame_at(tracker, 4)

    def test_edge_and_uncertainty_gates(self):
        for box, settings in (
            (detection(0), TrackerSettings()),
            (detection(40), TrackerSettings(max_edge_uncertainty=0.01)),
        ):
            with self.subTest(box=box, settings=settings):
                tracker = SortFaceTracker(settings)
                frame_at(tracker, 0, box)
                frame_at(tracker, 1, box)
                self.assertEqual(frame_at(tracker, 2), ())

    def test_encoded_motion_cut_crossing_and_expiration(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels, boxes = synthetic_dataset(root)
            replay = lambda name: BoxReplay(boxes[name])
            baseline = run_experiment(root, labels, replay, None, repeats=1)
            tracked = run_experiment(root, labels, replay, TrackerSettings(), repeats=1)

        self.assertEqual(baseline["counts"]["unmasked"], 9)
        self.assertEqual(tracked["counts"]["unmasked"], 5)
        self.assertEqual(tracked["counts"]["false_blurs"], 2)
        self.assertEqual(baseline["origins"]["detected"], tracked["origins"]["detected"])
        motion = tracked["audit"]["motion.mp4"]
        self.assertEqual([r["origin"] for r in motion[4]["regions"]], ["detected", "predicted"])
        self.assertEqual(motion[10]["regions"], [])
        self.assertEqual(motion[11]["regions"][0]["origin"], "detected")
        cut = tracked["audit"]["cut.mp4"][3]
        self.assertTrue(cut["heuristic_cut"])
        self.assertEqual(cut["regions"], [])
        crossing = tracked["audit"]["crossing.mp4"]
        previous_ids = {region["track_id"] for region in crossing[3]["regions"]}
        self.assertEqual(len(previous_ids), 2)
        self.assertEqual(len(crossing[4]["regions"]), 1)
        self.assertEqual(crossing[4]["regions"][0]["origin"], "detected")
        self.assertNotIn(crossing[4]["regions"][0]["track_id"], previous_ids)

    def test_detector_failure_aborts_output_even_with_confirmed_track(self):
        class FailingDetector:
            calls = 0

            def detect(self, _image):
                self.calls += 1
                if self.calls == 3:
                    raise FaceDetectionError("test failure")
                return (detection(40),)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            synthetic_dataset(root)
            output = root / "failed.mp4"
            detector = FailingDetector()
            with self.assertRaisesRegex(FaceDetectionError, "test failure"):
                process_clip(root / "motion.mp4", output, detector, GaussianFaceBlur(),
                             settings=TrackerSettings(), capture=True, latencies=[])
            self.assertEqual(detector.calls, 3)
            self.assertFalse(output.exists())
