"""Experimental, bounded SORT-style face tracking in source pixel coordinates."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import cv2
import numpy as np

from face_detection import FaceDetection


@dataclass(frozen=True)
class TrackerSettings:
    max_missed: int = 2
    max_gap_seconds: float = 0.25
    min_iou: float = 0.25
    min_hits: int = 2
    min_seed_score: float = 0.80
    ambiguity_margin: float = 0.05
    max_edge_uncertainty: float = 0.30

    def __post_init__(self):
        if (
            not isinstance(self.max_missed, int) or self.max_missed < 0
            or not isinstance(self.min_hits, int) or self.min_hits < 2
            or not isfinite(self.max_gap_seconds) or self.max_gap_seconds <= 0
            or not 0 < self.min_iou <= 1
            or not 0 <= self.min_seed_score <= 1
            or not 0 <= self.ambiguity_margin <= 1
            or not 0 < self.max_edge_uncertainty <= 1
        ):
            raise ValueError("Invalid tracker settings.")


@dataclass(frozen=True)
class MaskRegion:
    box: FaceDetection
    origin: Literal["detected", "predicted"]
    track_id: int | None
    missed: int = 0


def box_iou(a, b):
    width = max(0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    height = max(0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    overlap = width * height
    return overlap / (a.width * a.height + b.width * b.height - overlap)


def measurement(box):
    return np.array([[box.x + box.width / 2], [box.y + box.height / 2],
                     [box.width], [box.height]], dtype=np.float64)


class Track:
    def __init__(self, track_id, box, time, settings):
        self.id = track_id
        self.last_box = box
        self.last_time = time
        self.missed = 0
        self.hits = int(box.confidence >= settings.min_seed_score)
        self.confirmed = False
        self.filter = cv2.KalmanFilter(6, 4, 0, cv2.CV_64F)
        self.filter.measurementMatrix = np.eye(4, 6)
        self.filter.measurementNoiseCov = np.eye(4) * 4.0
        self.filter.errorCovPost = np.diag([4.0] * 4 + [3600.0] * 2)
        self.filter.statePost = np.vstack((measurement(box), np.zeros((2, 1))))

    def predict(self, elapsed):
        transition = np.eye(6)
        transition[0, 4] = transition[1, 5] = elapsed
        self.filter.transitionMatrix = transition
        self.filter.processNoiseCov = np.diag([16.0, 16.0, 4.0, 4.0, 400.0, 400.0]) * elapsed
        x, y, width, height, _, _ = self.filter.predict().ravel()
        if not np.isfinite([x, y, width, height]).all() or min(width, height) <= 0:
            return None
        return FaceDetection(x - width / 2, y - height / 2, width, height, self.last_box.confidence)

    def correct(self, box, time, settings):
        self.filter.correct(measurement(box))
        if box.confidence < settings.min_seed_score:
            self.hits = 0
            self.confirmed = False
        else:
            if not self.missed:
                self.hits += 1
            else:
                self.hits = 1
            self.confirmed = self.confirmed or self.hits >= settings.min_hits
        self.last_box = box
        self.last_time = time
        self.missed = 0

    def prediction_is_local(self, box, width, height, settings):
        # Edge variance for cx ± w/2 and cy ± h/2, including covariance.
        cov = self.filter.errorCovPre
        edge_variance = max(
            cov[0, 0] + cov[2, 2] / 4 + abs(cov[0, 2]),
            cov[1, 1] + cov[3, 3] / 4 + abs(cov[1, 3]),
        )
        sigma_limit = settings.max_edge_uncertainty * min(box.width, box.height)
        return (
            0 < box.x and 0 < box.y and box.x + box.width < width and box.y + box.height < height
            and isfinite(edge_variance) and 0 <= edge_variance <= sigma_limit**2
            and box_iou(box, self.last_box) >= settings.min_iou
        )


def associate(overlaps, settings):
    """Resolve eligible edges greedily and discard near-tied rows or columns."""
    candidates = {tuple(pair) for pair in np.argwhere(overlaps >= settings.min_iou)}
    ambiguous_tracks, ambiguous_detections = set(), set()
    for axis, ambiguous in ((0, ambiguous_tracks), (1, ambiguous_detections)):
        groups = overlaps if axis == 0 else overlaps.T
        for i, group in enumerate(groups):
            eligible = sorted(group[group >= settings.min_iou], reverse=True)
            if len(eligible) >= 2 and eligible[0] - eligible[1] <= settings.ambiguity_margin:
                ambiguous.add(i)
    matches, used_detections = {}, set()
    for i, j in sorted(candidates, key=lambda pair: (-overlaps[pair], *pair)):
        if i not in matches and j not in used_detections and i not in ambiguous_tracks and j not in ambiguous_detections:
            matches[i] = j
            used_detections.add(j)
    return matches, {i for i, _ in candidates}


class SortFaceTracker:
    """Run once per video with increasing source presentation timestamps."""

    def __init__(self, settings=TrackerSettings()):
        self.settings = settings
        self._tracks = []
        self._next_id = 1
        self._time = None

    def update(self, detections, *, time, width, height, scene_cut=False):
        elapsed = 0 if self._time is None else time - self._time
        if not isfinite(time) or (self._time is not None and elapsed <= 0):
            raise ValueError("Tracker timestamps must be finite and strictly increasing.")
        self._time = time
        settings = self.settings
        if scene_cut or elapsed > settings.max_gap_seconds:
            self._tracks.clear()
        # A current detection may be used for association after exactly max_missed
        # absent frames. The time cap also forbids reacquiring stale IDs.
        self._tracks = [
            t for t in self._tracks if time - t.last_time <= settings.max_gap_seconds
        ]
        boxes = [track.predict(float(elapsed)) for track in self._tracks]
        overlaps = np.zeros((len(boxes), len(detections)))
        for i, box in enumerate(boxes):
            if box is not None:
                for j, detection in enumerate(detections):
                    overlaps[i, j] = box_iou(box, detection)
        matches, competing_tracks = associate(overlaps, settings)
        measured, hypotheses, active = {}, [], []
        for i, track in enumerate(self._tracks):
            if i in matches:
                j = matches[i]
                track.correct(detections[j], time, settings)
                measured[j] = track
            else:
                track.missed += 1
                box = boxes[i]
                if track.missed > settings.max_missed or box is None or i in competing_tracks:
                    continue
                if track.confirmed and track.prediction_is_local(box, width, height, settings):
                    hypotheses.append(MaskRegion(box, "predicted", track.id, track.missed))
                else:
                    # Require fresh confirmation after a rejected prediction.
                    continue
            active.append(track)
        regions = []
        for j, detection in enumerate(detections):
            track = measured.get(j)
            if track is None:
                track = Track(self._next_id, detection, time, settings)
                self._next_id += 1
                active.append(track)
            regions.append(MaskRegion(detection, "detected", track.id))
        self._tracks = active
        # Suppress a motion-only box when its location competes with another mask.
        for hypothesis in hypotheses:
            competing = any(box_iou(hypothesis.box, region.box) >= settings.min_iou
                            for region in regions if region.origin == "detected")
            competing |= any(other is not hypothesis and box_iou(hypothesis.box, other.box) >= settings.min_iou
                             for other in hypotheses)
            if competing:
                self._tracks = [t for t in self._tracks if t.id != hypothesis.track_id]
            else:
                regions.append(hypothesis)
        return tuple(regions)
