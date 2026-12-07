"""Experimental CPU detector adapters for the Day 8 comparison."""

import sys

import cv2
import numpy as np

from face_detection import FaceDetection, YuNetDetector


def detections_from_xyxy(boxes, scores, width, height, *, nms=None):
    """Map continuous corner boxes to the shared contract, keeping clipped faces."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    scores = np.asarray(scores).reshape(-1)
    sizes = boxes[:, 2:] - boxes[:, :2]
    valid = ((sizes > 0).all(axis=1) & (boxes[:, :2] < (width, height)).all(axis=1)
             & (boxes[:, 2:] > 0).all(axis=1))
    xywh = np.column_stack((boxes[:, :2], sizes))[valid]
    scores = scores[valid]
    if nms is not None and len(scores):
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.0, nms)
        indices = np.asarray(keep, dtype=int).reshape(-1)
        xywh, scores = xywh[indices], scores[indices]
    return tuple(FaceDetection(*map(float, box), float(score)) for box, score in zip(xywh, scores))


class HaarDetector:
    def __init__(self, model, neighbors):
        self.classifier = cv2.CascadeClassifier(str(model))
        if self.classifier.empty():
            raise ValueError(f"Could not load Haar cascade {model}.")
        self.neighbors = neighbors

    def detect(self, image):
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        boxes, _, weights = self.classifier.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=self.neighbors, minSize=(24, 24),
            outputRejectLevels=True,
        )
        # A monotonic transform preserves the ranking without treating it as probability.
        scores = 0.5 + np.arctan(weights) / np.pi
        return tuple(FaceDetection(*map(float, box), float(score))
                     for box, score in zip(boxes, scores, strict=True))


def scrfd_boxes(outputs, size=640):
    """Decode the three SCRFD-500MF feature levels into padded-input XYXY boxes."""
    if len(outputs) != 9:
        raise ValueError(f"Expected nine SCRFD outputs, got {len(outputs)}.")
    boxes, scores = [], []
    for index, stride in enumerate((8, 16, 32)):
        grid = size // stride
        y, x = np.indices((grid, grid))
        centers = np.repeat(np.column_stack((x.ravel(), y.ravel())), 2, axis=0) * stride
        offsets = outputs[index + 3].reshape(-1, 4) * stride
        boxes.append(np.column_stack((centers - offsets[:, :2], centers + offsets[:, 2:])))
        scores.append(outputs[index].reshape(-1))
    return np.concatenate(boxes), np.concatenate(scores)


class ScrfdDetector:
    def __init__(self, model, confidence):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.confidence = confidence

    def detect(self, image):
        height, width = image.shape[:2]
        scale = min(640 / width, 640 / height)
        iw, ih = round(width * scale), round(height * scale)
        padded = np.zeros((640, 640, 3), dtype=np.uint8)
        padded[:ih, :iw] = cv2.resize(image, (iw, ih))
        blob = cv2.dnn.blobFromImage(padded, 1 / 128.0, (640, 640), (127.5,) * 3, swapRB=True)
        boxes, scores = scrfd_boxes(self.session.run(None, {self.input_name: blob}))
        eligible = scores >= self.confidence
        return detections_from_xyxy(boxes[eligible] / scale, scores[eligible], width, height, nms=0.40)


def retina_boxes(locations, priors, width, height):
    centers = priors[:, :2] + locations[:, :2] * 0.1 * priors[:, 2:]
    half_sizes = priors[:, 2:] * np.exp(locations[:, 2:] * 0.2) / 2
    return np.column_stack((centers - half_sizes, centers + half_sizes)) * (width, height, width, height)


class RetinaFaceDetector:
    def __init__(self, model, source, confidence):
        import torch

        sys.path.insert(0, str(source))
        try:
            from data.config import cfg_mnet
            from layers.functions.prior_box import PriorBox
            from models.retinaface import RetinaFace
        finally:
            sys.path.pop(0)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.torch = torch
        self.config = dict(cfg_mnet, pretrain=False)
        self.model = RetinaFace(cfg=self.config, phase="test")
        weights = torch.load(model, map_location="cpu", weights_only=True)
        weights = weights.get("state_dict", weights)
        self.model.load_state_dict({k.removeprefix("module."): v for k, v in weights.items()})
        self.model.eval()
        self.prior_type = PriorBox
        self.priors = {}
        self.confidence = confidence

    def detect(self, image):
        height, width = image.shape[:2]
        shape = (height, width)
        if shape not in self.priors:
            self.priors[shape] = self.prior_type(self.config, image_size=shape).forward().numpy()
        pixel_values = image.astype(np.float32) - np.array((104, 117, 123), dtype=np.float32)
        with self.torch.inference_mode():
            locations, probabilities, _ = self.model(
                self.torch.from_numpy(pixel_values.transpose(2, 0, 1)[None])
            )
        scores = probabilities[0, :, 1].numpy()
        eligible = scores >= self.confidence
        boxes = retina_boxes(locations[0].numpy()[eligible], self.priors[shape][eligible], width, height)
        return detections_from_xyxy(boxes, scores[eligible], width, height, nms=0.40)


class BlazeFaceDetector:
    def __init__(self, model, confidence):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.task = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=str(model), delegate=python.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=confidence,
            min_suppression_threshold=0.30,
        ))

    def detect(self, image):
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.task.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        boxes, scores = [], []
        for detection in result.detections:
            box = detection.bounding_box
            boxes.append((box.origin_x, box.origin_y, box.origin_x + box.width, box.origin_y + box.height))
            scores.append(detection.categories[0].score)
        return detections_from_xyxy(boxes, scores, width, height)

    def close(self):
        self.task.close()


def make_detector(name, model, threshold, source):
    if name == "yunet":
        return YuNetDetector(model, confidence=threshold)
    if name == "haar":
        return HaarDetector(model, int(threshold))
    if name == "scrfd":
        return ScrfdDetector(model, threshold)
    if name == "retinaface":
        return RetinaFaceDetector(model, source, threshold)
    return BlazeFaceDetector(model, threshold)
