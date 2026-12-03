from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any
import numpy as np
from numpy.typing import NDArray


TARGET_LABEL = None


@dataclass(slots=True, frozen=True)
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    label: str

    @property
    def center(self):
        return (
            (self.x1 + self.x2) * 0.5,
            (self.y1 + self.y2) * 0.5,
        )


class DetectorAdapter:
    def __init__(
        self,
        model_path: str,
        confidence: float,
        *,
        target_label: str | None = TARGET_LABEL,
        device: str | None = None,
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.target_label = target_label
        self.device = device

        self._model: Any | None = None

    def detect(self, frame: NDArray[np.uint8]) -> Detection | None:
        model = self._get_model()

        result = model.predict(frame, imgsz=640, conf=self.confidence, verbose=False)[0]

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return None

        names = result.names

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy()

        h, w = frame.shape[:2]

        best = None

        for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, clss):
            label = self._resolve_label(names, int(cls_id))

            if self.target_label and label != self.target_label:
                continue

            det = Detection(
                x1=self._clip(int(x1), 0, w - 1),
                y1=self._clip(int(y1), 0, h - 1),
                x2=self._clip(int(x2), 0, w - 1),
                y2=self._clip(int(y2), 0, h - 1),
                confidence=float(conf),
                label=label,
            )

            if best is None or det.confidence > best.confidence:
                best = det

        return best

    def _get_model(self):
        if self._model is not None:
            return self._model

        from ultralytics import YOLO
        import torch

        model = YOLO(self.model_path)
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        self._model = model
        return model

    @staticmethod
    def _resolve_label(names, cls_id: int):
        if isinstance(names, dict):
            return str(names.get(cls_id, cls_id))
        if isinstance(names, (list, tuple)):
            return str(names[cls_id])
        return str(cls_id)

    @staticmethod
    def _clip(v: int, lo: int, hi: int):
        return max(lo, min(v, hi))


class ColorDetector:
    """
    Stand-in for the YOLO detector in simulation (model name "color"): the
    largest small blob that is dark or saturated blue on the uniform water of
    the Gazebo world, i.e. the BlueBoat seen from above (black frame, motors
    and hatches, blue hull tips). Same Detection output as DetectorAdapter, so
    the tracking loop does not change; confidence is the blob's fill ratio.
    """

    DARK_V = 55            # the boat's top is black; the water is V ~115, the pad V ~170
    BLUE = ((100, 180, 15), (140, 255, 255))   # OpenCV HSV: hull tips
    MIN_AREA = 40          # px^2: ~1 m boat seen from 25 m with the A8 lens
    MAX_AREA = 40000
    ASPECT = (0.4, 2.5)    # w/h: the boat is ~1.3:1 from above; rejects the pad's shadowed face

    def __init__(self, confidence: float):
        self.confidence = confidence

    def detect(self, frame: NDArray[np.uint8]) -> Detection | None:
        import cv2

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 0), (180, 255, self.DARK_V)) | cv2.inRange(hsv, self.BLUE[0], self.BLUE[1])
        # a large closing merges the boat's parts (frame, motors, hull tips) into
        # one blob, so its centre does not jump between them frame to frame
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if not self.MIN_AREA <= area <= self.MAX_AREA or not self.ASPECT[0] <= w / h <= self.ASPECT[1]:
                continue
            conf = float(area) / float(w * h)
            if conf < self.confidence:
                continue
            det = Detection(x1=int(x), y1=int(y), x2=int(x + w), y2=int(y + h), confidence=conf, label="boat")
            if best is None or area > best[0]:
                best = (area, det)
        return best[1] if best else None


class DetectionService:
    def __init__(self):
        self._detector = None
        self._config = None

    def detect(self, model_path, frame, confidence, target_label=None, device=None):
        config = (model_path, confidence, target_label, device)

        if self._detector is None or self._config != config:
            if os.path.basename(model_path) == "color":
                self._detector = ColorDetector(confidence)
            else:
                self._detector = DetectorAdapter(
                    model_path,
                    confidence,
                    target_label=target_label,
                    device=device,
                )
            self._config = config

        return self._detector.detect(frame)