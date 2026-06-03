from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


HAND_CLASS_ID = 32
HAND_LEFT_CLASS_ID = 33
HAND_RIGHT_CLASS_ID = 34


@dataclass(frozen=True)
class _Detection:
    class_id: int
    score: float
    box: np.ndarray


class DEIMv2HandDetector:
    def __init__(
        self,
        model_path: str | Path,
        backend: str = "auto",
        conf: float = 0.3,
        side_conf: float = 0.3,
        match_iou: float = 0.5,
        nms_iou: float = 0.6,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError("onnxruntime is required for DEIMv2 ONNX inference.") from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"DEIMv2 ONNX model not found: {self.model_path}")

        self.conf = conf
        self.side_conf = side_conf
        self.match_iou = match_iou
        self.nms_iou = nms_iou

        providers = self._build_providers(ort.get_available_providers(), backend)
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.providers = self.session.get_providers()

        image_input = self.session.get_inputs()[0]
        if len(image_input.shape) != 4:
            raise ValueError(f"Expected 4D image input, got shape: {image_input.shape}")
        self.input_name = image_input.name
        self.input_height = int(image_input.shape[2])
        self.input_width = int(image_input.shape[3])

    @staticmethod
    def _build_providers(available: Iterable[str], backend: str) -> list[str]:
        available = set(available)
        backend = backend.lower()
        ordered = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        requested = {
            "tensorrt": "TensorrtExecutionProvider",
            "cuda": "CUDAExecutionProvider",
            "cpu": "CPUExecutionProvider",
        }

        if backend == "auto":
            providers = [provider for provider in ordered if provider in available]
            if providers:
                return providers
            raise RuntimeError("No ONNXRuntime execution providers are available.")

        if backend not in requested:
            raise ValueError("backend must be one of: auto, tensorrt, cuda, cpu")

        provider = requested[backend]
        if provider not in available:
            raise RuntimeError(
                f"Requested ONNX backend '{backend}' is unavailable. "
                f"Available providers: {sorted(available)}"
            )

        if backend == "cpu":
            return [provider]

        providers = [provider]
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")
        return providers

    def detect(
        self,
        img_bgr: np.ndarray,
        conf: float | None = None,
        side_conf: float | None = None,
        match_iou: float | None = None,
        nms_iou: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        boxes, right, _ = self.detect_with_scores(img_bgr, conf, side_conf, match_iou, nms_iou)
        return boxes, right

    def detect_with_scores(
        self,
        img_bgr: np.ndarray,
        conf: float | None = None,
        side_conf: float | None = None,
        match_iou: float | None = None,
        nms_iou: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        conf = self.conf if conf is None else conf
        side_conf = self.side_conf if side_conf is None else side_conf
        match_iou = self.match_iou if match_iou is None else match_iou
        nms_iou = self.nms_iou if nms_iou is None else nms_iou
        output = self.session.run(None, {self.input_name: self._preprocess(img_bgr)})[0][0]
        detections = self._decode(output, img_bgr.shape[1], img_bgr.shape[0])
        hand_boxes = [
            det for det in detections
            if det.class_id == HAND_CLASS_ID and det.score >= conf
        ]
        side_boxes = [
            det for det in detections
            if det.class_id in (HAND_LEFT_CLASS_ID, HAND_RIGHT_CLASS_ID) and det.score >= side_conf
        ]

        matched: list[tuple[np.ndarray, int, float]] = []
        used_side_indices: set[int] = set()
        for hand in hand_boxes:
            best_index = -1
            best_iou = 0.0
            best_score = -1.0
            for side_index, side in enumerate(side_boxes):
                if side_index in used_side_indices:
                    continue
                iou = self._iou(hand.box, side.box)
                if iou > best_iou or (iou == best_iou and side.score > best_score):
                    best_index = side_index
                    best_iou = iou
                    best_score = side.score

            if best_index < 0 or best_iou < match_iou:
                continue

            side = side_boxes[best_index]
            used_side_indices.add(best_index)
            right = 0 if side.class_id == HAND_LEFT_CLASS_ID else 1
            matched.append((hand.box, right, hand.score))

        matched = self._nms(matched, nms_iou)
        if not matched:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )

        boxes = np.stack([item[0] for item in matched]).astype(np.float32)
        right = np.array([item[1] for item in matched], dtype=np.float32)
        scores = np.array([item[2] for item in matched], dtype=np.float32)
        return boxes, right, scores

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(img_bgr, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        tensor = (tensor - mean) / std
        return tensor[None]

    @staticmethod
    def _decode(output: np.ndarray, image_width: int, image_height: int) -> list[_Detection]:
        detections: list[_Detection] = []
        for row in output:
            class_id = int(row[0])
            score = float(row[5])
            box = row[1:5].astype(np.float32, copy=True)
            box[0::2] *= image_width
            box[1::2] *= image_height
            box[0::2] = np.clip(box[0::2], 0, image_width - 1)
            box[1::2] = np.clip(box[1::2], 0, image_height - 1)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            detections.append(_Detection(class_id=class_id, score=score, box=box))
        return detections

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        inter_x1 = max(float(box_a[0]), float(box_b[0]))
        inter_y1 = max(float(box_a[1]), float(box_b[1]))
        inter_x2 = min(float(box_a[2]), float(box_b[2]))
        inter_y2 = min(float(box_a[3]), float(box_b[3]))
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0.0:
            return 0.0
        area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
        area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
        return inter_area / (area_a + area_b - inter_area)

    @classmethod
    def _nms(cls, detections: list[tuple[np.ndarray, int, float]], iou_threshold: float) -> list[tuple[np.ndarray, int, float]]:
        remaining = sorted(detections, key=lambda item: item[2], reverse=True)
        selected: list[tuple[np.ndarray, int, float]] = []
        while remaining:
            current = remaining.pop(0)
            selected.append(current)
            remaining = [
                candidate for candidate in remaining
                if cls._iou(current[0], candidate[0]) < iou_threshold
            ]
        return selected
