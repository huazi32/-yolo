# detector.py
import os
from typing import Any, Dict, List, Optional

import numpy as np


class DetectionPostProcessor:
    """Apply plate-specific priors and temporal smoothing to detections."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        config = config or {}
        self.min_aspect_ratio = float(config.get("min_aspect_ratio", 1.8))
        self.max_aspect_ratio = float(config.get("max_aspect_ratio", 6.5))
        self.min_area = float(config.get("min_area", 180.0))
        self.max_area_ratio = float(config.get("max_area_ratio", 0.2))
        self.enable_smoothing = bool(config.get("temporal_smoothing", True))
        self.smoothing_alpha = float(config.get("smoothing_alpha", 0.65))
        self.max_center_shift_ratio = float(config.get("max_center_shift_ratio", 1.5))
        self.prev_detections: List[List[float]] = []

    def reset(self):
        self.prev_detections = []

    def _filter_by_geometry(self, detections: List[List[float]], frame_shape) -> List[List[float]]:
        if not detections:
            return []

        frame_h, frame_w = frame_shape[:2]
        frame_area = float(frame_h * frame_w)
        filtered = []

        for det in detections:
            x1, y1, x2, y2, conf = det
            width = max(float(x2 - x1), 1.0)
            height = max(float(y2 - y1), 1.0)
            area = width * height
            aspect_ratio = width / height

            if area < self.min_area:
                continue
            if area > frame_area * self.max_area_ratio:
                continue
            if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
                continue

            filtered.append([int(x1), int(y1), int(x2), int(y2), float(conf)])

        return filtered

    def _center(self, det: List[float]):
        x1, y1, x2, y2 = det[:4]
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    def _size(self, det: List[float]):
        x1, y1, x2, y2 = det[:4]
        return max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)

    def _smooth(self, detections: List[List[float]]) -> List[List[float]]:
        if not self.enable_smoothing or not detections or not self.prev_detections:
            self.prev_detections = [det[:] for det in detections]
            return detections

        smoothed: List[List[float]] = []
        prev_pool = self.prev_detections[:]

        for det in detections:
            cx, cy = self._center(det)
            w, h = self._size(det)
            best_idx = -1
            best_dist = None

            for idx, prev in enumerate(prev_pool):
                pcx, pcy = self._center(prev)
                pw, ph = self._size(prev)
                norm = max((w + pw) * 0.5, (h + ph) * 0.5, 1.0)
                dist = (((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5) / norm
                if dist <= self.max_center_shift_ratio and (best_dist is None or dist < best_dist):
                    best_idx = idx
                    best_dist = dist

            if best_idx >= 0:
                prev = prev_pool.pop(best_idx)
                alpha = self.smoothing_alpha
                smoothed.append([
                    int(round(alpha * det[0] + (1 - alpha) * prev[0])),
                    int(round(alpha * det[1] + (1 - alpha) * prev[1])),
                    int(round(alpha * det[2] + (1 - alpha) * prev[2])),
                    int(round(alpha * det[3] + (1 - alpha) * prev[3])),
                    max(float(det[4]), float(prev[4])),
                ])
            else:
                smoothed.append(det)

        self.prev_detections = [det[:] for det in smoothed]
        return smoothed

    def process(self, detections: List[List[float]], frame_shape) -> List[List[float]]:
        filtered = self._filter_by_geometry(detections, frame_shape)
        return self._smooth(filtered)


class ModernYOLOBackend:
    """Load modern YOLO .pt models through ultralytics when available."""

    def __init__(self, config: Dict[str, Any]):
        self.model_path = config["model_path"]
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        self.iou_threshold = float(config.get("iou_threshold", 0.45))
        self.input_size = self._normalize_input_size(config.get("input_size", [640, 640]))
        self.device = config.get("device", "cpu")
        self.class_ids = config.get("class_ids")
        self.max_det = int(config.get("max_det", 100))
        self.backend_name = "ultralytics"

        try:
            from ultralytics import YOLO as UltralyticsYOLO
        except ImportError as exc:
            raise ImportError(
                "Modern YOLO backend requires the 'ultralytics' package. "
                "Install it to use .pt license plate models."
            ) from exc

        self.model = UltralyticsYOLO(self.model_path)

    def _normalize_input_size(self, input_size) -> int:
        if isinstance(input_size, (list, tuple)) and len(input_size) >= 2:
            return int(max(input_size[0], input_size[1]))
        return int(input_size)

    def detect(self, frame: np.ndarray) -> List[List[float]]:
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            device=self.device,
            verbose=False,
            classes=self.class_ids,
            max_det=self.max_det,
        )

        detections: List[List[float]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        for box, conf in zip(xyxy, confs):
            x1, y1, x2, y2 = box.tolist()
            detections.append([int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(conf)])
        return detections


class MtcnnPlateBackend:
    """Use the repository's built-in MTCNN plate detector as a local fallback."""

    def __init__(self, config: Dict[str, Any]):
        import torch
        from Licensee.MTCNN.MTCNN import detect_onet, detect_pnet
        from Licensee.MTCNN.model.MTCNN_nets import ONet, PNet

        self.torch = torch
        self.detect_pnet = detect_pnet
        self.detect_onet = detect_onet
        self.backend_name = "mtcnn"

        requested_device = config.get("device")
        if requested_device is not None and str(requested_device).startswith("cuda") and not torch.cuda.is_available():
            requested_device = "cpu"
        self.device = torch.device(requested_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

        self.min_lp = tuple(config.get("mtcnn_min_lp", [50, 15]))
        self.conf_threshold = float(config.get("conf_threshold", 0.5))
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.pnet_path = os.path.join(base_dir, "Licensee", "MTCNN", "weights", "pnet_Weights")
        self.onet_path = os.path.join(base_dir, "Licensee", "MTCNN", "weights", "onet_Weights")

        if not (os.path.exists(self.pnet_path) and os.path.exists(self.onet_path)):
            raise FileNotFoundError("MTCNN plate detector weights are missing.")

        self.pnet = PNet().to(self.device)
        self.pnet.load_state_dict(torch.load(self.pnet_path, map_location="cpu"))
        self.pnet.eval()

        self.onet = ONet().to(self.device)
        self.onet.load_state_dict(torch.load(self.onet_path, map_location="cpu"))
        self.onet.eval()

    def detect(self, frame: np.ndarray) -> List[List[float]]:
        with self.torch.no_grad():
            bboxes = self.detect_pnet(self.pnet, frame, self.min_lp, self.device)
            if bboxes is None or len(bboxes) == 0:
                return []
            bboxes = self.detect_onet(self.onet, frame, bboxes, self.device)

        detections: List[List[float]] = []
        if bboxes is None or len(bboxes) == 0:
            return detections

        for bbox in bboxes:
            x1, y1, x2, y2, score = bbox[:5]
            if float(score) >= self.conf_threshold:
                detections.append([int(x1), int(y1), int(x2), int(y2), float(score)])
        return detections


class LegacyYOLOBackend:
    """Fallback backend that preserves the original YOLOv4-tiny inference path."""

    def __init__(self, config: Dict[str, Any]):
        import torch
        from yolo import YOLO

        yolo_kwargs = {}

        model_path = config.get("model_path")
        if model_path:
            candidate = model_path if os.path.isabs(model_path) else os.path.join(os.getcwd(), model_path)
            if os.path.exists(candidate):
                yolo_kwargs["model_path"] = model_path

        if config.get("conf_threshold") is not None:
            yolo_kwargs["confidence"] = config["conf_threshold"]
        if config.get("iou_threshold") is not None:
            yolo_kwargs["iou"] = config["iou_threshold"]

        input_size = config.get("input_size")
        if isinstance(input_size, (list, tuple)) and len(input_size) >= 2:
            yolo_kwargs["model_image_size"] = (int(input_size[0]), int(input_size[1]))

        if config.get("letterbox") is not None:
            yolo_kwargs["letterbox_image"] = bool(config["letterbox"])
        if config.get("half") is not None:
            yolo_kwargs["half"] = bool(config["half"])
        if config.get("anchors_mask") is not None:
            yolo_kwargs["anchors_mask"] = config["anchors_mask"]

        requested_device = config.get("device")
        if requested_device is not None:
            if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
                requested_device = "cpu"
            yolo_kwargs["device"] = requested_device
            yolo_kwargs["cuda"] = requested_device != "cpu"
        else:
            yolo_kwargs["cuda"] = torch.cuda.is_available()

        self.yolo = YOLO(**yolo_kwargs)
        self.backend_name = "legacy-yolov4"

    def detect(self, frame: np.ndarray) -> List[List[float]]:
        boxes = self.yolo.get_raw_boxes(frame, assume_bgr=True)
        detections: List[List[float]] = []
        for x1, y1, x2, y2, conf, _cls in boxes:
            detections.append([int(x1), int(y1), int(x2), int(y2), float(conf)])
        return detections


class PlateDetector:
    """Stable plate-detection facade with automatic backend selection."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.backend = self._build_backend()
        self.backend_name = getattr(self.backend, "backend_name", "unknown")
        self.postprocessor = DetectionPostProcessor(self.config)
        print(f"PlateDetector backend: {self.backend_name}")

    def _build_backend(self):
        backend = str(self.config.get("backend", "auto")).lower()
        model_path = str(self.config.get("model_path", ""))
        model_exists = bool(model_path) and os.path.exists(
            model_path if os.path.isabs(model_path) else os.path.join(os.getcwd(), model_path)
        )

        if backend in {"modern", "ultralytics", "yolov5", "yolov8"}:
            return ModernYOLOBackend(self.config)
        if backend in {"mtcnn"}:
            return MtcnnPlateBackend(self.config)
        if backend in {"legacy", "yolov4", "yolov4-tiny"}:
            return LegacyYOLOBackend(self.config)

        if model_path.lower().endswith(".pt") and model_exists:
            try:
                return ModernYOLOBackend(self.config)
            except Exception as exc:
                print(f"WARNING: Modern YOLO backend unavailable: {exc}")

        try:
            return MtcnnPlateBackend(self.config)
        except Exception as exc:
            print(f"WARNING: MTCNN plate backend unavailable: {exc}")

        print("WARNING: Falling back to legacy YOLO backend. Detection quality may be poor without a plate-specific model.")
        return LegacyYOLOBackend(self.config)

    def detect(self, frame: np.ndarray) -> List[List[float]]:
        if frame is None or not isinstance(frame, np.ndarray):
            return []
        if frame.ndim != 3 or frame.shape[2] != 3:
            return []

        detections = self.backend.detect(frame)
        return self.postprocessor.process(detections, frame.shape)

    def reset(self):
        if hasattr(self.postprocessor, "reset"):
            self.postprocessor.reset()
