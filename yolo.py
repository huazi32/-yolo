import colorsys
import os
from typing import Iterable, List, Sequence, Tuple, Union

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image, ImageDraw, ImageFont

from nets.yolo4_tiny import YoloBody
from utils import DecodeBox, letterbox_image, non_max_suppression, yolo_correct_boxes


ImageLike = Union[Image.Image, np.ndarray]


class YOLO(object):
    _defaults = {
        "model_path": "./model_data/yolov4_tiny_weights_coco.pth",
        "anchors_path": "./model_data/yolo_anchors.txt",
        "classes_path": "./model_data/coco_classes.txt",
        "model_image_size": (416, 416),
        "confidence": 0.5,
        "iou": 0.3,
        "cuda": True,
        "device": None,
        "half": False,
        "letterbox_image": False,
        "cudnn_benchmark": True,
        # Keep the repository's original anchor mask by default so older
        # trained weights remain compatible. You can override this via config.
        "anchors_mask": ((3, 4, 5), (1, 2, 3)),
    }

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        self.__dict__.update(kwargs)

        self._base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = self._resolve_path(self.model_path)
        self.anchors_path = self._resolve_path(self.anchors_path)
        self.classes_path = self._resolve_path(self.classes_path)
        self.model_image_size = self._normalize_image_size(self.model_image_size)
        self.anchors_mask = [list(mask) for mask in self.anchors_mask]

        self.class_names = self._get_class()
        self.anchors = self._get_anchors()
        self.device = self._build_device()
        self.use_half = bool(self.half) and self.device.type == "cuda"
        self.font_path = self._resolve_path("./model_data/simhei.ttf")

        self.net = None
        self.yolo_decodes: List[DecodeBox] = []
        self.colors = self._build_colors()
        self.generate()

    def _resolve_path(self, path: str) -> str:
        path = os.path.expanduser(path)
        if not os.path.isabs(path):
            path = os.path.join(self._base_dir, path)
        return path

    def _normalize_image_size(self, size: Sequence[int]) -> Tuple[int, int]:
        if len(size) < 2:
            raise ValueError("model_image_size must contain at least height and width")
        height, width = int(size[0]), int(size[1])
        if height <= 0 or width <= 0:
            raise ValueError("model_image_size values must be positive")
        return height, width

    def _build_device(self) -> torch.device:
        requested = self.device
        if requested:
            if str(requested).startswith("cuda") and not torch.cuda.is_available():
                print(f"WARNING: Requested device '{requested}' is unavailable. Falling back to CPU.")
                return torch.device("cpu")
            return torch.device(requested)

        if self.cuda and torch.cuda.is_available():
            return torch.device("cuda:0")
        return torch.device("cpu")

    def _get_class(self) -> List[str]:
        with open(self.classes_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f.readlines()]
        return [name for name in class_names if name]

    def _get_anchors(self) -> np.ndarray:
        with open(self.anchors_path, "r", encoding="utf-8") as f:
            anchors = [float(x) for x in f.readline().split(",")]
        return np.array(anchors, dtype=np.float32).reshape([-1, 3, 2])

    def _build_colors(self) -> List[Tuple[int, int, int]]:
        hsv_tuples = [(x / max(len(self.class_names), 1), 1.0, 1.0) for x in range(len(self.class_names))]
        colors = [colorsys.hsv_to_rgb(*x) for x in hsv_tuples]
        return [(int(r * 255), int(g * 255), int(b * 255)) for r, g, b in colors]

    def _extract_state_dict(self, checkpoint) -> dict:
        if hasattr(checkpoint, "state_dict"):
            checkpoint = checkpoint.state_dict()

        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "model", "ema"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break

        if not isinstance(checkpoint, dict):
            raise TypeError("Unsupported checkpoint format. Expected a state_dict-like object.")

        normalized = {}
        for key, value in checkpoint.items():
            normalized[key[7:] if key.startswith("module.") else key] = value
        return normalized

    def _load_weights(self) -> None:
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model weights not found: {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location="cpu")
        state_dict = self._extract_state_dict(checkpoint)

        model_keys = set(self.net.state_dict().keys())
        overlap = model_keys.intersection(state_dict.keys())
        if not overlap:
            raise ValueError(
                "Checkpoint structure is incompatible with the YOLOv4-tiny network. "
                f"Please verify model_path: {self.model_path}"
            )

        missing_keys, unexpected_keys = self.net.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"WARNING: Missing {len(missing_keys)} keys when loading weights from {self.model_path}.")
        if unexpected_keys:
            print(f"WARNING: Unexpected {len(unexpected_keys)} keys when loading weights from {self.model_path}.")

    def generate(self) -> None:
        print("Loading weights into state dict...")
        self.net = YoloBody(len(self.anchors[0]), len(self.class_names))
        self._load_weights()
        self.net = self.net.to(self.device).eval()

        if self.use_half:
            self.net = self.net.half()

        if self.device.type == "cuda" and self.cudnn_benchmark:
            cudnn.benchmark = True

        flattened_anchors = np.reshape(self.anchors, [-1, 2])
        self.yolo_decodes = []
        for mask in self.anchors_mask:
            self.yolo_decodes.append(
                DecodeBox(
                    flattened_anchors[mask],
                    len(self.class_names),
                    (self.model_image_size[1], self.model_image_size[0]),
                )
            )

        print(f"{self.model_path} model, anchors, and classes loaded on {self.device}.")

    def _ensure_pil_image(self, image: ImageLike, assume_bgr: bool = False) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return Image.fromarray(np.uint8(image)).convert("RGB")
            if image.ndim == 3 and image.shape[2] == 3:
                if assume_bgr:
                    image = image[:, :, ::-1]
                return Image.fromarray(np.uint8(image)).convert("RGB")

        raise TypeError("image must be a PIL.Image or a HxWx3 numpy.ndarray")

    def _preprocess_image(self, image: ImageLike, assume_bgr: bool = False):
        pil_image = self._ensure_pil_image(image, assume_bgr=assume_bgr)
        image_shape = np.array([pil_image.height, pil_image.width], dtype=np.float32)

        if self.letterbox_image:
            resized = np.array(
                letterbox_image(pil_image, (self.model_image_size[1], self.model_image_size[0])),
                dtype=np.float32,
            )
        else:
            resized = np.array(
                pil_image.resize((self.model_image_size[1], self.model_image_size[0]), Image.BICUBIC),
                dtype=np.float32,
            )

        photo = resized / 255.0
        photo = np.transpose(photo, (2, 0, 1))
        photo = np.expand_dims(photo, 0)
        tensor = torch.from_numpy(np.ascontiguousarray(photo)).to(self.device)
        tensor = tensor.half() if self.use_half else tensor.float()

        return pil_image, image_shape, tensor

    def _decode_predictions(self, outputs: Iterable[torch.Tensor]) -> torch.Tensor:
        decoded = [decoder(output) for decoder, output in zip(self.yolo_decodes, outputs)]
        return torch.cat(decoded, dim=1)

    def _scale_boxes(self, boxes: np.ndarray, image_shape: np.ndarray) -> np.ndarray:
        top_xmin = np.expand_dims(boxes[:, 0], -1)
        top_ymin = np.expand_dims(boxes[:, 1], -1)
        top_xmax = np.expand_dims(boxes[:, 2], -1)
        top_ymax = np.expand_dims(boxes[:, 3], -1)

        if self.letterbox_image:
            corrected = yolo_correct_boxes(
                top_ymin,
                top_xmin,
                top_ymax,
                top_xmax,
                np.array([self.model_image_size[0], self.model_image_size[1]], dtype=np.float32),
                image_shape,
            )
        else:
            top_xmin = top_xmin / self.model_image_size[1] * image_shape[1]
            top_ymin = top_ymin / self.model_image_size[0] * image_shape[0]
            top_xmax = top_xmax / self.model_image_size[1] * image_shape[1]
            top_ymax = top_ymax / self.model_image_size[0] * image_shape[0]
            corrected = np.concatenate([top_ymin, top_xmin, top_ymax, top_xmax], axis=-1)

        corrected[:, 0] = np.clip(corrected[:, 0], 0, image_shape[0])
        corrected[:, 1] = np.clip(corrected[:, 1], 0, image_shape[1])
        corrected[:, 2] = np.clip(corrected[:, 2], 0, image_shape[0])
        corrected[:, 3] = np.clip(corrected[:, 3], 0, image_shape[1])
        return corrected

    def _predict(self, image: ImageLike, assume_bgr: bool = False):
        _, image_shape, tensor = self._preprocess_image(image, assume_bgr=assume_bgr)

        with torch.inference_mode():
            outputs = self.net(tensor)
            predictions = self._decode_predictions(outputs)
            batch_detections = non_max_suppression(
                predictions,
                len(self.class_names),
                conf_thres=self.confidence,
                nms_thres=self.iou,
            )

        detections = batch_detections[0]
        if detections is None or len(detections) == 0:
            return []

        detections = detections.detach().cpu().numpy()
        scores = detections[:, 4] * detections[:, 5]
        keep = scores >= self.confidence
        if not np.any(keep):
            return []

        scores = scores[keep].astype(np.float32)
        labels = detections[keep, -1].astype(np.int32)
        boxes = self._scale_boxes(detections[keep, :4], image_shape)

        results = []
        for box, score, label in zip(boxes, scores, labels):
            top, left, bottom, right = box
            results.append(
                [
                    int(round(left)),
                    int(round(top)),
                    int(round(right)),
                    int(round(bottom)),
                    float(score),
                    int(label),
                ]
            )
        return results

    def _get_font(self, image_width: int):
        size = max(int(np.floor(3e-2 * image_width + 0.5)), 12)
        try:
            return ImageFont.truetype(font=self.font_path, size=size)
        except OSError:
            return ImageFont.load_default()

    def _get_text_size(self, draw: ImageDraw.ImageDraw, text: str, font) -> Tuple[int, int]:
        if hasattr(draw, "textbbox"):
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            return right - left, bottom - top
        return draw.textsize(text, font=font)

    def detect_image(self, image: ImageLike):
        pil_image = self._ensure_pil_image(image).copy()
        detections = self._predict(pil_image)
        if not detections:
            return pil_image

        font = self._get_font(pil_image.width)
        thickness = max((pil_image.height + pil_image.width) // self.model_image_size[0], 1)
        draw = ImageDraw.Draw(pil_image)

        for x1, y1, x2, y2, score, cls_id in detections:
            predicted_class = self.class_names[cls_id]
            color = self.colors[cls_id % len(self.colors)] if self.colors else (255, 0, 0)

            x1 = max(0, x1 - 5)
            y1 = max(0, y1 - 5)
            x2 = min(pil_image.width, x2 + 5)
            y2 = min(pil_image.height, y2 + 5)

            label = f"{predicted_class} {score:.2f}"
            label_w, label_h = self._get_text_size(draw, label, font)
            text_y = y1 - label_h if y1 - label_h >= 0 else y1 + 1
            text_origin = (x1, text_y)

            for i in range(thickness):
                draw.rectangle([x1 + i, y1 + i, x2 - i, y2 - i], outline=color)
            draw.rectangle([text_origin, (x1 + label_w, text_y + label_h)], fill=color)
            draw.text(text_origin, label, fill=(0, 0, 0), font=font)

        del draw
        return pil_image

    def new_detect(self, image: ImageLike):
        detections = self._predict(image)
        if not detections:
            return None, None, None

        list_bbox = []
        list_conf = []
        list_cls = []
        for x1, y1, x2, y2, score, cls_id in detections:
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            center_x = x1 + width // 2
            center_y = y1 + height // 2

            list_bbox.append([center_x, center_y, width, height])
            list_conf.append(float(score))
            list_cls.append(int(cls_id))

        return list_bbox, list_conf, list_cls

    def get_raw_boxes(self, image: ImageLike, assume_bgr: bool = False):
        return self._predict(image, assume_bgr=assume_bgr)
