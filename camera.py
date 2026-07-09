import os

import cv2
import yaml

from base_camera import BaseCamera
from detector import PlateDetector
from deep_sort.deep_sort import DeepSort
from license_processor import LicensePlateProcessor
from overlay_utils import OverlayRenderer
from simple_tracker import SimplePlateTracker


class Camera(BaseCamera):
    video_source = 0
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_VIDEO = os.path.join(BASE_DIR, "static", "images", "333.mp4")

    def __init__(self):
        source = os.environ.get("OPENCV_CAMERA_SOURCE")
        if source is not None:
            Camera.set_video_source(source)
        super(Camera, self).__init__()

    @staticmethod
    def set_video_source(source):
        Camera.video_source = source

    @staticmethod
    def _resolve_video_source():
        source = Camera.video_source
        if isinstance(source, str):
            source = source.strip()
            if source.isdigit():
                return int(source)
            if source:
                return source
        if isinstance(source, int):
            return source
        return Camera.DEFAULT_VIDEO

    @staticmethod
    def frames():
        config_dir = os.path.join(Camera.BASE_DIR, "configs")
        det_config_path = os.path.join(config_dir, "license_plate.yaml")
        deep_sort_config_path = os.path.join(config_dir, "deep_sort.yaml")

        with open(det_config_path, "r", encoding="utf-8") as f:
            det_config = yaml.safe_load(f) or {}

        detector = PlateDetector(det_config)
        use_tracker = bool(det_config.get("use_tracker", True))
        tracker = DeepSort(deep_sort_config_path) if use_tracker else None
        simple_tracker = SimplePlateTracker(
            iou_threshold=float(det_config.get("simple_tracker_iou_threshold", 0.12)),
            max_center_distance=float(det_config.get("simple_tracker_max_center_distance", 2.4)),
            max_age=int(det_config.get("simple_tracker_max_age", 4)),
        )
        processor = LicensePlateProcessor(
            ocr_interval=int(det_config.get("ocr_interval", 10)),
            use_gpu=bool(det_config.get("ocr_use_gpu", False)),
            backend_preference=det_config.get("ocr_backend", "lprnet"),
            ocr_min_confidence=float(det_config.get("ocr_min_confidence", 0.90)),
            consensus_frames=int(det_config.get("ocr_consensus_frames", 3)),
            consensus_ratio=float(det_config.get("ocr_consensus_ratio", 0.60)),
            history_size=int(det_config.get("ocr_history_size", 8)),
            max_track_idle=int(det_config.get("track_max_idle_frames", 72)),
            min_crop_width=int(det_config.get("ocr_min_crop_width", 88)),
            min_crop_height=int(det_config.get("ocr_min_crop_height", 24)),
            min_sharpness=float(det_config.get("ocr_min_sharpness", 18.0)),
        )
        overlay = OverlayRenderer(font_size=int(det_config.get("label_font_size", 24)))
        max_visible_plates = max(int(det_config.get("max_visible_plates", 1)), 1)

        if hasattr(detector, "reset"):
            detector.reset()
        if hasattr(simple_tracker, "reset"):
            simple_tracker.reset()
        if hasattr(processor, "reset"):
            processor.reset()

        video_source = Camera._resolve_video_source()
        camera = cv2.VideoCapture(video_source)
        if not camera.isOpened():
            raise RuntimeError(f"Could not start camera/video source: {video_source}")

        max_proc_width = int(det_config.get("max_proc_width", 640))
        frame_skip = max(int(det_config.get("frame_skip", 6)), 1)
        jpeg_quality = int(det_config.get("jpeg_quality", 80))
        full_res_retry_interval = max(int(det_config.get("full_res_retry_interval", 4)), 1)
        tracked_objects = []
        results = []
        frame_count = 0
        consecutive_empty_steps = 0

        while True:
            start = cv2.getTickCount()
            ok, frame = camera.read()
            if not ok or frame is None:
                break

            frame_count += 1
            proc_frame = frame
            scale = 1.0
            if max_proc_width > 0 and frame.shape[1] > max_proc_width:
                scale = max_proc_width / float(frame.shape[1])
                proc_frame = cv2.resize(
                    frame,
                    (int(frame.shape[1] * scale), int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            if frame_count % frame_skip == 0:
                detections = detector.detect(proc_frame)
                if detections:
                    consecutive_empty_steps = 0
                else:
                    consecutive_empty_steps += 1
                    if scale != 1.0 and consecutive_empty_steps % full_res_retry_interval == 0:
                        detections = detector.detect(frame)
                        if detections:
                            scale = 1.0
                            consecutive_empty_steps = 0

                if scale != 1.0:
                    detections = [
                        [int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale), conf]
                        for x1, y1, x2, y2, conf in detections
                    ]

                if use_tracker and tracker is not None and detections:
                    tracked_objects = tracker.update(detections, frame)
                    if len(tracked_objects) == 0:
                        tracked_objects = simple_tracker.update(detections)
                else:
                    tracked_objects = simple_tracker.update(detections)

                results = processor.process(frame, tracked_objects, frame_count) if tracked_objects else []
                if len(results) > max_visible_plates:
                    results = sorted(results, key=lambda item: item.get("display_score", 0.0), reverse=True)[
                        :max_visible_plates
                    ]

            for x1, y1, x2, y2, _track_id in tracked_objects:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 1)

            for res in results:
                x1, y1, x2, y2 = res["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{res['plate']}  {res['confidence']:.2f}"
                overlay.draw_label(frame, label, (x1, y1 - 6), box_color=(0, 140, 0))

            stop = cv2.getTickCount()
            fps = cv2.getTickFrequency() / max(stop - start, 1)
            cv2.putText(frame, f"FPS: {fps:.2f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"Backend: {detector.backend_name}",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            if ok:
                yield encoded.tobytes()

        camera.release()
