import os
from pathlib import Path

import cv2
import yaml

from detector import PlateDetector
from deep_sort.deep_sort import DeepSort
from license_processor import LicensePlateProcessor
from overlay_utils import OverlayRenderer
from result_logger import ResultLogger
from simple_tracker import SimplePlateTracker


class VideoPlateRecognizer:
    def __init__(
        self,
        det_config_path="configs/license_plate.yaml",
        deepsort_config_path="configs/deep_sort.yaml",
        frame_skip=2,
        ocr_interval=8,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))

        def resolve(path):
            return path if os.path.isabs(path) else os.path.join(base_dir, path)

        with open(resolve(det_config_path), "r", encoding="utf-8") as f:
            det_config = yaml.safe_load(f) or {}

        self.detector = PlateDetector(det_config)
        self.use_tracker = bool(det_config.get("use_tracker", True))
        self.tracker = DeepSort(resolve(deepsort_config_path)) if self.use_tracker else None
        self.simple_tracker = SimplePlateTracker(
            iou_threshold=float(det_config.get("simple_tracker_iou_threshold", 0.12)),
            max_center_distance=float(det_config.get("simple_tracker_max_center_distance", 2.4)),
            max_age=int(det_config.get("simple_tracker_max_age", 4)),
        )
        self.frame_skip = max(int(det_config.get("frame_skip", frame_skip)), 1)
        self.processor = LicensePlateProcessor(
            ocr_interval=int(det_config.get("ocr_interval", ocr_interval)),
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
        self.log_min_frame_gap = max(int(det_config.get("log_min_frame_gap", self.frame_skip * 4)), 0)
        self.logger = ResultLogger(min_frame_gap=self.log_min_frame_gap)
        self.overlay = OverlayRenderer(font_size=int(det_config.get("label_font_size", 24)))
        self.max_visible_plates = max(int(det_config.get("max_visible_plates", 1)), 1)
        self.max_proc_width = int(det_config.get("max_proc_width", 640))
        self.progress_interval = max(int(det_config.get("progress_interval", 120)), 1)
        self.full_res_retry_interval = max(int(det_config.get("full_res_retry_interval", 4)), 1)

    @staticmethod
    def _iter_video_files(input_dir):
        exts = {".mp4", ".avi", ".mkv", ".mov", ".mpeg", ".mpg", ".m4v", ".wmv"}
        for path in sorted(Path(input_dir).iterdir()):
            if path.is_file() and path.suffix.lower() in exts:
                yield path

    def _reset_runtime_state(self):
        if hasattr(self.detector, "reset"):
            self.detector.reset()
        if hasattr(self.simple_tracker, "reset"):
            self.simple_tracker.reset()
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        if hasattr(self.processor, "reset"):
            self.processor.reset()

    def _select_results_for_display(self, results):
        if len(results) <= self.max_visible_plates:
            return results
        return sorted(results, key=lambda item: item.get("display_score", 0.0), reverse=True)[: self.max_visible_plates]

    def process_video(self, video_path, output_path=None, display=True, logger_output_dir=None):
        if logger_output_dir:
            self.logger = ResultLogger(logger_output_dir, min_frame_gap=self.log_min_frame_gap)
        else:
            self.logger = ResultLogger(min_frame_gap=self.log_min_frame_gap)
        self._reset_runtime_state()

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Unable to open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        print(f"Start video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps:.2f}, Total frames: {total_frames if total_frames > 0 else 'unknown'}")

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        detection_steps = 0
        consecutive_empty_steps = 0
        tracked_objects = []
        results = []
        total_detected_boxes = 0
        total_ocr_results = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            proc_frame = frame
            scale = 1.0
            if self.max_proc_width > 0 and frame.shape[1] > self.max_proc_width:
                scale = self.max_proc_width / float(frame.shape[1])
                proc_frame = cv2.resize(
                    frame,
                    (int(frame.shape[1] * scale), int(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            if frame_count % self.frame_skip == 0:
                detection_steps += 1
                detections = self.detector.detect(proc_frame)

                if detections:
                    consecutive_empty_steps = 0
                else:
                    consecutive_empty_steps += 1
                    if scale != 1.0 and consecutive_empty_steps % self.full_res_retry_interval == 0:
                        detections = self.detector.detect(frame)
                        if detections:
                            scale = 1.0
                            consecutive_empty_steps = 0

                total_detected_boxes += len(detections)

                if scale != 1.0:
                    detections = [
                        [int(x1 / scale), int(y1 / scale), int(x2 / scale), int(y2 / scale), conf]
                        for x1, y1, x2, y2, conf in detections
                    ]

                if self.use_tracker and self.tracker is not None and detections:
                    tracked_objects = self.tracker.update(detections, frame)
                    if len(tracked_objects) == 0:
                        tracked_objects = self.simple_tracker.update(detections)
                else:
                    tracked_objects = self.simple_tracker.update(detections)

                results = self.processor.process(frame, tracked_objects, frame_count) if tracked_objects else []
                results = self._select_results_for_display(results)
                total_ocr_results += len(results)

            if frame_count % self.progress_interval == 0:
                if total_frames > 0:
                    progress = frame_count / total_frames * 100.0
                    print(
                        f"[{os.path.basename(video_path)}] "
                        f"{frame_count}/{total_frames} ({progress:.1f}%) "
                        f"dets={len(tracked_objects)} ocr={len(results)} "
                        f"empty_steps={consecutive_empty_steps}"
                    )
                else:
                    print(
                        f"[{os.path.basename(video_path)}] "
                        f"frame={frame_count} dets={len(tracked_objects)} ocr={len(results)} "
                        f"empty_steps={consecutive_empty_steps}"
                    )

            for x1, y1, x2, y2, _track_id in tracked_objects:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 1)

            for res in results:
                x1, y1, x2, y2 = res["bbox"]
                plate_crop = frame[y1:y2, x1:x2].copy()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{res['plate']}  {res['confidence']:.2f}"
                self.overlay.draw_label(frame, label, (x1, y1 - 6), box_color=(0, 140, 0))
                self.logger.log(res, frame_count, plate_crop)

            cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"Backend: {self.detector.backend_name}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if display:
                cv2.imshow("Plate Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if out:
                out.write(frame)

        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        self.logger.save()
        print(
            f"Video summary: detections={total_detected_boxes}, "
            f"ocr_results={total_ocr_results}, detection_steps={detection_steps}"
        )
        print(f"Finished video: {video_path}")

    def process_directory(self, input_dir, output_dir=None, display=False):
        input_path = Path(input_dir)
        if not input_path.exists() or not input_path.is_dir():
            raise FileNotFoundError(f"Video directory not found: {input_dir}")

        output_path = None
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

        video_files = list(self._iter_video_files(input_path))
        if not video_files:
            raise FileNotFoundError(f"No video files found in directory: {input_dir}")

        summaries = []
        for video_file in video_files:
            target_output = None
            target_log_dir = None
            if output_path is not None:
                target_output = str(output_path / f"{video_file.stem}_result.mp4")
                target_log_dir = str(output_path / video_file.stem)

            print(f"Processing video: {video_file}")
            self.process_video(
                str(video_file),
                output_path=target_output,
                display=display,
                logger_output_dir=target_log_dir,
            )
            summaries.append(
                {
                    "input": str(video_file),
                    "output": target_output,
                    "log_dir": target_log_dir,
                }
            )
        return summaries
