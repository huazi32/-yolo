import cv2

from processors.plate_recognizer import LicensePlateRecognizer


class LicensePlateProcessor:
    def __init__(
        self,
        ocr_interval=8,
        use_gpu=True,
        backend_preference="lprnet",
        ocr_min_confidence=0.90,
        consensus_frames=3,
        consensus_ratio=0.60,
        history_size=8,
        max_track_idle=72,
        min_crop_width=88,
        min_crop_height=24,
        min_sharpness=18.0,
    ):
        self.recognizer = LicensePlateRecognizer(use_gpu=use_gpu, backend_preference=backend_preference)
        self.ocr_interval = max(int(ocr_interval), 1)
        self.ocr_min_confidence = float(ocr_min_confidence)
        self.consensus_frames = max(int(consensus_frames), 1)
        self.consensus_ratio = float(consensus_ratio)
        self.history_size = max(int(history_size), self.consensus_frames)
        self.max_track_idle = max(int(max_track_idle), self.ocr_interval)
        self.min_crop_width = max(int(min_crop_width), 1)
        self.min_crop_height = max(int(min_crop_height), 1)
        self.min_sharpness = float(min_sharpness)
        self.reset()

    def reset(self):
        self.last_ocr_frame = {}
        self.track_states = {}
        if hasattr(self.recognizer, "reset"):
            self.recognizer.reset()

    def _prune_states(self, frame_count):
        stale_ids = [
            track_id
            for track_id, state in self.track_states.items()
            if frame_count - state["last_seen"] > self.max_track_idle
        ]
        for track_id in stale_ids:
            self.track_states.pop(track_id, None)
            self.last_ocr_frame.pop(track_id, None)

    def _get_state(self, track_id, frame_count):
        state = self.track_states.setdefault(
            track_id,
            {
                "history": [],
                "stable_text": "",
                "stable_conf": 0.0,
                "stable_hits": 0,
                "last_seen": frame_count,
            },
        )
        state["last_seen"] = frame_count
        return state

    def _is_crop_usable(self, plate_img):
        if plate_img is None or plate_img.size == 0:
            return False

        crop_h, crop_w = plate_img.shape[:2]
        if crop_w < self.min_crop_width or crop_h < self.min_crop_height:
            return False

        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        return sharpness >= self.min_sharpness

    def _update_consensus(self, state, text, conf, frame_count):
        if not text or conf < self.ocr_min_confidence:
            return

        state["history"].append(
            {
                "text": text,
                "conf": float(conf),
                "frame": int(frame_count),
            }
        )
        if len(state["history"]) > self.history_size:
            state["history"] = state["history"][-self.history_size :]

        grouped = {}
        for item in state["history"]:
            grouped.setdefault(item["text"], []).append(item["conf"])

        if not grouped:
            return

        best_text, scores = max(
            grouped.items(),
            key=lambda item: (len(item[1]), sum(item[1]) / max(len(item[1]), 1)),
        )
        hits = len(scores)
        avg_conf = float(sum(scores) / max(hits, 1))
        ratio = hits / max(len(state["history"]), 1)

        if hits >= self.consensus_frames and ratio >= self.consensus_ratio:
            state["stable_text"] = best_text
            state["stable_conf"] = avg_conf
            state["stable_hits"] = hits

    @staticmethod
    def _display_score(bbox, confidence, stability):
        x1, y1, x2, y2 = bbox
        area = max(int(x2) - int(x1), 1) * max(int(y2) - int(y1), 1)
        return float(area) * float(confidence) * max(int(stability), 1)

    def _build_result(self, track_id, bbox, state):
        if not state["stable_text"]:
            return None

        return {
            "track_id": int(track_id),
            "bbox": tuple(map(int, bbox)),
            "plate": state["stable_text"],
            "confidence": float(state["stable_conf"]),
            "stability": int(state["stable_hits"]),
            "display_score": self._display_score(bbox, state["stable_conf"], state["stable_hits"]),
        }

    def process(self, frame, tracked_objects, frame_count):
        self._prune_states(frame_count)
        results = []

        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = map(int, obj[:5])
            state = self._get_state(track_id, frame_count)

            frame_h, frame_w = frame.shape[:2]
            pad_w = int((x2 - x1) * 0.08)
            pad_h = int((y2 - y1) * 0.12)
            crop_x1 = max(0, x1 - pad_w)
            crop_y1 = max(0, y1 - pad_h)
            crop_x2 = min(frame_w, x2 + pad_w)
            crop_y2 = min(frame_h, y2 + pad_h)
            plate_img = frame[crop_y1:crop_y2, crop_x1:crop_x2]

            should_run_ocr = (
                track_id not in self.last_ocr_frame
                or frame_count - self.last_ocr_frame[track_id] >= self.ocr_interval
            )
            if should_run_ocr and self._is_crop_usable(plate_img):
                try:
                    plate_text, conf = self.recognizer.recognize(plate_img, track_id=None)
                except Exception as exc:
                    print(f"WARNING: OCR recognition failed for track {track_id}: {exc}.")
                    plate_text, conf = "", 0.0

                self.last_ocr_frame[track_id] = frame_count
                self._update_consensus(state, plate_text, conf, frame_count)

            result = self._build_result(track_id, (crop_x1, crop_y1, crop_x2, crop_y2), state)
            if result is not None:
                results.append(result)

        return results
