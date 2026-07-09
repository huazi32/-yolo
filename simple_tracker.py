from typing import Dict, List


class SimplePlateTracker:
    """A lightweight tracker that keeps plate IDs stable without DeepSORT."""

    def __init__(self, iou_threshold=0.12, max_center_distance=2.4, max_age=4):
        self.iou_threshold = float(iou_threshold)
        self.max_center_distance = float(max_center_distance)
        self.max_age = max(int(max_age), 1)
        self.reset()

    def reset(self):
        self.next_track_id = 1
        self.tracks: List[Dict[str, object]] = []

    @staticmethod
    def _bbox_from_detection(det):
        return [int(det[0]), int(det[1]), int(det[2]), int(det[3])]

    @staticmethod
    def _bbox_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        inter_w = max(0.0, float(inter_x2 - inter_x1))
        inter_h = max(0.0, float(inter_y2 - inter_y1))
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0

        area_a = max(float(ax2 - ax1), 1.0) * max(float(ay2 - ay1), 1.0)
        area_b = max(float(bx2 - bx1), 1.0) * max(float(by2 - by1), 1.0)
        union = max(area_a + area_b - inter_area, 1.0)
        return inter_area / union

    @staticmethod
    def _center_distance_ratio(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a[:4]
        bx1, by1, bx2, by2 = box_b[:4]

        acx = 0.5 * (ax1 + ax2)
        acy = 0.5 * (ay1 + ay2)
        bcx = 0.5 * (bx1 + bx2)
        bcy = 0.5 * (by1 + by2)

        aw = max(float(ax2 - ax1), 1.0)
        ah = max(float(ay2 - ay1), 1.0)
        bw = max(float(bx2 - bx1), 1.0)
        bh = max(float(by2 - by1), 1.0)
        norm = max((aw + bw) * 0.5, (ah + bh) * 0.5, 1.0)

        dx = acx - bcx
        dy = acy - bcy
        return ((dx * dx + dy * dy) ** 0.5) / norm

    def update(self, detections):
        detections = detections or []
        for track in self.tracks:
            track["missed"] += 1

        candidates = []
        for det_idx, det in enumerate(detections):
            for track_idx, track in enumerate(self.tracks):
                iou = self._bbox_iou(track["bbox"], det)
                dist_ratio = self._center_distance_ratio(track["bbox"], det)
                if iou < self.iou_threshold and dist_ratio > self.max_center_distance:
                    continue

                distance_bonus = max(self.max_center_distance - dist_ratio, 0.0) / max(self.max_center_distance, 1e-6)
                score = iou + 0.25 * distance_bonus
                candidates.append((score, iou, -dist_ratio, track_idx, det_idx))

        candidates.sort(reverse=True)
        matched_tracks = set()
        matched_detections = set()
        assignments = {}

        for _score, _iou, _neg_dist, track_idx, det_idx in candidates:
            if track_idx in matched_tracks or det_idx in matched_detections:
                continue
            matched_tracks.add(track_idx)
            matched_detections.add(det_idx)
            assignments[det_idx] = track_idx

        results = []
        for det_idx, det in enumerate(detections):
            if det_idx in assignments:
                track = self.tracks[assignments[det_idx]]
                track["bbox"] = self._bbox_from_detection(det)
                track["missed"] = 0
                track["hits"] += 1
            else:
                track = {
                    "id": self.next_track_id,
                    "bbox": self._bbox_from_detection(det),
                    "missed": 0,
                    "hits": 1,
                }
                self.next_track_id += 1
                self.tracks.append(track)

            x1, y1, x2, y2 = track["bbox"]
            results.append([x1, y1, x2, y2, int(track["id"])])

        self.tracks = [track for track in self.tracks if track["missed"] <= self.max_age]
        return results
