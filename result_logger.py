import csv
import os
import re
from datetime import datetime

import cv2


class ResultLogger:
    def __init__(self, output_dir="output", min_frame_gap=24):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "plates"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "logs"), exist_ok=True)
        self.min_frame_gap = max(int(min_frame_gap), 0)
        self.records = []
        self.last_logged = {}
        self.image_index = 0

    @staticmethod
    def _safe_name(value):
        cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value))
        return cleaned.strip("_") or "plate"

    def log(self, result, frame_count, plate_img):
        track_id = result["track_id"]
        last_record = self.last_logged.get(track_id)
        if (
            last_record is not None
            and last_record["plate"] == result["plate"]
            and frame_count - last_record["frame"] <= self.min_frame_gap
        ):
            return False

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        record = {
            "timestamp": timestamp,
            "frame": frame_count,
            "track_id": track_id,
            "plate": result["plate"],
            "confidence": round(result["confidence"], 4),
            "bbox": str(result["bbox"]),
        }
        self.records.append(record)
        self.last_logged[track_id] = {"plate": result["plate"], "frame": frame_count}

        self.image_index += 1
        safe_track = self._safe_name(track_id)
        safe_plate = self._safe_name(result["plate"])
        img_name = f"frame_{frame_count:06d}_{safe_track}_{safe_plate}_{self.image_index:05d}.jpg"
        img_path = os.path.join(self.output_dir, "plates", img_name)
        cv2.imwrite(img_path, plate_img)
        return True

    def save(self):
        csv_path = os.path.join(self.output_dir, "results.csv")
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["timestamp", "frame", "track_id", "plate", "confidence", "bbox"],
            )
            writer.writeheader()
            writer.writerows(self.records)

        log_path = os.path.join(self.output_dir, "logs", "process.log")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("=== License Plate Recognition Log ===\n")
            f.write(f"Processed at: {datetime.now()}\n")
            f.write(f"Total records: {len(self.records)}\n")
            f.write("=" * 60 + "\n")
            for record in self.records:
                f.write(
                    f"[{record['timestamp']}] Frame:{record['frame']:5d} "
                    f"ID:{record['track_id']:3d} Plate:{record['plate']:8s} "
                    f"Conf:{record['confidence']:.4f}\n"
                )

        print(f"Results saved to: {csv_path}")
        print(f"Log saved to: {log_path}")
