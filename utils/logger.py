import csv
import os
import cv2
from datetime import datetime


class ResultLogger:
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'plates'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)
        self.records = []

    def log(self, result, frame_count, plate_img):
        """记录一条识别结果"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        record = {
            'timestamp': timestamp,
            'frame': frame_count,
            'track_id': result['track_id'],
            'plate': result['plate'],
            'confidence': round(result['confidence'], 4),
            'bbox': str(result['bbox'])
        }
        self.records.append(record)

        # 保存车牌截图
        img_name = f"{timestamp.replace(':', '-')}_{result['track_id']}_{result['plate']}.jpg"
        img_path = os.path.join(self.output_dir, 'plates', img_name)
        cv2.imwrite(img_path, plate_img)

    def save(self):
        """保存CSV和日志文件"""
        # 保存CSV
        csv_path = os.path.join(self.output_dir, 'results.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=['timestamp', 'frame', 'track_id', 'plate', 'confidence', 'bbox'])
            writer.writeheader()
            writer.writerows(self.records)

        # 保存日志
        log_path = os.path.join(self.output_dir, 'logs', 'process.log')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(f"=== 车牌识别处理日志 ===\n")
            f.write(f"处理时间: {datetime.now()}\n")
            f.write(f"总识别数: {len(self.records)}\n")
            f.write(f"{'='*60}\n")
            for r in self.records:
                f.write(f"[{r['timestamp']}] Frame:{r['frame']:5d} ID:{r['track_id']:3d} "
                        f"车牌:{r['plate']:8s} 置信度:{r['confidence']:.4f}\n")

        print(f"结果已保存到: {csv_path}")
        print(f"日志已保存到: {log_path}")
