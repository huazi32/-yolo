import os

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None
    ImageDraw = None
    ImageFont = None


class OverlayRenderer:
    """Draw UTF-8 labels when Pillow and a Chinese-capable font are available."""

    def __init__(self, font_size=24):
        self.font_size = max(int(font_size), 12)
        self.font = self._load_font(self.font_size)

    def _load_font(self, font_size):
        if ImageFont is None:
            return None

        fonts_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        candidates = (
            "msyh.ttc",
            "msyhbd.ttc",
            "simhei.ttf",
            "simsun.ttc",
            "arial.ttf",
        )
        for name in candidates:
            path = os.path.join(fonts_dir, name)
            if not os.path.exists(path):
                continue
            try:
                return ImageFont.truetype(path, font_size)
            except Exception:
                continue

        try:
            return ImageFont.load_default()
        except Exception:
            return None

    @staticmethod
    def _bgr_to_rgb(color):
        return int(color[2]), int(color[1]), int(color[0])

    def draw_label(self, frame, text, origin, box_color=(0, 160, 0), text_color=(255, 255, 255)):
        if not text:
            return frame

        if self.font is None or Image is None or ImageDraw is None or all(ord(ch) < 128 for ch in text):
            x, y = int(origin[0]), int(origin[1])
            cv2.putText(
                frame,
                text,
                (x, max(20, y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                box_color,
                2,
            )
            return frame

        x = max(int(origin[0]), 0)
        y = max(int(origin[1]), 0)

        canvas = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas)
        try:
            text_bbox = draw.textbbox((0, 0), text, font=self.font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
        except AttributeError:
            text_w, text_h = draw.textsize(text, font=self.font)

        pad_x = 6
        pad_y = 4
        rect_x1 = x
        rect_y1 = max(y - text_h - pad_y * 2, 0)
        rect_x2 = min(rect_x1 + text_w + pad_x * 2, frame.shape[1] - 1)
        rect_y2 = min(rect_y1 + text_h + pad_y * 2, frame.shape[0] - 1)

        draw.rounded_rectangle(
            [rect_x1, rect_y1, rect_x2, rect_y2],
            radius=4,
            fill=self._bgr_to_rgb(box_color),
        )
        draw.text(
            (rect_x1 + pad_x, rect_y1 + pad_y),
            text,
            font=self.font,
            fill=self._bgr_to_rgb(text_color),
        )

        frame[:] = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        return frame
