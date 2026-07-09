import importlib.util
import os
import re

import cv2
import numpy as np

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
try:
    from paddleocr import PaddleOCR
except Exception:
    PaddleOCR = None

try:
    import torch
except Exception:
    torch = None

from .image_enhancer import ImageEnhancer


class LPRNetBackend:
    def __init__(self, use_gpu=True):
        if torch is None:
            raise ImportError("torch is not installed")

        from Licensee.LPRNet.LPRNet_Test import decode
        from Licensee.LPRNet.model.LPRNET import CHARS, LPRNet
        from Licensee.LPRNet.model.STN import STNet

        self.decode = decode
        self.chars = CHARS
        self.device = torch.device("cuda:0" if use_gpu and torch.cuda.is_available() else "cpu")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        lpr_path = os.path.join(base_dir, "Licensee", "LPRNet", "weights", "Final_LPRNet_model.pth")
        stn_path = os.path.join(base_dir, "Licensee", "LPRNet", "weights", "Final_STN_model.pth")
        if not (os.path.exists(lpr_path) and os.path.exists(stn_path)):
            raise FileNotFoundError("LPRNet weights are missing.")

        self.lprnet = LPRNet(class_num=len(CHARS), dropout_rate=0).to(self.device)
        self.lprnet.load_state_dict(torch.load(lpr_path, map_location="cpu"))
        self.lprnet.eval()

        self.stn = STNet().to(self.device)
        self.stn.load_state_dict(torch.load(stn_path, map_location="cpu"))
        self.stn.eval()

    def recognize(self, image):
        resized = cv2.resize(image, (94, 24), interpolation=cv2.INTER_CUBIC)
        data = (np.transpose(np.float32(resized), (2, 0, 1)) - 127.5) * 0.0078125
        tensor = torch.from_numpy(data).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            transfer = self.stn(tensor)
            preds = self.lprnet(transfer)
            probs = torch.softmax(preds, dim=1)
            conf = float(probs.max(dim=1)[0].mean().item())
            preds = preds.cpu().numpy()

        labels, _ = self.decode(preds, self.chars)
        text = labels[0] if labels else ""
        return text, conf


class LicensePlateRecognizer:
    def __init__(self, use_gpu=True, vote_window=10, backend_preference="lprnet"):
        self.enhancer = ImageEnhancer()
        self.vote_window = vote_window

        self.ocr = None
        self.ocr_backend = None
        self.ocr_enabled = False
        self.ocr_device = "gpu" if use_gpu else "cpu"
        self.backend_preference = str(backend_preference or "lprnet").lower()

        if self.backend_preference in {"lprnet", "local"}:
            self._init_lprnet(use_gpu)
            if self.ocr is None and PaddleOCR is not None and importlib.util.find_spec("paddle") is not None:
                self._init_paddle_ocr(self.ocr_device)
        else:
            if PaddleOCR is not None and importlib.util.find_spec("paddle") is not None:
                self._init_paddle_ocr(self.ocr_device)
            if self.ocr is None:
                self._init_lprnet(use_gpu)

    def reset(self):
        return None

    def _init_paddle_ocr(self, device):
        init_args = {
            "use_textline_orientation": False,
            "lang": "ch",
            "enable_mkldnn": False,
            "device": "gpu" if device == "gpu" else "cpu",
        }
        try:
            self.ocr = PaddleOCR(**init_args)
            self.ocr_backend = "paddleocr"
            self.ocr_enabled = True
            print("LicensePlateRecognizer backend: paddleocr")
        except TypeError:
            fallback_args = init_args.copy()
            fallback_args.pop("enable_mkldnn", None)
            try:
                self.ocr = PaddleOCR(**fallback_args)
                self.ocr_backend = "paddleocr"
                self.ocr_enabled = True
                print("LicensePlateRecognizer backend: paddleocr")
            except Exception as exc:
                print(f"WARNING: PaddleOCR init failed: {exc}")
                self.ocr = None
        except Exception as exc:
            print(f"WARNING: PaddleOCR init failed: {exc}")
            self.ocr = None

    def _init_lprnet(self, use_gpu):
        try:
            self.ocr = LPRNetBackend(use_gpu=use_gpu)
            self.ocr_backend = "lprnet"
            self.ocr_enabled = True
            print("LicensePlateRecognizer backend: lprnet")
        except Exception as exc:
            print(f"WARNING: LPRNet fallback init failed: {exc}")
            self.ocr = None
            self.ocr_backend = None
            self.ocr_enabled = False

    def recognize(self, plate_img, track_id=None):
        enhanced = self.enhancer.enhance(plate_img)
        if self.ocr is None:
            return "", 0.0

        try:
            if self.ocr_backend == "paddleocr":
                candidates = self._parse_ocr_result(self._infer_ocr(enhanced))
                cleaned = [(self.clean_text(text), conf) for text, conf in candidates if text]
                valid = [(text, conf) for text, conf in cleaned if self.is_valid_plate(text)]
                if not valid:
                    return "", 0.0
                text, conf = max(valid, key=lambda item: item[1])
            else:
                text, conf = self.ocr.recognize(enhanced)
                text = self.clean_text(text)
                if not self.is_valid_plate(text):
                    return "", 0.0
        except Exception as exc:
            print(f"WARNING: OCR inference failed on backend {self.ocr_backend}: {exc}")
            return "", 0.0

        return text, float(conf)

    def _infer_ocr(self, image):
        if hasattr(self.ocr, "predict"):
            try:
                return self.ocr.predict(image)
            except TypeError:
                return self.ocr.predict(image, cls=False)

        if hasattr(self.ocr, "ocr"):
            try:
                return self.ocr.ocr(image, cls=False)
            except TypeError:
                return self.ocr.ocr(image)

        raise RuntimeError("Unsupported PaddleOCR interface.")

    def _parse_ocr_result(self, result):
        parsed = []
        if not result:
            return parsed

        if isinstance(result, dict):
            result = [result]

        for item in result:
            if isinstance(item, dict):
                rec_texts = item.get("rec_texts") or []
                rec_scores = item.get("rec_scores") or []
                for text, score in zip(rec_texts, rec_scores):
                    parsed.append((text, float(score)))
                continue

            if isinstance(item, (list, tuple)) and len(item) >= 2:
                candidate_block = item[1]
                if isinstance(candidate_block, (list, tuple)):
                    for line in candidate_block:
                        if not isinstance(line, (list, tuple)) or len(line) < 2:
                            continue
                        if isinstance(line[1], (list, tuple)) and len(line[1]) >= 2:
                            parsed.append((line[1][0], float(line[1][1])))
                        elif isinstance(line[1], str):
                            score = float(line[2]) if len(line) > 2 else 0.0
                            parsed.append((line[1], score))
                    continue

            if isinstance(item, (list, tuple)) and len(item) >= 3 and isinstance(item[1], str):
                parsed.append((item[1], float(item[2] if item[2] is not None else 0.0)))

        return parsed

    def clean_text(self, text):
        text = str(text).upper().strip()
        text = text.replace(" ", "")
        text = re.sub(r"[^\u4e00-\u9fffA-Z0-9]", "", text)
        if len(text) >= 3:
            text = text[:2] + text[2:].replace("O", "0").replace("I", "1")
        return text

    def is_valid_plate(self, text):
        if len(text) < 7 or len(text) > 8:
            return False

        standard = re.compile(r"^[\u4e00-\u9fff][A-Z][A-Z0-9]{5}$")
        new_energy = re.compile(r"^[\u4e00-\u9fff][A-Z][A-Z0-9]{6}$")
        return bool(standard.match(text) or new_energy.match(text))
