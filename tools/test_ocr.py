import sys
import os
import cv2
# When network or model hosters are unavailable, PaddleOCR does a connectivity
# check that can block initialization. Disable the model hoster source check
# so the library will fall back to local models (or raise a clearer error).
os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')
try:
    import paddle
    import paddleocr
    from paddleocr import PaddleOCR
except Exception as e:
    print('IMPORT_ERROR', repr(e))
    sys.exit(1)
print('PY', sys.version)
print('paddle', getattr(paddle, '__version__', 'NA'), 'cuda', getattr(paddle, 'is_compiled_with_cuda', lambda: False)())
print('paddleocr', getattr(paddleocr, '__version__', 'NA'))

cap = cv2.VideoCapture('static/images/333.mp4')
ret, frame = cap.read()
if not ret:
    print('NO_FRAME')
    sys.exit(2)

try:
    ocr = PaddleOCR(use_textline_orientation=False, lang='ch', device='cpu', enable_mkldnn=False)
    print('OCR_INIT_OK')
except Exception as e:
    print('OCR_INIT_ERROR', repr(e))
    # Give more actionable advice when model hosters are unreachable.
    msg = str(e)
    if 'No available model hosting platforms detected' in msg or 'No model hoster' in msg:
        print('SUGGESTION: 网络连接被阻止或无法访问模型托管源。')
        print(' - 在 WSL 中启用网络或配置代理以允许访问 HuggingFace/ModelScope/AIStudio。')
        print(' - 或者在本地下载并使用模型：将 det/rec/cls 模型目录传给 `PaddleOCR(det_model_dir=..., rec_model_dir=...)`)')
        print(' - 官方离线模型下载示例：https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.6/doc/doc_ch/models_list.md')
    sys.exit(3)

try:
    # Newer PaddleOCR versions use `predict()`; call it first.
    try:
        res = ocr.predict(frame)
    except TypeError:
        # Fallback to older API if present
        res = ocr.ocr(frame)
    print('OCR_RESULT', res)
except Exception as e:
    import traceback
    print('OCR_INFERENCE_ERROR', repr(e))
    traceback.print_exc()
    sys.exit(4)

print('DONE')
