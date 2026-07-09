import cv2
import numpy as np

class ImageEnhancer:
    def __init__(self, clip_limit=3.0, grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.grid_size = grid_size

    def enhance(self, img):
        """
        增强车牌图像质量
        1. CLAHE 对比度增强
        2. 双边滤波去噪
        3. 锐化
        """
        # 1. CLAHE 自适应对比度增强
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.grid_size)
        cl = clahe.apply(l)
        enhanced = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        # 2. 双边滤波去噪（保边去噪）
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)

        # 3. 锐化
        kernel = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])
        enhanced = cv2.filter2D(enhanced, -1, kernel)

        # 4. 小尺寸车牌放大
        if img.shape[0] < 50 or img.shape[1] < 100:
            h, w = enhanced.shape[:2]
            enhanced = cv2.resize(enhanced, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        return enhanced

    def prepare_for_model(self, img):
        """准备模型输入（保留兼容旧模型）"""
        resized = cv2.resize(img, (94, 24))
        normalized = resized.astype(np.float32) / 255.0
        tensor_img = np.transpose(normalized, (2, 0, 1))
        return tensor_img
