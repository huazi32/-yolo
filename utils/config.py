# 车牌字符集（支持新能源车牌）
CHARS = [
    '京', '津', '冀', '晋', '蒙', '辽', '吉', '黑',
    '沪', '苏', '浙', '皖', '闽', '赣', '鲁', '豫',
    '鄂', '湘', '粤', '桂', '琼', '渝', '川', '贵',
    '云', '藏', '陕', '甘', '青', '宁', '新',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
    'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K',
    'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V',
    'W', 'X', 'Y', 'Z', '港', '学', '警', '使', '领', '澳'
]

# 图像处理参数
IMAGE_SIZE = (94, 24)  # 车牌标准尺寸 (宽, 高)
CONTRAST_CLIP_LIMIT = 3.0
CONTRAST_GRID_SIZE = (8, 8)

# 模型参数
MODEL_PATH = "models/advanced_lprnet.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 省份简写
PROVINCES = CHARS[:31]
