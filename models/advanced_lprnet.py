import torch
import torch.nn as nn
import torch.nn.functional as F
from .spatial_transformer import SpatialTransformer
from utils.config import CHARS

class AdvancedLPRNet(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        num_chars = len(CHARS)
        
        # 空间变换（车牌矫正）
        self.stn = SpatialTransformer()
        
        # 特征提取主干
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1, 2)),
        )
        
        # LSTM时序处理
        self.lstm = nn.LSTM(256 * 3, 128, bidirectional=True, batch_first=True)
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_chars)
        )
    
    def forward(self, x):
        # 矫正车牌
        x = self.stn(x)
        
        # 特征提取
        features = self.backbone(x)
        
        # 特征图转换为序列
        b, c, h, w = features.size()
        features = features.permute(0, 3, 2, 1)  # (B, W, H, C)
        features = features.reshape(b, w, h * c)  # (B, W, H*C)
        
        # LSTM处理
        lstm_out, _ = self.lstm(features)
        
        # 分类
        logits = self.classifier(lstm_out)
        return logits
