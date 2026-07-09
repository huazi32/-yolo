import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialTransformer(nn.Module):
    """车牌矫正模块"""
    def __init__(self):
        super().__init__()
        # 定位网络
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )
        
        # 仿射变换参数回归
        self.fc_loc = nn.Sequential(
            nn.Linear(64 * 4 * 9, 256),
            nn.ReLU(True),
            nn.Linear(256, 3 * 2)
        )
        
        # 初始化权重
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

    def forward(self, x):
        # 特征提取
        xs = self.localization(x)
        xs = xs.view(-1, 64 * 4 * 9)
        
        # 计算变换参数
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        # 应用仿射变换
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        
        return x
