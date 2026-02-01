# mala/models/attention/resnet.py
import torch
import torch.nn as nn

class ResNetAttention(nn.Module):
    """
    Residual Attention Module (CVPR 2017 style)

    Input/Output: (B, C, H, W)
    """

    def __init__(self, dim: int):
        super().__init__()

        # Trunk branch (feature extraction)
        self.trunk = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
        )

        # Soft mask branch (attention)
        self.mask = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        trunk = self.trunk(x)        # T(x)
        mask = self.mask(x)          # M(x)
        out = (1 + mask) * trunk     # (1 + M) ⊙ T
        return out